#!/usr/bin/env python3
"""Baseline: a vision-language model judges task success from video.

The judgments reported in the paper were obtained from Claude Opus 5.5, one pass per
clip in a fresh context, with the frames and prompts of this script; they are archived in
results/vlm/claude_judge/ (answers/, key.csv, the prompt packs) and are scored with
scripts/22b_evaluate_judge.py, which also computes the McNemar tests. This script
produces the frames (step 1) and can query a model through an OpenAI-compatible endpoint
(--model) for a new run (steps 2-3); the paper's numbers do not depend on it beyond step 1.

Clips: every execution of the held-out scenario (default s02) of the tasks in
SUBSET, plus the scenario's successful reference. Videos come from the public
local copy of the simulation videos released with the dataset (--videos, the
folder layout below AllSimulationVideos/). Frames are cached, so the videos are
only needed once.

  1. frames   16 frames uniformly over each clip (first and last included),
              longest side 512 px, JPEG quality 85 -> <out>/frames/<execution_id>/NN.jpg;
              the rendered text panel (it states SUCCESS/FAILURE) is painted black;
              the mp4 is deleted after extraction; clip list -> <out>/clips.csv.
  2. judge    two conditions, one pass each as in the paper (--repeats for more), the model
              given by --model, temperature 0, image detail low:
                zero_shot   task description + success criterion + the execution's frames
                reference   the same, preceded by the frames of the scenario's
                            successful reference execution, labelled as such
              The answer is brief reasoning and a final line {"success": .., "confidence": ..}.
              Every response is cached as <out>/responses/<condition>/<execution_id>__r<k>.json,
              so a rerun only sends the missing requests. Needs OPENAI_API_KEY and the
              optional `openai` package; without a key the script stops after step 1.
     --dry-run  build every request, print the token and cost estimate, send nothing.
  3. --evaluate  majority vote over the repeats -> accuracy, balanced accuracy, TPR, TNR
              per task and pooled, flip rate across repeats; the automata metrics M7
              (tau 0.8) and M1 (tau 0.9) on the identical clips (scores.csv).
              Writes <out>/vlm_summary.csv, <out>/vlm_per_clip.csv and <out>/vlm_table.tex.

Not imported by the package; `openai` (and `tiktoken`, for the token estimate) are optional.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from _common import parser

N_FRAMES, MAX_SIDE, JPEG_QUALITY = 16, 512, 85
CONDITIONS = ("zero_shot", "reference")
# USD per 1M tokens for the dry-run cost estimate only (example values; set them for the model in use)
PRICE_IN, PRICE_OUT = 2.50, 10.00
IMAGE_TOKENS_LOW = 85          # one image at detail 'low'
EST_OUTPUT_TOKENS = 120        # brief reasoning + JSON line (dry-run assumption)
OURS = {"M7": 0.80, "M1": 0.90}  # fixed thresholds of configs/default.yaml

# Every rendered video except Husky_Franka_Mars carries a text overlay in its top-left corner
# that states the outcome (dataset split, SUCCESS/FAILURE status, failure stage, target error).
# It is painted over before the frames are stored: (right, bottom) edge of the masked
# rectangle as fractions of the frame width and height (overlay extent + ~2 % margin,
# measured on the s02 videos of each folder).
MASK_ISAAC = (0.53, 0.33)        # IsaacSim_Classical Franka, G1, Go2, Drone
MASK_ISAAC_WIDE = (0.78, 0.44)   # IsaacSim_Classical Husky_Franka, AMR
MASK_LAB_FRANKA = (0.78, 0.53)   # IsaacSim_RL(_NewVideos) Franka
MASK_LAB_G1 = (0.78, 0.20)       # IsaacSim_RL G1
MASK_MUJOCO = (0.58, 0.33)
MASK_PYBULLET = (0.49, 0.18)     # Drone_Landing_PPO
MASK_PYFLYT = (0.53, 0.18)       # PyFlyt_Fixedwing_RL

# (platform, task) -> video folders below REMOTE_ROOT, in order of preference:
# (folder, robot, task folder, overlay mask). A clip is taken from the first folder that has it.
SUBSET: dict[tuple[str, str], list[tuple[str, str, str, tuple[float, float] | None]]] = {
    ("isaac_sim", "insertion"): [("IsaacSim_Classical", "Franka", "Insertion", MASK_ISAAC)],
    ("isaac_sim", "open_drawer"): [("IsaacSim_Classical", "Franka", "Open_Drawer", MASK_ISAAC)],
    ("isaac_sim", "stacking"): [("IsaacSim_Classical", "Franka", "Stacking", MASK_ISAAC)],
    ("isaac_sim", "reaching"): [("IsaacSim_Classical", "Franka", "Reaching", MASK_ISAAC)],
    ("isaac_sim", "box_transfer"): [("IsaacSim_Classical", "G1", "Box_Transfer", MASK_ISAAC)],
    ("isaac_sim", "go2_stair_climb"): [("IsaacSim_Classical", "Go2", "Go2_Stair_Climb", MASK_ISAAC)],
    ("isaac_sim", "husky_pick_place"): [("IsaacSim_Classical", "Husky_Franka", "Husky_Pick_Place", MASK_ISAAC_WIDE)],
    ("isaac_sim", "drone_reaching"): [("IsaacSim_Classical", "Drone", "Drone_Reaching", MASK_ISAAC)],
    ("isaac_sim", "amr_navigation"): [("IsaacSim_Classical", "AMR", "AMR_Navigation", MASK_ISAAC_WIDE)],
    ("isaac_lab", "open_drawer"): [("IsaacSim_RL_NewVideos", "Franka", "Open_Drawer", MASK_LAB_FRANKA),
                                   ("IsaacSim_RL", "Franka", "Open_Drawer", MASK_LAB_FRANKA)],
    ("isaac_lab", "husky_franka_mars"): [("IsaacSim_RL", "Husky_Franka", "Husky_Franka_Mars", None)],
    ("isaac_lab", "stair_climb"): [("IsaacSim_RL", "G1", "Stair_Climb", MASK_LAB_G1)],
    ("mujoco", "insertion"): [("MuJoCo", "Kuka", "Insertion", MASK_MUJOCO)],
    ("mujoco", "stacking"): [("MuJoCo", "Kuka", "Stacking", MASK_MUJOCO)],
    ("mujoco", "reaching"): [("MuJoCo", "Kuka", "Reaching", MASK_MUJOCO)],
    ("gym_pybullet_drones", "drone_landing_ppo"): [("PyBullet", "Drone", "Drone_Landing_PPO", MASK_PYBULLET)],
    ("pyflyt", "pyflyt_fixedwing_rl"): [("PyBullet", "Drone", "PyFlyt_Fixedwing_RL", MASK_PYFLYT)],
}

# (platform, task) -> (what the robot does, what success means). Written from the task
# table (robot, reference phases) and the task files; they describe success only.
TASKS: dict[tuple[str, str], tuple[str, str]] = {
    ("isaac_sim", "insertion"): (
        "A Franka Panda arm (Isaac Sim) holding a peg moves it above a socket, stops at a pre-insertion pose "
        "and pushes the peg straight down into the socket.",
        "The peg ends fully inserted, bottomed out in the socket hole, at the end of the video."),
    ("isaac_sim", "open_drawer"): (
        "A Franka Panda arm (Isaac Sim) moves above a drawer handle, descends to it, closes the gripper on the "
        "handle and pulls the drawer straight out by about 18 cm.",
        "At the end the drawer is pulled open by about 18 cm, with the gripper holding its handle."),
    ("isaac_sim", "stacking"): (
        "A Franka Panda arm (Isaac Sim) grasps a cube, carries it above a stack, places it on top of the stack, "
        "releases it and retreats to a pose right above the stack.",
        "At the end the cube rests on top of the stack and the gripper has released it and moved up above it."),
    ("isaac_sim", "reaching"): (
        "A Franka Panda arm (Isaac Sim) moves its end effector through free space to a goal position.",
        "The end effector reaches the goal position and comes to rest there at the end."),
    ("isaac_sim", "box_transfer"): (
        "A Unitree G1 humanoid (Isaac Sim) standing at a table grasps a box with both hands, lifts it about "
        "12 cm, carries it a short distance (about 8 cm) and sets it down on the table.",
        "The box is lifted clear of the table and set down on the table at its destination, resting there at the "
        "end, while the robot keeps standing."),
    ("isaac_sim", "go2_stair_climb"): (
        "A Unitree Go2 quadruped (Isaac Sim) stands up, walks to a staircase with three low steps (about 5 cm "
        "each) and climbs it slowly, step by step.",
        "The robot reaches the top of the third step and stands upright there at the end."),
    ("isaac_sim", "husky_pick_place"): (
        "A Husky wheeled base carrying a Franka Panda arm (Isaac Sim) drives to a pick table, grasps an object, "
        "lifts it, drives about 1.7 m to a destination table, puts the object down there, opens the gripper "
        "and withdraws the arm.",
        "At the end the object rests on the destination table at the goal position, released by the gripper, "
        "with the arm withdrawn."),
    ("isaac_sim", "drone_reaching"): (
        "A quadrotor (Isaac Sim) starts hovering 0.5 m above the floor, climbs to the goal altitude, flies "
        "horizontally to a goal point and settles there.",
        "The drone reaches the goal point and hovers there, stable, until the end of the video."),
    ("isaac_sim", "amr_navigation"): (
        "A differential-drive mobile robot (AMR, Isaac Sim) drives across the floor from its start to a goal "
        "location about 3 m away, slowing down as it approaches.",
        "The robot arrives at the goal location (within a few centimetres) and stops there."),
    ("isaac_lab", "open_drawer"): (
        "A Franka Panda arm controlled by a learned policy (Isaac Lab) moves to a drawer handle, closes the "
        "gripper on it and pulls the drawer straight out by about 16-17 cm.",
        "At the end the drawer is pulled open by about 16-17 cm, with the gripper holding its handle."),
    ("isaac_lab", "husky_franka_mars"): (
        "A Husky wheeled base carrying a Franka Panda arm (Isaac Lab, Mars-terrain scene, learned policy) drives "
        "to a pick table, grasps an object, lifts it, drives about 1.75 m to a destination table, puts the "
        "object down there, opens the gripper and withdraws the arm.",
        "At the end the object rests on the destination table at the goal position, released by the gripper, "
        "with the arm withdrawn."),
    ("isaac_lab", "stair_climb"): (
        "A Unitree G1 humanoid with a learned locomotion policy (Isaac Lab) walks to a staircase with three "
        "steps (about 7 cm each) and climbs it.",
        "The robot reaches the top of the stairs and stands upright there at the end."),
    ("mujoco", "insertion"): (
        "A KUKA 7-DoF arm (MuJoCo) holding a peg lifts it, moves above a socket, descends to the socket mouth "
        "and slides the peg about 4 cm down into the socket.",
        "The peg ends fully seated at the bottom of the socket, aligned with it, at the end of the video."),
    ("mujoco", "stacking"): (
        "A KUKA 7-DoF arm (MuJoCo) grasps a cube, lifts and carries it to a stack, places it on top, releases it "
        "and retreats to a pose above the stack.",
        "At the end the cube rests stably on top of the stack, released by the gripper, with the arm above it."),
    ("mujoco", "reaching"): (
        "A KUKA 7-DoF arm (MuJoCo) moves its end effector from rest through free space to a goal position.",
        "The end effector reaches the goal position and holds still there until the end of the video."),
    ("gym_pybullet_drones", "drone_landing_ppo"): (
        "A small Crazyflie quadrotor (gym-pybullet-drones) starts in a hover, glides down towards a landing "
        "point on the ground and touches down.",
        "The drone touches down at the landing point (within about 15 cm) and rests on the ground, upright."),
    ("pyflyt", "pyflyt_fixedwing_rl"): (
        "A fixed-wing aircraft (PyFlyt) in level flight at about 20 m/s, 9-12 m above the ground, flies "
        "straight or in one banked turn towards a waypoint; the clip ends at its closest approach.",
        "The aircraft reaches the waypoint (passes within about 0.5 m of it) in controlled, level flight."),
}

SYSTEM_PROMPT = (
    "You are an expert evaluator of robot task executions in simulation. You see frames sampled uniformly "
    "in time over the video of the execution to judge, from its start to its end; its last frame shows the final state. "
    "Decide whether the execution completed the task according to the success criterion. "
    "First give brief reasoning (at most three sentences). Then end with one final line that contains only "
    'JSON of the form {"success": true, "confidence": 0.8}, where "success" is true or false and '
    '"confidence" in [0, 1] is your confidence that this decision is correct.')


# ----------------------------------------------------------------------------- clips

def list_local(rel: str, videos: Path) -> list[dict]:
    d = videos / rel
    return [{"name": f.name, "mb": f.stat().st_size / 1e6} for f in sorted(d.glob("*.mp4"))] if d.is_dir() else []


def trial_of(name: str, outcome_dir: str) -> int | None:
    """'<task>_trail_00k.mp4' / 'trial_0k.mp4' in Success -> k; '<task>_failure_00k.mp4' /
    'trial_0k.mp4' in Failure -> 100 + k (matches the trial numbers of the index)."""
    m = re.search(r"(?:trail|trial|failure)_0*(\d+)\.mp4$", name, re.I)
    return None if m is None else int(m.group(1)) + (100 if outcome_dir == "Failure" else 0)


def plan_clips(meta: pd.DataFrame, scenario: str, lister) -> tuple[pd.DataFrame, list[str]]:
    exp = f"Experiment_{scenario[1:].zfill(2)}"
    rows, notes = [], []
    for (platform, task), folders in SUBSET.items():
        m = meta[(meta.platform == platform) & (meta.task == task) & (meta.scenario == scenario)]
        found: dict[int, dict] = {}
        for folder, robot, tdir, mask in folders:
            for outcome_dir in ("Success", "Failure"):
                rel = f"{folder}/{robot}/{outcome_dir}/{exp}/{tdir}"
                for f in lister(rel):
                    k = trial_of(f["name"], outcome_dir)
                    if k is not None and k not in found:
                        found[k] = {"remote": f"{rel}/{f['name']}", "mb": f["mb"],
                                    "mask_right": mask[0] if mask else np.nan, "mask_bottom": mask[1] if mask else np.nan}
        extra = sorted(set(found) - set(m.trial))
        if extra:
            notes.append(f"{platform}/{task}: videos without an index entry skipped: trials {extra}")
        missing = sorted(set(m.trial) - set(found))
        if missing:
            notes.append(f"{platform}/{task}: index entries without a video: trials {missing}")
        for r in m.itertuples():
            if r.trial in found:
                rows.append({"execution_id": r.execution_id, "platform": platform, "task": task, "scenario": scenario,
                             "trial": int(r.trial), "outcome": r.outcome, "is_reference": bool(r.is_reference),
                             "failure_mode": r.failure_mode, "duration_index": float(r.duration), **found[r.trial]})
    return pd.DataFrame(rows).sort_values(["platform", "task", "trial"]).reset_index(drop=True), notes


def apply_budget(clips: pd.DataFrame, budget_mb: float) -> list[str]:
    """Drop the largest tasks until the whole download fits the budget."""
    size = clips.groupby(["platform", "task"]).mb.sum().sort_values(ascending=False)
    dropped = []
    while size.sum() > budget_mb:
        dropped.append(size.index[0]); size = size.iloc[1:]
    clips["included"] = [(p, t) not in dropped for p, t in zip(clips.platform, clips.task)]
    return [f"{p}/{t}" for p, t in dropped]


def probe(video: Path, decode: bool = False) -> tuple[int, float]:
    """Number of video frames (packets, or decoded frames if decode) and duration in s."""
    what = "nb_read_frames" if decode else "nb_read_packets"
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames" if decode else "-count_packets",
                          "-show_entries", f"stream={what}:format=duration", "-of", "json", str(video)],
                         check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    return int(d["streams"][0][what]), float(d["format"]["duration"])


def extract_frames(video: Path, dest: Path, mask: tuple[float, float] | None = None) -> tuple[int, float]:
    """16 frames at indices round(linspace(0, n-1, 16)) (first and last frame included),
    longest side MAX_SIDE, the overlay rectangle (0, 0)-(mask) painted black,
    saved as JPEG quality JPEG_QUALITY."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for decode in (False, True):  # packet count first; exact decoded count if they differ
        n, duration = probe(video, decode)
        idx = np.round(np.linspace(0, n - 1, N_FRAMES)).astype(int)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            sel = "+".join(f"eq(n\\,{i})" for i in np.unique(idx))
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-vf", f"select={sel}",
                            "-vsync", "vfr", f"{tmp}/%03d.png"], check=True)
            pngs = sorted(Path(tmp).glob("*.png"))
            if len(pngs) < len(np.unique(idx)):
                continue
            frame_of = dict(zip(np.unique(idx), pngs))
            dest.mkdir(parents=True, exist_ok=True)
            for k, i in enumerate(idx):
                im = Image.open(frame_of[i]).convert("RGB")
                if max(im.size) > MAX_SIDE:
                    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
                if mask is not None:
                    ImageDraw.Draw(im).rectangle((0, 0, round(mask[0] * im.width), round(mask[1] * im.height)), fill=(0, 0, 0))
                im.save(dest / f"{k:02d}.jpg", quality=JPEG_QUALITY)
            return n, duration
    raise RuntimeError(f"could not extract {N_FRAMES} frames from {video}")


def prepare_frames(clips: pd.DataFrame, out: Path, videos: Path | None) -> None:
    work = out / "_videos"; work.mkdir(parents=True, exist_ok=True)
    todo = clips[clips.included & ~clips.execution_id.map(lambda e: (out / "frames" / e / f"{N_FRAMES - 1:02d}.jpg").exists())]
    print(f"frames: {len(clips[clips.included]) - len(todo)} clips ready, {len(todo)} to extract ({todo.mb.sum():.0f} MB)")
    for i, r in enumerate(todo.itertuples(), 1):
        if videos is None:
            sys.exit("frames missing: give --videos <local AllSimulationVideos>")
        src = videos / r.remote
        mask = None if pd.isna(r.mask_right) else (r.mask_right, r.mask_bottom)
        n, duration = extract_frames(src, out / "frames" / r.execution_id, mask)
        clips.loc[clips.execution_id == r.execution_id, ["video_frames", "duration_video"]] = n, duration
        print(f"  [{i}/{len(todo)}] {r.execution_id}  {r.mb:.1f} MB  {n} frames  {duration:.1f} s", flush=True)
    work.rmdir() if not any(work.iterdir()) else None


# ----------------------------------------------------------------------------- requests

def _image(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}", "detail": "low"}}


def build_messages(clip: pd.Series, reference_id: str, condition: str, frames: Path) -> list[dict]:
    desc, criterion = TASKS[(clip.platform, clip.task)]
    note = ("\nA black rectangle in the top-left corner of every frame hides an on-screen text panel; ignore it."
            if not pd.isna(clip.mask_right) else "")
    content: list[dict] = [{"type": "text", "text": f"Task: {desc}\nSuccess criterion: {criterion}{note}"}]
    if condition == "reference":
        content.append({"type": "text", "text": (
            f"REFERENCE: {N_FRAMES} frames, in time order, of a SUCCESSFUL execution of the same task in the same "
            "scenario. Use it as an example of what success looks like.")})
        content += [_image(p) for p in sorted((frames / reference_id).glob("*.jpg"))]
    content.append({"type": "text", "text": (
        f"EXECUTION TO JUDGE: {N_FRAMES} frames, in time order from start to end; the last frame is the final state.")})
    content += [_image(p) for p in sorted((frames / clip.execution_id).glob("*.jpg"))]
    content.append({"type": "text", "text": "Did this execution complete the task? Reason briefly, then give the final JSON line."})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]


def text_tokens(messages: list[dict]) -> int:
    texts = [m["content"] if isinstance(m["content"], str) else "\n".join(c["text"] for c in m["content"] if c["type"] == "text")
             for m in messages]
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return sum(len(enc.encode(t)) + 4 for t in texts) + 3
    except ImportError:
        return sum(len(t) // 4 + 4 for t in texts) + 3


def n_images(messages: list[dict]) -> int:
    return sum(c["type"] == "image_url" for m in messages if not isinstance(m["content"], str) for c in m["content"])


def parse_answer(text: str) -> tuple[bool | None, float | None]:
    for m in reversed(re.findall(r"\{[^{}]*\"success\"[^{}]*\}", text or "")):
        try:
            d = json.loads(m)
            conf = d.get("confidence")
            return bool(d["success"]), (float(conf) if conf is not None else None)
        except (ValueError, KeyError, TypeError):
            continue
    m = re.search(r"\"success\"\s*:\s*(true|false)", text or "", re.I)
    return (m.group(1).lower() == "true", None) if m else (None, None)


def cache_path(out: Path, condition: str, execution_id: str, repeat: int) -> Path:
    return out / "responses" / condition / f"{execution_id}__r{repeat}.json"


def jobs(clips: pd.DataFrame, repeats: int) -> list[tuple[pd.Series, str, str, int]]:
    ref = clips[clips.is_reference].set_index(["platform", "task"]).execution_id
    judged = clips[clips.included & ~clips.is_reference]
    return [(r, ref[(r.platform, r.task)], c, k) for _, r in judged.iterrows() for c in CONDITIONS for k in range(repeats)]


def estimate(clips: pd.DataFrame, out: Path, repeats: int) -> None:
    rows = []
    for clip, ref_id, cond, k in jobs(clips, 1):
        msgs = build_messages(clip, ref_id, cond, out / "frames")
        rows.append({"task": f"{clip.platform}/{clip.task}", "condition": cond, "images": n_images(msgs),
                     "text_tokens": text_tokens(msgs)})
    e = pd.DataFrame(rows)
    e["input_tokens"] = e.text_tokens + e.images * IMAGE_TOKENS_LOW
    e = pd.concat([e] * repeats)
    print(f"\ndry run: {len(e)} requests ({len(e) // repeats} clip x condition, {repeats} repeats), detail low")
    g = e.groupby("condition").agg(requests=("images", "size"), images_per_request=("images", "mean"),
                                   input_tokens_per_request=("input_tokens", "mean"), input_tokens=("input_tokens", "sum"))
    g["output_tokens"] = g.requests * EST_OUTPUT_TOKENS
    g["usd"] = g.input_tokens / 1e6 * PRICE_IN + g.output_tokens / 1e6 * PRICE_OUT
    print(g.round(1).to_string())
    tot_in, tot_out = g.input_tokens.sum(), g.output_tokens.sum()
    usd = tot_in / 1e6 * PRICE_IN + tot_out / 1e6 * PRICE_OUT
    print(f"total: {tot_in / 1e6:.2f} M input tokens, {tot_out / 1e6:.2f} M output tokens (assumed {EST_OUTPUT_TOKENS}/response)"
          f" -> ${usd:.2f} at ${PRICE_IN}/M input, ${PRICE_OUT}/M output; "
          f"per execution (both conditions, {repeats} repeats): ${usd / max(1, len(e) // repeats // 2):.4f}")
    done = sum(cache_path(out, c, r.execution_id, k).exists() for r, _, c, k in jobs(clips, repeats))
    print(f"cached responses: {done} of {len(e)}")


def run(clips: pd.DataFrame, out: Path, repeats: int, model: str, workers: int) -> None:
    from openai import OpenAI  # optional dependency
    client = OpenAI(max_retries=6)
    todo = [j for j in jobs(clips, repeats) if not cache_path(out, j[2], j[0].execution_id, j[3]).exists()]
    print(f"judge: {len(todo)} requests to send ({model}, temperature 0, detail low, {workers} workers)")

    def one(job):
        clip, ref_id, cond, k = job
        msgs = build_messages(clip, ref_id, cond, out / "frames")
        t0 = time.time()
        resp = client.chat.completions.create(model=model, messages=msgs, temperature=0, max_tokens=400)
        latency = time.time() - t0
        text = resp.choices[0].message.content or ""
        success, confidence = parse_answer(text)
        prompt_hash = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()[:16]
        rec = {"execution_id": clip.execution_id, "condition": cond, "repeat": k, "model": resp.model,
               "requested_model": model, "temperature": 0, "detail": "low", "reference_id": ref_id if cond == "reference" else None,
               "prompt_sha256_16": prompt_hash, "response": text, "success": success, "confidence": confidence,
               "finish_reason": resp.choices[0].finish_reason, "latency_s": latency,
               "prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens,
               "created": resp.created}
        p = cache_path(out, cond, clip.execution_id, k); p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(rec, indent=1)); tmp.replace(p)
        return rec

    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, j): j for j in todo}
        for i, f in enumerate(as_completed(futures), 1):
            clip, _, cond, k = futures[f]
            try:
                rec = f.result()
                if i % 25 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] {clip.execution_id} {cond} r{k}: success={rec['success']} "
                          f"({rec['latency_s']:.1f} s, {rec['prompt_tokens']}+{rec['completion_tokens']} tokens)", flush=True)
            except Exception as exc:  # noqa: BLE001 - keep going, the rerun resumes
                failures += 1
                print(f"  FAILED {clip.execution_id} {cond} r{k}: {exc}", flush=True)
    if failures:
        print(f"{failures} requests failed; rerun the same command to retry them")


# ----------------------------------------------------------------------------- evaluation

def rates(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    pos, neg = y == 1, y == 0
    tpr = float((yhat[pos] == 1).mean()) if pos.any() else np.nan
    tnr = float((yhat[neg] == 0).mean()) if neg.any() else np.nan
    return {"n": int(len(y)), "n_success": int(pos.sum()), "n_failure": int(neg.sum()),
            "accuracy": float((y == yhat).mean()), "balanced_accuracy": float(np.nanmean([tpr, tnr])), "tpr": tpr, "tnr": tnr}


def evaluate(clips: pd.DataFrame, out: Path, results: Path, repeats: int) -> None:
    scores = pd.read_csv(results / "sim" / "scores.csv", dtype={"scenario": str}).set_index("execution_id")
    judged = clips[clips.included & ~clips.is_reference]
    rows = []
    for r in judged.itertuples():
        row = {"execution_id": r.execution_id, "platform": r.platform, "task": r.task, "y": int(r.outcome == "success")}
        complete = True
        for cond in CONDITIONS:
            recs = [json.loads(p.read_text()) for k in range(repeats) if (p := cache_path(out, cond, r.execution_id, k)).exists()]
            complete &= len(recs) == repeats
            answers = [rec["success"] for rec in recs]
            votes = [a for a in answers if a is not None]
            row[f"{cond}_answers"] = "".join({True: "S", False: "F", None: "?"}[a] for a in answers)
            row[f"{cond}_pred"] = int(sum(votes) > len(votes) / 2) if votes else 0  # tie / no answer -> failure
            row[f"{cond}_flip"] = int(len(set(answers)) > 1)
            row[f"{cond}_unparsed"] = sum(a is None for a in answers)
            row[f"{cond}_latency_s"] = np.mean([rec["latency_s"] for rec in recs]) if recs else np.nan
            row[f"{cond}_usd"] = sum(rec["prompt_tokens"] / 1e6 * PRICE_IN + rec["completion_tokens"] / 1e6 * PRICE_OUT for rec in recs)
            row[f"{cond}_usd_call"] = row[f"{cond}_usd"] / len(recs) if recs else np.nan
        for m, tau in OURS.items():
            s = scores[f"S_{m}"].get(r.execution_id, np.nan)
            row[f"S_{m}"] = s
            row[f"{m}_pred"] = int(s >= tau) if not pd.isna(s) else np.nan
        row["complete"] = complete and all(not pd.isna(row[f"S_{m}"]) for m in OURS)
        rows.append(row)
    per_clip = pd.DataFrame(rows)
    per_clip.to_csv(out / "vlm_per_clip.csv", index=False)
    ev = per_clip[per_clip.complete]
    print(f"evaluate: {len(ev)} of {len(per_clip)} clips have all {repeats} repeats of both conditions and automata scores")
    if ev.empty:
        sys.exit("nothing to evaluate yet: run the judge first")
    methods = [("Judge zero-shot", "zero_shot", "video"), ("Judge with reference", "reference", "video + reference video"),
               ("Ours M7", "M7", "signals + reference execution"), ("Ours M1", "M1", "signals + reference execution")]
    summary = []
    for scope, g in [("pooled", ev)] + [(f"{p}/{t}", gg) for (p, t), gg in ev.groupby(["platform", "task"])]:
        for name, key, info in methods:
            rec = {"scope": scope, "method": name, "information": info, **rates(g.y.to_numpy(), g[f"{key}_pred"].to_numpy(int))}
            if key in CONDITIONS:
                rec.update(flip_rate=g[f"{key}_flip"].mean(), unparsed=int(g[f"{key}_unparsed"].sum()),
                           latency_s=g[f"{key}_latency_s"].mean(), usd_per_execution=g[f"{key}_usd"].mean(),
                           usd_per_call=g[f"{key}_usd_call"].mean())
            else:
                rec.update(flip_rate=0.0, tau=OURS[key])
            summary.append(rec)
    summary = pd.DataFrame(summary)
    per_task = summary[summary.scope != "pooled"].groupby("method", sort=False).balanced_accuracy.mean()
    summary["mean_task_balanced_accuracy"] = summary.method.map(per_task)
    summary.to_csv(out / "vlm_summary.csv", index=False)
    pooled = summary[summary.scope == "pooled"]
    print(pooled.drop(columns="scope").round(3).to_string(index=False))

    def f(x, d=2):
        return "--" if pd.isna(x) else f"{x:.{d}f}"
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Method & Information & Accuracy & Balanced accuracy & TPR & TNR & Flip rate & Latency (s) & Cost (\$/exec.) \\",
             r"\midrule"]
    for r in pooled.itertuples():
        lines.append(f"{r.method} & {r.information} & {f(r.accuracy)} & {f(r.balanced_accuracy)} & {f(r.tpr)} & {f(r.tnr)} & "
                     f"{f(r.flip_rate)} & {f(getattr(r, 'latency_s', np.nan), 1)} & {f(getattr(r, 'usd_per_execution', np.nan), 4)} \\\\")
        if r.method == "Judge with reference":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    n_t = ev.groupby(["platform", "task"]).ngroups
    caption = (f"% {len(ev)} executions ({int(ev.y.sum())} successes, {int((1 - ev.y).sum())} failures) of scenario "
               f"{clips.scenario.iloc[0]}, {n_t} tasks. Judge: majority of {repeats} answers, temperature 0, "
               f"{N_FRAMES} frames per video at detail low; latency is the mean per request, cost per execution covers "
               f"all {repeats} requests (${PRICE_IN}/M input, ${PRICE_OUT}/M output tokens). Ours: S_k >= tau_k "
               f"(tau_M7 = {OURS['M7']}, tau_M1 = {OURS['M1']}).")
    (out / "vlm_table.tex").write_text(caption + "\n" + "\n".join(lines) + "\n")
    print(f"wrote {out / 'vlm_summary.csv'}, {out / 'vlm_per_clip.csv'}, {out / 'vlm_table.tex'}")


# ----------------------------------------------------------------------------- main

def main() -> None:
    p = parser(__doc__)
    p.add_argument("--dataset", required=True, type=Path, help="Dataset folder with metadata.parquet")
    p.add_argument("--results", required=True, type=Path, help="Results folder with sim/scores.csv")
    p.add_argument("--out", type=Path, default=None, help="Default: <results>/vlm")
    p.add_argument("--scenario", default="s02", help="Held-out scenario to judge")
    p.add_argument("--videos", type=Path, default=None, help="Local copy of AllSimulationVideos/ (needed only for frames not yet extracted)")
    p.add_argument("--budget-gb", type=float, default=2.0, help="Size budget of the clips; the largest tasks are dropped to fit")
    p.add_argument("--model", default=None, help="Model to query for a new run (needed for step 2)")
    p.add_argument("--repeats", type=int, default=1, help="Answers per clip and condition (the paper used one)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="Prepare frames, estimate tokens and cost, send nothing")
    p.add_argument("--evaluate", action="store_true", help="Only evaluate the cached responses")
    args = p.parse_args()
    out = args.out or (args.results / "vlm"); out.mkdir(parents=True, exist_ok=True)
    clips_csv = out / "clips.csv"

    if args.evaluate:
        evaluate(pd.read_csv(clips_csv, dtype={"scenario": str}), out, args.results, args.repeats)
        return

    if clips_csv.exists():
        clips = pd.read_csv(clips_csv, dtype={"scenario": str})
    else:
        meta = pd.read_parquet(args.dataset / "metadata.parquet")
        if args.videos is None:
            sys.exit("give --videos <local AllSimulationVideos>")
        lister = lambda rel: list_local(rel, args.videos)  # noqa: E731
        clips, notes = plan_clips(meta, args.scenario, lister)
        for n in notes:
            print("note:", n)
        dropped = apply_budget(clips, args.budget_gb * 1000)
        if dropped:
            print(f"size budget {args.budget_gb} GB exceeded: dropped {', '.join(dropped)}")
        clips["video_frames"], clips["duration_video"] = np.nan, np.nan
    inc = clips[clips.included]
    print(f"clips: {len(inc)} in {inc.groupby(['platform', 'task']).ngroups} tasks, {inc.mb.sum():.0f} MB of video")
    try:
        prepare_frames(clips, out, args.videos)
    finally:
        clips.to_csv(clips_csv, index=False)

    estimate(clips, out, args.repeats)
    if args.dry_run:
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("\nOPENAI_API_KEY is not set: frames are ready and nothing was sent. Set the key and rerun this "
                 "command (without --dry-run), then run it again with --evaluate.")
    if args.model is None:
        sys.exit("\ngive --model <name> to send the requests; frames are ready and nothing was sent.")
    run(clips, out, args.repeats, args.model, args.workers)
    evaluate(clips, out, args.results, args.repeats)


if __name__ == "__main__":
    main()
