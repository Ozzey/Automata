"""Anonymized judging packets for a Claude-as-VLM-judge run of the 22_vlm_judge.py clip set.
Each clip -> one 4x4 contact sheet of its 16 masked frames (time order, row-major), named
by a random id; references likewise. The key (id -> execution, outcome) is written to
private/key.csv, which the judges are told not to read."""
import json, random, sys
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw
OUT = Path(sys.argv[1]); ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.cwd()  # project root with Dataset/ and Logs/
sys.path.insert(0, str(ROOT / 'Code/scripts'))
import importlib.util
spec = importlib.util.spec_from_file_location('vj', ROOT / 'Code/scripts/22_vlm_judge.py'); vj = importlib.util.module_from_spec(spec); spec.loader.exec_module(vj)
clips = pd.read_csv(ROOT / 'Logs/results/vlm/clips.csv', dtype={'scenario': str}); clips = clips[clips.included]
frames = ROOT / 'Logs/results/vlm/frames'
rng = random.Random(20261104)
def sheet(eid, path):
    ims = [Image.open(p).convert('RGB') for p in sorted((frames / eid).glob('*.jpg'))]
    w = 256; ims = [i.resize((w, round(w * i.height / i.width))) for i in ims]; h = ims[0].height
    s = Image.new('RGB', (4 * w + 15, 4 * h + 15), 'white'); d = ImageDraw.Draw(s)
    for k, im in enumerate(ims):
        x, y = (k % 4) * (w + 5), (k // 4) * (h + 5); s.paste(im, (x, y)); d.rectangle((x, y, x + 22, y + 14), fill='white'); d.text((x + 3, y + 1), f'{k + 1}', fill='black')
    s.save(path, quality=88)
(OUT / 'sheets').mkdir(parents=True, exist_ok=True)
ids = [f'c{n:03d}' for n in rng.sample(range(1000), len(clips))]
key, refs, jobs = [], {}, []
for (platform, task), g in clips.groupby(['platform', 'task']):
    ref = g[g.is_reference].iloc[0]; rid = f'r{len(refs):02d}'; refs[(platform, task)] = rid; sheet(ref.execution_id, OUT / 'sheets' / f'{rid}.jpg')
for (_, r), cid in zip(clips[~clips.is_reference].sample(frac=1, random_state=7).iterrows(), ids):
    sheet(r.execution_id, OUT / 'sheets' / f'{cid}.jpg')
    desc, crit = vj.TASKS[(r.platform, r.task)]
    note = 'A black rectangle in the top-left corner of every frame hides an on-screen text panel; ignore it.' if not pd.isna(r.mask_right) else ''
    jobs.append(dict(clip=cid, task=desc, success_criterion=crit, note=note, reference_sheet=refs[(r.platform, r.task)]))
    key.append(dict(clip=cid, execution_id=r.execution_id, platform=r.platform, task=r.task, outcome=r.outcome))
pd.DataFrame(key).to_csv(OUT / 'private/key.csv', index=False)
json.dump(jobs, open(OUT / 'jobs.json', 'w'), indent=1)
json.dump(vj.SYSTEM_PROMPT, open(OUT / 'system_prompt.json', 'w'))
print(len(jobs), 'clips,', len(refs), 'references')
