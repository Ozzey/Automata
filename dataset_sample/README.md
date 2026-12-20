# Dataset documentation

Robot executions for comparing tasks and verifying task completion against a single successful
reference, as used in *A Common Language for Robot Task Comparison: Similarity Metrics Built on
Timed Automata*. Every platform and task is stored in one format
(Parquet), read by the accompanying `automata_metrics` code.

**This folder is a sample.** It holds 460 executions of 8 of the 45 tasks (marked in Section 1).
The documentation below describes the full dataset: 2,800 executions of 8 real-robot and 37
simulated tasks in 131 scenarios (131 references, and 1,372 successes and 1,297 failures that are
verified against them). The full dataset (4.8 GB) will be released openly.

## 1. Tasks

No. is the number of the task reference in Fig. 9 of the paper (the tasks are grouped by family). The dataset key is `<platform>/<task>` as stored in the index. Sc.: scenarios, each with one reference; Succ. and Fail.: successful and failed executions without the references. Sample: the task is in this sample.

| No. | Family | Platform | Task | Dataset key | Robot | Controller | Sc. | Succ. | Fail. | Sample |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | arm manipulation | Real | insertion | `real/insertion` | franka panda | ik joint pd | 3 | 30 | 30 | |
| 2 | arm manipulation | Real | open drawer | `real/open_drawer` | franka panda | ik joint pd | 3 | 30 | 30 | |
| 3 | arm manipulation | Real | microwave door | `real/open_left_cabinet` | franka panda | ik joint pd | 3 | 30 | 29 | |
| 4 | arm manipulation | Real | reaching | `real/reaching` | franka panda | ik joint pd | 3 | 30 | 30 | |
| 5 | arm manipulation | Real | stacking | `real/stacking` | franka panda | ik joint pd | 3 | 30 | 29 | |
| 6 | arm manipulation | Real | wiping | `real/wiping` | franka panda | ik joint pd | 3 | 30 | 29 | |
| 7 | arm manipulation | Real | grasping | `real/grasping` | franka panda + allegro hand | ik joint pd | 1 | 10 | 8 | yes |
| 8 | arm manipulation | Isaac Sim | insertion | `isaac_sim/insertion` | franka panda | lula ik joint pd | 3 | 30 | 30 | |
| 9 | arm manipulation | Isaac Sim | open drawer | `isaac_sim/open_drawer` | franka panda | lula ik joint pd | 3 | 30 | 30 | |
| 10 | arm manipulation | Isaac Sim | reaching | `isaac_sim/reaching` | franka panda | lula ik joint pd | 3 | 30 | 30 | |
| 11 | arm manipulation | Isaac Sim | stacking | `isaac_sim/stacking` | franka panda | lula ik joint pd | 3 | 30 | 30 | |
| 12 | arm manipulation | Isaac Lab | open drawer | `isaac_lab/open_drawer` | franka panda | rl policy + lula ik | 3 | 30 | 30 | |
| 13 | arm manipulation | Isaac Lab | reaching | `isaac_lab/reaching` | franka panda | rl policy + lula ik | 3 | 30 | 30 | |
| 14 | arm manipulation | MuJoCo | insertion | `mujoco/insertion` | kuka | cartesian force impedance | 3 | 30 | 30 | |
| 15 | arm manipulation | MuJoCo | reaching | `mujoco/reaching` | kuka | joint waypoint pd | 3 | 30 | 27 | |
| 16 | arm manipulation | MuJoCo | stacking | `mujoco/stacking` | kuka | joint waypoint pd | 3 | 30 | 30 | |
| 17 | humanoid manipulation | Real | bag picking | `real/g1_trash_pick` | unitree g1 + dex3 | teleoperation gear sonic | 1 | 72 | 22 | |
| 18 | humanoid manipulation | Isaac Sim | box transfer | `isaac_sim/box_transfer` | unitree g1 | diff ik joint pd | 3 | 30 | 29 | |
| 19 | humanoid manipulation | MuJoCo | box transfer | `mujoco/box_transfer` | unitree g1 | whole body impedance | 3 | 30 | 21 | |
| 20 | mobile manipulation | Isaac Sim | husky pick place | `isaac_sim/husky_pick_place` | husky + franka panda | wheel pose feedback + lula ik joint pd | 3 | 30 | 30 | |
| 21 | mobile manipulation | Isaac Lab | husky pick place | `isaac_lab/husky_pick_place` | husky + franka panda | rl policy + ik | 3 | 30 | 29 | |
| 22 | mobile manipulation | Isaac Lab | husky franka mars | `isaac_lab/husky_franka_mars` | husky + franka panda | rl policy + ik | 3 | 30 | 30 | |
| 23 | legged locomotion | Isaac Sim | stair climb | `isaac_sim/stair_climb` | unitree g1 | analytic leg ik joint pd | 3 | 30 | 30 | |
| 24 | legged locomotion | Isaac Lab | stair climb | `isaac_lab/stair_climb` | unitree g1 | rl policy | 3 | 30 | 30 | |
| 25 | legged locomotion | MuJoCo | stair climb | `mujoco/stair_climb` | unitree g1 | whole body impedance | 3 | 30 | 29 | |
| 26 | legged locomotion | Isaac Lab | g1 terrain locomotion | `isaac_lab/g1_terrain_locomotion` | unitree g1 | rl policy | 3 | 30 | 30 | |
| 27 | legged locomotion | Isaac Sim | go2 stair climbing | `isaac_sim/go2_stair_climb` | unitree go2 | analytic leg ik joint pd | 3 | 30 | 30 | |
| 28 | legged locomotion | Isaac Lab | go2 stair climbing | `isaac_lab/go2_stiar_climbing` | unitree go2 | ppo | 3 | 30 | 30 | |
| 29 | legged locomotion | Isaac Lab | department stair climbing | `isaac_lab/department_stair_climbing` | unitree go2 | ppo | 3 | 30 | 30 | |
| 30 | legged locomotion | MuJoCo | go2 stair climbing | `mujoco/go2_stair_climb` | unitree go2 | quadruped impedance | 3 | 30 | 26 | |
| 31 | aerial | Isaac Sim | drone reaching | `isaac_sim/drone_reaching` | quadrotor | cascaded pd | 3 | 30 | 30 | |
| 32 | aerial | Isaac Lab | drone reaching | `isaac_lab/drone_reaching` | quadrotor | rl policy | 3 | 30 | 30 | |
| 33 | aerial | Isaac Lab | drone disturbance | `isaac_lab/drone_disturbance` | quadrotor | rl policy | 3 | 30 | 29 | |
| 34 | aerial | Gym-PyBullet-Drones | drone pid | `gym_pybullet_drones/drone_pid` | crazyflie cf2x | dsl pid | 3 | 30 | 30 | yes |
| 35 | aerial | Gym-PyBullet-Drones | drone rl | `gym_pybullet_drones/drone_rl` | crazyflie cf2x | ppo + dsl pid | 3 | 30 | 30 | yes |
| 36 | aerial | Gym-PyBullet-Drones | drone landing ppo | `gym_pybullet_drones/drone_landing_ppo` | crazyflie cf2x | ppo + dsl pid | 3 | 30 | 30 | yes |
| 37 | aerial | Gym-PyBullet-Drones | drone landing td3 | `gym_pybullet_drones/drone_landing_td3` | crazyflie cf2x | td3 + dsl pid | 3 | 30 | 30 | yes |
| 38 | aerial | Isaac Lab | drone landing ppo | `isaac_lab/drone_landing_ppo` | quadrotor | ppo | 3 | 30 | 30 | |
| 39 | aerial | Isaac Lab | drone landing td3 | `isaac_lab/drone_landing_td3` | quadrotor | td3 | 3 | 30 | 30 | |
| 40 | aerial | PyFlyt | pyflyt quadx rl | `pyflyt/pyflyt_quadx_rl` | pyflyt quadx | ppo | 3 | 30 | 30 | yes |
| 41 | aerial | PyFlyt | pyflyt fixedwing rl | `pyflyt/pyflyt_fixedwing_rl` | pyflyt fixedwing | ppo | 3 | 30 | 30 | yes |
| 42 | aerial | Unity | drone racing | `unity/drone_racing` | quadrotor | ppo | 3 | 30 | 30 | yes |
| 43 | navigation | Isaac Sim | amr navigation | `isaac_sim/amr_navigation` | amr diff drive | pose feedback diff drive | 3 | 30 | 30 | |
| 44 | navigation | Isaac Sim | rov navigation | `isaac_sim/rov_navigation` | bluerov2 heavy | cascaded pid | 3 | 30 | 30 | |
| 45 | navigation | Isaac Lab | rov navigation td3 | `isaac_lab/rov_navigation_td3` | bluerov2 heavy | td3 | 3 | 30 | 30 | |
| | | | **Total: 45 tasks** | | | | 131 | 1372 | 1297 | |

Names used in the paper where they differ from the keys: `open_left_cabinet` is the microwave-door opening, `g1_trash_pick` the G1 bag picking, `husky_franka_mars` the pick-and-place under Mars gravity, `department_stair_climbing` the indoor stair climbing, `stair_climb` the G1 stair climbing, `drone_pid` and `drone_rl` the Gym-PyBullet-Drones reaching under PID control and under a learned policy, and `rov_navigation` the BlueROV2 underwater navigation.

## 2. How the executions were recorded

**Simulation.** Every simulated dataset was recorded with the task's controller or the frozen
checkpoint of its learned policy, in the scenarios of the task (different start and goal
configurations). Sampling: 120 Hz in Isaac Sim, Isaac Lab and Unity (200 Hz for the Isaac Lab G1
tasks), 1 kHz for MuJoCo KUKA, 500 Hz for MuJoCo G1 and Go2, 60 Hz for `drone_pid` and `drone_rl`,
and 30 Hz for the other Gym-PyBullet-Drones and PyFlyt tasks. Successes are the executions in which the controller or policy
completed its task. Failures were produced in ways that keep the motion plausible: scripted failure
controllers that command a prescribed incorrect motion through the task's own actuator interface,
fault injections (reduced or zero actuator effectiveness, motor shutdown), and perturbations while a
controller or policy is running (pushes, gusts, obstacles on the path). The index column
`failure_mode` gives how each failure was produced, where recorded. The simulated signals are
perturbed with zero-mean Gaussian noise (standard deviation 2 mm for positions and object positions,
0.1 N for forces, 0.01 N m for moments, 0.002 rad for joint angles, and a rotation of 0.005 rad for
orientations), drawn independently per sample.

**Real Franka tasks** (insertion, open_drawer, open_left_cabinet (the microwave door), reaching,
stacking, wiping). All executions were produced by an expert controller (inverse kinematics with
joint PD control, `ik_joint_pd`) deployed on the real robot. These are 1 kHz logs; `pos_*` and
`quat_*` give the end-effector pose in the robot base frame, and `force_*`/`torque_*` the estimated
external end-effector wrench. Each task has three scenarios with ten successful and ten failed runs
(one failed run is missing from scenario 2 of the microwave door, and one failure recording that had
been stored under two tasks, stacking `s01` trial 105 and wiping `s02` trial 111, is removed from
both). The failure mode was not recorded.

**Real grasping** (Franka with an Allegro hand). Samples arrive at about 16 Hz. The rig has no wrist
force-torque sensor, so the `force_*` and `torque_*` groups are absent; contact is measured by the
fingertip tactile channels (raw sensor counts).

**Real G1 bag picking** (`g1_trash_pick`). A Unitree G1 humanoid with Dex3-1 hands, teleoperated
through a whole-body controller on real hardware at 50 Hz, picks a plastic bag off the floor with its
left hand; the data are derived from a public dataset (see the license). One execution is the first
grasp attempt of the pick: from the start of the reach until the bag is held, or, for a failed grasp,
until the hand opens again. The failures are demonstrations in which the operator fails the grasp
(`failure_mode = deliberate_failed_grasp`). `pos_*` is the left wrist position in the robot frame; no
force, torque, or tactile signal is recorded.

**References.** Each scenario has exactly one reference, flagged by `is_reference` in the index:
trial 4 of the scenario (trial 0 for `g1_trash_pick`). Failure trials are numbered from 101.

## 3. Format

### Index (`metadata.parquet`)

| Column | Description |
|---|---|
| `execution_id` | `<platform>__<task>__<scenario>__t<trial>` |
| `platform`, `robot`, `task`, `scenario`, `trial` | Identification |
| `outcome` | `success` or `failure` (ground truth; used only to score decisions) |
| `is_reference` | `true` for the single reference of the scenario |
| `controller`, `frame` | Controller family; tracked frame (`ee` or `base`) |
| `goal_x`, `goal_y`, `goal_z` | Task goal in m (empty where not defined) |
| `tactile_units` | `raw_counts` (real grasping only) |
| `gripper_units` | Unit of `gripper_*` columns (not used in this release) |
| `failure_mode` | How a failure was produced, where recorded |
| `shard`, `row_group`, `n_samples`, `duration` | Location and size of the samples |

### Sample columns (`data/**/*.parquet`)

One row per sample with an `execution_id` column; one row group per execution; zstd-compressed
float64 (lossless with respect to the logs); units in the Arrow field metadata.

| Columns | Unit | Description |
|---|---|---|
| `time` | s | Strictly increasing |
| `pos_x`, `pos_y`, `pos_z` | m | Tracked-frame position (`frame`): end-effector in the robot base frame (real), end-effector or base in the world frame (simulation) |
| `quat_w`, `quat_x`, `quat_y`, `quat_z` | - | Tracked-frame orientation |
| `force_x` ... `force_z`, `torque_x` ... `torque_z` | N, N m | External end-effector wrench (real Franka, simulated Franka insertion and open_drawer, MuJoCo KUKA) |
| `object_pos_x`, `object_pos_y`, `object_pos_z` | m | Manipulated object (G1 box_transfer, husky_pick_place) |
| `joint_pos_<i>` | rad | Arm, leg or wheel joints in the logged order (for Husky, 0-3 are the wheels and 4-10 the Franka arm) |
| `joint_vel_<i>`, `joint_effort_<i>` | rad/s, N m | Joint velocities and applied torques (legged, AMR, Husky) |
| `hand_joint_pos_0` ... `hand_joint_pos_15` | rad | Allegro hand joints (real grasping); Dex3-1 hands, left 0-6 and right 7-13 (`g1_trash_pick`) |
| `tactile_index`, `tactile_middle`, `tactile_pinky`, `tactile_thumb` | raw counts | Fingertip tactile sensors (real grasping) |
| `controller_phase` | - | Logged controller state (informational; never read by the verifier) |

`frame = ee` for Franka, Husky-Franka, KUKA, and the G1 bag picking (left wrist); `frame = base` for every other robot. `goal_*`
gives the fixed target of a scenario where the task defines one.

## 4. Usage

```bash
cd automata_metrics && pip install -e .
python scripts/10_build_automata.py --dataset <this folder> --platform unity --out out/automata
python scripts/11_score_executions.py --dataset <this folder> --platform unity --automata out/automata --out out/unity/scores.csv
```

[`docs/USAGE.md`](../docs/USAGE.md) describes the full pipeline.

## 5. License

Every task is released under CC BY 4.0, except `g1_trash_pick`, which is derived from the public
dataset *G1 Dex3 Trash Loco-Manipulation* (Apache License 2.0) and stays under Apache 2.0.

How to cite this dataset: cite the paper (see the Citation section of the repository README).
