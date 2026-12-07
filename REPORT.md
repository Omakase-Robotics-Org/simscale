# D1 embodiment and coffee-pour task in SimScale

Branch `d1-embodiment`, based on upstream `5b9bdd7` ("upgrade to isaaclab3"). Local only, not pushed.

| commit | content |
|---|---|
| `6db56b1` | framework: arms resolved through robot-spec bindings instead of YAM constants |
| `8ef8a2c` | D1 embodiment: config, robot package, scene, env, offline tests |
| `5884a86` | D1 coffee-pour task, Mimic variant, judge, LeRobot -> SimScale HDF5 converter, tests |
| `c53a3f3` | GPU-host smoke script: the simulator checked against the offline FK |

## Sources

- D1 description, USD and calibration: **d1-isaaclab** PR #128, branch `feat/coffee-pour-scene`,
  `0da1da42a4073c283b23ed1d9257ec20e24be879`, the maintained sim asset (manipulation-kit 0.36.0,
  preset `d1`, AG-100-100 hands). Vendored: `robot/d1_bimanual_ag100.urdf` (sha256 `88c0530c...`,
  the hash the committed USD records as its source), `robot/calibration/d1-jp-202611130002/cameras.json`,
  the server landmarks and a reduced copy of `scenes/coffee-pour/episodes.json`. The USDs (Git LFS)
  are not vendored; `scripts/d1/import_d1_assets.py` copies them from a d1-isaaclab checkout and
  refuses a URDF with a different hash.
- **omakase-bench** `0816203fc135d42411310eb59af31a49e1b307e0` (public) compared: identical joints,
  limits and origins for base, lift, neck and both arms. Only the AG-100 fingers differ (bench:
  fingers on the linkage bars, revolute; d1-isaaclab: fingers fixed to the jaw slides, documented
  there as within 1.25 mm of the linkage in gap). SimScale follows d1-isaaclab so the config
  matches the USD.

## What changed

Framework (backward compatible; `yam.yaml` unchanged):

- `simscale/robot/spec.py`: optional per-arm keys `articulation`, `joints`, `eef_link`,
  `lerobot_names`; gripper keys `drive_joint`, `mirror_joints`; finger and attach paths may use
  `{side}`; `action_dim`; per-step gripper increment from the open-to-closed travel. Defaults
  reproduce YAM.
- `simscale/robot/binding.py` (new): arm name -> articulation, joint ids, action columns.
- `robot/robot.py`, `utils/grasp.py`, `utils/mimic_patches.py`, `utils/perception.py`,
  `utils/recorders.py` (LeRobot feature names and modality metadata from the spec),
  `envs/mimic/yam_mimic_env.py` (FK/IK, batched IK and gripper columns for any DoF),
  `envs/tasks/yam_bimanual_env.py` (`ROBOT_NAME` on the config class, `ROBOT_CLS` on the env,
  grasp clamp and finger mirroring through bindings, primitive-table guard),
  `envs/tasks/yam_bimanual_env_cfg.py` (`configure_robot_bindings`, gain randomization, finger
  friction, proprioception), `envs/yam_bimanual_scene.py` (`build_cameras` factored out),
  `envs/mimic/hang_mug_on_tree_mimic_env.py` (call site of the eef helper), `pyproject.toml`
  (package data for `*.urdf` and task data JSON).

D1:

- `simscale/configs/robot/d1.yaml`; `simscale/robot/d1/` (`d1.py` Isaac binding; Isaac-free
  `kinematics.py`, `model.py`, `gripper.py`, `wrist.py`; vendored description and calibration);
  `simscale/envs/d1_bimanual_scene.py`; `envs/tasks/d1_bimanual_env{,_cfg}.py`.
- Coffee pour: `configs/tasks/d1_coffee_pour.yaml`, `configs/tasks/data/d1_coffee_pour_layouts.json`,
  `envs/tasks/d1_coffee_pour_manager{,_cfg}.py`, `envs/mimic/d1_coffee_pour_mimic_env{,_cfg}.py`,
  `utils/coffee_pour_logic.py`, `objects/CoffeeServer_d1/hario_v60_server_02/{asset_size,landmarks}.json`.
- Data and tools: `datasets/d1_lerobot.py`, `scripts/d1/lerobot_to_simscale_hdf5.py`,
  `scripts/d1/import_d1_assets.py`, `scripts/d1/smoke_d1_env.py`.
- Tests: `tests/test_robot_bindings.py`, `tests/d1/*` (Isaac-free).

## Design choices

- **One whole-body articulation** (`robot`) that both runtime arms bind to, instead of YAM's two
  arm articulations. The D1 USD is whole-body and the AG-100 linkage is solved by PhysX mimic
  joints inside it; splitting per arm would need regenerated USDs without the torso. Framework
  code reaches arms only through `simscale.robot.binding`.
- **Base fixed, lift and neck held** at `body` in `d1.yaml`: lift 0.115 m, neck pan -0.0281 rad,
  tilt 0.6314 rad in URDF sign (= -0.6314 in the dataset/daemon sign). The planar base joints are
  held by a stiff drive. A mobile base is a later step and must command `base_x/base_y` along the
  heading (differential drive, no lateral motion).
- **Action** (16): `[left arm 7, left jaw, right arm 7, right jaw]`, absolute joint targets. The
  jaw column is the driven jaw's prismatic position in meters (0 open, 0.0503791 closed); the
  second jaw follows through the asset's mimic joint, so nothing is mirrored. Dataset closedness
  (1.0 = closed, on the hand's own stroke; pad gap = 100 mm x (1 - c)) and the hardware convention
  (CAN 0 = closed) are converted only in `simscale/robot/d1/gripper.py`.
- **Wrist coupling**: `|J7| <= min(90, 65 + (|J6| - 30) x (39 - 65) / 25)` deg, d1-isaaclab's
  measured points. `D1BimanualEnv.step` clamps J7 targets (`wrist_coupling.enforce`, margin 0).
- **Cameras**: SimScale slot `top` = head camera on `head_link` with the d1-jp-202611130002
  extrinsic and D435 intrinsics; `left_wrist`/`right_wrist` on the URDF wrist optical frames with
  the Gemini 305 nominal intrinsics, rendered pinhole. LeRobot keys `head`, `left_wrist`, `right_wrist`.
- **Mimic end-effector** = `<side>_arm_flange`; IK is the existing J-PARSE step over the 7 arm joints.
- **Coffee task**: layouts in the robot base frame; ranges = 5th-95th percentile of the 101
  accepted fitted layouts (server +/-0.06 x, +/-0.04 y, +/-10 deg yaw around (0.527, -0.143, 92 deg);
  cup +/-0.06 / +/-0.04 around (0.537, 0.053)). The grasp is held by the existing `fixed_joint`
  assist after 0.5 s of grasp (the served twin's weld), released on jaw open. The cup is a
  cylinder of the kraft cup's mean diameter.
- **Right-arm subtasks** (implemented as Mimic signals): 0 approach + pinch the handle (server
  frame, ends at `grasped`); 1 lift + carry until the spout lip is within 8 cm of the cup axis
  (`over_cup`, cup frame); 2 tilt past 30 deg and back below 15 deg (`pour_done`, cup frame);
  3 set down, open, retreat (robot frame, to the end). The left arm replays its source motion.
  The converter also reports grasp/release frames from the jaw command.

## Verifier (offline, defined before the build)

Lightweight venv (numpy, scipy, h5py, pyyaml, pydantic, pyarrow, yourdfpy, pytest; no Isaac Sim,
no torch). `python -m pytest tests` -> **46 passed**.

| check | result |
|---|---|
| URDF loads with an independent parser (yourdfpy) | 22 actuated joints, root `world` |
| joint names and limits in `d1.yaml` vs URDF | all 19 limits equal exactly; every actuated non-mimic joint covered; jaw coupling (mimic -1) confirmed |
| links named by the config (eef, attach, fingers, camera parents, sensors) | all exist |
| head camera in `d1.yaml` vs calibration file | rotation within 2e-6, position and intrinsics equal |
| FK through the config path vs yourdfpy | 10 configs per arm: worst 6.8e-13 mm, 3.4e-6 deg (tolerance 1 mm / 0.5 deg); pads, head and wrist optical frames within tolerance |
| jaw map | gap = 100 mm x (1 - c) to 1e-6 m by FK; c = 0.70 -> 0.03527 m; round trip exact |
| wrist limit | 30 -> 65 deg, 55 -> 39 deg, 0 -> 90 deg; clamp |
| reachability, right arm, lift 0.115, 101 accepted fitted layouts | grasp 6-D 100 %, lift +0.10 m 100 %, pour pose 100 %; 99 % of grasp IK solutions inside the wrist coupling |
| reachability, 300 samples of the task ranges | 100 % grasp, lift, pour; 100 % inside the wrist coupling |
| negative control (server 1.3 m ahead) | rejected |
| grasp-point model vs recorded pad at hold | median 18.7 mm, max 35.8 mm |
| converter round trip (synthetic LeRobot v2.1 parquet, 2 episodes, shuffled rows) | arm joints bit-identical; jaw columns exactly the map, inverse within 1e-6; initial joints placed by name in a permuted joint order; asset metadata readable by SimScale |
| judge (synthetic trajectories) | full pour succeeds; no lift, shallow tilt, knocked cup and slip each fail the expected stage |
| YAM backward compatibility | action columns, joint/finger bindings, LeRobot names and contact topology equal the previous constants |
| D1 task config | both IDs resolve in all 5 modes |
| existing SimScale unit tests | the repository has none |

Lift and pour reachability is position-only; the pour hand point is derived from the server
geometry at a 60 deg tilt, not from recorded hand poses. No change of lift or table placement
was needed.

## Not verified (needs Isaac Sim 6.2)

USD import and the articulation's joint order; PhysX behaviour of the whole-body D1 with these
gains (lift, neck, base hold, AG-100 mimic linkage at 64/4 iterations); contact sensors on the
jaw links; grasp detection and the fixed-joint assist on the server; camera prims and rendered
images; the server USD's rigid-body path for contact filtering; the manager and Mimic
environments as a whole (Isaac-side modules were only byte-compiled and linted for undefined
names, never imported); replay of converted demos; annotation and DexMimicGen generation. Isaac
Lab 3 API details copied from the YAM code (`joint_effort_limit`, xyzw quaternions, `.torch`
buffers) are assumptions in the new modules as well.

## GPU-host commands

Setup (repository root):

```bash
uv sync --locked
git -C /path/to/d1-isaaclab fetch origin feat/coffee-pour-scene
git -C /path/to/d1-isaaclab checkout 0da1da42a4073c283b23ed1d9257ec20e24be879
git -C /path/to/d1-isaaclab lfs pull --include "robot/usd/**,props/usd/hario_v60_server_02.usdc"
uv run scripts/d1/import_d1_assets.py --d1-isaaclab /path/to/d1-isaaclab
uv run pytest tests -q
```

Step 1, stock pot task on YAM (regression of the framework change):

```bash
uv run scripts/download_data.py --task PutPotOnCooktop --source human_source --demo pot_000000.hdf5
uv run scripts/replay_data.py --task PutPotOnCooktop-v0 --dataset_file "$DEMO" \
    --assets_root_path "$TASK_DIR/objects" --episode_ids 0 --replay_mode action \
    --diagnostics_only --diagnostics_dir runs/yam_diag --enable_gripper_clamp --headless
uv run scripts/mimic/annotate_demos.py --task PutPotOnCooktop-Mimic-v0 --auto --seed 42 \
    --input_file "$DEMO" --output_file runs/yam_annotated.hdf5 \
    --assets_root_path "$TASK_DIR/objects" --headless
uv run scripts/mimic/generate_dataset.py --task PutPotOnCooktop-Mimic-v0 --seed 42 \
    --input_file runs/yam_annotated.hdf5 --assets_root_path "$TASK_DIR/objects" \
    --output_root runs/yam_generated --num_envs 1 --generation_num_trials 10 \
    --enable_gripper_clamp --headless
```

Pass: replay and annotation outcomes equal a run on `5b9bdd7`; generation success rate matches
upstream with the same seed.

Step 2, D1 smoke and replay:

```bash
uv run scripts/d1/smoke_d1_env.py --headless --enable_cameras \
    --asset server=objects/CoffeeServer_d1/hario_v60_server_02 \
    --joint-order-out runs/d1_joint_order.json --out runs/d1_smoke
# two episodes only (HF token with dataset access; adjust the pattern to the layout under data/)
huggingface-cli download OmakaseAI/coffee-pour-20261127-eyhd --repo-type dataset \
    --revision 34a17dd8d8e68f66cce812eea04042f327de4311 --local-dir runs/coffee_lerobot \
    --include "meta/*" "data/*/episode_000007.parquet" "data/*/episode_000012.parquet"
uv run scripts/d1/lerobot_to_simscale_hdf5.py --root runs/coffee_lerobot --episodes 7 12 \
    --joint-order runs/d1_joint_order.json --out runs/d1_src.hdf5
uv run scripts/replay_data.py --task D1-CoffeePour-v0 --dataset_file runs/d1_src.hdf5 \
    --assets_root_path objects --episode_ids 0 1 --replay_mode action \
    --diagnostics_only --diagnostics_dir runs/d1_diag --headless
```

Pass: the smoke prints `PASS` (body pose, sim vs offline FK < 1 mm / 0.5 deg, server at rest,
cameras render); the replays reach `stage_into_cup` and `success` (d1-isaaclab's replay gate
passes 17 of 23 episodes with its weld; a comparable rate is the target).

Step 3, DexMimicGen on D1:

```bash
uv run scripts/mimic/annotate_demos.py --task D1-CoffeePour-Mimic-v0 --auto --seed 42 \
    --input_file runs/d1_src.hdf5 --output_file runs/d1_annotated.hdf5 \
    --assets_root_path objects --headless
uv run scripts/mimic/generate_dataset.py --task D1-CoffeePour-Mimic-v0 --seed 42 \
    --input_file runs/d1_annotated.hdf5 --assets_root_path objects \
    --output_root runs/d1_generated --num_envs 1 --generation_num_trials 10 \
    --save_lerobot --task_description "coffee" \
    --observation_modalities rgb,proprioception --enable_cameras --headless
```

Pass: annotation finds `grasped`, `over_cup` and `pour_done` in both source demos; generated
trials succeed under the judge; spot-check the generated videos.

## Not ported (still YAM-only)

JoyLo/portal teleoperation follower and `teleop_server` (14-value layout), the YAM policy
wrapper, scripted policy and throughput benchmark, sysid, robot-arm material randomization,
`overlays.hold_position`, the mug and charger tasks, and the pot task on D1 (optional, not done).

## Open questions

1. Wrist coupling on the AG-100: d1-isaaclab notes the measured limit was recorded for the stock
   gripper's camera plate, and the kit's `d1` preset has `coupled_limits: {}`. Enforced in sim
   now (margin 0); 1 of 101 recorded grasp layouts' IK solutions lies outside it. Keep, add a
   margin, or drop for this hand?
2. Wrist lenses: on the AG-100 composition the wrist cameras are Gemini 305 (rational
   distortion), not the stock fisheye. Rendered pinhole now; is distortion needed for training?
3. LeRobot image keys and joint feature names: should they match the recorded dataset's names?
   Not checked (no dataset access here).
4. d1-isaaclab coffee-pour documents disagree with its code and data: pour onset 36.0 deg in the
   README vs 29.5 deg in the server landmarks (code and this port use 29.5); grasp gap 8-20 mm
   (README) vs 11-20 mm (`scene.json`, used); 98 accepted layouts (README) vs 101 in
   `episodes.json`; server mass 0.97 / 0.969 kg vs 0.9776 kg in the landmarks (used).
5. Grasp hold: fixed-joint assist (like the served twin's weld) or contact physics only?
6. Where this branch lives: it vendors a URDF and calibration from a private repository into a
   fork of a public MIT repository.
7. Mobile base and lift/neck actuation in the action space (beyond the held pose).
