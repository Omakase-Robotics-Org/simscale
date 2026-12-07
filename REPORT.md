# D1 embodiment and coffee-pour task in SimScale

Branch `d1-embodiment`, based on `5b9bdd7` ("upgrade to isaaclab3").

| commit | content |
|---|---|
| 1 | framework: arms resolved through robot-spec bindings instead of YAM constants |
| 2 | D1 embodiment: config, robot package, scene, env, offline tests |
| 3 | D1 coffee-pour task, Mimic variant, judge, LeRobot -> SimScale HDF5 converter, tests |
| 4 | GPU-host smoke script: the simulator checked against the offline FK |
| 6 (5 adds this report) | alignment with the AG-100-100 robot and its recorded data: LeRobot schema, wrist lens, per-gripper wrist coupling, weld-on-pinch hold |

## Alignment with the recorded data (d1-jp-202611130002, AG-100-100)

Real data used: `meta/` and episodes 7 and 12 (`data/chunk-000/file-007.parquet`,
`file-012.parquet`) of `OmakaseAI/coffee-pour-20261127-eyhd@34a17dd8`, copied read-only from the
local dataset cache (not committed). Only
`features`/`fps`/`robot_type` of its `meta/info.json` are vendored, as `tests/d1/data/coffee_pour_info.json`.

- **LeRobot schema = recorded schema.** `robot.lerobot.schema: d1_recorded`
  (`simscale/robot/d1/lerobot_schema.py`, selected through the new
  `simscale/datasets/lerobot_schema.py`; YAM keeps the joint-vector schema). `observation.state`
  and `action`: float32 (19,), names `d1_left_arm_joint_1..7, left_gripper, d1_right_arm_joint_1..7,
  right_gripper, lift_height, neck_pan, neck_tilt`; grippers as closedness (1.0 = closed); gripper
  commands snapped to the recorded levels 0.70/1.00; neck tilt in the recorded sign; lift and neck
  = the held body pose. Videos `head`, `left_wrist`, `right_wrist`, `fisheye_g_a`, `fisheye_g_b`
  at 480 x 640 x 3, 30 fps; `subtask_index` int64 = -1 (the recorded value); `robot_type: d1`. The
  coffee task renders and records at 640 x 480. `fisheye_g_a/b` are the body's Gearway front/rear
  fisheyes (d1-provisioning camera slots); they have no mount or lens calibration, so they are
  written as black frames to keep the feature set identical.
  Verifier `tests/d1/test_d1_lerobot_schema.py`: feature keys, dtypes, shapes, names, video size
  and fps, robot_type equal the recorded info.json; encoding the real episodes 7 and 12
  reproduces the recorded rows (arm joints bit-identical, gripper state within 1e-6, gripper
  command exactly 0.70/1.00, lift exact, tilt within 1e-3, pan within 0.02 rad because the held
  pan is constant while the recording drifts -0.038..-0.021). `scripts/d1/compare_lerobot_schema.py`
  compares a generated dataset's info.json with the recorded one (recorded vs vendored: identical).
- **Wrist coupling, from the data.** Episodes 7 and 12 (1,551 frames, state and action): right
  J6 -2.9..34.2 deg, J7 -21.1..15.1 deg, **0 frames over the stock limit**, closest margin
  45.0 deg; left arm frozen (J6 -1.1, J7 13.0 deg). Dataset-wide `meta/stats.json`: right J6
  -13.5..45.4 deg, J7 -37.4..49.7 deg; the limit at J6 45.4 deg is 49.0 deg, so a 0.7 deg overlap
  cannot be excluded from the bounds alone. Kept on for the AG-100 per the rule, now a per-gripper
  value (`gripper.models.ag100.wrist_coupling`, falling back to the robot default).
  `scripts/d1/check_wrist_coupling.py --root <dataset>` settles it on all 115 episodes (exit 1 if
  any frame is over).
- **Wrist cameras.** Gemini 305 of d1-jp-202611130002: fx 369.8, fy 369.6, cx 319.0, cy 239.6 at
  640 x 480 (the recorded size) with the OpenCV rational lens (8 coefficients) from
  `cameras.json`. `simscale/rendering/opencv_lens.py` applies it through the RTX
  `OmniLensDistortionOpenCvPinholeAPI` (as d1-isaaclab does); other camera backends render the
  pinhole part. Pinhole residual (`tests/d1/test_d1_wrist_lens.py`): max 4.4 px at the corners,
  median 1.4 px, 0.2 px within 100 px of the centre.
- **Grasp hold.** Default `kwargs.hold: weld`: a fixed joint engaged on the judge's closed pinch
  of the grip bar after 0.5 s, released on jaw open or set-down (`kwargs.weld_release`); the
  judge counts the weld as contact, as in the served twin. `hold: contact` leaves it to friction.
- **Converter on real episodes.** Episodes 7 (624 frames) and 12 (927 frames): arm columns
  bit-identical, gripper map inverts within 1e-6, initial lift 0.115 and neck tilt from the
  recording, and the jaw-command proposal equals the fitted grasp/release frames exactly
  (7: 136/490, 12: 160/779). The reader handles the v3.0 layout (`data/chunk-000/file-NNN.parquet`).
- Data note: action `right_gripper` in `stats.json` has min 0.0, so some episode commands 0.0
  besides 0.70/1.00; episodes 7 and 12 use only 0.70/1.00.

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
  measured points, per gripper model. `D1BimanualEnv.step` clamps J7 targets
  (`wrist_coupling.enforce`, margin 0).
- **Cameras**: SimScale slot `top` = head camera on `head_link` with the d1-jp-202611130002
  extrinsic and D435 intrinsics; `left_wrist`/`right_wrist` on the URDF wrist optical frames with
  the Gemini 305 intrinsics and OpenCV lens. LeRobot keys as recorded (see above).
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
no torch). `python -m pytest tests` -> **57 passed** (46 before the data alignment, 55 before the
GPU-host fixes; the real-episode tests run when a local copy of the recorded episodes is present).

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
| LeRobot schema vs recorded info.json; encoders vs recorded rows (episodes 7, 12) | identical (see above) |
| converter round trip on real episodes 7 and 12 | bit-identical arms; grasp/release frames equal the fitted ones |
| recorded J6/J7 vs stock wrist limit (episodes 7, 12) | 0 of 1,551 frames over, margin >= 45.0 deg |
| pinhole vs Gemini 305 lens | max 4.4 px, median 1.4 px |
| existing SimScale unit tests | the repository has none |

Lift and pour reachability is position-only; the pour hand point is derived from the server
geometry at a 60 deg tilt, not from recorded hand poses. No change of lift or table placement
was needed.

## GPU host (Isaac Sim 6.2.0, Isaac Lab 3.0.0, RTX PRO 6000 Blackwell, measured 2026-12-07)

Step 2 ran; steps 1 and 3 did not.

| check | result |
|---|---|
| smoke (`smoke_d1_env.py`, 60 steps) | `PASS`: 32 joints in the articulation; flanges, head link and right pad vs offline FK 0.000 mm / 0.000 deg; neck error 0.0000 rad; lift 0.1125 m for a 0.115 m target (2.5 mm gravity sag of the PD drive); server base 0.0 mm above the table, tilt 0.00 deg; head and wrist cameras render (mean RGB 202 / 209 / 196) |
| action replay of episodes 7 and 12 (`replay_data.py --diagnostics_only`, weld hold) | episode 12: grasp at frame 177, lift 193, pour over cup 581, into cup and success 623; episode 7: no grasp (the pads reach the grip bar, one pad touches it at up to 4.2 N, then the jaw closes with the bar outside the pads) |

Fixed on the way (each one stopped the run):

- `controller.base` in `d1.yaml` collided with the retired preset name `base` that
  `RobotSpec.controller_gains` rejects; the group is now `planar_base`.
- `opencv_lens.py` imported `isaacsim.core.utils.extensions`, which Isaac Sim 6.2 no longer ships,
  and enabled the lens schema at spawn time, after USD schemas are registered. The launcher now
  passes `--enable omni.usd.schema.omni_lens_distortion` to Kit for every SimScale command, so
  `--kit_args` is no longer needed.
- The head camera's optical frame lies inside the head shell, so the default 1 cm near plane
  rendered the shell (an all-black image). `cameras.<name>.clipping_range` is now read from the
  robot YAML; the D1 head camera uses 0.05-12 m, as d1-isaaclab does.
- The converted HDF5 had no `format_version` attribute, so Isaac Lab's dataset handler read its
  XYZW poses as legacy WXYZ: the robot root turned 180 deg about z and the server spawned on its
  side. The converter now writes `format_version = 1`.
- `replay_data.py --diagnostics_only` assumed YAM's per-arm articulations and `joint1..6` gain
  keys; it now prints the resolved gain groups and reads the whole-body articulation. Diagnostics
  rows now carry the task's stage flags (`stages`).
- `smoke_d1_env.py` printed no traceback on an exception (the Kit shutdown exits first); the lift
  tolerance is 4 mm because the PD lift settles about m g / k = 2.5 mm low.

## Not verified

The YAM regression (step 1); a replay rate over more than two episodes (d1-isaaclab's gate: 17 of
23); annotation and DexMimicGen generation (step 3); the LeRobot writer end to end (schema-driven
features, black fisheye frames, video encoding); whether the OpenCV lens schema changes the
rendered wrist images as calibrated (the images render; distortion was not measured).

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
# metadata and tabular data only, 14 MB (HF token with dataset access; LeRobot v3 packs
# episodes into data/chunk-*/file-*.parquet)
hf download OmakaseAI/coffee-pour-20261127-eyhd --repo-type dataset \
    --revision 34a17dd8d8e68f66cce812eea04042f327de4311 --local-dir runs/coffee_lerobot \
    --include "meta/**" "data/**"
uv run scripts/d1/lerobot_to_simscale_hdf5.py --root runs/coffee_lerobot --episodes 7 12 \
    --joint-order runs/d1_joint_order.json --out runs/d1_src.hdf5
uv run scripts/replay_data.py --task D1-CoffeePour-v0 --dataset_file runs/d1_src.hdf5 \
    --assets_root_path objects --episode_ids 0 1 --replay_mode action \
    --diagnostics_only --diagnostics_dir runs/d1_diag --headless
```

Pass: the smoke prints `PASS` (lift within 4 mm, neck within 0.01 rad, sim vs offline FK
< 1 mm / 0.5 deg, server at rest, cameras render); the replays reach `stage_into_cup` and `success` (d1-isaaclab's replay gate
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
trials succeed under the judge; `uv run scripts/d1/compare_lerobot_schema.py
runs/d1_generated/<dataset>/meta/info.json tests/d1/data/coffee_pour_info.json` prints
`schema identical`; spot-check the generated videos. Full-data wrist check:
`uv run scripts/d1/check_wrist_coupling.py --root <full dataset copy>`.

## Not ported (still YAM-only)

JoyLo/portal teleoperation follower and `teleop_server` (14-value layout), the YAM policy
wrapper, scripted policy and throughput benchmark, sysid, robot-arm material randomization,
`overlays.hold_position`, the mug and charger tasks, and the pot task on D1 (optional, not done).

## Open questions

1. Wrist coupling: the full-dataset check (`check_wrist_coupling.py` on all 115 episodes) is
   still to run; only 2 episodes were copied. If any frame is over, set
   `gripper.models.ag100.wrist_coupling.enforce: false`.
2. `fisheye_g_a`/`fisheye_g_b` are black in generated data: rendering them needs a mount and
   lens calibration of the body fisheyes on d1-jp-202611130002; until then a policy trained on
   mixed data should not use those keys.
3. Neck pan is held constant (-0.0281 rad) while recordings drift -0.038..-0.021 rad; lift and
   neck in `observation.state` are the held pose, not measured from the sim.
4. d1-isaaclab coffee-pour documents disagree with its code and data: pour onset 36.0 deg in the
   README vs 29.5 deg in the server landmarks (used); grasp gap 8-20 mm (README) vs 11-20 mm
   (`scene.json`, used); 98 accepted layouts (README) vs 101 (`episodes.json`); server mass
   0.97 / 0.969 kg vs 0.9776 kg (landmarks, used).
5. Some recorded episodes command `right_gripper` 0.0 (stats min); generated commands use only
   0.70/1.00.
6. Mobile base and lift/neck actuation in the action space (beyond the held pose).
