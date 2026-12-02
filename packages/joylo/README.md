# JoyLo Teleoperation for YAM Bimanual Setup

JoyLo is a teleoperation system for controlling YAM bimanual arms in Isaac Lab simulation using Nintendo JoyCon controllers and Dynamixel motors. It uses passive leader arms to measure six joint angles per side, and JoyCon buttons to control the simulated grippers. [BEHAVIOR-1K JoyLo](https://behavior.stanford.edu/behavior_components/joylo.html)

## Hardware Setup

### 1. JoyLo Assembly

JoyLo uses passive GELLO-style leader arms. Assemble each arm by following the **Yam Passive** section of the [GELLO assembly guide](https://docs.google.com/document/d/1bdvqPiW4jI5PJm6aIFizhcTuyVJZGEIgqbJe92IoyaM/edit?tab=t.0#heading=h.afxeyqlq5k6g), with one change: replace the GELLO gripper link with the JoyLo gripper link.

Print the JoyLo arm links from the [YAM passive arm meshes](yam_passive_gello_small).

### 2. JoyCon Configuration & Connection

Configure and pair the Nintendo JoyCon controllers:

1. [Nintendo JoyCon Configuration](https://github.com/StanfordVL/BEHAVIOR-1K/tree/main/joylo#2-nintendo-joycon-configuration) — set up the udev rules so Linux recognizes the JoyCons.
2. [Connecting JoyCons](https://github.com/StanfordVL/BEHAVIOR-1K/tree/main/joylo#3-connecting-joycons) — pair the JoyCons over Bluetooth.

## Usage

Run the commands from the repository root. The follower runs on the simulation computer. Run calibration and the JoyLo leader on the computer connected to the hardware.

### 1. Calibrate JoyLo Hardware

Use the joint signs and offsets measured for your own arms. If you already have their calibration file, pass its path to `--joint_config` in step 3. To create one, follow the prompts to place the arms in the two reference positions below. This command writes `packages/joylo/configs/joint_config_yam_gello.yaml`.

<p align="center"><img src="../../media/joylo/calibration_pose_1.jpg" width="48%" alt="JoyLo calibration reference pose 1"> <img src="../../media/joylo/calibration_pose_2.jpg" width="48%" alt="JoyLo calibration reference pose 2"></p>

```bash
uv run --project packages/joylo --locked packages/joylo/scripts/calibrate_joints_yam.py \
    --gello-name yam_gello \
    --port /dev/ttyUSB0
```

### 2. Launch Follower (Simulation)

Start the simulated follower. This example uses `TASK_DIR` and `OUT` from the [pot example in Pipeline & Usage](../../README.md#4-pipeline--usage). For your own objects, pass an instance directory for each scene role.

```bash
uv run --locked scripts/launch_follower.py \
    --task PutPotOnCooktop-v0 \
    --asset pot="$TASK_DIR/objects/Pot/cooking_pot_000000" \
    --asset cooktop="$TASK_DIR/objects/Cooktop/induction_cooktop_000000" \
    --port 11333 \
    --demos_per_asset 3 \
    --data_output_dir "$OUT/teleop" \
    --data_output_filename "teleoperation_$(date +%Y%m%d_%H%M%S)" \
    --enable_cameras
```

Add `--enable_pose_schedule` to collect one demonstration per configured spawn pose.
The schedule length sets the demo target. Each save advances to the next pose.
**HOME** resets to the same scheduled pose for another attempt. See `modes.teleoperation.pose_schedule`
in the [task configurations](../../simscale/configs/tasks).

### 3. Launch JoyLo Teleoperation

Then, start the JoyLo leader from a second terminal at the repository root, using its serial port and calibration file.

```bash
uv run --project packages/joylo --locked packages/joylo/scripts/launch_joylo.py \
    --joylo_port /dev/ttyUSB0 \
    --joint_config packages/joylo/configs/joint_config_yam_gello.yaml \
    --port 11333 --enable_recording
```

The leader displays task progress, recording status, and saved demo counts. Set `--server_host` to the simulator’s hostname if it runs on another machine.

JoyLo polls the leader at 100 Hz by default. Gripper travel depends on how long the button is held; the finger target travels the full 47.5 mm in about 0.67 seconds.

## JoyCon Button Controls

![JoyCon button mapping](../../media/joylo/simscale_joycon_mapping.png)

| Button | Function |
| :---: | :---: |
| **ZL** (Left JoyCon, hold) | Close left gripper continuously |
| **ZR** (Right JoyCon, hold) | Close right gripper continuously |
| **L** (Left JoyCon, hold) | Open left gripper continuously |
| **R** (Right JoyCon, hold) | Open right gripper continuously |
| **X** (Right JoyCon) | Start/Save recording (1st press: start, 2nd press: save) |
| **HOME** (Right JoyCon) | Reset task and discard current trajectory |
| **Other buttons** | Unused |

## Record a Demonstration

With both processes running, move the passive leader to position the simulated
arms. Press **X** to capture the current robot and object states and start
recording. Perform the manipulation, then press **X** again to save.
**HOME** discards an in-progress recording and resets the simulated task.
The follower saves the session in a timestamped HDF5 file under `$OUT/teleop`. Set `DEMO` to that file for [replay](../../README.md#42-replay-recorded-states-to-collect-observations).

At each environment step, the follower applies the most recent target it has received for both arms. During recording it stores one action and one resulting scene state per step (30 Hz by default), even when the leader polls faster.
[Leader control loop](joylo/teleop_controller.py), [Follower](../../scripts/launch_follower.py)

## Citation

This implementation is based on the BEHAVIOR Robot Suite (BRS) JoyLo system:

```bibtex
@inproceedings{jiang2025brs,
    title={{BEHAVIOR} Robot Suite: Streamlining Real-World Whole-Body Manipulation for Everyday Household Activities},
    author={Yunfan Jiang and Ruohan Zhang and Josiah Wong and Chen Wang and Yanjie Ze and Hang Yin and Cem Gokmen and Shuran Song and Jiajun Wu and Li Fei-Fei},
    booktitle={9th Annual Conference on Robot Learning},
    year={2025},
    url={https://openreview.net/forum?id=v2KevjWScT}
}
```

**Acknowledgments**: This work builds upon the [BEHAVIOR Robot Suite](https://behavior-robot-suite.github.io/) which first proposed JoyLo for whole-body teleoperation.
