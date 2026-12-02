"""Fit simulation kp/kd to timestamped real YAM recordings using Isaac Lab 3.

Use ``--task yam`` for the shared arm settings, or select a manipulation task to
inherit its physics and controller. Each input NPZ produces fitted gains, real
and simulated traces, an overlay, and a JSON report. A task and arm selection also
exports a controller profile for replay, annotation, or generation.

See “Robot dynamics alignment” in the README for a recording example.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from simscale.sysid.numerics import fit_lm, prepare_recording, spectral_residual


def parse_args():
    """Parse the offline fitter's input, numerical, and simulator settings."""
    from simscale.envs.launcher import add_simulation_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real_npzs", nargs="+", default=[])
    parser.add_argument("--output_dir", required=True, help="New directory for fits, traces, and plots")
    parser.add_argument("--task", choices=("yam", "pot", "mug", "drawer"),
                        help="yam: general arm fitting; pot/mug/drawer: inherit task settings")
    parser.add_argument("--arm_side", choices=("left", "right"))
    parser.add_argument("--task_mode", choices=("replay", "teleoperation", "mimicgen", "evaluation"), default="replay")
    parser.add_argument("--task_profile", help="Optional JSON overrides for --task pot, mug, or drawer")
    parser.add_argument("--physics_hz", type=float,
                        help="Integration rate; yam defaults to shared settings, other tasks require a matching rate")
    parser.add_argument("--control_hz", type=float, default=120, help="Scoring rate; recorded command timestamps are retained")
    parser.add_argument("--trim_start", type=int, default=30, help="Scoring samples omitted from the beginning")
    parser.add_argument("--trim_end", type=int, default=30)
    parser.add_argument("--max_seconds", type=float, default=0)
    parser.add_argument("--lm_iters", type=int, default=25)
    parser.add_argument("--evaluate_dir", help="Evaluate saved gains without optimizing")
    parser.add_argument("--test", action="store_true", help="Check gain writes and reset/batch determinism")
    add_simulation_args(parser)
    parser.set_defaults(device="cuda:0", headless=True)
    args = parser.parse_args()
    if args.task and not args.arm_side:
        parser.error("--task requires --arm_side")
    if args.task_profile and args.task not in ("pot", "mug", "drawer"):
        parser.error("--task_profile requires --task pot, mug, or drawer")
    if not args.task and args.physics_hz is None:
        parser.error("Specify --task or an explicit --physics_hz")
    if not args.test and not args.real_npzs:
        parser.error("Supply --real_npzs or --test")
    if args.enable_cameras:
        parser.error("The free-air fitter does not render cameras")
    if args.lm_iters < 1 or args.control_hz <= 0 or not np.isfinite(args.control_hz):
        parser.error("Use positive scoring rate and iteration count")
    return args


def fixture(args):
    """Build the general YAM fixture or inherit a manipulation task's settings."""
    if args.task in (None, "yam"):
        from simscale.sysid.task_settings import resolve_robot_settings

        sim, arm, spec, metadata = resolve_robot_settings(args.arm_side, args.device, args.physics_hz)
    else:
        from simscale.configs.profile import load_task_profile
        from simscale.sysid.task_settings import resolve_task_settings

        profile = load_task_profile(Path(args.task_profile)) if args.task_profile else {}
        overrides = profile.get("config_overrides")
        sim, arm, spec, metadata = resolve_task_settings(
            args.task, args.arm_side, args.device, args.task_mode, overrides)
        if profile:
            metadata["profile"] = profile
        if args.physics_hz is not None and not np.isclose(args.physics_hz, 1 / sim.dt):
            raise ValueError("--physics_hz disagrees with the resolved task configuration")
    metadata["gravity_disabled"] = spec.disable_gravity
    return sim, arm, metadata


def check_rollout(rollout, args):
    """Verify effective per-environment gains and deterministic reset timing."""
    t = np.arange(int(3 * args.control_hz)) / args.control_hz
    q = np.zeros((len(t), 6))
    q[:, 1], q[:, 2] = 1.0472 + 0.15 * np.sin(2 * np.pi * t), 1.0472
    record = prepare_recording(dict(t=t, q=q, q_des=q, qd=np.zeros_like(q)),
                               args.control_hz, 1 / rollout.dt)
    base = np.r_[80, 80, 80, 40, 10, 10, 5, 5, 5, 1.5, 1.5, 1.5]
    gains = np.tile(base, (2, 1))
    gains[1, 1] *= 0.1
    qs, _ = rollout(gains, record)
    repeated, _ = rollout(gains, record)
    duplicate, _ = rollout(np.tile(base, (rollout.num_envs, 1)), record)
    errors = np.degrees(np.max(np.abs(q[:, 1] - qs[:, :, 1]), axis=1))
    result = dict(tracking_error_deg=errors.tolist(), repeat_error=float(np.max(np.abs(qs - repeated))),
                  batch_error=float(np.max(np.abs(duplicate - duplicate[0]))))
    if errors[1] < errors[0] + 1 or max(result["repeat_error"], result["batch_error"]) > 1e-5:
        raise RuntimeError(f"Rollout validation failed: {result}")
    return result


def fit_recording(path, args, rollout, task_metadata, output):
    """Optimize one recording and save gains, baselines, provenance, and overlays."""
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    if "complete" in data and not bool(data["complete"]):
        raise ValueError(f"Recording was interrupted: {path}")
    if args.arm_side and str(data.get("side", "")) != args.arm_side:
        raise ValueError("Recording side must match --arm_side")
    recording = prepare_recording(data, args.control_hz, 1 / rollout.dt,
                                  args.trim_start, args.trim_end, args.max_seconds)
    kp, kd = np.asarray(data["kp"]), np.asarray(data["kd"])
    if kp.shape != (6,) or kd.shape != (6,) or not np.isfinite(np.r_[kp, kd]).all() or np.any(np.r_[kp, kd] <= 0):
        raise ValueError("Recording must include six positive, finite kp and kd values")
    base = np.r_[kp, kd]
    score = recording["score"]

    def residual(ratios):
        qs, qds = rollout(np.atleast_2d(ratios) * base, recording)
        values = np.array([spectral_residual(q[score], qd[score], recording["q"][score], recording["qd"][score])
                           for q, qd in zip(qs, qds)])
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite simulation residual; inspect the recording and model")
        return values

    tag = Path(path).stem
    if args.evaluate_dir:
        with np.load(Path(args.evaluate_dir) / f"{tag}_fit.npz", allow_pickle=False) as saved:
            ratios = np.r_[saved["kp"], saved["kd"]] / base
        r = residual(ratios[None])[0]
        cost, history = float(0.5 * r @ r), []
    else:
        ratios, cost, history = fit_lm(residual, np.ones(12), args.lm_iters,
            report=lambda row: print(f"{tag}: iteration {row['iteration']} cost={row['cost']:.7f}", flush=True))
    fitted = ratios * base
    candidates = np.vstack([np.r_[rollout.default_kp, rollout.default_kd], base, fitted])
    qs, qds = rollout(candidates, recording)
    metrics = {}
    for index, name in enumerate(("repo_defaults", "real_gains", "fitted")):
        metrics[name] = dict(position_rmse_deg=np.degrees(np.sqrt(np.mean(
            (qs[index, score] - recording["q"][score])**2, axis=0))).tolist(),
            velocity_rmse=np.sqrt(np.mean((qds[index, score] - recording["qd"][score])**2, axis=0)).tolist())
    model_path = Path(rollout.arm.cfg.spawn.usd_path)
    report = dict(input=str(Path(path).resolve()), input_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                  arguments=vars(args), physics_hz=1 / rollout.dt, kp=fitted[:6].tolist(), kd=fitted[6:].tolist(),
                  task_settings=task_metadata, metrics=metrics, cost=cost, history=history,
                  bound_parameters=np.flatnonzero((ratios <= 0.10001) | (ratios >= 9.9999)).tolist(),
                  model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(), model=str(model_path),
                  arm_properties=rollout.metadata(),
                  timing="State assumed near host dispatch timestamps; motor acquisition/application delay is unmeasured.")
    (output / f"{tag}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(output / f"{tag}_fit.npz", kp=fitted[:6], kd=fitted[6:], cost=cost)
    np.savez_compressed(output / f"{tag}_traces.npz", t=recording["t"], q_real=recording["q"],
                        qd_real=recording["qd"], q_sim=qs, qd_sim=qds, score_start=score.start, score_stop=score.stop)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for joint, ax in enumerate(axes.flat):
        ax.plot(recording["t"], np.degrees(recording["q"][:, joint]), label="Real")
        ax.plot(recording["t"], np.degrees(qs[2, :, joint]), "--", label="Fitted simulation")
        ax.set(title=f"joint{joint + 1}", xlabel="Time (s)", ylabel="Position (deg)")
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(output / f"{tag}_overlay.png", dpi=120)
    plt.close(fig)
    print(f"{tag}: fitted kp={fitted[:6].tolist()}, kd={fitted[6:].tolist()}", flush=True)
    print("Joint   Default RMSE (deg)   Fitted RMSE (deg)")
    for joint in range(6):
        print(f"{joint + 1:5d}   {metrics['repo_defaults']['position_rmse_deg'][joint]:18.4f}   "
              f"{metrics['fitted']['position_rmse_deg'][joint]:17.4f}")
    print(f"Review: {output / f'{tag}_overlay.png'}\nReport: {output / f'{tag}_report.json'}")
    if args.task and args.arm_side:
        controller = {f"joint{joint + 1}": dict(stiffness=float(fitted[joint]), damping=float(fitted[joint + 6]))
                      for joint in range(6)}
        profile = dict(config_overrides=dict(robot=dict(arms={args.arm_side: dict(controller=controller)})))
        profile_path = output / f"{tag}_task_profile.json"
        profile_path.write_text(json.dumps(profile, indent=2) + "\n")
        print(f"Simulation controller profile: {profile_path}")
        print("Pass this file as --task_profile to replay or generation, "
              "or merge its per-arm controller into the task YAML. No task settings were changed.")


def main():
    """Launch the simulator for one bounded offline fitting session."""
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    if len({Path(path).stem for path in args.real_npzs}) != len(args.real_npzs):
        raise ValueError("Input recording basenames must be unique")
    from simscale.envs.launcher import launch_app

    app = launch_app(args)
    try:
        from simscale.sysid.isaaclab import ArmRollout

        sim, arm, task_metadata = fixture(args)
        rollout = ArmRollout(sim, arm)
        (output / "task_settings.json").write_text(json.dumps(task_metadata, indent=2) + "\n")
        if args.test:
            result = check_rollout(rollout, args)
            (output / "rollout_check.json").write_text(json.dumps(result, indent=2) + "\n")
            print(f"ROLLOUT_CHECK_PASSED: {result}", flush=True)
        else:
            for path in args.real_npzs:
                fit_recording(path, args, rollout, task_metadata, output)
    finally:
        app.close()


if __name__ == "__main__":
    main()
