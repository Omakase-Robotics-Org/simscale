"""Construct registered manipulation environments after launching Isaac Lab."""

import os

import gymnasium as gym

import simscale.envs.tasks  # (side-effect: registers task gym envs)
import simscale.envs.mimic  # (side-effect: registers MimicGen gym envs)
from simscale.configs import VALID_MODES, get_task_config, object_randomization_from_config
from simscale.configs.appearance import resolve_material_stages


def create_task_environment(
    task_name: str,
    assets_instance_paths: dict[str, str],
    objects_randomization: dict[str, dict] | None = None,
    init_joint_pos_randomization: float | None = None,
    mode: str = "teleoperation",
    enable_pose_schedule: bool = False,
    observation_modalities: list[str] | None = None,
    enable_self_collisions: bool = False,
    num_envs: int | None = None,
    device: str | None = None,
    timeout_steps: int | None = None,
    hdf5_output_file: str | None = None,
    lerobot_output_root: str | None = None,
    enable_camera_rendering: bool | None = None,
    render_antialiasing_mode: str | None = None,
    enable_domain_randomization: bool = False,
    hdris_path: str | None = None,
    materials_path: str | None = None,
    material_replacement: bool | None = None,
    material_properties: bool | None = None,
    use_unseen_materials: bool = False,
    discard_first_n_frames: int = 0,
    discard_last_n_frames: int = 0,
    task_description: str | None = None,
    enable_gripper_grasp_clamp: bool = False,
    enable_grasp_ray_viz: bool = True,
    *,
    camera_renderer: str | None = None,
    render_profile: str | None = None,
    ovrtx_product_layout: str | None = None,
    config_overrides: dict | None = None,
    **task_specific_kwargs,
):
    """Build the registered task with the selected assets and mode-specific settings.

    Launch the simulator before importing this module. The returned environment
    accepts batched actions on its simulation device. Close it before closing Kit.

    Args:
        task_name: Registered Gymnasium ID, such as ``PutPotOnCooktop-v0``.
        assets_instance_paths: Scene role to USD instance directory, e.g. ``{"pot":
            "/data/Pot/pot_01", "cooktop": "/data/Cooktop/stove_01"}``.
        objects_randomization: Per-role reset ranges. Supply either ``region_size``
            (full XY spawn region, including the object footprint) or ``position_range``
            (maximum XY displacement of the center). Both use meters.
            ``orientation_range`` is the maximum yaw offset in radians.
            Omit to use the ranges from the task YAML.
        init_joint_pos_randomization: Maximum reset perturbation per arm joint, in radians.
            Omit to use the task setting.
        mode: One of ``teleoperation``, ``replay``, ``mimicgen``, or ``evaluation``.
        enable_pose_schedule: Use the task's fixed sequence of object poses.
            Teleoperation advances the sequence when the operator saves a demo.
        observation_modalities: Requested policy observations. Supported names are
            ``rgb``, ``depth``, ``background_mask``, and ``proprioception``.
        enable_self_collisions: Enable robot self-collisions.
        num_envs: Number of parallel environments. Replay defaults to one.
            Other modes use the task configuration.
        device: Simulation device, e.g. ``cpu`` or ``cuda:0``. Omit for the mode default.
        timeout_steps: Episode time limit in control steps. Replay and MimicGen
            manage the end of each demonstration separately.
        hdf5_output_file: Output path for generated state and action trajectories.
        lerobot_output_root: Output directory for generated LeRobot episodes.
        enable_camera_rendering: Create render products for observations or recording.
            Image observations in replay or evaluation require render products.
        render_antialiasing_mode: Override the sensor antialiasing mode, e.g. ``FXAA``.
        enable_domain_randomization: Enable appearance changes in replay, MimicGen or evaluation.
        hdris_path: Directory of HDR environment maps for lighting randomization.
        materials_path: MDL replacement library or split directory. The local
            ``assets/materials`` library is used when available.
        material_replacement: Override the task's material replacement setting.
        material_properties: Override the task's shader property randomization setting.
        use_unseen_materials: Select the held-out split of a material library in evaluation.
        discard_first_n_frames: Frames to trim from the start of each LeRobot episode.
        discard_last_n_frames: Frames to trim from the end of each LeRobot episode.
        task_description: Instruction stored with generated LeRobot episodes.
        enable_gripper_grasp_clamp: Limit additional jaw closure after a detected grasp.
        enable_grasp_ray_viz: Draw the inter-finger grasp ray in the teleoperation viewport.
        camera_renderer: Camera backend. Omit to inherit the simulation session's renderer.
        render_profile: OVRTX or Newton image profile. Omit to inherit the session profile.
        ovrtx_product_layout: OVRTX camera batching (``auto``, ``combined``, or ``separate``).
        config_overrides: Settings merged over the task, variant and mode YAML.
        **task_specific_kwargs: Arguments for the task factory, e.g. ``pick_by_two_hands``
            for the pot task. Explicit arguments override the task's ``kwargs`` block.

    Returns:
        The unwrapped Isaac Lab task environment.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}. Choose from {VALID_MODES}.")

    resolved_config = get_task_config(task_name, mode, config_overrides)

    if mode == "replay":
        num_envs = 1 if num_envs is None else num_envs
        timeout_steps = None

    env_kwargs = {
        'assets_instance_paths': assets_instance_paths,
        'mode': mode,
        'enable_pose_schedule': enable_pose_schedule,
        'observation_modalities': observation_modalities or [],
        'enable_self_collisions': enable_self_collisions,
        'num_envs': num_envs,
        'device': device,
        'timeout_steps': timeout_steps,
        'env_name': task_name,
        'enable_gripper_grasp_clamp': enable_gripper_grasp_clamp,
        'enable_grasp_ray_viz': enable_grasp_ray_viz,
        'render_antialiasing_mode': render_antialiasing_mode,
        'camera_renderer': camera_renderer,
        'render_profile': render_profile,
        'ovrtx_product_layout': ovrtx_product_layout,
        'resolved_config': resolved_config,
    }
    if init_joint_pos_randomization is not None:
        env_kwargs['init_joint_pos_randomization'] = init_joint_pos_randomization

    # Teleoperation records with the source appearance. Other modes can request
    # randomization, with explicit material settings overriding task defaults.
    mats = resolved_config.get('domain_randomization', {}).get('materials', {})
    if objects_randomization is None:
        objects_randomization = object_randomization_from_config(resolved_config)
    material_randomization = False
    replacement_enabled = properties_enabled = False
    if mode != "teleoperation" and enable_domain_randomization:
        replacement_requested = material_replacement
        if replacement_requested is None:
            replacement_requested = (mats.get('replacement') or {}).get('enabled')
        if replacement_requested is not False and materials_path is None:
            import simscale
            default_mat_dir = os.path.abspath(os.path.join(os.path.dirname(simscale.__file__), '..', 'assets', 'materials'))
            if os.path.isdir(default_mat_dir):
                materials_path = default_mat_dir
        replacement_enabled, properties_enabled = resolve_material_stages(
            mats, material_replacement, material_properties, materials_path is not None)
        if replacement_enabled and not materials_path:
            raise ValueError('Material replacement requires --materials_path or local assets/materials/.')
        material_randomization = replacement_enabled or properties_enabled
        print(f'[INFO] Appearance stages: replacement={replacement_enabled}, properties={properties_enabled}, lighting={hdris_path is not None}')

    if mode != "teleoperation":
        env_kwargs['enable_domain_randomization'] = enable_domain_randomization
        env_kwargs['hdris_path'] = hdris_path
        env_kwargs['materials_dir'] = materials_path
        env_kwargs['material_randomization'] = material_randomization
        env_kwargs['material_replacement'] = replacement_enabled
        env_kwargs['material_properties'] = properties_enabled
        if mode == "evaluation":
            env_kwargs['use_unseen_materials'] = use_unseen_materials

    if mode in ["replay", "mimicgen"]:
        env_kwargs['discard_first_n_frames'] = discard_first_n_frames
        env_kwargs['discard_last_n_frames'] = discard_last_n_frames
    if mode in ["replay", "evaluation"] and enable_camera_rendering is not None:
        env_kwargs['enable_camera_rendering'] = enable_camera_rendering

    if mode == "mimicgen":
        if hdf5_output_file:
            env_kwargs['hdf5_output_file'] = hdf5_output_file
        if lerobot_output_root:
            env_kwargs['lerobot_output_root'] = lerobot_output_root
        env_kwargs['enable_camera_rendering'] = (
            bool(lerobot_output_root) if enable_camera_rendering is None
            else enable_camera_rendering
        )
        # Disable timeout for data generation (MimicGen handles episode length)
        env_kwargs['timeout_steps'] = None
        env_kwargs['data_generation'] = True
        if task_description:
            env_kwargs['task_description'] = task_description
            print(f"[INFO] Task description for multi-task training: {task_description}")

    env_kwargs.update(task_specific_kwargs)

    # Object randomization. Each object sets its XY range in ONE of two modes:
    #   region_size  -> bounding box; config subtracts the (yaw-swept) object half-extent
    #   position_range -> direct +/- distance for the center (no size subtraction)
    # Asset size (asset_size.json) is loaded only for bounding-box mode.
    if objects_randomization is not None:
        from simscale.utils.assets import load_asset_size
        objects_rand_tuple = {}
        for obj_name, rand_params in objects_randomization.items():
            region_size = rand_params.get('region_size')
            position_range = rand_params.get('position_range')
            assert (region_size is None) != (position_range is None), (
                f"Object '{obj_name}' must set exactly one of 'region_size' (bounding box) or "
                f"'position_range' (direct +/- distance) under randomization")
            assert 'orientation_range' in rand_params, f"Missing 'orientation_range' for randomizing object '{obj_name}'"

            asset_sx, asset_sy = 0.0, 0.0
            if region_size is not None:
                asset_path = assets_instance_paths.get(obj_name)
                if asset_path:
                    size_info = load_asset_size(asset_path)
                    if size_info and 'size' in size_info:
                        asset_sx = size_info['size'].get('x', 0.0)
                        asset_sy = size_info['size'].get('y', 0.0)
                    else:
                        print(f"[WARNING] No asset_size.json for {obj_name}, treating object size as (0, 0)")

            objects_rand_tuple[obj_name] = (
                tuple(region_size) if region_size is not None else None,
                (asset_sx, asset_sy),
                rand_params['orientation_range'],
                tuple(position_range) if position_range is not None else None,
            )
        env_kwargs['objects_randomization'] = objects_rand_tuple

    task_env = gym.make(task_name, **env_kwargs)
    return task_env.unwrapped
