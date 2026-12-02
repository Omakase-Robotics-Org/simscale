"""GPU kernels for mounted camera poses and calibrated Newton rays.

Warp quaternions use XYZW order. Ray directions use the USD camera convention:
X points right, Y points up, and the camera looks along negative Z.
"""

import warp as wp


@wp.kernel(enable_backward=False)
def _mounted_camera_poses(
    bodies: wp.array(dtype=wp.transformf),
    parents: wp.array(dtype=wp.int32),
    prefixes: wp.array(dtype=wp.transformf),
    positions: wp.array(dtype=wp.vec3f),
    rotations: wp.array(dtype=wp.quatf),
    output: wp.array2d(dtype=wp.transformf),
    live_positions: wp.array(dtype=wp.vec3f),
    live_rotations: wp.array(dtype=wp.quatf),
):
    i = wp.tid()
    pose = prefixes[i] * wp.transformf(positions[i], rotations[i])
    if parents[i] >= 0:
        pose = bodies[parents[i]] * pose
    output[0, i] = pose
    live_positions[i] = wp.transform_get_translation(pose)
    live_rotations[i] = wp.transform_get_rotation(pose) * wp.quatf(-0.5, 0.5, 0.5, 0.5)


@wp.kernel(enable_backward=False)
def _multisample_rays(intrinsics: wp.array(dtype=wp.mat33f), rays: wp.array4d(dtype=wp.vec3f), near: float):
    """Place deterministic subpixel rays on the calibrated pinhole plane."""
    y, x, sample = wp.tid()
    matrix = intrinsics[0]
    dx = 0.25 + 0.5 * float(sample % 2)
    dy = 0.25 + 0.5 * float(sample if rays.shape[2] == 2 else sample // 2)
    direction = wp.normalize(
        wp.vec3f(
            (float(x) + dx - matrix[0, 2]) / matrix[0, 0],
            -(float(y) + dy - matrix[1, 2]) / matrix[1, 1],
            -1.0,
        )
    )
    rays[y, x, sample, 0] = direction * (near / -direction[2])
    rays[y, x, sample, 1] = direction


@wp.kernel(enable_backward=False)
def _clip_camera_rays(rays: wp.array4d(dtype=wp.vec3f), near: float):
    """Start pinhole rays on the near plane, outside the camera housing."""
    y, x = wp.tid()
    direction = rays[0, y, x, 1]
    rays[0, y, x, 0] = direction * (near / wp.max(-direction[2], 1.0e-6))
