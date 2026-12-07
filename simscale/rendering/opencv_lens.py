"""OpenCV lens distortion on RTX cameras.

A camera whose robot spec carries ``distortion`` (``brown_conrady_rational``) is
spawned with the RTX ``OmniLensDistortionOpenCvPinholeAPI`` set to its intrinsics
and eight coefficients. The schema is honoured by the Isaac RTX renderer only;
other camera backends render the pinhole part of the same intrinsics.
"""

RATIONAL_COEFFICIENTS = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")


def spawn_opencv_lens_camera(prim_path, cfg, translation=None, orientation=None, *,
                             intrinsics: dict, calib_size: tuple, distortion: dict, **kwargs):
    """Spawn a pinhole camera and apply the OpenCV pinhole lens schema to it."""
    import isaaclab.sim as sim_utils
    from isaacsim.core.utils.extensions import enable_extension
    from pxr import Gf

    if distortion.get("model") != "brown_conrady_rational":
        raise ValueError(f"unsupported lens model {distortion.get('model')!r}")
    enable_extension("omni.usd.schema.omni_lens_distortion")
    prim = sim_utils.spawn_camera(prim_path, cfg, translation, orientation, **kwargs)
    width, height = calib_size
    values = dict(zip(RATIONAL_COEFFICIENTS, distortion["coefficients"]))
    for camera_prim in sim_utils.find_matching_prims(prim_path):
        camera_prim.ApplyAPI("OmniLensDistortionOpenCvPinholeAPI")
        camera_prim.GetAttribute("omni:lensdistortion:model").Set("opencvPinhole")
        prefix = "omni:lensdistortion:opencvPinhole:"
        camera_prim.GetAttribute(prefix + "imageSize").Set(Gf.Vec2i(int(width), int(height)))
        for key in ("fx", "fy", "cx", "cy"):
            camera_prim.GetAttribute(prefix + key).Set(float(intrinsics[key]))
        for key in (*RATIONAL_COEFFICIENTS, "s1", "s2", "s3", "s4"):
            camera_prim.GetAttribute(prefix + key).Set(float(values.get(key, 0.0)))
    return prim
