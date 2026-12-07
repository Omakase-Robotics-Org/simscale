"""Size of the Gemini 305 lens distortion the pinhole fallback leaves out.

The RTX renderer applies the OpenCV rational lens from ``d1.yaml``; other camera
backends render the pinhole part. This measures the pixel displacement between
the two for the wrist cameras' recorded 640 x 480 image.
"""

import numpy as np


def distort(spec, name, x, y):
    k1, k2, p1, p2, k3, k4, k5, k6 = spec.camera_distortion(name)["coefficients"]
    r2 = x * x + y * y
    radial = (1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3)
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def test_wrist_lens_residual(spec):
    for name in ("left_wrist", "right_wrist"):
        k = spec.camera_intrinsics(name)
        w, h = spec.intrinsic_resolution
        u, v = np.meshgrid(np.linspace(0, w - 1, 161), np.linspace(0, h - 1, 121))
        x, y = (u - k["cx"]) / k["fx"], (v - k["cy"]) / k["fy"]
        xd, yd = distort(spec, name, x, y)
        disp = np.hypot((xd - x) * k["fx"], (yd - y) * k["fy"])
        r = np.hypot(u - k["cx"], v - k["cy"])
        centre = disp[r < 100].max()
        print(f"{name}: pinhole vs lens, max {disp.max():.1f} px (corner), "
              f"median {np.median(disp):.1f} px, within 100 px of centre {centre:.1f} px")
        assert spec.camera_distortion(name)["model"] == "brown_conrady_rational"
        assert (w, h) == (640, 480)
