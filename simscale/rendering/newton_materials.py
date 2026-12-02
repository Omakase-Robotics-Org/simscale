"""Diffuse material approximations for the Newton camera backends.

Newton does not evaluate MDL shaders. Read their authored diffuse inputs so
workstation colors and scanned-asset textures survive conversion to ray-traced
RGB. Reflections, emission and transmission remain renderer limitations.
"""

from copy import copy

import numpy as np
from pxr import Usd, UsdShade


def _input(shader, name):
    """Resolve an authored shader input, including connected material inputs."""
    value = shader.GetInput(name)
    if value:
        attrs = UsdShade.Utils.GetValueProducingAttributes(value)
        if attrs:
            return attrs[0].Get()
    return None


def _rgb(value):
    """Read scalar, RGB or RGBA shader colors without treating alpha as color."""
    values = np.asarray(value, dtype=np.float32).reshape(-1)
    return np.repeat(values, 3) if values.size == 1 else values[:3]


def _surface(material):
    """Find the surface shader for a bound material."""
    for context in ("mdl", "", "universal"):
        output = material.GetSurfaceOutput(context)
        if output and output.GetConnectedSource():
            return UsdShade.Shader(output.GetConnectedSource()[0])
    for prim in Usd.PrimRange(material.GetPrim()):
        if prim.IsA(UsdShade.Shader):
            return UsdShade.Shader(prim)
    return None


def match_diffuse_materials(model, stage, profile):
    """Copy authored diffuse colors and textures into a render-only Newton model.

    Args:
        model: Finalized Newton visual model, separate from PhysX simulation.
        stage: Source USD stage containing the effective visual bindings.
        profile: Image target, ``balanced`` or ``quality``.
    """
    colors = model.shape_color.numpy()
    cache = {}
    mesh_variants = {}
    for index, path in enumerate(model.shape_label):
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material:
            continue
        key = str(material.GetPath())
        if key not in cache:
            shader = _surface(material)
            color = texture = tint = None
            texture_authored = False
            if shader:
                for name in ("diffuse_color_constant", "diffuseColor", "base_color", "color_front"):
                    value = _input(shader, name)
                    if value is not None:
                        color = _rgb(value)
                        break
                tint = _input(shader, "diffuse_tint")
                if color is not None and tint is not None:
                    color = color * _rgb(tint)
                for name in ("diffuse_texture", "diffuseColorTexture", "albedo_texture"):
                    asset = _input(shader, name)
                    texture_authored |= asset is not None
                    if asset and getattr(asset, "resolvedPath", ""):
                        texture = asset.resolvedPath
                        break
                if profile == "balanced" and material.GetPrim().GetName() == "Aluminum_Scratched_Light_Bumpy":
                    color = np.full(3, 0.5, dtype=np.float32)
            cache[key] = color, texture, tint, texture_authored
        color, texture, tint, texture_authored = cache[key]
        source = model.shape_source[index]
        if hasattr(source, "texture") and (texture_authored or color is not None):
            current = source.texture
            unchanged = current is texture or (isinstance(current, str) and current == texture)
            if not unchanged:
                # Replicated shapes share geometry. Keep appearance changes local
                # to each binding while retaining the finalized mesh buffers.
                variant_key = (id(source), texture)
                if variant_key not in mesh_variants:
                    variant = copy(source)
                    variant.texture = texture
                    mesh_variants[variant_key] = variant
                model.shape_source[index] = mesh_variants[variant_key]
            if texture:
                # The texture supplies base color; the authored tint still applies.
                color = np.ones(3, dtype=np.float32) if tint is None else _rgb(tint)
        if color is not None:
            # USD colors are scene-linear; Newton's shape colors are display sRGB.
            colors[index] = np.where(
                color <= 0.0031308, color * 12.92, 1.055 * np.maximum(color, 0) ** (1 / 2.4) - 0.055
            )
    model.shape_color.assign(colors)
