"""Baseline-relative appearance variation on original or replacement materials.

Shader graphs and textures remain intact. Material instances are private to each
object/environment; all values are resampled from cached baselines, never from
last episode's edits. Unsupported shader graphs fail explicitly.
"""
from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


class MaterialPropertyRandomizer:
    """Sample shader properties on material instances owned by each scene object."""
    def __init__(self, stage, cfg):
        self.stage, self.cfg = stage, cfg
        self._baselines = {}
        self._clones = {}
        self._owners = {}
        self._shaders = {}
        self._roughness_bounds = {}
        self.last_samples = {}
        self._mdl_defaults = {}
        self._texture_cache = tempfile.TemporaryDirectory(prefix="simscale_roughness_")

    def clone_material(self, source, owner):
        """Reference a pristine material into an object-private visual namespace."""
        if self._owners.get(source) == owner:
            return source
        key = (owner, source)
        if key not in self._clones:
            digest = hashlib.sha256((owner+'|'+source).encode()).hexdigest()[:24]
            path = '/World/Looks/PropertyVariants/m_'+digest
            mat = UsdShade.Material.Define(self.stage, path)
            mat.GetPrim().GetReferences().AddInternalReference(source)
            self._clones[key] = path
            self._owners[path] = owner
        return self._clones[key]

    def _bound_materials(self, root):
        """Respect subsets and purpose bindings, without editing live body roots."""
        owner = str(root.GetPath())
        paths = set()
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not (prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Subset)):
                continue
            if prim.IsA(UsdGeom.Gprim):
                im = UsdGeom.Imageable(prim)
                if im.ComputeVisibility() == UsdGeom.Tokens.invisible or im.ComputePurpose() == UsdGeom.Tokens.guide:
                    continue
            for purpose in (UsdShade.Tokens.allPurpose, UsdShade.Tokens.full, UsdShade.Tokens.preview):
                mat, rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)
                if not mat:
                    continue
                path = str(mat.GetPath())
                # Materials within this object are already isolated by the env's
                # USD namespace. Global library materials need a private instance.
                if not mat.GetPath().HasPrefix(root.GetPath()) and self._owners.get(path) != owner:
                    cloned = self.clone_material(path, owner)
                    from .events import _prim_carries_physics
                    binding_owner = rel.GetPrim() if rel else None
                    if (binding_owner and binding_owner.GetPath().HasPrefix(root.GetPath())
                            and not binding_owner.IsInstanceProxy() and not _prim_carries_physics(binding_owner)):
                        rel.SetTargets([Sdf.Path(cloned) if t == mat.GetPath() else t for t in rel.GetTargets()])
                    elif not prim.IsInstanceProxy() and not _prim_carries_physics(prim):
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                            UsdShade.Material(self.stage.GetPrimAtPath(cloned)),
                            UsdShade.Tokens.strongerThanDescendants, purpose)
                    else:
                        raise ValueError(f'Cannot isolate material on physics/instance prim {prim.GetPath()}')
                    effective, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(purpose)
                    if not effective or str(effective.GetPath()) != cloned:
                        raise ValueError(f'Inherited strong material binding prevents isolation: {prim.GetPath()}')
                    path = cloned
                paths.add(path)
        return sorted(paths)

    def _base(self, sh, key, default):
        name = str(sh.GetPath())+'/inputs:'+key
        if name not in self._baselines:
            inp = sh.GetInput(key)
            value = inp.Get() if inp else None
            defaults = self._read_mdl_defaults(sh)
            self._baselines[name] = defaults.get(key, default) if value is None else value
        return self._baselines[name]

    def _read_mdl_defaults(self, sh):
        """Read constants in the library's OmniPBR preset wrappers.

        MDL preset defaults are not necessarily authored as USD inputs. These
        simple NVIDIA presets export OmniPBR(*); arbitrary MDL code is rejected.
        """
        asset = sh.GetPrim().GetAttribute('info:mdl:sourceAsset').Get()
        if not asset:
            return {}
        path = asset.resolvedPath or asset.path
        if path not in self._mdl_defaults:
            defaults = {}
            if Path(path).is_file():
                source = Path(path).read_text()
                if re.search(r'=\s*(?:::)?OmniPBR\s*\(', source):
                    for key in ('reflection_roughness_constant', 'reflection_roughness_texture_influence',
                                'metallic_constant', 'specular_level'):
                        match = re.search(r'\b'+key+r'\s*:\s*([-+0-9.eE]+)f?\s*[,)]', source)
                        if match:
                            defaults[key] = float(match[1])
                    match = re.search(r'\bdiffuse_tint\s*:\s*color\(([^)]+)\)', source)
                    if match:
                        values = [float(v.strip().rstrip('f')) for v in match[1].split(',')]
                        defaults['diffuse_tint'] = tuple(values*3 if len(values) == 1 else values)
                    match = re.search(r'\benable_ORM_texture\s*:\s*(true|false)', source)
                    if match:
                        defaults['enable_ORM_texture'] = match[1] == 'true'
                    for key in ('ORM_texture', 'reflectionroughness_texture'):
                        match = re.search(r'\b'+key+r'\s*:\s*texture_2d\(\s*"([^"]+)"', source)
                        if match:
                            defaults[key] = Sdf.AssetPath(str((Path(path).parent/match[1]).resolve()))
                    defaults['_omnipbr_preset'] = True
            self._mdl_defaults[path] = defaults
        return self._mdl_defaults[path]

    def _omnipbr_roughness(self, sh, offset):
        """Offset actual roughness, including packed ORM, retaining AO/metalness."""
        base = self._base(sh, 'reflection_roughness_constant', .5)
        influence = self._base(sh, 'reflection_roughness_texture_influence', 0.)
        orm = self._base(sh, 'enable_ORM_texture', False)
        key = 'ORM_texture' if orm else 'reflectionroughness_texture'
        asset = self._base(sh, key, None)
        if not influence or not asset or not asset.path:
            value = float(np.clip(base+offset, *self.cfg.roughness_clamp))
            self._set(sh, 'reflection_roughness_constant', Sdf.ValueTypeNames.Float, value)
            return
        from PIL import Image
        filename = asset.resolvedPath or asset.path
        if not Path(filename).is_file():
            raise ValueError(f'Cannot read roughness map: {filename}')
        # Quantize only the cached 8-bit texture edit, bounding the number of
        # derived maps per source. The original maps are never overwritten.
        offset = round(offset*255)/255
        digest = hashlib.sha256(repr((filename, base, influence, offset, orm,
                                      self.cfg.roughness_clamp)).encode()).hexdigest()
        target = Path(self._texture_cache.name)/(digest+'.png')
        if not target.exists():
            with Image.open(filename) as im:
                pixels = np.asarray(im).copy()
            if pixels.dtype != np.uint8:
                raise ValueError(f'Unsupported roughness image encoding: {filename}')
            if pixels.ndim == 2:
                pixels = np.repeat(pixels[..., None], 3, axis=-1)
            channel = 1 if orm else 0
            rough = (1-influence)*base + influence*pixels[..., channel]/255 + offset
            rough = np.round(np.clip(rough, *self.cfg.roughness_clamp)*255).astype(np.uint8)
            if orm:
                pixels[..., 1] = rough
            else:
                pixels[..., :3] = rough[..., None]
            Image.fromarray(pixels).save(target)
        self._set(sh, key, Sdf.ValueTypeNames.Asset, Sdf.AssetPath(str(target)))
        self._set(sh, 'reflection_roughness_texture_influence', Sdf.ValueTypeNames.Float, 1.)

    def cleanup(self):
        """Release the texture cache used by this randomizer."""
        self._texture_cache.cleanup()

    def _set(self, sh, key, typ, value):
        (sh.GetInput(key) or sh.CreateInput(key, typ)).Set(value)

    def _texture(self, sh, key):
        inp = sh.GetInput(key)
        if not inp or not inp.HasConnectedSource():
            return None
        source, _, _ = inp.GetConnectedSource()
        tex = UsdShade.Shader(source.GetPrim())
        if tex.GetIdAttr().Get() != 'UsdUVTexture':
            raise ValueError(f'Unsupported connected {key} graph: {sh.GetPath()}')
        return tex

    def _material_shaders(self, path):
        if path not in self._shaders:
            mat = UsdShade.Material(self.stage.GetPrimAtPath(path))
            result = []
            # Follow active surface outputs, rather than editing unused shaders.
            for context in ('mdl', ''):
                sh, _, _ = mat.ComputeSurfaceSource(context)
                if not sh or any(str(s.GetPath()) == str(sh.GetPath()) for s, _ in result):
                    continue
                sid = sh.GetIdAttr().Get()
                mdl = sh.GetPrim().GetAttribute('info:mdl:sourceAsset').Get()
                if sid == 'UsdPreviewSurface':
                    kind = 'preview'
                elif mdl and (Path(mdl.path).stem in ('OmniPBR', 'OmniPBR_ClearCoat') or
                              self._read_mdl_defaults(sh).get('_omnipbr_preset')):
                    kind = 'omnipbr'
                else:
                    raise ValueError(f'Material property randomization has no adapter for {sh.GetPath()} ({mdl or sid})')
                result.append((sh, kind))
            if not result:
                raise ValueError(f'No supported surface shader on {path}')
            self._shaders[path] = result
        return self._shaders[path]

    def _mapped_roughness(self, tex, offset):
        # UVTexture has affine scale/bias, but no portable clamp output. Check
        # actual bounds first so a complex map is never silently mis-randomized.
        key = str(tex.GetPath())
        scale = np.array(self._base(tex, 'scale', (1.,)*4), dtype=float)
        bias = np.array(self._base(tex, 'bias', (0.,)*4), dtype=float)
        if key not in self._roughness_bounds:
            from PIL import Image
            asset = tex.GetInput('file').Get()
            if not asset or not asset.resolvedPath or tex.GetInput('sourceColorSpace').Get() != 'raw':
                raise ValueError(f'Expected a local raw roughness texture: {key}')
            with Image.open(asset.resolvedPath) as im:
                values = np.asarray(im)
                if values.dtype != np.uint8:
                    raise ValueError(f'Unsupported roughness image encoding: {key}')
                values = values.astype(float)/255.
            if values.ndim == 2:
                values = np.repeat(values[..., None], 3, axis=-1)
            values = values[..., :3]*scale[:3]+bias[:3]
            self._roughness_bounds[key] = (float(values.min()), float(values.max()))
        lo, hi = self._roughness_bounds[key]
        clamp_lo, clamp_hi = self.cfg.roughness_clamp
        if abs(hi-lo) < 1e-6:
            offset = float(np.clip(lo+offset, clamp_lo, clamp_hi)-lo)
        elif lo+offset < clamp_lo or hi+offset > clamp_hi:
            raise ValueError(f'Mapped roughness needs a clamp adapter: {key}')
        bias[:3] += offset
        self._set(tex, 'bias', Sdf.ValueTypeNames.Float4, Gf.Vec4f(*bias))

    def apply(self, root):
        """Sample appearance parameters and apply them to materials beneath the root prim."""
        owner = str(root.GetPath())
        # np.random is seeded by the environment's existing reset seed handling.
        p = dict(tint_rgb=np.random.uniform(*self.cfg.base_color_multiplier, size=3).tolist(),
                 roughness_offset=float(np.random.uniform(*self.cfg.roughness_offset)),
                 specular_multiplier=float(np.random.uniform(*self.cfg.specular_multiplier)),
                 ior=float(np.random.uniform(*self.cfg.ior_range)))
        material_paths = self._bound_materials(root)
        if not material_paths:
            raise ValueError(f'No bound visual materials below {owner}')
        for path in material_paths:
            for sh, kind in self._material_shaders(path):
                tint = np.asarray(p['tint_rgb'])
                delta = p['roughness_offset']
                if kind == 'omnipbr':
                    base_default = (1.,)*3
                    self._set(sh, 'diffuse_tint', Sdf.ValueTypeNames.Color3f,
                              Gf.Vec3f(*(np.asarray(self._base(sh, 'diffuse_tint', base_default))*tint)))
                    self._omnipbr_roughness(sh, delta)
                    if self._base(sh, 'metallic_constant', 0.) == 0:
                        self._set(sh, 'specular_level', Sdf.ValueTypeNames.Float,
                                  float(self._base(sh, 'specular_level', .5)*p['specular_multiplier']))
                else:
                    tex = self._texture(sh, 'diffuseColor')
                    if tex:
                        for key, default in [('scale',(1.,)*4), ('bias',(0.,)*4)]:
                            v = np.asarray(self._base(tex, key, default), dtype=float).copy()
                            v[:3] *= tint
                            self._set(tex, key, Sdf.ValueTypeNames.Float4, Gf.Vec4f(*v))
                    else:
                        self._set(sh, 'diffuseColor', Sdf.ValueTypeNames.Color3f,
                                  Gf.Vec3f(*(np.asarray(self._base(sh, 'diffuseColor', (.18,)*3))*tint)))
                    tex = self._texture(sh, 'roughness')
                    if tex:
                        self._mapped_roughness(tex, delta)
                    else:
                        v = np.clip(self._base(sh, 'roughness', .5)+delta, *self.cfg.roughness_clamp)
                        self._set(sh, 'roughness', Sdf.ValueTypeNames.Float, float(v))
                    metallic = sh.GetInput('metallic')
                    if ((metallic and metallic.HasConnectedSource()) or self._base(sh, 'metallic', 0.) == 0):
                        if self._base(sh, 'useSpecularWorkflow', 0) == 0:
                            self._set(sh, 'ior', Sdf.ValueTypeNames.Float, p['ior'])
                        else:
                            v = np.asarray(self._base(sh, 'specularColor', (.04,)*3))*p['specular_multiplier']
                            self._set(sh, 'specularColor', Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*v))
        self.last_samples[owner] = dict(parameters=p, materials=material_paths)
        return self.last_samples[owner]


class ObjectMaterialLibrary:
    """Keep selected replacement variants private before applying properties."""
    def __init__(self, library, properties, owner):
        self.library, self.properties, self.owner = library, properties, owner

    def get_random_material(self, object_name=None):
        """Select a material and return an instance owned by the current object."""
        path = self.library.get_random_material(object_name=object_name)
        return self.properties.clone_material(path, self.owner) if path else path

    def bind_to_prim(self, *args, **kwargs):
        """Bind the selected material using the underlying stage material library."""
        return self.library.bind_to_prim(*args, **kwargs)
