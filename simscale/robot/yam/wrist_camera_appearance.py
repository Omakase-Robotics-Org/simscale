"""Shared YAM wrist-camera appearance, independent of gripper selection."""
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf, Vt


def material(s, root, name, color, roughness, metallic=0.):
    """Define a USD Preview Surface material for the wrist camera housing."""
    m=UsdShade.Material.Define(s,root+'/Looks/WristCamera/'+name)
    sh=UsdShade.Shader.Define(s,str(m.GetPath())+'/Shader');sh.CreateIdAttr('UsdPreviewSurface')
    for key,kind,value in [('diffuseColor',Sdf.ValueTypeNames.Color3f,Gf.Vec3f(*color)),
                           ('roughness',Sdf.ValueTypeNames.Float,roughness),
                           ('metallic',Sdf.ValueTypeNames.Float,metallic)]:
        sh.CreateInput(key,kind).Set(value)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
    return m


def mesh(s,path,vertices,faces,mat):
    """Create a USD mesh from vertices and polygon faces and bind its material."""
    m=UsdGeom.Mesh.Define(s,path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(vertices,dtype=np.float32)))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    m.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def ring(s,path,center,normal,radii,zs,mat,n=64):
    """Build a circular profile around the supplied axis from radii and axial offsets."""
    center=np.asarray(center);normal=np.asarray(normal,dtype=float);normal/=np.linalg.norm(normal)
    u=np.cross(normal,[0,1,0] if abs(normal[1])<.9 else [1,0,0]);u/=np.linalg.norm(u);v=np.cross(normal,u)
    verts=[center+normal*z+r*(u*np.cos(a)+v*np.sin(a)) for r,z in zip(radii,zs) for a in np.arange(n)*2*np.pi/n]
    faces=[]
    for j in range(len(radii)-1):
        for i in range(n):faces.append([j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i])
    return mesh(s,path,verts,faces,mat)


def apply_wrist_camera_appearance(s, root):
    """Apply camera-only visuals under a spawned YAM arm of any gripper type.

    Preserve optical frames, physics, and existing mesh geometry. Lens details
    and fastener positions are reference-guided visual approximations.
    """
    root = str(root).rstrip('/')
    body=root+'/arm/camera_d405'; mount=root+'/arm/camera_mount'
    if not s.GetPrimAtPath(body+'/visuals/camera_d405/camera_d405'):
        raise ValueError(f'No supported YAM wrist camera under {root}')
    # Clean up the previous appearance candidate if it already had a wire.
    for path in [body+'/visuals/ReferenceDetails/PurpleLead',
                 body+'/visuals/ReferenceDetails/StrainRelief',
                 root+'/Looks/WristCamera/PurpleCable']:
        if s.GetPrimAtPath(path):
            s.RemovePrim(path)
            # Referenced prims require an inactive override to remove them.
            if s.GetPrimAtPath(path):
                s.OverridePrim(path).SetActive(False)
    silver=material(s,root,'SatinAluminum',(.58,.59,.60),.29,.82)
    black=material(s,root,'PrintedMount',(.012,.013,.015),.70)
    face=material(s,root,'FaceGlass',(.009,.012,.010),.16)
    ringmat=material(s,root,'LensBezel',(.20,.22,.19),.32,.25)
    lens=material(s,root,'OpticalGlass',(.08,.105,.085),.095,.40)
    iris=material(s,root,'LensInterior',(.003,.006,.008),.24)
    boltmat=material(s,root,'BlackFastener',(.023,.024,.026),.33,.65)
    main=UsdGeom.Mesh(s.GetPrimAtPath(body+'/visuals/camera_d405/camera_d405'))
    UsdShade.MaterialBindingAPI.Apply(main.GetPrim()).Bind(silver)
    v=np.array(main.GetPointsAttr().Get());indices=np.array(main.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);tri=v[indices]
    # CAD's large inset front panel lies at z=-0.07 mm; the rim lies at z=0.
    front=np.all(abs(tri[:,:,2]+.00007)<.000008,axis=1)
    subset=UsdGeom.Subset.Define(s,str(main.GetPath())+'/BlackFrontPanel')
    subset.CreateElementTypeAttr('face');subset.CreateFamilyNameAttr('materialBind');subset.CreateIndicesAttr(np.flatnonzero(front).tolist())
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(face)
    UsdGeom.Subset.SetFamilyType(main,'materialBind','nonOverlapping')
    UsdShade.MaterialBindingAPI.Apply(s.GetPrimAtPath(mount+'/visuals/camera_mount/camera_mount')).Bind(black)
    detail=body+'/visuals/ReferenceDetails';UsdGeom.Xform.Define(s,detail)
    # Approximate reference appearance, not a change to calibrated optical frames.
    for sign,name in [(-1,'Left'),(1,'Right')]:
        c=[sign*.009,0,-.000035]
        ring(s,detail+'/'+name+'Bezel',c,[0,0,1],[.00355,.00325,.00275],[-.00002,.00003,.00002],ringmat)
        ring(s,detail+'/'+name+'Glass',c,[0,0,1],[.00275,.0019,.00002],[.00002,.00004,.00005],lens)
        ring(s,detail+'/'+name+'Pupil',c,[0,0,1],[.00135,0.],[.000055,.000055],iris)
    plug=s.GetPrimAtPath(body+'/visuals/camera_d405/Cube')
    UsdShade.MaterialBindingAPI.Apply(plug).Bind(black)
    ring(s,detail+'/PlugRetentionScrew',[.028,.0135,-.0163],[0,1,0],[.0019,.0019,.00075],[0,.00065,.00065],silver,32)
    ring(s,detail+'/PlugRetentionSocket',[.028,.0135,-.0163],[0,1,0],[.00075,0],[.00067,.00067],black,6)
    # Screw heads on the existing rear support plate; no new physical protrusions.
    for x in [-.017,.017]:
        c=[x,-.01905,-.046]
        tag='L' if x<0 else 'R'
        ring(s,mount+'/visuals/Bolt'+tag,c,[0,-1,0],[.0028,.0028,.00105],[0,.0008,.0008],boltmat,32)
        ring(s,mount+'/visuals/BoltSocket'+tag,c,[0,-1,0],[.00105,0],[.00082,.00082],black,6)
    return {'root':root,'front_panel_faces':int(front.sum()),
            'scope':'All YAM gripper types; visual-only camera/mount correction, no wire. Existing camera frames and physics unchanged.'}


def spawn_yam_with_wrist_camera(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Preserve the standard USD spawner and patch every spawned arm's visuals."""
    import isaaclab.sim as sim_utils
    import omni.usd

    result = sim_utils.spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    stage = omni.usd.get_context().get_stage()
    for prim in sim_utils.find_matching_prims(prim_path):
        apply_wrist_camera_appearance(stage, prim.GetPath())
    return result
