"""Inspect a self-contained USD and bind selected geometry to manipulation roles."""
import base64
import binascii
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from production_catalog import gap, identifier, json_bytes, label, obj, publish


def read_model(data, folder):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    obj(data, ['filename', 'content'], ['textures'])
    suffix = Path(str(data['filename'])).suffix.lower()
    if suffix not in ('.usd', '.usdc', '.usda') or not isinstance(data['content'], str):
        raise ValueError('请选择独立的 USD、USDA 或 USDC 文件')
    try:
        raw = base64.b64decode(data['content'], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('模型编码无效') from exc
    textures = data.get('textures', {})
    if not isinstance(textures, dict):
        raise ValueError('模型贴图需要按文件名登记')
    for name, encoded in textures.items():
        if not re.fullmatch(r'[a-zA-Z0-9_-]+\.png',name):
            raise ValueError('贴图名称须为单层 PNG 文件名')
        image = base64.b64decode(encoded,validate=True)
        if not image.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('无效 PNG 贴图')
        (Path(folder)/name).write_bytes(image)
    file = Path(folder) / ('model' + suffix)
    file.write_bytes(raw)
    try:
        layer = Sdf.Layer.FindOrOpen(str(file))
        if not layer:
            raise ValueError('无法读取 USD')
        # Inspect the single layer before opening a composed stage or resolving paths.
        serialized = layer.ExportToString()
        without_textures = serialized
        for name in textures:
            without_textures = without_textures.replace('@'+name+'@','')
        if layer.GetCompositionAssetDependencies() or '@' in without_textures or any(
                word in serialized.lower() for word in ('omniscripting', 'pythonscripting', 'omni:graph', 'omnigraph', 'ogn:')):
            raise ValueError('请提供自包含的几何与物理模型，带外部依赖的 USD 请先打平')
        stage = Usd.Stage.Open(layer)
        root = stage.GetDefaultPrim()
        if not root:
            raise ValueError('模型需要 defaultPrim')
        if UsdGeom.GetStageUpAxis(stage) != 'Z' or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1) > 1e-9:
            raise ValueError('当前原生执行器需要 Z 轴向上、metersPerUnit=1 的模型，请按实际比例转换')
        if UsdGeom.Xformable(root).GetLocalTransformation() != Gf.Matrix4d(1):
            raise ValueError('请先烘焙模型根变换')
        cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        collision_cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide])
        prims = {}
        for prim in Usd.PrimRange(root):
            if prim == root:
                continue
            key = str(prim.GetPath().MakeRelativePath(root.GetPath()))
            row = {'type': prim.GetTypeName(), 'body': prim.HasAPI(UsdPhysics.RigidBodyAPI),
                   'collision': prim.HasAPI(UsdPhysics.CollisionAPI)}
            if prim.IsA(UsdGeom.Boundable) or prim.IsA(UsdGeom.Xform):
                bounds = (collision_cache if row["collision"] else cache).ComputeWorldBound(prim).ComputeAlignedRange()
                if not bounds.IsEmpty():
                    row.update(lower=list(bounds.GetMin()), upper=list(bounds.GetMax()))
            prims[key] = row
        return raw, stage, prims
    except RuntimeError as exc:
        raise ValueError('无法解析 USD 几何与物理层') from exc


def inspect(model):
    with TemporaryDirectory() as tmp:
        _, _, prims = read_model(model, tmp)
        return {'prims': prims, 'meters_per_unit': 1, 'up_axis': 'Z'}


def author_slider(stage, root, entity, actuator, settings):
    from pxr import Gf, UsdGeom, UsdPhysics
    from production_catalog import number
    obj(settings,['direction','travel_mm','stiffness_n_m','damping_ns_m','moving_mass_kg'])
    direction = settings['direction']
    if direction not in ('X','Y','Z','-X','-Y','-Z'):
        raise ValueError('请选择直线部件相对主体的运动方向')
    if not isinstance(actuator,str) or not actuator.isascii() or not actuator.isidentifier() or actuator == 'entity':
        raise ValueError('活动部件必须是与主体分开的独立零件')
    button = stage.GetPrimAtPath(root.GetPath().AppendPath(actuator))
    if not button or not UsdGeom.Xformable(button):
        raise ValueError('无法读取所选活动部件')
    if any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse()):
        raise ValueError('模型已有物理关节，请选择原生关节')
    transform = UsdGeom.Xformable(button).ComputeLocalToWorldTransform(0)
    moving = UsdPhysics.RigidBodyAPI.Apply(button)
    moving.CreateKinematicEnabledAttr(False)
    UsdPhysics.MassAPI.Apply(button).CreateMassAttr(number(settings['moving_mass_kg'],10))
    joint = UsdPhysics.PrismaticJoint.Define(stage,root.GetPath().AppendChild('ProductionSlider'))
    joint.CreateBody0Rel().SetTargets([entity.GetPath()])
    joint.CreateBody1Rel().SetTargets([button.GetPath()])
    joint.CreateAxisAttr('X')
    vector = [0.,0.,0.]
    vector['XYZ'.index(direction[-1])] = -1 if direction.startswith('-') else 1
    orientation = Gf.Rotation(Gf.Vec3d(1,0,0),Gf.Vec3d(*vector)).GetQuat()
    joint.CreateLocalPos0Attr(Gf.Vec3f(transform.ExtractTranslation()))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot0Attr(Gf.Quatf(orientation))
    joint.CreateLocalRot1Attr(Gf.Quatf(transform.ExtractRotationQuat().GetInverse()*orientation))
    joint.CreateLowerLimitAttr(0)
    joint.CreateUpperLimitAttr(number(settings['travel_mm'],99)/1000)
    joint.CreateCollisionEnabledAttr(False)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'linear')
    drive.CreateTypeAttr('force')
    drive.CreateTargetPositionAttr(0)
    drive.CreateStiffnessAttr(number(settings['stiffness_n_m'],1e6,zero=True))
    drive.CreateDampingAttr(number(settings['damping_ns_m'],1e5,zero=True))
    return 'ProductionSlider'


def register(catalog, data, *, legacy=None):
    from pxr import Gf, UsdGeom, UsdPhysics
    from composed_skills import implementation
    from install_chemlab_assets import bounds, register as native_register
    obj(data, ['model', 'name', 'role', 'body', 'feature'],
        ['actuator', 'joint','slider','build_colliders','body_mass_kg','bindings','placement_inner_bounds_xy_m',
         'payload_parts','free_upright_yaw','handoff_site'])
    name = label(data['name'])
    role = data['role']
    if role not in ('workpiece', 'reference'):
        raise ValueError('请选择工件或托架')
    with TemporaryDirectory() as tmp:
        raw, stage, prims = read_model(data['model'], tmp)
        root = stage.GetDefaultPrim()
        body, feature = data['body'], data['feature']
        if any(not isinstance(p, str) or p not in prims for p in (body, feature)):
            raise gap('PART_BINDING_MISSING', '请点选主体和手柄或托位')
        if '/' in body or not (feature == body or feature.startswith(body+'/')) or 'lower' not in prims[feature]:
            raise gap('PART_BINDING_MISSING', '所选部位需要是主体内有几何边界的部件')
        if 'build_colliders' in data and type(data['build_colliders']) is not bool:
            raise ValueError('无效的碰撞体选项')
        if data.get('build_colliders'):
            for path, row in prims.items():
                prim = stage.GetPrimAtPath(root.GetPath().AppendPath(path))
                if prim.IsA(UsdGeom.Gprim) and not row['collision']:
                    UsdPhysics.CollisionAPI.Apply(prim)
                    if prim.IsA(UsdGeom.Mesh):
                        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
                    row['collision'] = True
        if not any(v['collision'] for k, v in prims.items() if k == body or k.startswith(body+'/')):
            raise gap('COLLISION_MISSING', '请给主体提供碰撞几何')
        entity = stage.GetPrimAtPath(root.GetPath().AppendPath(body))
        if UsdGeom.Xformable(entity).GetLocalTransformation() != Gf.Matrix4d(1):
            raise ValueError('请烘焙主体初始变换，使主体坐标系与资产根一致')
        if 'body_mass_kg' in data:
            from production_catalog import number
            if role != 'workpiece':
                raise ValueError('只有可抓工件需要声明质量')
            UsdPhysics.RigidBodyAPI.Apply(entity).CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(entity).CreateMassAttr(number(data['body_mass_kg'],50))
            prims[body]['body'] = True
        if role == 'workpiece' and not prims[body]['body']:
            raise gap('RIGID_BODY_MISSING', '可抓工件必须有刚体')
        if body != 'entity':
            from pxr import Usd
            editor = Usd.NamespaceEditor(stage)
            if not editor.MovePrimAtPath(entity.GetPath(), root.GetPath().AppendChild('entity')) or not editor.CanApplyEdits():
                raise ValueError('无法将所选主体映射到原生 entity')
            editor.ApplyEdits()
            entity = stage.GetPrimAtPath(root.GetPath().AppendChild('entity'))
        box = prims[feature]
        center = [(a+b)/2 for a,b in zip(box['lower'], box['upper'])]
        profile = {'aliases': [name], 'initial_xy_m': [-.035,-.235] if role=='workpiece' else [-.105,-.15]}
        if role == 'reference':
            profile['placement_slot'] = {'surface_m': [*center[:2], box['upper'][2]]}
        else:
            spans = [b-a for a,b in zip(box['lower'],box['upper'])]
            profile['grasp'] = {'profile': 'topdown_box', 'axis': max(range(3),key=spans.__getitem__), 'offset_m': center}
        if 'handoff_site' in data:
            site = data['handoff_site']
            if role != 'reference' or not isinstance(site, str) or site not in prims or not site.startswith(body+'/'):
                raise ValueError('交接位必须绑定到设备主体内的参考点')
            marker = UsdGeom.Xformable(entity.GetPrimAtPath(site[len(body)+1:]))
            if not marker:
                raise ValueError('交接位必须具有空间坐标')
            transform = marker.ComputeLocalToWorldTransform(0)
            xyz = list(transform.ExtractTranslation())
            if not all(math.isfinite(v) for v in xyz):
                raise ValueError('交接位坐标无效')
            profile['placement_slot']['handoff_site_m'] = xyz
        if 'free_upright_yaw' in data:
            if role != 'workpiece' or type(data['free_upright_yaw']) is not bool:
                raise ValueError('仅可为工件指定是否允许自由选择直立朝向')
            profile['free_upright_yaw'] = data['free_upright_yaw']
        if 'placement_inner_bounds_xy_m' in data:
            import numpy as np

            region = data['placement_inner_bounds_xy_m']
            if (role != 'reference' or not isinstance(region,list) or len(region)!=2
                    or any(not isinstance(row,list) or len(row)!=2 for row in region)
                    or any(type(value) not in (int,float) for row in region for value in row)):
                raise ValueError('容器内部边界需要两组以米为单位的 XY 坐标')
            low, high = np.asarray(region)
            if (not np.isfinite([low,high]).all() or np.any(low >= high)
                    or np.any(low < np.asarray(box['lower'][:2])) or np.any(high > np.asarray(box['upper'][:2]))):
                raise ValueError('容器内部边界必须位于所选底面以内')
            profile['placement_slot']['inner_bounds_xy_m'] = region
        if 'payload_parts' in data:
            payload = data['payload_parts']
            if (role!='workpiece' or not isinstance(payload,list) or not 1<=len(payload)<=12
                    or any(not isinstance(p,str) or not prims.get(p,{}).get('body') for p in payload)
                    or len(set(payload))!=len(payload) or body in payload):
                raise ValueError('样件必须标注为独立刚体')
            profile['payload_parts']=payload
        if data.get('actuator') or data.get('joint') or 'slider' in data:
            actuator, joint_name = data.get('actuator'), data.get('joint')
            if 'slider' in data:
                if joint_name or role != 'workpiece':
                    raise ValueError('只可为无关节的可抓工件创建新关节')
                joint_name = author_slider(stage,root,entity,actuator,data['slider'])
                prims[joint_name] = {'type':'PhysicsPrismaticJoint'}
            if role != 'workpiece' or not isinstance(actuator,str) or not isinstance(joint_name,str) or actuator not in prims or joint_name not in prims:
                raise gap('SKILL_BINDING_MISSING', '活塞需要可动刚体和直线关节')
            joint = UsdPhysics.PrismaticJoint.Get(stage, root.GetPath().AppendPath(joint_name))
            if (not joint or 'lower' not in prims[actuator] or
                    not any(v.get('collision') for k,v in prims.items() if k==actuator or k.startswith(actuator+'/'))):
                raise gap('SKILL_BINDING_MISSING', '缺少有效的直线关节或活塞碰撞体')
            lo, hi = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
            if not (lo == 0 and 0 < hi < .10):
                raise gap('SKILL_BINDING_MISSING', '需要零点为松开位置的有限正向直线行程')
            axis_index = ('X','Y','Z').index(joint.GetAxisAttr().Get())
            unit = [0.,0.,0.]
            unit[axis_index] = 1.
            axis = list(joint.GetLocalRot0Attr().Get().Transform(Gf.Vec3f(*unit)))
            button = stage.GetPrimAtPath(root.GetPath().AppendPath(actuator))
            origin = UsdGeom.Xformable(button).ComputeLocalToWorldTransform(0).ExtractTranslation()
            # Press in the joint frame, contacting the face opposite to positive travel.
            box = prims[actuator]
            center = [(a+b)/2 for a,b in zip(box['lower'], box['upper'])]
            depth = sum(abs(v)*(b-a)/2 for v,a,b in zip(axis,box['lower'],box['upper']))
            face = [c - o - depth*d for c,o,d in zip(center, origin, axis)]
            binding = {'kind':'prismatic_button','prim':actuator,'joint':joint_name,'axis':axis,'face_m':face,'travel_m':hi}
            reason = implementation('press_plunger').validate_asset(stage,root.GetPath(),binding)
            if reason:
                raise gap('SKILL_BINDING_MISSING', reason)
            profile['parts'] = {'actuator': binding}
        if 'bindings' in data:
            from composed_skills import catalog as actions
            if not isinstance(data['bindings'],dict):
                raise ValueError('动作部件标注须为对象')
            for operation, binding in data['bindings'].items():
                if operation not in actions():
                    raise gap('SKILL_NOT_REGISTERED','找不到部件对应的动作插件')
                descriptor = actions()[operation]
                if role!=descriptor.get('asset_role','workpiece'):
                    raise ValueError('动作部件绑到了错误的器材角色')
                obj(binding, descriptor['binding_fields'])
                prim = binding['prim']
                if not isinstance(prim,str) or prim not in prims:
                    raise gap('PART_BINDING_MISSING','标注的部件在模型中不存在')
                part = {**binding,'kind':descriptor['part_kind']}
                reason = implementation(operation).validate_asset(stage,root.GetPath(),part)
                if reason:
                    raise gap('SKILL_BINDING_MISSING',reason)
                profile.setdefault('parts',{})[operation] = part
        import hashlib
        profile['model_sha256'] = hashlib.sha256(raw).hexdigest()
        profile['annotations'] = {k:v for k,v in data.items() if k not in ('model', 'name')}
        if legacy:
            for key in ('aliases','initial_xy_m','grasp','placement_slot','parts','upright_yaw_candidates_deg'):
                if key in legacy:
                    profile[key]=legacy[key]
            profile['annotations']['registered_source']=legacy['asset_id']
        normalized = Path(tmp)/'normalized.usda'
        texture_files = {name:(Path(tmp)/name).read_bytes() for name in data['model'].get('textures',{})}
        if texture_files:
            from pxr import UsdUtils
            flat = stage.Flatten(False)
            UsdUtils.ModifyAssetPaths(flat, lambda path: Path(path).name if Path(path).name in texture_files else path)
            flat.Export(str(normalized))
            profile['texture_sha256'] = {name:hashlib.sha256(image).hexdigest() for name,image in texture_files.items()}
        else:
            stage.Export(str(normalized), addSourceFileComment=False)
        profile['native_sha256'] = hashlib.sha256(normalized.read_bytes()).hexdigest()
        version = identifier('equip_', profile)
        profile.update(asset_id=version, usd=f'objects/chemlab/{version}/Aligned.usda')
        staging = Path(tmp)/'export'
        folder = staging/'objects/chemlab'/version
        folder.mkdir(parents=True)
        for filename, image in texture_files.items():
            (folder/filename).write_bytes(image)
        (folder/'Aligned.usda').write_bytes(normalized.read_bytes())
        from pxr import Usd
        exported = Usd.Stage.Open(str(folder/'Aligned.usda'))
        mass = UsdPhysics.MassAPI(entity).GetMassAttr().Get() if entity.HasAPI(UsdPhysics.MassAPI) else None
        native_register(staging, version, name, exported, bounds(stage,entity), mass=mass)
        if (folder/'Aligned.usda').read_bytes() != normalized.read_bytes():
            raise ValueError('登记时模型发生变化')
        files = {p.name:p.read_bytes() for p in folder.iterdir()}
        files['composition.json'] = json_bytes(profile)
        publish(catalog.assets/'objects/chemlab', version, files)
        return profile
