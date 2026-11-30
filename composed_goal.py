"""Ground a tabletop intent in registered assets and author its USD scene."""

import json
from pathlib import Path
import re

import numpy as np

from robot_adapters import ROOT, UnsupportedRequest
from scene_contract import require_id


TASK_ID = 'compose_tabletop'
SOURCE_TASK = 'weigh_medicine_vial'
PROFILES = Path(__file__).resolve().parent / 'pipeline/interaction_assets'


def asset_profiles(asset_root):
    profiles = {}
    for path in sorted([*PROFILES.glob('*.json'), *Path(asset_root).glob('objects/**/composition.json')]):
        if any(part.startswith('.intake-') for part in path.parts):
            continue
        row = json.loads(path.read_bytes())
        asset_id = require_id(row['asset_id'])
        aliases = row['aliases']
        if not aliases or any(not isinstance(alias, str) or not alias.strip() for alias in aliases):
            raise ValueError(f'Invalid aliases for {asset_id}')
        if asset_id in profiles:
            raise ValueError(f'Duplicate interaction profile for {asset_id}')
        usd = (Path(asset_root) / row['usd']).resolve()
        if not usd.is_relative_to(Path(asset_root).resolve()) or usd.suffix not in {'.usd','.usda','.usdc'}:
            raise ValueError(f'Invalid USD location for {asset_id}')
        profiles[asset_id] = {**row, 'source_usd':str(usd)}
    return profiles


def mentions(instruction, row):
    return any(alias.casefold() in instruction.casefold() for alias in [row['asset_id'], *row['aliases']])


def resolve(api, instruction, profiles):
    from composed_skills import catalog

    mentioned = {key: row for key,row in profiles.items() if mentions(instruction,row)}
    if not mentioned:
        return None, None
    assets = {key: {field: row[field] for field in ('aliases','grasp','side_placement','placement_slot','parts',
                                                    'stationary_parts') if field in row}
              for key,row in mentioned.items()}
    skills = catalog()
    prompt = (
        'Resolve the ENTIRE robot task using only the data below. Return JSON {"status":"unmatched"} for '
        'weighing, opening/closing a balance, and any request outside tabletop placement or the listed operations. '
        'Use status=compose_tabletop and EXACTLY the keys status, workpiece, reference, placement, operations, '
        'preserve_parts. IDs must be listed registered assets that are explicitly mentioned. '
        'placement is right_of (upright on the tabletop to the right of a reference), on_fixture (on the '
        'registered support slot) or null for an operation on a workpiece already supported in the fixture. '
        'operations is the ordered list [{"skill": registered operation ID,"part": registered semantic part ID}]. '
        'Include an operation only when explicitly requested; list all requested operations. '
        'preserve_parts is true when the user requests the reference door/parts stay in their initial positions. '
        'Reject goals with unrepresented constraints, objects, or effects. Do not provide actual motion or code.'
    )
    result, receipt = api.request('chat/completions', {
        'model':'qwen-plus','response_format':{'type':'json_object'},'enable_thinking':False,'temperature':0.,
        'messages':[{'role':'system','content':prompt}, {'role':'user','content':json.dumps({
            'instruction':instruction,'assets':assets,'operations':skills},ensure_ascii=False)}],
    })
    value = json.loads(result['choices'][0]['message']['content'])
    if value == {'status':'unmatched'}:
        return None,receipt
    if (not isinstance(value,dict) or {'fixed_reference_xy_m','robot_base_pose','work_surface_height_m'} & value.keys() or
            any(not isinstance(op,dict) or set(op)!={'skill','part'} for op in value.get('operations',[]))):
        raise ValueError('Unregistered fields in language-planned operations')
    return validate(value, mentioned), receipt


def unsupported(reason, code, *, assets=(), skills=()):
    error = UnsupportedRequest(reason, missing_assets=assets, missing_skills=skills)
    error.details['code'] = code
    return error


def validate_robot_base_pose(pose):
    if not isinstance(pose,dict) or pose.keys() != {'xy_m','yaw_deg'}:
        raise ValueError('Robot base pose requires xy_m and yaw_deg')
    xy, yaw = pose['xy_m'], pose['yaw_deg']
    if (not isinstance(xy,list) or len(xy)!=2 or
            any(type(v) not in (int,float) or not np.isfinite(v) for v in (*xy,yaw))):
        raise ValueError('Robot base coordinates and yaw must be finite numbers')


def validate_work_surface_height(height):
    if type(height) not in (int,float) or not np.isfinite(height) or height <= 0:
        raise ValueError('Work surface height must be a positive number in metres')


def validate(goal, profiles):
    from composed_skills import catalog

    keys = {'status','workpiece','reference','placement','operations','preserve_parts'}
    layout_fields = {'fixed_reference_xy_m','robot_base_pose','work_surface_height_m'}
    if (not isinstance(goal,dict) or set(goal) - layout_fields != keys or goal['status']!=TASK_ID):
        raise ValueError('Invalid composed goal shape')
    if 'robot_base_pose' in goal:
        validate_robot_base_pose(goal['robot_base_pose'])
    if 'work_surface_height_m' in goal:
        validate_work_surface_height(goal['work_surface_height_m'])
    if 'fixed_reference_xy_m' in goal:
        xy=goal['fixed_reference_xy_m']
        if not isinstance(xy,list) or len(xy)!=2 or any(type(v) not in (float,int) or not np.isfinite(v) for v in xy):
            raise ValueError('Invalid fixed fixture coordinates')
    for field in ('workpiece','reference'):
        key = goal[field]
        if not isinstance(key,str) or key not in profiles or not Path(profiles[key]['source_usd']).is_file():
            raise unsupported(f'Unresolved {field}', 'ASSET_NOT_FOUND', assets=[str(key)])
    actor, reference = (profiles[goal[field]] for field in ('workpiece','reference'))
    mode = goal['placement']
    operations = goal['operations']
    if (goal['workpiece']==goal['reference'] or mode not in (None,'right_of','on_fixture') or
            type(goal['preserve_parts']) is not bool or not isinstance(operations,list) or len(operations)>4
            or (mode is None and not operations)):
        raise ValueError('Invalid composed goal requirements')
    if mode and 'grasp' not in actor:
        raise unsupported('Workpiece has no executable grasp binding','SKILL_BINDING_MISSING', assets=[actor['asset_id']+':grasp'])
    feature = {'right_of':'side_placement','on_fixture':'placement_slot',None:'placement_slot'}[mode]
    if feature not in reference or goal['preserve_parts'] and not reference.get('stationary_parts'):
        raise unsupported('Reference lacks the required interaction geometry','SKILL_BINDING_MISSING', assets=[reference['asset_id']+':'+feature])
    skills = catalog()
    for op in operations:
        if (not isinstance(op,dict) or set(op) - {'limits_m','plugin_version','criteria'} != {'skill','part'}
                or not all(isinstance(op[k],str) for k in ('skill','part'))):
            raise ValueError('Invalid operation binding')
        if op['skill'] not in skills:
            raise unsupported('Operation is not registered','SKILL_NOT_REGISTERED',skills=[op['skill']])
        if 'plugin_version' in op:
            from production_catalog import plugin_version
            if plugin_version(op['skill']) != op['plugin_version']:
                raise unsupported('The pinned skill plugin changed', 'PLUGIN_VERSION_CHANGED', skills=[op['skill']])
        if 'limits_m' in op:
            limits = op['limits_m']
            if (op['skill'] != 'press_plunger' or not isinstance(limits, dict)
                    or set(limits) != {'stroke','reset','drift'}
                    or any(type(v) not in (int,float) or not 0 <= v <= .1 for v in limits.values())
                    or limits['stroke'] <= 0):
                raise ValueError('Invalid measured stroke/reset/drift requirements')
        owner = reference if skills[op['skill']].get('asset_role')=='reference' else actor
        part = owner.get('parts',{}).get(op['part'],{})
        if part.get('kind') != skills[op['skill']]['part_kind'] or any(key not in part for key in skills[op['skill']]['binding_fields']):
            raise unsupported('The workpiece lacks the required joint binding','SKILL_BINDING_MISSING',
                              assets=[owner['asset_id']+':'+op['part']],skills=[op['skill']])
        if skills[op['skill']].get('handoff') and (mode!='on_fixture' or len(operations)!=1):
            raise ValueError('The fixture cycle needs a single operation between loading and handoff')
        if mode == 'right_of':
            raise unsupported('The operation requires a stationary fixture','SKILL_BINDING_MISSING',skills=[op['skill']])
    return goal


def fixture_slot(actor, reference, operations=()):
    """Find a supported upright target clear of the fixture's raised collision shapes."""
    from pxr import Usd, UsdGeom, UsdPhysics

    def geometry(asset):
        stage=Usd.Stage.Open(asset['source_usd'])
        root=stage.GetDefaultPrim()
        cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.proxy,UsdGeom.Tokens.render])
        def box(prim):
            bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
            return np.asarray([bounds.GetMin(),bounds.GetMax()])
        shapes=[box(prim) for prim in Usd.PrimRange(root)
                if prim.IsA(UsdGeom.Gprim) and prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
        return stage,box,np.asarray(shapes)

    actor_stage,actor_box,tool=geometry(actor)
    fixture_stage,fixture_box,obstacles=geometry(reference)
    annotations=reference['annotations']
    original=annotations['feature'].split('/')
    seat=fixture_stage.GetDefaultPrim().GetPrimAtPath('/'.join(['entity',*original[1:]]))
    if not seat or not len(tool) or not len(obstacles):
        raise unsupported('Missing collision geometry for support fitting','FIXTURE_GEOMETRY_MISSING')
    surface=fixture_box(seat)
    body=actor_box(actor_stage.GetDefaultPrim().GetChild('entity'))
    z=surface[1,2]-tool[:,0,2].min()
    foot=tool[tool[:,0,2]+z < surface[1,2]+.001]
    foot_low,foot_high=foot[:,0,:2].min(axis=0),foot[:,1,:2].max(axis=0)
    span=foot_high-foot_low
    if np.any(span<=0):
        raise unsupported('Workpiece lacks a finite support footprint','FIXTURE_GEOMETRY_MISSING')
    nominal=surface[:,:2].mean(axis=0)-body[:,:2].mean(axis=0)
    # Allow short overhangs while keeping at least 85% of each linear footprint on the seat.
    low=surface[0,:2]-.15*span-foot_low
    high=surface[1,:2]+.15*span-foot_high
    above=obstacles[obstacles[:,1,2]>surface[1,2]+.0005]
    margin=min(.004,.1*float(span.min()))
    floor_tolerance=.0005
    clearance=np.full(2,margin)
    anchors=[[],[]]
    # A horizontal press pushes the workpiece toward a backstop. Reserve part
    # of the allowed body drift for release error and contact compliance.
    for op in operations:
        if op['skill']!='press_plunger' or 'limits_m' not in op:
            continue
        axis=actor['parts'][op['part']]['axis']
        i=int(np.argmax(np.abs(axis)))
        if i==2 or abs(axis[i])<.98:
            continue
        slack=min(margin,op['limits_m']['drift']*.25)
        if slack<=0:
            continue
        clearance[i]=min(clearance[i],slack)
        for barrier in above:
            for shape in tool:
                if shape[1,2]+z < barrier[0,2] or shape[0,2]+z > barrier[1,2]:
                    continue
                position=(barrier[0,i]-shape[1,i]-slack-.000001 if axis[i]>0 else
                          barrier[1,i]-shape[0,i]+slack+.000001)
                if low[i]<=position<=high[i]:
                    anchors[i].append(position)
    axes=[np.unique(np.r_[nominal[i],anchors[i],np.linspace(low[i],high[i],35)]) for i in range(2)]
    points=np.array(np.meshgrid(*axes)).reshape(2,-1).T
    overlap=np.minimum(foot_high+points,surface[1,:2])-np.maximum(foot_low+points,surface[0,:2])
    points=points[np.all((points>=low)&(points<=high)&(overlap>=.85*span),axis=1)]
    for index in np.argsort(np.sum((points-nominal)**2,axis=1),kind='stable'):
        target=np.r_[points[index],z]
        for obstacle in above:
            overlap=np.minimum(tool[:,1]+target,obstacle[1])-np.maximum(tool[:,0]+target,obstacle[0])
            if np.any(np.all(overlap>[-clearance[0],-clearance[1],-floor_tolerance],axis=1)):
                break
        else:
            return {**reference['placement_slot'],'origin_m':target.tolist(),
                    'collision_fit':{'nominal_origin_m':np.r_[nominal,z].tolist(),'clearance_xy_m':clearance.tolist(),
                                     'raised_shapes':len(above),'workpiece_shapes':len(tool)}}
    raise unsupported('No supported upright target clears the raised fixture geometry','FIXTURE_SLOT_OBSTRUCTED')


def select(goal, asset_root, instruction):
    from pxr import Usd
    from composed_skills import catalog, implementation

    profiles = asset_profiles(asset_root)
    validate(goal,profiles)
    for key in (goal['workpiece'],goal['reference']):
        if 'native_sha256' in profiles[key]:
            from production_catalog import Catalog
            Catalog(asset_root).profile(key)
    bound={role:profiles[goal[role]] for role in ('reference','workpiece')}
    slot = bound['reference'].get('placement_slot', {})
    if 'surface_m' in slot:
        target = fixture_slot(bound['workpiece'],bound['reference'],goal['operations'])
        bound['reference'] = {**bound['reference'], 'placement_slot':target}
    if 'fixed_reference_xy_m' in goal:
        bound['reference'] = {**bound['reference'], 'initial_xy_m':goal['fixed_reference_xy_m']}
    for operation in goal['operations']:
        binding = bound[catalog()[operation['skill']].get('asset_role','workpiece')]
        stage=Usd.Stage.Open(binding['source_usd'])
        root=stage.GetDefaultPrim().GetPath()
        part=binding['parts'][operation['part']]
        if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*(/[a-zA-Z_][a-zA-Z0-9_]*)*',part['prim']):
            raise ValueError('Invalid relative interaction part path')
        reason=implementation(operation['skill']).validate_asset(stage,root,part)
        if reason:
            raise unsupported(reason,'SKILL_BINDING_MISSING',
                              assets=[binding['asset_id']+':'+operation['part']],skills=[operation['skill']])
    return {'goal':goal,'instruction':instruction, **bound}


def author_objects(stage, metadata, task_info, selection, support, adapter):
    from pxr import UsdGeom, UsdPhysics
    from scene_composer import set_pose, world_bounds
    from composed_skills import catalog, implementation

    goal = dict(selection['goal'])
    objects = stage.GetPrimAtPath('/World/Objects')
    for child in list(objects.GetChildren()):
        if not stage.RemovePrim(child.GetPath()):
            raise ValueError('Could not remove an old workpiece from the scene template')
    layout = {}
    for role in ('reference','workpiece'):
        asset = selection[role]
        name = asset.get('instance',asset['asset_id'])
        if not name.isidentifier() or not name.isascii() or name in layout:
            raise ValueError('Invalid or conflicting interaction instance name')
        goal[role] = name
        prim = UsdGeom.Xform.Define(stage,f'/World/Objects/{name}').GetPrim()
        prim.GetPayloads().AddPayload(asset['source_usd'])
        entity = prim.GetPath().AppendChild('entity')
        if not stage.GetPrimAtPath(entity) or not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()
                                                       if p.GetPath().HasPrefix(prim.GetPath())):
            raise ValueError(f'Asset lacks an entity or collision geometry: {name}')
        if role == 'workpiece' and asset.get('payload_parts'):
            # Resolve thin loose contents against their moving support at each physics tick.
            from pxr import Sdf
            for path in ['entity', *asset['payload_parts']]:
                body = stage.GetPrimAtPath(prim.GetPath().AppendPath(path))
                body.AddAppliedSchema('PhysxRigidBodyAPI')
                for field, dtype, default in (
                        ('enableSpeculativeCCD', Sdf.ValueTypeNames.Bool, True),
                        ('solverPositionIterationCount', Sdf.ValueTypeNames.Int, 64),
                        ('solverVelocityIterationCount', Sdf.ValueTypeNames.Int, 8)):
                    attr = body.CreateAttribute('physxRigidBody:'+field, dtype, custom=False)
                    if not attr.HasAuthoredValueOpinion():
                        attr.Set(default)
        lower, upper = world_bounds(stage,str(entity),local=True)
        xyz = [*asset['initial_xy_m'],support['height_m'] - float(lower[2])]
        if role=='workpiece' and goal['placement'] is None:
            xyz = (np.asarray(layout[goal['reference']]['xyz']) +
                   np.asarray(selection['reference']['placement_slot']['origin_m'])).tolist()
        set_pose(prim,xyz,[0,0,0,1])
        layout[name] = {'usd':asset['asset_id'],'registered':True,'xyz':xyz,'xyzw':[0,0,0,1],
                        'entity_local_bbox':{'min':lower.tolist(),'max':upper.tolist()}}
    for op in goal['operations']:
        role=catalog()[op['skill']].get('asset_role','workpiece')
        actor_path=stage.GetPrimAtPath(f"/World/Objects/{goal[role]}").GetPath()
        part=selection[role]['parts'][op['part']]
        reason=implementation(op['skill']).validate_asset(stage,actor_path,part)
        if reason:
            raise ValueError(f"SKILL_BINDING_MISSING: {op['part']} {reason}")
    profiles = {role:{k:v for k,v in selection[role].items() if k not in ('source_usd','usd','aliases')}
                for role in ('workpiece','reference')}
    metadata.update(task_template=TASK_ID,layout=layout,official_subtask_steps=[],
                    official_instruction={'instruction':selection['instruction']},
                    project_composed_goal={'goal':goal,'assets':profiles,'operator':'right','support':support})
    metadata.pop('balance',None)
    task_info.update(task_name=adapter.config['scene_task_prefix']+TASK_ID,task_metric={},
                     task_description={'task_name':selection['instruction'],
                                       'english_task_name':selection['instruction'],'init_scene_text':''})
