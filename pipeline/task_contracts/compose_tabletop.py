"""Bind composable tabletop skills to scene geometry and independent observations."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from composed_skills import catalog, implementation
from task_geometry import bbox_corners, transformed_points


APPROACH = 'composed_approach'
PLACE = 'composed_release'
HANDOFF_HOVER = 'handoff_approach'
HANDOFF = 'handoff_release'


def ends_at_handoff(spec):
    return any(skill.get('handoff') for skill in spec.get('composed_skills',{}).values())


def bind(scene, robot_id):
    config = scene['project_composed_goal']
    goal, assets = config['goal'], config['assets']
    obj, ref = goal['workpiece'], goal['reference']
    placement = goal['placement']
    names = [operation['skill'] for operation in goal['operations']]
    skills = {name:catalog()[name] for name in names}
    grasp = assets['workpiece'].get('grasp',{})
    targets = [APPROACH, PLACE] if placement else []
    if any(skill.get('handoff') for skill in skills.values()):
        targets.extend([HANDOFF_HOVER,HANDOFF])
    return {
        'role_bindings':{'operator':config['operator']}, 'manipulated_objects':[obj] if placement else [],
        'grasp_profiles':{obj:[grasp['profile']]} if placement else {},
        'grasp_axes':{obj:grasp.get('axis',0)}, 'targets':targets,
        'target_objects':dict.fromkeys(targets,obj),'skill_targets':{'move_held':targets},
        'release_modes':{obj:'native'},'relations':['placement_stable'] if placement else [],
        'bindings':{'workpiece':obj,'reference':ref},'placement_geometry':config,'composed_skills':skills,
        'required_capabilities':sorted({'curobo','friction_grasp','held_object_motion','gripper_opening_control'} |
                                       {cap for skill in skills.values() for cap in skill['requires']}),
    }


def steps(spec):
    goal = spec['placement_geometry']['goal']
    obj = goal['workpiece']
    common = {'object':obj,'role':'operator'}
    ordered = []
    if goal['placement']:
        ordered.extend([
            ('grasp',{**common,'grasp_profile':spec['grasp_profiles'][obj][0]}),
            ('move_held',{**common,'target':APPROACH}),('move_held',{**common,'target':PLACE}),
            ('release',{**common,'mode':'native'}),('retreat',{'role':'operator'}),
            ('wait_stable',{'object':obj}),('verify_relation',{'object':obj,'relation':'placement_stable'}),
        ])
    for index, operation in enumerate(goal['operations']):
        ordered.append((operation['skill'],{**common,'part':operation['part'],'operation':index}))
    if ends_at_handoff(spec):
        ordered.extend([
            ('grasp',{**common,'grasp_profile':spec['grasp_profiles'][obj][0]}),
            ('move_held',{**common,'target':HANDOFF_HOVER}), ('move_held',{**common,'target':HANDOFF}),
            ('release',{**common,'mode':'native'}), ('retreat',{'role':'operator'}),
            ('wait_stable',{'object':obj}),
        ])
    ordered.append(('verify_task',{}))
    return [{'id':f's{index:02d}','skill':skill,'parameters':params}
            for index,(skill,params) in enumerate(ordered,1)]


def remaining_steps(spec, achieved):
    completed = set(achieved)
    return [step for step in steps(spec) if 'composed_step:'+step['id'] not in completed]


def validate_steps(plan, spec, held, achieved):
    if plan['steps']!=remaining_steps(spec,achieved):
        raise ValueError('The plan must perform exactly the bound operations in order')


def grasp_yaws(grasp, attempt):
    if 'yaw_offsets_deg' in grasp:
        return tuple(np.deg2rad(grasp['yaw_offsets_deg']))
    return (-.18, .18, np.pi) if attempt else (0., np.pi)


def check_release(executor, params):
    if ends_at_handoff(executor.spec) and executor.holding.get(params['role']) == params['object']:
        obj = executor.ops.pose(executor.robot,params['object'])
        tcp = executor.robot.get_ee_pose(executor.arm(params['role']))
        executor.geometry.cache.setdefault('seated_grasp_tcp', np.linalg.solve(obj,tcp))


def grasp_options(executor, obj, arm, attempt):
    config = executor.spec['placement_geometry']
    asset = config['assets']['workpiece']
    grasp = asset['grasp']
    yaw_offsets = grasp_yaws(grasp, attempt)
    relation = executor.geometry.cache.get('seated_grasp_tcp')
    if relation is not None:
        robot = executor.robot
        actor = executor.ops.pose(robot,obj)
        grip = actor @ relation
        hover = grip.copy()
        ref = config['goal']['reference']
        fixture = executor.ops.pose(robot,ref)
        rim = transformed_points(fixture,local_box(executor.spec,ref))[:,2].max()
        hover[2,3] = max(grip[2,3]+.055,rim+.055)
        robot.robot.open_gripper(id=arm,width=1.0,detach=False)
        robot.client.run_step(16)
        arrived = executor.ops.checked_gripper_approach(robot,arm,[hover],'seated_grasp_approach')
        executor.event('seated_grasp_approach', reached=arrived, target=hover)
        axis = actor[:2,grasp.get('axis',0)]
        axis_yaw = np.arctan2(axis[1],axis[0]) if np.linalg.norm(axis) >= .1 else 0.
        yaw_offsets = (np.arctan2(grip[1,0],grip[0,0])-axis_yaw,)
    def lift(target, held):
        from skill_executor import SkillFailure
        pose=target@np.linalg.inv(held)
        if not asset.get('parts') and config['goal']['placement'] != 'on_fixture':
            executor.follow_local_pose({'role':'operator','object':'gripper'},pose,'composed_grasp_full_lift')
            return
        if asset.get('parts'):
            root=executor.robot.get_object_prim_path(obj).rsplit('/entity',1)[0]
            attached=executor.robot.client.command_any({'command':'ProjectSnapshot'}).get('planner_attachments',{})
            paths=attached.get('attached_object',[])
            if not all(any(path.startswith(root+'/'+part['prim']+'/') for path in paths)
                       for part in asset['parts'].values()):
                raise SkillFailure('composed_payload_geometry_missing',{'object':obj,'attached':paths})
        start=executor.robot.get_ee_pose(arm)
        result=checked_path(executor.robot,(start,pose),'composed_grasp_full_lift')
        if result.get('success') is not True:
            raise SkillFailure('composed_lift_unreachable',{'native':result})
        executor.ops.note(executor.robot,'composed_grasp_full_lift',api_success=True,actual=executor.robot.get_ee_pose(arm),target=pose)
    return {'offset':grasp.get('offset_m'), 'lift_probe_distance_m':.020, 'lift_from_measured_grasp':True,
            'lift_recovery':lift,
            'custom_pose_options':{'yaw_offsets_rad':yaw_offsets}}


def local_box(spec, obj):
    box = spec['objects'][obj]['bbox']
    return bbox_corners(np.array(box['min']),np.array(box['max']))


def desired(spec, reference):
    config = spec['placement_geometry']
    goal = config['goal']
    asset = config['assets']['reference']
    target = reference.copy()
    if goal['placement']=='right_of':
        box = local_box(spec,goal['reference'])
        obj = local_box(spec,goal['workpiece'])
        geometry = asset['side_placement']
        target[:3,3] += reference[:3,:3] @ [box[:,0].max()-obj[:,0].min()+geometry['edge_clearance_m'],
                                           -geometry['front_offset_m'],0.]
        target[2,3] = spec['support']['height_m']-obj[:,2].min()
    else:
        target[:3,3] += reference[:3,:3] @ np.asarray(asset['placement_slot']['origin_m'])
    return target


def resolve_target(geometry, reference, obj):
    spec, ops, robot = geometry.spec, geometry.ops, geometry.robot
    fixture = ops.pose(robot,spec['bindings']['reference'])
    if reference in (HANDOFF_HOVER,HANDOFF):
        target = handoff_target(spec,fixture)
        if reference == HANDOFF_HOVER:
            roof = transformed_points(fixture,local_box(spec,spec['bindings']['reference']))[:,2].max()
            target[2,3] = roof-local_box(spec,obj)[:,2].min()+.035
        else:
            target[2,3] += .004
        return target,[]
    target = desired(spec,fixture)
    target[2,3] += .065 if reference==APPROACH else .004
    if reference==APPROACH and ends_at_handoff(spec):
        roof = transformed_points(fixture,local_box(spec,spec['bindings']['reference']))[:,2].max()
        target[2,3] = max(target[2,3],roof-local_box(spec,obj)[:,2].min()+.025)
    return target,[]


def handoff_target(spec, fixture):
    pose = fixture.copy()
    slot = spec['placement_geometry']['assets']['reference'].get('placement_slot',{})
    offset = slot.get('handoff_site_m',[0.,-.235,0.])
    pose[:3,3] += fixture[:3,:3] @ offset
    pose[2,3] = spec['support']['height_m']-local_box(spec,spec['bindings']['workpiece'])[:,2].min()
    return pose


def handoff_metrics(spec, ref, samples):
    pose = samples[-1]
    target = handoff_target(spec,ref)
    error = np.linalg.norm(pose[:3,3]-target[:3,3])
    motion = max(np.linalg.norm(p[:3,3]-pose[:3,3]) for p in samples)
    dz = transformed_points(pose,local_box(spec,spec['bindings']['workpiece']))[:,2].min()-spec['support']['height_m']
    return {'passed':bool(error<.025 and abs(dz)<.005 and motion<.003 and pose[2,2]>.99),
            'distance_m':float(error),'motion_m':float(motion),'height_gap_m':float(dz)}


def checked_path(robot, route, phase):
    from balance_skills import segment

    path=np.concatenate([segment(start,end)[1:] for start,end in zip(route,route[1:])])
    return robot.client.command_any({'command':'ProjectCheckedTabletopPath','phases':[
        {'name':phase,'poses':path.tolist(),'fixed_passive':True,'settle':.45}]})


def approach_candidates(spec, pose, fixture):
    """Try a lower carry path if the fixture and payload still have clearance."""
    config = spec['placement_geometry']['goal']
    affordance = desired(spec,fixture)
    fixture_top = transformed_points(fixture,local_box(spec,config['reference']))[:,2].max()
    payload_bottom = (local_box(spec,config['workpiece']) @ pose[:3,:3].T)[:,2].min()
    clearance = max(affordance[2,3]+.018, fixture_top-payload_bottom+.004)
    if clearance < pose[2,3]-.003:
        lower = pose.copy()
        lower[2,3] = clearance
        return pose,lower
    return (pose,)


def move_upright(executor, arm, relation, hand, fixture, candidates, phase):
    from skill_executor import SkillFailure

    robot, spec = executor.robot, executor.spec
    command = {'command':'ProjectTransportClearance','enabled':True,'arm':arm,
               'live_tool_world':hand,'payload_in_tool':relation,
               'min_payload_up_z':float(np.cos(np.deg2rad(18.)))}
    if fixture is not None:
        obj = local_box(spec,spec['bindings']['workpiece'])
        ref = local_box(spec,spec['bindings']['reference'])
        command.update(fixture_world=fixture, payload_bounds=np.stack((obj.min(0),obj.max(0))),
                       fixture_bounds=np.stack((ref.min(0),ref.max(0))), margin_m=.001)
    guard = robot.client.command_any(command)
    if not guard.get('enabled'):
        raise SkillFailure('held_transport_guard_unavailable',{'phase':phase})
    try:
        return executor.ops.move(robot,'gripper',arm,np.asarray(candidates),phase+'_graph',
                                 slowdown_factor=3.,path_constraint=[1.,1.,0.,0.,0.,0.])
    except SkillFailure as exc:
        if exc.kind != 'native_action_failed_before_rollback':
            raise
        executor.event('composed_upright_graph_rejected',phase=phase,reason=exc.kind)
        return False
    finally:
        robot.client.command_any({'command':'ProjectTransportClearance','enabled':False})


def measured_carry_transform(executor, actor, role, target):
    from skill_executor import SkillFailure

    robot, arm = executor.robot, executor.arm(role)
    hand = robot.get_ee_pose(arm)
    measured = executor.ops.pose(robot,actor)
    relation = np.linalg.solve(hand,measured)
    original = executor.held_transforms[role]
    if np.linalg.norm(relation[:3,3]-original[:3,3])>.008:
        if target not in (HANDOFF_HOVER,HANDOFF):
            raise SkillFailure('composed_grasp_slipped',{'object':actor})
        # An object suspended above the handoff may have shifted within the fingers.
        # Re-observe a physical lift before using the changed transform for descent.
        probe = hand.copy()
        probe[2,3] += .012
        tested = checked_path(robot,(hand,probe),'handoff_grip_lift_probe')
        live_hand = robot.get_ee_pose(arm)
        live_obj = executor.ops.pose(robot,actor)
        travel = float(live_obj[2,3]-measured[2,3])
        expected = live_hand @ relation
        error = float(np.linalg.norm(expected[:3,3]-live_obj[:3,3]))
        tilt = Rotation.from_matrix(expected[:3,:3].T @ live_obj[:3,:3]).magnitude()
        intact = tested.get('success') is True and .008 <= travel <= .016 and error < .003 and tilt < .025
        executor.event('handoff_grip_lift_probe',passed=intact,measured_lift_m=travel,error_m=error)
        if not intact:
            raise SkillFailure('composed_grasp_slipped',{'object':actor,'measured_lift_m':travel})
        hand, measured = live_hand, live_obj
        relation = np.linalg.solve(hand,measured)
        executor.held_transforms[role] = relation
    return hand, measured, relation


def align_above_handoff(executor, actor, role, goal, commanded_tcp):
    # Correct the last commanded endpoint with the live object-space residual.
    # A shifted grip must pass the measured lift test before another command.
    for attempt in range(4):
        hand, actual, _ = measured_carry_transform(executor,actor,role,HANDOFF_HOVER)
        delta = goal[:3,3]-actual[:3,3]
        error = float(np.linalg.norm(delta))
        tilt = Rotation.from_matrix(goal[:3,:3].T @ actual[:3,:3]).magnitude()
        if error <= .009 or error > .06 or tilt > .12:
            return commanded_tcp
        corrected = commanded_tcp.copy()
        corrected[:3,3] += delta * min(1.,.018/error)
        # Check each updated trajectory with attached collision geometry.
        result = checked_path(executor.robot,(hand,corrected),'handoff_hover_alignment')
        executor.event('handoff_hover_alignment',attempt=attempt+1,observed_error_m=error,
                       correction_m=(corrected[:3,3]-commanded_tcp[:3,3]).tolist(),
                       planned=result.get('success') is True)
        if result.get('success') is not True:
            return commanded_tcp
        commanded_tcp = corrected
    return commanded_tcp


def move_held(executor, params):
    from skill_executor import SkillFailure

    spec,robot,ops = executor.spec,executor.robot,executor.ops
    actor,role,target = (params[key] for key in ('object','role','target'))
    arm = executor.arm(role)
    hand, measured, relation = measured_carry_transform(executor,actor,role,target)
    nominal,_ = resolve_target(executor.geometry,target,actor)
    release_height = nominal[2,3]
    if target == HANDOFF:
        # Align while the held piece is clear of the support and can move laterally.
        nominal[2,3] += .035
    workpiece = spec['placement_geometry']['assets']['workpiece']
    free_yaw = workpiece.get('free_upright_yaw')
    yaw_candidates = workpiece.get('upright_yaw_candidates_deg',[0])
    if free_yaw:
        delta = nominal[:3,:3].T @ measured[:3,:3]
        current_yaw = float(np.rad2deg(np.arctan2(delta[1,0],delta[0,0])))
        yaw_candidates = [current_yaw+d for d in (0.,90.,120.,60.,-90.,-120.,-60.,180.)]
    if target in (PLACE,HANDOFF):
        selected_yaw = executor.geometry.cache.get('composed_placement_yaw',0)
        yaw_candidates = [selected_yaw]
        if free_yaw and target == PLACE:
            yaw_candidates.extend(selected_yaw+d for d in (90.,-90.,45.,-45.,180.))
    phase = 'composed_place_descent' if target in (PLACE,HANDOFF) else 'composed_transfer'
    fixture = ops.pose(robot,spec['bindings']['reference']) if target==APPROACH and (
        spec['placement_geometry']['goal']['placement']=='on_fixture') else None
    native_candidates = []
    result = {}
    for yaw in yaw_candidates:
        candidate=nominal.copy()
        candidate[:3,:3]=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@nominal[:3,:3]
        for goal in approach_candidates(spec,candidate,fixture) if fixture is not None else (candidate,):
            tcp=goal@np.linalg.inv(relation)
            staging=hand.copy()
            staging[0,3]=tcp[0,3]
            staging[2,3]=max(hand[2,3],tcp[2,3])+.016
            if target == HANDOFF_HOVER:
                staging=hand.copy()
                staging[2,3]=max(hand[2,3],tcp[2,3])+.01
                routes=((hand,staging,tcp),)
            else:
                routes=((hand,tcp),) if target in (PLACE,HANDOFF) else ((hand,tcp),(hand,staging,tcp))
            if free_yaw and target == PLACE:
                native_candidates.append(tcp)
                if yaw != selected_yaw:
                    # Reorient above the rim before lowering a loaded, upright cup.
                    hover = tcp.copy()
                    hover[2,3] = max(hand[2,3],tcp[2,3])
                    routes = ((hand,hover,tcp),)
            if free_yaw and target in (APPROACH,HANDOFF_HOVER):
                native_candidates.append(tcp)
                lift = hand.copy()
                lift[2,3] = max(hand[2,3],tcp[2,3])
                routes = ((hand,lift,tcp), *routes[:1])
                if target == APPROACH:
                    turn = hand.copy()
                    turn[:3,:3] = tcp[:3,:3]
                    turn_lifted = turn.copy()
                    turn_lifted[2,3] = lift[2,3]
                    closer = hand.copy()
                    closer[0,3] = min(hand[0,3],tcp[0,3])-.065
                    lifted = closer.copy()
                    lifted[2,3] = lift[2,3]
                    routes += ((hand,turn,turn_lifted,tcp),(hand,closer,lifted,tcp))
            for route in routes:
                result=checked_path(robot,route,phase)
                if result.get('success') is True:
                    break
                executor.event('composed_path_rejected',target=target,yaw_deg=yaw,goal_z_m=goal[2,3],result=result)
            if result.get('success') is True:
                break
        if result.get('success') is True:
            executor.geometry.cache['composed_placement_yaw']=yaw
            break
    else:
        # cuRobo can change the elbow branch outside the linear waypoint search.
        if not native_candidates or not move_upright(executor,arm,relation,hand,fixture,native_candidates,phase):
            raise SkillFailure('motion_or_tracking_failed',{'target':target,'phase':phase,'native':result})
        actual = ops.pose(robot,actor)
        achieved_yaw = nominal[:3,:3].T @ actual[:3,:3]
        yaw = float(np.rad2deg(np.arctan2(achieved_yaw[1,0],achieved_yaw[0,0])))
        achieved_tcp = robot.get_ee_pose(arm)[:3,3]
        achieved_index = int(np.argmin([np.linalg.norm(p[:3,3]-achieved_tcp) for p in native_candidates]))
        tcp = native_candidates[achieved_index]
        goal = tcp @ relation
        goal[:3,:3] = Rotation.from_euler('z',yaw,degrees=True).as_matrix() @ nominal[:3,:3]
        executor.geometry.cache['composed_placement_yaw'] = yaw
    if target in (HANDOFF_HOVER,HANDOFF):
        tcp = align_above_handoff(executor,actor,role,goal,tcp)
    if target == HANDOFF:
        measured = ops.pose(robot,actor)
        if np.linalg.norm(goal[:3,3]-measured[:3,3])>.009:
            raise SkillFailure('motion_or_tracking_failed',{'phase':'handoff_alignment_above_support'})
        goal[2,3] = release_height
        # Keep the corrected horizontal command during the final vertical move.
        for _ in range(3):
            remaining = measured[2,3] - release_height
            if remaining < .003:
                break
            tcp = tcp.copy()
            tcp[2,3] -= min(.04,remaining)
            hand = robot.get_ee_pose(arm)
            result = checked_path(robot,(hand,tcp),'handoff_vertical_setdown')
            if result.get('success') is not True:
                raise SkillFailure('motion_or_tracking_failed',{'phase':'handoff_vertical_setdown','native':result})
            measured = ops.pose(robot,actor)
            if np.linalg.norm(measured[:2,3]-goal[:2,3])>.009:
                break
    actual = ops.pose(robot,actor)
    error = float(np.linalg.norm(goal[:3,3]-actual[:3,3]))
    tilt = float(Rotation.from_matrix(goal[:3,:3].T@actual[:3,:3]).magnitude())
    executor.event('composed_motion_measurement',target=target,position_error_m=error,rotation_error_rad=tilt)
    if error>.009 or tilt>.12:
        raise SkillFailure('motion_or_tracking_failed',{'target':target,'phase':'physical_payload_following','error_m':error})
    executor.facts.add('target:'+target)


def measure_placement(spec, obj, ref, samples):
    goal = spec['placement_geometry']['goal']
    target = desired(spec,ref)
    corners = local_box(spec,goal['workpiece'])
    points = transformed_points(obj,corners)
    lower,upper = np.asarray(spec['support']['bounds_xy_m'])
    error = float(np.linalg.norm(obj[:3,3]-target[:3,3]))
    motion = float(max(np.linalg.norm(position[:3,3]-obj[:3,3]) for position in samples))
    angle = float(Rotation.from_matrix(target[:3,:3].T@obj[:3,:3]).magnitude())
    slot = spec['placement_geometry']['assets']['reference'].get('placement_slot', {})
    basket = goal['placement']=='on_fixture' and 'inner_bounds_xy_m' in slot
    if basket or 'upright_yaw_candidates_deg' in spec['placement_geometry']['assets']['workpiece']:
        angle=float(np.arccos(np.clip(target[:3,2]@obj[:3,2],-1.,1.)))
    on_surface = bool(np.all(points[:,:2]>=lower) and np.all(points[:,:2]<=upper))
    if goal['placement']=='right_of':
        relative = transformed_points(np.linalg.inv(ref),points)
        side = spec['placement_geometry']['assets']['reference']['side_placement']
        edge = local_box(spec,goal['reference'])[:,0].max()
        region = (relative[:,0].min()>edge+.004 and relative[:,0].max()<edge+side.get('region_width_m',.13)
                  and abs(relative[:,1].mean()+side['front_offset_m'])<side.get('region_half_depth_m',.06))
        on_surface = on_surface and abs(points[:,2].min()-spec['support']['height_m']) < .004
    else:
        if basket:
            relative = transformed_points(np.linalg.inv(ref),points)
            low, high = slot['inner_bounds_xy_m']
            clearance = float(min((relative[:,:2]-low).min(), (high-relative[:,:2]).min()))
            height_error = float(relative[:,2].min()-slot['surface_m'][2])
            region = clearance >= 0.
            on_surface = on_surface and abs(height_error)<.004
        else:
            region = error<.017
            on_surface = on_surface and abs(obj[2,3]-target[2,3])<.004
    metrics = {'passed':bool(on_surface and region and motion<.003 and angle<.14),
            'position_error_m':error,'motion_m':motion,'angle_rad':angle,'supported_geometry':bool(on_surface),
            'in_target_region':bool(region)}
    if basket:
        metrics.update(fixture_wall_clearance_m=clearance, fixture_floor_error_m=height_error)
    return metrics


def verify_relation(executor, params):
    spec,ops,robot = executor.spec,executor.ops,executor.robot
    actor,reference = (spec['bindings'][role] for role in ('workpiece','reference'))
    samples = []
    for _ in range(4):
        robot.client.run_step(10)
        samples.append(ops.pose(robot,actor))
    result = measure_placement(spec,samples[-1],ops.pose(robot,reference),samples)
    executor.event('composed_placement_measurement',**result)
    return result['passed']


def part_pose(robot, actor, path):
    root = robot.get_object_prim_path(actor).rsplit('/entity',1)[0]
    return robot.robot.get_prim_world_pose(root+'/'+path)


def track(executor):
    spec,robot = executor.spec,executor.robot
    config = spec['placement_geometry']
    actor,ref = (spec['bindings'][role] for role in ('workpiece','reference'))
    obj = robot.get_object_prim_path(actor)
    ref_path = robot.get_object_prim_path(ref).rsplit('/entity',1)[0]
    devices = []
    paths = {'composed_actor':obj,'composed_reference':robot.get_object_prim_path(ref)}
    for i,part in enumerate(config['assets']['workpiece'].get('payload_parts',[])):
        paths[f'payload{i}'] = obj.rsplit('/entity',1)[0]+'/'+part
    if config['goal']['preserve_parts']:
        for index,part in enumerate(config['assets']['reference']['stationary_parts']):
            paths[f'preserve{index}'] = ref_path+'/'+part
    for index,operation in enumerate(config['goal']['operations']):
        descriptor = spec['composed_skills'][operation['skill']]
        role = descriptor.get('asset_role','workpiece')
        binding = config['assets'][role]['parts'][operation['part']]
        base = ref_path if role=='reference' else obj.rsplit('/entity',1)[0]
        paths[f'actuator{index}'] = base+'/'+binding['prim']
        plugin = implementation(operation['skill'])
        if hasattr(plugin, 'device_sensor'):
            devices.append({'action':operation['skill'], 'binding':binding, 'index':index})
        if hasattr(plugin,'tracked_parts'):
            paths.update({key:base+'/'+path for key,path in plugin.tracked_parts(binding,index).items()})
    result = robot.client.command_any({'command':'ProjectTrackObjects','paths':paths,'devices':devices})
    if result.get('success') is not True or set(result.get('tracked',[]))!=set(paths):
        raise RuntimeError('Native tracking did not subscribe to the composition bindings')
    if devices:
        # Publish the first measured state before a controller reads its input.
        robot.client.run_step(2)


def verify_task(executor):
    config = executor.spec['placement_geometry']
    goal = config['goal']
    if ends_at_handoff(executor.spec):
        spec = executor.spec
        samples = []
        for _ in range(4):
            executor.robot.client.run_step(10)
            samples.append(executor.ops.pose(executor.robot,spec['bindings']['workpiece']))
        if not handoff_metrics(spec,executor.ops.pose(executor.robot,spec['bindings']['reference']),samples)['passed']:
            return False
    elif goal['placement'] and not verify_relation(executor,{}):
        return False
    verdict = all('composed_step:'+step['id'] in executor.facts for step in steps(executor.spec)[:-1])
    executor.event('composed_task_measurement',passed=verdict)
    return verdict


def audit(run, _raw, frames):
    from audit_task_geometry import pose
    from task_geometry import task_spec

    launch = json.loads((run/'launch.json').read_bytes())
    scene = json.loads((run/'tasks'/launch['task']/launch['scene']/'scene_info.json').read_bytes())
    spec = task_spec(scene,launch['robot_id'])
    config = spec['placement_geometry']
    goal = config['goal']
    actor,ref = goal['workpiece'],goal['reference']
    checks,metrics = {},{}
    if goal['placement']:
        tail = [pose(frame,actor) for frame in frames[-12:]]
        reference = pose(frames[-1],ref)
        metrics['placement'] = (handoff_metrics(spec,reference,tail) if ends_at_handoff(spec) else
                                measure_placement(spec,tail[-1],reference,tail))
        checks['placement'] = len(tail)>=10 and metrics['placement']['passed']
    path = run/'evidence/object-physics-120hz.jsonl'
    observations = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    payload = config['assets']['workpiece'].get('payload_parts',[])
    if payload:
        local = np.asarray([
            [np.linalg.inv(r['poses']['composed_actor']) @ r['poses'][f'payload{i}']
             for i in range(len(payload))] for r in observations]) if observations else np.empty((0,0,4,4))
        positions = local[:,:,:3,3]
        retained = np.linalg.norm(positions[:,:,:2],axis=2)<.033
        checks['payload_retained'] = bool(len(positions)>=24 and retained.all() and
                                        (positions[:,:,2]>.003).all() and (positions[:,:,2]<.082).all())
        metrics['payload']={'parts':len(payload),'observations':len(positions)}
    if goal['preserve_parts']:
        for index,part in enumerate(config['assets']['reference']['stationary_parts']):
            poses = [np.asarray(r['poses'][f'preserve{index}']) for r in observations]
            checks['unchanged_'+part] = len(poses)>=10 and all(
                np.linalg.norm(p[:3,3]-poses[0][:3,3])<.002 and
                Rotation.from_matrix(poses[0][:3,:3].T@p[:3,:3]).magnitude()<.025 for p in poses)
    previous_end = -np.inf
    series_start = None
    previous_part = None
    for index, operation in enumerate(goal['operations']):
        name = operation['skill']
        from composed_skills import filename
        from scene_contract import digest
        handler = filename(name)
        if launch['source_sha256'].get(handler)!=digest(run/'source'/handler):
            raise ValueError('Interaction skill changed after run capture')
        events=[json.loads(line) for line in (run/'evidence/skill-execution.jsonl').read_text().splitlines()]
        windows=[e for e in events if e['event']=='composed_operation_window' and e['operation']==index]
        if (len(windows)!=1 or not previous_end < windows[0]['start_s'] < windows[0]['end_s']):
            result={'passed':False,'reason':'missing_unique_operation_window'}
        else:
            window=windows[0]
            samples=[r for r in observations if window['start_s']<=r['sim_time']<=window['end_s']]
            previous_end = window['end_s']
            descriptor = catalog()[operation['skill']]
            binding = config['assets'][descriptor.get('asset_role','workpiece')]['parts'][operation['part']]
            if 'limits_m' in operation:
                binding = {**binding, 'limits_m':operation['limits_m']}
            if 'criteria' in operation:
                binding = {**binding,'criteria':operation['criteria']}
            plugin = implementation(name,run/'source')
            if hasattr(plugin,'audit_native'):
                result = plugin.audit_native(run,window,samples,binding,index)
            else:
                result = plugin.audit(samples,binding,index)
            result['interval_s'] = [window['start_s'], previous_end]
            if name=='press_plunger' and 'limits_m' in operation:
                starts=[e['sim_time'] for e in events if e['event']=='step_started'
                        and e['step']['skill']==name and e['step']['parameters'].get('operation')==index]
                if operation['part']!=previous_part:
                    series_start=min(starts) if starts else None
                previous_part=operation['part']
                if not starts or series_start is None:
                    result.update(passed=False,reason='PLUNGER_OPERATION_START_MISSING')
                else:
                    rows=[r for r in observations if series_start<=r['sim_time']<=previous_end]
                    times=np.asarray([r['sim_time'] for r in rows])
                    tick=1./120
                    if (len(times)<24 or times[0]-series_start>tick+.0001 or previous_end-times[-1]>tick+.0001
                            or not np.allclose(np.diff(times),tick,rtol=0.,atol=.0001)):
                        result.update(passed=False,reason='PLUNGER_OBSERVATION_MISSING')
                    else:
                        positions=np.asarray([r['poses']['composed_actor'] for r in rows])[:,:3,3]
                        drift=float(np.max(np.linalg.norm(positions-positions[0],axis=1)))
                        result.update(sequence_tool_movement_m=drift,sequence_interval_s=[series_start,previous_end],
                                      execution_attempts=len(starts))
                        if not np.isfinite(drift) or drift>operation['limits_m']['drift']:
                            result.update(passed=False,reason='FIXTURE_DISPLACED_DURING_PRESS_SEQUENCE')
            else:
                previous_part=None
        checks[f'{name}_{index}'] = result['passed']
        metrics[f'{name}_{index}'] = result
    return checks,metrics
