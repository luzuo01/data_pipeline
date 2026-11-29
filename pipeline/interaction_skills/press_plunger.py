"""Press a registered prismatic tool button through native physical contact."""

import json
import re

import numpy as np
from scipy.spatial.transform import Rotation


def validate_asset(stage, root, binding):
    from pxr import UsdPhysics

    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*(/[a-zA-Z_][a-zA-Z0-9_]*)*',binding['joint']):
        return 'Invalid relative joint path'
    axis=np.asarray(binding['axis'],dtype=float)
    face=np.asarray(binding['face_m'],dtype=float)
    if (axis.shape!=(3,) or not np.isclose(np.linalg.norm(axis),1.) or face.shape!=(3,) or
            not np.isfinite(face).all() or not 0.<float(binding['travel_m'])<.10):
        return 'Invalid actuator interaction geometry'
    joint=stage.GetPrimAtPath(root.AppendPath(binding['joint']))
    actuator=stage.GetPrimAtPath(root.AppendPath(binding['prim']))
    if (not joint or not joint.IsA(UsdPhysics.PrismaticJoint) or not actuator or
            not actuator.HasAPI(UsdPhysics.RigidBodyAPI)):
        return 'Required native actuator body or prismatic joint is missing'
    native=UsdPhysics.PrismaticJoint(joint)
    if (native.GetBody0Rel().GetTargets()!=[root.AppendChild('entity')] or
            native.GetBody1Rel().GetTargets()!=[actuator.GetPath()] or
            native.GetUpperLimitAttr().Get()-native.GetLowerLimitAttr().Get()<.9*binding['travel_m']):
        return 'Native joint endpoints or travel do not match the declared actuator'
    return None


def audit(samples, binding, index):
    if len(samples)<24:
        return {'passed':False,'reason':'PLUNGER_OBSERVATION_MISSING','samples':len(samples)}
    axis = np.asarray(binding['axis'],dtype=float)
    positions = []
    actor_positions = []
    for row in samples:
        body = np.asarray(row['poses']['composed_actor'])
        button = np.asarray(row['poses'][f'actuator{index}'])
        positions.append(float(axis @ body[:3,:3].T @ (button[:3,3]-body[:3,3])))
        actor_positions.append(body[:3,3])
    values = np.asarray(positions)
    initial = float(np.median(values[:6]))
    peak = float(np.max(values[6:-12])-initial)
    residual = float(np.abs(values[-12:]-initial).max())
    movement = float(np.max(np.linalg.norm(np.asarray(actor_positions)-actor_positions[0],axis=1)))
    limit = float(binding['travel_m'])
    limits = binding.get('limits_m', {'stroke': .7*limit, 'reset': .0018, 'drift': .008})
    times = [row.get('sim_time') for row in samples]
    invalid_clock = any(t is not None for t in times) and (
        any(t is None for t in times) or not np.isfinite(times).all() or np.any(np.diff(times)<=0))
    reason = ('PLUNGER_OBSERVATION_INVALID' if invalid_clock or not np.isfinite([peak, residual, movement]).all() else
              'PLUNGER_TRAVEL_NOT_REACHED' if peak < limits['stroke'] else
              'PLUNGER_NOT_RESET' if residual > limits['reset'] else
              'FIXTURE_DISPLACED' if movement > limits['drift'] else None)
    return {'passed':reason is None,'reason':reason,'peak_m':peak,'residual_m':residual,
            'tool_movement_m':movement,'limits_m':limits,'samples':len(samples)}


def execute(executor, params):
    from skill_executor import SkillFailure
    from task_plugins import load

    spec,robot,ops = executor.spec,executor.robot,executor.ops
    plugin = load(spec['task_plugin'])
    tool,role = params['object'],params['role']
    arm = executor.arm(role)
    part = spec['placement_geometry']['assets']['workpiece']['parts'][params['part']]
    operation = spec['placement_geometry']['goal']['operations'][params['operation']]
    if 'limits_m' in operation:
        part = {**part, 'limits_m':operation['limits_m']}
    if role in executor.holding or not plugin.verify_relation(executor,{}):
        raise SkillFailure('FIXTURE_BINDING_NOT_SEATED',{'object':tool})
    entity = robot.get_object_prim_path(tool).rsplit('/entity',1)[0]
    actuator = entity+'/'+part['prim']
    axis = np.asarray(part['axis'],dtype=float)
    body = ops.pose(robot,tool)
    direction = body[:3,:3] @ axis
    # Tool Z points along the part's pressing axis. Orient the jaws vertically
    # relative to the bench to expose a single contact end.
    perpendicular = [0.,1.,0.] if abs(direction[2])>.95 else [0.,0.,1.]
    across = np.cross(perpendicular,direction)
    across /= np.linalg.norm(across)
    rotation = np.column_stack((np.cross(across,direction),across,direction))
    rotation = Rotation.from_matrix(rotation).as_matrix()
    button = plugin.part_pose(robot,tool,part['prim'])
    face = button[:3,3] + body[:3,:3] @ np.asarray(part['face_m'])
    arm_pose = np.eye(4)
    arm_pose[:3,:3] = rotation
    # A horizontal actuator sits close to the support, including when qualification
    # starts with the tool already seated. Turn the jaws in free space above it.
    overhead = abs(direction[2])<.35
    arm_pose[:3,3] = face - direction*(.105 if overhead else .079)
    alternate = arm_pose.copy()
    alternate[:3,:3] = rotation @ Rotation.from_euler('z',np.pi).as_matrix()
    approaches = np.stack((arm_pose,alternate))
    if overhead:
        approaches[:,2,3] += .095
    robot.close_gripper(arm)
    cache = getattr(getattr(executor,'geometry',None),'cache',{})
    key = ('press_standoff',arm,actuator)
    previous = cache.get(key)
    reuse = False
    if previous is not None:
        tcp = robot.get_ee_pose(arm)
        expected = face + body[:3,:3] @ previous['offset']
        displacement = tcp[:3,3]-expected
        # The rack can shift slightly after a press. Only reuse the unloaded
        # hand posture when it is still behind the face and aligned with it.
        axial = float(displacement @ direction)
        reuse = (-.012 <= axial <= .002 and np.linalg.norm(displacement-axial*direction) <= .003
                 and np.linalg.norm(tcp[:3,:3]-previous['rotation']) <= .10)
    if not reuse:
        try:
            approached=ops.move(robot,'gripper',arm,approaches,'approach_plunger')
        except SkillFailure as exc:
            raise SkillFailure('PLUNGER_UNREACHABLE',{'phase':'approach','cause':exc.kind}) from exc
        if not approached:
            raise SkillFailure('PLUNGER_UNREACHABLE',{'phase':'approach'})
        if overhead:
            start_pose = robot.get_ee_pose(arm)
            standoff = start_pose.copy()
            standoff[:3,3] = arm_pose[:3,3]
            checked = plugin.checked_path(robot,(start_pose,standoff),'plunger_standoff_descent')
            if checked.get('success') is not True:
                # Try the other jaw orientation if the descent from the selected
                # overhead pose has no collision-free IK solution.
                other = max(approaches,key=lambda pose:np.linalg.norm(pose[:3,:3]-start_pose[:3,:3]))
                if ops.move(robot,'gripper',arm,np.asarray([other]),'alternate_plunger_approach'):
                    start_pose=robot.get_ee_pose(arm)
                    standoff[:3,:3]=start_pose[:3,:3]
                    checked=plugin.checked_path(robot,(start_pose,standoff),'alternate_plunger_descent')
                if checked.get('success') is not True:
                    raise SkillFailure('PLUNGER_UNREACHABLE',{'phase':'standoff','native':checked})
    else:
        executor.event('plunger_standoff_reused',operation=params['operation'])
    robot.client.run_step(18)
    if not plugin.verify_relation(executor,{}):
        raise SkillFailure('FIXTURE_DISPLACED_DURING_APPROACH',{'object':tool})
    body = ops.pose(robot,tool)
    direction = body[:3,:3] @ axis
    button = plugin.part_pose(robot,tool,part['prim'])
    face = button[:3,3] + body[:3,:3] @ np.asarray(part['face_m'])
    start = executor.state()['sim_time']
    tcp = robot.get_ee_pose(arm)
    hand,_ = executor.geometry.gripper_collision_points(arm)
    projection = float(np.max((hand-tcp[:3,3])@direction))
    near,pressed = tcp.copy(),tcp.copy()
    near[:3,3] = face-direction*(projection+.007)
    pressed[:3,3] = face+direction*(.92*float(part['travel_m'])-projection)
    empty = {'role':role,'object':'gripper'}
    try:
        with executor.contact_planning([actuator]):
            executor.follow_local_pose(empty,near,'approach_actuator_contact')
            executor.follow_local_pose(empty,pressed,'press_actuator')
            robot.client.run_step(24)
            limits=part.get('limits_m')
            if limits:
                current_body=ops.pose(robot,tool)
                current_button=plugin.part_pose(robot,tool,part['prim'])
                before=body[:3,:3].T @ (button[:3,3]-body[:3,3])
                after=current_body[:3,:3].T @ (current_button[:3,3]-current_body[:3,3])
                stroke=float(axis @ (after-before))
                drift=float(np.linalg.norm(current_body[:3,3]-body[:3,3]))
                if 0 < stroke < limits['stroke'] and drift < limits['drift']:
                    correction=min(limits['stroke']-stroke+.0005,.3*part['travel_m'],
                                   part['travel_m']-stroke,.003)
                    if correction>0:
                        adjusted=robot.get_ee_pose(arm).copy()
                        adjusted[:3,3]+=correction*(current_body[:3,:3] @ axis)
                        executor.follow_local_pose(empty,adjusted,'complete_measured_plunger_stroke')
                        robot.client.run_step(24)
            executor.follow_local_pose(empty,near,'unload_actuator')
    except SkillFailure as exc:
        raise SkillFailure('PLUNGER_UNREACHABLE',{'phase':'contact','cause':exc.kind}) from exc
    cache[key]={'offset':body[:3,:3].T @ (near[:3,3]-face),'rotation':tcp[:3,:3].copy()}
    robot.client.run_step(84)
    end = executor.state()['sim_time']
    index = params['operation']
    path = executor.folder/'object-physics-120hz.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = audit([row for row in rows if start<=row['sim_time']<=end],part,index)
    executor.event('composed_operation_measurement',operation=index,**result)
    if not result['passed']:
        raise SkillFailure(result['reason'],result)
    executor.event('composed_operation_window',operation=index,start_s=start,end_s=end)
