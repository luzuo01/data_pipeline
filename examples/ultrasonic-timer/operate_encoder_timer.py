"""Isaac Sim contact and independent timer reconstruction for a cleaner panel."""
import json
import math

import numpy as np


DETENT = math.pi/12
STROKE = .0025
DURATION = 60


def validate_asset(stage, root, binding):
    from pxr import UsdPhysics
    for name, kind in (('turn_joint',UsdPhysics.RevoluteJoint),('press_joint',UsdPhysics.PrismaticJoint)):
        prim = stage.GetPrimAtPath(root.AppendPath(binding[name]))
        if not prim or not prim.IsA(kind):
            return 'The timer knob requires both a revolute joint and an axial prismatic joint'
    for name in ('carriage','prim','turn_tab'):
        if not stage.GetPrimAtPath(root.AppendPath(binding[name])):
            return 'The cleaner panel joint or contact body is missing'
    press = UsdPhysics.PrismaticJoint.Get(stage,root.AppendPath(binding['press_joint']))
    turn = UsdPhysics.RevoluteJoint.Get(stage,root.AppendPath(binding['turn_joint']))
    if (press.GetAxisAttr().Get()!='X' or turn.GetAxisAttr().Get()!='X' or
            press.GetBody0Rel().GetTargets()!=[root.AppendChild('entity')] or
            press.GetBody1Rel().GetTargets()!=[root.AppendPath(binding['carriage'])] or
            turn.GetBody0Rel().GetTargets()!=[root.AppendPath(binding['carriage'])] or
            turn.GetBody1Rel().GetTargets()!=[root.AppendPath(binding['prim'])]):
        return 'Cleaner panel joint frames and bodies do not match'
    return None


def tracked_parts(binding, index):
    return {f'cleaner_carriage{index}':binding['carriage']}


def device_sensor(binding, index):
    """Virtual timer electronics driven only by the measured mechanical joint poses."""
    pending, confirmed, pressed, running = None, 0, False, False
    previous_detent = 0
    origin = None

    def observe(poses, sim_time):
        nonlocal origin, previous_detent, pending, confirmed, pressed, running
        base = np.asarray(poses['composed_reference'])
        rotor = np.asarray(poses[f'actuator{index}'])
        carriage = np.asarray(poses[f'cleaner_carriage{index}'])
        relative = base[:3,:3].T @ rotor[:3,:3]
        angle = math.atan2(relative[2,1], relative[1,1])
        slider = float(base[:3,0] @ (carriage[:3,3]-base[:3,3]))
        if origin is None:
            origin = (angle, slider)
        detent = round((origin[0]-angle)/DETENT)
        down = slider-origin[1] >= (.0009 if pressed else STROKE)
        if not running and detent != previous_detent:
            pending = max(0, (confirmed if pending is None else pending) + detent-previous_detent)
        if down and not pressed and not running:
            if pending is not None:
                confirmed, pending = pending, None
            elif confirmed:
                running = True
        pressed, previous_detent = down, detent
        return dict(powered=True, pending=pending, confirmed=confirmed, pressed=pressed,
                    running=running, angle_rad=angle, stroke_m=slider-origin[1])
    return observe


def audit(samples, binding, index):
    target = binding['criteria']['minutes']
    states = [r.get('devices', {}).get(str(index)) for r in samples]
    times = [r['sim_time'] for r in samples]
    if (len(states)<5 or not np.allclose(np.diff(times),1/120,rtol=0,atol=.0001)
            or not all(s and s['powered'] for s in states)):
        return dict(passed=False, reason='PANEL_OBSERVATIONS_MISSING')
    phase = 0
    transitions = []
    for stamp, s in zip(times, states):
        if phase==0:
            ok = not s['pressed'] and not s['running'] and s['confirmed']==0 and s['pending'] is None
            if not ok:
                break
        elif phase==1:
            ok = not s['pressed'] and s['pending']==target
            if s['pressed'] or s['running']:
                break
        elif phase==2:
            ok = s['pressed'] and not s['running'] and s['confirmed']==target and s['pending'] is None
            if s['running'] or s['pressed'] and not ok:
                break
        elif phase==3:
            ok = not s['pressed'] and not s['running'] and s['confirmed']==target and s['pending'] is None
            if s['running']:
                break
        else:
            ok = s['pressed'] and s['running'] and s['confirmed']==target and s['pending'] is None
            if s['pressed'] and not ok:
                break
        if ok:
            transitions.append(dict(time_s=stamp, **s))
            phase += 1
            if phase==5:
                break
    return dict(passed=phase==5, reason=None if phase==5 else 'PANEL_SEQUENCE_INCOMPLETE',
                minutes=target, transitions=transitions)


def fingertip_offset(corners, rotation, direction):
    distal = corners[corners[:,2] >= corners[:,2].max()-.006] @ rotation.T
    projected = distal @ direction
    return distal[np.argmax(projected)]


def panel_poses(fixture, point, direction, corners, distance, preferred=None):
    from scipy.spatial.transform import Rotation

    front, up = fixture[:3,0], fixture[:3,2]
    rotations = [] if preferred is None else [preferred]
    for tilt in np.deg2rad([40.,20.,55.,0.]):
        forward = np.cos(tilt)*front-np.sin(tilt)*up
        across = np.cross(up,forward)
        across /= np.linalg.norm(across)
        frame = np.column_stack((np.cross(across,forward),across,forward))
        rotations.extend(frame @ Rotation.from_euler('z',roll,degrees=True).as_matrix() for roll in (0.,180.))
    result = []
    for rotation in rotations:
        near = np.eye(4)
        near[:3,:3] = rotation
        near[:3,3] = point-fingertip_offset(corners,rotation,direction)-.005*direction
        approach = near.copy()
        approach[:3,3] -= .035*front
        pressed = near.copy()
        pressed[:3,3] += (distance+.005)*direction
        result.append((approach,near,pressed))
    return result


def contact(executor, object_name, point, direction, distance, label, allowed, *, read_angle=None, goal_angle=None, radius=None, panel=None, minutes=None):
    from scipy.spatial.transform import Rotation
    from skill_executor import SkillFailure
    from task_plugins import load

    robot, arm = executor.robot, executor.arm('operator')
    fixture = executor.ops.pose(robot,object_name)
    direction = fixture[:3,:3] @ np.asarray(direction)
    point = fixture[:3,:3] @ np.asarray(point)+fixture[:3,3]
    robot.close_gripper(arm)
    robot.client.run_step(18)
    tcp = robot.get_ee_pose(arm)
    points = executor.geometry.gripper_contact_vertices(arm)
    corners = (points-tcp[:3,3]) @ tcp[:3,:3]
    preferred = executor.geometry.cache.get('cleaner_panel_rotation')
    routes = panel_poses(fixture,point,direction,corners,distance,preferred)
    planner = load(executor.spec['task_plugin'])
    path = robot.get_object_prim_path(object_name).rsplit('/entity',1)[0]
    obstacles = [path+'/'+part for part in allowed]
    empty = {'role':'operator','object':'gripper'}
    last = {}
    while routes:
        try:
            arrived = executor.ops.move(robot,'gripper',arm,np.asarray([route[0] for route in routes]),label+'_approach')
        except SkillFailure as exc:
            if exc.kind != 'native_action_failed_before_rollback':
                raise
            arrived = False
        if not arrived:
            break
        tcp = robot.get_ee_pose(arm)
        def approach_error(route):
            target = route[0]
            position = np.linalg.norm(target[:3,3]-tcp[:3,3])
            rotation = Rotation.from_matrix(tcp[:3,:3].T@target[:3,:3]).magnitude()
            return position+.06*rotation
        approach,near,pressed = routes.pop(min(range(len(routes)),key=lambda i:approach_error(routes[i])))
        error = float(approach_error((approach,)))
        executor.event('cleaner_contact_approach',phase=label,error=error,measured=tcp,target=approach)
        if error > .035:
            last = {'reason':'standoff_tracking_error','error':error}
            continue
        try:
            with executor.contact_planning(obstacles):
                last = planner.checked_path(robot,(tcp,approach,near),label+'_precontact')
                if last.get('success') is not True:
                    try:
                        executor.follow_local_pose(empty,near,label+'_dense_precontact')
                    except SkillFailure as exc:
                        if exc.details.get('planner_accepted'):
                            raise
                        last = {**last,'dense_path':exc.details}
                        continue
                if read_angle is None:
                    targets = [pressed]
                else:
                    # Advance along the local tangent in sub-detent increments.
                    # Stop from the measured rotor angle, independently of tool travel.
                    travel = np.linalg.norm(pressed[:3,3]-near[:3,3])
                    count = max(1, math.ceil(travel / (radius * DETENT / 5)))
                    targets = []
                    for fraction in np.linspace(0., 1., count + 1)[1:]:
                        pose = near.copy()
                        pose[:3,3] += fraction * (pressed[:3,3]-near[:3,3])
                        targets.append(pose)
                for pose in targets:
                    if read_angle is not None and read_angle() <= goal_angle + DETENT/12:
                        break
                    result = planner.checked_path(robot,(robot.get_ee_pose(arm),pose),label+'_contact')
                    if result.get('success') is not True:
                        raise SkillFailure('CLEANER_PANEL_UNREACHABLE',{'phase':label+'_contact','native':result})
                robot.client.run_step(18)
                if panel is not None:
                    # Reuse this collision-checked approach for both physical presses.
                    # Observe the first pressed state and the intervening spring return.
                    for phase, pose, down, active in (
                            ('confirm', None, True, False),
                            ('release', near, False, False),
                            ('start', pressed, True, True)):
                        if pose is not None:
                            result = planner.checked_path(robot,(robot.get_ee_pose(arm),pose),phase)
                            if result.get('success') is not True:
                                raise SkillFailure('CLEANER_PANEL_UNREACHABLE',{'phase':phase,'native':result})
                            robot.client.run_step(8)
                        observed = panel()
                        if (observed['confirmed'] != minutes or observed['pending'] is not None
                                or observed['pressed'] != down or observed['running'] != active):
                            raise SkillFailure('CLEANER_PRESS_NOT_OBSERVED',dict(phase=phase,**observed))
                result = planner.checked_path(robot,(robot.get_ee_pose(arm),near,approach),label+'_withdraw')
                if result.get('success') is not True:
                    raise SkillFailure('CLEANER_PANEL_UNREACHABLE',{'phase':label+'_withdraw','native':result})
        finally:
            executor.restore_contact_planning()
        executor.geometry.cache['cleaner_panel_rotation'] = near[:3,:3].copy()
        return
    raise SkillFailure('CLEANER_PANEL_UNREACHABLE',{'phase':label,'native':last})


def execute(executor, params):
    from skill_executor import SkillFailure
    config = executor.spec['placement_geometry']
    index = params['operation']
    binding = config['assets']['reference']['parts'][params['part']]
    criteria = config['goal']['operations'][index]['criteria']
    target = criteria['minutes']
    if int(target) != target:
        raise SkillFailure('NON_INTEGER_TIMER_SETTING', {})
    reference = executor.spec['bindings']['reference']
    start = executor.state()['sim_time']
    trace = executor.folder/'object-physics-120hz.jsonl'
    def sample():
        # Consume the last complete high-rate observation from this physical episode.
        with trace.open('rb') as stream:
            stream.seek(0,2)
            stream.seek(max(0,stream.tell()-65536))
            lines = stream.read().split(b'\n')
        return json.loads(lines[-2])

    def state():
        return sample()['devices'][str(index)]

    initial = sample()
    origin = initial['devices'][str(index)]['angle_rad']
    rotor = np.asarray(initial['poses'][f'actuator{index}'])
    base = np.asarray(initial['poses']['composed_reference'])
    center = base[:3,:3].T @ (rotor[:3,3]-base[:3,3])
    rest_tab = np.asarray(binding['turn_tab_m'])
    radial = rest_tab[1:] - center[1:]
    radius = float(np.linalg.norm(radial))
    previous_cycle_s = 0.0
    for _ in range(2*int(target)+2):
        panel = state()
        if panel['pending']==target:
            break
        if panel['running'] or (panel['pending'] or 0)>target:
            raise SkillFailure('CLEANER_DIAL_NOT_SET',panel)
        angle = panel['angle_rad']-origin
        rotation = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        tab = rest_tab.copy()
        tab[1:] = center[1:] + rotation @ radial
        # The declared tab point is on the negative tangent face in the home position.
        tangent = np.r_[0.,rotation @ np.array([1.,0.])]
        goal_angle = origin - min(int(target),(panel['pending'] or 0)+1)*DETENT
        t0 = sample()['sim_time']
        a0 = panel['angle_rad']
        executor.robot.client.run_step(18)
        latest = sample()
        velocity = (latest['devices'][str(index)]['angle_rad']-a0)/(latest['sim_time']-t0)
        if (panel['pending'] or 0)+1 == target:
            # Keep the predicted free rotation inside the target encoder bin while
            # travelling to the button. Reserve a quarter-bin margin on both sides.
            goal_angle -= np.clip(velocity * previous_cycle_s, -DETENT/4, DETENT/4)
        contact(executor,reference,tab,tangent,radius*DETENT*1.5,
                'turn_timer',[binding['prim']],read_angle=lambda: state()['angle_rad'],
                goal_angle=goal_angle,radius=radius)
        executor.robot.client.run_step(15)
        previous_cycle_s = sample()['sim_time']-t0
    if state()['pending']!=target:
        raise SkillFailure('CLEANER_DIAL_NOT_SET',state())
    contact(executor,reference,binding['press_face_m'],[1,0,0],.005,'press_timer',[binding['prim']],
            panel=state,minutes=target)
    end = executor.state()['sim_time']
    executor.event('composed_operation_window',operation=index,start_s=start,end_s=end)
    rows = [json.loads(line) for line in trace.read_bytes().splitlines()]
    result = audit([r for r in rows if start<=r['sim_time']<=end],{**binding,'criteria':criteria},index)
    if not result['passed']:
        raise SkillFailure(result['reason'], result)
