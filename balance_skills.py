"""Native RobotAPI skills for the ChemLab medicine-vial weighing task."""

from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


TASK = 'weigh_medicine_vial'
VIAL = 'medicine_vial'
BALANCE = 'balance'
XPR_OPENING = .107
UP = np.array([0., 0., 1.])


def segment(start, end):
    distance = np.linalg.norm(end[:3, 3] - start[:3, 3])
    rotation = Rotation.from_matrix(np.stack((start[:3, :3], end[:3, :3])))
    angle = (rotation[0].inv() * rotation[1]).magnitude()
    count = max(3, int(np.ceil(max(distance / .008, angle / .07))) + 1)
    fractions = np.linspace(0., 1., count)
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    poses[:, :3, :3] = Slerp([0., 1.], rotation)(fractions).as_matrix()
    poses[:, :3, 3] = np.linspace(start[:3, 3], end[:3, 3], count)
    return poses


def phase(name, poses, mode='world', **options):
    return {'name': name, 'mode': mode, 'poses': np.asarray(poses).tolist(), **options}


def tcp(position, orientation):
    result = np.eye(4)
    result[:3, :3] = orientation
    result[:3, 3] = position
    return result


class BalanceSkills:
    def __init__(self, executor):
        self.e = executor
        self.robot = executor.robot
        self.fixture = executor.spec['balance']
        self.top = self.fixture['entry'] == 'top'
        self.direction = np.array([0., 0., 1.] if self.top else [-1., 0., 0.])
        self.door_axis = np.array([0., 1., 0.])
        self.door_path = self.robot.get_object_prim_path(BALANCE, self.fixture['door'])
        self.vial_path = self.robot.get_object_prim_path(VIAL)
        self.pan_path = self.robot.get_object_prim_path(BALANCE, 'Pan')
        self.xpr_route = None
        self.xpr_exit = None
        self.xpr_clear_index = None
        self.xpr_retract_ratio = None
        self.xpr_release_ratio = None
        self.px_grasp_ratio = None
        self.px_at_entrance = False
        self.px_clearance_path = None
        self.px_clear_of_pan = False
        self.px_release_position = None

    def fail(self, reason, **details):
        from skill_executor import SkillFailure
        raise SkillFailure(reason, details)

    def frame(self):
        return self.e.ops.pose(self.robot, BALANCE)

    def position(self, local):
        frame = self.frame()
        return frame[:3, :3] @ local + frame[:3, 3]

    def door_position(self):
        pose = self.robot.robot.get_prim_world_pose(self.door_path)
        return float((pose[:3, 3] - self.frame()[:3, 3]) @ self.door_axis)

    def free(self, arm, position, rotation, label):
        if not self.e.ops.move(self.robot, 'gripper', arm, tcp(position, rotation), label):
            self.fail('balance_free_motion_failed', phase=label, goal=list(position))

    def straight(self, arm, goal, label):
        from client.llm_gen.robot_api import FollowTrajectoryConfig

        start = self.robot.get_ee_pose(arm)
        count = max(3, int(np.linalg.norm(start[:3, 3] - goal) / .005) + 1)
        positions = np.linspace(start[:3, 3], goal, count)
        quat = Rotation.from_matrix(start[:3, :3]).as_quat()[[3, 0, 1, 2]]
        waypoints = np.column_stack((positions, np.tile(quat, (count, 1))))
        config = FollowTrajectoryConfig(action_description={'zh': label, 'en': label})
        if not self.robot.follow_trajectory('gripper', waypoints, arm=arm, trajectory_config=config):
            self.fail('balance_contact_motion_failed', phase=label, goal=list(goal))

    def slide_balance_door(self, params):
        arm = self.e.arm(params['role'])
        opening = params['mode'] == 'open'
        measured = self.door_position()
        minimum_open = XPR_OPENING if self.top else .09
        goal = (.114 if self.top else .104) if opening else .001
        if (opening and measured >= minimum_open) or (not opening and abs(measured) < .003):
            self.e.facts.add('door:' + params['mode'])
            return
        if self.top:
            rotation = Rotation.from_euler('z', np.pi).as_matrix() @ Rotation.from_euler('x', np.pi).as_matrix()
        else:
            rotation = Rotation.from_euler('y', np.pi / 2).as_matrix() @ Rotation.from_euler('z', np.pi).as_matrix()
        offset = self.direction * .042
        handle = self.position(self.fixture['handle_local_m']) + offset
        grasp = handle + self.door_axis * measured
        self.robot.open_gripper(arm)
        if not self.top and opening:
            self.free(arm, np.array([grasp[0] - .03, -.15, grasp[2]]), rotation, 'approach_side_door_clearance')
            self.straight(arm, grasp + self.direction * .030, 'approach_balance_handle')
        else:
            self.free(arm, grasp + self.direction * .030, rotation, 'approach_balance_handle')
        try:
            with self.e.contact_planning([self.door_path]):
                self.straight(arm, grasp, 'contact_balance_handle')
                self.robot.close_gripper(arm)
                self.straight(arm, handle + self.door_axis * goal, 'slide_balance_door_' + params['mode'])
                self.robot.open_gripper(arm)
                self.straight(arm, self.robot.get_ee_pose(arm)[:3, 3] + self.direction * .03, 'withdraw_from_balance_handle')
        finally:
            self.e.restore_contact_planning()
        measured = self.door_position()
        self.e.event('balance_door_measurement', mode=params['mode'], slide_position_m=measured)
        if (opening and measured < minimum_open) or (not opening and abs(measured) >= .004):
            self.fail('balance_door_did_not_move', mode=params['mode'], slide_position_m=measured)
        self.e.facts.add('door:' + params['mode'])

    def grasp_vial(self, params):
        arm = self.e.arm(params['role'])
        before = self.e.ops.pose(self.robot, VIAL)
        self.e.ops.note(self.robot, 'model_snapshot',
                        snapshot=self.robot.client.command_any({'command':'ProjectKinematicSnapshot'}))
        if self.top:
            return self.xpr_pick(params, arm, before)
        rotation = Rotation.from_euler('y', np.pi / 2).as_matrix() @ Rotation.from_euler('z', np.pi).as_matrix()
        # Center the finger pads below the upper rim of the cap. Grasping the
        # upper edge lets the vial pitch out of the jaws during the side carry.
        offset = np.array([-.018, 0., .024])
        grasp = before[:3, 3] + offset
        self.robot.open_gripper(arm)
        self.free(arm, grasp + self.direction * .12, rotation, 'approach_medicine_vial')
        if not self.xpr_follow(arm, tcp(grasp,rotation), 'contact_medicine_vial', mode='contact')['success']:
            self.fail('px_vial_contact_unreachable')
        self.robot.close_gripper(arm)
        self.xpr_lift(params, arm, before)
        self.e.event('px_vial_grasp_measured', vial_pose=self.e.ops.pose(self.robot,VIAL),
                     hand_pose=self.robot.get_ee_pose(arm))

    def accept_pick(self, params, arm, before, *, attached=False):
        measured = self.e.ops.pose(self.robot, VIAL)
        lift = float(measured[2, 3] - before[2, 3])
        if lift < .08:
            self.fail('medicine_vial_grasp_not_retained', lift_m=lift)
        self.e.ops.note(self.robot, 'pick_result', object=VIAL, api_success=True, lift_m=lift)
        self.e.holding[params['role']] = VIAL
        self.e.held_transforms[params['role']] = np.linalg.inv(self.robot.get_ee_pose(arm)) @ measured
        self.e.facts.discard('released:' + VIAL)
        if not attached:
            self.robot.client.attach_obj(prim_paths=[self.vial_path], is_right=arm == 'right')
        self.e.ops.note(self.robot, 'model_snapshot_after_grasp',
                        snapshot=self.robot.client.command_any({'command':'ProjectKinematicSnapshot'}))

    def xpr_query(self, phases, *, execute=False, forecast=False, cache_carry=False, cache_release=False):
        result = self.robot.client.command_any({
            'command': 'ProjectXprExecute' if execute else 'ProjectXprPreflight',
            'phases': phases, 'forecast': forecast, 'cache_carry': cache_carry, 'cache_release': cache_release,
        })
        if not isinstance(result, dict) or 'success' not in result:
            self.fail('xpr_planner_response_invalid', phases=[p['name'] for p in phases])
        if not result['success']:
            self.e.event('xpr_candidate_rejected', **result)
        return result

    def xpr_follow(self, arm, target, label, *, mode='world', poses=None):
        if poses is None:
            poses = segment(self.robot.get_ee_pose(arm), target)[1:]
        return self.xpr_query([phase(label, poses, mode, settle=.4)], execute=True)

    def xpr_routes(self, object_to_hand):
        frame = self.frame()
        hand_yaw = np.rad2deg(np.arctan2(object_to_hand[1,0], object_to_hand[0,0]))
        # In-plane rotation of the cylindrical vial is free. Keep the pan footprint
        # inside its rim, with a 2 mm release gap above the contact surface.
        for wrist, x, y, shift in ((152., .0169, .0002, 0.),
                                   (333., -.0089, -.0035, 0.),
                                   (155., .010, -.00175, 0.),
                                   (180., .025, -.006, 0.),
                                   (180., .012, -.012, 15.),
                                   (330., .010, .00025, 35.),
                                   (165., -.014, -.00375, 0.),
                                   (195., .008, -.014, -20.),
                                   (145., .018, -.008, 15.),
                                   (180., 0., -.008, 0.)):
            yaw = wrist - hand_yaw
            yaw_end = Rotation.from_euler('z', yaw + shift, degrees=True).as_matrix()
            yaw_begin = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
            high = frame @ tcp(np.array([x, y, .3715]), yaw_begin)
            middle = frame @ tcp(np.array([x, y, .2365]), yaw_begin)
            final = frame @ tcp(np.array([x, y, .1415]), yaw_end)
            if shift:
                middle[:2, 3] -= np.array([.008, .008]) * np.sign(shift)
                yield np.concatenate((segment(high, middle), segment(middle, final)[1:]))
            else:
                yield segment(high, final)

    def xpr_measured_route(self, object_to_hand, release_z):
        # Clearance measured for the XPR door, front glass, and native G2
        # gripper/camera envelope after the lifted-vial server trial.
        frame = self.frame()
        hand_yaw = np.rad2deg(np.arctan2(object_to_hand[1,0], object_to_hand[0,0]))
        knots = [( .004, .00025, .3715, 145.2),
                 ( .004, .00025, .2065, 145.2),
                 ( .004, .00025, .2015, 155.2),
                 ( .004, .00025, .1965, 155.2),
                 ( .004, .00225, .1915, 165.2),
                 ( .004, .00225, release_z, 165.2)]
        poses = [frame @ tcp([x,y,z], Rotation.from_euler('z',yaw-hand_yaw,degrees=True).as_matrix())
                 for x,y,z,yaw in knots]
        return np.concatenate([poses[:1], *[segment(a,b)[1:] for a,b in zip(poses[:-1],poses[1:])]])

    def xpr_wrist_clearance_route(self, object_to_hand, final_offset):
        """Use the calibrated camera corridor with the current in-hand vial orientation."""
        hand_yaw = np.rad2deg(np.arctan2(object_to_hand[1,0], object_to_hand[0,0]))
        fixture = self.frame()
        knots = [(.0091,-.0047,.4050,145.2), (.0069,-.0035,.3446,145.4),
                 (.0080,-.0018,.2701,145.4), (.0100,-.0006,.2487,148.7),
                 (.0114,.0002,.2423,154.2), (.0132,.0036,.2397,159.0),
                 (.0132,.0083,.2382,163.9), (.0142,.0045,.1912,165.5)]
        poses = []
        for x,y,z,yaw in knots:
            rotation = Rotation.from_euler('z',yaw-hand_yaw,degrees=True).as_matrix()
            offset = np.clip((.270-z)/.079,0.,1.) * np.asarray(final_offset)
            poses.append(fixture @ tcp(np.asarray([x,y,z])+offset, rotation @ object_to_hand[:3,:3]))
        return np.concatenate([poses[:1], *[segment(a,b)[1:] for a,b in zip(poses[:-1],poses[1:])]])

    def xpr_carry_targets(self, bottle, route, offset=None):
        start = route[0]
        lifted = bottle.copy()
        lifted[2, 3] = max(lifted[2,3], start[2, 3] - .10)
        transfer = segment(lifted, start)
        clear = transfer[len(transfer)//2].copy()
        clear[1, 3] = lifted[1, 3]
        clear[2, 3] = start[2, 3]
        if offset is not None:
            lifted[:3,3] = bottle[:3,3] + np.asarray(offset)
            slerp = Slerp([0.,1.], Rotation.from_matrix(np.stack((bottle[:3,:3], start[:3,:3]))))
            lifted[:3,:3] = slerp([.4]).as_matrix()[0]
            clear = start.copy()
            clear[:3,3] = self.position([.06,-.20,.3715])
        return [('lift_for_balance', lifted), ('transfer_to_clearance', clear),
                ('transfer_above_balance', start)]

    def xpr_carry(self, bottle, object_to_hand, route, offsets=None):
        paths = []
        for label, target in self.xpr_carry_targets(bottle, route, offsets):
            paths.append(phase(label, segment(bottle,target)[1:] @ object_to_hand, 'payload'))
            bottle=target
        return paths + [phase('insert_through_top', route[1:] @ object_to_hand, 'payload')]

    def xpr_pick(self, params, arm, bottle):
        if self.door_position() < XPR_OPENING:
            self.fail('balance_entry_not_open', opening_m=self.door_position())
        self.robot.open_gripper(arm)
        down = Rotation.from_euler('x', np.pi).as_matrix()
        grips = [(152., 5.5, 6.6, [.0046, -.0044, .036]),
                 (145., 5.5, 6.6, [.004, -.004, .032]),
                 (135., 7., 6.6, [.004, -.004, .035]),
                 (333., -4.5, -10.8, [-.0014, -.0035, .036]),
                 (155., 12., 0., [0., 0., .028]),
                 (130., 12., 0., [0., 0., .028]),
                 (120., 8., 0., [0., 0., .024]),
                 (105., 10., 0., [0., 0., .028]),
                 (90., 0., 0., [0., 0., .020])]
        tested = 0
        for yaw, tilt, pitch, offset in grips:
            orient = Rotation.from_euler('zyx', [yaw, pitch, tilt], degrees=True).as_matrix() @ down
            grasp = bottle @ tcp(np.asarray(offset), orient)
            hover = grasp.copy()
            hover[2, 3] += .12
            pickup = [phase('approach_medicine_vial', [hover], free_entry=True),
                      phase('contact_medicine_vial', segment(hover, grasp)[1:], 'contact')]
            for route in self.xpr_routes(np.linalg.inv(bottle) @ grasp):
                tested += 1
                preflight = self.xpr_query(
                    pickup + self.xpr_carry(bottle, np.linalg.inv(bottle) @ grasp, route),
                    forecast=True,
                )
                if not preflight['success']:
                    if preflight.get('phase') in {'approach_medicine_vial','contact_medicine_vial','lift_for_balance'}:
                        break
                    continue
                self.e.event('xpr_candidate_selected', yaw_deg=yaw, tilt_deg=tilt, offset_m=offset)
                if self.xpr_execute_pick(params, arm, bottle, hover, grasp, route, preflight):
                    return
                break
            if yaw == 135.:
                # This calibrated grasp can be checked against its actual
                # bottle-to-hand transform after the jaw settles.
                separated = grasp.copy()
                separated[2, 3] += .044
                local_pick = pickup + [phase('preview_table_separation',
                                            segment(grasp, separated)[1:], 'contact')]
                tested += 1
                preflight = self.xpr_query(local_pick)
                if preflight['success']:
                    self.e.event('xpr_grasp_candidate_from_measured_geometry', yaw_deg=yaw)
                    if self.xpr_execute_pick(params, arm, bottle, hover, grasp, None, preflight):
                        return
        self.fail('xpr_no_pick_to_pan_candidate', candidates_tested=tested)

    def xpr_execute_pick(self, params, arm, bottle, hover, grasp, route, preflight):
        approach = self.robot.client.command_any({
            'command':'ProjectXprApproach', 'goal':preflight['approach_goal'],
            'phases':[phase('approach_medicine_vial', [hover], settle=.5)],
        })
        self.e.ops.note(self.robot, 'approach_medicine_vial', arm=arm, object='gripper',
                        api_success=bool(approach.get('success')), target=hover,
                        actual=self.robot.get_ee_pose(arm))
        if not approach.get('success'):
            self.e.event('xpr_candidate_approach_failed', result=approach)
            # Revalidate contact from the posture reached by the native pose planner.
            from skill_executor import SkillFailure
            try:
                self.free(arm, hover[:3, 3], hover[:3, :3], 'approach_medicine_vial_pose')
            except SkillFailure as exc:
                self.e.event('xpr_candidate_approach_failed', reason=exc.kind, details=exc.details)
                return False
        live_contact = phase('contact_medicine_vial',
                             segment(self.robot.get_ee_pose(arm), grasp)[1:], 'contact')
        carry_preflight = route is not None and self.xpr_query(
            [live_contact] + self.xpr_carry(bottle, np.linalg.inv(bottle) @ grasp, route),
            forecast=True,
        )['success']
        if not carry_preflight:
            separated = grasp.copy()
            separated[2, 3] += .044
            if not self.xpr_query([live_contact, phase(
                'preview_table_separation', segment(grasp, separated)[1:], 'contact',
            )])['success']:
                return False
            self.e.event('xpr_replan_from_measured_grasp')
        if not self.xpr_follow(arm, grasp, 'contact_medicine_vial', mode='contact')['success']:
            return False
        self.robot.close_gripper(arm)
        self.xpr_lift(params, arm, bottle)
        self.xpr_route = route
        return True

    def xpr_lift(self, params, arm, before):
        near = self.robot.get_ee_pose(arm).copy()
        near[2, 3] += .044
        if not self.xpr_follow(arm, near, 'separate_vial_from_table', mode='contact')['success']:
            self.fail('xpr_table_separation_rejected')
        bottle = self.e.ops.pose(self.robot, VIAL)
        lift = float(bottle[2,3]-before[2,3])
        if lift < .026:
            self.fail('medicine_vial_grasp_not_retained', lift_m=lift)
        grip = self.robot.get_ee_pose(arm)
        relative = np.linalg.inv(grip) @ bottle
        self.xpr_attach(arm)
        for dx, dy in ((0.,0.), (-.022,0.), (0.,-.023), (-.022,-.023), (.017,0.), (0.,.017)):
            goal = grip.copy()
            goal[:3,3] += [dx, dy, max(.018, .115-lift)]
            if not self.xpr_query([phase('lift_medicine_vial', segment(grip,goal)[1:])])['success']:
                continue
            if not self.xpr_follow(arm, goal, 'lift_medicine_vial')['success']:
                break
            carried = self.e.ops.pose(self.robot, VIAL)
            expected = self.robot.get_ee_pose(arm) @ relative
            slip = float(np.linalg.norm(expected[:3,3]-carried[:3,3]))
            if slip > .015:
                break
            self.accept_pick(params, arm, before, attached=True)
            return
        # Keep the last measured grasp available for recovery. The bottle
        # must be physically supported before it may be released or regrasped.
        self.e.holding[params['role']] = VIAL
        self.e.held_transforms[params['role']] = relative
        self.fail('xpr_lift_rejected_after_separation', measured_lift_m=lift)

    def xpr_attach(self, arm):
        self.robot.client.attach_obj(prim_paths=[self.vial_path], is_right=arm=='right')
        receipt = self.robot.client.command_any({'command':'ProjectSnapshot'})
        attached = receipt.get('planner_attachments', {}).get('attached_object', [])
        if not all(any('/' + part + '/PlannerCollider' in path for path in attached)
                   for part in ('body','cap')):
            self.fail('xpr_held_collision_model_unavailable', attached=attached)

    def xpr_held_transform(self, params, arm, label):
        bottle = self.e.ops.pose(self.robot, VIAL)
        grip = self.robot.get_ee_pose(arm)
        previous = self.e.held_transforms[params['role']]
        relative = np.linalg.inv(grip) @ bottle
        slip = float(np.linalg.norm(relative[:3,3] - previous[:3,3]))
        twist = float(np.rad2deg(Rotation.from_matrix(previous[:3,:3].T @ relative[:3,:3]).magnitude()))
        self.e.event('xpr_held_measurement', phase=label, slip_m=slip, twist_deg=twist,
                     vial_position_m=bottle[:3,3], bottle_to_tcp=np.linalg.inv(relative))
        if slip > .015 or twist > 15.:
            self.fail('xpr_vial_not_retained', phase=label, slip_m=slip, twist_deg=twist)
        return bottle, np.linalg.inv(relative)

    def xpr_place(self, params, arm):
        bottle, transform = self.xpr_held_transform(params, arm, 'after_grasp')
        routes = list(self.xpr_routes(transform))
        if self.xpr_route is not None:
            routes.insert(0, self.xpr_route)
        lifts = [(-.05,-.02,.10),(-.08,0.,.115),(-.06,-.06,.12),(-.105,-.02,.14)]
        # Preflight the calibrated wrist corridor as a complete carry candidate.
        # The path is expressed in the vial frame for the same payload checks
        # used by the other candidates.
        wrist_to_vial = np.linalg.inv(transform)
        clearance_routes = [
            self.xpr_wrist_clearance_route(transform, offset) @ wrist_to_vial
            for offset in ([0.,0.,0.], [0.,.004,.004], [.003,.004,.008], [-.003,.002,.006])
        ]
        candidates = [(route, shift) for route in clearance_routes for shift in (lifts[0], None)]
        candidates.extend((self.xpr_measured_route(transform,z), shift)
                          for z in (.1495,.1455,.1525,.1415) for shift in lifts)
        candidates.extend((route,shift) for route in routes for shift in (lifts[0],None))
        for route, offset in candidates:
            phases = self.xpr_carry(bottle, transform, route, offset)
            for leg in phases:
                leg['fixed_passive'] = True
            if not self.xpr_query(phases, cache_carry=True)['success']:
                continue
            # Preserve the wrist path and its joint branch through free space.
            # A small change of the held transform should trigger a new
            # clearance check at the opening, rather than move the corridor.
            wrist_route = route @ transform
            self.e.event('xpr_carry_path_selected', first_vial_pose=route[0], release_vial_pose=route[-1],
                         lift_offset_m=offset)
            for leg in phases[:-1]:
                if not self.xpr_query([{**leg, 'settle': .4}], execute=True, cache_carry=True)['success']:
                    self.fail('xpr_carry_failed', phase=leg['name'])
                bottle, transform = self.xpr_held_transform(params, arm, leg['name'])
            self.xpr_insert(params, arm, transform, wrist_route)
            return
        self.fail('xpr_no_measured_carry_path', door_opening_m=self.door_position())

    def xpr_insert(self, params, arm, transform, wrist_route):
        self.e.ops.detach_planner_payload(self.robot, arm)
        self.xpr_attach(arm)
        insertion_routes = [self.xpr_wrist_clearance_route(transform,offset)
                            for offset in ([0.,0.,0.],[0.,.004,.004], [.003,.004,.008],
                                           [-.003,.002,.006])]
        # Keep the mouth approach and add room for the right wrist camera
        # alongside the left glass in the lower part of the chamber.
        height = wrist_route[:,2,3] - wrist_route[-1,2,3]
        taper = np.clip((.105 - height) / .070, 0., 1.)
        for offset in ([.006,.012,.018], [.002,.010,.024], [.006,.010,.006],
                       [.003,.013,.008], [.008,.003,0.],
                       [.006,.002,0.], [.010,.002,0.], [.006,0.,0.]):
            biased = wrist_route.copy()
            biased[:,:3,3] += taper[:,None] * np.asarray(offset)
            insertion_routes.append(biased)
        insertion_routes.append(wrist_route)
        for dx,dy in ((.002,0.),(-.002,0.),(0.,.002),(0.,-.002),
                      (.004,0.),(-.004,0.),(0.,.004),(0.,-.004)):
            shifted = wrist_route.copy()
            shifted[:,:2,3] += [dx,dy]
            insertion_routes.append(shifted)
        insertion_routes.extend(self.xpr_measured_route(transform,z) @ transform
                                for z in (.1555,.1605,.1495,.1455,.1525,.1415))
        pan = self.position(self.fixture['pan_local_m'])
        finger = self.robot.get_joint_positions()['idx72_gripper_r_outer_joint1']
        for path in insertion_routes:
            predicted = path[-1] @ np.linalg.inv(transform)
            if (np.linalg.norm(predicted[:2,3] - pan[:2]) > .034 or
                    predicted[2,2] < np.cos(np.deg2rad(3.))):
                continue
            approach = segment(self.robot.get_ee_pose(arm), path[0])
            targets = np.concatenate((approach[1:], path[1:]))
            reverse = targets[::-1].copy()
            clear = np.flatnonzero(reverse[:,2,3] >= reverse[0,2,3] + .036)
            if not len(clear):
                continue
            insertion = phase('insert_through_top', targets, 'payload', fixed_passive=True, settle=.4)
            # Forecast the same empty-hand geometry used in the live release.
            exit_preview = phase('preview_vial_release_clearance', reverse[1:int(clear[0])+1], 'release_preview',
                                 fixed_passive=True, right_finger_target=min(0.,finger+.085))
            if not self.xpr_query([insertion, exit_preview], execute=True)['success']:
                continue
            final, _ = self.xpr_held_transform(params, arm, 'after_insertion')
            error = float(np.linalg.norm(final[:3,3] - predicted[:3,3]))
            if error > .012 or final[2,2] < np.cos(np.deg2rad(8.)):
                self.fail('medicine_vial_missed_pan_target', error_m=error)
            self.xpr_exit = reverse
            self.e.facts.add('target:balance_pan')
            return
        self.fail('xpr_layered_descent_rejected', opening_m=self.door_position())

    def move_to_pan(self, params):
        arm = self.e.arm(params['role'])
        if self.top:
            return self.xpr_place(params, arm)
        self.px_place(params, arm)

    def px_place(self, params, arm):
        if self.door_position() < .09:
            self.fail('balance_entry_not_open')
        if not self.px_at_entrance:
            vial = self.e.ops.pose(self.robot, VIAL)
            hand = self.robot.get_ee_pose(arm)
            outside = hand.copy()
            outside[:3,3] = self.position([-.18,-.22,0.])
            outside[2,3] = hand[2,3]
            entrance = outside.copy()
            entrance[1,3] = self.position([0.,.008,0.])[1] + hand[1,3] - vial[1,3]
            path = np.concatenate((segment(hand,outside)[1:], segment(outside,entrance)[1:]))
            if not self.xpr_query([
                phase('transfer_outside_side_opening', path, 'payload', fixed_passive=True, settle=.4),
            ], execute=True)['success']:
                self.fail('px_transfer_to_side_unreachable')
            self.px_at_entrance = True

        # Grip can settle against the cap during transfer. Fit the live vial
        # proxy and generate fresh targets from the measured grip at the opening.
        self.e.ops.detach_planner_payload(self.robot, arm)
        self.xpr_attach(arm)
        grip = self.robot.get_ee_pose(arm)
        vial = self.e.ops.pose(self.robot, VIAL)
        bottle_to_hand = np.linalg.inv(vial) @ grip
        yaw = np.arctan2(vial[1,0], vial[0,0])
        pan = self.position(self.fixture['pan_local_m'])
        finger = self.robot.get_joint_positions()['idx72_gripper_r_outer_joint1']
        apertures = dict.fromkeys(min(0., max(finger+.030, target)) for target in (-.50,-.53,-.55,-.52))
        self.e.event('px_held_at_side_opening', vial_position_m=vial[:3,3], bottle_to_hand=bottle_to_hand,
                     vial_tilt_deg=float(np.rad2deg(np.arccos(np.clip(vial[2,2], -1., 1.)))))
        # Land on the near half of the pan to keep the wrist camera outside
        # the glass for as much of the insertion as possible.
        for x,y,crossing_height,turn in ((-.027,.019,.034,32.),(-.029,.019,.034,32.),(-.027,.017,.034,30.),
                                        (-.025,.017,.032,30.),(-.026,.020,.026,34.),(-.028,.016,.034,27.),
                                        (-.030,.022,.031,35.),(-.018,.017,.034,28.),
                                        (-.024,.014,.034,24.),(-.020,.014,.034,24.),(-.024,.014,.026,22.),
                                        (-.020,.014,.028,29.),(-.022,.018,.033,18.),(-.024,.007,.038,16.),
                                        (-.016,.008,.034,0.),(-.020,.011,.028,0.),(-.018,.014,.025,0.),
                                        (-.016,.006,.039,0.),(-.020,.012,.030,8.),(-.020,.012,.030,-8.),
                                        (-.016,.015,.032,14.),(-.016,.015,.032,-14.),(-.010,.017,.035,0.),
                                        (-.024,.020,.030,0.),(-.022,.016,.020,0.),(-.018,.008,.046,0.)):
            position = self.position([x,y,self.fixture['pan_local_m'][2]+.0315])
            upright = Rotation.from_euler('z',yaw + np.deg2rad(turn)).as_matrix()
            target = tcp(position,upright) @ bottle_to_hand
            inside = target.copy()
            inside[2,3] += crossing_height
            entrance = inside.copy()
            entrance[0,3] = grip[0,3]
            path = np.concatenate((segment(grip,entrance)[1:], segment(entrance,inside)[1:],
                                   segment(inside,target)[1:]))
            insertion = phase('insert_through_side', path, 'payload', fixed_passive=True, settle=.4)
            clear = target.copy()
            clear[2,3] += .060
            lift = segment(target,clear)[1:]
            for release_target in apertures:
                preview = phase('preview_vial_release_clearance', lift, 'release_preview',
                                fixed_passive=True, right_finger_target=release_target)
                result = self.xpr_query([insertion, preview], execute=True)
                if result['success']:
                    self.px_clearance_path = lift
                    self.px_release_position = release_target
                    break
                if result.get('phase') == insertion['name']:
                    break
            if self.px_clearance_path is None:
                continue
            final = self.e.ops.pose(self.robot, VIAL)
            error = float(np.linalg.norm(final[:3,3] - position))
            self.e.event('px_pan_target_measured', error_m=error, vial_position_m=final[:3,3])
            if error > .012 or np.linalg.norm(final[:2,3]-pan[:2]) > .034:
                self.fail('medicine_vial_missed_pan_target', error_m=error)
            self.e.facts.add('target:balance_pan')
            return
        self.fail('px_side_entry_unreachable', opening_m=self.door_position())

    def release_vial(self, params):
        arm = self.e.arm(params['role'])
        if 'target:balance_pan' not in self.e.facts:
            self.fail('balance_release_before_placement')
        if self.top:
            self.xpr_release(arm)
        else:
            self.px_release(arm)
        self.e.holding.pop(params['role'])
        self.e.held_transforms.pop(params['role'])
        self.e.facts.add('released:' + VIAL)

    def px_release(self, arm):
        """Open just enough to release the vial within the side chamber."""
        contract = self.robot.client.command_any({'command':'ProjectGripperConfiguration'})['grippers'][arm]
        actuator = contract['actuator']
        index = contract['joint_names'].index(actuator)
        closed, opened = contract['closed_positions'][index], contract['opened_positions'][index]
        initial = self.robot.get_joint_positions()[actuator]
        if self.px_grasp_ratio is None:
            self.px_grasp_ratio = float(np.clip((initial-closed)/(opened-closed),0.,1.))
            self.xpr_finger_drive('save')
        target = self.px_release_position
        result = self.xpr_finger_position(arm, (target-closed)/(opened-closed))
        self.e.ops.detach_planner_payload(self.robot, arm)
        self.robot.client.run_step(90)
        vial = self.e.ops.pose(self.robot, VIAL)
        pan = self.position(self.fixture['pan_local_m'])
        on_pan = (np.linalg.norm(vial[:2,3]-pan[:2]) <= .039
                  and abs(vial[2,3]-pan[2]-.0295) < .007 and vial[2,2] > np.cos(np.deg2rad(3.)))
        self.e.event('px_release_measurement', finger=result, vial_position_m=vial[:3,3], on_pan=on_pan)
        if not on_pan:
            self.fail('px_vial_did_not_settle_on_pan', vial_position_m=vial[:3,3].tolist())

    def xpr_release(self, arm):
        self.xpr_finger_drive('save')
        if self.xpr_try_release(arm):
            return

        original_exit = self.xpr_exit.copy()
        original_tcp = self.robot.get_ee_pose(arm)
        original_vial = self.e.ops.pose(self.robot, VIAL)
        pan = self.position(self.fixture['pan_local_m'])
        for offset in ([.003,.009,.006], [0.,.014,.009], [.008,.010,.010]):
            if np.linalg.norm(original_vial[:2,3] + offset[:2] - pan[:2]) > .032:
                continue
            self.xpr_attach(arm)
            target = original_tcp.copy()
            target[:3,3] += offset
            approach = segment(self.robot.get_ee_pose(arm), target)[1:]
            if not self.xpr_query([phase('adjust_vial_release_clearance', approach, 'payload',
                                        fixed_passive=True, settle=.4)], execute=True)['success']:
                self.e.ops.detach_planner_payload(self.robot, arm)
                continue
            actual = self.robot.get_ee_pose(arm)
            vial = self.e.ops.pose(self.robot, VIAL)
            change = actual[:3,3] - original_tcp[:3,3]
            following_error = np.linalg.norm(vial[:3,3] - original_vial[:3,3] - change)
            self.e.event('xpr_release_pose_adjusted', shift_m=change, following_error_m=following_error)
            if following_error > .008:
                self.fail('xpr_vial_not_retained_during_release_adjustment', error_m=following_error)
            depth = original_exit[:,2,3] - original_exit[0,2,3]
            taper = np.clip((.105-depth)/.070,0.,1.)
            self.xpr_exit = original_exit.copy()
            self.xpr_exit[:,:3,3] += taper[:,None] * change
            self.xpr_exit[0] = actual
            if self.xpr_try_release(arm):
                return
        self.fail('xpr_partial_release_or_clearance_unavailable')

    def xpr_try_release(self, arm):
        path = self.xpr_exit
        clear = np.flatnonzero(path[:,2,3] >= path[0,2,3] + .036)
        if not len(clear):
            self.fail('xpr_withdraw_clearance_missing')
        self.xpr_clear_index = int(clear[0])
        before = self.e.ops.pose(self.robot, VIAL)
        contract = self.robot.client.command_any({'command':'ProjectGripperConfiguration'})['grippers'][arm]
        index = contract['joint_names'].index(contract['actuator'])
        closed, opened = contract['closed_positions'][index], contract['opened_positions'][index]
        initial = self.robot.get_joint_positions()[contract['actuator']]
        self.xpr_retract_ratio = (initial-closed)/(opened-closed)
        self.e.ops.detach_planner_payload(self.robot, arm)
        command_executed = False
        for delta in (.065, .044, .050, .032, .10, .14):
            target = min(opened, initial + delta)
            measured = self.robot.get_joint_positions()[contract['actuator']]
            if target <= measured + .005:
                continue
            check = phase('clear_weighing_pan', path[1:self.xpr_clear_index+1], 'contact',
                          fixed_passive=True, right_finger_target=target)
            if not self.xpr_query([check], cache_release=True)['success']:
                continue
            result = self.xpr_finger_position(arm, (target-closed)/(opened-closed))
            command_executed = True
            self.robot.client.run_step(60)
            after = self.e.ops.pose(self.robot, VIAL)
            pan = self.position(self.fixture['pan_local_m'])
            on_pan = (np.linalg.norm(after[:2,3] - pan[:2]) <= .039 and
                      abs(after[2,3] - pan[2] - .0295) < .004 and after[2,2] > np.cos(np.deg2rad(3.)))
            self.e.event('xpr_release_measurement', finger=result, vial_before_m=before[:3,3],
                         vial_after_m=after[:3,3], on_pan=on_pan)
            if on_pan:
                self.xpr_release_ratio = (target-closed)/(opened-closed)
                return True
        if command_executed:
            self.fail('xpr_partial_release_did_not_place_vial')
        return False

    def xpr_finger_position(self, arm, opening_ratio):
        result = self.robot.control_gripper(arm=arm, opening_ratio=opening_ratio,
                    speed=.15, max_effort=5., mode='position', stiffness=100., damping=5.,
                    tolerance=.002, timeout=4., minimum_duration=.15, completion='target')
        if not result.get('success') or result.get('reason') != 'target':
            self.fail('xpr_finger_target_failed', result=result)
        return result

    def xpr_finger_drive(self, mode):
        result = self.robot.client.command_any({'command':'ProjectXprFingerDrive','mode':mode})
        if not result.get('success'):
            self.fail('xpr_finger_drive_transition_failed', result=result)
        self.e.event('xpr_finger_drive', **result)

    def xpr_clear_pan(self, arm, candidates):
        vial = self.e.ops.pose(self.robot, VIAL)
        span = self.xpr_release_ratio - self.xpr_retract_ratio
        for fraction in (1., .72, .40, .20):
            if fraction != 1.:
                ratio = self.xpr_retract_ratio + fraction * span
                self.xpr_finger_position(arm, ratio)
                self.robot.client.run_step(24)
                shift = np.linalg.norm(self.e.ops.pose(self.robot, VIAL)[:3,3] - vial[:3,3])
                self.e.event('xpr_withdraw_aperture_adjusted', opening_ratio=ratio, vial_shift_m=shift)
                if shift > .002:
                    self.fail('xpr_vial_displaced_while_adjusting_empty_gripper', shift_m=shift)
            if self.xpr_query([phase('clear_weighing_pan', candidates, 'contact',
                                    fixed_passive=True, settle=.4)], execute=True, cache_release=True)['success']:
                return
        self.fail('xpr_withdrawal_rejected', phase='clear_weighing_pan')

    def withdraw(self, params):
        arm = self.e.arm(params['role'])
        if self.top and self.xpr_exit is not None:
            exit_path = self.xpr_exit
            index = self.xpr_clear_index
            self.xpr_clear_pan(arm, exit_path[1:index+1])
            bottle = self.e.ops.pose(self.robot, VIAL)
            cap_top = bottle[2,3] + .0395*bottle[2,2] + .016*np.linalg.norm(bottle[2,:2])
            bounds = self.robot.client.command_any({'command':'ProjectGripperCollisionBounds','arm':arm})
            if not bounds.get('success'):
                self.fail('xpr_withdraw_gripper_bounds_unavailable')
            lowest = min(min(corner[2] for corner in shape['corners_world_m']) for shape in bounds['shapes'])
            self.e.event('xpr_fingers_clear_of_vial', min_gripper_z_m=lowest, cap_top_z_m=cap_top)
            if lowest < cap_top + .001:
                self.fail('xpr_fingers_not_clear_of_vial', clearance_m=lowest-cap_top)
            self.xpr_finger_position(arm, self.xpr_retract_ratio)
            if not self.xpr_query([phase('withdraw_from_balance', exit_path[index+1:],
                                        fixed_passive=True, settle=.4)], execute=True)['success']:
                self.fail('xpr_withdrawal_rejected', phase='withdraw_from_balance')
            self.xpr_finger_drive('restore')
            self.e.facts.add('balance_withdrawn')
            return
        if not self.px_clear_of_pan:
            self.px_clear_pan(arm)
        start = self.robot.get_ee_pose(arm)
        outside = start.copy()
        outside[0,3] = self.position([-.18,0.,0.])[0]
        if not self.xpr_query([phase('withdraw_from_balance', segment(start,outside)[1:],
                                     fixed_passive=True, settle=.4)], execute=True)['success']:
            self.fail('px_withdrawal_rejected', phase='withdraw_from_balance')
        self.xpr_finger_drive('restore')
        self.e.facts.add('balance_withdrawn')

    def px_clear_pan(self, arm):
        before = self.e.ops.pose(self.robot, VIAL)
        lift = phase('clear_weighing_pan', self.px_clearance_path, 'contact', fixed_passive=True, settle=.4)
        if not self.xpr_query([lift], execute=True, cache_release=True)['success']:
            self.fail('px_withdrawal_rejected', phase=lift['name'])
        vial = self.e.ops.pose(self.robot, VIAL)
        displacement = float(np.linalg.norm(vial[:3,3]-before[:3,3]))
        if displacement > .004:
            self.fail('px_vial_displaced_during_clearance', displacement_m=displacement)
        bounds = self.robot.client.command_any({'command':'ProjectGripperCollisionBounds','arm':arm})
        if not bounds.get('success'):
            self.fail('px_withdraw_gripper_bounds_unavailable')
        cap_top = vial[2,3] + .0395*vial[2,2] + .016*np.linalg.norm(vial[2,:2])
        fingers = [np.asarray(shape['corners_world_m']) for shape in bounds['shapes']
                   if any(part in shape['path'] for part in ('_inner_link', '_outer_link', '_support_link'))]
        if not fingers:
            self.fail('px_withdraw_gripper_bounds_unavailable')
        minimum = min(float(corners[:,2].min()) for corners in fingers)
        self.e.event('px_fingers_clear_of_vial', min_finger_z_m=minimum, cap_top_z_m=cap_top)
        if minimum < cap_top + .001:
            self.fail('px_fingers_not_clear_of_vial', clearance_m=minimum-cap_top)
        self.xpr_finger_position(arm, self.px_grasp_ratio)
        self.px_clear_of_pan = True

    def verify(self):
        samples = []
        poses = []
        for _ in range(12):
            self.robot.client.run_step(20)
            sample = self.robot.client.command_any({'command': 'ProjectBalancePanLoad', 'vial': self.vial_path, 'pan': self.pan_path})
            if not sample.get('success'):
                self.fail('balance_contact_measurement_unavailable', result=sample)
            samples.append(sample['mass_g'])
            poses.append(self.e.ops.pose(self.robot, VIAL))
        pan = self.position(self.fixture['pan_local_m'])
        final = poses[-1]
        passes = (abs(self.door_position()) < .004 and np.linalg.norm(final[:2, 3] - pan[:2]) <= .039
                  and abs(final[2, 3] - pan[2] - .0295) < .007 and final[2, 2] > np.cos(np.deg2rad(3.))
                  and max(np.linalg.norm(p[:3, 3] - final[:3, 3]) for p in poses) < .003
                  and abs(float(np.mean(samples)) - 80.) < 2.0 and float(np.std(samples)) < 1.0)
        result = {'passed': bool(passes), 'mass_g': samples, 'final_door_m': self.door_position(),
                  'vial_position_m': final[:3, 3].tolist(), 'pan_position_m': pan.tolist()}
        (Path(self.e.folder) / 'balance-verdict.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        self.e.event('balance_verdict', **result)
        self.e.ops.note(self.robot, 'balance_verdict', **result)
        if not passes:
            self.fail('medicine_vial_weighing_not_stable', **result)
