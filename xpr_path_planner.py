"""Read-only cuRobo preflight and native trajectory dispatch for XPR204E."""

from contextlib import contextmanager

import numpy as np
from scipy.spatial.transform import Rotation


VIAL = "/World/Objects/medicine_vial/entity"
VIAL_COLLIDERS = [VIAL + "/" + part + "/PlannerCollider" for part in ("body", "cap")]
BEAM_WIDTH = 4


@contextmanager
def planner_scene(motion):
    """Restore locked joints, hypothetical attachments, and world collision slots."""
    lock_joints = dict(motion.lock_joints)
    checker = motion.planner.scene_collision_checker
    managers = motion._attachment_managers()
    if not isinstance(managers, (list, tuple)):
        managers = list(managers)
    state = {"contact": False, "forecast_payload": False, "release_attachment": None}
    try:
        yield checker, managers, state
    finally:
        if state["forecast_payload"]:
            for manager in managers:
                manager.detach(link_name="attached_object", enable_obstacle_names=VIAL_COLLIDERS)
        if state["contact"]:
            for name in VIAL_COLLIDERS:
                checker.enable_obstacle(name, enable=True)
        if lock_joints != motion.lock_joints:
            motion.update_lock_joints(lock_joints)
        if state["release_attachment"]:
            if not motion.attach_obj(state["release_attachment"], link_name="attached_object"):
                raise RuntimeError("Could not restore the measured XPR payload after release preflight")


def coupled_mask(values, names):
    a = values[..., names.index("idx66_arm_r_joint6")]
    b = values[..., names.index("idx67_arm_r_joint7")]
    return (np.abs(a + b) <= 1.92) & (np.abs(a - b) <= 1.92)


def lock_right_fingers(motion, target):
    locked = dict(motion.lock_joints)
    actuator = "idx72_gripper_r_outer_joint1"
    if actuator not in locked or abs(locked[actuator]) < .05 or not -.91 <= target <= 0:
        raise ValueError("Uncalibrated XPR finger target")
    scale = target / locked[actuator]
    for name in locked:
        if "_gripper_r_" in name:
            locked[name] *= scale
    motion.update_lock_joints(locked)


def resample(path, physics_hz):
    """Time-scale continuous joint waypoints without another IK solve."""
    if len(path) < 2:
        return path
    pieces = [path[:1]]
    for previous, current in zip(path[:-1], path[1:]):
        ticks = max(2, int(np.ceil(physics_hz * np.max(np.abs(current-previous)) / .35)))
        pieces.append(np.linspace(previous, current, ticks + 1)[1:])
    return np.concatenate(pieces)


def plan(controller, phases, *, forecast=False, retry_local_seed=False):
    from server.motion_generator import motion_gen_reacher as native

    ui = controller.ui_builder
    motion = ui.get_curobo_motion(True)
    ui.set_locked_joint_positions(True)
    motion.set_obstacles()
    tool = controller.end_effector_name
    if isinstance(tool, dict):
        tool = tool["right"]
    base = np.eye(4)
    base[:3, 3] = np.asarray(controller.robot_init_position)
    base[:3, :3] = Rotation.from_quat(np.asarray(controller.robot_init_rotation)[[1,2,3,0]]).as_matrix()
    world_to_base = np.linalg.inv(base)

    ik = motion.planner.ik_solver
    names = list(ik.joint_names)
    live, _ = motion._get_current_joint_state()
    current = np.array(live.reorder(names).position[0].detach().cpu())
    initial = current.copy()
    left = [i for i, name in enumerate(names) if "_arm_l_" in name]
    batch = native.CUROBO_BATCH_SIZE
    tensor = motion.tensor_args.to_device
    graph = motion.planner.graph_planner
    sampler = graph.sampling_strategy if graph is not None else None
    past = {}
    for frame in motion.planner.tool_frames:
        if frame == tool:
            continue
        position, quaternion = motion.get_ee_pose(frame)
        pose = native.Pose(position=tensor(np.asarray(position).reshape(1,3)),
                           quaternion=tensor(np.asarray(quaternion).reshape(1,4)))
        past[frame] = motion._tile_torch_pose(pose, batch)

    def configure():
        # A stationary non-operating arm has a real FK goal, not a target marker.
        # Keeping it in the IK problem prevents a right-arm path that depends on
        # an unexecuted movement of the left arm.
        criteria = {frame: native.ToolPoseCriteria() for frame in motion.planner.tool_frames}
        motion.planner.ik_solver.update_tool_pose_criteria(criteria)

    start = current.copy()
    # The IK batch can explore more than one right-arm posture without changing
    # the physical state. Keep separate histories until the last phase succeeds.
    frontier = [(current, 0., [])]
    phase_lengths = []
    with planner_scene(motion) as (checker, managers, state):
        try:
            configure()
            for phase in phases:
                mode = phase.get("mode", "world")
                fixed_passive = bool(phase.get("fixed_passive") and sampler is not None and left)
                if mode == "release_preview":
                    mapping = getattr(motion.planner, "_project_attachments", {})
                    paths = mapping.get("attached_object", [])
                    if not paths or forecast or state["release_attachment"]:
                        raise ValueError("Release preflight needs one existing right-arm payload")
                    motion._project_detach_link = "attached_object"
                    try:
                        removed = motion.detach_obj()
                    finally:
                        motion._project_detach_link = None
                    state["release_attachment"] = paths
                    if set(removed) != set(paths):
                        raise RuntimeError("Could not prepare empty gripper collision geometry")
                    mode = "contact"
                if "right_finger_target" in phase:
                    lock_right_fingers(motion, float(phase["right_finger_target"]))
                if mode == "contact" and not state["contact"] and not state["forecast_payload"]:
                    for name in VIAL_COLLIDERS:
                        checker.enable_obstacle(name, enable=False)
                    state["contact"] = True
                if forecast and mode == "payload" and not state["forecast_payload"]:
                    closed = dict(motion.lock_joints)
                    for name in closed:
                        if "_gripper_r_" in name:
                            closed[name] = -.63 if name.startswith(("idx71_", "idx72_")) else .63
                    motion.update_lock_joints(closed)
                    for name in VIAL_COLLIDERS:
                        checker.enable_obstacle(name, enable=True)
                    state["contact"] = False
                    grasp_state = native.JointState.from_position(tensor(frontier[0][0][None]), joint_names=names)
                    state["forecast_payload"] = True
                    for manager in managers:
                        manager.attach_from_scene(
                            joint_states=grasp_state, obstacle_names=VIAL_COLLIDERS,
                            link_name="attached_object", surface_radius=.005,
                            num_spheres=12, sphere_fit_type=native.SphereFitType.VOXEL,
                        )
                phase_lengths.append((phase["name"], len(phase["poses"])))
                for index, waypoint in enumerate(phase["poses"]):
                    local = world_to_base @ np.asarray(waypoint)
                    quaternion = Rotation.from_matrix(local[:3,:3]).as_quat()[[3,0,1,2]]
                    active = native.Pose(position=tensor(np.tile(local[:3,3], (batch, 1))),
                                         quaternion=tensor(np.tile(quaternion, (batch, 1))))
                    goal = native.GoalToolPose.from_poses(
                        {**past, tool: active}, ordered_tool_frames=motion.planner.tool_frames, num_goalset=1,
                    )
                    parent = np.arange(batch) % len(frontier)
                    previous = np.array([frontier[i][0] for i in parent])
                    seed = native.JointState.from_position(tensor(previous), joint_names=names)
                    options = {"current_state": seed, "return_seeds": 10}
                    advanced = []
                    for local_seed in ((False, True) if retry_local_seed else (False,)):
                        if local_seed:
                            from project_runtime_hooks import solve_from_local_joint_seed

                            result = solve_from_local_joint_seed(ik, ik.solve_pose, (goal,), options)
                        else:
                            result = ik.solve_pose(goal, **options)
                        joints = result.solution.detach().cpu().numpy().reshape(batch, -1, len(names))
                        raw = result.success.detach().cpu().numpy().reshape(joints.shape[:2]).astype(bool)
                        if fixed_passive:
                            # Verify collision with the measured passive arm, which will stay fixed during replay.
                            joints[..., left] = initial[left]
                        crs = coupled_mask(joints, names)
                        dist = np.abs(joints-previous[:,None,:])
                        continuous = np.max(dist, axis=2) <= .27 if index or not phase.get("free_entry") else True
                        stationary = np.max(np.abs(joints[...,left]-initial[left]), axis=2) <= .04 if left else True
                        valid = raw & crs & continuous & stationary
                        if not valid.any():
                            continue
                        wrist = (np.abs(joints[..., names.index("idx66_arm_r_joint6")]) +
                                 np.abs(joints[..., names.index("idx67_arm_r_joint7")]))
                        score = (dist.sum(axis=2) + .20*np.maximum(wrist-1.58, 0.)
                                 + np.array([frontier[i][1] for i in parent])[:,None])
                        if left:
                            score += 4. * np.abs(joints[...,left]-initial[left]).sum(axis=2)
                        score[~valid] = np.inf
                        for flat in np.argsort(score, axis=None):
                            row, col = np.unravel_index(flat, score.shape)
                            if not np.isfinite(score[row,col]):
                                break
                            q = joints[row,col].copy()
                            if any(np.max(np.abs(q-other[0])) < .065 for other in advanced):
                                continue
                            if fixed_passive:
                                delta = np.max(np.abs(q-previous[row]))
                                steps = max(2, int(np.ceil(delta / .025)))
                                edge = np.linspace(previous[row], q, steps+1)
                                if not bool(sampler.check_samples_feasibility(tensor(edge)).all().item()):
                                    continue
                            advanced.append((q, float(score[row,col]), [*frontier[parent[row]][2], q]))
                            if len(advanced) == BEAM_WIDTH:
                                break
                        if advanced:
                            break
                    if not advanced:
                        diagnostics = {}
                        if fixed_passive and valid.any():
                            diagnostics["current_feasible"] = bool(
                                sampler.check_samples_feasibility(tensor(start[None])).all().item())
                            diagnostics["projected_endpoints_feasible"] = int(
                                sampler.check_samples_feasibility(tensor(joints[valid])).sum().item())
                            diagnostics["reason"] = "collision_with_fixed_passive_arm"
                        return {"success": False, "phase": phase["name"], "waypoint": index,
                                "ik": int(raw.sum()), "crs": int((raw & crs).sum()),
                                "continuous": int((raw & crs & continuous).sum()),
                                "stationary": int((raw & crs & stationary).sum()) if not diagnostics else 0,
                                **diagnostics}
                    frontier = advanced
        finally:
            motion.planner.ik_solver.update_tool_pose_criteria(
                {frame: native.ToolPoseCriteria() for frame in motion.planner.tool_frames}
            )
    solved_phases = {}
    history = frontier[0][2]
    first = 0
    for name, length in phase_lengths:
        solved_phases[name] = np.asarray(history[first:first+length])
        first += length
    return {"success": True, "names": names, "start": start,
            "phases": solved_phases, "motion": motion}


def dispatch(controller, config):
    """Execute only freshly checked joint targets through native FollowTrajectory."""
    phase = config["phases"][0]
    if config.get("cache_release"):
        cached = checked_release(controller, phase)
        if cached is not None:
            motion, names, path = cached
            play(controller, config, motion, names, path)
            return
    carry = getattr(controller, "_project_xpr_carry", None)
    if config.get("cache_carry") and carry and phase["name"] in carry["phases"]:
        if execute_cached_carry(controller, config, carry):
            return
    checked = plan(controller, config["phases"], retry_local_seed=config.get("command")=="ProjectCheckedTabletopPath")
    if not checked["success"]:
        controller.data_to_send = checked
        return
    preview = next((p for p in config["phases"] if p["name"] == "preview_vial_release_clearance"), None)
    if preview is not None:
        remember_release(controller, checked, preview, checked["phases"][phase["name"]][-1])
    path = np.vstack((checked["start"][None], checked["phases"][phase["name"]]))
    play(controller, config, checked["motion"], checked["names"], path)


def execute_cached_carry(controller, config, carry):
    """Recheck the selected native joint branch with live joints and colliders."""
    ui = controller.ui_builder
    motion = carry["motion"]
    ui.set_locked_joint_positions(True)
    motion.set_obstacles()
    sampler = motion.planner.graph_planner.sampling_strategy
    names = carry["names"]
    live, _ = motion._get_current_joint_state()
    current = live.reorder(names).position[0].detach().cpu().numpy()
    name = config["phases"][0]["name"]
    path = np.vstack((current, carry["phases"][name]))
    if not verify_joint_path(ui, motion, sampler, names, path):
        return False
    play(controller, config, motion, names, path)
    return True


def verify_joint_path(ui, motion, sampler, names, path):
    active = np.isin(names, ui.active_arm_joints["right"])
    path[:, ~active] = path[0, ~active].copy()
    max_delta = np.max(np.abs(np.diff(path, axis=0)), axis=1)
    if np.any(max_delta > .27) or not coupled_mask(path, names).all():
        return False
    edges = [np.linspace(a, b, int(np.ceil(delta / .025)) + 2)
             for a, b, delta in zip(path[:-1], path[1:], max_delta)]
    samples = motion.tensor_args.to_device(np.concatenate(edges))
    return bool(sampler.check_samples_feasibility(samples).all().item())


def return_to_approach_posture(controller, config):
    """Move the empty right arm to its measured pre-grasp branch in the current scene."""
    ui = controller.ui_builder
    motion = ui.get_curobo_motion(True)
    ui.set_locked_joint_positions(True)
    names = list(motion.planner.ik_solver.joint_names)
    live, _ = motion._get_current_joint_state()
    start = live.reorder(names).position[0].detach().cpu().numpy().copy()
    if config['mode'] == 'remember':
        controller._tabletop_approach_posture = dict(zip(names, start))
        controller.data_to_send = {'success': True}
        return
    motion.set_obstacles()
    saved = controller._tabletop_approach_posture
    active = np.isin(names, ui.active_arm_joints['right'])
    goal = np.where(active, [saved[n] for n in names], start)
    sampler = motion.planner.graph_planner.sampling_strategy

    def edge(a, b):
        count = max(2, 1 + int(np.ceil(np.max(np.abs(a-b))/.20)))
        points = np.linspace(a, b, count)
        return points if verify_joint_path(ui, motion, sampler, names, points) else None

    path = edge(start, goal)
    if path is None:
        # Try intermediate joint postures between the two measured branches.
        rng = np.random.default_rng(194)
        for scale in (.18, .4, .7):
            for _ in range(24):
                mid = start + rng.uniform(.15, .85)*(goal-start)
                mid[active] += rng.uniform(-scale, scale, int(active.sum()))
                mid = np.clip(mid, np.minimum(start, goal), np.maximum(start, goal))
                first = edge(start, mid)
                if first is None:
                    continue
                second = edge(mid, goal)
                if second is not None:
                    path = np.vstack((first, second[1:]))
                    break
            if path is not None:
                break
    if path is None:
        controller.data_to_send = {'success': False, 'reason': 'no_free_joint_path'}
        return
    play(controller, config, motion, names, path)


def remember_release(controller, plan_result, phase, start):
    """Keep the joint branch that was just verified for this empty-hand path."""
    controller._project_xpr_release = (
        plan_result["motion"], plan_result["names"], phase["poses"],
        np.vstack((start, plan_result["phases"][phase["name"]])),
    )


def checked_release(controller, phase):
    """Revalidate the planned retreat on the exact joint branch used at insertion."""
    cached = getattr(controller, "_project_xpr_release", None)
    if cached is None or cached[2] != phase["poses"]:
        return None
    motion, names, _, waypoints = cached
    ui = controller.ui_builder
    ui.set_locked_joint_positions(True)
    motion.set_obstacles()
    live, _ = motion._get_current_joint_state()
    current = live.reorder(names).position[0].detach().cpu().numpy()
    if np.max(np.abs(current-waypoints[0])) > .055:
        return None
    path = np.vstack((current, waypoints))
    sampler = motion.planner.graph_planner.sampling_strategy
    with planner_scene(motion) as (checker, _, state):
        if "right_finger_target" in phase:
            lock_right_fingers(motion, float(phase["right_finger_target"]))
        for name in VIAL_COLLIDERS:
            checker.enable_obstacle(name, enable=False)
        state["contact"] = True
        if verify_joint_path(ui, motion, sampler, names, path):
            return motion, names, path
    return None


def approach(controller, config):
    """Reach the exact joint branch certified during the pick-to-pan preflight."""
    from server.motion_generator import motion_gen_reacher as native

    ui = controller.ui_builder
    motion = ui.get_curobo_motion(True)
    ui.set_locked_joint_positions(True)
    motion.set_obstacles()
    start, _ = motion._get_current_joint_state()
    names = list(start.joint_names)
    first = start.position[0].detach().cpu().numpy()
    goal = np.array([config['goal'][n] for n in names])
    left = [i for i, name in enumerate(names) if '_arm_l_' in name]
    goal[left] = first[left]
    goal_state = native.JointState.from_position(
        motion.tensor_args.to_device(np.tile(goal, (motion.planner.batch_size,1))), joint_names=names,
    )
    result = motion.planner.plan_cspace(goal_state, start, max_attempts=3, success_ratio=.2)
    candidates = []
    diagnostics = {"optimized": 0, "coupled": 0, "endpoint": 0, "checked": 0}
    hz = round(1. / ui.my_world.get_physics_dt())
    graph = motion.planner.graph_planner
    sampler = graph.sampling_strategy if graph is not None else None

    def add(candidate, *, verify):
        if not coupled_mask(candidate, names).all():
            return
        diagnostics['coupled'] += 1
        if np.max(np.abs(candidate[-1]-goal)) > .025:
            return
        diagnostics['endpoint'] += 1
        if verify:
            candidate = candidate.copy()
            candidate[:,left] = first[left]
            dense = resample(candidate, hz)
            feasible = sampler.check_samples_feasibility(motion.tensor_args.to_device(dense))
            diagnostics['checked'] += 1
            if not bool(feasible.all().item()):
                return
        elif np.max(np.abs(candidate[:,left]-first[left])) > .04:
            return
        candidates.append(candidate)

    if result is not None and result.js_solution is not None:
        solution = result.js_solution.reorder(names).position.detach().cpu().numpy()
        mask = result.success.detach().cpu().numpy().astype(bool)
        if solution.ndim == 3:
            solution = solution[:,None]
        for candidate in solution[mask.reshape(solution.shape[:2])]:
            diagnostics['optimized'] += 1
            add(np.vstack([first, candidate]), verify=sampler is not None)
    if not candidates and sampler is not None:
        add(np.vstack([first, goal]), verify=True)
        wrist = [names.index(f"idx{60+i}_arm_r_joint{i}") for i in (6,7)]
        shoulder = names.index("idx61_arm_r_joint1")
        elbow = names.index("idx64_arm_r_joint4")
        for fraction, shift in ((.35,0.), (.65,0.), (.5,.18), (.5,-.18), (.5,.32), (.5,-.32)):
            middle = first + fraction*(goal-first)
            middle[wrist] *= .45
            middle[shoulder] += shift
            middle[elbow] -= abs(shift)*.3
            add(np.vstack([first, middle, goal]), verify=True)
    if not candidates:
        if sampler is not None:
            valid_ends = sampler.check_samples_feasibility(motion.tensor_args.to_device(np.vstack([first,goal])))
            diagnostics['collision_free_endpoints'] = valid_ends.detach().cpu().tolist()
        controller.data_to_send = {"success": False, "phase": "approach_medicine_vial",
                                   "reason": "no_coupled_joint_path_to_selected_grasp", **diagnostics}
        return
    best = min(candidates, key=lambda q: np.sum(np.abs(np.diff(q, axis=0))))
    play(controller, config, motion, names, best)


def play(controller, config, motion, names, path):
    from server import command_controller
    from server.motion_generator import motion_gen_reacher as native

    phase = config["phases"][0]
    poses = phase["poses"]
    hz = round(1. / controller.ui_builder.my_world.get_physics_dt())
    path = resample(path, hz)
    if phase.get("settle"):
        path = np.vstack((path, np.tile(path[-1], (int(hz * phase["settle"]),1))))
    motion.cmd_plan = native.JointState.from_position(motion.tensor_args.to_device(path), joint_names=names)
    motion.idx_list = [motion.robot.get_dof_index(name) for name in names]
    motion.cmd_idx = 0
    motion.reached = False
    motion.success = True
    motion.exclude_js(controller.ui_builder.active_arm_joints["right"])
    quaternions = Rotation.from_matrix(np.asarray(poses)[:, :3,:3]).as_quat()[:,[3,0,1,2]]
    config.update(command="FollowTrajectory", trajectory_positions=np.asarray(poses)[:, :3,3].tolist(),
                  trajectory_orientations=quaternions.tolist(), is_right=True)
    controller.in_follow_trajectory = True
    controller.Command = command_controller.Command.FOLLOW_TRAJECTORY
    controller.on_follow_trajectory()
