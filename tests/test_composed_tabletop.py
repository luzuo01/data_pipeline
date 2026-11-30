import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from composed_goal import TASK_ID, resolve, validate
from composed_skills import implementation
from robot_adapters import UnsupportedRequest, load_robot
from skill_executor import SkillFailure
from skill_registry import validate_plan
from task_plugins import load


ROOT = Path(__file__).resolve().parents[1]
PART = {'kind':'prismatic_button','prim':'plunger','joint':'PlungerJoint',
        'axis':[1,0,0],'face_m':[-.006,0,0],'travel_m':.010}


def goal(placement='on_fixture', operations=None):
    return {'status':TASK_ID,'workpiece':'pipette','reference':'rack','placement':placement,
            'operations':[{'skill':'press_plunger','part':'plunger'}] if operations is None else operations,
            'preserve_parts':False}


def profiles(source):
    return {'pipette':{'asset_id':'pipette','source_usd':str(source),'aliases':['移液枪'],
                       'grasp':{'profile':'topdown_box'},'parts':{'plunger':PART}},
            'rack':{'asset_id':'rack','source_usd':str(source),'aliases':['支架'],
                    'placement_slot':{'origin_m':[0,0,.035]}}}


def observations(peak=.009, reset=True):
    for index,value in enumerate([0.]*9+[peak]*12+[0. if reset else peak]*14):
        body=np.eye(4)
        button=np.eye(4)
        button[0,3]=-.063+value
        yield {'sim_time':index/120,'poses':{'composed_actor':body.tolist(),'actuator0':button.tolist()}}


class ComposedTabletopTest(unittest.TestCase):
    def test_timed_operations_extend_capture_wall_budget(self):
        from collection_control import device_wait_allowance

        descriptors = {'timer':{'criteria':{'duration':{'unit':'min'},'depth':{'unit':'mm'}}}}
        operation = {'skill':'timer','criteria':{'duration':3,'depth':5}}
        self.assertEqual(device_wait_allowance([operation],descriptors),3600)
        self.assertEqual(device_wait_allowance([operation,operation],descriptors),7200)
        self.assertEqual(device_wait_allowance([],descriptors),0)

    def test_chinese_goal_binds_registered_asset_and_skill(self):
        api=Mock()
        api.request.return_value=({'choices':[{'message':{'content':json.dumps(goal())}}]},{'status':200})
        result,receipt=resolve(api,'用 G2 右臂把移液枪放到支架上再按压活塞并复位',profiles(__file__))
        self.assertEqual(result,goal())
        self.assertEqual(receipt['status'],200)

    def test_missing_actuator_binding_has_its_own_gap(self):
        registered=profiles(__file__)
        registered['pipette']['parts']={}
        with self.assertRaises(UnsupportedRequest) as raised:
            validate(goal(),registered)
        self.assertEqual(raised.exception.details['code'],'SKILL_BINDING_MISSING')

    def test_missing_native_prismatic_joint_fails_at_asset_selection(self):
        with TemporaryDirectory() as folder:
            try:
                from pxr import Usd, UsdGeom
            except ImportError:
                self.skipTest('OpenUSD is provided on the collection worker')
            path=Path(folder)/'object.usda'
            stage=Usd.Stage.CreateNew(str(path))
            stage.SetDefaultPrim(UsdGeom.Xform.Define(stage,'/Asset').GetPrim())
            stage.GetRootLayer().Save()
            from composed_goal import select
            with patch('composed_goal.asset_profiles',return_value=profiles(path)):
                with self.assertRaises(UnsupportedRequest) as raised:
                    select(goal(),folder,'按压活塞')
            self.assertEqual(raised.exception.details['code'],'SKILL_BINDING_MISSING')

    def test_complete_plan_and_recovery_keep_registered_step_order(self):
        plugin=load(TASK_ID)
        adapter=load_robot(root=ROOT)
        scene={'project_composed_goal':{'goal':goal(),'assets':{'workpiece':profiles(__file__)['pipette'],
                'reference':profiles(__file__)['rack']},'operator':'right'}}
        spec={'template':TASK_ID,'task_plugin':TASK_ID,'task_id':TASK_ID,'scene_id':'scene-example',
              'objects':{'pipette':{},'rack':{}}, **plugin.bind(scene,adapter.robot_id)}
        plan={'version':1,'robot_id':adapter.robot_id,'task_id':TASK_ID,'scene_id':'scene-example',
              'role_bindings':spec['role_bindings'],'steps':plugin.steps(spec)}
        validate_plan(plan,spec,adapter)
        self.assertEqual([s['skill'] for s in plan['steps']][-3:],['verify_relation','press_plunger','verify_task'])
        completed=['composed_step:'+s['id'] for s in plan['steps'][:7]]+['released:pipette']
        validate_plan({**plan,'steps':plugin.remaining_steps(spec,completed)},spec,adapter,achieved=completed)
        with self.assertRaisesRegex(ValueError,'bound operations'):
            validate_plan({**plan,'steps':plan['steps'][:-2]+plan['steps'][-1:]},spec,adapter)

    def test_unreachable_approach_reports_native_failure(self):
        skill=implementation('press_plunger')
        robot=Mock()
        robot.get_object_prim_path.return_value='/World/Objects/pipette/entity'
        robot.robot.get_prim_world_pose.return_value=np.eye(4)
        ops=SimpleNamespace(pose=lambda *_:np.eye(4),move=lambda *_:False)
        executor=SimpleNamespace(spec={'task_plugin':TASK_ID,'placement_geometry':{'goal':goal(None),'assets':{
            'workpiece':{'parts':{'plunger':PART}}}}},robot=robot,ops=ops,holding={},arm=lambda _:'right')
        with patch('task_plugins.load',return_value=SimpleNamespace(verify_relation=lambda *_:True,
                   part_pose=lambda *_:np.eye(4))):
            with self.assertRaises(SkillFailure) as raised:
                skill.execute(executor,{'object':'pipette','role':'operator','part':'plunger','operation':0})
        self.assertEqual(raised.exception.kind,'PLUNGER_UNREACHABLE')

    def test_measured_stroke_and_reset_are_independent_checks(self):
        audit=implementation('press_plunger').audit
        self.assertTrue(audit(list(observations()),PART,0)['passed'])
        self.assertEqual(audit(list(observations(peak=.002)),PART,0)['reason'],'PLUNGER_TRAVEL_NOT_REACHED')
        self.assertEqual(audit(list(observations(reset=False)),PART,0)['reason'],'PLUNGER_NOT_RESET')

    def test_combined_approach_rejects_a_disturbed_fixture_before_contact(self):
        robot=Mock()
        robot.get_object_prim_path.return_value='/World/Objects/pipette/entity'
        robot.get_ee_pose.return_value=np.eye(4)
        move=Mock(return_value=True)
        executor=SimpleNamespace(spec={'task_plugin':TASK_ID,'placement_geometry':{'goal':goal(),
            'assets':{'workpiece':{'parts':{'plunger':PART}}}}},robot=robot,
            ops=SimpleNamespace(pose=lambda *_:np.eye(4),move=move),holding={},arm=lambda _:'right')
        plugin=SimpleNamespace(verify_relation=Mock(side_effect=[True,False]),part_pose=lambda *_:np.eye(4),
                               checked_path=Mock(return_value={'success':True}))
        with patch('task_plugins.load',return_value=plugin), self.assertRaises(SkillFailure) as raised:
            implementation('press_plunger').execute(executor,{'object':'pipette','role':'operator',
                                                    'part':'plunger','operation':0})
        self.assertEqual(raised.exception.kind,'FIXTURE_DISPLACED_DURING_APPROACH')
        self.assertAlmostEqual(move.call_args.args[3][0,2,3],.095)
        self.assertEqual(plugin.checked_path.call_args.args[2],'plunger_standoff_descent')

    def test_right_side_is_a_region_with_physical_support(self):
        plugin=load(TASK_ID)
        goal_data={'workpiece':'vial','reference':'balance','placement':'right_of'}
        spec={'placement_geometry':{'goal':goal_data,'assets':{'workpiece':{'upright_yaw_candidates_deg':[15]},
            'reference':{'side_placement':{'front_offset_m':.23,'edge_clearance_m':.028,
                                            'region_width_m':.13,'region_half_depth_m':.06}}}},
            'objects':{'vial':{'bbox':{'min':[-.016,-.016,-.0275],'max':[.016,.016,.04]}},
                       'balance':{'bbox':{'min':[-.1045,-.16,0.],'max':[.1045,.168,.31]}}},
            'support':{'height_m':.73,'bounds_xy_m':[[-.52,-.55],[.52,.55]]}}
        balance=np.eye(4)
        vial=plugin.desired(spec,balance)
        vial[1,3]+=.025
        self.assertTrue(plugin.measure_placement(spec,vial,balance,[vial])['passed'])
        vial[0,3]=-.2
        self.assertFalse(plugin.measure_placement(spec,vial,balance,[vial])['passed'])
        vial=plugin.desired(spec,balance)
        vial[2,3]+=.03
        self.assertFalse(plugin.measure_placement(spec,vial,balance,[vial])['passed'])

    def test_lower_approach_retains_clearance_above_fixture(self):
        plugin=load(TASK_ID)
        spec={'placement_geometry':{'goal':goal(),'assets':{'reference':{'placement_slot':{'origin_m':[0,0,.070]}}}},
              'objects':{'pipette':{'bbox':{'min':[-.04,-.02,-.018],'max':[.04,.02,.018]}},
                         'rack':{'bbox':{'min':[-.06,-.03,0],'max':[.06,.03,.079]}}}}
        normal=np.eye(4)
        normal[2,3]=.135
        _,lower=plugin.approach_candidates(spec,normal,np.eye(4))
        self.assertAlmostEqual(lower[2,3]-.018-.079,.004)
        spec['objects']['rack']['bbox']['max'][-1]=.13
        self.assertEqual(len(plugin.approach_candidates(spec,normal,np.eye(4))),1)
