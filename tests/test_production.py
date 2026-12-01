import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from platform_api import create_app
from platform_jobs import Jobs
from production_catalog import Catalog
from production_report import report


class Intake(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.catalog = Catalog(self.root/'GenieSimAssets')
        self.patch = patch('production_catalog.ROOT', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.app = create_app(self.root/'queue')

    def post(self, path, data, key=None):
        raw = json.dumps(data).encode()
        env = {'PATH_INFO':path,'REQUEST_METHOD':'POST','CONTENT_TYPE':'application/json',
               'CONTENT_LENGTH':str(len(raw)),'wsgi.input':BytesIO(raw),'HTTP_IDEMPOTENCY_KEY':key}
        status = []
        body = b''.join(self.app(env,lambda s,h:status.append(s)))
        return int(status[0][:3]), json.loads(body)

    def model(self, author, name):
        try:
            from install_chemlab_assets import stage_at
        except ImportError:
            self.skipTest('OpenUSD unavailable')
        path = self.root/(name+'.usda')
        stage = stage_at(path,'/Asset')
        author(stage)
        stage.GetRootLayer().Save()
        return {'filename':path.name,'content':base64.b64encode(path.read_bytes()).decode()}

    def assets(self, actuator=True):
        try:
            from install_composition_demo import tool, rack
        except ImportError:
            self.skipTest('OpenUSD unavailable')
        output = []
        for author,name,role,feature in [(tool,'枪','workpiece','entity'),(rack,'架','reference','entity/seat')]:
            model = self.model(author,name)
            self.assertEqual(self.post('/v1/production/inspect',model)[0],200)
            data = {'name':name,'role':role,'model':model,'body':'entity','feature':feature}
            if role=='workpiece' and actuator:
                data.update(actuator='plunger',joint='PlungerJoint')
            status, profile = self.post('/v1/production/assets',data)
            self.assertEqual(status,201,profile)
            self.assertEqual(self.post('/v1/production/assets',data),(201,profile))
            output.append(profile['asset_id'])
        return output

    def recipe(self):
        status, skill = self.post('/v1/production/skills',{'name':'双次按压','specification':'连续按压活塞两次并复位',
                                    'limits_mm':{'stroke':7,'reset':1,'drift':5}})
        self.assertEqual(status,201,skill)
        self.assertEqual([s['limits_m']['stroke'] for s in skill['steps']],[.007,.007])
        return skill['version']

    def test_fixture_guide_collision_texture_and_handoff_survive_registration(self):
        from pxr import Sdf, Usd, UsdGeom
        from install_composition_demo import rack
        from scene_composer import collider_corners
        def author(stage):
            entity = rack(stage)
            seat = UsdGeom.Imageable(entity.GetChild('seat'))
            seat.CreatePurposeAttr(UsdGeom.Tokens.guide)
            entity.CreateAttribute('panelTexture', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('panel.png'))
            UsdGeom.Xform.Define(stage, '/Asset/entity/handoff').AddTranslateOp().Set((.27,.023,0))

        model = self.model(author, 'fixture')
        model['textures'] = {'panel.png':'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jB1sAAAAASUVORK5CYII='}
        data = dict(name='fixture', role='reference', body='entity', feature='entity/seat',
                    handoff_site='entity/handoff', model=model)
        status, profile = self.post('/v1/production/assets', data)
        self.assertEqual(status, 201, profile)
        self.assertEqual(self.post('/v1/production/assets', data), (201,profile))
        self.assertEqual(profile['placement_slot']['handoff_site_m'], [.27,.023,0])
        usd = self.catalog.assets/profile['usd']
        stage = Usd.Stage.Open(str(usd))
        entity = stage.GetDefaultPrim().GetChild('entity')
        self.assertEqual(collider_corners([entity.GetChild('seat')], entity).shape, (1,8,3))
        self.assertEqual(entity.GetAttribute('panelTexture').Get().path, 'panel.png')
        self.catalog.profile(profile['asset_id'])
        usd.with_name('panel.png').write_bytes(b'changed')
        with self.assertRaisesRegex(Exception, '贴图'):
            self.catalog.profile(profile['asset_id'])

    def test_submission_compiles_registered_assets_and_pins_order(self):
        workpiece,reference = self.assets()
        skill = self.recipe()
        instruction = '用 G2 右臂把枪放到架上，再执行双次按压。'
        order = dict(workpiece=workpiece,reference=reference,skill=skill,layouts=10,per_layout=1,
                     fixed_reference_xy_m=[-.105,-.150])
        status, preview = self.post('/v1/production/preview',{'instruction':instruction,'order':order})
        self.assertEqual(status,200,preview)
        from composed_goal import select
        selection = select(preview['goal'],self.catalog.assets,instruction)
        self.assertEqual(selection['reference']['initial_xy_m'], order['fixed_reference_xy_m'])
        self.assertEqual(len(selection['goal']['operations']),2)
        slot=selection['reference']['placement_slot']
        self.assertGreater(slot['collision_fit']['nominal_origin_m'][0]+.094,.096)
        gap=.096-slot['origin_m'][0]-.094
        self.assertGreaterEqual(gap,slot['collision_fit']['clearance_xy_m'][0]-1e-6)
        self.assertLess(gap,.002)
        self.assertGreater(slot['collision_fit']['clearance_xy_m'][1],.003)
        self.assertAlmostEqual(slot['origin_m'][2],.070,places=5)
        payload = {'production_version':preview['version'],'instruction':instruction,'execute':True}
        status, job = self.post('/v1/jobs',payload,'trial-order')
        self.assertEqual(status,202,job)
        self.assertEqual(self.post('/v1/jobs',payload,'trial-order')[1],job)
        self.assertEqual(Jobs(self.root/'queue').get(job['id'])['state'],'queued')
        self.assertEqual(self.post('/v1/jobs',{**payload,'instruction':'更换动作'})[0],400)
        with patch('natural_backend.submit',return_value={'job_id':'sample','job_path':'sample','status':'prepared',
                   'dataset':None,'success_counts':{}}) as submit:
            from genie_extensions import isaac_collection
            from collection_scope import SCENES
            isaac_collection({**payload,'robot_id':'g2crsb90d','scenes':list(SCENES)},lambda _:None)
            self.assertEqual(submit.call_args.kwargs['production']['requested'],10)

    def test_missing_binding_and_measurement_do_not_enqueue(self):
        workpiece,reference = self.assets(False)
        order = dict(workpiece=workpiece,reference=reference,skill=self.recipe(),layouts=1,per_layout=1)
        status, issue = self.post('/v1/production/preview',{'instruction':'按压','order':order})
        self.assertEqual((status,issue['code']),(422,'SKILL_BINDING_MISSING'))
        status, issue = self.post('/v1/production/skills',{'name':'吸取 100 µL','steps':[{'action':'press_plunger'}]})
        self.assertEqual((status,issue['code']),(422,'MEASUREMENT_MISSING'))

    def test_large_fixture_forces_workpiece_into_free_supported_space(self):
        import numpy as np
        from scene_composer import free_tabletop_offset
        plane = np.array([[-.4, -.4], [.4, .4]])
        fixtures = [('fixture', np.array([-.25, -.31, .70]), np.array([.05, .01, .96]))]
        low, high = np.array([-.07, -.27, .70]), np.array([0., -.20, .84])
        offset = free_tabletop_offset(low, high, plane, fixtures)
        self.assertGreater(np.linalg.norm(offset), .05)
        self.assertTrue(np.all(low[:2] + offset >= plane[0] + .006))
        self.assertTrue(np.all(high[:2] + offset <= plane[1] - .006))
        lo, hi = fixtures[0][1:]
        self.assertTrue(np.any(low[:2]+offset >= hi[:2]+.035-1e-9) or
                        np.any(high[:2]+offset <= lo[:2]-.035+1e-9))
        with self.assertRaisesRegex(ValueError, 'No supported'):
            free_tabletop_offset(low, high, np.array([lo[:2], hi[:2]]), fixtures)

    def test_layout_orients_fixture_handoff_and_control_toward_robot(self):
        import numpy as np
        from pxr import Usd, UsdGeom
        from scene_composer import fixture_working_yaw
        from scipy.spatial.transform import Rotation
        stage = Usd.Stage.CreateInMemory()
        fixture = UsdGeom.Xform.Define(stage, '/Fixture')
        knob = UsdGeom.Xform.Define(stage, '/Fixture/knob')
        knob.AddTranslateOp().Set((.07,-.133,.048))
        profile = {'placement_slot':{'handoff_site_m':[.27,.023,0]},'parts':{'control':{'prim':'knob'}}}
        composition = {'assets':{'reference':profile},'goal':{'operations':[{'part':'control'}]}}
        robot = np.array([-.6,.1])
        yaw = fixture_working_yaw(stage,fixture.GetPrim(),composition,np.zeros(3),robot)
        sites = np.array([[.07,-.133,0],[.27,.023,0]])
        distances = np.linalg.norm(Rotation.from_rotvec([0,0,yaw]).apply(sites)[:,:2]-robot,axis=1)
        self.assertTrue((distances < np.linalg.norm(robot)).all())
        UsdGeom.Xform.Define(stage,'/Fixture/knob/face').AddTranslateOp().Set((0,-.007,0))
        profile['parts']['control']['contact_site'] = 'knob/face'
        yaw = fixture_working_yaw(stage,fixture.GetPrim(),composition,np.zeros(3),robot,seed_heading=.47)
        rotation = Rotation.from_rotvec([0,0,yaw])
        face = rotation.apply([.07,-.14,.048])[:2]
        outward = rotation.apply([0,-1,0])[:2]
        self.assertGreater(outward@(robot-face)/np.linalg.norm(robot-face),np.cos(np.deg2rad(18.)))

    def test_pickup_is_staged_on_robot_side_of_wide_obstacle(self):
        import numpy as np
        from scene_composer import free_tabletop_offset
        plane = np.array([[-.5,-.55],[.5,.55]])
        fixture = [('box',np.array([-.25,-.34,0.]),np.array([.02,-.02,.3]))]
        low, high = np.array([-.03,-.26,0.]),np.array([.003,-.22,.085])
        offset = free_tabletop_offset(low,high,plane,fixture,robot_xy=np.array([-.69,0.]))
        self.assertLessEqual(high[0]+offset[0],fixture[0][1][0]-.035+1e-7)

    def test_ten_distinct_usd_layouts_with_locked_fixture(self):
        workpiece,reference = self.assets()
        from types import SimpleNamespace
        from pxr import Usd, UsdGeom
        import numpy as np
        from composed_goal import author_objects, select
        from scene_composer import relocate
        from trajectory_diversity import scene_conflict, scene_descriptor
        order = dict(workpiece=workpiece,reference=reference,layouts=10,per_layout=1,
                     fixed_reference_xy_m=[-.105,-.150])
        record = self.catalog.preview(order,'用 G2 右臂把枪放到架上')
        selection = select(record['goal'],self.catalog.assets,record['instruction'])
        support = {'instance':'table','height_m':.7,'bounds_xy_m':[[-.5,-.5],[.5,.5]]}
        accepted = []
        for seed in range(60):
            stage = Usd.Stage.CreateInMemory()
            UsdGeom.Xform.Define(stage,'/World/Objects')
            metadata={'support':support}
            author_objects(stage,metadata,{},selection,support,SimpleNamespace(config={'scene_task_prefix':'g2_'}))
            try:
                relocate(stage,metadata,support,support,np.random.default_rng(seed),True,'compose_tabletop')
            except ValueError as exc:
                if 'overlap' not in str(exc):
                    raise
                continue
            self.assertEqual(metadata['layout'][reference]['xyz'][:2],order['fixed_reference_xy_m'])
            metadata['scene_id']=f'scene-{seed}'
            descriptor = scene_descriptor(metadata)
            if not scene_conflict(descriptor,accepted,dimensions=['layout']):
                accepted.append(descriptor)
            if len(accepted)==10:
                break
        self.assertEqual(len(accepted),10)
        selection['reference']['initial_xy_m']=[20,20]
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage,'/World/Objects')
        metadata={}
        author_objects(stage,metadata,{},selection,support,SimpleNamespace(config={'scene_task_prefix':'g2_'}))
        with self.assertRaisesRegex(ValueError,'outside support'):
            relocate(stage,metadata,support,support,np.random.default_rng(4),True,'compose_tabletop')

    def test_slider_can_be_authored_from_declared_mechanics(self):
        try:
            from install_composition_demo import tool
        except ImportError:
            self.skipTest('OpenUSD unavailable')
        def geometry(stage):
            tool(stage)
            stage.RemovePrim('/Asset/PlungerJoint')
        model=self.model(geometry,'geometry')
        data={'name':'新枪','role':'workpiece','model':model,'body':'entity','feature':'entity/handle',
              'actuator':'plunger','joint':'PlungerJoint'}
        status, issue=self.post('/v1/production/assets',data)
        self.assertEqual((status,issue['code']),(422,'SKILL_BINDING_MISSING'))
        data.pop('joint')
        data['slider']={'direction':'X','travel_mm':10,'moving_mass_kg':.018,'stiffness_n_m':140,'damping_ns_m':3}
        status, asset=self.post('/v1/production/assets',data)
        self.assertEqual(status,201,asset)
        self.assertAlmostEqual(asset['parts']['actuator']['travel_m'],.01)
        from pxr import Usd,UsdPhysics
        stage=Usd.Stage.Open(str(self.catalog.assets/asset['usd']))
        joint=stage.GetDefaultPrim().GetChild('ProductionSlider')
        self.assertEqual(UsdPhysics.DriveAPI(joint,'linear').GetStiffnessAttr().Get(),140)

    def test_physical_acceptance_uses_all_user_limits(self):
        from composed_skills import implementation
        import numpy as np
        binding = {'axis':[1,0,0],'travel_m':.01,'limits_m':{'stroke':.007,'reset':.001,'drift':.005}}
        def simulate(stroke,residual,drift):
            samples=[]
            for i in range(40):
                body=np.eye(4)
                body[1,3] = drift if i>12 else 0
                button=body.copy()
                button[0,3] = 0 if i<7 else stroke if i<23 else residual
                samples.append({'poses':{'composed_actor':body,'actuator1':button}})
            return implementation('press_plunger').audit(samples,binding,1)
        self.assertTrue(simulate(.0075,.0008,.004)['passed'])
        self.assertEqual(simulate(.0065,0,0)['reason'],'PLUNGER_TRAVEL_NOT_REACHED')
        self.assertEqual(simulate(.008,.0013,0)['reason'],'PLUNGER_NOT_RESET')
        self.assertEqual(simulate(.008,.0008,.006)['reason'],'FIXTURE_DISPLACED')

    def test_independent_audit_requires_two_separate_completed_cycles(self):
        import shutil
        import numpy as np
        from task_plugins import load
        from composed_skills import DIRECTORY,filename
        from scene_contract import digest
        name='press_plunger'
        source=self.root/'source'
        source.mkdir()
        handler=source/filename(name)
        shutil.copyfile(DIRECTORY/(name+'.py'),handler)
        scene=self.root/'tasks/test/0'
        scene.mkdir(parents=True)
        (scene/'scene_info.json').write_text('{}')
        evidence=self.root/'evidence'
        evidence.mkdir()
        launch={'task':'test','scene':'0','robot_id':'g2crsb90d','source_sha256':{handler.name:digest(handler)}}
        (self.root/'launch.json').write_text(json.dumps(launch))
        limits={'stroke':.007,'reset':.001,'drift':.005}
        ops=[{'skill':name,'part':'button','limits_m':limits} for _ in range(2)]
        config={'goal':{'operations':ops,'placement':None,'workpiece':'tool','reference':'rack','preserve_parts':False},
                'assets':{'workpiece':{'parts':{'button':{'axis':[1,0,0],'travel_m':.010}}}}}
        samples=[]
        for i in range(90):
            body=np.eye(4);button=body.copy()
            button[0,3]=.009 if 10<=i<20 or 56<=i<68 else 0
            samples.append(json.dumps({'sim_time':i/120,'poses':{'composed_actor':body.tolist(),
                                      'actuator0':button.tolist(),'actuator1':button.tolist()}}))
        (evidence/'object-physics-120hz.jsonl').write_text('\n'.join(samples))
        def audit(second_start, second_end):
            windows=[{'event':'composed_operation_window','operation':index,'start_s':lo/120,'end_s':hi/120}
                     for index,(lo,hi) in enumerate([(0,40),(second_start,second_end)])]
            starts=[{'event':'step_started','sim_time':w['start_s'],'step':{'skill':name,
                     'parameters':{'operation':w['operation']}}} for w in windows]
            (evidence/'skill-execution.jsonl').write_text('\n'.join(map(json.dumps,starts+windows)))
            with patch('task_geometry.task_spec',return_value={'placement_geometry':config}):
                return load('compose_tabletop').audit(self.root,None,[])[0]
        self.assertTrue(all(audit(44,85).values()))
        self.assertFalse(audit(0,40)['press_plunger_1'])
        self.assertFalse(audit(45,72)['press_plunger_1'])
        (evidence/'object-physics-120hz.jsonl').write_text('\n'.join(samples[:42]+samples[43:]))
        self.assertFalse(audit(44,85)['press_plunger_1'])
        excursion=json.loads(samples[42])
        excursion['poses']['composed_actor'][1][3]=.006
        samples[42]=json.dumps(excursion)
        (evidence/'object-physics-120hz.jsonl').write_text('\n'.join(samples))
        self.assertFalse(audit(44,85)['press_plunger_1'])

    def test_integrated_pilot_blocks_release_and_resumes_same_child(self):
        from composed_qualification import integrated_pilot
        from robot_adapters import UnsupportedRequest
        pilot_path=self.root/'pilot.json'
        pilot_path.write_text(json.dumps({'status':'trial'}))
        parent={'status':'qualifying_full_task','production_pilot':{'job_path':str(pilot_path)}}
        main=self.root/'parent.json'
        with patch('composed_qualification.collect',return_value={'status':'incomplete'}) as collect:
            with self.assertRaises(UnsupportedRequest) as issue:
                integrated_pilot(main,parent,{})
            self.assertEqual(issue.exception.details['code'],'PRODUCTION_PILOT_FAILED')
            self.assertFalse(json.loads(main.read_bytes())['production_pilot']['passed'])
            self.assertEqual(collect.call_args.args,(pilot_path,))
        audit=self.root/'independent-task-geometry.json'
        audit.write_text(json.dumps({'passed':True}))
        pilot_path.write_text(json.dumps({'status':'complete','dataset':{'official_reader_verified':True,
                              'sources':[{'run':str(self.root)}]}}))
        with patch('composed_qualification.collect',side_effect=AssertionError('duplicate trial')):
            integrated_pilot(main,parent,{})
        self.assertTrue(parent['production_pilot']['passed'])

    def test_cold_intake_logs_user_actions_and_declared_help(self):
        from production_trial import Trials
        ledger=Trials(self.catalog)
        trial=ledger.start({'operator':'acceptance-user'})
        ledger.event(trial['id'],'asset_registration',{'annotations':{'feature':'handle'}})
        ledger.event(trial['id'],'developer_intervention',{'reason':'adjusted trajectory'})
        result=ledger.get(trial['id'])
        self.assertEqual(result['declared_developer_interventions'],1)
        self.assertEqual(len(result['events']),2)
        with patch('production_trial.release',return_value='changed'):
            from robot_adapters import UnsupportedRequest
            with self.assertRaises(UnsupportedRequest) as error:
                ledger.check(trial['id'])
            self.assertEqual(error.exception.details['code'],'TRIAL_RELEASE_CHANGED')

    def test_gripper_clearance_rejects_separate_assets_that_block_the_pick(self):
        from types import SimpleNamespace
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics
        from scene_composer import grasp_fixture_clearance
        from task_geometry import bbox_corners
        stage = Usd.Stage.CreateInMemory()
        rack = UsdGeom.Cube.Define(stage, '/World/Objects/rack/shelf')
        rack.CreateSizeAttr(.08)
        UsdPhysics.CollisionAPI.Apply(rack.GetPrim())
        row = {'xyz':[0.,0.,0.], 'xyzw':[0.,0.,0.,1.]}
        model = SimpleNamespace(config={'gripper_collision_usd':'robot.usda','tcp':{'frame':'gripper_r_center_link'}})
        metadata = {'layout':{'rack':row,'tool':dict(row)},'project_composed_goal':{
            'goal':{'placement':'on_fixture','workpiece':'tool','reference':'rack'},
            'assets':{'workpiece':{'annotations':{},'grasp':{'offset_m':[0.,0.,0.],'axis':0}}}}}
        hand = np.array([bbox_corners(np.array([-.03,-.06,-.02]),np.array([.03,.06,.02]))])
        with patch('scene_composer.authored_gripper', return_value=hand):
            metadata['layout']['tool']['xyz'] = [.01,.08,0.]
            with self.assertRaisesRegex(ValueError,'Grasp clearance blocked'):
                grasp_fixture_clearance(stage, metadata, model)
            metadata['layout']['tool']['xyz'] = [.01,.14,0.]
            result = grasp_fixture_clearance(stage, metadata, model)
            self.assertGreater(min(result['gaps_m']),0.)

    def test_measured_pilot_ranks_distinct_prepared_layouts_and_preserves_quotas(self):
        import numpy as np
        from composed_qualification import prioritize_pilot_layouts
        from scene_contract import choose_replacement
        evidence = self.root/'pilot/evidence'
        evidence.mkdir(parents=True)
        poses = {channel:np.eye(4).tolist() for channel in ['composed_actor','composed_reference']}
        (evidence/'object-physics-120hz.jsonl').write_text(json.dumps({'poses':poses})+'\n')
        sources = {}
        for name, offset in [('far',.3),('near',.01),('middle',.08)]:
            folder = self.root/name
            folder.mkdir()
            row = {'xyz':[offset,0.,0.],'xyzw':[0.,0.,0.,1.],'entity_local_bbox':{'min':[-.01]*3,'max':[.01]*3}}
            scene = {'project_composed_goal':{'goal':{'workpiece':'gun','reference':'rack'}},
                     'layout':{'gun':row,'rack':row}}
            (folder/'scene_info.json').write_text(json.dumps(scene))
            sources[name] = {'directory':str(folder),'scene_id':name}
        quotas = [{'scene_id':'far','successes':2},{'scene_id':'near','successes':2}]
        binding = {'template':'compose_tabletop','scene_sources':sources,'scenes':['far','near'],'reserves':['middle']}
        job = {'production_pilot':{'audit':str(evidence.parent/'audit.json')},
               'plan':{'tasks':[{'task_id':'t','scene_quotas':quotas}]}, 'task_bindings':{'t':binding},
               'success_counts':{'t':{'far':0,'near':0}},'scene_preflight':{'compose_tabletop':{}}}
        prioritize_pilot_layouts(job)
        self.assertEqual(binding['scenes'], ['near','middle'])
        self.assertEqual(binding['reserves'], ['far'])
        self.assertEqual(quotas, [{'scene_id':'near','successes':2},{'scene_id':'middle','successes':2}])
        job['success_counts']['t']['near']=1
        prioritize_pilot_layouts(job)
        self.assertEqual(job['success_counts']['t'],{'near':1,'middle':0})
        trials = [{'scene':'near','scene_failure_signature':'PLUNGER_UNREACHABLE'}]
        self.assertEqual(choose_replacement(binding['reserves'],trials,'near',flexible_production=True),
                         ('far','PLUNGER_UNREACHABLE'))

    def test_report_does_not_deliver_unverified_episodes(self):
        job={'status':'dataset_finalization_failed','production':{'requested':10,'order':{
             'workpiece':'a','reference':'b','layouts':10},'goal':{'operations':[]}},
             'dataset':{'sources':[{'run':'unverified'}]}}
        self.assertEqual(report(job)['remaining'],10)

    def test_report_exposes_failed_independent_measurement(self):
        from production_report import failures
        from scene_admission import scene_failure
        metric = {'passed':False, 'reason':'FIXTURE_DISPLACED_DURING_PRESS_SEQUENCE',
                  'sequence_tool_movement_m':.0059}
        path = self.root/'independent-task-geometry.json'
        path.write_text(json.dumps({'checks':{'press_plunger_1':False},'metrics':{'press_plunger_1':metric}}))
        issues = failures({'attempts':[{'scene':'layout-1','run_directory':str(self.root)}]})
        self.assertEqual(issues, [{'scene':'layout-1','code':metric['reason'],'check':'press_plunger_1',
                                   'details':metric,'evidence':str(path)}])
        self.assertEqual(scene_failure(self.root), 'FIXTURE_DISPLACED_DURING_PRESS_SEQUENCE/press_plunger_1')
