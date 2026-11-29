"""Run and reuse native qualification episodes for new interaction bindings."""

import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import uuid

from composed_goal import TASK_ID, asset_profiles, unsupported
from composed_skills import catalog, source_file
from robot_adapters import ROOT
from scene_contract import content_id, digest


def collect(job_path):
    subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'batch_collect.py'),
                    '--job',str(job_path),'--wait-for-worker'],check=True)
    return json.loads(job_path.read_bytes())


def write(path, value):
    with NamedTemporaryFile(dir=path.parent,mode='w',encoding='utf-8',delete=False) as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2)
    Path(stream.name).replace(path)


def qualification_scope(goal, operation, robot_id, image_id, asset_root=None):
    profiles = asset_profiles(asset_root or ROOT/'GenieSimAssets')
    owner = catalog()[operation['skill']].get('asset_role', 'workpiece')
    parts = profiles[goal[owner]]['parts']
    return {
        'robot':robot_id,'arm':'right','image':image_id,'operation':operation,
        'part':parts[operation['part']], 'fixed_reference_xy_m':goal.get('fixed_reference_xy_m'),
        'assets':{role:{'id':goal[role],'usd_sha256':digest(profiles[goal[role]]['source_usd']),
                        'profile':{k:v for k,v in profiles[goal[role]].items() if k!='source_usd'}}
                  for role in ('workpiece','reference')},
        'runtime':{file:digest(ROOT/file) for file in ('project_runtime_hooks.py','collection_programs.py',
                    'task_geometry.py','composed_skills.py',
                    'composed_goal.py','scene_composer.py','skill_executor.py','pipeline/task_contracts/compose_tabletop.py',f'pipeline/robots/{robot_id}.json')},
        'implementation_sha256':digest(source_file(operation['skill']).with_suffix('.py')),
    }


def qualify(goal, operation, scope, main_job, main_path):
    validate_goal={**goal,'placement':None,'preserve_parts':False,'operations':[operation]}
    instruction=f"Validate {operation['skill']} on {goal['workpiece']} in {goal['reference']}"
    requests=ROOT/'requests'
    request=requests/('qualify-'+uuid.uuid4().hex+'.json')
    write(request,{'instruction':instruction,'goals':{TASK_ID:validate_goal},
                    'scene_request':{'mode':'compose_from_library','scene_count':1,'variation':['layout'],'seed':731},
                    'trajectory_request':{'total_episodes':1}})
    key = content_id(scope)
    prior = main_job.setdefault('qualification_bindings',{}).get(key)
    if prior:
        path = Path(prior)
    else:
        path = prepare_binding_job(request,scope)
        if path is None:
            return None,{'cause':'qualification_preparation_failed','request':str(request)}
        main_job['qualification_jobs'].append(str(path))
        main_job['qualification_bindings'][key] = str(path)
        write(main_path,main_job)
    done = json.loads(path.read_bytes())
    if done['status'] != 'complete':
        done=collect(path)
    return binding_evidence(done,path,scope,operation)


def prepare_binding_job(request,scope):
    result=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'prepare_skill_plans.py'),
                           '--instruction-file',str(request),'--tasks',TASK_ID,
                           '--robot-id',scope['robot']],capture_output=True,text=True)
    if result.returncode:
        request.with_suffix('.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        return None
    return Path(json.loads(result.stdout.splitlines()[-1])['path'])


def binding_evidence(done,path,scope,operation):
    if done['status']!='complete' or not (done.get('dataset') or {}).get('official_reader_verified'):
        from production_report import failures
        return None,{'cause':done['status'],'path':str(path),'attempts':done.get('attempts',[]),'failures':failures(done)}
    run=Path(done['dataset']['sources'][0]['run'])
    accepted=json.loads((run/'launch.json').read_bytes())
    verifier=run/'independent-task-geometry.json'
    audit=json.loads(verifier.read_bytes())
    measurement=audit['metrics'][operation['skill']+'_0']
    if not audit['passed'] or not measurement['passed'] or accepted['image_id']!=scope['image']:
        return None,{'cause':'qualification_evidence_mismatch','path':str(path)}
    return {'passed':True,'scope':scope,'run':str(run),'job_id':done['job_id'],
            'audit_path':str(verifier),'audit_sha256':digest(verifier),'measurement':measurement},None


def integrated_pilot(main_path, job, goal):
    """Persist the full-sequence pilot before the batch starts, including across worker restarts."""
    pilot = job.setdefault('production_pilot', {})
    job['status'] = 'qualifying_full_task'
    write(main_path,job)
    if 'job_path' not in pilot:
        request = ROOT/'requests'/('pilot-'+job['job_id']+'.json')
        write(request,{'instruction':job['production']['instruction'],'goals':{TASK_ID:goal},
                       'scene_request':{**job['production']['scene_request'],'scene_count':1,'seed':8143},
                       'trajectory_request':{'total_episodes':1}})
        result = subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'prepare_skill_plans.py'),
                                 '--instruction-file',str(request),'--tasks',TASK_ID,
                                 '--robot-id',job['robot_id']],capture_output=True,text=True)
        if result.returncode:
            diagnostic = request.with_suffix('.log')
            diagnostic.write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
            raise unsupported('完整任务试跑准备失败，详见 '+str(diagnostic),'PILOT_PREPARATION_FAILED')
        pilot['job_path'] = json.loads(result.stdout.splitlines()[-1])['path']
        write(main_path,job)
    path = Path(pilot['job_path'])
    done = json.loads(path.read_bytes())
    if done['status'] != 'complete':
        done = collect(path)
    dataset = done.get('dataset') or {}
    sources = dataset.get('sources',[])
    if done['status']=='complete' and dataset.get('official_reader_verified') and len(sources)==1:
        audit = Path(sources[0]['run'])/'independent-task-geometry.json'
        if audit.is_file() and json.loads(audit.read_bytes()).get('passed') is True:
            pilot.update(passed=True,audit=str(audit),sha256=digest(audit))
            write(main_path,job)
            return
    pilot.update(passed=False,status=done['status'],attempts=done.get('attempts',[]),
                 scene_preflight=done.get('scene_preflight',{}))
    job['status']='production_pilot_failed'
    write(main_path,job)
    error=unsupported('完整任务试跑未通过','PRODUCTION_PILOT_FAILED')
    error.details['pilot']=pilot
    raise error


def prioritize_pilot_layouts(job):
    """Choose among already distinct prepared layouts using the measured successful start."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from task_geometry import bbox_corners, transformed_points

    if job.get('attempts') or 'layout_selection' in job:
        return
    task = job['plan']['tasks'][0]
    binding = job['task_bindings'][task['task_id']]
    if not binding.get('reserves') or len(binding['scenes']) < 2:
        return
    trial = Path(job['production_pilot']['audit']).parent
    with (trial/'evidence/object-physics-120hz.jsonl').open() as stream:
        measured = json.loads(next(stream))['poses']
    scores = {}
    for scene_id in [*binding['scenes'], *binding['reserves']]:
        scene = json.loads((Path(binding['scene_sources'][scene_id]['directory'])/'scene_info.json').read_bytes())
        goal = scene['project_composed_goal']['goal']
        distances = []
        for role, channel in [('workpiece','composed_actor'), ('reference','composed_reference')]:
            row = scene['layout'][goal[role]]
            box = row['entity_local_bbox']
            corners = bbox_corners(box['min'],box['max'])
            candidate = Rotation.from_quat(row['xyzw']).apply(corners) + row['xyz']
            reference = transformed_points(np.asarray(measured[channel]),corners)
            distances.append(float(np.max(np.linalg.norm(candidate-reference,axis=1))))
        scores[scene_id] = max(distances)
    ordered = sorted(scores, key=scores.get)
    quota_count = len(binding['scenes'])
    active, spares = ordered[:quota_count], ordered[quota_count:]
    binding.update(scenes=active, reserves=spares)
    for quota, scene_id in zip(task['scene_quotas'],active,strict=True):
        quota['scene_id'] = scene_id
    job['success_counts'][task['task_id']] = dict.fromkeys(active,0)
    job['scene_preflight'][binding['template']]['reserve_candidates'] = [binding['scene_sources'][s] for s in spares]
    job['layout_selection'] = {'pilot_run':str(trial),'initial_max_corner_displacement_m':scores,
                               'selected_layouts':active.copy()}


def ensure(job_path):
    job=json.loads(job_path.read_bytes())
    request=json.loads(Path(job['original_request_file']).read_bytes())
    goal=request.get('goals',{}).get(TASK_ID,{})
    operations=goal.get('operations',[])
    if (not operations and not job.get('production')) or job['status'] in ('complete','scene_search_exhausted'):
        return
    from collection_control import IMAGE
    image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip()
    directory=ROOT/'output/composed-skill-certificates'
    directory.mkdir(parents=True,exist_ok=True)
    job.setdefault('qualification_jobs',[])
    job.setdefault('composed_skill_certificates',{})
    job['status']='qualifying_skills'
    write(job_path,job)
    from composed_skills import catalog
    for operation in operations:
        if catalog()[operation['skill']].get('handoff'):
            # The panel is interlocked on a loaded workpiece and is exercised
            # in the integrated physical pilot instead of a detached trial.
            continue
        scope=qualification_scope(goal,operation,job['robot_id'],image)
        key=content_id(scope)
        path=directory/(key+'.json')
        existing=json.loads(path.read_bytes()) if path.is_file() else {}
        audit=Path(existing.get('audit_path','/nonexistent'))
        if (existing.get('passed') is not True or existing.get('scope')!=scope or not audit.is_file()
                or digest(audit)!=existing.get('audit_sha256')):
            receipt,error=qualify(goal,operation,scope,job,job_path)
            if error:
                job['status']='skill_qualification_failed'
                job['qualification_error']=error
                write(job_path,job)
                failure=unsupported('The registered skill failed native qualification',
                                    'SKILL_QUALIFICATION_FAILED',skills=[operation['skill']])
                failure.details['job_id']=job['job_id']
                failure.details['qualification']=error
                raise failure
            write(path,receipt)
        job['composed_skill_certificates'][key]=str(path)
        write(job_path,job)
    if job.get('production'):
        integrated_pilot(job_path,job,goal)
        prioritize_pilot_layouts(job)
    job['status']='skill_plans_prepared'
    job.pop('qualification_error',None)
    write(job_path,job)
