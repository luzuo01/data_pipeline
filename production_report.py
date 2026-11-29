"""Assemble the user's delivery from native job and official reader receipts."""
import json
from pathlib import Path


def failures(job):
    issues = []
    for attempt in job.get('attempts', []):
        if attempt.get('accepted') or not attempt.get('run_directory'):
            continue
        run = Path(attempt['run_directory'])
        audit = run/'independent-task-geometry.json'
        if audit.is_file():
            try:
                verdict = json.loads(audit.read_bytes())
            except ValueError:
                verdict = {}
            for check, passed in verdict.get('checks', {}).items():
                if passed is False:
                    details = verdict.get('metrics', {}).get(check, {})
                    code = details.get('reason') if isinstance(details, dict) else None
                    issues.append({'scene':attempt.get('scene'), 'code':code or 'TASK_GEOMETRY_CHECK_FAILED',
                                   'check':check, 'details':details, 'evidence':str(audit)})
        evidence = run/'evidence/skill-execution.jsonl'
        if not evidence.is_file():
            continue
        with evidence.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('event') == 'step_failed':
                    issues.append({'scene':attempt.get('scene'),'code':event.get('error_type'),
                                   'details':event.get('details'),'evidence':str(evidence)})
    return issues


def report(job):
    production = job['production']
    order = production['order']
    dataset = job.get('dataset') or job.get('partial_dataset') or {}
    sources = dataset.get('sources',[]) if dataset.get('official_reader_verified') is True else []
    attempts = {a.get('run_directory'):a for a in job.get('attempts',[])}
    episodes = []
    for source in sources:
        run = Path(source['run'])
        episodes.append({'scene':attempts.get(str(run),{}).get('scene',source.get('scene_id')),
                         'run':str(run),'native':str(run/'raw'),
                         'videos':str(run/'raw/observations/videos'),
                         'audit':str(run/'independent-task-geometry.json')})
    requested = production['requested']
    pilot = job.get('production_pilot',{})
    diagnostics = failures(job)
    for path in dict.fromkeys([*job.get('qualification_jobs',[]), *([pilot['job_path']] if 'job_path' in pilot else [])]):
        try:
            child = json.loads(Path(path).read_bytes())
        except (FileNotFoundError,ValueError):
            continue
        diagnostics.extend({**entry, 'trial':path} for entry in failures(child))
    return {'status':job['status'],'platform_release':production.get('platform_release'),
            'trial_id':production.get('trial_id'),'requested':requested,'delivered':len(episodes),
            'remaining':max(0,requested-len(episodes)),'layouts_requested':order['layouts'],
            'layouts_delivered':len({ep['scene'] for ep in episodes if ep['scene'] is not None}),
            'accepted_counts':job.get('success_counts',{}),'assets':[order['workpiece'],order['reference']],
            'skill_version':order.get('skill'),'steps':production['goal']['operations'],
            'skill_trials':job.get('qualification_jobs',[]),'full_task_trial':pilot,
            'dataset':dataset.get('dataset_path'),'official_reader_verified':bool(sources),
            'episodes':episodes,'failures':diagnostics, 'budget_reason':job.get('budget_reason'),
            'layout_selection':job.get('layout_selection'),'layout_replacements':job.get('scene_replacements',[]),
            'preflight':job.get('scene_preflight',{}),'qualification_error':job.get('qualification_error'),
            'export_error':job.get('dataset_failure')}
