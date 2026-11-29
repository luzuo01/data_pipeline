"""Trusted executable tool skills for tabletop composition."""

from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re


DIRECTORY = Path(__file__).resolve().parent / 'pipeline/interaction_skills'
REGISTRY_FILE = 'composed-skill-registry.json'


def catalog():
    snapshot = Path(os.environ.get('GENIE_RUN_SOURCE','/nonexistent'))
    if (snapshot/REGISTRY_FILE).is_file():
        return json.loads((snapshot/REGISTRY_FILE).read_bytes())
    return {source.stem: descriptor(source) for source in sources()}


def plugin_root():
    from robot_adapters import ROOT
    return ROOT / 'var/plugins'


def sources():
    return [*sorted(DIRECTORY.glob('*.json')), *sorted(plugin_root().glob('*/*.json'))]


def source_file(name):
    if not isinstance(name, str) or not re.fullmatch('[a-z][a-z0-9_]{0,60}', name):
        raise ValueError('Invalid plugin name')
    bundled = DIRECTORY / (name+'.json')
    return bundled if bundled.is_file() else plugin_root() / name / (name+'.json')


def descriptor(source):
    row = json.loads(source.read_bytes())
    name = source.stem
    if (not re.fullmatch(r'[a-z][a-z0-9_]{0,60}',name) or row['id']!=name or
            not source.with_suffix('.py').is_file() or set(row)-{'observations','criteria','asset_role','handoff'}!={
                'id','description','part_kind','binding_fields','requires','parameters','precondition','success','failures'}):
        raise ValueError(f'Invalid interaction skill descriptor: {source.name}')
    if row['parameters']!=['object','role','part','operation'] or 'prim' not in row['binding_fields']:
        raise ValueError(f'Invalid operation parameters: {name}')
    if row.get('asset_role','workpiece') not in ('workpiece','reference') or type(row.get('handoff',False)) is not bool:
        raise ValueError(f'Invalid operation scope: {name}')
    observations=row.get('observations',[])
    if not isinstance(observations,list) or not all(isinstance(v,str) and re.fullmatch(r'[a-z][a-z0-9_]*',v) for v in observations):
        raise ValueError(f'Invalid observation names: {name}')
    criteria = row.get('criteria',{})
    if not isinstance(criteria,dict) or any(not isinstance(rule,dict) or set(rule)!={'unit','min','max'} or
            not isinstance(rule['unit'],str) or type(rule['min']) not in (float,int) or
            type(rule['max']) not in (float,int) or not rule['min'] <= rule['max'] for rule in criteria.values()):
        raise ValueError(f'Invalid acceptance criteria: {name}')
    return row


def filename(name):
    if name not in catalog():
        raise ValueError('Unregistered interaction skill: '+str(name))
    return 'composed-skill-'+name+'.py'


def implementation(name, snapshot=None):
    path = Path(snapshot or os.environ.get('GENIE_RUN_SOURCE','/nonexistent')) / filename(name)
    if not path.is_file():
        if snapshot is not None or os.environ.get('GENIE_RUN_SOURCE'):
            raise ValueError('The frozen run lacks its interaction skill implementation')
        path = source_file(name).with_suffix('.py')
    spec = spec_from_file_location('interaction_skill_'+name,path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    if any(not callable(getattr(module,method,None)) for method in ('validate_asset','execute','audit')):
        raise ValueError(f'Interaction skill {name} needs validate_asset, execute and audit')
    return module
