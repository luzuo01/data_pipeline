"""Content-addressed equipment, declarative skill recipes and production orders."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from composed_skills import catalog, source_file
from robot_adapters import ROOT, UnsupportedRequest
from scene_contract import count, digest


def gap(code, message, **details):
    error = UnsupportedRequest(message)
    error.details.update(code=code, **details)
    return error


def identifier(prefix, value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                     separators=(',', ':')).encode()
    return prefix + hashlib.sha256(raw).hexdigest()[:32]


def obj(value, required, optional=()):
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError('字段与规格不匹配。必填 ' + ', '.join(required))
    return value


def label(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 120:
        raise ValueError('名称或规格描述必须为 1 至 120 个字符')
    return value.strip()


def number(value, upper, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper or (not zero and value == 0):
        raise ValueError(f'无效的测量值 {value!r}')
    return value


def plugin_version(name):
    return identifier('plugin_', [digest(source_file(name).with_suffix(ext)) for ext in ('.json', '.py')])


def publish(root, name, files):
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix='.intake-') as temp:
        staging = Path(temp) / name
        staging.mkdir()
        for filename, content in files.items():
            (staging / filename).write_bytes(content)
        try:
            staging.rename(root / name)
        except OSError:
            if not (root / name).is_dir() or any((root / name / k).read_bytes() != v for k, v in files.items()):
                raise


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


class Catalog:
    def __init__(self, assets=None):
        self.assets = Path(assets or ROOT / 'GenieSimAssets')
        self.store = self.assets / 'production-registry'

    def save_skill(self, data):
        obj(data, ['name'], ['steps', 'specification', 'limits_mm'])
        liquid = re.search(r'吸取|排液|吸液|体积|[µμu]l|微升', str(data.get('specification','')) + str(data['name']), re.I)
        if 'specification' in data:
            if 'steps' in data:
                raise ValueError('中文规格和动作表只能选择一种')
            match = re.fullmatch(r'\s*(?:连续)?按压(?:活塞)?(?:并(?:松开)?复位)?(?:[，,]?\s*(?:重复)?([一二两三四1-4])次)?(?:并复位)?[。 ]*', label(data['specification']))
            if not match:
                raise gap('UNBOUND_SPECIFICATION','请指定已登记的动作、次数及验收条件，或使用动作表组合')
            copies = dict(zip('一二两三四',[1,2,2,3,4])).get(match[1], match[1] or 1)
            data = {**data,'steps':[{'action':'press_plunger','repeat':int(copies),
                    **({'limits_mm':data['limits_mm']} if 'limits_mm' in data else {})}]}
        elif 'steps' not in data or 'limits_mm' in data:
            raise ValueError('请在每个动作上填写验收条件')
        name = label(data['name'])
        if not isinstance(data['steps'], list) or not 1 <= len(data['steps']) <= 4:
            raise ValueError('每个技能需要一至四步')
        steps = []
        for step in data['steps']:
            obj(step, ['action'], ['repeat', 'limits_mm','criteria'])
            action = step['action']
            if not isinstance(action, str) or action not in catalog():
                raise gap('CONTROL_OR_MEASUREMENT_MISSING', '缺少该动作的控制器或独立验收器')
            limits = step.get('limits_mm')
            if limits is not None:
                if action != 'press_plunger':
                    raise ValueError('当前动作没有注册这些测量项')
                obj(limits, ['stroke', 'reset', 'drift'])
                limits = {k: number(v, 100, zero=k != 'stroke') / 1000 for k, v in limits.items()}
            rules = catalog()[action].get('criteria',{})
            criteria = step.get('criteria',{})
            obj(criteria,rules)
            for key,value in criteria.items():
                rule = rules[key]
                if type(value) not in (int,float) or not math.isfinite(value) or not rule['min']<=value<=rule['max']:
                    raise ValueError(f"{key} 应在 {rule['min']} 到 {rule['max']} {rule['unit']} 之间")
            steps.extend([{'skill': action, 'plugin_version': plugin_version(action),
                           **({'criteria':criteria} if criteria else {}),
                           **({'limits_m': limits} if limits is not None else {})}]
                         * count(step.get('repeat', 1), 'repeat', 4))
        if len(steps) > 4:
            raise ValueError('组合技能最多四次操作')
        if liquid and not any('liquid_volume' in catalog()[s['skill']].get('observations',[]) for s in steps):
            raise gap('MEASUREMENT_MISSING','所选技能缺少体积观测与验收')
        record = {'name': name, 'steps': steps}
        version = identifier('skill_', record)
        publish(self.store / 'skills', version, {'skill.json': json_bytes(record)})
        return {'version': version, **record}

    def list(self):
        assets = [json.loads(p.read_bytes()) for p in sorted(self.assets.glob('objects/chemlab/equip_*/composition.json'))]
        skills = [{'version': p.parent.name, **json.loads(p.read_bytes())}
                  for p in sorted(self.store.glob('skills/skill_*/skill.json'))]
        library={key:row['aliases'] for key,row in self.legacy().items() if 'grasp' in row or 'placement_slot' in row}
        return {'assets': assets, 'skills': skills, 'actions': catalog(),'library':library}

    def legacy(self):
        from composed_goal import asset_profiles
        return {k:p for k,p in asset_profiles(self.assets).items()
                if not k.startswith('equip_') and Path(p['source_usd']).is_file()}

    def adopt(self,key):
        import base64
        from production_assets import register
        if not isinstance(key,str) or key not in (library:=self.legacy()):
            raise gap('ASSET_NOT_FOUND','找不到已登记的原生器材')
        row=library[key]
        source=Path(row['source_usd'])
        data={'name':row['aliases'][0],'role':'workpiece' if 'grasp' in row else 'reference',
              'body':'entity','feature':'entity','model':{
                 'filename':source.name,'content':base64.b64encode(source.read_bytes()).decode()}}
        return register(self,data,legacy=row)

    def preview(self, order, instruction, *, trial=None):
        if not isinstance(instruction,str) or not 1 <= len(instruction.strip()) <= 8192:
            raise ValueError('请填写任务指令')
        record = {**self.compile(order, instruction), 'instruction': instruction}
        from production_trial import release
        record['platform_release'] = release()
        if trial:
            record['trial_id']=trial['id']
        version = identifier('order_', record)
        publish(self.store/'orders', version, {'order.json': json_bytes(record)})
        return {'version':version, **record}

    def frozen_order(self, version, instruction):
        if not isinstance(version,str) or not re.fullmatch(r'order_[a-f0-9]{32}',version):
            raise ValueError('请先完成订单能力匹配')
        path = self.store/'orders'/version/'order.json'
        if not path.is_file():
            raise ValueError('找不到已匹配订单')
        record = json.loads(path.read_bytes())
        if identifier('order_',record) != version or record['instruction'] != instruction:
            raise ValueError('任务指令与冻结订单不一致')
        from production_trial import release
        if record['platform_release'] != release():
            raise gap('ORDER_RELEASE_CHANGED','平台版本已变更，请重新匹配订单')
        return record

    def profile(self, version):
        if not isinstance(version, str) or not re.fullmatch(r'equip_[a-f0-9]{32}', version):
            raise ValueError('请选择已登记的资产版本')
        path = self.assets / 'objects/chemlab' / version / 'composition.json'
        if not path.is_file():
            raise gap('ASSET_NOT_FOUND', '找不到资产版本', asset=version)
        profile=json.loads(path.read_bytes())
        content={k:v for k,v in profile.items() if k not in ('asset_id','usd')}
        if (identifier('equip_',content)!=version or profile['asset_id']!=version
                or profile['usd']!=f'objects/chemlab/{version}/Aligned.usda'
                or digest(path.with_name('Aligned.usda'))!=profile['native_sha256']):
            raise gap('ASSET_VERSION_CHANGED','已登记的器材文件或部件标注发生变化')
        for name, expected in profile.get('texture_sha256', {}).items():
            texture = path.with_name(name)
            if not texture.is_file() or digest(texture)!=expected:
                raise gap('ASSET_VERSION_CHANGED','已登记的器材贴图发生变化')
        return profile

    def compile(self, order, instruction):
        obj(order, ['workpiece', 'reference', 'layouts', 'per_layout'],
            ['skill', 'placement', 'parameters', 'fixed_reference_xy_m', 'robot_base_pose', 'work_surface_height_m'])
        actor, fixture = (self.profile(order[key]) for key in ('workpiece', 'reference'))
        if not isinstance(instruction,str) or not instruction.strip():
            raise ValueError('请输入任务指令')
        if 'placement_slot' not in fixture or 'grasp' not in actor:
            raise gap('PART_BINDING_MISSING', '请为工件标注手柄、为托架标注托位')
        n = count(order['layouts'], 'layouts', 12)
        k = count(order['per_layout'], 'per_layout', 12)
        placement = order.get('placement', 'on_fixture')
        if placement not in (None, 'on_fixture') or placement is None and not order.get('skill'):
            raise ValueError('操作子任务需要选择技能')
        parameters = order.get('parameters', {})
        if not isinstance(parameters, dict):
            raise ValueError('parameters must be an object')
        used = set()
        skill = order.get('skill')
        operations = []
        recipe = None
        if skill is not None:
            if not isinstance(skill, str) or not re.fullmatch(r'skill_[a-f0-9]{32}', skill):
                raise ValueError('无效技能版本')
            path = self.store / 'skills' / skill / 'skill.json'
            if not path.is_file():
                raise gap('SKILL_NOT_REGISTERED', '找不到技能版本')
            recipe = json.loads(path.read_bytes())
            for step in recipe['steps']:
                action = step['skill']
                if step['plugin_version'] != plugin_version(action):
                    raise gap('PLUGIN_VERSION_CHANGED', '控制或验收插件已更新，请重新登记并试跑')
                descriptor = catalog()[action]
                criteria = dict(step.get('criteria', {}))
                for key, rule in descriptor.get('criteria', {}).items():
                    if key in parameters:
                        value = parameters[key]
                        if type(value) not in (float,int) or not rule['min'] <= value <= rule['max']:
                            raise ValueError('Parameter outside declared range: ' + key)
                        criteria[key] = value
                        used.add(key)
                if criteria:
                    step = {**step, 'criteria': criteria}
                kind = descriptor['part_kind']
                asset = fixture if descriptor.get('asset_role')=='reference' else actor
                parts = [part for part, binding in asset.get('parts', {}).items() if binding['kind'] == kind]
                if len(parts) != 1:
                    raise gap('SKILL_BINDING_MISSING', '请标注唯一的 ' + kind + ' 部件和对应的物理关节')
                part = asset['parts'][parts[0]]
                if step.get('limits_m', {}).get('stroke', 0) > part.get('travel_m', float('inf')):
                    raise gap('STROKE_OUT_OF_RANGE', '要求的行程超过该部件的物理行程')
                operations.append({**step, 'part': parts[0]})
        # Exact controlled Chinese for offline intake. Other phrasing is grounded by the
        # existing language planner and must agree with the selected recipe in full.
        canonical = f"用 G2 右臂把{actor['aliases'][0]}放到{fixture['aliases'][0]}上"
        if used != parameters.keys():
            raise ValueError('Unknown order parameter')
        if placement is None:
            canonical = f"用 G2 右臂在{fixture['aliases'][0]}上执行{recipe['name']}"
        elif recipe:
            canonical += '，再执行' + recipe['name']
        if parameters:
            canonical += '（' + '，'.join(f'{k}={v}' for k,v in sorted(parameters.items())) + '）'
        goal = {'status': 'compose_tabletop', 'workpiece': actor['asset_id'], 'reference': fixture['asset_id'],
                'placement': placement, 'operations': operations, 'preserve_parts': False}
        if instruction.strip().rstrip('。') != canonical:
            if re.search(r'(吸取|吸液|排液|体积|[µμu]l|微升)', instruction, re.I) and not any(
                    'liquid_volume' in catalog()[op['skill']].get('observations',[]) for op in operations):
                raise gap('MEASUREMENT_MISSING', '未登记液体体积的状态观测和独立验收')
            from natural_backend import QwenAPI
            from composed_goal import resolve
            profiles = {x['asset_id']: {**x, 'source_usd': str(self.assets / x['usd'])} for x in (actor, fixture)}
            wanted = {**goal, 'operations': [{key: op[key] for key in ('skill', 'part')} for op in operations]}
            try:
                parsed, _ = resolve(QwenAPI(), instruction, profiles)
            except UnsupportedRequest:
                raise
            except (OSError,ValueError,RuntimeError,KeyError,IndexError) as exc:
                raise gap('INTENT_RESOLUTION_FAILED','自然语言匹配未完成，可使用表单生成的指令') from exc
            if parsed != wanted:
                raise gap('ORDER_INTENT_MISMATCH', '指令的对象、动作或次数与所选技能不一致', expected=wanted)
        if 'fixed_reference_xy_m' in order:
            xy = order['fixed_reference_xy_m']
            if not isinstance(xy, list) or len(xy) != 2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in xy):
                raise ValueError('固定托架位置需提供两个以米为单位的有限坐标')
            goal['fixed_reference_xy_m'] = xy
        if 'robot_base_pose' in order:
            from composed_goal import validate_robot_base_pose

            validate_robot_base_pose(order['robot_base_pose'])
            goal['robot_base_pose'] = order['robot_base_pose']
        if 'work_surface_height_m' in order:
            from composed_goal import validate_work_surface_height

            validate_work_surface_height(order['work_surface_height_m'])
            goal['work_surface_height_m'] = order['work_surface_height_m']
        return {'goal': goal, 'order': dict(order), 'requested': n*k, 'canonical_instruction': canonical,
                'scene_request': {'mode': 'compose_from_library', 'variation': ['layout'], 'scene_count': n},
                'trajectory_request': {'total_episodes': n*k, 'distinct_dimensions': ['layout'] if n > 1 else []},
                'successes_per_scene': k}
