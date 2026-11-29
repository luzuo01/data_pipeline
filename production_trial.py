"""Cold-onboarding ledger. Operator-declared interventions and observed submissions stay distinct."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import uuid

from production_catalog import gap, label, obj


def release():
    root = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    paths = [*root.glob('*.py'), *root.glob('trajectory_studio/*.*'), *root.glob('pipeline/**/*.py'),
             *root.glob('pipeline/**/*.json'), *root.glob('configs/**/*.json')]
    for path in sorted(p for p in paths if p.suffix in ('.py','.js','.json','.css','.html')
                       and 'validated-recipes' not in p.parts):
        hasher.update(path.relative_to(root).as_posix().encode()+b'\0')
        hasher.update(hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).digest())
    return hasher.hexdigest()


class Trials:
    def __init__(self,catalog):
        catalog.store.mkdir(parents=True,exist_ok=True)
        self.path=catalog.store/'trial-ledger.sqlite'
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS trials (id TEXT PRIMARY KEY, operator TEXT, release TEXT, started REAL)')
            db.execute('CREATE TABLE IF NOT EXISTS events (trial TEXT, stamp REAL, kind TEXT, data TEXT)')

    def start(self,data):
        obj(data,['operator'])
        identity=uuid.uuid4().hex
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT INTO trials VALUES (?,?,?,?)',(identity,label(data['operator']),release(),time.time()))
        return self.get(identity)

    def get(self,identity):
        if not isinstance(identity,str) or not re.fullmatch('[a-f0-9]{32}',identity):
            raise ValueError('无效的冷接入测试编号')
        with closing(sqlite3.connect(self.path)) as db, db:
            row=db.execute('SELECT operator,release,started FROM trials WHERE id=?',(identity,)).fetchone()
            if not row:
                raise ValueError('找不到冷接入测试')
            events=[{'time':t,'action':k,'details':json.loads(v)} for t,k,v in db.execute(
                'SELECT stamp,kind,data FROM events WHERE trial=? ORDER BY rowid',(identity,))]
        return {'id':identity,'operator':row[0],'release':row[1],'started':row[2],'events':events,
                'elapsed_to_last_event_s':round(events[-1]['time']-row[2],2) if events else 0,
                'declared_developer_interventions':sum(e['action']=='developer_intervention' for e in events)}

    def check(self,identity):
        trial=self.get(identity)
        if trial['release']!=release():
            raise gap('TRIAL_RELEASE_CHANGED','测试开始后平台版本发生变化，请重新冻结并开始新的测试')
        return trial

    def event(self,identity,kind,details):
        self.check(identity)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT INTO events VALUES (?,?,?,?)',(identity,time.time(),kind,json.dumps(details,ensure_ascii=False)))
