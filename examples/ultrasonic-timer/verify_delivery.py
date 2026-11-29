"""Verify independently readable receipts for timing, layouts and real camera output in an export."""
import argparse
import json
from pathlib import Path
import av
from lerobot_v3 import verify_frame_time
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('dataset', type=Path)
parser.add_argument('--minutes', type=int, required=True)
parser.add_argument('--layouts', type=int, required=True)
args = parser.parse_args()
d, minutes, expected = args.dataset, args.minutes, args.layouts
if not __debug__:
    raise SystemExit('Run the verifier with Python assertions enabled')
exp=json.loads((d/'export_receipt.json').read_bytes())
reader=json.loads((d/'official_loader_receipt.json').read_bytes())
assert reader['passed'] and reader['numeric_readback_exact'] and reader['video_samples_match_shards']
assert exp['all_video_frames_decoded'] and exp['official_reader_verified'] and exp['training_eligible']
rows=[]
for src in exp['sources']:
    video=d/src['multiview'];p=video.parent
    audit=json.loads((p/'independent-task-geometry.json').read_bytes())
    verdict=next(v for v in audit['metrics'].values() if 'transitions' in v)
    stages=verdict['transitions']
    assert audit['passed'] and verdict['passed'] and verdict['minutes']==minutes and len(stages)==5
    idle,pending,confirm,release,start=stages
    assert idle['powered'] and not idle['running'] and not idle['pressed']
    assert pending['pending']==minutes and not pending['pressed']
    assert all(s['confirmed']==minutes and s['pending'] is None for s in (confirm,release,start))
    assert [(s['pressed'],s['running']) for s in (confirm,release,start)]==[(True,False),(False,False),(True,True)]
    assert all(a['time_s']<b['time_s'] for a,b in zip(stages,stages[1:]))
    with av.open(str(video)) as source:
        count=0
        for frame in source.decode(video=0):
            verify_frame_time(frame,count,30,video)
            count+=1
    measured_path=p/'evidence/object-physics-120hz.jsonl'
    with measured_path.open() as samples:
        first=json.loads(next(samples));observed={}
        expected_times={round(s['time_s'],6) for s in stages}
        for line in samples:
            row=json.loads(line);stamp=round(row['sim_time'],6)
            if stamp in expected_times:observed[stamp]=row['devices']['0']
    for s in stages:
        assert all(observed[round(s['time_s'],6)][key]==value for key,value in s.items() if key!='time_s')
    fix=first['poses']['composed_reference']
    layout=[round(fix[i][3],5) for i in range(3)]+[round(fix[0][0],5),round(fix[1][0],5)]
    assert count == src['frames'] and len(set(src['camera_order'])) == 3
    rows.append(dict(scene=src['scene_id'],layout=layout,run=src['run'],frames=count,cameras=src['camera_order'],
                     multiview=src['multiview'],transitions=stages))
assert len(rows)==len({tuple(r['layout']) for r in rows})==expected
assert sum(r['frames'] for r in rows)==reader['frames']
report=dict(dataset=d.name,minutes=minutes,episodes=len(rows),unique_layouts=expected,frames=reader['frames'],
            official_reader_verified=True,verified_against_physics_log=True,episode_records=rows)
print(json.dumps(report,ensure_ascii=False,indent=2))
