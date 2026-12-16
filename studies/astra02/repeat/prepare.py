import json,hashlib
from pathlib import Path
R=Path('traces/results')
names=['rank','ablate','protected','shared']
checks={a:json.load(open(R/(a+'.json')))['sha256'] for a in names}
checks['ctrl']=checks['restore']=json.load(open('traces/ctrl.json'))['sha256']
def points(a):return [json.loads(v)['point'] for v in (R/(a+'-ground.jsonl')).read_text().splitlines()]
indices=sorted({i for a in names for i,(x,y) in enumerate(zip(points(a),points('ctrl'))) if x!=y})
Path('repeat/locked.json').write_text(json.dumps(dict(checks=checks,items=indices),indent=2))
