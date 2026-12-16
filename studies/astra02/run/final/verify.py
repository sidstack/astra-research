import hashlib,json,math,os
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
freeze=Path('run/frozen/experiments/astra02/run/freeze').read_text().splitlines()
for line in freeze[:8]:
 sha,name=line.split()
 assert hashlib.sha256((Path('run/frozen')/name.lstrip('/')).read_bytes()).hexdigest()==sha
for i in range(1,5):
 r=read(f'run/handback{i}.json')
 assert r['status']=='ok' and list(r['models'].values())==['resident']
assert 'Health check passed' in Path('run/handback4-router.log').read_text()
g=read('run/grades.json')
assert len(g)==7
for name in g:
 s=g[name]['scores']
 assert s['ground']['hit']==35 and not (s['ground']['gain'] or s['ground']['loss'])
audit=read('run/audit.json')
assert read('traces/results/restore.json')['sha256']==audit['pi']['sha256']
rep=read('repeat/report.json')
assert rep['restore']['hash']==rep['ctrl']['hash']==audit['pi']['sha256']
for name,r in rep.items():
 if name not in ['restore','ctrl']:assert r['hash']==read(f'traces/results/{name}.json')['sha256']
 assert all(len(v)==4 and all(x==v[0] for x in v) for k,v in r.items() if k.startswith(('move','draw7','draw28','tool','text')))
 assert not r['ground']['different'] and not r['ground']['flips']
for n in ['ctrl','shared']:
 assert len(rep[n]['world'])==128
 assert not any(t['correct'] for t in rep[n]['world'] if t['axes']>=2)
 assert not rep[n]['drawing']['flips']
assert len(read('digits/paired.json'))==750
assert len(read('tower/details.json'))==520
assert len(read('axis/details.json'))==168
assert len(read('focus/paired.json'))==364
assert len(read('transfer/nulls.json'))==128
assert len(read('streams/paired.json'))==48
assert len(read('coalition/paired.json'))==11
assert sum(len(v) for v in read('gains/paired.json').values())==544
d=read('direct/report.json')
assert [sum(r['hit'] for r in d[str(i)]['cam']) for i in range(3)]==[30,32,30]
assert all(d[str(i)]['ground']['hits']==35 for i in range(2))
p=read('nulls/report.json')
assert len(p)==32 and not any(x['both'] for x in p)
assert Path('direct/direction').read_bytes()==Path('nulls/out/direct/direction').read_bytes()
print('Frozen inputs, handbacks, stock grades, original and repeated model hashes, per-study counts and key endpoints verified.')
