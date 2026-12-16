from pathlib import Path
import json
f=Path('traces/results/memory.tsv')
m=[list(map(int,row.split())) for row in f.read_text().splitlines() if len(row.split())==3]
print(len(m),max(a[1] for a in m),max(a[2] for a in m))
R=Path('traces/results')
assert json.load(open(R/'restore.json'))['sha256']==json.load(open('run/audit.json'))['pi']['sha256']
for name in ('ctrlStock','delta','neighbor','rank','protected','ablate','shared'):
 s=Path('traces',name,'runtime.log').read_text()
 assert '/tmp/home/' not in s and '/tmp/v2' not in s and '/tmp/spatial' not in s and '/tmp/astra.rad' in s
 print(name,s.count('done from 127.0.0.1'))
