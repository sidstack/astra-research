import json,statistics,collections
from pathlib import Path
rows=json.load(open('streams/paired.json'))
out={}
for m in sorted(set(r['m'] for r in rows)):
 g=[r for r in rows if r['m']==m]
 groups={}
 for r in g:
    if r['choices'][0]==r['choices'][15]:continue
    a,b=r['choices'][0],r['choices'][15]
    key=f"{r['i']}_{r['j']}"
    groups[key]={str(k):[j for j in range(16) if j.bit_count()==k and r['choices'][j]==b] for k in range(5)}
 s=collections.Counter([r['choices'][16] for r in g])
 freq=[sum(len(v[str(k)]) for v in groups.values()) for k in range(5)]
 print(m,len(groups),freq,'shuffle valid',s['red']+s['blue'],len(g))
 out[m]=dict(reversals=groups,counts=freq,shuffle=dict(s))
Path('streams/interactions.json').write_text(json.dumps(out,indent=2))
