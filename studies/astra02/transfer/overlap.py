from pathlib import Path
import json
import numpy as np
a=json.load(open('transfer/attention.json'))
b=json.load(open('focus/heads.json'))
keys=[(l,h) for l in range(3,40,4) for h in range(16)]
def group(rows):
 d={k:[] for k in keys}
 for r in rows:d[(r['layer'],r['head'])].append(r)
 return d
m=group(a);n=group([r for r in b if r['decode']])
out=[]
for k in keys:
 v={'l':k[0],'h':k[1]}
 for j,(s,t) in enumerate([(slice(0,16),slice(0,26)),(slice(16,32),slice(26,52))]):
    for name in ['keys','objects']:
        v[name+str(j)]=float(np.mean([min(r[name]) for r in m[k][s]]))
    v['ground'+str(j)]=float(np.mean([r['contrast'] for r in n[k][t]]))
    v['both'+str(j)]=min(v[w+str(j)] for w in ['keys','objects','ground'])
 out.append(v)
for name in ['keys','objects','ground','both']:
 print(name)
 for v in sorted(out,key=lambda r:-r[name+'0'])[:3]:print(v['l'],v['h'],*[round(v[q+str(j)],5) for q in ['keys','objects','ground'] for j in [0,1]])
Path('transfer/overlap.json').write_text(json.dumps(out,indent=2))
