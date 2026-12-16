from pathlib import Path
import json,itertools,statistics,math
A=Path('focus')
load=lambda f:json.loads(Path(f).read_text())
g=load('tower/geometry.json')['items']
hs=load(A/'heads.json')
sel=load(A/'selected.json')
def summ(x):
 vals=[r['chosen']-r['target'] for r in x]
 return dict(mean=statistics.mean(vals),median=statistics.median(vals),n=len(vals),wins=sum(v>0 for v in vals),p=sum(abs(sum(y))>=abs(sum(vals))-1e-10 for y in itertools.product(*[(v,-v) for v in vals]))/2**len(vals))
out={}
for name,(l,h) in sel.items():
 for d in (0,1):
    t=[r for r in hs if [r['layer'],r['head'],r['decode']]==[l,h,d] and g[r['i']]['distance']>30]
    z=summ(t)
    out[name+str(d)]={'summary':z,'items':t}
    print(name,d,z)
n=0
for r in hs:
 if [r['layer'],r['head'],r['decode']]!=[27,5,1]:continue
 i=r['i']
 w,h=g[i]['cells']
 u,v=r['peak']
 x,y=g[i]['target']
 n+=abs(u-int(x*w/1000))<=1 and abs(v-int(y*h/1000))<=1
print('peak in window',n)
out['peak_hits']=n
(A/'distractors.json').write_text(json.dumps(out,indent=2))
