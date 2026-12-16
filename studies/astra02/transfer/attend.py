from pathlib import Path
import json,numpy as np,sys,hashlib
sys.path.insert(0,'focus')
from analyze import bf
A=Path('transfer/out')
refs=[json.loads(r) for r in Path('transfer/experiments/astra02/run/pi/translations.jsonl').read_text().splitlines()]
rows=[]
for i,z in enumerate(refs):
 p=Path('transfer/fresh')/z['id']/'record.json'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==z['sha']
 views=json.loads(p.read_text())['readings']
 d=A/f'world{i}_clean'
 ids=np.fromfile(d/'0.ids','<i4')
 n=len(ids)
 cells=np.nonzero(ids==248056)[0]
 assert len(cells)==1400 and n==1602
 windows=[]
 for v,readings in enumerate(views):
    def box(c):
        x,y=readings[c];a,b=int(x/32)+28*v,int(y/32)
        return {cells[56*r+s] for r in range(b-1,b+2) for s in range(a-1,a+2)}
    windows.append([list(set.union(*[box(c) for c in group])) for group in [['cyan','orange'],['white','red','green','blue']]])
 for l in range(3,40,4):
    k=bf(d/f'0.{l}.k').reshape(n,2,256)
    q=bf(d/f'{n}.{l}.q').reshape(2,8,256)
    logits=(q @ k.transpose(1,2,0)).reshape(16,n)/16
    p=np.exp(logits-logits.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    for h,t in enumerate(p):
        rows.append(dict(i=i,layer=l,head=h,image=float(t[cells].sum()),objects=[float(t[b[0]].sum()) for b in windows],keys=[float(t[b[1]].sum()) for b in windows],nkeys=[len(b[1]) for b in windows],nobjects=[len(b[0]) for b in windows]))
Path('transfer/attention.json').write_text(json.dumps(rows))
for h in (5,6):
 s=[v for v in rows if v['layer']==27 and v['head']==h]
 print(h,np.mean([v['image'] for v in s]),*[np.mean([v[k] for v in s],axis=0).tolist() for k in ('objects','keys','nkeys','nobjects')])
