from pathlib import Path
import json,sys,numpy as np
A=Path('focus')
load=lambda f:json.loads(Path(f).read_text())
geom=load('tower/geometry.json')['items']
def bf(p):
 x=(np.fromfile(p,'<u2').astype('u4')<<16).view('f4')
 assert np.isfinite(x).all() and x.std()>0,p
 return x
def one(i):
 g=geom[i]
 d=A/'out'/f'clean_{i}'
 r=load(d/'result.json')
 assert r['point']==g['point']
 n=r['usage']['prompt_tokens']
 files=sorted(d.glob('*.ids'),key=lambda f:int(f.stem))
 ids=np.concatenate([np.fromfile(f,'<i4') for f in files])
 starts=[int(f.stem) for f in files if int(f.stem)<n]
 for j,v in zip(starts,starts[1:]+[n]):
    old=Path(f'axis/out/img{i}/{j}.raw')
    assert np.array_equal(np.fromfile(old,'<i4',count=v-j),ids[j:v])
 sel=np.nonzero(ids[:n]==248056)[0]
 w,h=g['cells']
 assert len(sel)==w*h
 def window(pt,dx,dy):
    x,y=pt
    col,row=int(x*w/1000)+dx,int(y*h/1000)+dy
    return sel[[((row+a)%h)*w+(col+b)%w for a in (-1,0,1) for b in (-1,0,1)]]
 region=[window(g['target'],dx,dy) for dx,dy in [(0,0),(w//2,0),(0,h//2),(w//2,h//2)]]+[window(g['point'],0,0)]
 rows=[]
 for l in range(3,40,4):
    k=np.concatenate([bf(d/f'{a}.{l}.k').reshape(b-a,-1,256) for a,b in zip(starts,starts[1:]+[n])])
    nk=k.shape[1]
    q=np.stack([bf(d/f'{a}.{l}.q').reshape(nk,16//nk,256) for a in (starts[-1],n)])
    z=(q @ k.transpose(1,2,0)).reshape(2,16,n)/16
    p=np.exp(z-z.max(-1,keepdims=True))
    p/=p.sum(-1,keepdims=True)
    for dec in (0,1):
     for head,s in enumerate(p[dec]):
        a,b,c,e,t=[float(s[ix].sum()) for ix in region]
        j=int(s[sel].argmax())
        rows.append(dict(i=i,layer=l,head=head,decode=dec,token=int(ids[n]),kv=nk,target=a,null=(b+c+e)/3,contrast=a-(b+c+e)/3,chosen=t,total=float(s[sel].sum()),peak=[j%w,j//w],entropy=float(-s@np.log(s.clip(1e-30)))))
 return rows
def summarize(rows):
 def stats(part):
    d={}
    for r in rows:
        if r['decode']==1 and r['i'] in part:d.setdefault((r['layer'],r['head']),[]).append(r)
    return {k:{key:float(np.mean([r[key] for r in v])) for key in ['contrast','total','target','chosen','null']} for k,v in d.items()}
 train=stats(range(26))
 best=max(train,key=lambda k:train[k]['contrast'])
 same=[k for k in train if k[0]==best[0]]
 med=np.median([train[k]['contrast'] for k in same])
 ctrl=min([k for k in same if k!=best and train[k]['contrast']<med],key=lambda k:abs(train[k]['total']-train[best]['total']))
 (A/'selected.json').write_text(json.dumps(dict(chosen=best,control=ctrl)))
 print('selected',best,ctrl)
 out={}
 for key,part in [('selection',range(26)),('replication',range(26,52)),('hits',[g['i'] for g in geom if g['hit']]),('far',[g['i'] for g in geom if g['distance']>30])]:
    t=stats(part)
    out[key]=[t[best],t[ctrl]]
    print(key,[[round(v,5) for v in j.values()] for j in out[key]])
 (A/'report.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 rows=[]
 for i in range(int(sys.argv[1])):
    rows+=one(i)
 print('first generated',set(r['token'] for r in rows),'kv',set(r['kv'] for r in rows))
 if i==51:
    (A/'heads.json').write_text(json.dumps(rows))
    summarize(rows)
