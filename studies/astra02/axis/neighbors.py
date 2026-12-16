import numpy as np,json,math
from pathlib import Path
A=Path('axis/out')
def read(i):
 d=A/f'img{i}'
 z=json.loads((d/'clean.json').read_text())
 m=json.loads((d/'identity.metadata').read_text())
 return d,z['app'],m['ny'],m['nx']
def vis(i):
 d,_,h,w=read(i)
 parts=[]
 for f in sorted(d.glob('*.raw'),key=lambda p:int(p.stem)):
    b=f.read_bytes();n=len(b)//4112
    ids=np.frombuffer(b,dtype='<i4',count=n)
    x=(np.frombuffer(b,dtype='<u2',offset=16*n).reshape(n,2048)[ids==248056].astype('u4')<<16).view('f4')
    parts.append(x)
 x=np.concatenate(parts)
 assert x.shape==(w*h,2048) and np.isfinite(x).all()
 x-=x.mean(0)
 return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1e-8)
out=[]
for i in range(52):
 d,a,h,w=read(i)
 donors=[k%52 for k in range(i+1,i+52) if read(k%52)[1]!=a and read(k%52)[2:]==(h,w)]
 if not donors:continue
 j=donors[0]
 x,y=vis(i),vis(j)
 index=np.arange(w*h);r,c=divmod(index,w)
 cos=x@y.T
 best=cos.argmax(1)
 dr,dc=divmod(best,w)
 for label,mask in [('all',index>=0),('center',(r>=h/4)&(r<3*h/4)&(c>=w/4)&(c<3*w/4))]:
    same=cos[index,index]
    moved=np.mean([cos[index,(r+u)%h*w+(c+v)%w] for u,v in [(0,round(w/8)),(0,-round(w/8)),(round(h/8),0),(-round(h/8),0)]],axis=0)
    error=np.hypot((dr-r)/h,(dc-c)/w)
    mean=lambda a:float(a[mask].mean())
    out.append(dict(i=i,j=j,app=a,donor=read(j)[1],region=label,n=int(mask.sum()),same=mean(same),moved=mean(moved),wins=mean(same>moved),exact=mean(best==index),near=mean(error<=.03),median_distance=float(np.median(error[mask]))))
Path('axis/neighbors.json').write_text(json.dumps(out,indent=2))
for label in ['all','center']:
 s=[v for v in out if v['region']==label]
 print(label,len(s),len(set(v['app'] for v in s)),{k:round(float(np.median([v[k] for v in s])),5) for k in ['same','moved','wins','exact','near','median_distance']})
