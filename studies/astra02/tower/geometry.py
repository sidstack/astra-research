import numpy as np,json,hashlib
from pathlib import Path
load=lambda f:json.loads(Path(f).read_text())
p=Path("tower/position.sample").read_bytes()
assert hashlib.sha256(p).hexdigest()=='b2057140084c50a033ae75d3bcfef80cf6a681044fc10314bb9233244e9437e6'
p=(np.frombuffer(p,"<u2").astype('u4')<<16).view('f4').reshape(48,48,1152).astype('d')
p-=p.mean((0,1))
x=p.mean(0,keepdims=True);y=p.mean(1,keepdims=True)
energies={k:float(np.mean(v*v)/np.mean(p*p)) for k,v in [('x',x),('y',y),('residual',p-x-y)]}
print(energies)
rows=[]
for i,j in enumerate(load("dev.json")):
 o=load(f'axis/out/img{i}/clean.json')
 g=load(f'axis/out/img{i}/identity.metadata')
 assert o['id']==j['id']
 shape=np.array(j['img_size'])
 bbox=np.array(j['bbox']).reshape(2,2)*1000/shape
 target=bbox.mean(0)
 d=o['point']-target
 rows.append(dict(i=i,app=o['app'],label=o['kind'],hit=o['hit'],target=list(target),delta=list(d),point=o['point'],size=list(bbox[1]-bbox[0]),distance=float(np.linalg.norm(d)),cells=[g['nx'],g['ny']]))
for label in ['text','icon','both']:
 a=[j for j in rows if j['label']==label or label=='both']
 for maxd in [30,1000]:
    b=[j for j in a if j['distance']<=maxd]
    v=np.array([j['delta'] for j in b]); t=np.array([j['target'] for j in b])-500
    print(label,maxd,len(b),sum(j['hit'] for j in b),np.round(np.median(v,axis=0),2),np.round(np.median(abs(v),axis=0),2),np.round((v*t).sum(0)/(t*t).sum(0),4))
Path('tower/geometry.json').write_text(json.dumps(dict(energies=energies,items=rows),indent=2))
