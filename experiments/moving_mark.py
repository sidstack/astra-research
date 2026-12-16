"""Four possible marker identities with exactly repeated visual frames outside the source."""
from .digit_channel import cohort,masks,compass_masks,centers,palette
from .opponents import unpack,softmax
from .readtrace import load,WORK,sha,read
from tools.studio import plt,publish,Image
from collections import Counter
import math,sys,json
import numpy as np
NAMES=['Merger']+[f'{kind}{b}' for b in range(3,40,4) for kind in ['K','V']]
def center(u):return u-u.mean(axis=0,keepdims=True)-u.mean(axis=1,keepdims=True)+u.mean(axis=(0,1),keepdims=True)
def metric(u):
    # The first two axes are stimulus and position, both in initial physical order.
    assert u.shape[0]==u.shape[1]==4
    return np.einsum('ij,ij...->...',np.eye(4)-.25,u)/3
def frames(r):
    positions=[];s=r['sign'];nc=r['f']=='tracking'
    if nc:
        p=centers(r);radius=np.linalg.norm(p[0]-np.array([870,300]))
        a=r['source']-2*r['slot'];assert a==0
        angles=[s*j for j in range(6)];xs=[90+156*k for k in range(6)]
    else:
        radius=110;angles=[0,s*2];xs=[193,767]
    for step,(x,turn) in enumerate(zip(xs,angles)):
        th=(np.arange(4)*2+turn)*np.pi/4
        u=np.stack([x+radius*np.cos(th),(300 if nc else 326)+radius*np.sin(th)],1)
        positions.append(u)
    return np.stack(positions),angles
def collect(group):
    cases=sorted([r for r in cohort() if r['group']==group],key=lambda r:r['source'])
    F=cases[0]['f'];new=F=='tracking'
    assert [r['source'] for r in cases]==list(range(0,8,2) if new else range(4))
    coords,ang=frames(cases[0])
    n=len(coords)
    signals=[];weights=[];images=[];truth=[]
    for j,r in enumerate(cases):
        assert np.allclose(centers(r)[r['label']],coords[-1,j])
        loc=WORK/'scenes'/r['ds']/(r['key']+'.png')
        img=np.array(Image.open(loc).convert('RGB'));images.append(img)
        name='flow-'+r['ds'][0]
        a,x,d=load(r['folder'],r['i']);u,v,c=load(name,r['i'])
        assert a['ref']==u['ref']==[r['ds'],r['key']] and np.array_equal(x,v)
        boxes=[[x-25,y-25,50,50] for x,y in coords.reshape(-1,2)]
        im,A=(compass_masks if new else masks)(d,boxes)
        B=A/A.sum(1,keepdims=True)
        arrival=np.array([np.min(im[A[k]>0]) for k in range(len(A))]).reshape(n,4)
        p=[];w=[]
        for h in range(10):
            q,k,b,y=unpack(d,h)
            s=softmax(q,k.transpose(1,0,2))
            w.append((s[:,im]@A.T).T.reshape(n,4,16))
            for v in (k,b):p.append((B@v[:,im].transpose(1,0,2).reshape(len(im),-1)).reshape(n,4,-1))
        mm=(B@c[6,-1]).reshape(n,4,-1)
        signals.append([mm]+p)
        weights.append(np.stack(w,-2).reshape(n,4,160))
        truth.append(dict(label=r['label'],key=r['key'],order=r['source'],choice=a['pred']))
    imgs=np.stack(images);diff=(imgs!=imgs[:1]).any((0,3))
    yy,xx=np.where(diff)
    assert xx.max()<int(coords[1,:,0].min()-25)
    return dict(f=F,group=group,cases=truth,coords=coords.tolist(),angles=ang,
        reverse=[int((-k)%4) for k in ang],fixed=[int((-k//2)%4) if k%2==0 else None for k in ang],
        arrival=arrival.tolist(),pixels=int(diff.sum()),extent=list(map(int,(xx.min(),xx.max(),yy.min(),yy.max())))),\
        [np.stack([v[u] for v in signals]).transpose(1,0,2,3) for u in range(len(NAMES))],np.stack(weights).transpose(1,0,2,3)
def shifts(y):
    return np.stack([metric(np.roll(y,-i,axis=1)) for i in range(4)])
def ranks(y):
    diag=y[np.arange(4),np.arange(4)];top=y.max(1);delta=diag-top
    return ((delta==0)/np.sum(y==top[:,None],axis=1)).sum(0)
def vector(x):
    return metric(x[0])
def field(z,ref):
    ref=ref/max(np.linalg.norm(ref),1.e-12)
    M=[];e=[];bal=[];raw=[];align=[];spread=[];coord=[]
    for j in z:
        c=center(j);u=c@ref
        M.append(shifts(u));bal.append(ranks(u));raw.append(ranks(j@ref))
        coord.append(u)
        scale=np.linalg.norm(c);k=np.linalg.norm(j-j.mean(0))
        e.append(scale);spread.append(k)
        align.append(np.linalg.norm(metric(j))/max(1.e-12,scale))
    return dict(margin=np.stack(M).tolist(),balanced=np.stack(bal).tolist(),plain=np.stack(raw).tolist(),norm=e,variation=spread,
         matrices=np.stack(coord).tolist(),magnitude=align)
def scan():
    groups=sorted(set(r['group'] for r in cohort() if r['f'] in ('tracking','occlusion')))
    levels=[collect(g) for g in groups]
    out=[]
    for r,lat,w in levels:
        cross=[D for info,D,_ in levels if info['f']!=r['f']];assert len(cross)==2
        fields=[]
        for k,x in enumerate(lat):
            ref=np.mean([vector(Q[k]) for Q in cross],0)
            fields.append(field(x,ref))
        probs=dict(margin=[shifts(q).tolist() for q in w],balanced=[ranks(center(q)).tolist() for q in w],raw=[ranks(q).tolist() for q in w])
        out.append(dict(**r,fields=fields,probabilities=probs))
    (WORK/'moving.json').write_text(json.dumps(out))
def report():
    D=read(WORK/'moving.json')
    for v in D:
        f=v['fields'];u=np.stack([r['margin'] for r in f]);E=np.stack([r['norm'] for r in f]);v0=np.stack([r['variation'] for r in f])
        B=np.stack([r['balanced'] for r in f])
        print(v['group'],'start ranks',B[:,0].sum(),'of',4*len(f),'total')
        print('median norm to start',np.round(np.median(E/E[:,:1],0),5),'source coeff',np.round(np.median(u[:,:,0]/u[:,0,0:1],0),5))
        print('rank avg within',np.round(B.mean(0),2),'peaks',np.bincount(u[:,-1].argmax(1),minlength=4))
        print('last',[(NAMES[k],np.round(u[k,-1],3).tolist()) for k in (0,7,11,15,17,19)])
        m=np.array(v['probabilities']['margin'])
        for b,h in [(23,0),(31,6),(35,5),(39,3)]:
            print(b,h,np.round(m[-1,:,b//4*16+h]*100,3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
