"""Decode the observed Q/gate trellis and check against actual recorded query and write paths."""
import json,sys
from functools import lru_cache
import numpy as np
from .recurrent import relative,cosine,codes,get,gain,root
from .writers import roundbf,sigmoid,normalize,bf,sha,WORK,rot,load
from .residual_axis import W
from .screen import tensor_info
BLOCKS=[23,31,35,39]

def unpack5(p):
    assert p.dtype==np.uint8 and p.ndim==2 and p.shape[-1]%5==0
    byte=np.pad(p.astype('u2'),((0,0),(0,1)))
    start=np.arange(p.shape[1]*8//5)*5
    lo=start//8
    return (((byte[:,lo]|(byte[:,lo+1]<<8))>>(start%8).astype('u2'))&31).astype('u1')

def decode(raw,shape,planes):
    r,c=shape
    assert (r,c)==(8192,2048)
    assert planes[0][1]==26 and planes[2][5]==65536
    rb=planes[2][3];assert rb==256
    n=r*c*5//8
    sc=np.frombuffer(raw,'<f4',r,n)
    table=np.frombuffer(raw,'i1',65536,n+r*4)
    col=np.frombuffer(raw,'<f4',c//128,n+r*4+65536+256)
    assert np.all(col==1) and n+r*4+65536+256+c//32==len(raw)
    tokens=unpack5(np.frombuffer(raw,'u1',n).reshape(r,-1)).reshape(-1,rb,c)
    state=np.zeros_like(tokens,'u2')
    for j in range(4):
        state|=np.roll(tokens,j,axis=1).astype('u2')<<(5*j)
    return table[state].reshape(r,c)*sc[:,None]

@lru_cache(None)
def weights():
    db=tensor_info();out=W().copy()
    with (WORK/'audit/gates.bin').open('rb') as f:
        for b in BLOCKS:
            for op in ['qg','q_norm','hc_norm']:
                key,n,shape,enc,dtype,s,tr,planes=json.loads(f.readline())
                assert key==f'blk.{b}.attn_{op}.weight'
                blob=f.read(n)
                assert sha(blob)==s==db[key][6] and db[key][2:6]==[n,shape,enc,dtype]
                if op=='qg':
                    assert enc==7 and tr==['trellis','fwht128']
                    w=decode(blob,shape,planes)
                else:
                    assert enc==1 and dtype==3
                    w=bf(blob)
                if key in out:assert np.array_equal(w,out[key])
                out[key]=w
        assert not f.read()
    return out
def w(b,op):return weights()[f'blk.{b}.attn_{op}.weight']
def gates(b,x,prior):
    qg=roundbf(w(b,'qg')@codes(x.reshape(16,128))).reshape(16,2,256)
    q=roundbf(normalize(qg[:,0])*(w(b,'q_norm')+1))
    f=roundbf(sigmoid(qg[:,1]))
    N=normalize(prior.reshape(4,2048)).reshape(-1)*(1+w(b,'hc_norm'))
    inj=roundbf(2*sigmoid((w(b,'hc_inject')@roundbf(N))*.25))
    return q,f,inj
def project(b,x,prior,y):
    q,f,inj=gates(b,x,prior)
    raw=f*y.reshape(16,256)
    z=codes(roundbf(raw).reshape(32,128))
    proj=roundbf(w(b,'output')@z)
    post=roundbf(prior.reshape(4,2048)+inj[:,None]*proj)
    return q,f,inj,z,proj,post
def desktop(name):
    a,x,d=load('desk-writer',name);u,v,t=load('features',name)
    assert a['request']==u['request'] and np.array_equal(x,v)
    assert all(np.array_equal(d[25,h],t[25,h]) for h in range(81))
    return x,d,t
def calibrate():
    x,d,t=desktop('0-clean')
    for b in BLOCKS:
        h=2*b+1;l=(b-3)//4
        q0=d[32,l].reshape(16,256)
        y=d[33,l].reshape(16,256)
        pr=d[25,h-1].reshape(4,2048);po=d[25,h].reshape(4,2048)
        q,f,i,z,p,post=project(b,x[h-1],pr,y)
        print('block',b,'q',relative(q[:,64:],q0[:,64:]),cosine(q[:,64:],q0[:,64:]),'inj',i,gain(t,h))
        print('y',y.std(),'coded',relative(z,get(t,h)),cosine(z,get(t,h)),'proj',relative(p,t[42,h].ravel()),'write',relative(post-pr,po-pr))
        u=roundbf(w(b,'qg')@codes(x[h-1].reshape(16,128))).reshape(16,2,256); f=sigmoid(u[:,1])
        print('gate schemes',[relative(codes(k.reshape(32,128)),get(t,h)) for k in [f*y,roundbf(f)*y,roundbf(roundbf(f)*y),roundbf(f*y)]])
def observed(name,folder):
    if folder=='desktop':
        x,d,t=desktop(name)
        H=np.stack([d[25,i].ravel() for i in range(81)])
    else:
        a,x,d=load(folder,name)
        c,u,r=load('residual-c' if folder.endswith('compass') else 'residual-b',name)
        assert a['request']==c['request'] and np.array_equal(x,u)
        H=np.stack([r[23,i].ravel() for i in range(81)])
        t=None
    return x,d,t,H
def check(name,folder):
    x,d,t,H=observed(name,folder)
    R=[]
    for b in BLOCKS:
        h=2*b+1;l=(b-3)//4
        q0=d[32,l].reshape(16,256)
        y=d[33,l].reshape(16,256)
        pr=H[h-1].reshape(4,2048);po=H[h].reshape(4,2048)
        q,f,i,z,p,post=project(b,x[h-1],pr,y)
        a=dict(name=name,set=folder,block=b,query=relative(q[:,64:],q0[:,64:]),
            increment=relative(post-pr,po-pr),agreement=float((post==po).mean()))
        if t is not None:
            a.update(codes=relative(z,get(t,h)),injection=relative(i,gain(t,h).ravel()),
                 proj=relative(p,t[42,h].ravel()),wrong_order=relative(codes((f*y).reshape(32,128)),get(t,h)))
        R.append(a)
    return R
def verify():
    rows=[]
    for folder in ('desktop','att-bridge1','confirm-bridge1','att-compass','confirm-compass'):
        names=sorted(p.parent.name for p in root('desk-writer' if folder=='desktop' else folder).glob('*/d.trace'))
        print(folder,len(names),flush=True)
        for name in names:
            rows.extend(check(name,folder))
    (WORK/'gate-check.json').write_text(json.dumps(rows))
    report()
def report():
    data=json.loads((WORK/'gate-check.json').read_text())
    for folder in sorted({t['set'] for t in data}):
        rows=[r for r in data if r['set']==folder and r['name']!='0-clean']
        print(folder,len(rows))
        for k in list(rows[0])[3:]:
            d=np.array([r[k] for r in rows]);r=rows[d.argmax()]
            print(k,*(round(float(z),8) for z in (np.median(d),d.mean(),d.max())),r['name'],r['block'])
            if k in ('query','codes','increment'):assert d.mean()<(.02 if k=='increment' else .01)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
