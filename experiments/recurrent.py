"""Algebraic contraction of last-query recurrent reads on prefill. No gradients and no changed model."""
from .features import *
import math

def unpack(d,k,h):
    pairs=[(j,x) for (j,a),x in d.items() if j%100==k and j>=150 and a==h]
    (j,val),=pairs
    return val

def routing(Q,K,beta,decay,scale=None):
    """Effective coefficient of every value. State map is S' = a S (I-bkkᵀ) + b v kᵀ."""
    n,q,d=K.shape
    assert Q.shape==(q,d) and beta.shape==decay.shape==(n,q)
    v=Q.copy()*(d**-.5 if scale is None else scale)
    w=np.empty_like(beta)
    for j in range(n-1,-1,-1):
        y=beta[j]*np.einsum('hd,hd->h',K[j],v)
        w[j]=y
        v=(v-y[:,None]*K[j])*decay[j,:,None]
    return w

def slow(Q,K,V,beta,decay):
    n,q,d=K.shape
    S=np.zeros((q,V.shape[-1],d))
    for j in range(n):
        S*=decay[j,:,None,None]
        residual=V[j]-np.einsum('hvd,hd->hv',S,K[j])
        S+=beta[j,:,None,None]*residual[:,:,None]*K[j,:,None,:]
    return np.einsum('hvd,hd->hv',S,Q)*d**-.5

def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12))
def cosine(a,b):
    return float(a.ravel()@b.ravel()/(np.linalg.norm(a)*np.linalg.norm(b)+1e-20))

def tensors(d,h,chunk=64,scheme='repeat'):
    q,k,v,g,b,x,z,w=[unpack(d,j,h).astype('f4') for j in range(50,58)]
    n=len(k);q=q.reshape(-1,128);k=k.reshape(n,-1,128);v=v.reshape(n,-1,128)
    assert len(q)==k.shape[1] and v.shape[1]==32
    if len(q)==16:
        groups=np.arange(32)%16 if scheme=='tile' else np.arange(32)//2
        k=k[:,groups];q=q[groups]
    assert q.shape==(32,128)
    gs=g.reshape(n,32);b=b.reshape(n,32)
    log_decay=np.diff(gs,axis=0,prepend=np.zeros_like(gs[:1]));log_decay[::chunk]=gs[::chunk]
    return q,k,v,b,log_decay,x.reshape(32,128),z.reshape(32,128),w.reshape(-1,128)
def gateout(x,z,w,eps=1.e-6):
    S=x*(np.mean(x*x,axis=-1,keepdims=True)+eps)**-.5
    return S*w*sigmoid(z)
def codes(y):
    y8=rot(y);amax=np.maximum(abs(y8).max(axis=-1,keepdims=True),np.float32(1e-20))
    scale=amax/127
    q=np.rint(y8/scale).clip(-127,127)
    return (q*scale).reshape(-1)
def scan(d,h,chunk=64,scheme='repeat',eps=1.e-6):
    q,k,v,b,a,x,z,w=tensors(d,h,chunk,scheme)
    assert np.all(a<1.e-4) and np.all(b>=0) and np.all(b<=1)
    coeff=routing(q,k,b,np.exp(a))
    y=np.einsum('th,thv->hv',coeff,v)
    live=get(d,h)
    p=gateout(x,z,w,eps)
    sim=codes(roundbf(p))
    r=dict(gate_error=relative(p,unpack(d,58,h).reshape(32,128)),recurrence=relative(y,x),cos=cosine(y,x),out=relative(sim,live),gated=relative(rot(p).ravel(),live),
         head_error=np.divide(np.linalg.norm(y-x,axis=1),np.maximum(np.linalg.norm(x,axis=1),1e-10)).tolist(),
         gates=[float(a.min()),float(a.max()),float(b.min()),float(b.max())])
    return r,coeff,v,x,z,w,p
def probe(folder,name='0-clean'):
    a,x,d=load(folder,name)
    print('request',a['request'],'n',len(d[2,-1].ravel()))
    h=73
    for (k,l),t in d.items():
        if l==h and k>=25:print(k,t.dtype,t.shape,np.round([t.min(),t.mean(),t.std(),t.max()],6))
    print('staged',[(k,len([l for j,l in d if j==k])) for k in sorted({k for k,l in d}) if k>24])
    if not any(k%100==50 for k,l in d if k>=150):return
    g=unpack(d,53,h)
    print('chunk restart candidates',np.where((np.diff(g,axis=0)>0).sum(1)>8)[0][:40]+1)
    for chunk in [32,64,128]:
        for form in ['tile','repeat']:
            q,k,v,b,a,Y,Z,W=tensors(d,h,chunk,form)
            if np.max(a)>1e-3:continue
            A=routing(q,k,b,np.exp(a))
            y=np.einsum('th,thv->hv',A,v)
            print('recurrent',h,chunk,form,relative(y,Y),cosine(y,Y),np.linalg.norm(y)/np.linalg.norm(Y))
    x=get(d,h)
    for gain in (W,W+1):
        for z in [Z*sigmoid(Z),sigmoid(Z)]:
            raw=normalize(Y)*gain*z
            print('gate',float(gain.mean()),float(z.mean()),relative(codes(raw),x),cosine(rot(raw),x))
def verify(folder,chunk='64',form='repeat'):
    items=[]
    for path in sorted(root(folder).glob('*/d.trace')):
        name=path.parent.name;a,x,d=load(folder,name)
        for h in [73,75,77]:
            rec=scan(d,h,int(chunk),form)[0]
            items.append(dict(name=name,h=h,**rec))
    for h in [73,75,77]:
        L=[x for x in items if x['h']==h]
        print(h,len(L))
        for k in ['recurrence','cos','gate_error','out','gated','head_error']:
            t=np.array([r[k] for r in L]);print(k,np.round([t.min(),np.median(t),t.max()],7))
        assert np.median([t['recurrence'] for t in L])<.02
    (root(folder)/'recurrent.json').write_text(json.dumps(dict(chunk=int(chunk),scheme=form,rows=items)))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
