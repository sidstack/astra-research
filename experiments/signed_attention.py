"""Exact finite decomposition of two attention reads in a cross-application direction."""
from .transfer_read import *
from .weightpath import masks
from .attention import quant
from functools import lru_cache
from collections import Counter
REGIONS=['Before','Choice field','Status','Other image','Suffix']
PARTS=['Query']+['Key · '+s for s in REGIONS]+['Value · '+s for s in REGIONS]+['Kernel residual']
SELECT=[(3,[12]),(11,[6]),(15,[1]),(19,[4]),(23,[0,4]),(23,[8,14]),(31,[5,6]),(35,[3])]
def attention(q,k,v,axis):
    """Head-agnostic scalar transport. q [h,d], k and v [h,t,d]."""
    scales=q.shape[-1]**-.5
    s=np.einsum('hd,htd->ht',q,k)*scales
    m=s.max(axis=1,keepdims=True)
    z=s-m-np.log(np.exp(s-m).sum(axis=1,keepdims=True))
    p=np.exp(z)
    val=np.einsum('hd,htd->ht',axis,v)
    return z,p,val
def split(q0,q1,k0,k1,v0,v1,axis):
    u,p,a=attention(q0,k0,v0,axis)
    z,r,b=attention(q1,k1,v1,axis)
    d=z-u
    # Difference quotient is stable away from zero. Midpoint error is O(d²).
    base=(r+p)/2
    L=np.divide(r-p,d,out=base.copy(),where=abs(d)>1.e-7)
    middle=(a+b)/2
    adj=L*(middle-(L*middle).sum(1,keepdims=True)/L.sum(1,keepdims=True))
    dQ=np.einsum('hd,htd->ht',q1-q0,(k0+k1)*.5)
    dK=np.einsum('hd,htd->ht',(q0+q1)*.5,k1-k0)
    m=adj*q0.shape[-1]**-.5
    terms=np.stack([m*dQ,m*dK,base*(b-a)],axis=1)
    delta=(r*b).sum(1)-(p*a).sum(1)
    assert np.isfinite(terms).all() and np.allclose(terms.sum((1,2)),delta,rtol=1e-9,atol=1e-11)
    return terms,delta
def support(r,t):
    n=t[2,-1].size;H=r['geometry'][r['target']]
    status=[467,545,433,54] if (r['layout']//2)%2==0 else [65,545,468,54]
    im,mm=masks(t,H+[status])
    out=np.zeros((5,n),float)
    out[0,:im[0]]=1;out[-1,im[-1]+1:]=1
    out[1,im]=mm[:-1].sum(0);out[2,im]=mm[-1];out[3,im]=1-mm.sum(0)
    assert np.all(out>=0) and np.allclose(out.sum(0),1.)
    return out
def unpack(t,l):
    k=quant(t[30,l].reshape(-1,2,256)).transpose(1,0,2)
    v=quant(t[31,l].reshape(-1,2,256)).transpose(1,0,2)
    q=t[32,l].reshape(16,256)
    y=t[33,l].reshape(16,256)
    return [x.astype('f8') for x in (q,k,v,y)]
def diff(x,y,w,masks):
    a,b=x[0],y[0]
    v0,v1=x[-1],y[-1];out=[]
    for i in (0,1):
        idx=slice(i*8,i*8+8)
        Q=a[idx],b[idx]
        kv=[np.broadcast_to(t[u][i],(8,*t[u][i].shape)) for u in (1,2) for t in (x,y)]
        # Observed prefix K,V are allowed to vary even though their token IDs agree.
        terms,z=split(*Q,*kv,w[idx])
        agg=np.einsum('hst,rt->hsr',terms,masks)
        truth=np.einsum('hd,hd->h',v1[idx]-v0[idx],w[idx])
        val=np.column_stack([agg[:,0].sum(1),agg[:,1],agg[:,2],truth-z])
        assert np.allclose(val.sum(-1),truth,rtol=1.e-8,atol=1.e-9)
        out.append(val)
    return np.concatenate(out)
def axes():
    old=np.load(WORK/'trace/binding/cube.npz')
    cs=contrasts(old['Z'])
    d=np.stack([cs[k].mean(0) for k in NAMES]).astype('f8')
    return d/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-15)
def sample(t,w,g):
    data=np.zeros((4,10,16,len(PARTS)))
    err=np.zeros((4,10,16))
    for l in range(10):
        u=[unpack(x,l) for x in t]
        for j,(q,k,v,y) in enumerate(u):
            rep=np.arange(16)//8
            raw=np.einsum('hd,htd->ht',q,k[rep])/16
            p=np.exp(raw-raw.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            obs=np.einsum('ht,htd->hd',p,v[rep])
            err[j,l]=np.linalg.norm(obs-y,axis=-1)/np.maximum(np.linalg.norm(y,axis=-1),1.e-12)
        for j,(a,b) in enumerate([((0,1),(2,3)),((2,0),(3,1))]):
            for ix,(v1,v2) in enumerate((a,b)):
                data[j,l]+=diff(u[v1],u[v2],w[j,l],g)*.5
                data[j+2,l]+=diff(u[v1],u[v2],w[2,l],g)*((1-2*ix)*(1-2*j))
    assert np.allclose(data[2].sum(-1),data[3].sum(-1),rtol=1.e-7,atol=1.e-7)
    return data,err
def read():
    # Keep only one four-screen layout in memory.
    meta=archived();w=axes();rows=[];errors=[]
    ordered_ids=ordered()
    for i in range(12):
        ts=[]
        for j in ordered_ids[i*4:i*4+4]:
            a,x,t=load('newroles',f'{j}-0')
            assert meta[j]['sha']==a['version']
            if ts:assert all(np.array_equal(t[k,-1],ts[0][k,-1]) for k in (2,3,4,5))
            ts.append(t)
        u,v=sample(ts,w,support(meta[j],t))
        rows.append(u);errors.append(v)
        print('layout',i,'max reconstruction error',round(float(v.max()),5),flush=True)
    r,e=np.stack(rows),np.stack(errors)
    assert np.median(e)<.004 and np.quantile(e,.999)<.01
    from tools.runner import read as read_json
    prior=read_json(WORK/'figures/state-transfer.json')['metrics']['heads']
    for j,k in enumerate(NAMES):
        ref=np.array(prior[k]['projection'])
        assert np.allclose(r[:,j].sum(-1),ref,rtol=2.e-4,atol=.0001)
    np.savez(WORK/'trace/newroles/sources.npz',data=r,error=e,directions=w)
def pool_terms(y):
    return y
def paint():
    archive=WORK/'trace/newroles/sources.npz'
    z=np.load(archive);data=z['data'];e=z['error']
    info=[];f,ax=plt.subplots(2,2,figsize=(16,10),layout='constrained')
    labels=['Q','K pre','K field','K status','K image','K suffix','V pre','V field','V status','V image','V suffix','Residual']
    sites=[str(k)+' / '+','.join(str(a) for a in heads) for k,heads in SELECT]
    titles=['Saved','Goal match','Interaction via status','Interaction via selection']
    for i,title in enumerate(titles):
        y=np.stack([data[:,i,(k-3)//4][:,heads].mean(axis=1) for k,heads in SELECT],1)
        y=pool_terms(y)
        sums=y.sum(-1)
        means=y.mean(0)
        scale=np.mean(np.abs(y).sum(-1),0)
        m=means/scale[:,None]
        a=ax.flat[i]
        mat=np.column_stack((m,sums.mean(0)/scale))
        a.imshow(mat,cmap='BrBG',vmin=-.8,vmax=.8,aspect='auto')
        a.set(title=title,xticks=range(len(labels)+1),xticklabels=labels+['Sum'],yticks=range(len(sites)),yticklabels=sites)
        a.tick_params(axis='x',labelsize=8.5,rotation=30);a.axvline(11.5,color='#0c1521',lw=2)
        for p,q in np.ndindex(mat.shape):
            t=mat[p,q]
            if abs(t)>.005 or q==12:a.text(q,p,str(round(t*100)),ha='center',va='center',color='white' if abs(t)>.44 else '#0c1521',fontsize=8.5)
        info.append(dict(title=title,order=labels,site=sites,data=y.tolist(),scale=scale.tolist(),normalized=mat.tolist(),pos=(sums>0).sum(0).tolist()))
        print(title,[(sites[j],round(float(mat[j,-1]),2),labels[np.argmax(abs(m[j]))],round(float(m[j,np.argmax(abs(m[j]))]),2)) for j in range(len(sites))])
    f.suptitle('Cross-application state read   ·   signed % of mean absolute contributions     /     pre-image changes included')
    publish('attention-terms',f,dict(items=info,source=sha(archive.read_bytes()),terms=PARTS,err=np.quantile(e,[0,.5,.999,1]).tolist(),all_means=data.mean(0).tolist()))
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
