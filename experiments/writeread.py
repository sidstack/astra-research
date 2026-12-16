"""Exact paired accounting at the final gated read, and endpoint write substitutions."""
from .writers import *
def assemble():
    hs=[];hcs=[];Y=[]
    for i in range(24):
        a=[];b=[];v=[]
        for c in S:
            key=f'{i}-{c}'
            ans,x,d=load('desk-writer',key)
            t,r,u=load('deskres',key)
            assert np.array_equal(x,r) and ans['request']==t['request']
            h=np.stack([d[25,k].ravel() for k in range(81)])
            pre=np.stack([u[23,k].ravel() for k in range(81)])
            assert np.array_equal(h,pre)
            a.append(h);b.append(x);v.append(ans['answer'])
        hs.append(a);hcs.append(b);Y.append(v)
    return np.stack(hs),np.stack(hcs),Y
def attribution():
    W=loadweights()
    base=WORK/'trace'/'desk-writer'
    H,X,replies=assemble();head=contrast()
    r=H[:,:,-1].reshape(-1,8192)
    calc,g,N,bottleneck=final(W,r)
    truth=X[:,:,-1].reshape(-1,2048)
    error=np.linalg.norm(truth-calc,axis=-1)/np.linalg.norm(truth,axis=-1)
    later=r.reshape(-1,4,2048)
    gain=(1+W['output_hc_norm.weight']).reshape(4,2048)/np.sqrt((later**2).mean(-1,keepdims=True)+1e-6)
    A=(g.reshape(-1,4,2048)*gain*head/4).reshape(24,3,8192)
    contribution=np.diff(H,axis=2,prepend=np.zeros_like(H[:,:,:1]))
    assert np.allclose((r*A.reshape(-1,8192)).sum(-1),calc@head,atol=.0001)
    def dot(x,v):return np.einsum('ijd,id->ij',x,v)
    out=[]
    for q in [1,2]:
        u,v=contribution[:,0],contribution[:,q]
        a,b=A[:,0],A[:,q]
        add=dot(u-v,(a+b)*.5);mix=dot((u+v)*.5,a-b)
        gap=(truth@head).reshape(24,3);gap=gap[:,0]-gap[:,q]
        actual=(calc@head).reshape(24,3);actual=actual[:,0]-actual[:,q]
        assert np.max(abs((add+mix).sum(-1)-actual))<.001
        print(S[q], 'observed',gap.mean(),'sim',actual.mean(),'write',add.sum(-1).mean(),'modulation',mix.sum(-1).mean())
        def top(x):return [(int(j),round(float(x[:,j].mean()),2)) for j in np.argsort(abs(x.mean(0)))[::-1][:10]]
        print('signed writes',top(add),'mod',top(mix))
        # Hold the other 80 writes fixed, re-evaluate all final normalizations and gates.
        patched=[]
        for k in range(0,81,4):
            change=u[:,k:k+4]-v[:,k:k+4]
            hh=H[:,q,None,-1,:]+change
            y,*_=final(W,hh.reshape(-1,8192))
            patched.append((y@head).reshape(24,-1)-(calc@head).reshape(24,3)[:,q:q+1])
        patch=np.concatenate(patched,axis=1)
        print('terminal',top(patch))
        out.append(dict(name=S[q],direct=add.tolist(),modulation=mix.tolist(),patch=patch.tolist(),actual=gap.tolist(),sim=actual.tolist()))
    rel=np.abs((calc-truth)@head)
    print('relative max',error.max(),'contrast MAE',rel.mean(),'max',rel.max())
    np.savez(base/'decomp.npz',H=H,X=X,A=A,g=g,N=N,bottleneck=bottleneck)
    (base/'write.json').write_text(json.dumps(dict(pairs=out,errors=error.tolist(),readout_error=rel.tolist())))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
