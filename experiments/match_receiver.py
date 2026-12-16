"""Receiver-specific removal of the transferred choice × goal direction from recorded K and V."""
from .local_match import *
from .comparator import SITES
from .recurrent import relative
from .transfer_read import components,maxflip
from pathlib import Path
LABELS=['observed','replay','K','V','KV','Whole local','Image','Random +','Random −']
OUTS=['Goal match','Interaction']
def stats(t,saved,w,B,M,rand):
    """Remove only the local match coordinate. Test K, V, both, total and matched displacements."""
    hdim=256
    # signs indexed by q first, then displayed choice for old, else by wrong.
    e=np.array([1.,-1.,-1.,1.] if len(t)==4 else [1.,-1.])
    assert len(t)==len(e)
    images=t[0][5,-1].ravel()
    assert all(np.array_equal(r[5,-1].ravel(),images) and np.array_equal(r[4,-1],t[0][4,-1]) for r in t)
    assert np.all(M>=0) and np.all(M<=1)
    res=[];err=[]
    for l in range(10):
        z=[np.stack([a[k,l].reshape(-1,2,hdim) for a in t]) for k in (30,31)]
        k,v=[quant(zz).astype('f8') for zz in z]
        q=np.stack([a[32,l].reshape(2,8,hdim) for a in t]).astype('f8')
        out=np.stack([a[33,l].reshape(2,8,hdim) for a in t]).astype('f8')
        W=w[:,l].reshape(len(OUTS),2,8,hdim)
        # Contract the two readouts per head without rerunning the rest of the model.
        def scalar(o):return np.einsum('thad,rhad->trha',o,W)
        def raw(K):return np.einsum('thad,tnhd->than',q,K)*hdim**-.5
        def value(V):return np.einsum('tnhd,rhad->trhan',V,W)
        def normalize(R):
            a=np.exp(R-R.max(-1,keepdims=True))
            return a/a.sum(-1,keepdims=True)
        def signed(Y):
            return np.einsum('t,trha->rha',e,Y)*(2/len(e))
        def score(S,T):return signed((normalize(S)[:,None]*T).sum(-1))
        S=raw(k);T=value(v);measured=signed(scalar(out));Y=score(S,T)
        head=np.einsum('than,tnhd->thad',normalize(S),v)
        err.append(relative(head,out))
        assert np.allclose(Y,signed(scalar(head)),atol=1.e-9)
        # Interaction-only contrast at each token. These are differences before multiplication by sign.
        fold=np.stack([np.einsum('t,tnhd->nhd',e,x)/len(e) for x in (k,v)])
        D=fold.reshape(2,-1,512)
        coef=np.einsum('and,ad->an',D,B[:,l])
        def delta(unit):
            return (coef[:,:,None]*unit[:,None]).reshape(fold.shape)
        proj=delta(B[:,l]);control=delta(rand[:,l])
        assert np.allclose(np.linalg.norm(proj,axis=-1),np.linalg.norm(control,axis=-1))
        def effect(P,loc):
            s0,s1=P*loc[None,:,None,None]
            return (e[:,None,None,None]*np.einsum('thad,nhd->than',q,s0)/16,
                    e[:,None,None,None,None]*np.einsum('nhd,rhad->rhan',s1,W)[None])
        ds,dv=effect(proj,M);ks,vs=effect(fold,M)
        img=np.zeros_like(M);img[images]=1
        ps,pv=effect(proj,img);rs,rv=effect(control,M)
        # Return effects as the read with the genuine component minus its removal.
        a=np.stack([measured,Y,Y-score(S-ds,T),Y-score(S,T-dv),Y-score(S-ds,T-dv),
                    Y-score(S-ks,T-vs),Y-score(S-ps,T-pv),Y-score(S-rs,T-rv),Y-score(S+rs,T+rv)])
        res.append(a.reshape(len(LABELS),len(OUTS),16))
    return np.stack(res,2),np.array(err)

def control(b,seed):
    u=b.reshape(2,10,2,256)
    r=np.random.default_rng(seed).normal(size=u.shape)
    r=remove(r,unit(u))
    u1=unit(r)*np.linalg.norm(u,axis=-1,keepdims=True)
    assert np.max(abs(dot(u,u1)))<1.e-9
    return u1.reshape(2,10,512)
def gather():
    Z=contrasts(np.load(WORK/'trace/binding/cube.npz')['Z'])
    meta=json.loads(str(np.load(DIR/'local-match.npz')['meta']))
    recs=read(P/'binding/rows.json')
    out=[];errors=[]
    for item in meta:
        old,i,train=[item[k] for k in ['old','case','keep']]
        B=basis(*original()[train].mean(0))[2]
        w=np.stack([unit(Z[label][train].astype('f8').mean(0)) for label in OUTS])
        rand=control(B,15682+int(old)*90+i)
        pair=[];err=[]
        for s in [0,1]:
            if old:
                rr=sorted([r for r in recs if r['i']==i and r['b']==s],key=lambda r:(r['q'],r['s']))
                ts=[load(*origin(r))[2] for r in rr]
                box=read(P/'binding/boxes.json')[i][:2]
            else:
                ix=ordered()[4*i:4*i+4][s::2]
                ts=[load('newroles',f'{u}-0')[2] for u in ix]
                t=archived()[ix[0]];field=t['target']
                box=[t['geometry'][field][j] for j in [t['goal'][field],pixel_alts()[i]]]
            im,a=masks(ts[0],box);M=np.zeros(ts[0][2,-1].size);M[im]=a.sum(0)
            r,e=stats(ts,s,w,B,M,rand);pair.append(r);err.append(e)
        if old:
            assert np.allclose((pair[0][0,0]+pair[1][0,0])*.5,dot(Z[OUTS[0]][i],w[0]),atol=1.e-5)
            assert np.allclose(pair[1][0,1]-pair[0][0,1],dot(Z[OUTS[1]][i],w[1]),atol=1.e-5)
        out.append(np.stack(pair));errors.append(np.stack(err))
        if len(out)%6==0:print(item['app'],i,len(out),'max error',np.max(errors),flush=True)
    assert np.max(errors)<.01
    np.savez(DIR/'match-receiver.npz',responses=out,errors=errors,meta=json.dumps(meta),labels=LABELS)

def slices():
    z=np.load(DIR/'match-receiver.npz');out=z['responses']
    return np.stack([out[:,:,:,0].mean(1),out[:,1,:,1]-out[:,0,:,1]]),z
def display():
    R,z=slices()
    print('max err',z['errors'].max(),'order',LABELS)
    for j in range(2):
        print(OUTS[j])
        for l,H in SITES:
            x=R[j,:,:,(l-3)//4][:,:,H].mean(-1)
            print(l,H,*[np.round(m.mean(0),3).tolist() for m in (x[:18],x[18:])],'positive both',(x[:18,4]>0).sum(),(x[18:,4]>0).sum())
def figure():
    R,z=slices();f,axes=plt.subplots(2,2,figsize=(15,9.2),layout='constrained')
    y=np.stack([R[:,:,:,(l-3)//4][:,:,:,H].mean(-1) for l,H in SITES],axis=3)
    yy=np.moveaxis(y,2,3)
    labels=[f'{k} / '+','.join(map(str,H)) for k,H in SITES]
    for i,h in enumerate(['Match','Match × saved']):
        for j,sub in enumerate([slice(0,18),slice(18,None)]):
            Y=yy[i,sub].mean(0)
            X=Y[:,[0,2,3,4,5,6,7]]
            X[:,-1]=np.abs(yy[i,sub,:,7:]).mean((0,2))
            c=X/np.maximum(np.max(abs(X),axis=0,keepdims=True),1.e-9)
            p=axes[i,j]
            p.imshow(c,cmap='BrBG',vmin=-1,vmax=1,aspect='auto')
            for a,b in np.ndindex(X.shape):
                p.text(b,a,f'{X[a,b]:+.3f}' if abs(X[a,b])>.0005 else '·',color='white' if abs(c[a,b])>.55 else '#102030',fontsize=9,ha='center',va='center')
            p.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(X.shape[1]),
                 xticklabels=['Actual','K','V','Both','Local all','Image','Random | |'],
                 title=h+('    /    old × 18' if not j else '    /    new × 12'))
            p.tick_params(axis='x',labelsize=9)
            for b in [.5,3.5,5.5]:p.axvline(b,color='#333b52',lw=1.3)
    f.suptitle('Contribution to the last head read   /   remove the local match component   ·   colors scaled by column, dots below 0.0005')
    publish('match-receiver',f,dict(records=yy.tolist(),labels=labels,comparisons=LABELS,contrasts=OUTS,
           max_error=float(z['errors'].max()),meta=json.loads(str(z['meta'])),source=sha((DIR/'match-receiver.npz').read_bytes())))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
