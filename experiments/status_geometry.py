"""Read the four actual states in dual coordinates. Development observations only."""
from .wording import *
import itertools
FACTORS=['Center','Stored','Match','Product']
K=['clean','pending','wrong','both']
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype='f8')
TASKS=['shelf','wires','stamp','studio','reversed']
TICKS=[5,27,49,63,71,73,77,78,79,80]
def panel(D,X,key):
    name=key if key!='reversed' else 'studio'
    old=key in TASKS[:2]
    entries=[(i,t) for i,t in enumerate(D) if t['app']==name and t['group']!='review']
    groups=[0,1] if old else [int(key=='reversed')]
    ids=sorted({r['layout'] for _,r in entries})
    convert={(t['layout'],t['goal'],t['cond']):i for i,t in entries}
    a=np.array([[[convert[i,g,c] for c in K] for i in ids] for g in groups])
    Z=X[a].mean(0,dtype='f8')
    U=np.einsum('ck,nchd->nkhd',H/4,Z)
    assert np.allclose(U.sum(1),Z[:,0])
    return ids,U
def inverse(L):
    # [h, 3, d], preserve magnitude as well as angle.
    sv=np.linalg.svd(L,compute_uv=False)
    valid=sv[:,-1]>1.e-8
    assert valid[1:].all() and not valid[0]
    T=L.transpose(0,2,1)
    dual=np.zeros_like(L)
    dual[valid]=np.linalg.solve(L[valid]@T[valid],L[valid])
    assert np.max(abs(dual[valid]@T[valid]-np.eye(3)))<1.e-6
    return dual,sv
def measure(Y,L,B):
    # Y layout x source factor (includes center) x read x dimension.
    W=L[1:].transpose(1,0,2)
    dual,sv=inverse(W)
    state=B['P'][:,0].copy()
    state[~B['ok']]=0.
    R=np.stack((state,np.broadcast_to(rows()[4],state.shape)),1)
    # Absolute readouts and change from the four old means.
    absolute=np.einsum('nkhd,hqd->nkhq',Y,R,optimize=True)
    center=B['offset'][:,0].copy()
    center[~B['ok']]=0.
    absolute[:,0,:,0]-=center
    old=np.einsum('khd,hqd->khq',L,R,optimize=True)
    old[0,:,0]-=center
    decay=absolute-old[None]
    # Expansion of the shifted center (not the absolute prompt carrier), then actual factors.
    X=Y.copy()
    X[:,0]-=L[0]
    coords=np.einsum('nkhd,hjd->nkhj',X,dual,optimize=True)
    resid=X-np.einsum('nkhj,hjd->nkhd',coords,W,optimize=True)
    assert np.max(abs(np.einsum('nkhd,hjd->nkhj',resid,dual,optimize=True)))<1.e-6
    projected=np.einsum('hjd,hqd->hjq',W,R)
    blocks=coords[...,None]*projected[None,None]
    tail=np.einsum('nkhd,hqd->nkhq',resid,R)
    difference=np.concatenate((blocks,tail[...,None,:]),axis=3)
    difference[:,1:,1:,:3,:]-=projected[None,None,1:]*np.eye(3)[None,:,None,:,None]
    assert np.allclose(decay[:, :,1:],difference.sum(3)[:,:,1:],atol=1.e-6)
    sizes=norm(X,axis=-1)
    rel=norm(resid,axis=-1)/np.maximum(sizes,1.e-8)
    v=norm(W,axis=-1)
    A=W/np.maximum(v[...,None],1.e-8)
    cos=(X[:,1:]*A.transpose(1,0,2)[None]).sum(-1)/np.maximum(sizes[:,1:],1.e-8)
    ph=np.einsum('hkd,hjd->hkj',A,A)
    return dict(coords=coords,absolute=absolute,reference=old,decay=decay,projection=difference,residual=rel,align=cos,similarity=ph,singular=sv,scale=v)
def execute():
    D,X=data();F=fits(D,X)
    P={key:panel(D,X,key) for key in TASKS}
    avg=[P[k][1].mean(0) for k in TASKS[:2]]
    buf={};idx={}
    for j,key in enumerate(TASKS):
        ids,Y=P[key]
        ref=avg[1-j] if j<2 else np.mean(avg,0)
        b=F['studio' if key=='reversed' else key]
        report=measure(Y,ref,b)
        idx[key]=ids
        buf.update({key+'-'+k:v for k,v in report.items()})
    np.savez(WORK/'factor-grid.npz',**buf)
    (WORK/'factor-order.json').write_text(json.dumps(idx))
def values(name):
    idx=read(WORK/'factor-order.json')
    names=['stamp','studio'] if name=='new' else [name]
    out={}
    with np.load(WORK/'factor-grid.npz') as z:
        for k in [t.split('-',1)[1] for t in z.files if t.startswith(names[0]+'-')]:
            A=[z[n+'-'+k] for n in names]
            if k in ('reference','similarity','singular','scale'):
                assert all(np.array_equal(A[0],a) for a in A)
                out[k]=A[0]
            else:out[k]=np.concatenate(A)
    return sum([idx[n] for n in names],[]),out
def captions():
    ids,d=values('new')
    V=d['absolute'][:,:,-1,:]
    bycell=H@V
    Y=np.concatenate([bycell[:,0],bycell[:,1],bycell[:,0]-bycell[:,1],4*V[:,3]],1)
    # Per side and app one Saved in three. Contrast Saved vs the other two titles.
    groups={}
    for j,i in enumerate(ids):groups.setdefault((i%2,(i//2)%2),[]).append(j)
    assert list(map(len,groups.values()))==[3]*4
    assert all(len({(ids[j]//2)%3 for j in g})==3 for g in groups.values())
    W=np.array([np.where(np.isin(np.arange(12),s),.25,-.125) for s in itertools.product(*groups.values())])
    saved=np.array([i//2%3==1 for i in ids])
    true=np.where(saved,.25,-.125)
    col=np.flatnonzero((W==true).all(1)).item()
    T=W@Y
    null=abs(T)/np.maximum((T*T).mean(0)**.5,1.e-12)
    a=null[col]
    p=(null>=a-1.e-9).mean(0)
    pm=(null.max(1)[:,None]>=a[None]-1.e-9).mean(0)
    return dict(labels=['clean','pending','clean − pending','interaction'],ids=ids,per_case=Y.tolist(),caption=[(i//2)%3 for i in ids],
            effect=T[col].tolist(),raw=p.tolist(),adjusted=pm.tolist(),
            means=[Y[[i//2%3==v for i in ids]].mean(0).tolist() for v in range(3)])
def report():
    out={}
    for key in TASKS+['new']:
        ids,d=values(key)
        M=d['coords'].mean(0);S=d['singular'];C=d['decay'].mean(0)
        P=d['projection'].mean(0);q=d['absolute'].mean(0)
        out[key]=dict(ids=ids,chart=M.tolist(),angles=d['similarity'].tolist(),align=d['align'].mean(0).tolist(),
            diagonal_good=(np.diagonal(d['coords'][:,1:],axis1=1,axis2=3)>0).sum(0).tolist(),
            conditioning=(S[:,0]/np.maximum(S[:,-1],1.e-9)).tolist(),scale=d['scale'].tolist(),old=d['reference'].tolist(),
            score=q.tolist(),change=C.tolist(),parts=P.tolist(),residual=d['residual'].mean(0).tolist())
        print(key,'delta clean',C[:,-1].sum(0).round(3),'by factor',C[:,-1].round(3).tolist())
        if key in ['new','reversed']:
            print('coords',M[:,-1].round(2).tolist(),'median unseen norm',np.median(d['residual'][:,:,-1],0).round(3))
        if key=='new':
            for h in TICKS:
                print(h,'κ %.2f'%(S[h,0]/S[h,-1]),'own',np.diag(M[1:,h]).round(2),'state',C[:,h,0].round(2),'logit',C[:,h,1].round(2))
            print('space vs remainder',P[:,-1].sum(0).round(2).tolist())
    cp=captions()
    print('within-stratum saved word',np.round(cp['effect'],3),'adj',np.round(cp['adjusted'],3))
    (WORK/'factor-summary.json').write_text(json.dumps(dict(groups=out,caption=cp),allow_nan=False))
def plot():
    t=read(WORK/'factor-summary.json')
    groups=t['groups'];z=groups['new']
    f,A=plt.subplots(2,3,figsize=(15.3,8.55),layout='constrained')
    for j,key in enumerate(['shelf','wires','new']):
        a=A[0,j]
        b=groups[key];m=np.array(b['chart'])[1:,-1]
        a.imshow(m,vmin=-.85,vmax=.85,cmap='BrBG',aspect='auto')
        for (k,l),v in np.ndenumerate(m):
            a.text(l,k,f'{v:+.2f}',color='white' if abs(v)>.51 else '#111927',va='center',ha='center',fontsize=15)
        a.set(xticks=range(3),xticklabels=FACTORS[1:],yticks=range(3),yticklabels=FACTORS[1:] if j==0 else [],
              xlabel='Source coordinate  ·  matched scale = 1',title=['Wires → Shelf','Shelf → Wires','Both → New'][j]+f'   ·   κ {b["conditioning"][-1]:.1f}')
        if j==0:a.set_ylabel('Target contrast')
    a=A[1,0];M=np.array(z['chart'])[1:];b=np.diagonal(M,axis1=0,axis2=2)
    for k in range(3):
        a.plot(np.arange(1,81),b[1:,k],color=C[k],lw=1.8,label=FACTORS[k+1])
    a.axhline(0,c='white',alpha=.41);a.axhline(1,c='white',alpha=.41)
    a.set(xlabel='Final position read  ·  h',title='New contrasts on their own old axes',ylabel='Unit diagonal on source layouts',xlim=(1,81))
    a.legend(loc='lower right',fontsize=8)
    for j,k in enumerate(['stamp','studio','reversed']):
        for i in range(2):
            a=A[1,i+1]
            b=np.array(groups[k]['change'])[:,-1,i]
            a.bar(np.arange(4)+.25*(j-1),b,width=.247,color=C[j],label=k.title())
    for i in range(2):
        a=A[1,i+1]
        a.axhline(0,c='white',alpha=.57)
        a.set(xticks=range(4),xticklabels=FACTORS,title=['Clean  ·  change in state score','Clean  ·  change in done − click'][i],
              ylabel=['State units','Final logits'][i])
        a.legend(loc='lower left',fontsize=8.3)
    f.suptitle('Where correct saved states lose ground   /   four-state comparison · both goals in old apps · 6 layouts per new app',fontsize=15)
    f.text(.5,-.012,'Rows are measured target differences. Columns resolve the three nonorthogonal source directions. The bottom bars sum to the change from the old clean mean. Reversed repeats Studio.',ha='center',fontsize=9.6)
    publish('factor-transfer',f,t)
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
