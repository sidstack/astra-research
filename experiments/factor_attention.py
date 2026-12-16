"""Factorial tests of an already bound query vs interaction created by a softmax lookup."""
from .transfer_read import *
from .signed_attention import axes,SELECT
from .attention import quant
from .interaction import origin
from pathlib import Path
FOLDER=WORK/'trace/newroles'
C=np.array([-1.,1.,1.,-1.])
SELECTION=np.array([.5,.5,-.5,-.5])
SAVED=np.array([-.5,.5,-.5,.5])
TERMS=['Q supplied','Q additive','KV supplied','KV additive','Joint','Residual']

def without(x):
    """Orthogonally remove the two-bit interaction in row order. No additional normalization."""
    scale=C.reshape((4,)+(1,)*(x.ndim-1))
    return x-scale*(scale*x).mean(0)
def token_scores(q,k):
    z=(q@k.T)*(q.shape[-1]**-.5)
    p=np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)
def grid(q,k,v):
    """q [4,h,d], k [4,n,d], v [4,n,h] projected onto h output read directions."""
    batch,h,d=q.shape
    r=(q.reshape(-1,d)@k.reshape(-1,d).T).reshape(batch,h,batch,-1).transpose(1,0,2,3)*d**-.5
    p=np.exp(r-r.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    return np.einsum('hijn,jnh->hij',p,v)
def increment(q,k,v,truth):
    z=grid(q,k,v)
    x=grid(without(q),k,v)
    y=grid(q,without(k),without(v))
    a=z.mean(2)@C;b=z.mean(1)@C
    approx=np.diagonal(z,axis1=1,axis2=2)@C
    e=x.mean(2)@C;f=y.mean(1)@C
    total=truth.T@C
    arr=np.stack([a-e,e,b-f,f,approx-a-b,total-approx],1)
    assert np.allclose(arr.sum(1),total)
    return arr,z,x,y
def cache_rows():
    records=[]
    for j in ordered():
        t=load('newroles',f'{j}-0')[2]
        records.append(t)
        if len(records)==4:
            yield records
            records=[]
def factor():
    vec=axes()[2]
    all_stats=[];matrices=[];queries=[]
    for i,ts in enumerate(cache_rows()):
        stats=[];raw=[];qs=[]
        for l in range(10):
            q=np.stack([t[32,l].reshape(16,256) for t in ts]).astype('f8')
            k=quant(np.stack([t[30,l].reshape(-1,2,256) for t in ts])).astype('f8')
            v=quant(np.stack([t[31,l].reshape(-1,2,256) for t in ts])).astype('f8')
            y=np.stack([t[33,l].reshape(16,256) for t in ts])
            p=(y*vec[l]).sum(-1)
            terms=[];mat=[]
            for g in range(2):
                s=slice(g*8,g*8+8)
                w=v[:,:,g]@vec[l,s].T
                a,*b=increment(q[:,s],k[:,:,g],w,p[:,s])
                terms.append(a);mat.append(np.stack(b,1))
            stats.append(np.vstack(terms));raw.append(np.vstack(mat))
            qs.append(q)
        all_stats.append(stats);matrices.append(raw);queries.append(qs)
    a=np.array(all_stats)
    check=np.array(read(WORK/'figures/state-transfer.json')['metrics']['heads']['Interaction']['projection'])
    assert np.allclose(check,a.sum(-1),atol=.0001)
    np.savez(FOLDER/'factor.npz',scores=a,matrices=matrices,query=queries)
    for k,heads in SELECT:
        panel=a[:,(k-3)//4][:,heads].mean(1)
        print(k,heads,'scale',round(float(abs(panel).sum(1).mean()),4),'mean',np.round(panel.mean(0),4),'signs',(panel>0).sum(0),'all',(panel.sum(1)>0).sum())
def fixed():
    d=np.load(FOLDER/'factor.npz')
    V=axes()[2,8,3]
    Q=d['query'][:,8,:,3]
    assert Q.shape==(12,4,256)
    # Twelve queries × the four states, then their counterparts stripped of interaction.
    X=np.stack((Q,np.stack([without(x) for x in Q]))).reshape(-1,256)
    tasks=read(P/'binding/rows.json')
    bank=[];Q0=np.zeros((24,2,2,2,256));rng=np.random.default_rng(727191)
    categories=[];counts=[];direct=[]
    for task in tasks:
        _,_,u=load(*origin(task));z=tuple(task[t] for t in ('i','q','s','b'))
        Q0[z]=u[32,8].reshape(16,256)[3]
        K=quant(u[30,8].reshape(-1,2,256))[:,0].astype('f8')
        Y=quant(u[31,8].reshape(-1,2,256))[:,0].astype('f8')@V
        p=token_scores(X,K)
        im=u[5,-1].ravel()
        area=np.zeros((len(K),4))
        area[0,0]=1;area[1:im[0],1]=1;area[im,2]=1;area[im[-1]+1:,3]=1
        assert np.allclose(area.sum(1),1)
        observed=p@(Y[:,None]*area)
        cases=observed.reshape(2,12,4,4)
        diff=np.einsum('plir,i->plr',cases,C)
        categories.append(diff)
        counts.append((p@area).reshape(2,12,4,4)[0])
        scrambles=np.stack([Y]+[rng.permutation(Y) for _ in range(16)],1)
        measures=(p@scrambles).reshape(2,12,4,17)
        bank.append(np.einsum('plis,i->psl',measures,C))
        # Probability-conserving localization. Center on the mean response at each layout.
        a=p.reshape(2,12,4,-1)[0]
        center=(a@Y).mean(1)
        w=np.einsum('ltn,t->ln',a,C)*(Y[None,:]-center[:,None])
        direct.append(np.stack([w@area,np.abs(w)@area],0))
    R=np.stack(bank)
    assert R.shape==(192,2,17,12)
    assert np.allclose(np.stack(categories).sum(-1),R[:,:,0])
    assert np.allclose(np.stack(direct)[:,0].sum(-1),R[:,0,0])
    mean=contrasts(Q0)['Interaction'].mean(0)
    axis=mean/np.linalg.norm(mean)
    qproj=np.einsum('ltd,t,d->l',Q,C,axis)
    np.savez(FOLDER/'fixed.npz',conditions=R,parts=categories,counts=counts,query=qproj,effect=direct)
    M=R.mean(0);D=np.stack(direct)
    print('Q only',np.round(qproj,3),'signed',int((qproj>0).sum()))
    print('Fixed foreign bank',M[:,0].mean(1),'pos',(M[:,0]>0).sum(1),'largest permutation',abs(M[:,1:].mean(-1)).max())
    print('Mass',np.mean(counts,(0,1,2)),'centered signal',D[:,0].mean((0,1)),'unsigned',D[:,1].mean((0,1)))
def draw():
    data=np.load(FOLDER/'factor.npz');a=data['scores']
    b=np.load(FOLDER/'fixed.npz');r=b['conditions'].mean(0);q=b['query']
    f,ax=plt.subplots(2,2,figsize=(15,9),width_ratios=[1.2,1],layout='constrained')
    panel=np.stack([a[:,(k-3)//4][:,heads].mean(1) for k,heads in SELECT])
    scale=np.abs(panel).sum(-1).mean(1)
    mat=panel.mean(1)/scale[:,None]
    M=np.column_stack([mat,mat.sum(-1)])
    p=ax[0,0];p.imshow(M,vmin=-.95,vmax=.95,aspect='auto',cmap='BrBG')
    for i,j in np.ndindex(M.shape):
        p.text(j,i,str(round(100*M[i,j])),ha='center',va='center',color='#0c1521' if abs(M[i,j])<.5 else 'white')
    p.set(xticks=range(7),xticklabels=TERMS+['Net'],yticks=range(8),yticklabels=[str(k)+' / '+','.join(map(str,v)) for k,v in SELECT],
          title='Sources of interaction   ·   % of unsigned scale')
    p.tick_params(axis='x',rotation=24,labelsize=9);p.axvline(5.5,color='black')
    p=ax[0,1];B=panel[-1]
    for j,col in enumerate(['#63d6c1','#ffb971']):
        p.scatter(q[j::2],B[j::2].sum(1),color=col,label=['Stamp','Studio'][j])
        p.scatter(q[j::2],r[0,0,j::2],facecolors='none',edgecolors=col)
    p.axhline(0,color='white',alpha=.4);p.axvline(0,color='white',alpha=.4)
    p.set(title='35 / 3   ·   own bank (filled) vs old banks (open)',xlabel='Q interaction on old Q direction',ylabel='Head interaction on old output direction');p.legend(fontsize=9)
    p=ax[1,0]
    measures=[B.sum(1),B[:,:2].sum(1),B[:,1],r[0,0],r[1,0]]
    for j,v in enumerate(measures):
        for i,col in enumerate(['#63d6c1','#ffb971']):p.scatter(j+np.linspace(-.14,.14,len(v))[i::2],v[i::2],color=col,s=21)
        p.scatter(j,np.mean(v),color='white',marker='_',s=200)
    ctrl=r[0,1:].mean(-1)
    p.scatter(5+np.linspace(-.14,.14,len(ctrl)),ctrl,color='#99acbe',s=15)
    p.set(xticks=range(6),xticklabels=['Observed','Fixed bank','Additive Q','Old banks','Old banks\nadditive Q','Shuffled V\nmeans'],ylabel='Interaction contrast',title='35 / 3   ·   one dot per layout, 16 shuffled means')
    p.axhline(0,color='white',alpha=.6,lw=1.)
    p=ax[1,1];power=b['effect'].mean((0,2));mass=b['counts'].mean((0,1,2))
    for j,(val,c,n) in enumerate([(mass,'#87bcf1','Mass'),(power[1]/power[1].sum(),'#c198e5','Absolute change'),(power[0]/power[1].sum(),'#60d5b5','Signed change')]):
        p.bar(np.arange(4)+(j-1)*.23,val*100,width=.22,color=c,label=n)
    p.set(xticks=range(4),xticklabels=['First token','Other prefix','Image','Suffix'],title='35 / 3   ·   fixed old contexts, centered responses',ylabel='% of mass or absolute change')
    p.axhline(0,color='white',alpha=.5,lw=1);p.legend(fontsize=9)
    f.suptitle('Selection × save status    /    What the query supplies and what attention combines')
    publish('factor-attention',f,dict(terms=TERMS,sites=SELECT,panel=panel.tolist(),fraction=M.tolist(),native=B.sum(1).tolist(),old=r.tolist(),old_query=q.tolist(),mass=mass.tolist(),power=power.tolist(),factor=sha((FOLDER/'factor.npz').read_bytes()),fixed=sha((FOLDER/'fixed.npz').read_bytes())))
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
