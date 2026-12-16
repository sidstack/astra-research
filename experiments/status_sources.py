"""Exact finite attribution of the status transfer loss on measured Q / bank pairs."""
from .status_exchange import *
from .weightpath import masks
from .spatial_emergence import archived
TITLES=['Earlier text','click','done','Choices','Indicator','Save button','Other image','Image end','Turn end','First LF','Turn start','Assistant','Second LF','Open','Last']
def regions(t,i):
    if i<24:
        old,boxes=old_meta()
        choices=old[i]['rect'][:]
        if index()[i]=='wires':choices+=[[60,145+j*78,275,61] for j in range(5)]
        st,save=boxes[i][2:]
    else:
        r=next(r for r in archived() if r['layout']==i-24)
        choices=sum(list(r['geometry'].values()),[])
        st,save=([467,545,433,54],[55,536,284,68]) if ((i-24)//2)%2==0 else ([65,545,468,54],[654,536,247,68])
    token=t[2,-1].ravel()
    im,m=masks(t,choices+[st,save])
    assert im[-1]==len(token)-9 and token[-8:].tolist()==[248054,248046,198,248045,74455,198,248068,248069]
    assert token[[31,64]].tolist()==[4066,2725]
    u=np.zeros((len(TITLES),len(token)))
    u[0,:im[0]]=1;u[0,[31,64]]=0;u[1,31]=u[2,64]=1
    u[3,im]=m[:-2].sum(0);u[4,im]=m[-2];u[5,im]=m[-1];u[6,im]=1-m.sum(0)
    u[-8:,-8:]=np.eye(8)
    assert np.min(u)>=-1.e-8 and np.allclose(u.sum(0),1)
    return u
def moments(Q,K,V):
    # Shape [state, sender, d], [state, bank position,d], [state,source app,position]
    scores=Q@K.transpose(0,2,1)/(Q.shape[-1]**.5)
    s=scores-scores.max(-1,keepdims=True)
    log=s-np.log(np.exp(s).sum(-1,keepdims=True))
    p=np.exp(log)
    z=np.einsum('xqt,xat->xqat',p,V)
    raw=z[0]-z[1]
    diff=log[0]-log[1]
    L=np.divide(p[0]-p[1],diff,out=p.mean(0),where=abs(diff)>1.e-8)
    v=V.mean(0)
    midpoint=(L@v.T)/L.sum(-1,keepdims=True)
    dq=(Q[0]-Q[1])@K.mean(0).T/Q.shape[-1]**.5
    dk=Q.mean(0)@(K[0]-K[1]).T/Q.shape[-1]**.5
    dv=p.mean(0)[:,None,:]*(V[0]-V[1])[None]
    result=[];alt=[]
    for s in (dq,dk):
        result.append((s*L)[:,None,:]*(v[None]-midpoint[...,None]))
        d=(s*L).sum(1,keepdims=True)/L.sum(1,keepdims=True)
        alt.append(((s-d)*L)[:,None,:]*v[None])
    pieces=np.stack(result+[dv],2)
    check=np.stack(alt+[dv],2)
    assert np.allclose(pieces.sum(-1),check.sum(-1),atol=1.e-7)
    assert np.allclose(check.sum(2),raw,atol=2.e-8)
    return np.stack([pieces,check],2)
def extract():
    Z=dict(np.load(WORK/'status-query.npz'));Q=Z['q'];P=Z['phase']
    ref=dict(np.load(WORK/'status-exchange.npz'))
    U=ref['L']/ref['norm'][...,None]
    G=np.empty((36,36,2,2,len(PANEL),2,3,len(TITLES)),dtype='f8')
    errors=[]
    for i,R in enumerate(order()):
        for e in [0,1]:
            d=[load(*r['location'])[2] for r in R[2*e:2*e+2]]
            region=regions(d[0],i)
            assert np.array_equal(region,regions(d[1],i))
            for m,(b,h) in enumerate(PANEL):
                j=BLOCKS.index(b);g=h//8
                keys=[];values=[];q=[]
                for c,a in enumerate(d):
                    _,k,v,_=unpack(a,b//4)
                    keys.append(k[g]);values.append(U[:,j,h]@v[g].T)
                    q.append(rotary(Q[:,2*e+c,j,h],P[i,2*e+c,j,g]))
                atom=moments(np.stack(q),np.stack(keys),np.stack(values))
                u=atom@region.T
                expected=(ref['table'][i,2*e,j,:,:,h,0]-ref['table'][i,2*e+1,j,:,:,h,0])/ref['norm'][:,j,h]
                errors.append(abs(u.sum((-1,-2))-expected[...,None]).max())
                G[i,:,:,e,m]=u
    print('maximum absolute error of projection',max(errors))
    assert max(errors)<1.e-6
    np.savez(WORK/'status-sources.npz',G=G,errors=np.array(errors))
def summary():
    D=np.load(WORK/'status-sources.npz')
    G=D['G']
    I=index()
    result=[]
    for g,src in enumerate(APPINDEX[:2]):
        cells=partition(G[:,:,g],np.flatnonzero(I==APPINDEX[1-g]),np.arange(24,36))
        result.append(cells)
    Y=np.stack(result)
    # [fold,old,new,old-new-Q-KV-int-etc,choice,site,method,path,region]
    avg=Y.mean((0,1,2))
    out=dict(labels=TITLES,heads=PANEL,terms=['old','new','Q','KV','interaction','foreign query','foreign bank'],
             methods=['central value','centered score'],sources=['Q','K','V'],max=float(max(D['errors'])),aggregate=avg.tolist(),
             by_fold=Y.mean((1,2)).tolist(),by_new=Y.mean((0,1)).tolist())
    (WORK/'status-sources.json').write_text(json.dumps(out,allow_nan=False))
    for j,site in enumerate(PANEL):
        print(site)
        for u in [3,2]:
            vals=avg[u,0,j,0]
            r=vals.sum(0);alt=avg[u,0,j,1].sum(0)
            print(['query','bank'][u-2],'QKV',vals.sum(1).round(3),'location',[(TITLES[i],round(float(r[i]),3),round(float(alt[i]),3)) for i in np.argsort(-abs(r))[:3]])
def graph():
    T=read(WORK/'status-sources.json')
    d=np.array(T['aggregate']);u=np.array(T['by_fold'])
    f,A=plt.subplots(2,2,figsize=(15,8.3),layout='constrained',width_ratios=[1,1.85])
    for j,ix in enumerate([3,2]):
        name=['Bank','Query'][j]
        y=np.arange(6)
        a=A[j,0]
        b=d[ix,0,:,0].sum(-1)
        x=u[:,ix,0,:,0].sum((-1,-2))
        for i,measure in enumerate(['Q','K','V']):
            a.barh(y+.24*(i-1),b[:,i],height=.235,color=C[i],label=measure)
        a.scatter(x.ravel(),np.tile(y,2),color='white',marker='|',s=52,label='Total per fold')
        a.axvline(0,c='white',alpha=.5)
        a.set(yticks=y,yticklabels=[f'{b} / {h}' for b,h in PANEL],ylim=(5.6,-.55),xlabel='New minus old · source-app units',title=name+' change  /  by operand within status pair')
        a.legend(fontsize=8,loc='lower left' if not j else 'upper left',ncol=2)
        a=A[j,1]
        v=d[ix,0].sum(-2)
        z=v[:,0]
        im=a.imshow(z,cmap='BrBG',vmin=-.45,vmax=.45,aspect='auto')
        for (i,k),val in np.ndenumerate(z):
            if abs(val)>=.032:
                a.text(k,i,('%+.2f'%val).replace('0.','.')+('*' if abs(val-v[i,1,k])>.04 else ''),ha='center',va='center',
                    color='white' if abs(val)>.28 else '#102033',fontsize=8.2)
        a.set(yticks=y,yticklabels=[f'{b} / {h}' for b,h in PANEL],xticks=range(len(TITLES)),xticklabels=TITLES,title=name+' change  /  by position read')
        a.tick_params(axis='x',labelrotation=47,labelsize=8.4)
        for k in [2.5,6.5]:a.axvline(k,c='#122333',alpha=.5)
    f.suptitle('Inside one attention step   /   source of the change in the saved response at the correct selection',fontsize=15)
    f.text(.5,-.014,'Q, K and V terms are differences of finite contributions inside each bank. Stars mark shifts over .04 under alternate centering. LF indicates a line break. Position is where the head reads.',ha='center',fontsize=9.5)
    publish('status-sources',f,T)
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
