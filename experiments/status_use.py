"""Actual pixel support and live downstream use of the earlier measured status response."""
from .status_sources import *
from .command_route import phi
from .intervene import tobf,sha
KINDS=['self','goal','chosen','both','random','all23','relation','all31']
INTERVENTIONS=['23 / 0,4','23 / 8,14','Joint','Interaction','All 23','31 / 5,6','All 31']
OUTCOMES=['State after 23','State after 31','State at h78','Final state','Wording','39 / 3 ratio','Identity','Lowercase','done − click']
def rectangles(i,t):
    if i<24:
        paths=[WORK/f'repair/binding/{i}-0{b}.png' for b in [1,0]]
    else:
        s=[v['sha'] for v in archived() if v['layout']==i-24 and not v['wrong']]
        paths=[WORK/'scenes/status'/(h+'.png') for h in s]
        assert len(paths)==2
    a,b=[np.array(Image.open(p).convert('RGB')) for p in paths]
    m=np.any(a!=b,axis=2)
    core=m.reshape(20,32,30,32).any((1,3))
    w=np.pad(core,1)
    ring=np.lib.stride_tricks.sliding_window_view(w,(3,3)).any((-2,-1))&~core
    im=t[5,-1].ravel()
    U=np.zeros((5,t[2,-1].size))
    U[0,im]=core.ravel()
    U[1,im]=ring.ravel()
    U[2,im]=(~(core|ring)).ravel()
    U[3,:im[0]]=1
    U[4,im[-1]+1:]=1
    assert np.all(U.sum(0)==1) and U[0].sum()>0 and U[1].sum()>0
    old=regions(t,i)
    return U,dict(core=int(core.sum()),ring=int(ring.sum()),area=int(m.sum()),status=float(old[4]@U[0]),buttons=float((old[3]+old[5])@U[0]))
def boundary():
    Z=dict(np.load(WORK/'status-query.npz'));Q=Z['q'];P=Z['phase']
    ref=dict(np.load(WORK/'status-exchange.npz'))
    U=ref['L']/ref['norm'][...,None]
    G=np.empty((36,36,2,len(PANEL),2,3,5),dtype='f8')
    errors=[];coverage=[]
    for i,R in enumerate(order()):
        d=[load(*r['location'])[2] for r in R[:2]]
        region,meta=rectangles(i,d[0]);coverage.append(meta)
        for m,(b,h) in enumerate(PANEL):
            j=BLOCKS.index(b);g=h//8
            keys=[];values=[];q=[]
            for c,a in enumerate(d):
                _,k,v,_=unpack(a,b//4)
                keys.append(k[g]);values.append(U[:,j,h]@v[g].T)
                q.append(rotary(Q[:,c,j,h],P[i,c,j,g]))
            atom=moments(np.stack(q),np.stack(keys),np.stack(values))
            z=atom@region.T
            expected=(ref['table'][i,0,j,:,:,h,0]-ref['table'][i,1,j,:,:,h,0])/ref['norm'][:,j,h]
            errors.append(abs(z.sum((-1,-2))-expected[...,None]).max())
            G[i,:,:,m]=z
    assert max(errors)<1.e-7
    Y=np.stack([partition(G[:,:,g],np.flatnonzero(index()==APPINDEX[1-g]),np.arange(24,36)) for g in [0,1]])
    M=Y.mean((0,1,2))
    for j,site in enumerate(PANEL):
        print(site,'bank',np.round(M[3,j].sum(1)[:,:3],3).tolist(),'native',np.round(M[:2,j,0].sum(1)[:,:3],3).tolist())
    orig=np.array(read(WORK/'status-sources.json')['aggregate'])
    assert np.allclose(M.sum(-1),orig[:,0].sum(-1),atol=1.e-7)
    assert np.allclose(M[...,:3].sum(-1),orig[:,0,...,3:7].sum(-1),atol=1.e-7)
    (WORK/'status-contour.json').write_text(json.dumps(dict(coverage=coverage,cells=['Changed','Ring','Rest','Text','Suffix'],aggregate=M.tolist(),fold=Y.mean((1,2)).tolist(),
       by_new=Y.mean((0,1)).tolist(),max=float(max(errors))),allow_nan=False))
def causal():
    D,X=data();F=fits(D,X);del X
    @lru_cache(None)
    def src(i,k):return load('deskprobe',f'{i}-{k}')
    out=[]
    for p in read(WORK/'plans/headtest/plan.json'):
        a=p['app'];i=p['case'];k=p['condition'];j=p['donor']
        t,x,d=src(i,k);q,y,m=src(i,j);u,z,w0=load('headtest',p['tag'])
        assert t['request']==u['request']
        l=p['params'][1]
        assert sha(tobf(w0[33,l]))==p['sha']==u['donor']
        before=l*8+7
        assert np.array_equal(x[:before],z[:before])
        assert np.array_equal(d[2,-1],m[2,-1])
        V=F[a]['P'].copy();V[~F[a]['ok']]=0
        sign=1 if j=='clean' else -1
        oldq,oldk,_,_=unpack(d,9)
        def changes(z,attn):
            delta=sign*(z.astype('f8')-x)
            state=np.einsum('hd,hpd->hp',delta,V)
            terminal=delta[-1]@rows().T
            later=attn[32,9].reshape(16,256).astype('f8')
            ratio=sign*phi(later-oldq,oldk)[3]
            vector=[*state[[47,63,78,80],0],state[80,1],ratio,terminal[0],terminal[1],terminal[4]]
            return np.array(vector),state[:,0]
        effect,curve=changes(z,w0)
        total,goal=changes(y,m)
        if p['kind']=='self':assert not curve.any() and not effect.any()
        out.append(dict(case=i,app=a,condition=p['pair'],sign=sign,kind=p['kind'],norm=p['move_norm'],effect=effect.tolist(),
                  full=total.tolist(),curve=curve.tolist(),target=goal.tolist()))
    (WORK/'status-live.json').write_text(json.dumps(out,allow_nan=False))
def family(V):
    # Last index is layout. One common sign applied per layout across both factors and all sites.
    d=V.reshape(-1,V.shape[-1])
    s=1-2*((np.arange(1<<V.shape[-1])[:,None]>>np.arange(V.shape[-1]))&1)
    scale=norm(d,axis=1)
    x=abs(s@(d/np.maximum(1.e-12,scale[:,None])).T)
    p=(x>=x[:1]-1.e-10).mean(0)
    f=(x.max(axis=1,keepdims=True)>=x[:1]-1.e-10).mean(0)
    return p.reshape(V.shape[:-1]),f.reshape(V.shape[:-1])
def report():
    R=read(WORK/'status-live.json')
    I=sorted(set(v['case'] for v in R))
    lookup={(r['kind'],r['condition'],r['case'],r['sign']):r for r in R}
    assert len(lookup)==len(R)==384
    def grid(name):return np.array([[[[lookup[k,t,i,j][name] for j in [1,-1]] for i in I] for t in S[1:]] for k in KINDS])
    def contrasts(x):
        return np.stack([x[1]-x[4],x[2]-x[4],x[3]-x[4],x[3]-x[1]-x[2],x[5],x[6],x[7]])
    Z=grid('effect')
    c=contrasts(Z).mean(3).transpose(0,1,3,2)
    p,q=family(c)
    print('reference size',np.prod(c.shape[:-1]),'minimum adj',np.min(q))
    for f,pair in enumerate(S[1:]):
        print(pair,'full',np.mean(grid('full')[0,f],(0,1)).round(3))
        for k in [1,2,3,4,5,6,7]:
            print(KINDS[k],round(float(grid('norm')[k,f].mean()),3),Z[k,f].mean((0,1)).round(3))
        print('adj selected',q[1,f].round(3))
    out=dict(cases=I,kinds=KINDS,labels=OUTCOMES,contrasts=INTERVENTIONS,scores=Z.tolist(),curve=grid('curve').tolist(),
          full=grid('full')[0].tolist(),target=grid('target')[0].tolist(),norm=grid('norm').tolist(),
          effect=c.tolist(),raw=p.tolist(),adjusted=q.tolist())
    (WORK/'status-live-summary.json').write_text(json.dumps(out,allow_nan=False))
def figures():
    R=read(WORK/'status-live-summary.json');P=read(WORK/'status-contour.json')
    y=np.arange(6)
    v=np.array(P['aggregate'])
    f,A=plt.subplots(2,3,figsize=(15.4,8.65),layout='constrained')
    W=np.array(R['curve']);D=np.array(R['scores'])
    full=np.array(R['full'])
    assert abs(full[:,:,:,5].mean()-2.846)<.002
    assert np.all(full.mean(2)[:,:,5]>0)
    for j in [0,1]:
        a=A[j,0]
        if j==0:
            x=v[3,:].sum(-2)
            for h,k in enumerate(P['cells'][:3]):
                a.barh(y+.24*(h-1),x[:,0,h],height=.225,color=C[h],label=k)
                a.scatter(x[:,1,h],y+.24*(h-1),color='white',s=40,marker='|',zorder=3)
            a.set(yticks=y,yticklabels=[f'{b} / {h}' for b,h in PANEL],title='Lost bank response · matching choice',
                 xlabel='Source units   ·   white marks alternate centering',ylim=(5.5,-.5))
            a.axvline(0,c='white',alpha=.54);a.legend(loc='lower left',fontsize=8.7)
        else:
            a.plot([-.4,1.7],[-.4,1.7],lw=1,color='white',alpha=.52,ls='--')
            for n,tag in enumerate(['Pending','Wrong saved']):
                m=D[7,n,:,:,8].mean(1);p=D[6,n,:,:,8].mean(1)
                a.scatter(m,p,color=C[n],s=31,alpha=.87,label=tag)
            a.set(title='Individual layout  ·  two directions averaged',xlabel='All at 31   ·   Δ done − click',ylabel='31 / 5,6   ·   Δ done − click')
            a.legend(loc='lower right',fontsize=8)
        name=['Pending','Wrong saved'][j]
        a=A[j,1]
        for c,h in enumerate([2,5,6,7]):
            x=W[h,j].mean((0,1))
            a.plot(np.arange(45,81),x[45:],color=C[c],label=['23 / 8,14','All 23','31 / 5,6','All 31'][c])
        a.axhline(0,c='white',alpha=.33);a.legend(loc='upper right',fontsize=8.4,ncol=2)
        a.set(title=name+'  ·  actual downstream state',xlabel='Read after update  ·  h',ylabel='State score change')
        a=A[j,2]
        for h,ix in enumerate([5,6,8]):
            x=D[1:,j,:,:,ix]
            vmean=x.mean((1,2))
            r=np.arange(7)+.24*(h-1)
            a.barh(r,vmean,color=C[h],height=.22,label=['Ratio','Identity','done − click'][h])
            a.scatter(x.mean(1).ravel(),np.repeat(r,2),marker='|',s=35,zorder=4,c='white')
        a.set(title=name+'  ·  decision readout',xlabel='Natural log units  ·  white marks swap direction',yticks=range(7),
              yticklabels=['23 / 0,4','23 / 8,14','Joint','Random','All 23','31 / 5,6','All 31'],ylim=(6.5,-.5))
        a.axvline(0,c='white',alpha=.52)
        if j==1:a.legend(loc='upper right',fontsize=8)
    f.suptitle('A large change near the save indicator can fade before action    /    spatial accounting and live interventions',fontsize=15)
    f.text(.5,-.014,'Upper left uses all 36 layouts. Other panels use the 12 original layouts with live head swaps. Ratio is the conditional 39 / 3 response at original word keys. Ring extends one merged cell.',ha='center',fontsize=9.5)
    publish('status-use',f,dict(coverage=P,interventions=R))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
