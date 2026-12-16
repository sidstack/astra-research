"""Independent directions for the jointly exchanged comparison heads and earlier input-key trials."""
from .status_use import *
from .interaction import origin
from .command_route import phi
SITES=[5,6]
def op(d):return d[33,7].reshape(16,256)[SITES].astype('f8')
def axis():
    z=np.load(WORK/'trace/binding/cube.npz')
    assert np.array_equal(index()[:24],z['apps'])
    A=z['Z'][:,:,:,:,7].astype('f8')[...,SITES,:]
    x=((A[:,0,0,1]-A[:,0,1,1])+(A[:,1,1,1]-A[:,1,0,1]))*.5
    V=np.stack([x[z['apps']==k].mean(0) for k in APPINDEX[:2]])
    v=V/(V*V).sum((1,2),keepdims=True)
    assert np.allclose((v*V).sum((1,2)),1)
    return v,A
def paths(i,c,d,L):
    # Receives match first, mismatch second. The task is held fixed.
    a=unpack(c,7);b=unpack(d,7)
    u=regions(c,i)
    assert np.array_equal(c[2,-1],d[2,-1]) and np.array_equal(u,regions(d,i))
    result=[]
    for j,h in enumerate(SITES):
        q,k,v=[np.stack(t) for t in zip(a[:3],b[:3])]
        z=moments(q[:,h,None],k[:,0],L[:,j][None]@v[:,0].transpose(0,2,1))@u.T
        result.append(z[0])
    B=np.stack(result,1)
    exact=np.einsum('ahd,hd->ah',L,op(c)-op(d))
    return B,exact
def pair():
    v,A=axis();cases=read(WORK/'repair/binding/rows.json')
    U={(t['i'],t['q'],t['s'],t['b']):t for t in cases}
    new=order()[24:]
    outputs=[]
    for i in range(36):
        for q in ([0,1] if i<24 else [0]):
            for s in [1,0]:
                if i<24:
                    l,r=[load(*origin(U[i,q,j,s]))[2] for j in [q,1-q]]
                    assert np.array_equal(op(l),A[i,q,q,s])
                    assert np.array_equal(op(r),A[i,q,1-q,s])
                else:
                    l,r=[load(*new[i-24][j]['location'])[2] for j in [1-s,3-s]]
                b,x=paths(i,l,r,v)
                for g in ([int(index()[i]=='shelf')] if i<24 else [0,1]):
                    if i<24:
                        goal=(v[g]*(A[i,q,q,s]-A[i,1-q,q,s])).sum(-1)
                        assert APPINDEX[g]!=index()[i]
                    else:goal=None
                    out=dict(layout=i,app=str(index()[i]),goal=q,saved=s,source=APPINDEX[g],response=x[g].tolist(),
                             at_fixed_screen=None if goal is None else goal.tolist(),terms=b[g].tolist())
                    outputs.append(out)
    (WORK/'match-heads.json').write_text(json.dumps(outputs))
def keys():
    V,A=axis()
    table=read(WORK/'plans/keyswitch/plan.json')
    cases={r['name']:r for r in read(WORK/'repair/binding/rows.json')}
    out=[]
    @lru_cache(2)
    def lookup(name):return load(*origin(cases[name]))
    for t in table:
        i=t['i'];app=index()[i]
        g=int(app=='shelf');v=V[g]
        assert APPINDEX[g]!=app
        a,x,c=lookup(t['name']);b,y,d=lookup(t['donor'])
        e,z,m=load('keyswitch',t['tag'])
        l=t['layer'];r=c[5,-1].ravel()
        assert e['request']==a['request'] and e['donor']==t['sha']==sha(tobf(m[30,l][r]))
        assert a['version']==b['version'] and (c[2,-1]!=d[2,-1]).sum()==1
        assert np.array_equal(m[32,l],c[32,l]) and np.array_equal(m[31,l],c[31,l])
        assert np.array_equal(x[:8*l+7],z[:8*l+7])
        sign=2*t['q']-1
        def effects(y,d):
            sq=(v*(op(d)-op(c))).sum(-1)
            D=(y[-1].astype('f8')-x[-1])@rows().T
            q0,K0,_,_=unpack(c,9)
            q=d[32,9].reshape(16,256).astype('f8')
            ratio=phi(q-q0,K0)[3]
            return sign*np.r_[sq,sq.sum(),ratio,D[[0,1,4]]]
        full=effects(y,d);obs=effects(z,m)
        if t['kind']=='self':assert not obs.any()
        out.append(dict(layout=i,app=str(app),sign=sign,tag=str(l*4+3)+'-'+t['kind'],size=t['perturbation'],whole=full.tolist(),change=obs.tolist()))
    (WORK/'match-keys.json').write_text(json.dumps(out))
def downstream():
    lookup=read(WORK/'plans/headtest/plan.json')
    D,X=data();F=fits(D,X);del X
    out=[]
    @lru_cache(4)
    def base(i,k):return load('deskprobe',f'{i}-{k}')
    for t in lookup:
        if t['kind'] not in ['all31','relation']:continue
        i=t['case'];k=t['condition'];j=t['donor']
        a,x,d=base(i,k);b,y,v=base(i,j)
        u,z,w0=load('headtest',t['tag'])
        assert np.array_equal(x[:63],z[:63]) and a['request']==u['request']
        assert np.array_equal(op(w0),op(v))
        h=(1 if j=='clean' else -1)
        def vector(z):
            delta=h*(z[63:].astype('f8')-x[63:])
            t0=F[t['app']]['P'][63:,0]
            state=np.einsum('hd,hd->h',t0,delta)
            return np.column_stack([state,delta@rows()[[0,1,4]].T])
        out.append(dict(layout=i,app=t['app'],kind=t['kind'],pair=t['pair'],sign=h,change=vector(z).tolist(),full=vector(y).tolist()))
    (WORK/'match-downstream.json').write_text(json.dumps(out))
def summarize_all():
    H=read(WORK/'match-heads.json')
    head=[]
    for group in ['shelf','wires','stamp','studio']:
        for b in [1,0]:
            ids=sorted(set(t['layout'] for t in H if t['app']==group))
            ls=[[t for t in H if t['layout']==i and t['saved']==b] for i in ids]
            def stack(key):return np.stack([[t[key] for t in r] for r in ls])
            r=stack('response').sum(-1)
            p=stack('terms').sum(2)
            e=r[...,None]-p.sum((-2,-1))
            c=r.mean(1)
            g=stack('at_fixed_screen').sum(-1) if group in APPINDEX[:2] else None
            if g is not None:assert np.allclose(c,g.mean(1))
            q=p.mean((0,1))
            head.append(dict(app=group,saved=b,layouts=ids,change=r.tolist(),goal=g.tolist() if g is not None else None,
                       pieces=q.tolist(),residual=e.mean((0,1)).tolist()))
            z=q[0].sum(0)
            print(group,b,'vector %.3f'%c.mean(),'positive',int((c>0).sum()),'both',int((r>0).all(1).sum()),
                  'both goals',int((g>0).all(1).sum()) if g is not None else '-','QKV',q[0].sum(1).round(2),
                  'choices/status/other/suffix',np.r_[z[3],z[4],z[6],z[7:].sum()].round(2),'err',e.mean().round(4))
    R=read(WORK/'match-keys.json')
    ids=sorted(set(t['layout'] for t in R))
    index0={(t['layout'],t['sign'],t['tag']):t for t in R}
    tags=['15-self']+[str(b)+'-'+t for b in [15,23] for t in ['whole','target','random']]
    def collect(k):
        return np.array([[[index0[i,j,t][k] for j in [1,-1]] for i in ids] for t in tags])
    Y=collect('change');ref=collect('whole')[0]
    effect=Y.mean(2)
    signs=np.stack([effect[i]-effect[i+1] for i in [2,5]]+[effect[i] for i in [1,4]])
    p,q=family(signs.transpose(0,2,1))
    print('full',ref.mean((0,1)).round(3))
    for t,y,v in zip(tags,Y,collect('size')):
        print(t,y.mean((0,1)).round(3),'positive',sum(y.mean(1)[:,2]>0),'mean size',round(v.mean(),3))
    print('target vs random and whole vs zero, max refs',q[:,2].round(3))
    g=read(WORK/'match-downstream.json')
    M={}
    for k in ['relation','all31']:
        for c in S[1:]:
            x=np.mean([t['change'] for t in g if t['kind']==k and t['pair']==c],0)
            M[k+'-'+c]=x.tolist()
            print(k,c,'h63,78,79,80',x[[0,15,16,17]][:,[0,1,3]].round(3).tolist())
    out=dict(heads=head,labels=['31/5','31/6','Both','B39 ratio','Identity','Case','Gap'],ids=ids,tags=tags,Y=Y.tolist(),full=ref.tolist(),
                raw=p.tolist(),adjusted=q.tolist(),norm=collect('size').tolist(),downstream=M)
    (WORK/'match-causal.json').write_text(json.dumps(out,allow_nan=False))
def plot():
    d=read(WORK/'match-causal.json')
    f,A=plt.subplots(2,3,figsize=(15.7,8.75),layout='constrained')
    ax=A[0,0]
    for j,r in enumerate(d['heads']):
        x=j//2+(j%2-.5)*.34
        v=np.array(r['change'])
        ax.bar(x,v.mean(),width=.335,color=C[j%2],label=['Saved','Pending'][j] if j<2 else None)
        ax.scatter(x+np.linspace(-.10,.10,len(v)),v.mean(1),s=6,color='white',alpha=.86)
    ax.legend(fontsize=8);ax.set(xticks=range(4),xticklabels=[s.title() for s in APPINDEX],title='Match minus mismatch   ·   31 / 5,6',ylabel='Projection in source units')
    for k in [1,2]:
        a=A[0,k]
        Z=np.array([r['pieces'][0] for r in d['heads'] if r['saved']])
        if k==1:
            g=Z.sum(-1);lab=['Query','Key','Value']
        else:
            u=Z.sum(1);g=np.stack([u[:,3],u[:,[4,5,6]].sum(1),u[:,7:].sum(1),u[:,:3].sum(1)],1)
            lab=['Choices','Other image','Suffix','Text']
        t=np.arange(len(g));pos=neg=np.zeros(len(g))
        for j,w0 in enumerate(g.T):
            a.bar(t,w0,bottom=np.where(w0>0,pos,neg),color=C[j],label=lab[j],width=.7)
            pos=pos+np.maximum(w0,0);neg=neg+np.minimum(w0,0)
        a.set(xticks=t,xticklabels=[s.title() for s in APPINDEX],title=['Saved match  ·  operand','Saved match  ·  location'][k-1])
        a.legend(fontsize=8,loc='upper right',ncol=2);a.set_ylim(-.065,1.33)
    Y=np.array(d['Y']);full=np.array(d['full'])
    for j,h in enumerate([2,6]):
        a=A[1,j]
        for k,color in enumerate(C[:3]):
            i=[k+1,k+4]
            move=Y[i,...,h].mean(2)/full[...,h].mean()
            x=np.arange(2)+(k-1)*.25
            a.bar(x,move.mean(1)*100,width=.24,color=color,label=['Whole','Target','Random'][k])
            a.scatter(np.broadcast_to(x[:,None],move.shape).ravel()+np.tile(np.linspace(-.085,.085,move.shape[1]),2),move.ravel()*100,s=7,color='white',alpha=.64)
        a.set(xticks=[0,1],xticklabels=['B15 keys','B23 keys'],title=['Arrival in 31 / 5,6','Arrival in done − click'][j],ylabel='% of mean full goal switch')
        a.axhline(0,c='white',alpha=.46)
        if j==0:a.legend(fontsize=8,ncol=3,loc='lower right')
    a=A[1,2]
    for i,tag in enumerate(['relation','all31']):
        for j,e in enumerate(['wrong','pending']):
            arr=np.array(d['downstream'][tag+'-'+e])
            a.plot(np.arange(63,81),arr[:,0],color=C[i],ls=['-','--'][j],label=['31 / 5,6','All 31'][i]+'  ·  '+e)
    a.set(title='Selection swaps  ·  actual downstream read',xlabel='Read after update  ·  h',ylabel='State coordinate in source units')
    a.legend(fontsize=8)
    f.suptitle('Comparison heads   /   sign transfer and two separate causal tests',fontsize=15)
    f.text(.5,-.018,'Top uses 24 old and 12 new layouts. Bottom left and center change image keys on 18 original layouts at fixed raster. Right changes pre-gate head outputs on 12 layouts at fixed goal.',ha='center',fontsize=9.5)
    publish('match-causal',f,d)
if __name__=='__main__':
    for command in sys.argv[1:]:globals()[command]()
