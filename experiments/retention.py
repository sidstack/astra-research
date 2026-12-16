"""Exactly bound retention and recombine observed memory operands within two recurrent writers."""
from .recurrent_route import *
from itertools import permutations
SOURCES=['Through image','First four','Last four','Query','Output gate']
def norms(q,k,b,a):
    # Evaluate possible amplification of each state update, and the actual transmitted query.
    assert q.ndim==2 and k.ndim==3 and b.shape==a.shape==k.shape[:2]
    size=(k*k).sum(2)*b
    assert np.min(size)>=0 and np.max(size)<=2
    def length(x):return np.linalg.norm(x,axis=-1)
    y=q.copy()
    # Collect from last to first without sign loss. q-specific retention cannot exceed product bound.
    curve=[]
    for i in range(len(k)-1,len(k)-9,-1):
        c=k[i]
        y=a[i,:,None]*(y-b[i,:,None]*c*(c*y).sum(1,keepdims=True))
        curve.append(length(y)/length(q))
    curve=np.stack(curve[::-1]);bound=np.cumprod(a[-8:][::-1],axis=0)[::-1]
    assert np.all(curve<=bound+1.e-9)
    return curve,bound,float(size.max())
def keep(t,h):
    q,k,v,b,loga,x,z,w=tensors(t,h)
    q,k,b,loga=[a.astype('f8') for a in [q,k,b,loga]]
    a=np.exp(loga)
    curve,bound,bmax=norms(q,k,b,a)
    f=routing(q,k,b,a)
    # State after the last image row erased. The other operands remain those of the original.
    full=np.einsum('nh,nhd->hd',f,v)
    tail=np.einsum('nh,nhd->hd',f[-8:],v[-8:])
    last=np.einsum('nh,nhd->hd',f[-4:],v[-4:])
    ratio=lambda u:np.linalg.norm(full-u,axis=1)/np.maximum(np.linalg.norm(full,axis=1),1e-13)
    def sym(o):return o.tolist()
    return dict(bound=sym(bound),measured=sym(curve),decay=sym(a[-8:]),bmax=bmax,weights=sym(f[-8:]),
                delete_image=sym(ratio(tail)),delete_first4=sym(ratio(last)),live=relative(full,x))
def all_heads():
    records=[]
    for i in range(24):
        for tag in S:
            t=load('features',f'{i}-{tag}')[2];location(t,i)
            for h in LAYERS:
                z=keep(t,h);assert z['live']<.004
                records.append(dict(i=i,tag=tag,h=h,**z))
    (root('features')/'keep.json').write_text(json.dumps(records))
def allocate(y,bits=5):
    assert len(y)==(1<<bits)
    u=np.zeros((bits,)+y.shape[1:]);lo=np.ones_like(u)*np.inf;hi=-lo.copy()
    for perm in permutations(range(bits)):
        p=0
        for j in perm:
            m=p|(1<<j);delta=y[m]-y[p]
            u[j]+=delta;lo[j]=np.minimum(lo[j],delta);hi[j]=np.maximum(hi[j],delta)
            p=m
    u/=math.factorial(bits)
    assert np.allclose(u.sum(0),y[-1]-y[0])
    return u,lo,hi

def choices(v):
    return [(v>>r)&1 for r in range(5)]
def mixture(d,h,j):
    """The two endpoint operands come from the same request structure and head."""
    # Index 1 is clean and 0 is wrong or pending.
    rows=[tensors(x,h) for x in d]
    n=rows[0][1].shape[0]
    assert rows[1][1].shape[0]==n and np.array_equal(rows[0][-1],rows[1][-1])
    q,k,v,b,a,actual,z=[np.stack([r[jj][...,j,:] if jj not in (3,4) else r[jj][:,j] for r in rows]) for jj in range(7)]
    w=rows[0][-1].reshape(128)
    bits=np.array([choices(i) for i in range(16)])
    masks=bits[:,np.r_[np.zeros(n-8,dtype=int),np.ones(4,dtype=int),np.full(4,2,dtype=int)]].T
    t=np.arange(n)[:,None]
    Q=q[bits[:,3]]
    K,V,B,A=[data[masks,t] for data in (k,v,b,a)]
    weights=routing(*[u.astype('f8') for u in (Q,K,B,np.exp(A.astype('f8')))])
    y=np.einsum('ni,nid->id',weights,V)
    return y,z,w,actual
def programs(d,h,U):
    i=TARGET[h]
    X,g,w,A=mixture(d,h,i)
    gates=np.repeat(g,16,axis=0)
    Y=gateout(np.tile(X,(2,1)),gates,w)
    T=rot(Y);Z=np.stack([codes(x) for x in roundbf(Y)])
    # Include the rotated 8-bit activation basis. Y is continuous up to here.
    values=np.stack([T@U,Z@U],-1)
    live=np.array([get(t,h).reshape(32,128)[i]@U for t in d])
    err=np.array([relative(a,b) for a,b in zip(X[[0,-1]],A)])
    code_err=np.array([relative(a,get(t,h).reshape(32,128)[i]) for a,t in zip(Z[[0,-1]],d)])
    u,lo,hi=allocate(values)
    return dict(scores=values.tolist(),effects=u.tolist(),lo=lo.tolist(),hi=hi.tolist(),live=live.tolist(),
         error=err.tolist(),code_error=code_err.tolist(),residual=(values[[0,-1],1]-live).tolist())
def crossed():
    A=np.load(WORK/'trace/desk-writer/decomp.npz')['A'].reshape(24,3,4,2048)
    W=loadweights('recurrent');rows=[]
    original=read(root('features')/'recparts.json')
    for i in range(24):
        t=[load('features',f'{i}-{c}')[2] for c in S]
        for j in [1,2]:
            d=[t[j],t[0]]
            for h,idx in TARGET.items():
                G=np.mean([gain(x,h).reshape(4) for x in d],0)
                U=(G@((A[i,0]+A[i,j])*.5)@W[f'blk.{(h-1)//2}.ssm_out.weight']).reshape(32,128)
                result=programs(d,h,U[idx])
                old,=[r for r in original if r['i']==i and r['case']==S[j] and r['h']==h]
                assert abs(result['live'][1]-result['live'][0]-old['head'][idx])<1.e-5
                rows.append(dict(i=i,tag=S[j],app=old['app'],h=h,**result))
    (root('features')/'crossed.json').write_text(json.dumps(rows))

def report():
    data=read(root('features')/'keep.json')
    obs=read(root('features')/'crossed.json')
    print('max observed beta × k²',max(r['bmax'] for r in data))
    for h,idx in TARGET.items():
        R=[t for t in data if t['h']==h]
        for k in ['bound','measured','delete_image','delete_first4']:
            v=np.stack([t[k] for t in R]);v=v if v.ndim==2 else v[:,0]
            print(h,k,np.round(np.percentile(v[:,idx],[0,50,100]),7),'rank',np.argsort(np.median(v,0)).tolist().index(idx)+1)
        print('median factors',np.round(np.median([t['decay'] for t in R],0)[:,idx],4))
        for tag in S[1:]:
            z=[t for t in obs if t['h']==h and t['tag']==tag]
            e=np.array([r['effects'] for r in z])[:,:,1]
            print(tag,np.round(e.mean(0),3),'positive',(e>0).sum(0),'live',np.mean([r['live'][1]-r['live'][0] for r in z]))
    for k in ['error','code_error','residual']:
        print(k,np.percentile(abs(np.array([t[k] for t in obs])),[50,99,100]))
def conditioned():
    from .construct import SIDES,PROG
    from .weightpath import terms
    fits=np.load(PROG/'fits.npz')
    W=loadweights('recurrent');rows=[]
    ctrl=read(root('features')/'crossed.json')
    for i in range(24):
        t=[load('features',f'{i}-{c}')[2] for c in S]
        for j in [1,2]:
            d=[t[j],t[0]]
            for h,idx in TARGET.items():
                key=SIDES[h]
                r,v=[fits[key+'-'+k] for k in ('r','v')]
                base,edit,_,_=terms('bound',h)
                changed=(edit-base)[:,idx*128:(idx+1)*128].astype('f8')
                encoded=v@changed/(v@v)
                result=programs(d,h,r)
                control=programs(d,h,encoded)
                record,=[u for u in ctrl if (u['i'],u['tag'],u['h'])==(i,S[j],h)]
                a=[get(q,h).reshape(32,128)[idx].astype('f8') for q in d]
                gain=[float(v@changed@q/(v@v)) for q in a]
                assert np.allclose(control['live'],gain)
                loss=[float(np.linalg.norm(changed@q-v*(r@q))/np.linalg.norm(v)) for q in a]
                if record['app']=='shelf':assert abs(result['live'][0])<1.e-5
                rows.append(dict(i=i,tag=S[j],app=record['app'],h=h,ideal=result,real=control,encoding_error=loss))
    (root('features')/'conditioned.json').write_text(json.dumps(rows))
    for h in TARGET:
        for app in ('shelf','wires'):
            for c in S[1:]:
                r=[q for q in rows if q['h']==h and q['tag']==c and q['app']==app]
                live=np.stack([q['ideal']['live'] for q in r])
                enc=np.stack([q['real']['live'] for q in r])
                e=np.stack([q['ideal']['effects'] for q in r])[:,:,1]
                diff=np.diff(live,axis=1).ravel()
                print(h,app,c,'coeff',np.round(live.mean(0),3),np.round(enc.mean(0),3),'sign',sum(diff>0),'source',np.round(e.mean(0),3))
def graph():
    files=[root('features')/n for n in ['keep.json','crossed.json','conditioned.json','recurrent-route.json']]
    dt,obs,cond,routes=[read(p) for p in files]
    f,ax=plt.subplots(3,2,figsize=(15.8,12),layout='constrained')
    colors=['#62dabb','#eeb175','#b39cf9','#ec7370','#7eb9f9']
    conditions=['Saved vs pending','Matching vs wrong']
    result=[]
    for j,(h,idx) in enumerate(TARGET.items()):
        R=[r for r in dt if r['h']==h]
        c=np.stack([r['decay'] for r in R])[:,:,idx]
        ret=np.stack([r['bound'] for r in R])[:,0,idx]
        lost=np.stack([r['delete_image'] for r in R])[:,idx]
        p=ax[0,j]
        p.boxplot(c,positions=np.arange(8),patch_artist=True,boxprops=dict(facecolor=colors[j]),showfliers=False,medianprops=dict(color='#132e37',linewidth=2))
        p.set(xticks=range(8),xticklabels=SUFFIX,yscale='log',ylim=(.004,1.25),ylabel='Multiplicative retention',
            title=f'Block {(h-1)//2} / {idx}    ·    8-step upper bound, median {np.median(ret):.4g}')
        p.tick_params(axis='x',rotation=15)
        names=[];factors=[];restr=[];cells=[]
        for k,tag in enumerate(S[1:]):
            p=ax[1,j]
            w=[r for r in obs if r['h']==h and r['tag']==tag]
            e=np.stack([r['effects'] for r in w])[:,:,1]
            p.bar(np.arange(5)+(k-.5)*.33,e.mean(0),width=.315,color=colors[k],label=conditions[k])
            p.scatter(np.arange(5)+(k-.5)*.33,[np.median(v) for v in e.T],marker='D',s=21,color='white',zorder=5)
            for a in ['shelf','wires']:
                sr=[t for t in cond if t['app']==a and t['tag']==tag and t['h']==h]
                v=np.stack([t['ideal']['effects'] for t in sr])[:,:,1]
                factors.append(v.mean(0));names.append(a.title()+'  ·  '+tag)
            d=[r for r in routes if r['h']==h and r['condition']==tag]
            raw=np.array([t['finite'][j]['parts'] for t in d]);shift=np.array([t['finite'][j]['query'] for t in d])
            assert all(t['finite'][j]['index']==idx for t in d)
            cells.append(dict(tag=tag,finite=raw.tolist(),query=shift.tolist(),endpoints=w,indices=[t['i'] for t in d]))
            print(h,tag,'signal',np.round(e.mean(0),3),'min order positive',(np.stack([r['lo'] for r in w])[:,:,1]>0).sum(0))
        p.set(xticks=range(5),xticklabels=SOURCES,title='Within-head recombination    /    32 combinations, 24 layouts',
            ylabel='Signed contribution to done − click')
        p.legend(fontsize=8)
        p.axhline(0,lw=.7,c='white')
        p=ax[2,j]
        u=np.stack(factors);z=np.max(abs(u))
        p.imshow(u,cmap='BrBG',vmin=-z,vmax=z,aspect='auto')
        for a,b in np.ndindex(u.shape):p.text(b,a,f'{u[a,b]:+.2f}',ha='center',va='center',color='white' if abs(u[a,b])>.5*z else '#0c1521')
        p.set(xticks=range(5),xticklabels=SOURCES,yticks=range(4),yticklabels=names,
            title='Contrast in the fitted bound coefficient    /    Shelf fit, Wires diagnostic')
        result.append(dict(block=(h-1)//2,head=idx,retention=ret.tolist(),deletion=lost.tolist(),steps=c.tolist(),
           conditional=u.tolist(),labels=names,paired=cells))
    f.suptitle('A retained visual trace and a late reset    /    state source, query and output gate at the last position')
    publish('memory-retention',f,dict(data=result,stages=SOURCES,locations=WHERE,terms=COMP,files={p.name:sha(p.read_bytes()) for p in files}))

def positions():
    src=root('features')/'recurrent-route.json'
    rows=read(src)
    f,ax=plt.subplots(2,2,figsize=(16.7,8),layout='constrained')
    stats=[]
    for j,(h,idx) in enumerate(TARGET.items()):
        for k,c in enumerate(S[1:]):
            r=[v for v in rows if v['h']==h and v['condition']==c]
            q=np.array([w['finite'][j]['query'] for w in r])
            hsites=np.stack([w['finite'][j]['parts'] for w in r])
            pos=hsites.mean(0)
            x=np.column_stack([pos,pos.sum(1)])
            total=x.sum(0)
            p=ax[j,k]
            matrix=np.vstack([x,total])
            mx=max(.01,np.max(abs(matrix[:,:-1])))
            p.imshow(matrix,cmap='BrBG',vmin=-mx,vmax=mx,aspect='auto')
            for a,b in np.ndindex(matrix.shape):
                u=matrix[a,b]
                if abs(u)>=.005 or a==4 and b==14:p.text(b,a,f'{u:.2f}',ha='center',va='center',fontsize=7.8,
                         color='white' if abs(u)>.55*mx else '#122333')
            p.axvline(5.5,color='#2d455d',lw=1.1);p.axvline(13.5,color='#2d455d',lw=1.1);p.axhline(3.5,color='#2d455d')
            p.set(yticks=range(5),yticklabels=COMP+['Sum'],xticks=range(15),xticklabels=WHERE+['Sum'],
                 title=f'B{(h-1)//2} / {idx}    ·    clean − {c}    ·    final query adds {q.mean():+.3f}')
            p.tick_params(axis='x',rotation=45,labelsize=8)
            stats.append(dict(h=h,idx=idx,condition=c,query=q.tolist(),components=hsites.tolist()))
    f.suptitle('Factor contributions at each recurrent step    /    average of 24 pairwise projections, entries below 0.005 hidden')
    publish('memory-inputs',f,dict(stats=stats,locations=WHERE,components=COMP,source=sha(src.read_bytes())))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
