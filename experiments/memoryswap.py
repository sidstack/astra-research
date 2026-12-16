"""Thin factorial test of a GDN's two last-row operands, strictly development."""
from .recurrent import *
from .latepaths import twelve
def plan(folder):
    apps=read(WORK/'figures/state-readout.json')['metrics']['deskprobe']['apps']
    cases=[(i,app) for app in ('shelf','wires') for i in [u for u,v in enumerate(apps) if v==app][-4:]]
    assert len(cases)==8 and not set(cases)&set(twelve())
    dest=WORK/'plans'/folder;dest.mkdir(exist_ok=False)
    rows=[]
    for k,(i,app) in enumerate(cases):
        states={s:load('features',f'{i}-{s}')[2] for s in S}
        def add(a,b,h,mode):
            t,u=states[a],states[b]
            assert all(np.array_equal(t[key,-1],u[key,-1]) for key in range(2,6))
            label='state' if mode==17 else 'gate'
            case=f'{i}-{a}-{b}-{h}-{label}'
            blob=tobf(unpack(u,38+mode,h))
            (dest/(case+'.bin')).write_bytes(blob)
            rows.append(dict(tag=case,case=i,app=app,condition=a,donor=b,factor=label,params=[mode,h,-1,1],sha=sha(blob)))
        for mode in [17,18]:
            add('clean','clean',73+4*(k%2),mode)
            for h in (73,77):
                for q in S[1:]:
                    add('clean',q,h,mode)
                    add(q,'clean',h,mode)
    assert len(rows)==144
    p=dest/'plan.json';p.write_text(json.dumps(rows));print(len(rows),sha(p.read_bytes()))
def measure(folder):
    words,H=actions()
    D=np.stack([H[words.index(x)]-H[words.index(y)] for x,y in [('done','click'),('Done','Click')]])
    doc=read(WORK/'plans'/folder/'plan.json')
    results=[];last=None
    for r in doc:
        i=r['case'];c=r['condition'];donor=r['donor']
        if i!=last:
            cache={s:load('features',f'{i}-{s}') for s in S}
            last=i
        a,x,u=cache[c];b,y,v=cache[donor]
        t,z,w=load(folder,r['tag'])
        m,h=r['params'][:2]
        assert a['request']==t['request'] and r['sha']==t['donor'] and np.array_equal(x[:h],z[:h])
        assert sha(tobf(unpack(w,m+38,h)))==r['sha']
        assert np.array_equal(unpack(u,111-38-m,h),unpack(w,111-38-m,h))
        assert np.array_equal(gain(u,h),gain(w,h))
        if c==donor:assert np.array_equal(x,z) and t['answer']==a['answer']
        gap=v[26,h]-u[26,h];diff=w[26,h]-u[26,h]
        sign=1 if donor=='clean' else -1
        results.append(dict(**r,site=h,state=c if donor=='clean' else donor,orientation=sign,
                 gap=(sign*D@(y[-1]-x[-1])).tolist(),movement=(sign*D@(z[-1]-x[-1])).tolist(),
                 product=float((diff*gap).sum()),norm=float((gap**2).sum()),switch=t['answer']==b['answer'],same=t['answer']==a['answer']))
    (root(folder)/'scores.json').write_text(json.dumps(results))
    plot(folder)
def plot(folder):
    data=read(root(folder)/'scores.json')
    assert len(data)==144
    rng=np.random.default_rng(5926)
    f,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    rows=[]
    for k,c in enumerate(['pending','wrong']):
        for j,h in enumerate([73,77]):
            for index,op in enumerate(['state','gate']):
                L=[r for r in data if r['state']==c and r['factor']==op and r['site']==h]
                assert len(L)==16 and all(L[n]['case']==L[n+1]['case'] for n in range(0,len(L),2))
                val=lambda key:np.array([r[key] for r in L]).reshape(8,2,-1).mean(1)
                y,gap=val('movement'),val('gap')
                v=y.sum(0)/gap.sum(0);ix=rng.integers(0,8,(5000,8))
                ci=np.percentile(y[ix,0].sum(1)/gap[ix,0].sum(1),[2.5,97.5])
                frac=val('product').sum()/val('norm').sum()
                subgroup={a:float(y[x,0].sum()/gap[x,0].sum()) for a,x in [('shelf',slice(4)),('wires',slice(4,8))]}
                r=dict(case=c,block=(h-1)//2,component=op,recovered=v.tolist(),ci=ci.tolist(),branch=frac,apps=subgroup,positive=int((y[:,0]>0).sum()))
                print(r);rows.append(r)
                color=['#63d4bd','#f2a876'][index]
                x=k*2+j+(index-.5)*.35
                axes[0].bar(x,frac,width=.34,color=color,label=('State' if not index else 'Gate') if k+j==0 else None)
                axes[1].bar(x,v[0],width=.34,color=color)
                axes[1].plot([x,x],ci,color='white',lw=2)
                axes[2].scatter(x+np.linspace(-.10,.10,8),y[:,0],s=28,color=color,alpha=.78)
    for ax,ttl,lab in zip(axes,['Branch output','Final preference','By layout'],['Projection toward donor','Fraction of clean − failed','Recovered logit difference']):
        ax.set(title=ttl,xticks=range(4),xticklabels=[f'{c.title()}\nB{b}' for c in S[1:] for b in (36,38)],ylabel=lab)
        ax.axhline(0,color='white',alpha=.65,lw=1)
    axes[0].legend(fontsize=8,ncols=2)
    publish('state-gate',f,dict(rows=data,summary=rows))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
