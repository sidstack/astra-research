"""Matched-geometry counterfactual values in the two strongest recurrent writers."""
from .recurrent import *
TARGET={73:9,77:12}
def matched(x,y,seed):
    u=x.astype('f8');v=y.astype('f8')
    u/=np.linalg.norm(u)
    axial=(u@v)*u
    tangent=v-axial
    a=np.linalg.norm(tangent)
    if a<1e-15:return roundbf(y)
    e=tangent/a
    r=np.random.default_rng(seed).normal(size=x.shape)
    r=r-(u@r)*u-(e@r)*e
    v2=axial+a*r/np.linalg.norm(r)
    assert np.isclose(np.linalg.norm(v2),np.linalg.norm(v)) and np.isclose(np.linalg.norm(v2-x),np.linalg.norm(v-x))
    return roundbf(v2)
def prepare(folder):
    dest=WORK/'plans'/folder;dest.mkdir(exist_ok=False)
    rows=[];cache={}
    for t in read(WORK/'plans/memoryswap/plan.json'):
        m,h=t['params'][:2]
        i=t['case'];c=t['condition'];d=t['donor']
        if m!=17 or c==d:continue
        idx=TARGET[h]
        for side in [c,d]:
            if (i,side,h) not in cache:
                data=load('features',f'{i}-{side}')[2]
                for l in TARGET:cache[i,side,l]=unpack(data,55,l).reshape(32,128).copy()
        x=cache[i,c,h][idx];y=cache[i,d,h][idx]
        seed=1841+1000*h+10*i+3*S.index(c)+S.index(d)
        for kind,v in [('head',y),('orth',matched(x,y,seed))]:
            u=cache[i,c,h].copy();u[idx]=v
            tag=t['tag']+'-'+kind
            blob=tobf(u);(dest/(tag+'.bin')).write_bytes(blob)
            rows.append(dict(t,tag=tag,sha=sha(blob),kind=kind,idx=idx,site=h,seed=seed,
                norm=float(np.linalg.norm(v)),angle=cosine(x,v),delta=float(np.linalg.norm(v-x))))
    assert len(rows)==128
    p=dest/'plan.json';p.write_text(json.dumps(rows))
    print(len(rows),sha(p.read_bytes()),max(abs(b['delta']/a['delta']-1) for a,b in zip(rows[::2],rows[1::2])))
def measure(folder):
    words,H=actions()
    D=np.stack([H[words.index(x)]-H[words.index(y)] for x,y in [('done','click'),('Done','Click')]])
    doc=read(WORK/'plans'/folder/'plan.json')
    scores=[];i0=None
    baseline={t['tag']:t for t in read(root('memoryswap')/'scores.json')}
    for t in doc:
        i=t['case'];c=t['condition'];d=t['donor'];h=t['site'];idx=t['idx']
        if i!=i0:
            src={state:load('features',f'{i}-{state}') for state in S}
            i0=i
        a,x,u=src[c];b,y,v=src[d];p,z,w=load(folder,t['tag'])
        assert a['request']==p['request'] and t['sha']==p['donor'] and p['donor']==sha(tobf(unpack(w,55,h)))
        assert np.array_equal(x[:h],z[:h]) and np.array_equal(unpack(u,56,h),unpack(w,56,h))
        if t['kind']=='head':assert np.array_equal(unpack(v,55,h).reshape(32,128)[idx],unpack(w,55,h).reshape(32,128)[idx])
        for r,s in [(unpack(u,55,h),unpack(w,55,h)),(get(u,h),get(w,h))]:
            assert np.array_equal(*[np.delete(t.reshape(32,128),idx,axis=0) for t in (r,s)])
        k=1 if d=='clean' else -1
        raw=baseline[t['tag'].rsplit('-',1)[0]]
        align=np.sum((w[26,h]-u[26,h])*(v[26,h]-u[26,h]))/np.sum((v[26,h]-u[26,h])**2)
        scores.append(dict(**t,case_type=raw['state'],orientation=k,move=(k*D@(z[-1]-x[-1])).tolist(),
                       gap=raw['gap'],full=raw['movement'],align=float(align),switch=p['answer']==b['answer'],same=p['answer']==a['answer']))
    (root(folder)/'scores.json').write_text(json.dumps(scores));plot(folder)
def plot(folder):
    scores=read(root(folder)/'scores.json')
    f,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    rng=np.random.default_rng(13163);stats=[]
    for j,c in enumerate(S[1:]):
        for k,(h,hid) in enumerate(TARGET.items()):
            ix=2*j+k;rows=[]
            for r,kind in enumerate(('head','orth')):
                q=[t for t in scores if t['case_type']==c and t['site']==h and t['kind']==kind]
                assert len(q)==16 and all(q[n]['case']==q[n+1]['case'] for n in range(0,len(q),2))
                fn=lambda key:np.array([t[key] for t in q]).reshape(8,2,-1).mean(1)
                for a,v in enumerate((fn('align')[:,0],fn('move')[:,0])):
                    axes[a].scatter(ix+np.linspace(-.09,.09,8)+(r-.5)*.34,v,s=20,color=['#70ced0','#faa967'][r],
                        label=['Matched head','Random control'][r] if not ix else None)
                    axes[a].scatter(ix+(r-.5)*.34,v.mean(),marker='_',s=230,color='white')
                rows.append(fn('move'))
            act,rnd=rows;dx=act-rnd
            draws=rng.integers(0,8,(5000,8))
            ci=np.percentile(dx[draws,0].mean(1),[2.5,97.5])
            out=dict(case=c,site=h,head=hid,donor=act.mean(0).tolist(),orth=rnd.mean(0).tolist(),gap=fn('gap').mean(0).tolist(),
                 full=fn('full').mean(0).tolist(),diff=dx.mean(0).tolist(),interval=ci.tolist(),
                 positive=int((dx[:,0]>0).sum()),by_app=[dx[:4,0].mean(),dx[4:,0].mean()])
            print(out);stats.append(out)
            axes[2].plot([ix,ix],ci,color='#70ced0',lw=2)
            axes[2].scatter(ix,out['diff'][0],color='#70ced0',s=45)
    for a,ttl,y in zip(axes,['Writer response','Terminal preference','Paired difference   ·   eight layouts'],['Fraction of branch change','Logits','Donor minus matched control (logits)']):
        a.set(title=ttl,ylabel=y,xticks=range(4),xticklabels=[f'{c.title()}\n{(h-1)//2} / {hid}' for c in S[1:] for h,hid in TARGET.items()])
        a.axhline(0,color='white',lw=.7,alpha=.5)
    axes[0].legend(fontsize=8,ncols=2)
    publish('single-recurrent-head',f,dict(scores=scores,stats=stats))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
