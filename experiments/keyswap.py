"""Interchange the projected goal information at one KV store on a fixed image."""
import contextlib,sys
from .targetmap import directions
from .interaction import origin,P,actions
from .writers import *
from .binding import payload
from .addresses import maskof,weights,quant

def stage(folder):
    root=WORK/'plans'/folder;root.mkdir(exist_ok=False)
    w=directions()[:,0];assert w.shape==(24,10,512)
    ids=np.unique(np.load(P/'binding/keymap.npz')['case'])
    assert len(ids)==18
    cases=read(P/'binding/rows.json')
    ordered={r['name']:r for r in cases}
    trials=[]
    for i in map(int,ids):
        for q in (0,1):
            name=f'{i}-{q}01';other=f'{i}-{1-q}01'
            a,x,u=load(*origin(ordered[name]));b,y,v=load(*origin(ordered[other]))
            assert a['version']==b['version'] and int((u[2,-1]!=v[2,-1]).sum())==1
            assert all(np.array_equal(u[j,-1],v[j,-1]) for j in (3,4,5))
            r=u[5,-1].ravel();assert len(r)==600 and np.all(np.diff(r)==1)
            for h in (3,5):
                target=w[i,h].astype('f8')
                assert np.isclose(np.linalg.norm(target),1.)
                u0=u[30,h][r];u1=v[30,h][r]
                tb=target.reshape(2,256)
                nr=lambda z:np.linalg.norm(z,axis=-1,keepdims=True)
                rv=np.random.default_rng(50612+100*h+i).normal(size=tb.shape)
                rv-=tb*(rv*tb).sum(1,keepdims=True)/(tb**2).sum(1,keepdims=True)
                rv*=nr(tb)/nr(rv)
                assert np.allclose((rv*tb).sum(1),0,atol=1.e-10) and np.allclose(nr(rv),nr(tb))
                c=(u1-u0)@target
                def submit(kind,new):
                    tag=f"{name}-{h}-{kind}"
                    b=roundbf(new);blob=tobf(b)
                    (root/(tag+'.bin')).write_bytes(blob)
                    trials.append(dict(tag=tag,layer=h,kind=kind,name=name,donor=other,i=i,q=q,
                         sha=sha(blob),params=[16,h,int(r[0]),len(r)],
                         perturbation=float(np.linalg.norm(b-u0)),size=float(np.linalg.norm(new-u0)),norm=float(np.linalg.norm(u0)),
                         format=float(np.linalg.norm(b-new))))
                if h==3:submit('self',u0)
                submit('whole',u1);submit('target',u0+c[:,None]*target);submit('random',u0+c[:,None]*rv.reshape(512))
    doc=root/'plan.json';doc.write_text(json.dumps(trials))
    print(len(trials),sha(doc.read_bytes()))
def projection(a,b,p,axis=-1):
    num=((b-a)*(p-a)).sum(axis=axis)
    den=((b-a)**2).sum(axis=axis)
    return np.array([num,den]).T
def measure(folder):
    doc=read(WORK/'plans'/folder/'plan.json')
    cases={r['name']:r for r in read(P/'binding/rows.json')}
    words,H=actions()
    D=np.stack([H[words.index(x)]-H[words.index(y)] for x,y in [('done','click'),('Done','Click')]])
    rr=[];cache={}
    def lookup(name):
        if name not in cache:cache[name]=load(*origin(cases[name]))
        return cache[name]
    for t in doc:
        a,x,u=lookup(t['name']);b,y,v=lookup(t['donor'])
        j=t['layer'];start=2*(j*4+3)+1
        p,z,e=load(folder,t['tag'])
        r=u[5,-1].ravel()
        n=u[2,-1].size
        assert a['request']==p['request'] and t['sha']==p['donor'] and sha(tobf(e[30,j][r]))==t['sha']
        assert np.array_equal(u[31,j],e[31,j])
        assert np.array_equal(u[32,j],e[32,j])
        assert np.array_equal(x[:start],z[:start])
        if t['kind']=='self':assert np.array_equal(x,z) and a['answer']==p['answer']
        if t['kind']=='whole':assert np.array_equal(e[30,j][r],v[30,j][r])
        rc=u[4,-1][1:,r];rc=rc-rc.min(1,keepdims=True)
        X,Y=(rc[1]+.5)*32,(rc[0]+.5)*32
        geom=read(P/'binding/boxes.json')[t['i']]
        roi=np.zeros(n)
        roi[r]=maskof(geom[0],X,Y)-maskof(geom[1],X,Y)
        def att(z):
            k=quant(z[30,j].reshape(-1,2,256))
            V=quant(z[31,j].reshape(-1,2,256))
            prob=weights(z[32,j],k)
            vectors=np.einsum('hat,thd->had',prob.reshape(2,8,n),V).reshape(16,256)
            err=np.linalg.norm(vectors-z[33,j].reshape(16,256))/np.linalg.norm(vectors)
            return prob@roi,float(err)
        A,aerr=att(u);B,berr=att(v);C,err=att(e)
        delta=(2*t['q']-1)
        proj=projection(x,y,z)
        def hp(k):return projection(*[w[33,k].reshape(16,256) for w in (u,v,e)]).tolist()
        rr.append(dict(**t,app=cases[t['name']]['app'],out=(delta*D@(z[-1]-x[-1])).tolist(),gap=(delta*D@(y[-1]-x[-1])).tolist(),
                 attention=(delta*(C-A)).tolist(),mass=(delta*(B-A)).tolist(),head=hp(j),b23=hp(5),error=max(aerr,berr,err),
                 proj=proj.tolist(),change=p['answer']!=a['answer'],same_donor=p['answer']==b['answer'],finish=p['finish']))
    assert len(rr)==252
    (WORK/'trace'/folder/'scores.json').write_text(json.dumps(rr))
    summarize(rr)
def summarize(rr):
    levels=[(3,'self')]+[(j,k) for j in [3,5] for k in ['whole','target','random']]
    f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    colors={'self':'#c6cfdc','whole':'#f5af71','target':'#69cfbc','random':'#9989c7'}
    result=[];rng=np.random.default_rng(50612)
    for idx,(j,k) in enumerate(levels):
        q=sorted([t for t in rr if t['layer']==j and t['kind']==k],key=lambda a:(a['i'],a['q']))
        def value(key):return np.array([a[key] for a in q])
        def rel(arr):return float(arr[...,0].sum()/max(arr[...,1].sum(),1e-20))
        assert len(q)==36 and np.all(value('q').reshape(18,2)==np.array([[0,1]]))
        out=value('out').reshape(18,2,2).mean(1)
        gap=value('gap').reshape(18,2,2).mean(1)
        app=value('app')[::2]
        boot=rng.integers(0,18,(5000,18))
        lo,hi=np.percentile(out[boot].mean(1),[2.5,97.5],axis=0)
        mass=value('attention')[:,[0,4]].mean(1).reshape(18,2).mean(1)
        a0=value('mass')[:,[0,4]].mean()
        c=colors[k]
        hh=value('b23')
        area=mass.mean()
        record=dict(layer=4*j+3,kind=k,out=out.mean(0).tolist(),ratio=(out.mean(0)/gap.mean(0)).tolist(),interval=[lo.tolist(),hi.tolist()],
            relnorm=float(np.mean(value('perturbation')/value('norm'))),postnorm=float(np.mean(value('perturbation'))),
            avg_requested=float(value('size').mean()),max_err=max(value('error')),
            per_app={a:dict(mean=float(out[app==a,0].mean()),pos=int((out[app==a,0]>0).sum()),n=int((app==a).sum())) for a in ['shelf','wires']},
            mass=float(area),base_mass=float(a0),count=int((mass>0).sum()),h04=rel(hh[:,[0,4]]),remaining=rel(np.delete(hh,[0,4],1)),site=rel(value('head')),
            switches=int(value('change').sum()),donor=int(value('same_donor').sum()),layout=out.tolist())
        print(record['layer'],k,'attention',round(area,4),'baseline',round(a0,4),'h04',round(record['h04'],3),'out',np.round(out.mean(0),3),'ci',np.round([lo[0],hi[0]],3),'exact',record['donor'])
        result.append(record)
        axes[0,0].bar(idx,area*100,color=c)
        axes[0,0].scatter(idx,a0*100,marker='_',s=130,color='white')
        axes[0,1].bar(idx-.13,record['h04'],width=.26,color=c);axes[0,1].bar(idx+.13,record['remaining'],width=.26,color=c,alpha=.45)
        axes[1,0].scatter(idx,out[:,0].mean(),color=c,s=48,zorder=3)
        axes[1,0].plot([idx,idx],[lo[0],hi[0]],color=c,lw=2)
        axes[1,0].scatter(idx+.12,out[:,1].mean(),marker='D',s=28,color='#ffaa73')
        for a in ['shelf','wires']:
            vals=out[app==a,0];offset=.14 if a=='shelf' else -.14
            axes[1,1].scatter(idx+offset+np.linspace(-.09,.09,len(vals)),vals,color='#79d9bf' if a=='shelf' else '#f4b173',s=14,alpha=.85,label=a.title() if not idx else None)
    for ax,ttl,y in zip(axes.flat,['Address at injection   ·   heads 0,4, white marks full goal change','Response toward donor at B23   ·   heads 0,4 and other 14 (pale)',
                        'Terminal contrast   ·   lowercase and capitalized (diamond)','Terminal contrast   ·   each layout averaged over both goals'],
                    ['Mass contrast (pp)','Fraction of squared shift','Signed recovery (logits)','Signed recovery (logits)']):
        ax.axhline(0,color='white',lw=.7,alpha=.45)
        ax.set(xticks=range(len(levels)),xticklabels=[f'{4*j+3} {k}' for j,k in levels],title=ttl,ylabel=y)
        ax.tick_params(axis='x',rotation=29,labelsize=9)
    axes[1,1].legend(ncols=2,fontsize=8)
    publish('key-exchange',f,dict(summary=result,rows=rr))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
