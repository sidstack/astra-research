"""Trace pre-existing reciprocal perturbations into later queries and conditional head reads."""
from .factor_attention import *
from .interaction import origin
from .state_effect import contrast
from .recurrent import relative
from functools import lru_cache
from collections import defaultdict
SITES=[(31,[5,6]),(35,[3]),(35,[h for h in range(16) if h!=3])]
HEADS=['self','random','goal','chosen','both','all23','relation','all31']
KEYS=['15-self','15-random','15-target','15-whole','23-random','23-target','23-whole']
METRICS=['query','read_at_receiver','read_total','actual']
def directed(a,b,m):
    delta=b-a
    return [float(np.sum((m-a)*delta)),float(np.sum(delta**2)),float(np.sum((m-a)**2))]
def bank(t,h,q):
    grp=np.arange(16)//8
    n=t[2,-1].size
    k=quant(t[30,h].reshape(n,2,256)).astype('f8')
    v=quant(t[31,h].reshape(n,2,256)).astype('f8')
    z=np.einsum('kgd,tgd->kgt',q.reshape(2,8,256).transpose(1,0,2),k)/16
    p=np.exp(z-z.max(2,keepdims=True));p/=p.sum(2,keepdims=True)
    return np.einsum('kgt,tgd->kgd',p,v).transpose(1,0,2).reshape(16,256)

@lru_cache(6)
def lookup(f,i):
    return load(f,i)
def measure(name):
    key=(name=='keyswitch')
    raw=read(WORK/'trace'/name/'scores.json')
    bind={r['name']:origin(r) for r in read(P/'binding/rows.json')}
    records=[]
    for t in raw:
        if key:
            i=t['i'];orig=bind[t['name']];donor=bind[t['donor']]
            condition='goal';tag=str(t['layer']*4+3)+'-'+t['kind']
        else:
            i=t['case'];orig=('deskprobe',f"{i}-{t['condition']}");donor=('deskprobe',f"{i}-{t['donor']}")
            tag=t['kind'];condition=t['pair']
        a,x,u=lookup(*orig);b,y,v=lookup(*donor);c,z,d=load(name,t['tag'])
        assert a['request']==c['request'] and t['sha']==c['donor']
        anchor=t['params'][1]
        response=[]
        for l in (7,8):
            q1,q2,q3=[q[32,l].reshape(16,256).astype('f8') for q in [u,v,d]]
            if l<=anchor:assert np.array_equal(q1,q3)
            if l<=anchor and not key:continue
            y0,y1,yp=[bank(u,l,q) for q in (q1,q2,q3)]
            baseline,target=[q[33,l].reshape(16,256).astype('f8') for q in [u,v]]
            assert relative(y0,baseline)<.01
            for ix,(block,heads) in enumerate(SITES):
                if block//4!=l:continue
                metrics={'query':directed(q1[heads],q2[heads],q3[heads]),
                   'read_at_receiver':directed(y0[heads],y1[heads],yp[heads]),
                   'read_total':directed(baseline[heads],target[heads],baseline[heads]+(yp[heads]-y0[heads]))}
                if key:metrics['actual']=directed(baseline[heads],target[heads],d[33,l].reshape(16,256)[heads])
                if 'self' in tag:assert all(m[0]==m[2]==0 for m in metrics.values()),(t["tag"],metrics)
                response.append(dict(site=ix,measures=metrics))
        final=contrast().astype('f8')
        direction=np.sign((y[-1]-x[-1])@final)
        rate=[float(direction*((z[-1]-x[-1])@final)),float(direction*((y[-1]-x[-1])@final))]
        assert rate[1]>0
        records.append(dict(case=i,app=t['app'],tag=tag,contrast=condition,src=orig[1],dst=donor[1],
                         terminal=rate,sites=response,name=t['tag']))
    (WORK/'trace'/name/'query_path.json').write_text(json.dumps(records))
    print(name,len(records))
def aggregate(rows,kind,ix):
    rs=[x for x in rows if x['tag']==kind]
    ids=sorted({x['case'] for x in rs});assert len(rs)==2*len(ids)
    f=lambda k:np.stack([sum((np.asarray(k(r)) for r in rs if r['case']==i)) for i in ids])
    terms=f(lambda r:r['terminal'])
    def get(r):return next((u['measures'] for u in r['sites'] if u['site']==ix),{})
    result=dict(terminal=terms)
    for m in get(rs[0]):result[m]=f(lambda r:get(r)[m])[:,:2]
    return result
def table():
    rng=np.random.default_rng(15414);summary=[]
    for folder,conditions,labs in [('headtest',['pending','wrong'],HEADS),('keyswitch',['goal'],KEYS)]:
        X=read(WORK/'trace'/folder/'query_path.json')
        for c in conditions:
            rows=[x for x in X if x['contrast']==c]
            n=len(set(t['case'] for t in rows))
            assert n==(18 if c=='goal' else 12)
            ids=sorted({t['case'] for t in rows});apps=[next(t['app'] for t in rows if t['case']==i) for i in ids]
            draws=rng.integers(0,n,(10000,n))
            def stat(val):
                a,b=val.T
                agg=lambda a,b:float(a.sum()/b.sum())
                samples=a[draws].sum(1)/b[draws].sum(1)
                return dict(mean=agg(a,b),ci=np.quantile(samples,[.025,.975]).tolist(),pos=int((a>0).sum()),
                   by_app={s:agg(a[np.asarray(apps)==s],b[np.asarray(apps)==s]) for s in ('wires','shelf')},layout=val.tolist())
            panel={}
            for site in range(3):
                obj={}
                for tag in labs:obj[tag]=aggregate(rows,tag,site)
                if c!='goal':
                    joint=obj['both'];left=obj['chosen'];right=obj['goal']
                    interaction={}
                    for k in joint:
                        z=joint[k].copy()
                        for e in [left,right]:
                            assert np.array_equal(z[:,1],e[k][:,1])
                            z[:,0]-=e[k][:,0]
                        interaction[k]=z
                    obj['joint residual']=interaction
                panel[site]={l:{k:stat(v) for k,v in q.items()} for l,q in obj.items()}
            for l in panel[1]:
                value=lambda ix,k:round(panel[ix][l][k]['mean'],3) if k in panel[ix][l] else None
                print(c,l,value(0,'query'),value(1,'query'),value(1,'read_at_receiver'),value(1,'read_total'),value(1,'actual'),value(1,'terminal'))
            summary.append(dict(panel=panel,labs=list(panel[1]),task=c,ids=ids,n=n))
    return summary
def draw():
    summary=table()
    f,axes=plt.subplots(2,3,figsize=(17,10),layout='constrained')
    for j,d in enumerate(summary):
        labs=d['labs'];q=d['panel']
        names=[(0,'query','31 / 5,6   ·   Q'),(1,'query','35 / 3   ·   Q'),(2,'query','35 / other   ·   Q'),(1,'read_at_receiver','35 / 3   ·   fixed K,V'),(1,'read_total','35 / 3   ·   vs total')]
        if j==2:names.append((1,'actual','35 / 3   ·   measured'))
        names.append((1,'terminal','Terminal'))
        vals=np.array([[q[i][l][k]['mean'] if k in q[i][l] else np.nan for l in labs] for i,k,_ in names])
        ax=axes[0,j];ax.imshow(vals,vmin=-.2,vmax=.2,aspect='auto',cmap='BrBG')
        for i,z in np.ndindex(vals.shape):
            if np.isfinite(vals[i,z]):ax.text(z,i,f'{vals[i,z]*100:.1f}',color='white' if abs(vals[i,z])>.12 else '#0c1521',ha='center',va='center',fontsize=8)
        ax.set(xticks=range(len(labs)),xticklabels=labs,yticks=range(len(names)),yticklabels=[n for _,_,n in names],
               title=['Save status','Selection','Requested value'][j]+f"    ·    {d['n']} layouts")
        ax.tick_params(axis='x',rotation=40,labelsize=8)
        ax=axes[1,j]
        for l,tag in enumerate(labs):
            for g,(metric,label) in enumerate([('read_total','Q alone vs whole response'),('terminal','Terminal preference')]):
                r=q[1][tag][metric];x=l+.25*(g-.5);c=['#5adac1','#f4a26c'][g]
                ax.vlines(x,*np.array(r['ci'])*100,lw=1.4,color=c);ax.scatter(x,r['mean']*100,color=c,label=label if not l else None)
        ax.axhline(0,lw=.7,color='white',alpha=.6)
        ax.set(xticks=range(len(labs)),xticklabels=labs,ylabel='Fraction of donor contrast   ·   %')
        ax.tick_params(axis='x',rotation=40,labelsize=8)
        if not j:ax.legend(fontsize=8,loc='best')
    f.suptitle('Reciprocal interventions   ·   later queries and final preference     /     colored cells clipped at ±20%, intervals resample layouts')
    publish('query-path',f,dict(study=summary,sites=SITES,source=[sha((WORK/'trace'/n/'query_path.json').read_bytes()) for n in ['headtest','keyswitch']]))
if __name__=='__main__':
    for n in sys.argv[1:]:
        if n=='draw':draw()
        else:measure(n)
