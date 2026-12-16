"""Source-aligned versus action-aligned response to real substitutions on all stored spatial groups."""
from .axis import *
from .intervene import mask
import itertools
from .readtrace import load
from .recurrent import cosine
TREAT=['self','exact','local','far','outside','whole']+['h'+str(i) for i in (0,8,16,24,32,40,48,56,64,72,78)]
def signed(q,w):return (q*w).sum(-1)
def centered(x):
    v=x@head().T
    return v-v.mean(-1,keepdims=True)
@lru_cache(None)
def reference(group,direction):
    f=members(group)[0]['f']
    sets=[]
    for other in groups():
        if other==group or members(other)[0]['f']!=f:continue
        Xs=X(other)[0]
        y=np.stack([Xs[r['label']] for r in sorted(members(other),key=lambda r:r[direction])])
        sets.append(y-y.mean(0))
    assert len(sets)==3
    return np.mean(sets,0)
def run():
    rows=[];lookup=panels()['bridge1']
    for run in ['transfer-b','swap-b']:
        for r in read(WORK/'trace'/run/'scores.json'):
            if r['group'] not in groups():continue
            g=r['group'];i,j=r['i'],r['j'];a,b=lookup[i],lookup[j]
            assert a['group']==b['group']==g
            s,z,d=load(run,r['tag'])
            assert s['ref']==['bridge1',a['key']] and s['pred']==r['out'] and s['donor']==r['sha']
            K=X(g)[0]
            x,y=[K[t['label']] for t in [a,b]]
            assert [(p[-1]@head().T).argmax() for p in [x,y,z]]==[r['src'],r['donor'],r['out']]
            if r['kind']=='self':assert np.array_equal(z,x)
            if r['kind']=='whole':assert np.array_equal(z,y)
            if r['kind'].startswith('h'):
                h=int(r['kind'][1:])
                assert np.array_equal(z[:h],x[:h]) and np.array_equal(z[h],y[h])
            move=z-x;gap=y-x
            L,D=centered(move),centered(gap)
            assert np.isclose((L[-1]@D[-1])/(D[-1]@D[-1]),r['aligned'],rtol=1.e-3,atol=.0005)
            stat={}
            for f in FRAME:
                u=reference(g,f);v=unit(u[b[f]]-u[a[f]])
                stat[f]=np.stack([signed(move,v),signed(gap,v)]).tolist()
            mode=(b['source']-a['source'])%4
            assert mode>0
            rows.append(dict(group=g,case=a['f'],kind=r['kind'],pair=mode,source=a['source'],other=b['source'],
                   changed=bool(r['out']!=r['src']),eligible=r['src']!=r['donor'],switched=bool(r['out']==r['donor']),
                   latent=np.stack([signed(move,gap),signed(gap,gap)]).tolist(),
                   answer=np.stack([signed(L,D),signed(D,D)]).tolist(),profiles=stat,tag=r['tag'],folder=run))
    assert len(rows)==12*18
    (WORK/'angle-causal.json').write_text(json.dumps(rows))
def subset(rows,group):
    return [r for r in rows if r['case']==group and (r['kind']!='self' or r['folder']=='transfer-b')]
def means(rows):
    r=[]
    for name in TREAT:
        x=[a for a in rows if a['kind']==name]
        assert len(x)==4
        v=dict(kind=name)
        for k in ['latent','answer']:
            a,b=np.asarray([t[k] for t in x]).sum(0)
            v[k]=np.divide(a,b,out=np.zeros_like(b),where=b!=0)
        for k in FRAME:
            a,b=np.asarray([t['profiles'][k] for t in x]).mean(0)
            v[k]=(a,b)
        v['eligible']=sum(t['eligible'] for t in x);v['flips']=sum(t['eligible'] and t['switched'] for t in x)
        r.append(v)
    return r
def report():
    rows=read(WORK/'angle-causal.json')
    for group in FAMILY:
        x=means(subset(rows,group))
        print(group,[(v['kind'],round(v['latent'][-1],2),round(v['answer'][-1],2),v['flips']) for v in x])
        print('projection source and target reference B23',np.round([x[0][k][1][47] for k in FRAME],4),'B31',np.round([x[0][k][1][63] for k in FRAME],4))
def draw():
    path=WORK/'angle-causal.json'
    rows=read(path);f,ax=plt.subplots(2,3,figsize=(17.5,8.6),layout='constrained')
    table=[]
    for j,group in enumerate(FAMILY):
        Z=means(subset(rows,group));p=ax[0,j]
        x=np.arange(len(Z))
        a=[t['latent'][-1] for t in Z];b=[t['answer'][-1] for t in Z]
        c=[t['flips'] for t in Z];eligible=Z[0]['eligible']
        p.bar(x-.18,a,width=.35,color='#81b5ed',label='Final hidden')
        p.bar(x+.18,b,width=.35,color='#76dbbe',label='Final digits')
        p.plot(x,np.array(c)/eligible,'o',color='#f7ba64',ms=5,label=f'Switches / {eligible}')
        p.set(xticks=x,xticklabels=TREAT,title=['Quarter-turn arrow','Occluded disk','Five-move route'][j],ylabel='Fraction toward donor')
        p.tick_params(axis='x',rotation=50,labelsize=8)
        p.axhline(1,color='white',alpha=.5,ls=':');p.axhline(0,color='white',lw=.7)
        p.axvline(5.5,color='white',lw=.7);p.legend(ncols=3,fontsize=8,loc='upper left')
        p.set_ylim(-.4,2.16)
        p=ax[1,j]
        for k,kind in enumerate(['source','destination','digit']):
            if group=='route' and k==0:continue
            y=np.stack([r['profiles']['label' if kind=='digit' else kind][1] for r in rows if r['case']==group and r['kind']=='whole'])
            p.plot(y.mean(0),c=['#84bfed','#6bddc4','#f6b568'][k],label=kind.capitalize())
        p.axhline(0,lw=.7,color='white')
        p.set(title='Transfer of other-layout direction',xlabel='Read number h',ylabel='Donor − receiver projection')
        p.legend(fontsize=8,ncols=3)
        table.append(dict(group=group,hidden=a,digits=b,flips=c,eligible=eligible))
    f.suptitle('Matched image and last-token substitutions   /   four designated pairs per task, energy-weighted, all endpoints')
    publish('angle-causal',f,dict(summary=table,treatments=TREAT,rows=rows,source=sha(path.read_bytes())))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
