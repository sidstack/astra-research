"""First-turn desktop causal measurements. Centering and contrasts at the matched-case level."""
from .state import *
def contrast():
    words,table=actions()
    return table[words.index('done')]-table[words.index('click')]
def first(folder,key):
    a,x,d=load(folder,key)
    return a,x,d,float(x[-1]@contrast())
def measure(folder):
    plan=read(WORK/'plans'/folder/'plan.json')
    cache={}
    def get(src,key):
        if (src,key) not in cache:
            a,x,d,y=first(src,key)
            cache[src,key]=(a,x,y)
        return cache[src,key]
    data=[]
    for t in plan:
        j=t['case'];c=t['condition'];kind=t['kind']
        a,x,y=get(t['folder'],f'{j}-{c}')
        b,u,v=get(t['folder'],f'{j}-clean')
        p,w,d,z=first(folder,t['tag'])
        assert a['request']==p['request'] and p['donor']==t['sha']
        assert v>y and p['finish'] in ('stop','length')
        if t['params'][0]==4:assert sha(tobf(d[6,-1]))==t['sha']
        if kind=='self':assert p['answer']==a['answer'] and np.array_equal(w,x)
        if kind=="whole":assert np.array_equal(w,u)
        if t['params'][0]==10:assert sha(tobf(d[33,t['params'][1]]))==t['sha']
        data.append(dict(**t,start=y,goal=v,observed=z,gain=z-y,gap=v-y,ratio=(z-y)/(v-y),
            finish=p["finish"],match1=p["answer"][:1]==b["answer"][:1],exact=p['answer']==b['answer'] and p['finish']==b['finish'],same=p['answer']==a['answer'],changed=a['answer']!=b['answer']))
    (WORK/'trace'/folder/'scores.json').write_text(json.dumps(data))
    for c in S[1:]:
        for kind in dict.fromkeys(t['kind'] for t in data):
            q=[t for t in data if t['kind']==kind and t['condition']==c]
            print(c,kind,'mean ratio',round(sum(t['gain'] for t in q)/sum(t['gap'] for t in q),3),
                'raw switches',sum(t['exact'] and t['changed'] for t in q),sum(t['changed'] for t in q))
def causal():
    f,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    m={}
    rng=np.random.default_rng(20261216)
    ix=rng.integers(0,24,(5000,24))
    for j,folder in enumerate(['deskvision','deskpatch']):
        data=read(WORK/'trace'/folder/'scores.json')
        group=[];m[folder]=dict(data=data,group=group)
        for k,c in enumerate(S[1:]):
            ax=axes[k,j]
            labels=['self','far','outside','local','whole'] if not j else ['self','h0','h32','h48','h56','h64','h72','h78']
            for x,kind in enumerate(labels):
                q=sorted([r for r in data if r['kind']==kind and r['condition']==c],key=lambda r:r['case'])
                assert [r['case'] for r in q]==list(range(24))
                a=np.array([r['gain'] for r in q]);b=np.array([r['gap'] for r in q])
                pct=a.sum()/b.sum()
                low,high=np.quantile(a[ix].sum(1)/b[ix].sum(1),[.025,.975])
                eligible=sum(r['changed'] for r in q);sw=sum(r['changed'] and r['exact'] for r in q)
                ax.plot([x,x],[low,high],lw=3.5,color='#72d8c5')
                ax.scatter(x,pct,color='#72d8c5',s=60,zorder=4,label='Recovered preference   ·   case bootstrap' if not x else None)
                ax.scatter(x+.14,sw/eligible,color='#ffb870',s=38,zorder=4,marker='D',label='Exact response switch' if not x else None)
                group.append(dict(condition=c,kind=kind,mean_gain=a.mean(),mean_gap=b.mean(),ratio=pct,ci=[low,high],eligible=eligible,switched=sw))
            ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Fraction of clean − receiver difference',ylim=(-.20,1.3),title=('Pending → saved' if not k else 'Wrong → correct selection')+('    /    merger tokens' if not j else '    /    last-position residual'))
            ax.axhline(0,color='w',alpha=.35,ls=':');ax.axhline(1,color='w',alpha=.35,ls=':')
            if k==j==0:ax.legend(ncols=2,loc='upper left',fontsize=8)
    publish('state-causality',f,m)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
