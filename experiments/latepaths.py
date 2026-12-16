"""Factor the last-row route from earlier positions, and test recipients of specific residual writes."""
from .writers import *
def twelve():
    apps=read(WORK/'figures/state-readout.json')['metrics']['deskprobe']['apps']
    return [(i,app) for app in ['shelf','wires'] for i in [k for k,t in enumerate(apps) if t==app][:6]]
def plan(dest,source='features',kind='both',size='12'):
    root=WORK/'plans'/dest; root.mkdir(parents=True,exist_ok=False)
    cases=twelve()
    count=int(size)//2;assert 1<=count<=6
    trials=[]
    for i,app in cases[:count]+cases[6:6+count]:
        for wrong in S[1:]:
            for c,j in [(wrong,'clean'),('clean',wrong)]:
                first=f'{i}-{c}';second=f'{i}-{j}'
                a,x,u=load(source,first);b,y,v=load(source,second)
                assert all(np.array_equal(u[k,-1],v[k,-1]) for k in range(2,6))
                def insert(tag,mode,h,donor):
                    name=f'{i}-{c}-{j}-{tag}'
                    blob=tobf(donor)
                    (root/(name+'.bin')).write_bytes(blob)
                    trials.append(dict(tag=name,kind=tag,case=i,app=app,condition=c,donor=j,pair=wrong,source=source,
                              params=[mode,h,-1,1],sha=sha(blob)))
                if kind in ('both','cut'):
                    for h in [72,76,78]:
                        insert(f'cut{h}',6,h,v[25,h])
                if kind in ('both','write','effective'):
                    for h in [73,75,77,79,80]:
                        if kind!='effective' and (26,h) in v:
                            insert(f'write{h}',13,h,v[26,h])
                        else:
                            add=v[25,h]-v[25,h-1]
                            insert(f'effective{h}',6,h,roundbf(u[25,h-1]+add))
                    if (26,77) in u and kind!='effective':insert('self',13,77,u[26,77])
                    else:insert('self',6,77,u[25,77])
    (root/'plan.json').write_text(json.dumps(trials));print(len(trials),sha((root/'plan.json').read_bytes()))
def measure(folder):
    root=WORK/'trace'/folder
    plan=read(WORK/'plans'/folder/'plan.json')
    rows=[];words,H=actions()
    u=H[words.index('done')]-H[words.index('click')]
    w=H[words.index('Done')]-H[words.index('Click')]
    cache={}
    def get(folder,i):
        if (folder,i) not in cache:cache[folder,i]=load(folder,i)
        return cache[folder,i]
    def estimates(x):return [float(x[-1]@key) for key in (u,w)]
    for t in plan:
        i=t['case'];c=t['condition'];donor=t['donor']
        a,x,d=get(t['source'],f'{i}-{c}');b,y,e=get(t['source'],f'{i}-{donor}')
        p,z,r=load(folder,t['tag'])
        mode,h,_,_=t['params']
        assert a['request']==p['request'] and p['donor']==t['sha']
        assert sha(tobf(r[26 if mode==13 else 25,h]))==t['sha']
        assert np.array_equal(x[:h],z[:h])
        if t['kind']=='self':assert np.array_equal(x,z) and p['answer']==a['answer']
        # Bound information restored for each future write, in wide-stream space.
        gains={}
        for l in [73,75,77,79,80]:
            if l<h or (l==h and t['kind'].startswith('cut')):continue
            move=lambda f:f[25,l].astype('f8')-f[25,l-1]
            contrast=move(e)-move(d)
            gains[l]=float(((move(r)-move(d))*contrast).sum()/max(1.e-15,(contrast**2).sum()))
        rows.append(dict(**t,base=estimates(x),target=estimates(y),patch=estimates(z),write_align=gains,
                     changed=a['answer']!=p['answer'],equals_donor=b['answer']==p['answer'],finish=p['finish']))
    (root/'scores.json').write_text(json.dumps(rows))
    summarize(rows)
def summarize(rows):
    f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    rng=np.random.default_rng(2217);metrics=[]
    tags=list(dict.fromkeys(r['kind'] for r in rows))
    for j,c in enumerate(S[1:]):
        top,bottom=axes[:,j]
        for m,tag in enumerate(tags):
            q=[t for t in rows if t['kind']==tag and t['pair']==c]
            ids=sorted(set(t['case'] for t in q));assert len(q)==2*len(ids)
            ratios=[]
            for l in [0,1]:
                def exact(i,condition):return next(t for t in q if t['case']==i and t['condition']==condition)
                # F00 failed, F11 clean. F01 failed context with clean last row and vice versa.
                F00,F11,F01,F10=np.array([[exact(i,c)['base'][l],exact(i,'clean')['base'][l],exact(i,c)['patch'][l],exact(i,'clean')['patch'][l]] for i in ids]).T
                gap=F11-F00;gain=((F01-F00)+(F11-F10))*.5
                effect=gain.sum()/gap.sum()
                ix=rng.integers(0,len(ids),(5000,len(ids)))
                interval=np.percentile(gain[ix].sum(1)/gap[ix].sum(1),[2.5,97.5])
                ratios.append(dict(head=l,units=len(ids),ids=ids,ratio=effect,ci=interval.tolist(),gap=gap.tolist(),effect=gain.tolist(),
                      interaction=(F11-F01-F10+F00).tolist()))
            r=ratios[0];metrics.append(dict(tag=tag,pair=c,scores=ratios))
            print(c,tag,len(ids),round(r['ratio'],3),np.round(r['ci'],3),'case alt',round(ratios[1]['ratio'],3))
            if tag.startswith('cut'):
                a=int(tag[3:]);ix=[72,76,78].index(a)
                top.bar(ix,r['ratio'],color='#68d2bd',label='Final prompt row' if ix==0 else None)
                top.bar(ix,1-r['ratio'],bottom=r['ratio'],color='#8e9ed8',label='Earlier context' if ix==0 else None)
                top.plot([ix,ix],r['ci'],color='white',lw=2)
            else:
                b=m-sum(t.startswith('cut') for t in tags)
                bottom.plot([b,b],r['ci'],color='#97aed8',lw=3);bottom.scatter(b,r['ratio'],color='#68d2bd')
                bottom.scatter(b+.11,ratios[1]['ratio'],color='#f7b674',marker='D')
        top.set(xticks=range(3),xticklabels=['Before 36','Before 38','Before 39'],title='Pending → clean' if j==0 else 'Wrong selection → clean',ylabel='Reciprocal contribution share',ylim=(-.08,1.2))
        top.legend(fontsize=8,ncols=2,loc='upper left')
        labels=[t for t in tags if not t.startswith('cut')]
        bottom.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Recovered fraction',title='Single update   ·   green lowercase, gold uppercase')
        bottom.axhline(0,ls=':',color='white',alpha=.7)
    publish('late-routes',f,dict(rows=rows,summary=metrics))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
