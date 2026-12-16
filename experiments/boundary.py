"""Do gains reflect changing unstable near-ties? Compare all locked screens, including both intervention signs."""
from .screen import *
from .readtrace import load,head
from tools.studio import publish,plt
def main():
    q=read(WORK/'screen.json')
    assert q==collect()
    rr=[q['controls'][0]]+q['rows']
    labs=[t['arm'] for t in rr]
    z=[];target=[];groups=[];fams=[];signatures=[]
    for ds,s in [('compass','c'),('bridge1','b')]:
        for i,r in enumerate(manifest(ds)[2]):
            a,x,d=load('flow-'+s,i)
            v=x[-1]@head().T
            assert a['ref']==[ds,r['sha']] and int(v.argmax())==a['pred']
            target.append(r['answer']);groups.append(r['group']);fams.append(r['family']);signatures.append(r['sha'])
            z.append(v)
    z=np.stack(z);target=np.asarray(target);groups=np.asarray(groups)
    margin=np.diff(np.sort(-z,axis=1)[:,:2]).ravel()
    assert np.all(margin>=0)
    y=[];support=[]
    for t in rr:
        data=[r for ds in ['compass','bridge1'] for r in load_run(t['tag']+'-'+ds)[1]]
        assert [r['sha'] for r in data]==signatures
        y.append([r['pred'] for r in data])
        support.append({k:sum(t[ds][k] for ds in ('compass','bridge1')) for k in ('constant','complete','invalid')})
    y=np.asarray(y);assert np.array_equal(y[0],z.argmax(1))
    hit=y==target
    delta=(hit.astype(int)-hit[0].astype(int))
    switch=(y!=y[0])[1:]
    quartiles=np.array_split(margin.argsort(),4)
    details=[]
    for ix in quartiles:
        aux=switch[:,ix]
        details.append(dict(n=len(ix),min=float(margin[ix].min()),max=float(margin[ix].max()),correct=int(hit[0,ix].sum()),
            any=int(aux.any(0).sum()),mean=aux.sum(0).mean(),change=delta[:,ix].sum(1).tolist()))
    pairs=[]
    for j in [1,3,5,7,11]:
        l,r=y[j:j+2]
        pairs.append(dict(pair=labs[j].split('_')[0],plus=int(delta[j+1].sum()),minus=int(delta[j].sum()),
                  equal_shift=int(((l==r)&(l!=y[0])).sum()),any_shift=int(((l!=y[0])|(r!=y[0])).sum()),
                  correct_both=int(((l==r)&(l==target)&~hit[0]).sum())))
    f,ax=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    a=ax[0,0]
    for p,col,lab in [(1,'#69c9bf','Pi correct'),(0,'#f2ad7e','Pi error')]:
        ix=hit[0]==p
        a.scatter(margin[ix],switch[:,ix].sum(0)+np.random.default_rng(30131).normal(0,.08,ix.sum()),label=lab,s=21,color=col,alpha=.8)
    a.set(xlabel='First minus second logit in Pi',ylabel='Number of edits switching choice',title='Twelve weight changes on identical inputs',ylim=(-.5,12.5));a.legend(fontsize=9)
    a=ax[0,1]
    for j,k in enumerate(['constant','complete']):
        a.bar(np.arange(13)+(j-.5)*.4,[s[k] for s in support],width=.39,label=k,color=['#eea67b','#6bcabf'][j])
    a.set(xticks=range(13),xticklabels=labs,title='Balanced quartets   ·   42 per model',ylabel='Quartets');a.legend(ncols=2,fontsize=9);a.tick_params(axis='x',rotation=44,labelsize=8)
    a=ax[1,0]
    d=np.array([r['change'][1:] for r in details])
    v=abs(d).max();a.imshow(d,cmap='BrBG',vmin=-v,vmax=v,aspect='auto')
    for i,j in np.ndindex(d.shape):
        a.text(j,i,f'{d[i,j]:+d}',ha='center',va='center',color='#132537' if abs(d[i,j])<.7*v else 'white',fontsize=9)
    a.set(yticks=range(4),yticklabels=[f"{q['min']:.2f} – {q['max']:.2f}" for q in details],ylabel='Pi logit margin',xticks=range(12),xticklabels=labs[1:],title='Net change by Pi margin   ·   42 cases per row')
    a.tick_params(axis='x',rotation=40,labelsize=8)
    a=ax[1,1];i=np.arange(len(pairs))
    for k,l,c in [('any_shift','Either changes Pi','#749dd7'),('equal_shift','Same new answer','#f3b481'),('correct_both','Same fix','#74d1bf')]:
        a.bar(i,[r[k] for r in pairs],label=l,color=c)
    a.set(xticks=i,xticklabels=[r['pair'] for r in pairs],ylabel='Decisions',title='Response common to both edit directions');a.legend(fontsize=8)
    data=dict(scores=z.tolist(),answers=target.tolist(),groups=groups.tolist(),families=fams,arms=labs,predictions=y.tolist(),quartets=support,quartiles=details,pairs=pairs)
    print('quartiles',details);print('paired',pairs);print('quartets',list(zip(labs,support)))
    publish('boundary',f,data)
if __name__=='__main__':main()
