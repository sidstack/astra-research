"""Diagnostic comparability of decisions at three reasoning budgets."""
from experiments.screen import *
from tools.studio import publish,plt
def cost():
    args=[('pi-first',0),('pi-high',512),('pi-extended',1920)]
    runs={};f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    rows=[];names=[]
    for i,(tag,limit) in enumerate(args):
        cfg,rr=load_run(tag);stats=grade(tag);signature=[r['sha'] for r in rr]
        assert cfg['endpoint']=='resident' and cfg['model']==ID
        if i:assert signature==previous
        previous=signature
        rec=[]
        for r in rr:
            z=read(WORK/'runs'/tag/(r['sha']+'.json'))
            tokens=z['usage']['completion_tokens_details']['reasoning_tokens']
            rec.append(dict(case=r['sha'],family=r['family'],group=r['group'],hit=r['hit'],finish=r['finish'],tokens=tokens,
                capped=bool(limit and tokens>=limit),ms=z['ms'],pred=r['pred']))
        rows.append(rec)
        runs[tag]=dict(config=cfg,summary=stats,items=rec)
        print(tag,stats['overall'],sum(t['capped'] for t in rec))
        names.append(f'{limit} tokens' if limit else 'Off')
    fam=sorted(set(t['family'] for t in rows[0]));x=np.arange(len(fam))
    for j,rr in enumerate(rows):
        num=[sum(t['hit'] for t in rr if t['family']==k) for k in fam]
        axes[0,0].bar(x+(j-1)*.25,num,width=.23,label=names[j])
        print(names[j],dict(zip(fam,num)))
        if j:axes[0,1].bar(x+(j-1.5)*.35,[sum(t['capped'] for t in rr if t['family']==k) for k in fam],width=.32,label=names[j])
    for j,a in enumerate(axes[0]):
        a.set(xticks=x,xticklabels=fam,ylim=(0,10),title=['Correct of eight   ·   same images, questions and options','At or past reasoning budget   ·   eight each'][j])
        a.tick_params(axis='x',rotation=22,labelsize=9);a.legend(ncols=3,fontsize=8)
    a=axes[1,0]
    for j,r in enumerate(rows):
        tt=np.array([t['ms']/1000 for t in r])
        a.scatter(j+np.linspace(-.09,.09,len(tt)),tt,s=15,alpha=.75)
        a.bar(j,np.median(tt),color='#6798ba',width=.45,alpha=.5)
    a.set(xticks=range(3),xticklabels=names,ylabel='Seconds per request',title='Wall time   ·   bars show median')
    ax=axes[1,1]
    prev=np.array([t['hit'] for t in rows[0]])
    ordered=np.argsort([t['group'] for t in rows[0]],kind='stable')
    arr=np.array([[int(t['hit']) for t in rr] for rr in rows])[:,ordered]
    ax.imshow(arr,aspect='auto',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
    ax.set(yticks=range(3),yticklabels=names,xticks=range(0,56,4),xlabel='Same 56 decisions, grouped by quartet',title='Response consistency   ·   yellow is correct')
    for i in range(4,56,4):ax.axvline(i-.5,color='white',lw=.8,alpha=.6)
    publish('reasoning-budget',f,dict(runs=runs))
if __name__=='__main__':cost()
