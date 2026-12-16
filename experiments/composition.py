"""Quantify interactions between the two checkpoint substitutions. Factorial outcome only."""
from .screen import *
from tools.studio import publish,plt
def measure():
    tags=['stock','scr-swap_early','scr-swap_late','refbase']
    a,b=[set(e['key'] for e in artifact(t)['export']['edits']) for t in tags[1:3]]
    changed={k for k,t in tensor_info().items() if t[6]!=t[7]}
    assert not (a&b) and a|b==changed
    rr=[load_run(t+'-compass')[1]+load_run(t+'-bridge1')[1] for t in tags]
    assert all([r['sha'] for r in q]==[r['sha'] for r in rr[0]] for q in rr[1:])
    x=np.array([[r['hit'] for r in q] for q in rr],int)
    y=np.array([[r['pred'] for r in q] for q in rr])
    pairwise=(y[:,None]!=y[None,:]).sum(2)
    D=x[3]-x[2]-x[1]+x[0]
    fixed=(x[1:]-x[0])==1
    lost=(x[1:]-x[0])==-1
    print('correct',x.sum(1),'interaction',D.sum(),'overlap vs base',np.sum(fixed*fixed[-1],1),'lost',np.sum(lost*lost[-1],1))
    print('prediction differences',pairwise)
    group=[r['group'] for r in rr[0]]
    clustered=[int(D[np.array(group)==k].sum()) for k in sorted(set(group))]
    ci=np.percentile(np.random.default_rng(7401).choice(clustered,(10000,len(clustered))).sum(1),[2.5,97.5])
    names=['Pi','Base early','Base late','Base']
    f,axes=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    a=axes[0]
    for i,t in enumerate(['Late Pi','Late base']):
        a.plot(range(2),x[2*i:2*i+2].sum(1),'o-',lw=2,label=t)
    a.set(ylabel='Correct decisions',xticks=[0,1],xticklabels=['Early Pi','Early base'],ylim=(55,93),title='Two halves of full attention')
    a.legend(fontsize=9)
    for a,z,labels,title in [(axes[1],pairwise,names,'Different predictions'),(axes[2],fixed.astype(int)@fixed.T,names[1:],'Cases fixed in common')]:
        a.imshow(z,cmap='viridis',vmin=0)
        for i,j in np.ndindex(z.shape):a.text(j,i,str(z[i,j]),ha='center',va='center',color='white' if z[i,j]<z.max()*.55 else 'black')
        a.set(xticks=range(len(z)),xticklabels=labels,yticks=range(len(z)),yticklabels=labels,title=title)
        a.tick_params(axis='x',rotation=22)
    publish('checkpoint-composition',f,dict(tags=tags,correct=x.tolist(),pred=y.tolist(),hamming=pairwise.tolist(),gains=fixed.tolist(),losses=lost.tolist(),groups=group,interaction=int(D.sum()),cluster=clustered,ci=ci.tolist()))
if __name__=='__main__':measure()
