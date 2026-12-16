from .readtrace import *
from tools.studio import publish,plt
def causal():
 f,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
 m={}
 for j,part in enumerate(['c','b']):
    for k,kind in enumerate(['transfer','swap']):
        name=kind+'-'+part
        data=read(WORK/'trace'/name/'scores.json')
        tags=list(dict.fromkeys(r['kind'] for r in data));a=axes[j,k]
        vals=[];rates=[];summary=[]
        for tag in tags:
            rr=[r for r in data if r['kind']==tag];v=[r['aligned'] for r in rr if r['aligned'] is not None]
            changed=[r for r in rr if r['src']!=r['donor']]
            hits=sum(r['out']==r['donor'] for r in changed)
            if tag=='self':assert all(r['errA']==0 for r in rr)
            if tag=='whole':assert all(r['errB']==0 for r in rr)
            vals.append(v);rates.append(hits/len(changed))
            summary.append(dict(tag=tag,n=len(rr),nonzero=len(v),median=float(np.median(v)),switched=hits,eligible=len(changed),
                                q25=float(np.percentile(v,25)),q75=float(np.percentile(v,75))))
        m[name]=dict(summary=summary,data=data)
        a.axhline(0,color='#658492',ls=':');a.axhline(1,color='#658492',ls=':')
        a.boxplot(vals,showfliers=False,patch_artist=True,boxprops=dict(facecolor='#65c2af',edgecolor='#529080'),medianprops=dict(color='white',linewidth=2),whiskerprops=dict(color='#7c9dad'),capprops=dict(color='#7c9dad'))
        a.plot(np.arange(1,len(rates)+1),rates,'o-',color='#ffa15f',label='Transferred decision fraction',ms=4)
        a.set(xticks=np.arange(1,len(tags)+1),xticklabels=tags,title=('Compass' if not j else 'Bridge')+('   ·   image rows' if k==0 else '   ·   last prompt residual, HC index'),ylabel='Donor logit projection / switch rate')
        a.tick_params(axis='x',labelsize=8)
        if j==0 and k==0:a.legend(fontsize=8)
 publish('causal',f,m)
if __name__=='__main__':causal()
