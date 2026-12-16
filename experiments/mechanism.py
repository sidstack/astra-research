"""Signed readout decomposition and branch mediation on the 24 paired dev cases."""
from .writeread import *
def ci(values,rng,den=None):
    x=np.asarray(values)
    ix=rng.integers(0,len(x),(5000,len(x)))
    n=x[ix].mean(1)
    if den is not None:n=n/np.asarray(den)[ix].mean(1)
    return np.percentile(n,[2.5,97.5],axis=0)
def writes():
    rng=np.random.default_rng(82021)
    data=read(WORK/'trace/desk-writer/write.json')
    m=data['pairs']
    f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained',gridspec_kw=dict(width_ratios=[2.15,1]))
    colors=['#ffb476','#7adac7']
    h=np.arange(81)
    for j,r in enumerate(m):
        a=np.array(r['direct']);b=np.array(r['modulation']);p=np.array(r['patch'])
        gap=np.array(r['actual']);aa=a.mean(0);bb=b.mean(0)
        left,right=axes[j]
        left.axhline(0,color='white',lw=.8,alpha=.4)
        left.bar(h/2,aa,width=.42,color=colors[j],label='Residual updates')
        left.plot(h/2,bb,'.-',ms=3,color='#9eb1d9',label='Change of final readout')
        chosen=[73,77,79,80]
        t=aa[chosen].sum()/gap.mean()
        left.set(title=('Clean vs pending' if not j else 'Clean vs saved wrong')+f'    ·    four updates carry {t*100:.0f}% of mean action gap',
                 xlabel='Boundary after each update   ·   half steps follow attention or recurrence',ylabel='Signed done − click contribution')
        left.set_xlim(-.5,41)
        left.legend(loc='upper left',fontsize=9)
        low,high=ci(p[:,chosen],rng)
        yy=np.arange(len(chosen))
        right.barh(yy-.15,aa[chosen],color=colors[j],height=.27,label='Direct term')
        right.barh(yy+.15,p[:,chosen].mean(0),color='#8da4d2',height=.27,label='Substituted update')
        for k in yy:right.plot([low[k],high[k]],[k+.15,k+.15],lw=1.5,color='white')
        right.set(title='Substitute at final read   ·   later writes fixed',xlabel='Mean logit effect   ·   95% case bootstrap',
            yticks=yy,yticklabels=['GDN 36','GDN 38','Full attn 39','FFN 39'])
        right.set_xlim(-.1,3.25);right.set_ylim(-.45,4.25);right.legend(ncols=2,fontsize=8,loc='upper left')
        r.update(chosen=chosen,direct_share=t,patch_bounds=[low.tolist(),high.tolist()],share_ci=ci(a[:,chosen].sum(1),rng,gap).tolist())
    publish('write-accounting',f,data)
def paths():
    rng=np.random.default_rng(14308)
    data=read(WORK/'trace/headtest/scores.json')
    f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    stats=[]
    for j,c in enumerate(S[1:]):
        ax=axes[0,j];a=axes[1,j]
        tags=['self','random','goal','chosen','both','all23','relation','all31']
        for k,tag in enumerate(tags):
            q=[r for r in data if r['pair']==c and r['kind']==tag]
            ids=sorted(set(r['case'] for r in q));assert len(ids)==12
            # Both directions belong to one layout. Do not double-count bootstrap units.
            def paired(key):return np.stack([np.mean([r[key] for r in q if r['case']==i],0) for i in ids])
            vals=paired('align')
            effect=paired('change');gap=paired('gap');ratio=effect.sum()/gap.sum()
            lo,hi=ci(effect,rng,gap)
            m=vals.mean(0)
            if tag in ['all23','all31','goal','relation','random']:
                ax.plot(np.arange(81)/2,m,lw=1.7,label=tag)
            a.plot([lo,hi],[k,k],lw=2,color='#a8bde7')
            a.scatter(ratio,k,color='#7ae1c9',s=28)
            stats.append(dict(contrast=c,tag=tag,m=m.tolist(),interval=[lo,hi],ratio=ratio,change=effect.tolist(),gap=gap.tolist(),cases=ids))
        ax.set(ylabel='Projection onto donor difference',title=('Save status' if not j else 'Goal match')+'   ·   subsequent last-position reads',xlim=(22,40.1),ylim=(-.035,.29),xlabel='Block')
        ax.axhline(0,lw=.8,color='white',alpha=.5);ax.legend(fontsize=8,ncols=3)
        a.set(yticks=range(8),yticklabels=tags,title='Final action preference   ·   reciprocal swaps, 12 layouts',xlabel='Recovered fraction   ·   95% layout bootstrap',xlim=(-.3,.3));a.invert_yaxis()
        a.axvline(0,lw=.8,color='white',alpha=.5)
    publish('head-mediation',f,dict(rows=data,stats=stats))
def temperatures():
    rng=np.random.default_rng(12)
    f,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    evidence={'raw':{},'summary':[]}
    for arm in ['temp','cand']:
        data=[]
        for ds in ['compass','bridge1']:
            rows=read(WORK/'trace'/(arm+'-'+ds)/'scores.json')
            evidence['raw'][arm+'-'+ds]=rows;data.extend(rows)
        for kind in dict.fromkeys(t['kind'] for t in data):
            rr=[r for r in data if r['kind']==kind]
            assert len(rr)==56
            groups=sorted({r['group'] for r in rr})
            assert len(groups)==14
            score=np.array([sum(t['net'] for t in rr if t['group']==g) for g in groups])
            p=np.array([np.mean([t['effect'] for t in rr if t['group']==g]) for g in groups])
            row=dict(sample=arm,tag=kind,block=rr[0]['block'],gain=rr[0]['gain'],n=len(rr),net=int(score.sum()),mean=float(p.mean()),
                switches=sum(t['before']!=t['after'] for t in rr),lohi=ci(p,rng).tolist(),score_ci=(ci(score,rng)*14).tolist())
            evidence['summary'].append(row)
    qs=[r for r in evidence['summary'] if r['gain']!=100]
    for j,r in enumerate(qs):
        x=1 if r['gain']==125 else -1
        c='#7ae1c9' if x==1 else '#ffb476'
        for ax,key,ii in zip(axes,['net','mean'],['score_ci','lohi']):
            ax.plot(r[ii],[j,j],lw=2,color='#778ea0')
            ax.scatter(r[key],j,color=c,s=44)
    for a in axes:
        a.axvline(0,color='white',lw=.9,alpha=.7)
        a.axhline(9.5,color='white',ls=':',alpha=.75)
        a.set(yticks=range(len(qs)),yticklabels=[('Group 0' if t['sample']=='temp' else 'Group 1')+f"   ·   B{t['block']}  ×{t['gain']/100:.2f}" for t in qs])
        a.invert_yaxis()
    axes[0].set(title='Last-query intervention   ·   net correct of 56',xlabel='Difference with 95% quartet bootstrap')
    axes[1].set(title='Target logit shift relative to four-choice mean',xlabel='Logits with 95% quartet bootstrap')
    publish('query-effects',f,evidence)
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
