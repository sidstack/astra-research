"""Plot the locked original screen and matched decision gates with selection-aware caveats."""
from .screen import *
from tools.studio import publish,plt
def screens():
    q=read(WORK/'screen.json');assert q==collect()
    arms=q['rows'];names=[r['arm'].replace('_',' ') for r in arms]
    score=np.array([r['compass']['by_group']+r['bridge1']['by_group'] for r in arms])
    assert score.shape==(12,42)
    # Same layout signs across arms. Conditional descriptive reference, not a selective inference proof.
    rng=np.random.default_rng(41382)
    signs=rng.choice([-1,1],(100000,42))
    null=signs@score.T;stat=score.sum(-1)
    ref=dict(observed=stat.tolist(),raw=((1+np.sum(abs(null)>=abs(stat),axis=0))/100001).tolist(),
          maximum=((1+np.sum(np.max(abs(null),axis=1)[:,None]>=abs(stat),axis=0))/100001).tolist())
    print('max contrast',stat.max(),'tail',min(ref['maximum']))
    q['conditional_null']=ref
    fam=sorted(arms[0]['compass']['family'])+sorted(arms[0]['bridge1']['family'])
    r=np.array([[t[d]['family'][k]['net'] for d in ('compass','bridge1') for k in sorted(t[d]['family'])] for t in arms])
    f,ax=plt.subplots(1,3,figsize=(16,7),layout='constrained',gridspec_kw=dict(width_ratios=[1.1,1.1,2.05]))
    iy=np.arange(len(arms))
    ax[0].barh(iy,[t['fixed'] for t in arms],color='#67ccbc',label='Fixed')
    ax[0].barh(iy,[-t['lost'] for t in arms],color='#ee9f7d',label='Lost')
    ax[0].set(title='Compared with unchanged Pi',xlabel='Cases out of 168',yticks=iy,yticklabels=names)
    ax[0].legend(ncols=2,fontsize=8,loc='lower left',bbox_to_anchor=(0,1.05))
    for j,t in enumerate(arms):
        ax[1].plot(np.array(t['ci'])*168,[j,j],color='#8ca5bf',lw=2)
        color='#ffcc79' if t['arm'] in q['promote'] else '#7dd8c6'
        ax[1].scatter(t['net'],j,color=color,s=42,zorder=3)
        ax[1].text(t['net'],j-.22,f"{t['net']:+d}",ha='center',va='bottom',fontsize=8)
    ax[1].set(title='Net correct   ·   gold advances',yticks=[],xlabel='95% quartet bootstrap   ·   unadjusted')
    pic=ax[2].imshow(r,cmap='BrBG',interpolation='nearest',aspect='auto',vmin=-max(abs(r.ravel())),vmax=max(abs(r.ravel())))
    for i,j in np.ndindex(r.shape):
        v=r[i,j];ax[2].text(j,i,str(v) if v else '·',ha='center',va='center',color='#132537' if abs(v)<=.7*max(abs(r.ravel())) else 'white',fontsize=9)
    ax[2].set(xticks=range(len(fam)),xticklabels=fam,yticks=[],title='Family differences    ·    8 or 16 items')
    ax[2].axvline(6.5,lw=1.5,color='#101722');ax[2].tick_params(axis='x',rotation=66,labelsize=9)
    for a in ax:
        a.set_ylim(len(arms)-.45,-.68)
        if a!=ax[2]:a.axvline(0,color='white',alpha=.5,lw=.9)
        for k in [1.5,3.5,5.5,7.5,9.5]:a.axhline(k,color='#678294',alpha=.45,lw=.8)
    publish('screen',f,q)
def decision_plot():
    q=read(WORK/'original-decision.json')
    if not q['arms']:return
    tags=['stock','roundtrip','refbase']+[x['tag'] for x in q['arms']]
    names=['Pi','No-op','Base']+[x['arm'].replace('_',' ') for x in q['arms']]
    rows=[];keys=['coding','generation','reasoning','language','grounding','tools']
    for tag in tags:
        ep=episodes(tag+'-dev')
        v=guard(tag+'-preserve');v.update(generation=tests(tag+'-codecheck').get('pass',0))
        rows.append(dict(arm=tag,guard=v,repeat=grade(tag+'-repeat'),desktop=summary(ep),episodes=ep))
    f,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
    x=np.arange(len(rows))
    a=axes[0,0]
    for i,k in enumerate(['saved','success','premature']):
        y=[r['desktop'][k] for r in rows]
        a.bar(x+(i-1)*.26,y,width=.25,label=k,color=['#7697d0','#65d1bd','#f7a77f'][i])
        for j,v in enumerate(y):a.text(x[j]+(i-1)*.26,v+.25,str(v),ha='center',fontsize=8)
    a.set(title='Desktop outcome   ·   24 development tasks',ylim=(0,28),xticks=x,xticklabels=names);a.legend(fontsize=8,ncols=3)
    for j,k in enumerate(['median','p95']):
        a=axes[0,1]
        y=[r['desktop'][k] for r in rows]
        a.plot(x,y,'o-',label=k);a.axhline(y[0]*(1.1 if not j else 1.2),alpha=.7,ls=':')
        a.set(title='Request latency   ·   dotted limits',xticks=x,xticklabels=names,ylabel='ms')
    a.legend()
    a=axes[1,0];z=np.array([[r['guard'][k] for k in keys] for r in rows])
    a.imshow(z-z[:1],cmap='BrBG',vmin=-3,vmax=3,aspect='auto')
    for i,j in np.ndindex(z.shape):a.text(j,i,str(z[i,j]),color='#132537' if abs(z[i,j]-z[0,j])<2 else 'white',ha='center',va='center')
    a.set(title='Preservation counts   ·   16 per category',xticks=range(len(keys)),xticklabels=keys,yticks=x,yticklabels=names)
    a=axes[1,1];t=np.array([r['repeat']['overall']['correct'] for r in rows])
    a.bar(x,t,color=['#68cdbf' if v>=t[0]-.02*168 else '#ef9a7a' for v in t])
    for i,v in enumerate(t):a.text(i,v+.7,str(v),ha='center')
    a.axhline(t[0]-.02*168,ls=':',color='white');a.set(xticks=x,xticklabels=names,ylim=(0,max(t)+8),title='Repeat decisions   ·   168 items')
    for a in axes.flat:a.tick_params(axis='x',rotation=24,labelsize=9)
    publish('dev-gates',f,dict(rows=rows,decision=q))
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
