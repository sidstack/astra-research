"""Trace a command-specific attention ratio, reconstruction checks, and paired control failures."""
from .action_figures import *
ROUTES=['cut72','cut76','cut78','write73','write75','write77','state73','gate73','state77','gate77','head73','orth73','head77','orth77']
TAGS=['h72','h76','h78','GDN 36','GDN 37','GDN 38','State 36','Gate 36','State 38','Gate 38','36 / 9','Orth. 36','38 / 12','Orth. 38']
COMP=['Choice between words','Total mass on both','Rest of attention','Output gate','Remaining error']
def route():
    d=read(WORK/'command-route-summary.json');d=sorted(d,key=lambda r:ROUTES.index(r['kind']))
    f,A=plt.subplots(1,3,figsize=(15,7.9),layout='constrained',width_ratios=[1,1.33,1])
    y=np.arange(len(d));h=3
    for a,title in zip(A,['Query  →  cue ratio','What changes the measured head write?','Final preference']):
        for v in (2.5,5.5,9.5):a.axhline(v,lw=.6,alpha=.34,color='white',ls='--')
        a.set(yticks=y,yticklabels=TAGS if a is A[0] else [],ylim=(len(d)+.75,-.5),title=title)
        a.axvline(0,alpha=.45,c='white')
    for j,key in enumerate(['query','measured']):
        a=A[j*2];m=h if j==0 else 0
        shift=np.array([v[key][m] for v in d])
        a.barh(y,shift,color=palette[j],alpha=.65,height=.54)
        for i,sign in enumerate([1,-1]):
            w=[np.mean([r[key][m] for r in t['by'] if r['direction']==sign]) for t in d]
            a.scatter(w,y+(.08 if sign>0 else -.08),s=23,marker=['o','v'][i],color='white' if i==0 else palette[2],zorder=3,
                      label=['Correct in','Correct out  ·  reversed sign'][i])
        if j==0:a.legend(loc='lower right',fontsize=8)
        a.set_xlabel(['Δ log attention ratio  ·  39 / 3','Δ identity  ·  final logits'][j])
    a=A[1];t=np.stack([r['terms'] for r in d])[:,:,h,0];q=np.stack([r['actual'] for r in d])[:,h,0]
    positive=np.zeros(len(q));negative=positive.copy()
    assert np.allclose(t.sum(1),q)
    for j,v in enumerate(t.T):
        a.barh(y,v,left=np.where(v<0,negative,positive),color=palette[j],height=.66,label=COMP[j])
        positive+=np.maximum(v,0)
        negative+=np.minimum(v,0)
    a.scatter(q,y,color='white',marker='|',s=69,label='Actual code',zorder=3)
    a.legend(loc='lower right',fontsize=8)
    a.set_xlabel('Δ identity  ·  39 / 3 at common final gain')
    f.suptitle('From late state to the command    /    reciprocal live swaps  ·  12 layouts through GDN 38, then 8 disjoint layouts')
    publish('command-routing',f,dict(rows=d,labels=TAGS,steps=COMP,raw=link('command-route.json')))
def compare():
    T=read(WORK/'command-controls.json');a=np.array(T['difference']);z=T['summary']
    f,A=plt.subplots(1,3,figsize=(14.8,5.55),layout='constrained')
    for j,h in enumerate([3,19,32]):
        ax=A[j];ax.axvline(0,color='white',alpha=.5)
        for i in range(4):
            y=z[i][h]
            for b,app in enumerate(['shelf','wires']):
                v=a[i,np.array(T['apps'])==app,h]
                ax.scatter(v,i+np.linspace(-.18,.18,len(v))-.035+b*.07,s=18,color=palette[b],alpha=.9,label=app.title() if i==0 else None)
            ax.plot([y['low'],y['high']],[i,i],lw=1.8,c='white',zorder=2)
            ax.scatter(y['effect'],i,marker='D',s=35,color='white',zorder=3)
        names=['B36 state − gate','B38 state − gate','36/9 − random','38/12 − random']
        ax.set(yticks=range(4),yticklabels=[(name+'\n' if j==0 else '')+f"adj. {z[i][h]['adjusted']:.3f}" for i,name in enumerate(names)],
              ylim=(3.9,-.5),xlabel=['Change in log ratio','Direct logit change','Terminal logit change'][j],title=['Head 39 / 3   ·   fixed keys','Head 39 / 3   ·   measured identity','Final action identity'][j])
        if j==2:ax.legend(loc='lower right',fontsize=8,ncol=2)
    f.suptitle('One dot per layout    /    mean and 95% layout bootstrap  ·  descriptive common-sign correction across 132 comparisons')
    publish('command-controls',f,T)
def precision():
    T=read(WORK/'command-closure.json')
    selected=['cut78','write77','state77','head77','orth77']
    f,A=plt.subplots(1,3,figsize=(14.8,5.4),layout='constrained')
    ax=A[0]
    p=read(WORK/'phase-odds.json')
    v=abs(np.array([r['held'] for r in p]))
    ax.boxplot(v,positions=np.arange(16),showfliers=False,patch_artist=True,boxprops=dict(facecolor=palette[1],alpha=.8),medianprops=dict(color='white'))
    ax.scatter(range(16),v.max(0),s=11,c=palette[0])
    ax.set(xticks=range(0,16,2),xticklabels=range(0,16,2),xlabel='Head',ylabel='Absolute error in log ratio',title='Held rotary phase  ·  72 prompts')
    ax.ticklabel_format(style='sci',axis='y',scilimits=(0,0))
    for j,ix in enumerate([(0,1,2),(3,4)]):
        ax=A[j+1]
        for i in ix:
            t=next(r['by'][3] for r in T if r['kind']==selected[i])
            ax.scatter(t['conditional'],t['codes'],s=17,c=palette[i],label=TAGS[ROUTES.index(selected[i])]+f"    {t['relative']:.3f}",alpha=.8)
        l=min(*ax.get_xlim(),*ax.get_ylim());u=max(*ax.get_xlim(),*ax.get_ylim())
        ax.plot([l,u],[l,u],c='white',alpha=.57,ls='--')
        ax.set(xlim=(l,u),ylim=(l,u),xlabel='At original K,V  ·  actual gate input',ylabel='Measured coded write',title=['Full incoming state or update','Selected state head or matched random'][j])
        ax.legend(loc='upper left',fontsize=8,title='Relative error',title_fontsize=9)
    f.suptitle('Receiver checks    /    head 39 / 3 response to upstream swaps  ·  includes both directions')
    publish('command-replay',f,dict(checks=p,closure=T))
def edited():
    d=read(WORK/'command-edits.json')
    f,A=plt.subplots(2,2,figsize=(15,8.4),layout='constrained')
    for j,k in enumerate(['live','shift','measured','case']):
        a=A.flat[j]
        terms=[]
        for idx,arm in enumerate(ARMS_EDIT):
            T=[r for r in d if r['arm']==arm]
            if k=='measured' and arm=='address':continue
            if k=='live':y=[r['live'][0] for r in T]
            elif k=='case':y=[r['live'][1] for r in T]
            elif k=='shift':y=[r[k][3] for r in T]
            else:y=[r[k][3][0] for r in T]
            terms.append(y)
            if k=='shift' and arm=='address':
                terms.append([r['log'][3] for r in T])
            labels=[r['app'].title()+'\n'+r['condition'] for r in T]
        a.set_xticks(range(len(labels)),labels,fontsize=8.3)
        t=np.array(terms)
        im=a.imshow(t,cmap='RdBu_r',aspect='auto',vmin=-abs(t).max(),vmax=abs(t).max())
        for (m,n),v in np.ndenumerate(t):
            a.text(n,m,f'{v:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(v)>.56*abs(t).max() else '#102235')
        for x in [2.5,5.5,7.5]:a.axvline(x,c='#081b2a',lw=1)
        a.set(yticks=range(len(t)),yticklabels=['Amp','Bound','Sham','Address','Address live'][:len(t)],
                title=['Action identity  ·  final','39 / 3   ·  log ratio at fixed K and observed address replay','39 / 3   ·  identity from measured coded write','Lowercase preference  ·  final'][j])
    f.suptitle('The same ten inputs    /    each existing edit minus stock  ·  log units, scales separate per panel')
    publish('command-edits',f,dict(rows=d))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
