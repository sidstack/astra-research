from .metrics import *
from tools.studio import publish,plt,np,Image
from .paired import families
from matplotlib.patches import Circle
def ui():
    names=['dev','syntax','example','schema','compact','format','review']
    stats={k:summary(episodes('live-'+k)) for k in names}
    rep={}
    for key in ['strict','format','review']:
        rr=read(WORK/'repair'/('resume-'+key)/'summary.json')
        rep[key]={}
        for state in ['clean','pending','wrong']:
            rows=[r for r in rr if r['condition']==state]
            rep[key][state]={k:sum(r[k] for r in rows) for k in ['success','correct','accept','premature','invalid','steps']}
    f,axes=plt.subplots(2,2,figsize=(13,7.7),layout='constrained')
    y=np.arange(len(names));names2=['Strict','Syntax','Example','Object','Array','Format','Review']
    for i,(field,label,col) in enumerate(zip(['saved','success','premature'],['Saved','Saved + done','False done'],['#89b2ef','#74ebc3','#fa956d'])):
        axes[0,0].barh(y+(i-1)*.24,[r[field] for r in stats.values()],height=.22,color=col,label=label)
    axes[0,0].set(yticks=y,yticklabels=names2,xlim=(0,26),title='Application outcomes   ·   24 trials per arm')
    axes[0,0].invert_yaxis();axes[0,0].legend(loc='upper right',fontsize=8)
    for i,(field,col) in enumerate(zip(['median','p95'],['#74ebc3','#89b2ef'])):
        axes[0,1].barh(y+i*.34,[r[field] for r in stats.values()],height=.3,color=col,label=field)
    axes[0,1].set(yticks=y,yticklabels=names2,title='Per action HTTP time   ·   ms');axes[0,1].invert_yaxis();axes[0,1].legend()
    for i,(key,r) in enumerate(rep.items()):
        ax=axes[1,0];ax.bar(np.arange(3)+i*.26,[s['success'] for s in r.values()],width=.24,label=key)
    ax.legend(loc='upper left',fontsize=8);ax.set(ylim=(0,32),xticks=np.arange(3)+.26,xticklabels=['Already correct','Unsaved','Wrong saved'],title='Resuming work   ·   saved correctly and done / 24')
    ax=axes[1,1]
    p=WORK/'repair/resume-review/0-wrong'
    steps=read(p/'actions.json');ax.imshow(Image.open(p/'0.png'));ax.axis('off')
    for i,s in enumerate(steps):
        if s['xy']:
            x,y=s['xy'];ax.add_patch(Circle((x,y),28,facecolor='#b3293d',edgecolor='white',alpha=.92))
            ax.text(x,y,str(i+1),ha='center',va='center',color='white',weight='bold')
    ax.set_title('Wrong save   ·   actual review clicks on first frame')
    publish('interfaces',f,dict(stats=stats,repair=rep,steps=steps,paired=paired('live-format','live-review')))
def visual():
    sets=['pi-bridge0','pi-bridge1','pi-bridge-deep']
    f,ax=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    scores={};labels=['Large / direct','Challenge','Challenge + high']
    for i,name in enumerate(sets):
        g=grade(name);suffix='0' if i==0 else '1'
        scores[name]=g
        for j,field in enumerate(['correct','complete','constant']):
            ax[j].barh(np.arange(7)+(i-1)*.25,[g[k+suffix][field] for k in families],height=.23,label=labels[i],color=['#64deb6','#efb16a','#88a9f7'][i])
    for j,a in enumerate(ax):
        a.set(yticks=np.arange(7),yticklabels=families if j==0 else ['']*7,title=['Correct   /   16','Perfect quartets   /   4','Constant quartets   /   4'][j])
        a.invert_yaxis()
        if j==0:a.axvline(4,color='white',ls=':',lw=1)
        if j==2:a.legend(loc='lower right',fontsize=8)
    publish('separation',f,scores)
def patterns():
    f,ax=plt.subplots(1,4,figsize=(13,7.1),layout='constrained')
    evidence={}
    for a,name in zip(ax,['pi-first','pi-high','pi-repeat','pi-bridge1']):
        cfg,rr=load_run(name);rr.sort(key=lambda x:(x['group'],x['answer']))
        scores=np.array([r['pred'] for r in rr]).reshape(-1,4)
        hit=scores==np.arange(4)[None,:]
        a.imshow(hit,cmap='winter',vmin=-.2,vmax=1.3,aspect='auto')
        for i,j in np.ndindex(scores.shape):a.text(j,i,str(scores[i,j]),ha='center',va='center',fontsize=7,color='black' if hit[i,j] else 'white')
        groups=[r['group'] for r in rr[::4]]
        a.set(xticks=range(4),yticks=range(len(groups)),yticklabels=groups,title=name,xlabel='Correct label')
        a.tick_params(labelsize=7)
        evidence[name]=dict(config=cfg,groups=groups,preds=scores.tolist(),score=grade(name))
    publish('patterns',f,evidence)
if __name__=='__main__':
    for s in sys.argv[1:]:globals()[s]()
