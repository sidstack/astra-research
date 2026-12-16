"""Preserve the raw locked development scores alongside paired evidence of state sensitivity."""
from .supp_eval import *
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from collections import Counter
LABEL=['Pi','Amplify','Bound','Orthogonal','Address']
COL=['#8ea7c5','#e79d62','#71d2bc','#c299ef','#71bded']
def state_response(sample):
    # Paired 0 -> 1 contrasts, decoder permutations undone. Missing answers never count as correct.
    counts=np.zeros((4,5),int)
    for x in sample:counts[x['condition'],x['dec']%5]+=1
    def one(q):
        assert len(q)==4 and sorted(r['condition'] for r in q)==[0,1,2,3]
        a=[r['dec'] for r in sorted(q,key=lambda r:r['condition'])]
        res=[]
        for bit in [1,0]:
            z=Counter()
            for i in range(4):
                if (i>>bit)&1:continue
                x,y=a[i],a[i+(1<<bit)]
                if -1 in (x,y):z['missing']+=1;continue
                u,v=(x>>bit)&1,(y>>bit)&1
                z['forward' if v>u else 'backward' if v<u else 'fixed']+=1
                z['cross']+=int((x>>(1-bit))%2!=(y>>(1-bit))%2)
            res.append(dict(z))
        return dict(layout=q[0]['layout'],app=q[0]['app'],choices=a,distinct=len(set(a)),selection=res[0],saved=res[1])
    out=[one([x for x in sample if x['layout']==i]) for i in range(12)]
    return dict(raw=out,constant=sum(r['distinct']==1 for r in out),confusion=counts.tolist(),
           **{k:dict(sum((Counter(x[k]) for x in out),Counter())) for k in ('selection','saved')})

def draw():
    source=OUT/'development.json';d=read(source)
    assert not d['validation'] and not d['final'] and not d['deployment']
    arms=[d['arms'][a] for a in NAMES]
    scores=[d['ref']['summary']]+[a['summary'] for a in arms]
    variations=[d['ref']['stock']]+[a['replication'] for a in arms]
    states=list(map(state_response,variations))
    orig=[arms[0]['dev']['before']]+[a['dev']['after'] for a in arms]
    guard=list(arms[0]['guard'])
    print('Locked developmental repeat',d['repeat'],d['secondary']['repeat']['net'])
    f,axes=plt.subplots(2,3,figsize=(16,8.5),layout='constrained')
    def bars(ax,table,cols,labels,total,ttl):
        for j,a in enumerate(table):
            v=[a[k] for k in cols]
            bars=ax.bar(np.arange(len(cols))+.16*(j-2),v,width=.155,color=COL[j],label=LABEL[j])
            ax.bar_label(bars,fontsize=8,padding=2)
        ax.set(xticks=range(len(cols)),xticklabels=labels,ylim=(0,total+3.5),title=ttl)
        ax.axhline(total,lw=.6,color='white',alpha=.4)
    bars(axes[0,0],orig,['success','saved','premature'],['Complete','Persisted','False done'],24,'Original six-action desktop   ·   /24')
    bars(axes[0,1],scores,['next','status','invalid'],['Next action','State class','Invalid action'],48,'New development layouts   ·   /48')
    bars(axes[0,2],scores,['status_selected','status_saved','perfect'],['Selection','Saved','Perfect\nquartets /12'],48,'State factors   ·   /48 screens')
    axes[0,1].legend(loc='lower center',bbox_to_anchor=(.5,1.09),ncols=5,fontsize=9)
    for j,a in enumerate(arms):
        for l,k in enumerate(('next','status')):
            p=a['changes'][k];x=2*j+l
            ax=axes[1,0];ax.vlines(x,*p['ci'],color=COL[j+1],lw=2)
            ax.scatter(x,p['net'],marker=['o','D'][l],color=COL[j+1],s=45)
            ax.text(x,p['ci'][1]+.35,f"+{p['gain']} −{p['loss']}",ha='center',fontsize=7)
    ax.set(xticks=[2*j+.5 for j in range(4)],xticklabels=LABEL[1:],ylabel='Net change vs Pi   ·   count',title='Action ● and state ◆   ·   layout bootstrap 95%')
    ax.axhline(0,lw=.7,color='white');ax.margins(y=.2)
    ax=axes[1,1]
    vals=np.array([[a['guard'][k]['after']-a['guard'][k]['before'] for k in guard] for a in arms])
    ax.imshow(vals,vmin=-max(2,np.max(np.abs(vals))),vmax=max(2,np.max(np.abs(vals))),cmap='BrBG',aspect='auto')
    for i,j in np.ndindex(vals.shape):
        e=arms[i]['guard'][guard[j]];ax.text(j,i,f"{e['after']}\n(+{len(e['gains'])} −{len(e['losses'])})",ha='center',va='center',color='#0c1521' if abs(vals[i,j])<=1 else 'white',fontsize=8)
    ax.set(yticks=range(4),yticklabels=LABEL[1:],xticks=range(len(guard)),xticklabels=[k.title()+'\n'+str(arms[0]['guard'][k]['before']) for k in guard],title='Preservation   ·   /16 and paired changes')
    ax.tick_params(axis='x',rotation=20,labelsize=8)
    ax=axes[1,2]
    for j,t in enumerate(orig):
        ax.plot([t['median'],t['p95']],[4-j]*2,color=COL[j],alpha=.6,lw=2)
        ax.scatter(t['median'],4-j,color=COL[j],s=42)
        ax.scatter(t['p95'],4-j,color=COL[j],s=42,marker='D')
    for k,thr in [('median',1.10),('p95',1.20)]:ax.axvline(thr*orig[0][k],c='#fee4b1',ls=':',alpha=.85)
    ax.set(yticks=range(5),yticklabels=LABEL[::-1],title='Turn latency   ·   median ● and p95 ◆',xlabel='Milliseconds   ·   dotted lines show ceilings')
    publish('supplemental-gates',f,dict(source=sha(source.read_bytes()),order=['pi']+list(NAMES),desktop=orig,replica=scores,states=states,
       guard=[t['guard'] for t in arms],flags=[t['flags'] for t in arms],changes=[t['changes'] for t in arms],secondary=d['secondary']))
    for lab,t,s in zip(LABEL,states,scores):print(lab,s,'fixed',t['constant'],t['selection'],t['saved'])
    fig,axs=plt.subplots(2,5,figsize=(16,9),height_ratios=[3,5])
    for j,u in enumerate(states):
        a=axs[0,j];cm=np.asarray(u['confusion'])
        a.imshow(cm,cmap='Blues',vmin=0,vmax=max(8,max(max(y) for t in states for y in t['confusion'])))
        for i,k in np.ndindex(cm.shape):a.text(k,i,str(cm[i,k]),ha='center',va='center',color='white' if cm[i,k]>=6 else '#0c1521')
        labels=['Right P','Right S','Wrong P','Wrong S']
        a.set(xticks=range(5),xticklabels=labels+['Invalid'],yticks=range(4),yticklabels=labels if j==0 else [],title=LABEL[j])
        a.tick_params(axis='x',rotation=40,labelsize=8)
        if not j:a.set_ylabel('True state')
        ax=axs[1,j];M=np.full((12,4),-1)
        for ix,lay in enumerate(sorted(u['raw'],key=lambda x:(x['app'],x['layout']))):
            for k,r in enumerate(lay['choices']):
                M[ix,k]=(r^k) if r>=0 else 4
        ax.imshow(M,cmap=ListedColormap(['#5ac6ac','#e09b51','#be92da','#fb7788','#52617f']),vmin=0,vmax=4,aspect='auto')
        ax.set(xticks=range(4),xticklabels=labels,yticks=range(12),yticklabels=list(range(0,12,2))+list(range(1,12,2)) if j==0 else [],
           title='Choice %d/%d   ·   Save %d/%d'%(u['selection'].get('forward',0),24,u['saved'].get('forward',0),24))
        ax.axhline(5.5,color='white',lw=1.5);ax.tick_params(axis='x',rotation=30,labelsize=8)
        ax.set_xticks(np.arange(.5,4,1),minor=True);ax.set_yticks(np.arange(.5,12,1),minor=True);ax.grid(which='minor',color='#172637',lw=1.5)
        if not j:ax.set_ylabel('Stamp above line   ·   Studio below')
    fig.subplots_adjust(top=.90,left=.065,right=.985,hspace=.47,bottom=.14,wspace=.22)
    fig.legend(handles=[Patch(color=c,label=k) for c,k in zip(['#5ac6ac','#e09b51','#be92da','#fb7788','#52617f'],['Both right','Save error','Selection error','Both wrong','Invalid'])],loc='lower center',ncols=5,bbox_to_anchor=(.5,.01),fontsize=9)
    fig.suptitle('Decoded state by true state   ·   P pending, S saved     /     Lower panels count correctly directed flips at fixed other factor')
    publish('state-errors',fig,dict(states=states,labels=LABEL,legend=labels,source=sha(source.read_bytes())))

if __name__=='__main__':draw()
