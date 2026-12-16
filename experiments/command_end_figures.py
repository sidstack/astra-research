"""Inspect the fixed weight functional, angular controls, and the late choice-versus-case tradeoff."""
from .command_linear import *
from .command_last import STEPS
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
NAMES=['Shelf  ·  12','Wires  ·  12','Stamp  ·  6','Studio  ·  6','Reordered  ·  6','Reminder  ·  24','Other goal  ·  24','Both goals  ·  24']
def linear():
    T=read(WORK/'command-linear-summary.json');D=read(WORK/'command-linear.json')
    f,A=plt.subplots(1,3,figsize=(15.65,6.2),layout='constrained',width_ratios=[1,1.16,1.13])
    a=A[0]
    Y=np.array(T['scores'])
    for j,name in enumerate(PANELS[:6]):
        pick=selected(D,name)
        x=Y[pick]
        a.scatter(x[:,0],x[:,4],s=14,label=name.title(),c=palette[j],alpha=.76)
    a.plot([-8,8],[-8,8],ls='--',lw=.8,c='white',alpha=.45)
    a.set(xlabel='Measured log attention ratio',ylabel='Fixed direction, same Q normalization',title='Block 39 / 3   ·   one Shelf direction')
    a.legend(ncols=2,loc='lower right',fontsize=8)
    a=A[1]
    for i,v in enumerate(T['entries']):
        for j,key in enumerate([0,4,8]):
            p=v['metrics'];s=p['order'][key]/p['n'];t=p['separate'][key]/p['n']
            a.barh(i+.235*(j-1),s,height=.195,color=palette[j],alpha=.55)
            a.scatter(t,i+.235*(j-1),c='white',s=12,zorder=3)
    a.set(yticks=range(len(NAMES)),yticklabels=NAMES,xlim=(-.01,1.04),ylim=(8.4,-.6),xlabel='Fraction of layouts',title='Ordered  ·  white at separated by zero')
    a.legend(handles=[Patch(fc=palette[k],label=s) for k,s in enumerate(['Observed','Fixed','Output at h78'])],ncol=3,loc='lower center',fontsize=8)
    a=A[2]
    for i,v in enumerate(T['entries']):
        x=np.array(v['terms'])
        for k in range(3):
            a.scatter(x[:,k].mean(),i+.17*(k-1),color=palette[k],s=20,zorder=3)
            a.hlines(i+.17*(k-1),*np.percentile(x[:,k],[20,80]),lw=.92,color=palette[k])
    a.axvline(0,color='white',alpha=.3)
    a.set(yticks=range(len(NAMES)),yticklabels=[],ylim=(8.4,-.6),xlabel='Correct saved − other  ·  mean and 20–80%',title='Which term moves within a goal?')
    a.legend(handles=[Patch(fc=palette[k],label=s) for k,s in enumerate(['Input','Key + phase','RMS'])],loc='lower right',ncol=3,fontsize=8)
    f.suptitle('Command preference    /    held input direction from the Q weights and 36 observations of two instruction keys')
    publish('command-linear',f,dict(observations=D,summary=T,source=sha((WORK/'command-linear.npz').read_bytes())))
def controls():
    T=read(WORK/'command-linear-summary.json');C=read(WORK/'command-trajectory.json')
    f,A=plt.subplots(1,3,figsize=(15.6,5.72),layout='constrained',width_ratios=[.95,1.2,1.2])
    a=A[0]
    for i,v in enumerate(T['entries']):
        for j,(k,h) in enumerate([('ctrl',64),('heads',16)]):
            u=np.array(v[k]['order'])/v[k]['n']
            y,count=np.unique(u,return_counts=True)
            a.scatter(y,np.full(len(y),i+(.5-j)*.245),s=count*215/h,c=palette[j],alpha=.73)
        a.scatter(v['metrics']['order'][4]/v['metrics']['n'],i,marker='|',color='white',s=85)
    a.set(yticks=range(8),yticklabels=NAMES,ylim=(8.5,-.55),xlabel='Ordered   ·   size by fraction',title='Other directions also carry signal')
    a.legend(handles=[Patch(fc=palette[0],label='64 controls'),Patch(fc=palette[1],label='16 heads'),Line2D([],[],marker='|',ls='',color='white',label='39 / 3')],ncol=3,fontsize=8,loc='lower center')
    for j,S in enumerate([['shelf','wires','crossed'],['stamp','studio','studio reversed']]):
        a=A[j+1]
        for k,s in enumerate(S):
            g=C[s];v=np.array(g['order'])[:,3]/g['n'];a.plot(v,color=palette[k],label=s.title(),lw=1.6)
            a.scatter(78,v[78],s=23,color=palette[k])
        a.axvline(78,lw=.7,ls='--',c='white')
        a.set(ylim=(-.25,1.06),xlim=(0,80),xticks=range(0,81,10),yticks=np.linspace(0,1,5),xlabel='Intermediate read  ·  input to Q at 78',
               title=['Original  ·  fixed raw projection','New  ·  fixed raw projection'][j])
        a.legend(loc='lower right',ncol=2,fontsize=8)
    f.suptitle('Earlier decodability    /    the final query function is only actually applied at h78')
    publish('command-trajectory',f,dict(data=C,reference=T))
def ffn():
    D=read(WORK/'command-ffn.json')
    O=read(WORK/'command-ffn-edits.json')
    f,A=plt.subplots(2,3,figsize=(15.4,8.2),layout='constrained',width_ratios=[1.19,1.1,1])
    names=['h78 swap','GDN 36','GDN 38','Attention 39','FFN 39']
    items=['cut78','write73','write77','write79','write80']
    for j,target in enumerate(['Completion identity','Lowercase']):
        a=A[j,0];x=np.arange(5)
        t=np.stack([np.stack([r['pieces'] for r in D if r['kind']==k]) for k in items])
        for m,label in enumerate(['Through h78','Attn 39','FFN 39','Final mix + drift']):
            y=t[:,:,m,j] if m!=3 else t[:,:,m:,j].sum(2)
            a.bar(x+(m-1.5)*.19,y.mean(1),width=.18,color=palette[m],label=label)
        a.set(xticks=x,xticklabels=names,ylabel='Terminal logit units',title=target+'   ·   48 oriented differences')
        a.tick_params(axis='x',labelrotation=20,labelsize=8.75)
        a.set_ylim([(-.6,5.15),(-4.2,.6)][j])
        a.legend(loc=['upper right','lower left'][j],fontsize=8)
        a.axhline(0,c='white',alpha=.48)
        a=A[j,1]
        for k,y in enumerate(t[3:]):
            parts=restore(y[:,2]);ax=np.arange(4)+.38*(k-.5)
            a.bar(ax,parts.mean(0),width=.37,color=palette[k],label=names[3+k])
            a.vlines(ax,*np.percentile(parts,[20,80],axis=0),color='white',lw=.9)
        a.axhline(0,c='white',alpha=.49)
        a.set(xticks=range(4),xticklabels=['done','click','Done','Click'],title='FFN 39 response  ·  per spelling',ylabel='Relative to eight other words')
        a.legend(fontsize=8,loc='lower right',title='Swapped update',title_fontsize=8)
        if j==1:
            a.clear()
            for k,y in enumerate(t[3:]):
                a.scatter(y[:,2,0],y[:,2,1],s=14,alpha=.6,color=palette[k],label=names[3+k])
            a.axhline(0,c='white',alpha=.38);a.axvline(0,c='white',alpha=.38)
            a.set(title='FFN 39 response   ·   paired signs',xlabel='Action identity',ylabel='Lowercase');a.legend(loc='lower left',fontsize=8)
        a=A[j,2]
        for k,arm in enumerate(['amp','bound','sham']):
            p=np.stack([r['pieces'] for r in O if r['arm']==arm and r['condition']=='clean'])
            u=np.c_[p[:,:3,j],p[:,3:,j].sum(1)]
            x=np.arange(4)+.272*(k-1)
            a.bar(x,u.mean(0),width=.262,color=palette[k],label=arm.title())
            for v in u:a.scatter(x,v,color='white',s=6,alpha=.63,zorder=3)
        a.set(xticks=range(4),xticklabels=['To h78','Attn 39','FFN 39','Mix + drift'],title='Edits   ·   4 correct saved replays')
        a.legend(fontsize=8);a.axhline(0,c='white',alpha=.44)
    f.suptitle('What the last update does    /    actual swaps and edited forwards  ·  four-stream arithmetic at common final gain')
    publish('command-ffn',f,dict(data=D,edits=O,terms=STEPS,classes=COORDS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
