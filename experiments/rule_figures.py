"""Visual counterexamples to stronger claims about spatial tracking, depth and reasoning."""
from .rules import *
from .constant import SOURCE,TASKS,BLOCKS
from PIL import Image

def image(ax,r):
    ax.imshow(Image.open(WORK/'scenes'/r['ds']/(r['key']+'.png')))
    ax.set_axis_off()
def depths():
    data=read(WORK/'depth-roles.json')
    f,ax=plt.subplots(2,3,figsize=(15,8.1),layout='constrained',width_ratios=[1.2,1,1])
    shots=[]
    for i,(name,ds,key,query) in enumerate([('depth','repeat','highest','Choose tallest stack'),
                                      ('depth3','bridge1','lowtop','Choose nearest pillar')]):
        r=find('stock-'+ds,name)
        m=[t for t in r['data'] if t['label'] not in t['rules'][key]]
        t=next(t for t in m if t['pred']==t['label'])
        t=dict(**t,ds=ds);shots.append(t)
        image(ax[i,0],t);ax[i,0].set_title(f"{query}  ·  Pi {t['pred']}  /  top position {t['rules'][key][0]}")
        entries=['stock-'+ds,'refbase-'+ds]+(['pi-bridge-deep'] if i else [])
        examples=[find(z,name) for z in entries]
        names=['Pi','Base']+(['Pi deep'] if i else [])
        sums=np.stack([e['hits'][key]['disagreement'] for e in examples])
        rest=sums[:,2]-sums[:,:2].sum(1)
        v=np.stack([sums[:,1],sums[:,0],rest])
        left=0
        for j,tgt in enumerate(['Right','Top shortcut','Other']):
            ax[i,1].barh(names,v[j],left=left,color=palette[j],label=tgt,height=.44)
            for k,x in enumerate(v[j]):
                if x:ax[i,1].text((np.asarray(left)+v[j]*.5)[k],k,str(x),color='#102131',ha='center',va='center',weight='bold')
            left=left+v[j]
        ax[i,1].set(xlim=(0,len(m)),xlabel='Trials where the two rules disagree',title=f"{len(m)} of {r['n']} distinguish top from target")
        if i==0:ax[i,1].legend(loc='lower center',ncols=3,fontsize=8)
        ax[i,1].set_ylim(-.98,len(names)-.5)
        rows=[v for v in data if v['signal']=='flow-' and v['task']==name]
        cols=['height','base y','−top y'] if i==0 else ['depth','height','top y']
        for j,k in enumerate([1,0,2] if i==0 else [0,1,2]):
            arr=np.stack([np.array(v['balanced']['cosine'])[k] for v in rows])
            if i==0 and k==2:arr=-arr
            ax[i,2].plot(arr.mean(0),label=cols[j],color=palette[j],lw=2.3,ls=['-','-.','--'][j])
        ax[i,2].axhline(0,color='white',alpha=.17)
        ax[i,2].legend(fontsize=8,ncol=3,loc='lower center')
        ax[i,2].set(xlim=(0,80),ylim=(-.7,1.05),xlabel='HC read index   ·   Pi',ylabel='Mean cosine',title=f'After centering {len(rows)} original quartets  ·  rank 1')
        assert all(v['balanced']['rank']==1 for v in rows)
    f.suptitle('Depth    /    Behavioral disagreements constrain the rule. Within layouts one coordinate is fixed per digit.')
    publish('depth-rules',f,dict(records=data,subsets=[v for v in shortcuts() if v['task'] in ('depth','depth3')],shots=shots))
def decisions():
    studies=[('tracking','compass','Sequence'),('tracking','repeat','Sequence +'),('occlusion','bridge1','Occluded'),
       ('route','bridge1','Turns'),('simulation','repeat','Path'),('relation','bridge1','Missing letter'),('depth3','bridge1','Nearest'),('depth','repeat','Stacks')]
    f,axs=plt.subplots(1,3,figsize=(15,6.6),layout='constrained',width_ratios=[1.4,1.5,1])
    z=[];matrix=np.full((8,24),-1)
    for j,(s,d,l) in enumerate(studies):
        r=find('stock-'+d,s);z.append(r)
        for k,e in enumerate(sorted(r['data'],key=lambda v:(v['group'],v['label']))):
            assert e['label']==k%4
            matrix[j,k]=e['pred']
    from matplotlib.colors import ListedColormap
    a=axs[0]
    a.imshow(matrix,aspect='auto',cmap=ListedColormap(['#132332',*palette[:4]]),vmin=-1,vmax=3)
    for i,row in enumerate(matrix):
        for j,d in enumerate(row):
            if d>=0:a.text(j,i,str(int(d)),color='#102131',ha='center',va='center',fontsize=8,weight='bold' if d==j%4 else 'normal')
    for k in range(4,24,4):a.axvline(k-.5,lw=1.7,c='#0b1624')
    a.set(yticks=range(8),yticklabels=[s[-1] for s in studies],xticks=range(24),xticklabels=list('0123'*6),xlabel='Requested digit, sorted within each layout',title='Every raw off-mode answer')
    a.tick_params(axis='x',labelsize=8)
    v=np.array([r['choices'] for r in z])
    b=axs[1];c=axs[2]
    for j in range(4):
        b.barh(range(8),v[:,j],left=v[:,:j].sum(1),color=palette[j],label=str(j),height=.5)
    b.set(yticks=[],xticks=range(0,25,4),xlabel='Cases',title='Which digit?');b.legend(ncols=4,loc='lower center')
    c.barh(range(8),[r['tot']/r['n'] for r in z],height=.5,color=palette[3])
    for j,r in enumerate(z):
        c.text(r['tot']/r['n']+.03,j,f"{r['tot']}/{r['n']}",va='center',ha='left')
    c.set(yticks=[],xticks=[0,.25,.5,.75,1],xticklabels=['0','25','50','75','100'],xlabel='Accuracy in percent',title='Did it solve it?',xlim=(0,1.3))
    c.axvline(.25,c='white',alpha=.6,ls=':')
    for ax in [b,c]:ax.set_ylim(8.1,-.5)
    a.set_ylim(8.1,-.5)
    f.suptitle('Development only    /    A balanced answer key exposes constant responses and shortcuts')
    publish('rule-responses',f,dict(studies=studies,records=z,outcomes=matrix.tolist(),source=sha((WORK/'shortcut.json').read_bytes())))
def constant():
    D=read(WORK/'constant.json')
    q=read(WORK/'query-account.json')
    f,axes=plt.subplots(2,3,figsize=(15.7,8.45),width_ratios=[1.44,1,1.08],layout='constrained')
    selected=[];details=[]
    for j,task in enumerate(TASKS):
        t=[r for r in D if r['task']==task]
        a,b,c=axes[j]
        w=np.stack([r['weight'] for r in t])
        for x in w:a.plot(x.cumsum(),c=palette[j],alpha=.22)
        a.plot(w.mean(0).cumsum(),color=palette[j],lw=2.5)
        a.axhline(0,c='white',alpha=.35)
        m=70 if j else 78
        a.vlines(m,*np.cumsum(w.mean(0))[[m-1,m]],lw=3.6,color=palette[4],label=f'FFN {m//2-1}   +{w[:,m].mean():.2f}')
        a.legend(loc='upper left')
        a.set(xlim=(25,81),ylim=(-1,3.5),title=['Tracking  ·  8 responses of 1','Dense verification  ·  6 responses of 1'][j],
          xlabel='Cumulative through HC index',ylabel='1 vs others   ·   logit units')
        B=np.stack([r['attention'][2]['regional'] for r in t])[:,5]
        assert all(r['attention'][2]['block']==35 for r in t)
        M=B.mean(0)
        b.barh(range(len(M)),M,color=[palette[0] if v>0 else palette[4] for v in M])
        b.set(yticks=range(len(M)),yticklabels=SOURCE,xlim=(-.5,.34),xlabel='Average direct contribution',title='Block 35 / 5  ·  sources of 1')
        b.invert_yaxis();b.axvline(0,color='white',alpha=.4)
        x=[];y=[];lab=[]
        for block in (31,35,39):
            for gain in (75,125):
                sub=[r for r in q if r['task']==task and r['gain']==gain and r['block']==block]
                selected.extend(sub)
                x.append([r['static'][1]*4/3 for r in sub])
                y.append([r['move'][1]*4/3 for r in sub])
                lab.append(f'{block}   ×{gain/100}')
        for k,v in enumerate([x,y]):
            c.barh(np.arange(len(lab))+(k-.5)*.33,[np.mean(u) for u in v],height=.3,color=palette[k+2],label=['Static','Live'][k])
            for i,u in enumerate(v):c.scatter(u,np.full(len(u),i+(k-.5)*.33),s=7,color='white',zorder=3,alpha=.55)
        c.axvline(0,c='white',alpha=.4)
        c.set(yticks=range(6),yticklabels=lab,ylim=(6.4,-.55),xlabel='Change in 1 vs alternatives',title='Perturbing all final queries')
        c.legend(ncol=2,loc='lower center')
        details.append(dict(task=task,final=[r['total'] for r in t],mean=w.mean(0).tolist(),regions=M.tolist(),static=x,live=y))
    f.suptitle('A preference for 1    /    Eight original cases per task, eight live pairs at B31 and four each at B35 and B39')
    publish('choice-one',f,dict(summary=details,records=D,queries=selected,regions=SOURCE))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
