"""Goal × choice × status. Use both reciprocal comparisons. Single task is resampling unit."""
from .readstate import *
from .binding import P,prior
from .attention import weights,quant
def origin(r):
    return ('deskprobe',f"{r['i']}-{r['prior']}") if r['prior'] else ('binding',r['name'])
def pack():
    root=WORK/'trace'/'binding'
    keys=read(P/'binding'/'rows.json');outs=[]
    x=np.empty((24,2,2,2,81,2048),np.float32)
    z=np.empty((24,2,2,2,10,16,256),np.float32)
    words,H=actions()
    apps=[next(t['app'] for t in keys if t['i']==i) for i in range(24)]
    for r in keys:
        a,c,d=load(*origin(r))
        assert a['version']==r['sha']
        idx=tuple(r[k] for k in ('i','q','s','b'))
        x[idx]=c;z[idx]=np.stack([d[33,l].reshape(16,256) for l in range(10)])
        logits=c[-1]@H.T;best=words[int(logits.argmax())]
        outs.append(dict(name=r['name'],request=a['request'],finish=a['finish'],answer=a['answer'],words=words,logits=logits.tolist(),parity=a['answer'].startswith(best),app=r['app']))
    (root/'predictions.json').write_text(json.dumps(outs))
    np.savez(root/'cube.npz',X=x,Z=z,apps=apps)
def contrasts(x):
    # Input dimensions (case, desired, chosen, saved, ...). Return casewise contrast vectors.
    eq=(x[:,0,0]+x[:,1,1])*.5
    ne=(x[:,1,0]+x[:,0,1])*.5
    rel=eq-ne;status=eq+ne
    return {'Saved':(status[:,1]-status[:,0])*.5,'Goal match':rel.mean(1),'Interaction':rel[:,1]-rel[:,0],
            'Match when saved':rel[:,1],'Match when pending':rel[:,0],'Save when matched':eq[:,1]-eq[:,0],'Save when mismatched':ne[:,1]-ne[:,0]}
def sign(x):return ((x>0)+.5*(x==0)).mean(0)
def compute():
    p=WORK/'trace'/'binding'
    if not (p/'cube.npz').exists():pack()
    a=np.load(p/'cube.npz')
    X,Z,apps=[a[k] for k in ('X','Z','apps')]
    pred=read(p/'predictions.json')
    print('Readout checks',sum(t['parity'] for t in pred),len(pred))
    y=X@contrast();contr=contrasts(X)
    templates={}
    labels=['Saved','Goal match','Interaction']
    for k,v in contr.items():
        p=v@contrast()
        templates[k]=dict(**transfer(v,apps),proxy=p.tolist(),sign_last=int((p[:,-1]>0).sum()))
        print(k,templates[k]['sign_last'],round(float(p[:,-1].mean()),3),np.round(np.array(templates[k]['sign'])[::8],2))
    y=y[...,-1]
    matched_s=np.stack([y[:,0,0],y[:,1,1]],1);wrong_s=np.stack([y[:,0,1],y[:,1,0]],1)
    cond=np.stack([matched_s,wrong_s],2)
    print('means',np.round(cond.mean((0,1)),2),'match signs both',((matched_s>wrong_s).all(1)).sum(0))
    vectors=contrasts(Z)
    f,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    ax=axes[0,0];colors=['#ffaf75','#73dac7','#bd9cff']
    for j,title in enumerate(['Wrong selection','Matching selection']):
        yy=cond[:,:,1-j,:].mean(1)
        for line in yy:ax.plot(range(2),line,color=colors[j],alpha=.16,lw=.7)
        ax.plot(range(2),yy.mean(0),'o-',color=colors[j],label=title,lw=3)
    ax.set(xticks=[0,1],xticklabels=['Pending','Saved'],title='Counterbalanced task and selection',ylabel='logit(done) − logit(click)');ax.legend(fontsize=8)
    for j,k in enumerate(labels):
        lines=templates[k]
        axes[0,1].plot(np.arange(81)/2,lines['sign'],color=colors[j],label=k,lw=1.8)
        axes[0,2].plot(np.arange(81)/2,np.array(lines['proxy']).mean(0),color=colors[j],label=k,lw=1.8)
        value=vectors[k].reshape(24,160,256)
        measures=transfer(value,apps)
        img=np.array(measures['cos']).reshape(10,16)
        templates[k]['heads']=measures
        pic=axes[1,j].imshow(img,aspect='auto',vmin=-1,vmax=1,cmap='PuOr_r')
        axes[1,j].set(yticks=range(10),yticklabels=range(3,40,4),xlabel='Attention head',ylabel='Block',title=f'{k}   ·   cross-app cosine')
        if j==2:f.colorbar(pic,ax=axes[1,j],shrink=.85)
    axes[0,1].axhline(.5,ls=':',color='w',alpha=.5)
    axes[0,1].set(title='Other-app direction   ·   paired sign',xlabel='Block',ylabel='Cases ordered   ·   ties ½',ylim=(0,1.06))
    axes[0,1].legend(fontsize=8,loc='lower right')
    axes[0,2].set(title='Signed contrast through action readout',xlabel='Block   ·   earlier projections are proxies',ylabel='Logit difference')
    axes[0,2].axhline(0,ls=':',color='w',alpha=.5)
    publish('binding',f,dict(case_apps=apps.tolist(),records=[{k:v for k,v in r.items() if k!='answer'} for r in pred],goal_selection_saved=y.tolist(),effects=templates))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
