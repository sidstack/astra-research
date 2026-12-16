"""Cross-application transport of three state contrasts at the last prompt position."""
from .interaction import *
from .suppfig import state_response
from .supp_eval import replay
from functools import lru_cache
from pathlib import Path

NAMES=['Saved','Goal match','Interaction']
COLOR=['#65cfbd','#f4af61','#bc97fc']
@lru_cache(None)
def archived():
    path=WORK/'replication/manifest.json'
    assert sha(path.read_bytes())==read(Path('experiments/replication.json'))['screens']
    return read(path)
def ordered():
    M=archived()
    return sorted(range(48),key=lambda j:tuple(M[j][v] for v in ('layout','wrong','saved')))
def assemble():
    m=archived();X=[];Z=[];orders=[]
    for i,j in enumerate(ordered()):
        r=m[j];p=f'{j}-0';a,x,t=load('newroles',p)
        assert a['version']==r['sha']
        assert i==4*r['layout']+r['wrong']*2+r['saved']
        X.append(x);Z.append(np.stack([t[33,h].reshape(16,256) for h in range(10)]));orders.append(a['request'])
    return np.stack(X).reshape(12,2,2,81,2048),np.stack(Z).reshape(12,2,2,10,16,256),orders

def components(x):
    # shape n, wrong, saved, ...
    status=x[:,:,1]-x[:,:,0]
    return {'Saved':status.mean(1),'Goal match':(x[:,0]-x[:,1]).mean(1),'Interaction':status[:,0]-status[:,1]}
def signs(x):
    return ((x>0)+.5*(x==0)).sum(axis=0)
def maxflip(x):
    # last dimension layout; common signs across the entire family.
    n=x.shape[-1];assert n==12
    s=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
    vals=x.reshape(-1,n).astype('f8')
    a=vals/np.maximum(np.linalg.norm(vals,axis=1,keepdims=True),1.e-16)
    null=np.abs(s@a.T);obs=null[0]
    return ((null.max(1)[:,None]>=obs[None,:]-1.e-10).mean(0)).reshape(x.shape[:-1])
def measure(old,new):
    a=contrasts(old);b=components(new)
    info={};schedule=[]
    for name in NAMES:
        V=a[name].mean(0);V=V/np.maximum(np.linalg.norm(V,axis=-1,keepdims=True),1.e-15)
        y=b[name];p=(y*V).sum(-1)
        norm=np.linalg.norm(y,axis=-1)
        cos=p/np.maximum(norm,1.e-15)
        schedule.append(np.moveaxis(p,0,-1))
        info[name]=dict(sign=signs(p),stamp=signs(p[::2]),studio=signs(p[1::2]),cos=cos,projection=p,norm=norm)
    corr=maxflip(np.stack(schedule))
    for j,k in enumerate(NAMES):info[k]['tail']=corr[j]
    return info
def summary(info,head=False):
    for name,record in info.items():
        n=record['sign'];corr=record['tail'];cos=record['cos'].mean(0)
        if head:
            prior=[(5,[0,4]),(5,[8,14]),(7,[5,6]),(9,[8,11])]
            leading=[(int(t[0])*4+3,int(t[1]),float(n[t]),round(float(cos[t]),3)) for t in zip(*np.where(corr<=.05))]
            print(name,len(leading),leading[:10],[(4*x+3,n[x,y].tolist()) for x,y in prior])
        else:
            active=np.where(corr<=.05)[0]
            print(name,'first/last significant',len(active),active[:8].tolist(),active[-4:].tolist(),'final',n[-1],cos[-1],corr[-1])
            print('counts',n[np.r_[0,7:80:8,80]].tolist())
def tolist(m):
    return {k:{a:x.tolist() for a,x in v.items()} for k,v in m.items()}
def compare(X):
    # Classification prompts are different. Oriented flips as a separate measurement.
    replies=replay('pi')
    rates=state_response(replies)
    m=archived();s=[]
    y=X[...,-1,:]@contrast()
    for i in range(12):
        def item(w,b):
            j=next(j for j,r in enumerate(m) if (r['layout'],r['wrong'],r['saved'])==(i,w,b))
            assert replies[j]['condition']==w*2+b
            return replies[j]
        for what in [0,1]:
            for j in range(2):
                good=(0,j) if what else (j,1);bad=(1,j) if what else (j,0)
                p,q=item(*good),item(*bad)
                fac='status_selected' if what else 'status_saved'
                agree=int(p[fac])+int(q[fac])-1
                s.append(dict(layout=i,kind=NAMES[what],other=j,correct_flip=agree,
                         preference=float(y[i][good]-y[i][bad]),old=good,new=bad))
    return dict(rows=s,decoded=rates)
def run():
    archive=WORK/'trace/binding/cube.npz'
    raw=np.load(archive);X,Z,requests=assemble()
    r=measure(raw['X'],X);h=measure(raw['Z'],Z);score=compare(X)
    summary(r);summary(h,True)
    f,ax=plt.subplots(3,3,figsize=(16,10),height_ratios=[1,.85,1.35],layout='constrained')
    xx=np.arange(81)
    for j,k in enumerate(NAMES):
        field=r[k];a=ax[0,j];b=ax[1,j];d=ax[2,j]
        a.plot(xx,field['stamp']/6,color='#63c9cc',lw=1.1,label='Stamp')
        a.plot(xx,field['studio']/6,color='#ffc079',lw=1.1,label='Studio')
        a.plot(xx,field['sign']/12,color='#e2e6f5',lw=1.5,label='Both')
        p=field['tail']<=.05
        a.scatter(xx[p],[1.09]*p.sum(),marker='|',c=COLOR[j],s=38,label='Max test ≤ .05')
        a.set(title=k,ylim=(-.03,1.16),xlim=(0,80),ylabel='Correct direction by layout',yticks=np.arange(0,1.01,.25))
        a.axhline(.5,color='white',lw=.7,ls=':')
        if j==1:a.legend(ncols=4,loc='lower center',bbox_to_anchor=(.5,1.14),fontsize=9)
        mean=field['cos'].mean(0)
        b.plot(xx,field['cos'].T,color=COLOR[j],alpha=.22,lw=.9)
        b.plot(xx,mean,color=COLOR[j],lw=2.1)
        b.set(ylabel='Cosine with old mean contrast',xlabel='Read index   ·   two per decoder block',xlim=(0,80))
        b.axhline(0,color='white',lw=.7,ls=':')
        e=h[k]['sign'];m=d.imshow(e,aspect='auto',vmin=0,vmax=12,cmap='BrBG',interpolation='nearest')
        for row,col in np.ndindex(e.shape):
            d.text(col,row,str(int(e[row,col])) if e[row,col]%1==0 else '·',color='#0c1521' if abs(e[row,col]-6)<4 else 'white',ha='center',va='center',fontsize=7)
        for row,col in zip(*np.where(h[k]['tail']<=.05)):
            d.add_patch(plt.Rectangle((col-.46,row-.46),.92,.92,fill=False,color='#faffbd',lw=1.2))
        d.set(yticks=range(10),yticklabels=range(3,40,4),xticks=range(16),ylabel='Full attention block',xlabel='Head   ·   12 layouts, outlined if max test ≤ .05')
    f.suptitle('Fixed Shelf + Wires contrast → 12 new layouts     /     signed projection at the last prompt position')
    publish('state-transfer',f,dict(old=sha(archive.read_bytes()),new=requests,reads=tolist(r),heads=tolist(h),prompts=score,names=NAMES))
if __name__=='__main__':run()
