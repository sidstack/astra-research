"""Finite evaluation of competing scale and content terms through the measured merger."""
import sys,json
import numpy as np
from .optics import merger,loadweights,roundbf,WORK,decode,load,sha
from .intervene import mask
from .recurrent import cosine,relative
from .gate_figures import palette
from tools.studio import plt,publish
from tools.runner import read
PAIRS=[('Tracking',0,45),('Perception',31,46),('Verification',15,43)]
def norm(x):return np.linalg.norm(x)
def amplitude(y):
    z=y.reshape(-1,1152).astype('f8');e=(z*z).sum(0)
    k=514
    direction=z/np.maximum(1.e-12,np.linalg.norm(z,axis=1,keepdims=True))
    a=np.linalg.norm(z,axis=-1)
    return dict(share=float(e[k]/e.sum()),share875=float(e[875]/e.sum()),index=int(e.argmax()),
            coherence=norm(direction.mean(0)),mean_energy=norm(z.mean(0))**2*len(z)/e.sum(),
            channel_mean=z[:,k].mean(),channel_sd=z[:,k].std(),rms_mean=a.mean()/1152**.5,
            rms_corr=float(np.corrcoef(a,z[:,k])[0,1]),max=a.max(),min=a.min())
def tape(W,i):
    _,d=decode(WORK/'trace/maps-c'/str(i)/'v.trace')
    a,x,m=load('maps-c',i)
    Y,F,G,A=merger(W,d[10,54],exact=True)
    truth=m[6,-1].astype('f8')
    assert relative(Y,truth)<.005
    raw=d[10,54].astype('f8');c=raw-raw.mean(1,keepdims=True)
    gain=1/np.sqrt((c*c).mean(1,keepdims=True)+1.e-6)
    normal=c*gain
    D={f'V{l//2}':amplitude(z) for (j,l),z in d.items() if j==10}
    D['norm']=amplitude(normal)
    D['scale']=amplitude(normal*W['v.merger.norm.weight'])
    D['bias']=amplitude(F)
    return dict(c=c,g=gain,n=normal,f=F.astype('f8'),z=G.astype('f8'),a=A.astype('f8'),y=truth,estimate=Y,stats=D)
def smooth(x):
    a=abs(x)/np.sqrt(2.)
    t=1/(1+.3275911*a)
    erf=np.sign(x)*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*np.exp(-a*a))
    phi=.5*(1+erf)
    return x*phi, phi+x*np.exp(-a*a)/np.sqrt(2*np.pi)
def analyze(W,i,j,rounded=False):
    A=tape(W,i);B=tape(W,j)
    avg=lambda k:.5*(A[k]+B[k])
    diff=lambda k:B[k]-A[k]
    gamma=W['v.merger.norm.weight'];raw=avg('g')*diff('c')*gamma;scale=avg('c')*diff('g')*gamma
    n=diff('n')*gamma
    assert np.allclose(raw+scale,n,atol=1.e-10)
    f,z,a,y=[diff(k) for k in ['f','z','a','y']]
    unrounded=smooth(B['z'])[0]-smooth(A['z'])[0]
    slope=np.divide(a if rounded else unrounded,z,
              out=np.zeros_like(a) if rounded else smooth(avg('z'))[1],where=z!=0)
    if not rounded:assert abs(slope).max()<1.14

    assert not np.any((a!=0)&(z==0))
    def col(x,t):
        q=np.zeros_like(x);q[...,t]=x[...,t]
        return q
    # A secant is exact at the captured endpoints. Saturated coordinates with identical z have zero change.
    choose=col(n,514);other=n-choose
    wd,wu=[W[f'v.merger.fc{i}.weight'].astype('f8') for i in (1,2)]
    # Linear response through existing coefficients on the same two endpoints.
    inside,near,far=mask('compass',i,j,'maps-c')
    def describe(p,target):
        q=p.ravel();v=target.ravel()
        return [norm(q)/norm(v),float(q@v/(v@v)),cosine(q,v)]
    def details(u,v):
        per={};Y=u.reshape(-1,4608)@wd.T
        H=Y*slope
        U=H@wu.T
        for k,mask0 in [('all',np.ones_like(near)),('local',near),('other',~near)]:
            M=mask0.ravel();sel=[q[M] for q in (u.reshape(-1,4608),Y,H,U)]
            ref=[q[M] for q in [f,z,a,y]]
            per[k]=[describe(x,t) for x,t in zip(sel,ref)]
        return per,U
    out={};vectors=[]
    for k,x in [('amplitude',scale),('content',raw),('channel',choose),('complement',other),('norm_BF16',f-n.reshape(-1,4608))]:
        out[k],u=details(x,k);vectors.append(u)
    free=vectors[0]+vectors[1];comp=vectors[2]+vectors[3]
    assert relative(free,comp)<1.e-7
    pred=free+vectors[-1]
    gelu_round=(a-slope*z)@wu.T
    assert np.allclose(slope*z+((a-slope*z) if not rounded else 0),a)
    pred+=gelu_round

    obs0=A['estimate'];obs1=B['estimate']
    return dict(ids=[i,j],observed=[A['stats'],B['stats']],parts=out,
           gelu_round=describe(gelu_round,y),arithmetic=describe(y-pred,y),estimate_error=relative(obs1-obs0,y),
           scale_content=cosine(vectors[0],vectors[1]),pair_energy=norm(y),
           active=int((z!=0).sum()),all=int(z.size),slope_max=float(abs(slope).max()),
           head_norm=float(norm(comp)),observed_norm_error=relative(n.reshape(-1,4608),f))
def replay(rounded):
    W=loadweights('vision');records=[]
    for name,i,j in PAIRS:
        r=analyze(W,i,j,rounded)
        records.append(dict(task=name,**r))
        print(name,'err',r['arithmetic'],'scale cosine',r['scale_content'],'slope',r['slope_max'],flush=True)
        for k,p in r['parts'].items():
            print(k,'norm',np.array(p['all'])[:,0].round(4),'signed',np.array(p['all'])[:,1].round(4))
    (WORK/('vision-gain-rounded.json' if rounded else 'vision-gain.json')).write_text(json.dumps(records))
def run():replay(False)
def discrete():replay(True)
def plot():
    R=read(WORK/'vision-gain.json')
    fig,ax=plt.subplots(2,2,figsize=(15.5,8.4),layout='constrained')
    for j,key in enumerate(['share','coherence']):
        p=ax[0,j];labels=list(R[0]['observed'][0])
        for i,r in enumerate(R):
            v=np.array([[s[k][key] for k in labels] for s in r['observed']])
            for row in v:p.plot(row,c=palette[i],alpha=.4,lw=.55)
            p.plot(v.mean(0),c=palette[i],lw=1.8,marker='o',ms=4,label=r['task'])
        p.set(xticks=range(len(labels)),xticklabels=labels,ylim=(-.04,1.16),title=['Energy fraction of channel 514','Norm of the average unit direction'][j])
        p.axvline(6.5,color='white',lw=.7,ls=':');p.legend(ncols=3,fontsize=8)
    for j,key in enumerate(['channel','amplitude']):
        p=ax[1,j]
        for i,r in enumerate(R):
            val=np.array(r['parts'][key]['all'])
            x=np.arange(4)+(i-1)*.23
            p.bar(x,val[:,1],.21,color=palette[i],label=r['task'])
            p.scatter(x,val[:,0],c='white',marker='D',s=17,label='Relative norm' if not i else None,zorder=4)
        p.axhline(0,lw=.7,c='white')
        p.set(xticks=range(4),xticklabels=['LayerNorm','FC1','GELU','FC2'],ylabel='Signed share    /    relative norm',
               title=['Channel 514 after normalization','Contribution of changing the inverse scale'][j])
        p.legend(ncols=4,fontsize=8);a,b=p.get_ylim();p.set_ylim(a,b+(b-a)*.22)
    fig.suptitle('A dominant amplitude coordinate    /    six observations and three finite differences through the same merger')
    publish('vision-scale',fig,dict(records=R,discrete=read(WORK/'vision-gain-rounded.json'),terms=['norm','signed','cosine']))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
