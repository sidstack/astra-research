"""Read measured Q, K and V prefill projections, check dense GQA reconstruction against kernel output."""
from .readtrace import *
from tools.studio import publish,plt,Image
def quant(x):
    s=np.maximum(np.max(abs(x),axis=-1,keepdims=True)/127.,1e-20)
    return np.clip(np.rint(x/s),-127,127)*s
def weights(q,k):
    s=np.einsum('hag,thg->hat',q.reshape(2,8,256),k).reshape(16,-1)/16.
    z=np.exp(s-s.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)
def decode_att(folder,i):
    ans,x,d=load(folder,i)
    n=len(d[2,-1][0]);r=d[5,-1][0]
    assert n<2048
    maps=[];err=[];amp=[];cos=[];pre=[]
    for h in range(10):
        q=d[32,h].reshape(16,256);k=d[30,h].reshape(n,2,256);v=d[31,h].reshape(n,2,256)
        y=d[33,h].reshape(16,256)
        def run(k,v):
            a=weights(q,k)
            out=np.einsum('hat,thg->hag',a.reshape(2,8,n),v).reshape(16,256)
            return a,out
        a0,u=run(k,v);a,o=run(quant(k),quant(v))
        norm=lambda t:np.linalg.norm(t,axis=1)
        err.append(norm(o-y)/np.maximum(norm(y),1.e-8))
        pre.append(norm(u-y)/np.maximum(norm(y),1.e-8))
        cos.append((o*y).sum(-1)/np.maximum(norm(o)*norm(y),1.e-8))
        amp.append(norm(y))
        maps.append(a)
    return dict(maps=np.stack(maps),error=np.stack(err),pre=np.stack(pre),norm=np.stack(amp),cos=np.stack(cos),r=r,ans=ans,rc=d[4,-1][1:,r])
def info(folder,i):
    h,d=decode(WORK/'trace'/folder/i/'d.trace')
    print(h,collections.Counter(k[0] for k in d))
    v=decode_att(folder,i)
    for k in ['error','pre','norm','cos']:print(k,np.round(np.percentile(v[k],[0,1,25,50,75,99,100]),5))
    print('image mass',np.round(v['maps'][:,:,v['r']].sum(-1).mean(1),3))
def view(folder,i):
    v=decode_att(folder,i)
    r=v['r'];rc=v['rc']
    a=v['maps'][:,:,r];m=a.sum(-1)
    w,h=np.ptp(rc[1])+1,np.ptp(rc[0])+1
    assert np.array_equal(np.arange(len(r)),w*(rc[0]-rc[0].min())+(rc[1]-rc[1].min()))
    A=a.reshape(10,16,h,w)
    ds,key=v['ans']['ref']
    im=Image.open(WORK/'scenes'/ds/(key+'.png'))
    f,ax=plt.subplots(3,4,figsize=(14,7.5),layout='constrained')
    ax[0,0].imshow(im);ax[0,0].set_title('Development input');ax[0,0].axis('off')
    p=ax[0,1].imshow(m,vmin=0,vmax=1,aspect='auto');f.colorbar(p,ax=ax[0,1],shrink=.7)
    ax[0,1].set(yticks=[0,3,6,9],yticklabels=[3,15,27,39],xlabel='Head',title='Mass on image tokens')
    for l,u in enumerate(ax.flat[2:]):
        maps=A[l].mean(0)
        u.imshow(im,extent=(0,w,h,0),alpha=.65)
        u.imshow(maps,alpha=.7,extent=(0,w,h,0),cmap='inferno',interpolation='nearest',vmin=0,vmax=max(np.quantile(maps,.995),1e-8))
        u.axis('off');u.set_title(f'Block {4*l+3}   ·   {100*maps.sum():.1f}% on image')
    publish('attention-'+folder+'-'+i,f,dict(model=read(WORK/'relay'/folder/'config.json'),answer=v['ans'],grid=[int(h),int(w)],mass=m.tolist(),maps=A.mean(1).tolist(),cos=v['cos'].tolist(),rel=v['error'].tolist()))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
