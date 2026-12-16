"""Layout-level transfer at observed K and V locations, before the current attention read."""
from .transfer_read import *
from .weightpath import masks
from .attention import quant,Image
from functools import lru_cache
from .interaction import origin
from pathlib import Path
REGIONS=['Prefix 0–95','Upper third','Lower third','Goal pair','Control peers','Status','Other pixels','Suffix','Last']
DIR=WORK/'trace/newroles'
@lru_cache(None)
def old_meta():return read(P/'binding/allboxes.json'),read(P/'binding/boxes.json')
def boxes(i,new):
    if new:
        r=archived()[i]
        b=r['geometry'][r['target']]
        ix=r['layout']//2
        status=[467,545,433,54] if ix%2==0 else [65,545,468,54]
        # Include just the requested control and the alternative that the generation uses.
        return b,[r['goal'][r['target']]],status
    app,xy=old_meta()
    return app[i]['rect'],app[i]['targets'],xy[i][2]

def geometry(t,i,new,alt=None):
    b,goal,st=boxes(i,new)
    if new:
        assert alt is not None and alt not in goal
        goal=goal+[int(alt)]
    im,roi=masks(t,b+[st])
    a=np.zeros((len(REGIONS),t[2,-1].size))
    assert im[0]>=96 and im[-1]==a.shape[1]-9 and len(im)==600
    a[0,:96]=1;a[1,im[:200]]=1;a[2,im[-200:]]=1
    a[3,im]=roi[goal].sum(0)
    a[4,im]=roi[:-1].sum(0)-a[3,im]
    a[5,im]=roi[-1]
    a[6,im]=1-roi.sum(0)
    a[7,im[-1]+1:-1]=1;a[8,-1]=1
    assert np.all(a>=0) and np.all(a.sum(1)>0)
    return (a/a.sum(1,keepdims=True)).astype('f4')

@lru_cache(None)
def pixel_alts():
    # Independent of predictions. Exactly one alternative must change along with the target.
    doc=archived();ids=ordered();out={}
    for j in range(12):
        a,b,c,d=[doc[t] for t in ids[j*4:j*4+4]]
        def read_image(q):return np.asarray(Image.open(WORK/'scenes/status'/(q['sha']+'.png')).convert('RGB'))
        def changed(a,c):
            m=np.any(read_image(a)!=read_image(c),axis=2)
            g=a['target']
            which=[i for i,(x,y,w,h) in enumerate(a['geometry'][g]) if m[y:y+h,x:x+w].any()]
            assert a['goal'][g] in which and len(which)==2
            return next(v for v in which if v!=a['goal'][g])
        out[j]=changed(a,c)
        assert out[j]==changed(b,d)
    return out
def features(t,w):
    x=np.empty((2,10,len(w),512),'f4')
    for k in range(2):
        for h in range(10):
            v=t[30+k,h]
            a=quant(v.reshape(-1,2,256)).reshape(-1,512)
            x[k,h]=w@a
    return x
def shape():return (2,10,len(REGIONS),512)
def archive():
    recs=read(P/'binding/rows.json')
    orig=np.empty((24,2,2,2)+shape(),'f4');b=np.empty((12,2,2)+shape(),'f4')
    for j,r in enumerate(recs):
        a,x,t=load(*origin(r));assert r['sha']==a['version']
        key=tuple(r[z] for z in ('i','q','s','b'))
        orig[key]=features(t,geometry(t,r['i'],False))
        if (j+1)%48==0:print('old',j+1,flush=True)
    for idx,r in enumerate(archived()):
        a,x,t=load('newroles',f'{idx}-0');assert r['sha']==a['version']
        key=tuple(r[z] for z in ('layout','wrong','saved'))
        b[key]=features(t,geometry(t,idx,True,pixel_alts()[r['layout']]))
    np.savez(DIR/'position.npz',old=orig,new=b)
def directions():
    raw=np.load(DIR/'position.npz')
    old=contrasts(raw['old']);new=components(raw['new'])
    ids=np.unique(np.load(P/'binding/keymap.npz')['case'])
    w=np.stack([old[s][ids].mean(0) for s in NAMES])
    v=np.stack([new[s] for s in NAMES],1)
    return w/np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1.e-15),v
def measure():
    w,x=directions()
    score=np.einsum('ifahtd,fahtd->fahti',x,w)
    y=np.moveaxis(np.linalg.norm(x,axis=-1),0,-1)
    cs=score/np.maximum(y,1.e-12)
    counts=(score>0).sum(-1)+.5*(score==0).sum(-1)
    p=maxflip(score)
    f,axes=plt.subplots(2,3,figsize=(16.5,9),layout='constrained')
    for j,z in enumerate(NAMES):
        for k,lab in enumerate(['K','V']):
            q=cs[:,k].mean(-1)[j];a=axes[k,j]
            a.imshow(q.T,aspect='auto',cmap='BrBG',vmin=-.35,vmax=.35)
            for h,b in np.ndindex(q.shape):
                v=counts[j,k,h,b]
                a.text(h,b,str(int(v)) if v%1==0 else '·',ha='center',va='center',color='white' if abs(q[h,b])>.22 else '#0c1521',fontsize=8)
                if p[j,k,h,b]<=.05:a.add_patch(plt.Rectangle((h-.47,b-.47),.94,.94,fill=False,color='#e27545',lw=1.5))
            a.set(title=z+'   ·   '+lab,xticks=range(10),xticklabels=range(3,40,4),yticks=range(len(REGIONS)),
                    yticklabels=REGIONS if not j else [],xlabel='Block')
            print(z,lab,'significant sites per block',(p[j,k]<=.05).sum(1).tolist(),'prefix cos',np.round(q[:,0],3).tolist(),'first',[(REGIONS[b],next((4*i+3 for i in range(10) if p[j,k,i,b]<=.05),None)) for b in range(len(REGIONS))])
    f.suptitle('Same-region transfer    /    18 old → 12 new layouts     ·     colors give mean cosine, counts give signs, outlines pass family reference')
    publish('spatial-emergence',f,dict(regions=REGIONS,labels=NAMES,pairs=pixel_alts(),sign=counts.tolist(),cosine=cs.tolist(),projection=score.tolist(),tail=p.tolist(),source=sha((DIR/'position.npz').read_bytes())))
def view():
    # Single prespecified Studio layout. Use one common direction from each old region.
    W,_=directions()
    ii=1;ids=ordered()[ii*4:ii*4+4];items=[archived()[j] for j in ids]
    ts=[load('newroles',f'{j}-0')[2] for j in ids];im=ts[0][5,-1].ravel()
    photo=Image.open(WORK/'scenes/status'/(items[3]['sha']+'.png'))
    f,ax=plt.subplots(3,4,figsize=(17,9.5),layout='constrained')
    terms=[]
    for j,(label,region) in enumerate(zip(NAMES,[5,3,3])):
        for k,l in enumerate([1,3,5,8]):
            data=[]
            for ch in [0,1]:
                X=np.stack([quant(t[30+ch,l].reshape(-1,2,256))[im].reshape(600,512) for t in ts])
                x=components(X.reshape(1,2,2,600,512))[label][0]
                score=x@W[j,ch,l,region]
                n=np.linalg.norm(x,axis=1);data.append(score/np.maximum(n,1.e-10))
            a=ax[j,k];average=np.mean(data,0).reshape(20,30)
            terms.append(dict(block=3+l*4,region=REGIONS[region],label=label,key=data[0].tolist(),value=data[1].tolist()))
            a.imshow(photo,extent=[0,960,640,0]);a.imshow(average,cmap='RdBu_r',extent=[0,960,640,0],aspect='equal',vmin=-.32,vmax=.32,alpha=.72,interpolation='nearest')
            a.axis('off');a.set_title(f'{label}    ·    block {3+4*l}')
    f.suptitle('Studio 1     /     signed cosine with old status or control region   ·   red positive, blue negative, mean of K and V')
    publish('state-fields',f,dict(layout=ii,indices=ids,overlay=items[3]['sha'],data=terms))
if __name__=='__main__':
    for n in sys.argv[1:]:globals()[n]()
