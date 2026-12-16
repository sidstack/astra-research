"""Decompose v.merger.fc1 into slot-average and zero-sum parts and measure their scene response."""
from .optics import *
from .intervene import mask
def measured():
    W=loadweights('vision')
    data=[]; pairs=[]
    key='v.merger.fc1.weight'
    mean=W[key].reshape(4608,4,1152).mean(1)
    edits={s:transformed(key,W[key],s*.25)[1] for s in (-1,1)}
    f,axes=plt.subplots(3,4,figsize=(15,7.8),layout='constrained')
    norm=lambda x:np.sqrt(np.sum(x*x,axis=-1,dtype='f8'))
    total=lambda x:np.linalg.norm(x)
    for j,(family,i,k) in enumerate([('Tracking',0,45),('Matching',31,46),('Verification',15,43)]):
        inside,near,_=mask('compass',i,k,'maps-c')
        cell=near.ravel()
        logs=[]
        for n in (i,k):
            hd,d=decode(WORK/'trace/maps-c'/str(n)/'v.trace')
            ans,x,e=load('maps-c',n)
            y,normed,z,t=merger(W,d[10,54],exact=True)
            C=normed.reshape(-1,4,1152).sum(1)@mean.T
            D=z-W['v.merger.fc1.bias']-C
            gt=e[6,-1]
            err=total(y-gt)/total(gt)
            assert err<.005
            r={0:y};drift=[]
            for s in [-1,1]:
                trial=dict(W);trial[key]=edits[s]
                m,_,actual,_=merger(trial,d[10,54],exact=True)
                r[s]=m
                model=actual-z;pred=s*.25*D
                drift.append(dict(dose=s,residual=float(total(model-pred)/total(pred)),relative=float(total(m-y)/total(y)),norm=float(total(m)/total(y))))
            logs.append((r,C,D));maps=(norm(D)/np.maximum(norm(C),1e-12)).reshape(inside.shape)
            data.append(dict(case=n,relative_error=float(err),dc_ac_ratio=maps.tolist(),dc=float(total(C)),ac=float(total(D)),cos=float(np.sum(C*D)/(total(C)*total(D))),drift=drift))
        a,c,d=logs[0];b,e,h=logs[1]
        effects=[]
        for s in (-1,0,1):
            deltas=norm(a[s]-b[s])
            effects.append(dict(mult=1+.25*s,inside=float(np.linalg.norm(deltas[cell])),outside=float(np.linalg.norm(deltas[~cell])),
                fraction=float(np.sum(deltas[cell]**2)/np.sum(deltas**2)),raster=deltas.reshape(near.shape).tolist()))
        pairs.append(dict(name=family,pair=[i,k],mask=near.tolist(),effects=effects))
        print(family,'AC/DC',round(float(total(d)/total(c)),3),'err',err,'local and far',np.round([[r['inside'],r['outside']] for r in effects],3))
        ax=axes[j];q=np.array(data[-2]['dc_ac_ratio'])
        firstmap=ax[0].imshow(q,interpolation='nearest',vmin=0,vmax=.14,cmap='viridis')
        ax[0].set_title(f'{family}    ·    slot variation / mean')
        ax[1].imshow(near,interpolation='nearest',cmap='gray',vmin=0,vmax=1)
        ax[1].set_title('Changed region + 1 cell')
        base=np.array(effects[1]['raster'])
        for m,idx in [(2,0),(3,2)]:
            rel=np.array(effects[idx]['raster'])/np.maximum(base,1e-4)
            pic=ax[m].imshow(rel,cmap='BrBG',interpolation='nearest',vmin=.91,vmax=1.09)
            ax[m].set_title('×%.2f   ·   local norm %.3f×'%(effects[idx]['mult'],effects[idx]['inside']/effects[1]['inside']))
        for a_ in ax:a_.axis('off')
    f.colorbar(firstmap,ax=axes[:,0].tolist(),shrink=.7,label='Norm ratio',location='left')
    f.colorbar(pic,ax=axes[:,2:].ravel().tolist(),shrink=.72,label='Simulated pair distance / Pi')
    publish('merger-response',f,dict(raw=data,pairs=pairs))
if __name__=='__main__':measured()
