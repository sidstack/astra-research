"""Pairwise visual information maps. L2 contrast of matched activations, never called attention."""
from .intervene import *
from tools.studio import plt,publish
def grid(path):
    hd,v=decode(path/'v.trace')
    assert not hd['bad']
    rr,cc,hh,ww=v[1,-1];h,w=int(hh[0]),int(ww[0])
    assert np.array_equal(np.sort(rr*w+cc),np.arange(h*w))
    def arrange(x):
        a=np.empty((h,w)+x.shape[1:],dtype=x.dtype);a[rr,cc]=x;return a
    pixels=v[9,-1].reshape(-1,3,2,16,16)
    x=arrange(pixels[:,:,0,:,:]).transpose(0,3,1,4,2).reshape(h*16,w*16,3)
    views={l:arrange(a) for (k,l),a in v.items() if k==10}
    return x,views
def scene(folder,idx):
    ans,x,d=load(folder,idx)
    p=WORK/'trace'/folder/str(idx)
    pixels,views=grid(p);h,w=np.array(pixels.shape[:2])//32
    mm=d[5,-1].ravel()
    assert len(mm)==h*w
    arr={-1:d[6,-1].reshape(h,w,2048)}
    for (k,l),a in d.items():
        if k==22:arr[l]=a[mm].reshape(h,w,2048)
    file=WORK/'scenes'/ans['ref'][0]/(ans['ref'][1]+'.png')
    im=Image.open(file).convert('RGB')
    expected=np.asarray(im.resize((pixels.shape[1],pixels.shape[0]),Image.Resampling.BICUBIC))
    corr=[float(np.corrcoef(pixels[:,:,i].ravel(),expected[:,:,i].ravel())[0,1]) for i in range(3)]
    return pixels,views,arr,corr,ans
def contrast(a,b):
    return np.linalg.norm(a-b,axis=-1)/np.maximum(np.sqrt(.5*((a*a).sum(-1)+(b*b).sum(-1))),1.e-9)
def compare_pair(folder,i,j,name):
    x,X,D,rx,ai=scene(folder,i)
    y,Y,E,ry,aj=scene(folder,j)
    assert ai['ref'][0]==aj['ref'][0]
    assert min(rx+ry)>.96,(rx,ry)
    energy=(abs(x-y).max(-1)>0)
    h,w=energy.shape
    planes={'Pixels':energy.reshape(h//16,16,w//16,16).mean((1,3))}
    for l in sorted(X):planes['ViT '+str(l//2)]=contrast(X[l],Y[l])
    for l in sorted(D):planes['Merger' if l<0 else f'HC read {l}']=contrast(D[l],E[l])
    ncols=4;rows=(len(planes)+3)//4
    f,ax=plt.subplots(rows+1,ncols,figsize=(14,2.55*(rows+1)),layout='constrained')
    for a in ax.flat:a.axis('off')
    for k,(arr,title) in enumerate(zip([x,y],['Receiver','Donor'])):
        a=ax[0,k];a.imshow((arr-arr.min())/(arr.max()-arr.min()));a.set_title(f"{title}   ·   actual patches")
    a=ax[0,2];a.imshow(energy,cmap='magma');a.set_title('Pixel support')
    metrics=dict(receiver=ai,donor=aj,rgb_corr=[rx,ry],planes={})
    for a,(label,z) in zip(ax[1:].flat,planes.items()):
        g,k=z.shape
        support=energy.reshape(g,h//g,k,w//k).any((1,3))
        e=z*z;total=e.sum()
        share=float(e[~support].sum()/total) if total>0 else None
        a.imshow(np.log10(z.clip(1.e-5)),vmin=-4,vmax=.3,cmap='magma',interpolation='nearest')
        a.set_title(f"{label}   ·   {share:.0%} outside" if share is not None else f'{label}   ·   zero')
        metrics['planes'][label]=dict(shape=z.shape,outside=share,mean=float(z.mean()),max=float(z.max()),map=z.tolist())
    ax[0,3].text(0,.5,'Relative L2 on a shared log scale\nDark ≤ 0.0001, bright ≈ 2\nOutside = share of energy away\nfrom directly changed patches',va='center',fontsize=11)
    publish(name,f,metrics)
    print(rx,ry,[(k,round(v['outside'] or 0,2)) for k,v in metrics['planes'].items()])
if __name__=='__main__':compare_pair(*sys.argv[1:])
