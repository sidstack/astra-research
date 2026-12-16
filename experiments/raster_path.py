"""Check whether readouts of relational state line up with the changed pixels or the scan order."""
from .spatial_emergence import *
from .interaction import origin
from .weightpath import masks
from pathlib import Path

@lru_cache(None)
def needed():
    sig=read(WORK/'figures/ground-decoding.json')['metrics']['Keys']
    old=contrasts(np.load(DIR/'position.npz')['old'])['Goal match'][:,:,:,3]
    ids=np.unique(np.load(P/'binding/keymap.npz')['case']).tolist()
    return sig,old,ids
def angles(case,old):
    sig,V,ids=needed()
    if old:
        a=old_meta()[0][case]
        names=set(a['name'][k] for k in a['targets'])
        keep=[j for j in ids if old_meta()[0][j]['app']!=a['app'] and
              not names.intersection(old_meta()[0][j]['name'][k] for k in old_meta()[0][j]['targets'])]
        assert keep==sig[case]['train'],(case,keep,sig[case]['train'])
    else:keep=ids
    y=V[keep].mean(0)
    return y/np.linalg.norm(y,axis=-1,keepdims=True),keep
def variation(ims):
    def get(path):
        with Image.open(path) as b:return np.asarray(b.convert('RGB'))
    delta=[]
    for p,a in ims:
        diff=(get(p)!=get(a)).any(-1)
        assert diff.shape==(640,960)
        delta.append(diff)
    # A token counts as changed if even a single source pixel changed on either status comparison.
    ch=np.logical_or.reduce(delta)
    return ch.reshape(20,32,30,32).mean((1,3))
def zones(d):
    changed=d>0
    rr,cc=np.indices(changed.shape)
    rows,cols=np.nonzero(changed);i,j=rows.min(),rows.max()
    assert i>=1 and j<=18
    masks={'Earlier':rr<i,'Later':rr>j,'Changed':changed,'Within':(rr>=i)&(rr<=j)&~changed}
    # For each image column, compare pairs the same number of cells from the extreme edits.
    # Do the same for left/right in a row. Only unchanged cells contribute to those differences.
    for direction,arr in enumerate([changed,changed.T]):
        pre=np.zeros_like(arr);post=np.zeros_like(arr)
        for row,v in enumerate(arr):
            k=np.where(v)[0]
            if not len(k):continue
            lo,hi=k[0],k[-1];size=min(lo,len(v)-1-hi)
            pre[row,lo-size:lo]=True;post[row,hi+1:hi+1+size]=True
        s,t=(pre,post) if direction==0 else (pre.T,post.T)
        assert s.sum()==t.sum() and not ((s|t)&changed).any()
        x,y=[('Left','Right'),('Above','Below')][direction]
        masks[x]=s;masks[y]=t
    return masks
def grid(case,old):
    if old:
        r=[m for m in read(P/'binding/rows.json') if m['i']==case]
        d={tuple(m[f] for f in ('q','s','b')):m for m in r}
        photos=[(d[0,0,s]['im'],d[0,1,s]['im']) for s in [0,1]]
        data=[(origin(m),m['sha'],(1 if m['q']==m['s'] else -1)*.25) for m in r]
        app=r[0]['app']
    else:
        ids=ordered()[4*case:4*case+4];m=archived()
        file=lambda i:WORK/'scenes/status'/(m[i]['sha']+'.png')
        photos=[(file(ids[s]),file(ids[s+2])) for s in [0,1]]
        data=[(('newroles',f'{i}-0'),m[i]['sha'],(.5 if not m[i]['wrong'] else -.5)) for i in ids]
        app=m[ids[0]]['app']
    w,keep=angles(case,old)
    sums=np.zeros((2,10,600,512),'f4');seen=None
    for key,sh,sign in data:
        a,x,t=load(*key)
        ix=t[5,-1].ravel();assert a['version']==sh and len(ix)==600
        if seen is not None:assert np.array_equal(ix,seen)
        seen=ix
        for g,h in np.ndindex(2,10):
            sums[g,h]+=quant(t[30+g,h][ix].reshape(-1,2,256)).reshape(600,512)*sign
    # Average cosine and signed projection both provided. A small norm need not imply incorrect sign.
    p=np.einsum('ghid,ghd->ghi',sums,w).reshape(2,10,20,30)
    norm=np.linalg.norm(sums,axis=-1).reshape(p.shape)
    d=variation(photos)
    return dict(old=old,case=case,app=app,learn=keep,photo=str(photos[1][0])),p,norm,d

def gather():
    cases=[(i,True) for i in needed()[2]]+[(i,False) for i in range(12)]
    meta=[];vec=[];amp=[];pix=[]
    for i,k in enumerate(cases):
        u,v,w,d=grid(*k);meta.append(u);vec.append(v);amp.append(w);pix.append(d)
        if i%6==5:print('completed',i+1,flush=True)
    np.savez(DIR/'raster.npz',vec=np.stack(vec),amp=np.stack(amp),pixels=np.stack(pix),meta=json.dumps(meta))

def data():
    z=np.load(DIR/'raster.npz')
    m=json.loads(str(z['meta']))
    return m,z['vec'],z['amp'],z['pixels']

def derive():
    m,p,n,d=data()
    c=p/np.maximum(n,1.e-12)
    roi=[zones(t) for t in d];names=list(roi[0])
    out=[]
    for k in [p,c,n]:
        y=np.zeros((len(k),2,10,len(names)))
        for i,r in enumerate(roi):
            for j,name in enumerate(names):
                y[i,...,j]=k[i][...,r[name]].mean(-1) if r[name].any() else np.nan
        out.append(y)
    return m,out,names
def report():
    m,r,names=derive()
    for idx,h in enumerate(['Old','New']):
        z=slice(None,18) if idx==0 else slice(18,None)
        for num,kind in enumerate(['signed','cosine']):
            X=r[num][z].mean(1)
            print(h,kind,names)
            for k in [2,3,4,5,7,9]:
                x=X[:,k]
                delta=x[:,[1,5,7]]-x[:,[0,4,6]]
                print(3+4*k,np.round(np.nanmean(x,axis=0),3),'sign',(delta>0).sum(0),'of',np.isfinite(delta).sum(0))
def same_location(meta,p,d):
    vals=[]
    for i,m in enumerate(meta):
        for j,o in enumerate(meta):
            if m['app']!=o['app'] or i==j:continue
            a,b=d[i]>0,d[j]>0
            y0,y1=np.where(a)[0].max(),np.where(b)[0].min()
            y,x=np.indices(a.shape)
            vert=(y>y0)&(y<y1)
            horiz=np.zeros_like(a)
            for r in range(len(a)):
                if a[r].any() and b[r].any():
                    horiz[r]=(x[r]>np.where(a[r])[0].max())&(x[r]<np.where(b[r])[0].min())
            header=y<4
            for n,u in enumerate([vert,horiz]):
                if not u.any():continue
                assert not ((a|b)&(u|header)).any()
                diff=p[i]-p[j]
                main=diff[...,u].mean(-1);ref=diff[...,header].mean(-1)
                vals.append(dict(app=m['app'],axis=n,a=m['case'],b=o['case'],size=int(u.sum()),
                    raw=main.tolist(),ref=ref.tolist(),effect=(main-ref).tolist()))
    return vals
def plot():
    m,ps,names=derive();m,p,n,d=data()
    pairs=same_location(m,p,d)
    f,axs=plt.subplots(3,2,figsize=(16.2,11.6),height_ratios=[1,1,1.14],layout='constrained')
    L=np.arange(3,40,4);summary=[]
    axes=['Later − earlier','Right − left','Below − above']
    palette=['#f4bb72','#75c0ed','#6edef0']
    for g,label in enumerate(['Original 18    ·    other app and distinct names','New 12    ·    original direction fixed']):
        ix=slice(None,18) if not g else slice(18,None)
        q=ps[0][ix].mean(1);assert np.isfinite(q).all()
        ax=axs[0,g]
        for k,geom in enumerate([2,0,1,3]):
            y=q[:,:,geom]
            ax.plot(L,y.mean(0),'o-',label=names[geom],ms=4,color=['#e68376','#8cb5ce','#80d7be','#e6b66f'][k])
        ax.set(ylabel='Signed projection    ·    K,V mean',title=label)
        ax.legend(ncols=2,fontsize=8)
        ax=axs[1,g];k=q[:,...,[1,5,7]]-q[:,...,[0,4,6]]
        yp=(k>0).mean(0)
        ax.imshow(yp.T,aspect='auto',cmap='BrBG',vmin=0,vmax=1,extent=(-.5,9.5,2.5,-.5))
        ax.set(yticks=range(3),yticklabels=axes,xticks=range(10),xticklabels=L,xlabel='Full attention block',
              title='Layouts with a positive difference    /    unchanged source cells only')
        for i,j in np.ndindex(yp.shape):
            ax.text(i,j,f'{int((k[:,i,j]>0).sum())} / {len(k)}\n{float(k[:,i,j].mean()):+.2f}',
                 ha='center',va='center',color='white' if abs(yp[i,j]-.5)>.29 else '#122333',fontsize=8)
        summary.append(dict(labels=names,apps=[j['app'] for j in m[ix]],cases=[j['case'] for j in m[ix]],
            signed=ps[0][ix].tolist(),cosine=ps[1][ix].tolist(),norm=ps[2][ix].tolist()))
        axs[0,g].set_xticks(L)
    for g in range(2):
        ax=axs[2,g]
        for j,app in enumerate(['shelf','wires','stamp','studio']):
            s=[v for v in pairs if v['app']==app and v['axis']==g]
            if not s:continue
            y=np.array([a['effect'] for a in s]).mean(1)
            print(g,app,len(s),'positive',np.sum(y>0,0),'mean',np.round(y.mean(0),2))
            c=['#74e2bf','#7fb9fa','#f5b467','#be95f8'][j]
            ax.plot(L,y.mean(0),'o-',ms=4,lw=2,color=c,label=app.title()+f'  ·  {len(y)} pairs')
        ax.set(xticks=L,title=['Same absolute rows    ·    later − earlier','Same absolute cells    ·    right − left'][g],
            xlabel='Full attention block',ylabel='Projection   ·   common header removed')
        ax.axhline(0,lw=.7,color='white');ax.legend(fontsize=8,ncols=2)
    f.suptitle('Where the requested option matches the selection    /    compare actual changes against screen position')
    publish('raster-path',f,dict(summary=summary,source=sha((DIR/'raster.npz').read_bytes()),pairs=pairs))

def gallery():
    meta,p,n,d=data()
    f,ax=plt.subplots(5,6,figsize=(17.3,10.5),layout='constrained')
    records=[]
    for i,m in enumerate(meta):
        a=ax.flat[i];v=p[i,:,5].mean(0)
        # White marks the entire boundary of every visually changed cell including antialiased edges.
        a.imshow(v,interpolation='nearest',vmin=-3,vmax=3,cmap='RdBu_r')
        a.contour((d[i]>0).astype(float),levels=[.5],colors=['#f8c949'],linewidths=1.2)
        a.axis('off');a.set_title(m['app'].title()+' '+str(m['case']),fontsize=10)
        records.append(dict(**m,map=v.tolist(),source_change=d[i].tolist()))
    f.suptitle('B23   /   all 30 layouts    ·    match projection, red positive and blue negative (±3)    ·    gold outlines changed pixels at 32 px resolution')
    publish('raster-atlas',f,dict(maps=records,source=sha((DIR/'raster.npz').read_bytes())))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
