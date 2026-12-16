"""No rectangle knowledge in single-map pooling, used only as a measurement instrument."""
from .targetmap import *
def pool(x,width):
    n=width//2
    if not n:return x
    # Every center remains a candidate. Outside of screen is filled with the map-wide mean.
    y=x-x.mean((-1,-2),keepdims=True)
    z=np.pad(y,[(0,0)]*(y.ndim-2)+[(n+1,n),(n+1,n)]).astype('f8')
    t=z.cumsum(-2).cumsum(-1);w=width
    return (t[...,w:,w:]+t[...,:-w,:-w]-t[...,w:,:-w]-t[...,:-w,w:])/(w*w)
def analysis():
    import random
    from .splits import manifest
    p=P/'binding/dense.npy';a=np.load(p);cases=read(P/'binding/rows.json');rects=read(P/'binding/allboxes.json')
    base=read(WORK/'figures/target-map.json')['metrics']['data']
    allowed=set(map(int,np.load(P/'binding/keymap.npz')['case']))
    src=manifest('dev')
    boxes=[];i2={tuple(t[k] for k in ['i','q','s','b']):i for i,t in enumerate(cases)}
    alt=[]
    for i,t in enumerate(cases):
        m=rects[t['i']];v=m['targets'][t['q']];l,k,w,h=m['rect'][v]
        other=(-10,-10,0,0)
        if t['app']=='wires':
            r=random.Random(src[t['i']][2]);r.sample(range(24),16);r.sample(range(6),6);r.randrange(4);r.randrange(3)
            start=r.randrange(5)
            assert r.randrange(5)==m['targets'][0]
            other=(60,145+78*start,275,61)
        boxes.append([[l,k,w,h],other])
        alt.append(i2[t['i'],1-t['q'],t['s'],t['b']])
    b=np.array(boxes)
    widths=[1,3,5,7,9]
    byapp={};full=[]
    for w in widths:
        grid=pool(a,w)
        hits=[]
        for kind,tr in [('single',grid),('difference',grid-grid[alt])]:
            arg=tr.reshape(192,2,10,-1).argmax(-1)
            x=arg%30*32+16;y=arg//30*32+16
            def contains(k):
                l,u,v,z=b[:,k].T[:,:,None,None]
                return (x>=l)&(x<l+v)&(y>=u)&(y<u+z)
            primary=contains(0);secondary=contains(1)
            if kind=='single' and w==1:
                assert np.array_equal(primary,[r['ok'] for r in base])
                assert np.array_equal(secondary,[r['second'] for r in base])
            hits.append(dict(type=kind,x=x.tolist(),y=y.tolist(),primary=primary.tolist(),secondary=secondary.tolist()))
            for app in ['shelf','wires']:
                pick=[i for i,t in enumerate(cases) if t['app']==app and (kind=='single' or t['i'] in allowed)]
                table=byapp.setdefault(app,{}).setdefault(kind,[])
                table.append(dict(n=len(pick),w=w,strict=primary[pick].mean(0).tolist(),other=secondary[pick].mean(0).tolist()))
        full.append(dict(w=w,hits=hits))
    f,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for j,app in enumerate(['shelf','wires']):
        for h,kind in enumerate(['single','difference']):
            zz=byapp[app][kind];y=np.array([z['strict'] for z in zz]);other=np.array([z['other'] for z in zz])
            print(app,kind,zz[0]['n'],'B15 K',np.round(y[:,0,3],3),'source',np.round(other[:,0,3],3))
            m=0 if not h else 2
            for bidx in ([0,1] if not h else [0]):
                v=ax[j,m+bidx];pic=v.imshow(y[:,bidx],cmap='viridis',vmin=0,vmax=1,aspect='auto')
                v.set(title=app.title()+'    ·    '+('Single request, '+('keys' if bidx==0 else 'values') if not h else 'Two-goal difference, keys'),
                      yticks=range(5),yticklabels=widths,xticks=range(10),xticklabels=range(3,40,4),xlabel='Full attention block',ylabel='Pool width in tokens')
                for iy,ix in np.ndindex(y[:,bidx].shape):
                    r=y[iy,bidx,ix]
                    v.text(ix,iy,str(round(100*r)),fontsize=8,ha='center',va='center',color='black' if r>.56 else 'white')
    f.colorbar(pic,ax=ax[:,2].tolist(),label='Peak inside requested destination')
    publish('target-scales',f,dict(summary=byapp,rows=full))
if __name__=='__main__':analysis()
