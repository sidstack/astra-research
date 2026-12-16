"""Screen-space access to two alternative controls at the last query position. Dev layouts only."""
from pathlib import Path
from .interaction import *
def boxes():
    import tempfile
    from .referee import check,manifest,build,close,commitment
    sig=check('dev');raw=[]
    for i,row in enumerate(manifest('dev')):
        with tempfile.TemporaryDirectory(dir='work') as td:
            d,task,goal,keys=build(row,Path(td)/'state')
            assert commitment(row,d.capture(),task,goal)==sig[i]
            g,v=keys[-2];n=len(d.selections[g])
            rect=lambda w:list(w.geometry().getRect())
            raw.append([rect(d.selections[g][u]) for u in (v,(v+1)%n)]+[rect(d.status),rect(d.buttons['save'])])
            close(d)
    (P/'binding/boxes.json').write_text(json.dumps(raw))
def measure():
    from .attention import decode_att
    boxes=read(P/'binding/boxes.json')
    rows=read(P/'binding/rows.json')
    apps=[];records=[]
    mass=np.empty((24,2,2,2,10,16,5))
    for r in rows:
        t=decode_att(*origin(r))
        c=t['rc']-t['rc'].min(1,keepdims=True)
        x,y=(c[1]+.5)*32,(c[0]+.5)*32
        assert np.array_equal(c[0]*30+c[1],np.arange(600))
        def covers(a,b,w,h):
            dx=(np.minimum(a+w,x+16)-np.maximum(a,x-16)).clip(0)
            dy=(np.minimum(b+h,y+16)-np.maximum(b,y-16)).clip(0)
            return dx*dy/1024
        mask=np.stack([covers(*k) for k in boxes[r['i']]]+[np.ones(600)])
        assert np.allclose(mask[:-1].sum(1),[w*h/1024 for a,b,w,h in boxes[r['i']]])
        k=tuple(r[j] for j in ('i','q','s','b'))
        score=t['maps'][:,:,t['r']]@mask.T
        mass[k]=score
        if k[1:]==(0,0,0):apps.append(r['app'])
        records.append(dict(key=k,error_max=float(t['error'].max()),cos_min=float(t['cos'].min())))
    np.savez(P/'binding/roi.npz',mass=mass,apps=apps)
    (P/'binding/err.json').write_text(json.dumps(records))
def report():
    a=np.load(P/'binding/roi.npz');m=a['mass'];apps=a['apps'];rows=read(P/'binding/err.json')
    assert len(m)==len(apps)==24
    # Desired marker vs alternative, averaged within layout across identity, selection and status.
    d=m[...,0]-m[...,1]
    goal=(d[:,0]-d[:,1]).mean((1,2))*.5
    selected=(d[:,:,0]-d[:,:,1]).mean((1,2))*.5
    status=m[...,2].mean((1,2,3))
    desel=(d[:,0,1]-d[:,1,0]).mean(1)*.5
    agg={'Requested control − foil':goal,'Selected control − foil':selected,
        'Conflict · requested − selected':desel,'Status mass':status}
    f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    metrics={}
    for (name,u),ax in zip(agg.items(),axes.flat):
        mean=u.mean(0);v=u[apps=='shelf'].mean(0);w=u[apps=='wires'].mean(0)
        order=np.argsort(-np.minimum(v,w).ravel())[:5]
        print(name,[(int(i//16)*4+3,int(i%16),round(v.ravel()[i],3),round(w.ravel()[i],3)) for i in order])
        metrics[name]=dict(cases=u.tolist(),average=mean.tolist(),shelf=v.tolist(),wires=w.tolist())
        m1=max(abs(mean.ravel()))
        pic=ax.imshow(mean,cmap='BrBG' if name!='Status mass' else 'magma',vmin=-m1 if name!='Status mass' else 0,vmax=m1,aspect='auto')
        ax.set(ylabel='Block',xlabel='Head',yticks=range(10),yticklabels=range(3,40,4),title=name)
        f.colorbar(pic,ax=ax,label='Mean mass')
        for i in order[:3]:
            x,y=divmod(int(i),16);ax.scatter(y,x,edgecolor='white',marker='s',s=70,facecolor='none')
    print('Reconstruction',max(t['error_max'] for t in rows),min(t['cos_min'] for t in rows))
    publish('binding-regions',f,dict(measures=metrics,apps=apps.tolist(),checks=rows,rectangles=read(P/'binding/boxes.json')))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
