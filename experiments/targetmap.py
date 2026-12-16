"""Read the requested control from a single model pass. No test-time control rectangles in the map."""
from .grounddecode import *
def directions():
    m=read(P/'binding/allboxes.json')
    a=read(WORK/'figures/ground-decoding.json')['metrics']['Keys']
    X=np.load(P/'binding/boxfeatures.npy',mmap_mode='r')
    D=np.zeros((24,2,10,512),dtype='f4')
    for i,t in enumerate(m):
        u,v=t['targets']
        diff=(X[i,0]-X[i,1]).mean((0,1))
        D[i]=(diff[:,:,u]-diff[:,:,v])*.5
    w=np.stack([D[t['train']].mean(0) for t in a])
    return w/np.linalg.norm(w,axis=-1,keepdims=True)
def render(r,v):
    rr=v[3];z=v[4][1:,rr];z=z-z.min(1,keepdims=True)
    assert np.array_equal(z[0]*30+z[1],np.arange(600))
    m=np.stack([x[:,rr,:,:].reshape(10,600,512) for x in v[1:3]])
    return np.einsum('tlnd,tld->tln',m,r).reshape(2,10,20,30)
def gather():
    dirs=directions()
    source=read(P/'binding/rows.json')
    paths=[]
    for t in source:
        paths.append(render(dirs[t['i']],readkeys(t)))
    np.save(P/'binding/dense.npy',np.stack(paths))
def report():
    p=P/'binding/dense.npy';a=np.load(p);cases=read(P/'binding/rows.json');rects=read(P/'binding/allboxes.json')
    assert len(cases)==len(a)==192
    points=a.reshape(192,2,10,-1).argmax(-1)
    rows=[]
    for v,t in zip(points,cases):
        u=rects[t['i']];l,k,w,h=u['rect'][u['targets'][t['q']]]
        x=v%30*32+16;y=v//30*32+16
        ok=(x>=l)&(x<l+w)&(y>=k)&(y<k+h)
        other=np.zeros_like(ok)
        if t['app']=='wires':
            from .splits import manifest
            import random
            row=manifest('dev')[t['i']]
            rng=random.Random(row[2]);rng.sample(range(24),16);rng.sample(range(6),6);rng.randrange(4);rng.randrange(3)
            first=rng.randrange(5)
            assert rng.randrange(5)==u['targets'][0]
            other=(x>=60)&(x<335)&(y>=145+78*first)&(y<206+78*first)
        rows.append(dict(i=t['i'],q=t['q'],s=t['s'],b=t['b'],app=t['app'],rect=[l,k,w,h],x=x.tolist(),y=y.tolist(),ok=ok.tolist(),
                         second=other.tolist(),chance=w*h/960/640))
    fig,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained',gridspec_kw=dict(width_ratios=[1.3,1,1]))
    for i,app in enumerate(['shelf','wires']):
        choose=[t for t in rows if t['app']==app]
        z=np.stack([t['ok'] for t in choose]);p2=np.stack([t['second'] for t in choose])
        print(app,'requested',z.sum(0),'either',(z|p2).sum(0))
        left=ax[i,0];xx=np.arange(3,40,4)
        for k,c in enumerate(['Keys','Values']):left.plot(xx,z[:,k].mean(0),lw=2,label=c,marker='o')
        if i:left.plot(xx,(z|p2)[:,0].mean(0),ls='--',label='Keys, either required')
        left.axvline(15,ls=':',color='white',alpha=.6)
        left.axhline(np.mean([t['chance'] for t in choose]),ls=':',color='#ffbd71',label='Target area')
        left.set(xticks=xx,ylim=(-.04,1.05),title=app.title()+'   ·   single image, all 600 tokens',xlabel='Block',ylabel='Peak inside destination')
        left.legend(fontsize=8)
        case=choose[0]['i']
        for q in [0,1]:
            j=next(i for i,t in enumerate(cases) if t['i']==case and t['s']==t['b']==0 and t['q']==q)
            r=rows[j];sup=cases[j]
            v=ax[i,q+1];img=Image.open(sup['im'])
            v.imshow(img,extent=(0,960,640,0),alpha=.85)
            mats=a[j,0,3]
            v.imshow(mats,extent=(0,960,640,0),alpha=.67,cmap='magma',vmin=np.percentile(mats,10),vmax=mats.max(),interpolation='nearest')
            v.plot(r['x'][0][3],r['y'][0][3],marker='+',ms=17,color='cyan',markeredgewidth=2)
            goal=rects[case]['name'][rects[case]['targets'][q]]
            v.set_title(f'Block 15   ·   requested {goal}, peak +')
            v.axis('off')
    publish('target-map',fig,dict(data=rows,dense=sha(p.read_bytes())))
if __name__=='__main__':
    for k in sys.argv[1:]:globals()[k]()
