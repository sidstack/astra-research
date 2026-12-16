"""Does the desktop target feature pick an arrow? Frozen spatial addresses and local key removal."""
from .angle_attention import *
from .reproles import P,basis
from .frames import panels
from .recurrent import cosine
from .gate_figures import palette
from .readtrace import head
BASE=FAMILY+['texture','relation']
ADDITIONAL=['perception','spatial','abstraction']
TESTS=BASE+ADDITIONAL
RANGES=['Control','Symbol','Label']
def roster(g):
    if g.split('-')[0] in ADDITIONAL:
        rows=sorted([dict(t,slot=t['label']) for t in panels()['compass'] if t['group']==g],key=lambda t:t['label'])
        assert [t['label'] for t in rows]==list(range(4))
        return rows
    if g.split('-')[0] in FAMILY:return bysrc(g)
    r=sorted([z for z in panels()['bridge1'] if z['group']==g],key=lambda z:z['slot'])
    assert len(r)==4
    return r
def boxes(f):
    if f in ('perception','spatial'):
        return tuple([[150+220*j-w/2,y,w,h] for j in range(4)] for y,w,h in [(300,170,200),(325,110,110),(437,60,50)])
    if f=='abstraction':
        coord=[(650+180*(j%2),170+244*(j//2)) for j in range(4)]
        return tuple([[x-w/2,y+a-h/2,w,h] for x,y in coord] for a,w,h in [(20,144,180),(0,110,110),(75,60,50)])
    if f in ('rotate','texture'):
        control=[[141+226*j-98,304,196,268] for j in range(4)]
        z=geometry('rotate')
        return control,z[1:5],z[5:]
    if f in ('occlusion','route'):
        control=geometry(f)[1:5]
        return control,control,control
    if f=='relation':
        coord=[(600+205*(j%2),180+270*(j//2)) for j in range(4)]
        return tuple([[x-w/2,y+a-h/2,w,h] for x,y in coord] for a,w,h in [(0,164,196),(-24,80,80),(62,60,54)])
    raise ValueError(f)
@lru_cache(2)
def measured(g):
    if g.split('-')[0] in FAMILY:return obs(g)
    folder=['att-bridge1','confirm-bridge1'][int(g.split('-')[1])]
    if g.split('-')[0] in ADDITIONAL:folder=folder.replace('bridge1','compass')
    ts=[]
    for r in roster(g):
        a,x,d=load(folder,r['i'])
        assert a['ref']==[folder.split('-')[1],r['key']]
        ts.append(d)
    return ts
def fields(g):
    t=measured(g)[0]
    assert all(np.array_equal(t[k,-1],r[k,-1]) for r in measured(g) for k in (2,3,4,5))
    z=[]
    for field in boxes(roster(g)[0]['f']):
        if len(t[5,-1].ravel())==600:im,r=masks(t,field)
        else:im,r=compass_masks(t,field)
        M=np.zeros((t[2,-1].size,4))
        M[im]=r.T
        assert M.min()>=0 and M.sum(1).max()<=1+1.e-12
        z.append(M)
    return np.stack(z),im
def directions():
    data=np.load(P/'binding/boxfeatures.npy',mmap_mode='r')
    keep=np.unique(np.load(P/'binding/keymap.npz')['case'])
    meta=read(P/'binding/allboxes.json')
    assert len(keep)==18
    def vector(k):
        u,v=meta[k]['targets']
        d=(data[k,0,:,:,0]-data[k,1,:,:,0]).mean((0,1))
        return .5*(d[:,u]-d[:,v])
    M=np.stack([vector(i) for i in keep]).mean(0)
    w=np.stack([t/np.linalg.norm(t) for t in M])
    assert np.allclose(w[3],basis(),rtol=1.e-5,atol=1.e-7)
    w[3]=basis()
    return w.astype('f8')
def match_orthogonal(direction,rng):
    w=direction.reshape(2,256)
    u=rng.normal(size=w.shape)
    u-=w*((u*w).sum(1)/np.square(w).sum(1))[:,None]
    u*=np.sqrt(np.square(w).sum(1)/np.square(u).sum(1))[:,None]
    assert np.allclose(np.square(w).sum(1),np.square(u).sum(1)) and np.allclose((u*w).sum(1),0)
    return u.ravel()
def oriented(a):
    # Columns in requested slot order. For turns this corresponds to the transformed angle.
    return np.stack([a[np.arange(4),(np.arange(4)+j)%4] for j in range(4)],axis=-1)
def geometry_score(v):
    centered=v-v.mean(0,keepdims=True)
    def run(z):
        o=oriented(z)
        return dict(choices=np.argmax(z,1).tolist(),hits=int(np.trace(z==z.max(1,keepdims=True))),
              values=o.tolist(),margins=(o[:,0,None]-o[:,1:]).tolist())
    return dict(raw=run(v),centered=run(centered))
def matrix(g,l):
    t=measured(g)
    q,y=[np.stack([d[j,l].reshape(16,256) for d in t]).astype('f8') for j in (32,33)]
    k,v=[quant(np.stack([d[j,l].reshape(-1,2,256) for d in t])).astype('f8') for j in (30,31)]
    return q,k,v,y
def probability(s):
    p=np.exp(s-s.max(-1,keepdims=True));return p/p.sum(-1,keepdims=True)
def readout(p,v):
    return np.einsum('ihqt,ithd->ihqd',p.reshape(4,2,8,-1),v).reshape(4,16,256)
def measure(g,l,w):
    r=roster(g);order=[t['slot'] for t in r]
    fields0,im=fields(g);Z=fields0[:,:,order]
    q,k,v,y=matrix(g,l)
    s=np.einsum('imhd,itmd->imht',q.reshape(4,2,8,256),k).reshape(4,16,-1)/16
    p=probability(s);Y=readout(p,v)
    err=relative(Y,y)
    assert err<.01
    P=k.reshape(4,-1,512)@w
    D=P-P.mean(0)
    value=[geometry_score(P@(R/R.sum(0))) for R in Z]
    mask=np.zeros(len(Z[0]));mask[im]=1
    area=np.stack([Z[0].sum(-1),mask,np.ones_like(mask)])
    def scores(a):
        theads=np.repeat(a.reshape(2,256),8,axis=0)
        dq=(q*theads[None]).sum(-1)/16
        ds=dq[...,None]*D[:,None,:]
        return ds
    def measurement(a):
        z=[]
        ds=scores(a)
        for R in area:
            t=probability(s-ds*R)
            # Movement of stock attributed to the removed coordinate in the post-cache geometry.
            Y1=readout(t,v)
            orig=C[1:]@Y.reshape(4,-1)
            change=C[1:]@(Y-Y1).reshape(4,-1)
            power=(orig*orig).reshape(3,16,-1).sum(-1)
            effect=(orig*change).reshape(3,16,-1).sum(-1)
            pshift=oriented(np.moveaxis((p-t)@Z[0],1,2)).mean(0)
            z.append((power,effect,pshift*100))
        return z
    rng=np.random.default_rng(1612000+l)
    baseline=measurement(w)
    others=[measurement(match_orthogonal(w,rng)) for j in range(8)]
    true_power=baseline[0][0]
    assert all(np.array_equal(t[0],true_power) for t in baseline)
    mass=oriented(np.moveaxis(p@Z[0],1,2)).mean(0)*100
    return dict(group=g,layer=l,error=err,slots=order,values=value,power=true_power.tolist(),mass=mass.tolist(),
         norm=float(np.linalg.norm(D)),delta=[d[1].tolist() for d in baseline],
         delta_control=[[d[1].tolist() for d in t] for t in others],
         shift=[d[2].tolist() for d in baseline],shift_control=[[d[2].tolist() for d in t] for t in others])
def run():
    w=directions();records=[]
    for f in BASE:
        for i in (0,1):
            g=f'{f}-{i}-1'
            for l in range(10):
                records.append(measure(g,l,w[l]))
        print(f,flush=True)
    (WORK/'angle-address.json').write_text(json.dumps(records))
def selected(r,H):
    P=np.array(r['power'])[:,H].sum()
    def projection(v):
        t=np.array(v)[...,H]
        z=t.sum(-1)
        return np.stack([z[...,0],z[...,1:].sum(-1),z.sum(-1)],-1)/P
    d=projection(r['delta'])
    c=projection(r['delta_control'])
    return d,c,np.array(r['shift'])[:,H].mean(1),np.array(r['shift_control'])[:,:,H].mean(2)
def report():
    data=read(WORK/'angle-address.json')
    for f in BASE:
        rows=[r for r in data if r['group'].split('-')[0]==f]
        print(f,'centered hits /8',np.array([[sum(t['values'][j]['centered']['hits'] for t in rows if t['layer']==l) for l in range(10)] for j in range(3)]))
        if f!='rotate':continue
        for l,H in [(3,[0,4])]+STAGES:
            for r in rows:
                if r['layer']==l:
                    d,c,m,mc=selected(r,H)
                    print(r['group'],l*4+3,H,'relative axis',np.round(d[:,0],4),'sham',np.round(abs(c[:,:,0]).mean(0),4),
                        'mass pp',np.round(m[0],4),'role',np.round(np.mean(r['values'][0]['centered']['values'],0),3))
def compass_masks(t,B):
    im=t[5,-1].ravel();z=t[4,-1][1:,im];z-=z.min(1,keepdims=True)
    assert np.array_equal(z[0]*30+z[1],np.arange(570))
    Y=z[0]*600/19;X=z[1]*32
    def mask(p):
        x,y,w,h=p
        return np.maximum(0,np.minimum(x+w,X+32)-np.maximum(x,X))*np.maximum(0,np.minimum(y+h,Y+600/19)-np.maximum(y,Y))/(32*600/19)
    return im,np.stack([mask(p) for p in B])
def compass():
    w=directions();D=[]
    for f in ADDITIONAL:
        for i in [0,1]:
            g=f'{f}-{i}'
            for l in range(10):
                D.append(measure(g,l,w[l]))
    (WORK/'angle-compass.json').write_text(json.dumps(D))
def summary():
    data=read(WORK/'angle-address.json')+read(WORK/'angle-compass.json')
    stats=[]
    for f in TESTS:
        for R in range(3):
            for k in ['raw','centered']:
                for l in range(10):
                    rows=[t for t in data if t['group'].split('-')[0]==f and t['layer']==l]
                    assert len(rows)==2
                    choice=[];opposite=[];marg=[];out=[];signed=[];sens=[];orders=[]
                    for t in rows:
                        rr=roster(t['group'])
                        V=np.array(t['values'][R][k]['values'])
                        m=V.argmax(-1);n=V.argmin(-1)
                        assert (m==0).sum()==t['values'][R][k]['hits']
                        shift=[r.get('sign',r.get('turn',int(f=='spatial'))) for r in rr]
                        order=[r['label'] for r in rr]
                        folder=('att-' if '-0' in t['group'] else 'confirm-')+('compass' if f in ADDITIONAL else 'bridge1')
                        pred=[observations(folder,r['i']) for r in rr]
                        actual=[(order.index(z)-j)%4 if z in order else -1 for j,z in enumerate(pred)]
                        orders.append(order);out.extend(actual);choice.extend(m.tolist());opposite.extend(n.tolist())
                        marg.extend(V.tolist());signed.extend(shift)
                        sens.extend((V[:,0]-V[:,2]).tolist())
                    c,s,d=[np.array(v) for v in (choice,signed,out)]
                    stats.append(dict(task=f,region=R,kind=k,block=l*4+3,target=int((c==0).sum()),copy=int((c==(-s)%4).sum()),
                        axis=int((c%2==0).sum()),inverse=int((c==(-2*s)%4).sum()),last=opposite.count(0),
                        used=int((c==d).sum()),unique=np.array(choice).tolist(),scores=marg,lasts=opposite,angle=signed,
                        slots=orders,decisions=out,signs=sens))
    return stats
@lru_cache(None)
def observations(folder,i):
    a,x,d=load(folder,i)
    assert a['pred']==int((x[-1]@head().T).argmax())
    return a['pred']
def stats():
    L=summary()
    (WORK/'angle-roles.json').write_text(json.dumps(L))
    for f in TESTS:
        T=[r for r in L if r['task']==f and r['region']==0 and r['kind']=='centered']
        H=[r for r in L if r['task']==f and r['region']==0 and r['kind']=='raw' and r['block']==15][0]
        print(f,'raw B15',[H[k] for k in ('target','copy','last')],'centered target',[r['target'] for r in T],
             'copy',[r['copy'] for r in T],'answer',T[0]['decisions'],'sign',T[0]['angle'][::4])
LABELS=['Arrow turn','Covered disk','Route','Texture','Missing letter','Glyph match','Glyph turn','Analogy']
def grid():
    a=read(WORK/'angle-roles.json')
    cols=['raw','centered','centered','centered'];keys=['target','target','copy','last']
    labels=['Required  ·  raw','Required  ·  centered','Unturned  ·  centered','Required ranked last  ·  centered']
    f,axes=plt.subplots(2,2,figsize=(15.7,9.5),layout='constrained')
    for j,p in enumerate(axes.flat):
        xt=range(3,40,4)
        v=np.array([[next(t[keys[j]] for t in a if t['task']==z and t['region']==0 and t['kind']==cols[j] and t['block']==b) for b in xt] for z in TESTS])
        if j==2:
            v[[2,4]]=-1
        pic=p.imshow(np.ma.masked_less(v,0),vmin=0,vmax=8,cmap='viridis',aspect='auto',interpolation='nearest')
        p.set(xticks=np.arange(10),xticklabels=list(xt),yticks=np.arange(8),yticklabels=LABELS,
             title=labels[j],xlabel='Block   ·   full option regions')
        for (i,k),z in np.ndenumerate(v):
            if z>=0:p.text(k,i,str(z),color='black' if z>=5 else 'white',ha='center',va='center')
        p.add_patch(plt.Rectangle((2.53,-.469),.94,7.94,fill=False,lw=1.6,edgecolor='#ff9774'))
        f.colorbar(pic,ax=p,ticks=[0,2,4,6,8],label='Choices out of 8')
    f.suptitle('Where a desktop key direction points    /    B15 boxed    ·    each task has two layouts with four related scenes')
    publish('cross-task-roles',f,dict(data=a,tasks=TESTS,regions=RANGES,feature_sha=sha(basis().tobytes())))
def erasure():
    data=read(WORK/'angle-address.json')+read(WORK/'angle-compass.json')
    f,ax=plt.subplots(2,2,figsize=(15,8.5),layout='constrained')
    vals=[];titles=['B23  /  0,4     ·     whole options','B23  /  10,13     ·     whole options']
    for j,H in enumerate(([0,4],[10,13])):
        m=[];d=[];u=[]
        for test in TESTS:
            r=[t for t in data if t['layer']==5 and t['group'].split('-')[0]==test]
            assert len(r)==2
            y=[selected(t,H) for t in r]
            m.append(np.stack([v[2][0] for v in y]))
            d.append(np.stack([v[0][:,-1] for v in y]))
            u.append(np.stack([v[1][:,:,-1] for v in y]))
        m=np.array(m);d=np.array(d);u=np.array(u)
        x=np.arange(len(TESTS));p=ax[0,j]
        for k,label in enumerate(['Required','Next','Two away','Previous']):
            c=m[:,:,k]
            p.bar(x+(k-1.5)*.192,c.mean(1),.175,label=label,color=palette[k])
            p.scatter(np.repeat(x+(k-1.5)*.192,2),c.ravel(),color='white',edgecolors='black',lw=.4,s=11,zorder=3)
        p.set(title=titles[j],ylabel='Mass lost on erasure  ·  pp',xticks=x,xticklabels=LABELS)
        p.tick_params(axis='x',rotation=25,labelsize=8)
        p.legend(ncols=4,fontsize=8);p.axhline(0,lw=.62,color='white')
        p.set_ylim(p.get_ylim()[0],p.get_ylim()[1]*1.18)
        p=ax[1,j]
        for k,(z,label) in enumerate([(d[:,:,0],'Option'),(d[:,:,1],'Image'),(d[:,:,2],'Sequence'),(u[:,:,:,1],'Image control')]):
            c=z.reshape(len(TESTS),-1)
            p.bar(x+(k-1.5)*.2,c.mean(1)*100,.18,label=label,color=palette[k])
            p.scatter(np.repeat(x+(k-1.5)*.2,c.shape[1]),c.ravel()*100,color='white',edgecolors='black',s=9 if k<3 else 4,lw=.4,zorder=3,alpha=1. if k<3 else .6)
        p.axhline(0,lw=.62,color='white')
        p.set(title='Reconstructing the attention read with one coordinate removed',ylabel='Projection on original change (%)',xticks=x,xticklabels=LABELS)
        p.tick_params(axis='x',rotation=25,labelsize=8)
        p.set_ylim(p.get_ylim()[0],p.get_ylim()[1]*1.28)
        p.legend(ncols=4,fontsize=8,loc='upper center')
        vals.append(dict(heads=H,measure=m.tolist(),response=d.tolist(),orthogonal=u.tolist()))
    f.suptitle('Within-quartet removal of a desktop feature    /    query and values fixed    ·    two layouts, eight norm-matched controls')
    publish('spatial-erasure',f,dict(data=data,terms=vals,order=TESTS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
