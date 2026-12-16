"""Between the read and the writer. Orthogonal angle decomposition of the four-stream increments."""
from .axis import *
from .writers import final,loadweights
@lru_cache(None)
def W():return loadweights()
def final_effect(H):
    o,g,n,b=final(W(),H)
    base=H.reshape(-1,4,2048)
    norm=(1+W()['output_hc_norm.weight']).reshape(1,4,2048)/np.sqrt(np.mean(base*base,axis=2,keepdims=True)+1.e-6)
    a=(g.reshape(-1,4,2048)*norm*.25)
    assert np.allclose((a*base).sum(1),o,atol=1.e-5)
    return a.astype('f8'),o
def gather(group):
    r=bysrc(group)
    H=[];X=[]
    for t in r:
        a,x,d=load('residual-b',t['i'])
        assert a['ref']==['bridge1',t['key']]
        assert np.array_equal(x,Xsource(group)[t['label']])
        H.append(np.stack([d[23,h].ravel() for h in range(81)]))
        X.append(x)
    return np.stack(H),np.stack(X),np.array([t['label'] for t in r])
def Xsource(group):return X(group)[0]

def harmonic(y):
    assert y.shape[0]==4 and y.shape[-1]==4
    u=np.einsum('ai,i...j,bj->ab...',C[1:],y,C[1:])
    return np.stack([u[0,0]*.5,(u[1,1]+u[2,2])*.5])
def effects(H,x,order):
    assert np.all(H[:,0]==H[0,0])
    mean,calc=final_effect(H[:,-1])
    a=mean.mean(0)
    # one common coefficient for all four conditions
    A=(head()[order,None,:]*a[None]).reshape(4,-1)
    delta=np.diff(H.astype('f8'),axis=1,prepend=np.zeros_like(H[:,:1]))
    direct=delta@A.T
    gdelta=mean-a[None]
    hm=H[:,-1].astype('f8').reshape(4,4,-1)
    cent=hm.mean(0)
    gating=(gdelta*cent).sum(1)@head()[order].T
    cross=(gdelta*(hm-cent)).sum(1)@head()[order].T
    measured=x[:,-1]@head()[order].T
    pred=calc@head()[order].T
    assert np.allclose(pred,direct.sum(1)+gating+cross,atol=2.e-4)
    tail=measured-pred
    sense=harmonic(np.concatenate([direct,gating[:,None],cross[:,None],tail[:,None]],1))
    assert np.allclose(sense.sum(1),harmonic(measured),atol=3.e-4)
    return A,sense,relative(calc,x[:,-1])
def strength(H):
    z,e=decomposition(H.astype('f8'))
    assert abs(z[:,0]).max()<1.e-9
    r=np.diff(z,axis=1,prepend=np.zeros_like(z[:,:1]))
    p=z-r
    contribution=(r*(z+p)).sum(-1)
    norm=(r*r).sum(-1);total=(z*z).sum(-1)
    assert np.allclose(total,np.cumsum(contribution,axis=1),atol=1.e-5)
    return dict(fraction=e[0].tolist(),increment=contribution.tolist(),write=norm.tolist(),power=total.tolist())
def table():
    rows=[]
    for g in groups():
        H,x,order=gather(g)
        A,y,err=effects(H,x,order)
        v=strength(H);m=strength(x)
        rows.append(dict(group=g,error=err,order=order.tolist(),signed=y.tolist(),stream=v,read=m))
    (WORK/'harmonics.json').write_text(json.dumps(rows))
def stats():
    records=read(WORK/'harmonics.json')
    for f in FAMILY:
        r=[v for v in records if v['group'].startswith(f+'-')]
        print(f,max(t['error'] for t in r))
        for k in ['read','stream']:
            frac=np.array([t[k]['fraction'] for t in r])
            P=np.array([t[k]['power'] for t in r])
            E=np.array([t[k]['write'] for t in r])
            ratio=E[:,:,47]/E[:,:,47].sum(1,keepdims=True)
            print(k,'h46/7',np.round(frac[:,46:48],2).tolist(),'write',np.round(ratio[:,0],2),'growth',np.round((P[:,:,47]/P[:,:,46]).mean(0),2))
        y=np.stack([t['signed'] for t in r])
        for m in y.mean(0):
            ix=[int(k) for k in np.argsort(-abs(m))[:7]]
            print('sum',round(float(m.sum()),3),'h47',round(float(m[47]),4),'largest',list(zip(ix,np.round(m[ix],3).tolist())))
def draw():
    path=WORK/'harmonics.json';records=read(path)
    f,ax=plt.subplots(3,2,figsize=(16,11.1),layout='constrained')
    palette=['#72d8bb','#f5b66a','#ba9cff']
    for i,title in enumerate(['Quarter-turn arrow','Occluded disk','Five-move route']):
        R=[r for r in records if r['group'].startswith(FAMILY[i]+'-')]
        p=ax[i,0]
        frac=np.array([r['stream']['fraction'] for r in R]);y=np.array([r['read']['fraction'] for r in R])
        change=np.array([r['stream']['write'] for r in R])[:,:,47]
        for x in frac:p.plot(np.arange(1,81),x[1:],color='#8397b2',alpha=.57,lw=.7)
        p.plot(np.arange(1,81),frac.mean(0)[1:],lw=2,c=palette[0],label='Four streams')
        p.plot(np.arange(1,81),y.mean(0)[1:],lw=1.6,c=palette[1],label='Mixed read')
        p.scatter(np.repeat(47,4),change[:,0]/change.sum(1),c=palette[2],s=28,label='B23 write',zorder=5)
        p.axvline(47,c='#becbd3',lw=.5)
        p.set(title=title,ylabel='Axis fraction',xlabel='Read number h',ylim=(0,1))
        if not i:p.legend(fontsize=8,ncols=3)
        p=ax[i,1]
        val=np.stack([r['signed'] for r in R]).mean(0)
        names=['≤46','47','48–54','55','56–62','63','64–70','71','72–78','79','80','Mix','Product','BF16']
        starts=[0,47,48,55,56,63,64,71,72,79,80,81,82,83,84]
        for k in [0,1]:
            v=[val[k,a:b].sum() for a,b in zip(starts,starts[1:])]
            p.bar(np.arange(len(v))+(k-.5)*.35,v,.33,label=['Axis','Signed direction'][k],color=palette[k])
        p.axhline(0,lw=.7,c='white');p.set(xticks=range(len(v)),xticklabels=names,ylabel='Contribution to digit contrast',
            xlabel='Write or mixing term',title='What reaches the output at a common final read')
        if not i:p.legend(fontsize=8)
        p.tick_params(axis='x',rotation=26,labelsize=8)
    f.suptitle('Spatial variation and output alignment    /    four layouts per task, every signed term included')
    publish('axis-writes',f,dict(records=records,source=sha(path.read_bytes())))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
