"""Decompose the actual softmax read on matched pairs, separately from downstream causal use."""
from .regions import *
from .attention import quant,weights
from itertools import product,permutations
def phi(v):
    # Multilinear endpoint increments averaged over every path. Last axis is feature space.
    n=round(np.log2(len(v)))
    assert len(v)==2**n
    a=np.zeros((n,)+v[0].shape)
    for path in permutations(range(n)):
        i=0
        for k in path:
            j=i+(1<<k);a[k]+=v[j]-v[i];i=j
    return a/math.factorial(n)
import math
def readkeys(r):
    _,x,d=load(*origin(r));n=d[2,-1].size
    q=np.stack([d[32,k].reshape(2,8,256) for k in range(10)])
    k=quant(np.stack([d[30,j].reshape(n,2,256) for j in range(10)]))
    v=quant(np.stack([d[31,j].reshape(n,2,256) for j in range(10)]))
    return q,k,v,d[5,-1].ravel(),d[4,-1],np.stack([d[33,j].reshape(16,256) for j in range(10)])
def maskof(box,x,y):
    a,b,w,h=box
    return ((np.minimum(a+w,x+16)-np.maximum(a,x-16)).clip(0)*(np.minimum(b+h,y+16)-np.maximum(b,y-16)).clip(0))/1024
def decompose(U,V,roi):
    q,k,v=[np.stack([U[j],V[j]]) for j in range(3)]
    mass={};signals={};errors=[]
    for i,j in product(range(2),repeat=2):
        scores=np.einsum('lhat,lght->lhag',q[i],k[j])/16
        e=np.exp(scores-scores.max(-1,keepdims=True));p=e/e.sum(-1,keepdims=True)
        mass[i+2*j]=np.einsum('lhag,g->lha',p,roi).reshape(10,16)
        for r in range(2):
            o=np.einsum('lhag,lght->lhat',p,v[r]).reshape(10,16,256)
            signals[i+2*j+4*r]=o
            if i==j==r:
                gt=(U,V)[r][-1]
                errors.append(np.linalg.norm(gt-o)/np.linalg.norm(gt))
    z=phi(signals);delta=signals[7]-signals[0]
    err=float(np.max(np.abs(z.sum(0)-delta)))
    assert err<1e-4
    power=(delta.astype('f8')**2).sum(-1)
    projection=(z*delta).sum(-1)
    return phi(mass),power,projection,max(errors)
def run():
    cases=read(P/'binding/rows.json');boxes=read(P/'binding/boxes.json')
    rows=[]
    for i in range(24):
        r={tuple(x[k] for k in ('q','s','b')):x for x in cases if x['i']==i}
        pairs={t:readkeys(a) for t,a in r.items()}
        for axis,label in enumerate(['goal','selected','status']):
            for end in product(range(2),repeat=3):
                if end[axis]!=0:continue
                alt=list(end);alt[axis]=1
                U,V=pairs[tuple(alt)],pairs[end] # for goal / selection, receiver requests or selects 1, donor 0
                if axis==2:U,V=V,U # pending to saved
                if not (np.array_equal(U[3],V[3]) and np.array_equal(U[4],V[4])):continue
                z=U[4][1:,U[3]];z=z-z.min(1,keepdims=True)
                x,y=(z[1]+.5)*32,(z[0]+.5)*32
                rois=[maskof(box,x,y) for box in boxes[i]]
                roi=np.zeros(U[4].shape[1],np.float32)
                roi[U[3]]=rois[0]-rois[1] if axis<2 else rois[2]
                parts,power,proj,error=decompose(U,V,roi)
                rows.append(dict(case=i,app=r[end]['app'],factor=label,other=end,
                    addr=parts.tolist(),power=power.tolist(),read=proj.tolist(),err=float(error)))
        if i%6==5:print('layouts',i+1,flush=True)
    (P/'binding/path.json').write_text(json.dumps(rows))
def report():
    rows=read(P/'binding/path.json')
    groups={'B23 · goal':[5,[0,4]],'B23 · chosen':[5,[8,14]],'B31 · relation':[7,[5,6]],'B39 · late':[9,[8,11]]}
    variables=['goal','selected','status'];stats=[]
    f,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    for j,var in enumerate(variables):
        rr=[r for r in rows if r['factor']==var]
        ids=sorted({t['case'] for t in rr})
        ax=axes[0,j];a=axes[1,j]
        assert len(rr)==4*len(ids)
        for g,(name,(layer,heads)) in enumerate(groups.items()):
            def stat(recs):
                def get(k):return np.stack([r[k] for r in recs]).mean(0)[...,layer,heads].sum(-1)
                u=get('addr')/len(heads);p=get('power');v=get('read')/p
                assert abs(v.sum()-1)<1e-5
                return dict(addr=u.tolist(),v=v.tolist(),p=p)
            info=stat(rr)
            stats.append(dict(factor=var,pair=name,n=len(ids),overall=info,shelf=stat([r for r in rr if r['app']=='shelf']),wires=stat([r for r in rr if r['app']=='wires'])))
            print(var,len(ids),name,'address pp',np.round(np.array(info['addr'])*100,3),'read%',np.round(np.array(info['v'])*100,1))
            for k,(tag,col) in enumerate(zip(['Query','Keys','Values'],['#f8b876','#79ddc5','#a49aec'])):
                if k<2:ax.bar(g+(k-.5)*.34,100*info['addr'][k],width=.32,color=col,label=tag if g==0 else None)
                a.bar(g+(k-1)*.25,info['v'][k]*100,width=.23,color=col,label=tag if g==0 else None)
        for p in (ax,a):
            p.set(xticks=range(4),xticklabels=groups.keys())
            p.tick_params(axis='x',labelsize=8,rotation=15);p.axhline(0,color='w',lw=.75,alpha=.5)
        ax.set(title=['Change goal','Change selection','Change save status'][j]+f'    ·    {len(ids)} layouts',
            ylabel='Control mass contrast   ·   pp' if j<2 else 'Saved − pending status mass   ·   pp')
        a.set(ylabel='Share of head output change   ·   %')
    axes[1,0].legend(ncols=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.16))
    publish('routing',f,dict(stats=stats,error=max(t['err'] for t in rows),input=sha((P/'binding/path.json').read_bytes())))
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
