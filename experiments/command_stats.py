"""Uncertainty over layouts, paired interventions, and the two operations on the command words."""
from .command_route import *
from itertools import product
def restore(y):
    # Coordinates from the balanced 2x2 design to the four outputs, relative to other words.
    return y[...,3:4]+.5*y[...,:3]@np.array([[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
def description():
    D=read(WORK/'actions.json')
    for r in D:
        if 'terminal' not in r:continue
        _,_,_,start,other=basis()
        v=np.array(r['lexical'])
        assert np.allclose(v[start]-v[other].mean(),restore(np.array(r['terminal'])))
    data,Z=arrays()
    out=[];sums=[]
    for arm in ARMS:
        for b in BLOCKS:
            ix=mask(data,b,arm)
            if arm=='strict':
                R=[v['actual'] for v,k in zip(data,ix) if k]
                Y=Z['direct'][ix].sum(2);U=np.array([r['signal'] for r in R])
                C=Z['direct'][ix,:,:2];V=np.array([r['cues'] for r in R])
                sums.append(dict(block=b,error=relative(Y,U),cos=cosine(Y,U),cue=relative(C,V),cue_cos=cosine(C,V)))
            for h in {23:[0],31:[6],35:[2,5,11,13,14],39:[2,3,8]}[b]:
                val=Z['value'][ix,:2,h];raw=Z['unit'][ix,:2,h,1]
                A,B=restore(val),restore(raw)
                # Row zero denotes the click position, row one denotes done.
                id_op=np.stack([A[:,0,1]-A[:,0,0],A[:,1,0]-A[:,1,1]],-1)
                case=np.stack([A[:,0,1]-A[:,0,3],A[:,1,0]-A[:,1,2]],-1)
                title=np.stack([A[:,0,3]-A[:,0,2],A[:,1,2]-A[:,1,3]],-1)
                ratio=np.log(Z['mass'][ix,h,1]/Z['mass'][ix,h,0])
                cells=[]
                for t,ell,z in zip([r for r,ok in zip(data,ix) if ok],ratio,A):
                    cells.append(dict(loc=t['layout'],cond=t['condition'],app=t['app'],odds=float(ell),word=z.tolist()))
                out.append(dict(arm=arm,block=b,h=h,n=len(val),delta=val.mean(0).tolist(),avg=A.mean(0).tolist(),unit=B.mean(0).tolist(),
                    shift=(Z['rank'][ix,:2,h]==1).sum(0).tolist(),last=Z['last'][ix,:2,h].sum(0).tolist(),
                    lower=(id_op>0).sum(0).tolist(),matching_case=(case>0).sum(0).tolist(),title=(title>0).sum(0).tolist(),
                    condition=cells))
    (WORK/'command-cues.json').write_text(json.dumps(dict(summary=sums,series=out)))
    for t in out:
        if t['block']==39 and t['h'] in (2,3):
            r=t['condition'];g=[]
            for i in sorted(set(j['loc'] for j in r)):
                sub=[v for v in r if v['loc']==i];v={u['cond']:u['odds'] for u in sub}
                g.append([v['clean']-max(b for a,b in v.items() if a!='clean'),v['clean'],max(b for a,b in v.items() if a!='clean')])
            print(t['arm'],t['h'],t['lower'],t['matching_case'],t['title'],'order',np.sum(np.array(g)>0,0),'rank',t['shift'])
    print('relative',[(s['block'],round(s['error'],3)) for s in sums])
PAIRS=[('state73','gate73'),('state77','gate77'),('head73','orth73'),('head77','orth77')]
def test():
    D=read(WORK/'command-route.json')
    loc=sorted({r['layout'] for r in D if r['kind']=='head77'})
    assert len(loc)==8
    def stats(r):
        return np.r_[r['query'],np.array(r['actual'])[:,0],r['measured'][0]]
    def grouped(k,i):
        U=[t for t in D if t['kind']==k and t['layout']==i]
        assert len(U)==4 and len(set((t['case'],t['sign']) for t in U))==4
        return np.mean([stats(r) for r in U],0)
    mat=np.array([[[grouped(k,i) for i in loc] for k in trial] for trial in PAIRS])
    gap=mat[:,0]-mat[:,1]
    X=gap.transpose(1,0,2).reshape(8,-1)
    signs=np.array(list(product([-1,1],repeat=8)))
    t=np.abs(signs@X)/np.maximum(np.linalg.norm(X,axis=0),1.e-15)
    p=(t>=t[-1]-1.e-10).mean(0)
    adj=(t.max(1,keepdims=True)>=t[-1]-1.e-10).mean(0)
    assert np.all(adj>=p)
    rng=np.random.default_rng(81287)
    interval=np.percentile(X[rng.integers(0,8,(10000,8))].mean(1),[2.5,97.5],axis=0)
    summary=[]
    for j,pair in enumerate(PAIRS):
        rows=[]
        for h in range(gap.shape[-1]):
            idx=j*gap.shape[-1]+h
            rows.append(dict(site=h,means=mat[j,:,:,h].mean(1).tolist(),effect=X[:,idx].mean(),n=int((X[:,idx]>0).sum()),
                t=t[-1,idx],p=p[idx],adjusted=adj[idx],low=interval[0,idx],high=interval[1,idx]))
        print(pair,[[round(r[k],4) for k in ['effect','p','adjusted','low','high']] for r in [rows[3],rows[19],rows[-1]]])
        summary.append(rows)
    payload=dict(layouts=loc,apps=[next(r['app'] for r in D if r['layout']==i) for i in loc],arms=PAIRS,summary=summary,raw=mat.tolist(),difference=gap.tolist())
    (WORK/'command-controls.json').write_text(json.dumps(payload))
def closure():
    D=read(WORK/'command-route.json');rows=[]
    for kind in dict.fromkeys(r['kind'] for r in D):
        U=[r for r in D if r['kind']==kind]
        if kind in ['control','self']:continue
        def A(k):return np.stack([r[k] for r in U])
        R=A('terms');W=A('actual')
        z=dict(kind=kind,n=len(U),by=[])
        for h in range(16):
            y=W[:,h,0];m=R[:,:4,h,0].sum(1)
            a=A('query')[:,h];b=A('alternative')[:,h]
            z['by'].append(dict(h=h,relative=relative(m,y),cosine=cosine(m,y),shift=relative(b,a),agree=int((a*b>0).sum()),
                  codes=y.tolist(),conditional=m.tolist(),pred=a.tolist(),alt=b.tolist()))
        rows.append(z)
    (WORK/'command-closure.json').write_text(json.dumps(rows))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
