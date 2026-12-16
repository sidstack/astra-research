"""Signed measures for the command decision and competing lexical coordinates, including live reciprocal exchanges."""
from .action_path import *
@lru_cache(None)
def aligned():
    return {(r['layout'],r['condition']):r for r in get(read(WORK/'actions.json'),'strict')}
def measure():
    data=aligned()
    rows=[]
    for study in ['deskvision','deskpatch','headtest','valpair','late-evidence']:
        plan=read(WORK/'plans'/study/'plan.json')
        words,D,c,start,other=basis()
        for p in plan:
            i,k=p['case'],p['condition'];other_k=p.get('donor','clean')
            z=data[i,k];u=data[i,other_k]
            a,x,d=load(study,p['tag'])
            assert a['request']==z['request'] and a['donor']==p['sha']
            before=np.array(z['terminal']);donor=np.array(u['terminal'])
            y=contrasts(x[-1]@D.T)
            if p['kind']=='self':assert np.allclose(y,before,atol=1.e-6)
            if p['kind']=='whole':assert np.allclose(y,donor,atol=1.e-6)
            direction=1 if other_k=='clean' else -1
            key=p['kind'] if study!='valpair' else str(p['site'])+'-'+p['kind']
            rows.append(dict(layout=i,app=z['app'],source=k,donor=other_k,sign=direction,control=study,kind=key,case=k if k!='clean' else other_k,
                target=((donor-before)*direction).tolist(),move=((y-before)*direction).tolist(),final=y.tolist(),
                changed=sha(a['answer'].encode())!=z['verbatim'],before=z['word'],after=actual(a,k)['word'],goal=u['word']))
        print(study,len(plan),flush=True)
    (WORK/'action-swaps.json').write_text(json.dumps(rows))
def paired():
    _,D,c,_,_=basis()
    arr=[]
    for i in range(24):
        T=[];Y=[];R=[]
        for k in S:
            a,x,d=load('desk-writer',f'{i}-{k}')
            row=aligned()[i,k]
            assert a['request']==row['request']
            y=x[-1].astype('f8')@D.T
            assert np.allclose(y,row['lexical'])
            T.append(np.stack([d[25,j].ravel() for j in range(81)]))
            Y.append(contrasts(y))
            R.append(row['app'])
        H=np.stack(T)
        G,out=final_effect(H[:,-1])
        def write(T,a):
            delta=np.diff(T,axis=0,prepend=np.zeros_like(T[:1]))
            return delta.reshape(-1,8192)@((c@D)[:,None,:]*a).reshape(6,8192).T
        g=c@D
        for j,k in enumerate(S):
            exact=write(H[j].astype('f8'),G[j])
            assert np.allclose(exact.sum(0),out[j]@g.T,atol=.0001)
            term=Y[j]-exact.sum(0)
            rec=dict(layout=i,app=R[j],condition=k,writes=exact.tolist(),drift=term.tolist(),total=Y[j].tolist())
            if j:
                h0,h1=[t.astype('f8') for t in H[[0,j]]]
                change=write(h0-h1,G[[0,j]].mean(0))
                mix=write(.5*(h0+h1),G[0]-G[j])
                assert np.allclose((change+mix).sum(0),(out[0]-out[j])@g.T,atol=.00015)
                rec.update(pair=change.tolist(),mix=mix.sum(0).tolist(),gap=(Y[0]-Y[j]).tolist(),
                    residual=(Y[0]-Y[j]-(change+mix).sum(0)).tolist())
            arr.append(rec)
    (WORK/'action-writes.json').write_text(json.dumps(arr))
def aggregate(rows):
    arr=lambda k:np.array([r[k] for r in rows])
    m=arr('move');u=arr('target');n=np.sum(u*u,0)
    return dict(n=len(rows),avg=m.mean(0).tolist(),std=m.std(0).tolist(),gain=u.mean(0).tolist(),positive=(m>0).sum(0).tolist(),
        rel=((m*u).sum(0)/np.maximum(n,1.e-10)).tolist(),changed=int(arr('changed').sum()),
        start=int((arr('before')!=arr('after')).sum()),complete=int(sum(r['after']=='done' for r in rows)))
def summarize():
    d=read(WORK/'action-swaps.json');out=[]
    for key in dict.fromkeys((r['control'],r['kind']) for r in d):
        rows=[r for r in d if (r['control'],r['kind'])==key]
        for state in S[1:]:
            R=[r for r in rows if r['case']==state]
            entry=dict(control=key[0],kind=key[1],state=state,all=aggregate(R))
            for s,v in [(1,'clean_in'),(-1,'clean_out')]:
                t=[r for r in R if r['sign']==s]
                if t:entry[v]=aggregate(t)
            out.append(entry)
        if key[0] in ('valpair','late-evidence') or key[1] in ('local','whole','relation','goal'):
            print(key[1],[np.round(t['all']['avg'][:4],2).tolist() for t in out[-2:]])
    (WORK/'action-swap-summary.json').write_text(json.dumps(out))
    R=read(WORK/'action-writes.json')
    for k in S:
        rows=[r for r in R if r['condition']==k]
        for mode in (['writes','pair'] if k!='clean' else ['writes']):
            y=np.stack([r[mode] for r in rows]).mean(0)
            print(k,mode,[(str(np.argsort(-abs(z))[:5]),str(np.round(z[np.argsort(-abs(z))[:5]],2))) for z in y.T[:4]])
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
