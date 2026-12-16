"""Downstream queries under observed last-position interventions. No changed terminal K,V assumed measured."""
from .query_account import *

def decomposition(Q,K,V,F,L,mask,tail):
    # Last position can change with earlier query surgery. Only use earlier positions for the main statistic.
    if not tail:
        K,V,mask=K[:,:-1],V[:,:-1],mask[:-1]
    p,p1=[softmax(q,K.transpose(1,0,2)) for q in Q]
    pmean=(p+p1)*.5
    fmean=(F[1]+F[0])*.5
    y,yp=[projection(P,V) for P in (p,p1)]
    R=rot(L)
    actual=np.einsum('jhd,hd->hj',R,yp*F[1]-y*F[0])
    delta=np.stack([p1-p,pmean])
    mix=np.stack([fmean,F[1]-F[0]])
    z=R[None]*mix[:,None,:,:]
    # Integrate the weighted values inside each prefix/image/suffix region.
    atr=np.einsum('kht,ti,htd->khid',delta,mask,V,optimize=True)
    out=np.einsum('khid,kjhd->khij',atr,z)
    assert np.allclose(out.sum((0,2)),actual,atol=1.e-6)
    return p,p1,normalize(out),normalize(actual),y

def norm(X):
    return np.sqrt((X*X).sum(-1))

def receiver(b,x,t,H,mix,mask,xprime,dprime):
    h=b*2+1
    q,k,v,y=unpack(t,b//4)
    q1=dprime[32,b//4].reshape(16,256).astype('f8')
    qq,f,g=gates(b,x[h-1],H[h-1]);q2,f2,_=gates(b,xprime[h-1],H[h-1])
    errors=[relative(qq[:,64:],q[:,64:]),relative(q2[:,64:],q1[:,64:])]
    assert max(errors)<.02,errors
    A=head().astype('f8')[:,None,:]*mix
    L,_=map_read(b,A,g,f)
    params=(np.stack([q,q1]),k,v[np.arange(16)//8],np.stack([f,f2]).astype('f8'),L,mask)
    p0,p1,R,M,c=decomposition(*params,False)
    t0,t1,R1,M1,y0=decomposition(*params,True)
    assert relative(y0,y)<.01 and np.allclose(t0[:,:-1]/(1-t0[:,-1:]),p0)
    # Fixed final-token K and V are counterfactual for the second branch. No estimate
    # of their difference is used to form the conditional Q path.
    return dict(receiver=b,query_error=errors,query=(norm(q1-q)/norm(q)).tolist(),gate=(norm(f2-f)/norm(f)).tolist(),
      tv=(abs(p1-p0).sum(1)*.5).tolist(),mass=((p1-p0)@mask[:-1]).tolist(),ref=t0[:,-1].tolist(),
      ref_delta=(t1[:,-1]-t0[:,-1]).tolist(),heads=M.tolist(),regions=R.tolist(),fixed=M1.tolist(),
      q_only=R[0].sum(1).tolist(),gate_only=R[1].sum(1).tolist(),
      short_norm=(norm(c-y0)/np.maximum(norm(y0),1.e-9)).tolist())

def run():
    src=sources();rows=[]
    table={(r['key'],r['block'],r['gain']):r for r in read(WORK/'query-account.json')}
    assert len(table)==504
    for j,r in enumerate(cohort()):
        x,t,H,mix,mask,T,L,_=primitives(r)
        for name,row in src[r['folder'],r['i']]:
            block=row['block']
            if block==39:continue
            u=table[r['key'],block,row['gain']]
            a,xprime,dprime=load(name,row['tag'])
            assert np.array_equal(x[:block*2+1],xprime[:block*2+1]) and a['ref']==[r['ds'],r['key']]
            for b in (35,39):
                if b<=block:continue
                z=receiver(b,x,t,H,mix,mask,xprime,dprime)
                if row['gain']==100:
                    assert np.max(abs(np.array(z['regions'])))==0 and not any(z['tv'])
                rows.append(dict(**{k:u[k] for k in ['key','group','task','label','block','gain','source','before','after','move','static','read']},**z))
        if j%28==27:print(j+1,flush=True)
    from collections import Counter
    print(Counter((r['block'],r['receiver'],r['gain']) for r in rows))
    (WORK/'receiver-query.json').write_text(json.dumps(rows))

def sample(rows,b,B,stage=None):
    return [r for r in rows if r['block']==b and r['receiver']==B and r['gain']!=100 and (not stage or r['source'].startswith(stage))]
def compare_change(s):
    # Equivalent to checking sign reversals and nonlinearities across reciprocal doses.
    a=sorted([r for r in s if r['gain']==75],key=lambda r:r['key'])
    b=sorted([r for r in s if r['gain']==125],key=lambda r:r['key'])
    assert len(a)==len(b)>0 and all(v['key']==w['key'] for v,w in zip(a,b))
    def turn(t):return (np.stack([r[t] for r in b])-np.stack([r[t] for r in a]))*.5
    def mean(t):return np.stack([r[t] for r in s]).mean(0)
    y=turn('move');z=turn('static')
    base=y-z
    paths={k:turn(k) for k in ['heads','q_only','gate_only','fixed']}
    assert np.allclose(paths['heads'],paths['q_only']+paths['gate_only'])
    def rows(W):
        return dict(final=r2(y,W),residual=r2(base,W),plus_sender=r2(y,W+z),
           mean=W.mean(0).tolist(),norm=np.linalg.norm(W))
    out=dict(n=len(b),queries=mean('query').tolist(),gates=mean('gate').tolist(),tv=mean('tv').tolist(),
        choice_mass=turn('mass').mean(0).tolist(),self_mass=mean('ref').tolist(),short=mean('short_norm').tolist(),
        error=np.max([r['query_error'] for r in s],0).tolist(),direct=rows(z),total=rows(y),mean=turn('regions').mean(0).tolist())
    for k,writes in paths.items():
        out[k]=[rows(W) for W in writes.transpose(1,0,2)]+[rows(writes.sum(1))]
    return out
def report():
    D=read(WORK/'receiver-query.json');out=[]
    for b,B in [(31,35),(31,39),(35,39)]:
        for stage in (['temp','cand'] if b==31 else ['temp']):
            s=sample(D,b,B,stage)
            o=compare_change(s)
            tasks=sorted({t['task'] for t in s})
            parts={k:compare_change([t for t in s if t['task']==k]) for k in tasks}
            out.append(dict(sender=b,receiver=B,stage=stage,all=o,by=parts))
            m=lambda k:np.round([r['final'][k] for r in o['heads']],2)
            print(b,B,stage,'max error',o['error'],'n',o['n'])
            print('COS',m('cosine'),'NORM',m('norm'))
            print('TV',np.round(o['tv'],3),'full',np.round([o[k][-1]['plus_sender']['cosine'] for k in ['heads','q_only','gate_only','fixed']],3))
            print('static',np.round(o['direct']['final']['cosine'],3),'R',np.round([o[k][-1]['residual']['cosine'] for k in ['heads','q_only','gate_only','fixed']],3))
            idx=5 if B==35 else 8
            h=o['heads'][idx]
            print('head',idx,'self',o['self_mass'][idx],'ΔL',h['final'],'noQ',o['gate_only'][idx]['final'])
            for t in ['tracking','verification']:
                u=parts[t]
                print(t,'raw,static,Q,G,total,head',np.round([4/3*x['mean'][1] for x in [u['total'],u['direct'],u['q_only'][-1],u['gate_only'][-1],u['heads'][-1],u['heads'][idx]]],3))
    (WORK/'receiver-summary.json').write_text(json.dumps(out))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
