"""Propagate measured late interventions to an attention log ratio and check the actual head's coded write."""
from .action_copy import *
from .last_read import info
from .recurrent import get
from .writers import roundbf
from .downstream import computational
from .signed_gate import Wout
from .attention_gate import gates
from .features import gain
from .action_swaps import aligned
POS=[31,64]
def phase_vector(q):
    return q[:,:32].astype('f8')+q[:,32:64].astype('f8')*1j
def rotation(u,v,rows):
    z=(phase_vector(v)[rows]*phase_vector(u)[rows].conj()).sum(0)
    return z/np.maximum(abs(z),1.e-20)
def apply(q,ph):
    r=phase_vector(q)*ph
    return np.concatenate([r.real,r.imag,q[:,64:]],1)
def phi(q,k):
    key=k[:,64]-k[:,31]
    return (q*key[np.arange(16)//8]).sum(1)/16
def mass(q,k):
    s=softmax(q,k.transpose(1,0,2))
    l=phi(q,k)
    assert np.allclose(l,np.log(s[:,64]/s[:,31]),atol=1.e-6)
    return s
def residual(H):
    return final_effect(H[25,80].reshape(1,-1))[0][0]
@lru_cache(None)
def record(i,c):
    a,x,d,t,r=info(i,c);q0=gates(39,x[78],d[25,78])[0]
    assert t[2,-1][0,POS].tolist()==[4066,2725]
    ph=rotation(q0,r['q'],np.arange(8,16))
    s=apply(q0,ph);z=r['q']
    e=relative(s[:8,:64],z[:8,:64])
    dot=phi(s,r['k'])-phi(z,r['k'])
    return dict(ph=ph,q=q0,error=e,logerr=dot,actual=phi(z,r['k']),gain=residual(d))
def check():
    z=[]
    for i in range(24):
        for c in S:
            a=record(i,c);y=record(i,'clean' if c!='clean' else 'pending')
            t,m,x,bank,r=info(i,c)
            rx=apply(a['q'],y['ph'])
            res=phi(rx,r['k'])-a['actual']
            z.append(dict(case=i,k=c,err=a['error'],q=relative(rx,r['q']),rot=relative(rx[:,:64],r['q'][:,:64]),
                log=a['logerr'].tolist(),held=res.tolist(),ratio=a['actual'].tolist()))
    print('phase',np.max([r['err'] for r in z]),np.max([r['q'] for r in z]),np.max([r['rot'] for r in z]),
           'log max',np.max(abs(np.stack([r['held'] for r in z]))),'h3',np.max(abs(np.stack([r['held'] for r in z])[:,3])))
    (WORK/'phase-odds.json').write_text(json.dumps(z))

def split(p0,p1,V,qA,qB):
    # p includes the whole context, A,B are readout maps for each gated head.
    # Signed conditional contribution of the two cue values by exact symmetric differences.
    def cues(P):
        P=P[:,POS]
        return P.sum(1),P[:,1]/P.sum(1)
    a,t=cues(p0);b,u=cues(p1)
    m,s=(a+b)*.5,(t+u)*.5
    y,z=[np.einsum('ht,htd->hd',p,V) for p in [p0,p1]]
    val=V[:,POS,:];M=(qA+qB)*.5
    cv=np.einsum('jhd,htd->htj',M,val)
    change=(cv[:,1]-cv[:,0])
    decision=change*(m*(u-t))[:,None]
    scale=(cv[:,0]+s[:,None]*change)*(b-a)[:,None]
    shifts=np.einsum('jhd,hd->hj',M,z-y)
    gate=np.einsum('jhd,hd->hj',qB-qA,(y+z)*.5)
    both=np.einsum('jhd,hd->hj',qB,z)-np.einsum('jhd,hd->hj',qA,y)
    cue=np.einsum('ht,htj->hj',(p1-p0)[:,POS],cv)
    assert np.allclose(cue,decision+scale) and np.allclose(both,shifts+gate)
    return np.stack([decision,scale,shifts-cue,gate]),m,u-t,change

def intervention(study,p):
    i,k,j=p['case'],p['condition'],p['donor'];err=j if k=='clean' else k
    if err=='clean':err='pending'
    d=1 if j=='clean' else -1
    kind=p.get('kind','')
    if study=='valpair':kind+=str(p['params'][1])
    if study=='memoryswap':kind=(p['factor']+str(p['params'][1])) if k!=j else 'control'
    if kind in ('write79','write80'):return None
    a,x,src,t,u=info(i,k)
    b,y,don,_,v=info(i,j)
    z,w,dst=load(study,p['tag'])
    assert z['request']==a['request'] and p['sha']==z['donor']
    assert np.array_equal(src[42,79],src[26,79]) and np.array_equal(dst[42,79],dst[26,79])
    init=record(i,k);target=record(i,j)
    q,f,inferred=gates(39,w[78],dst[25,78])
    inj=gain(dst,79).ravel().astype('f8')
    inj_error=relative(inferred,inj)
    qp=apply(q,init['ph']);q0=apply(init['q'],init['ph'])
    assert inj_error<.002 and np.array_equal(u['i'],gain(src,79).ravel())
    p0=mass(q0,u['k']);p1=mass(qp,u['k'])
    ratio=phi(qp-q0,u['k'])
    alt=phi(qp-q0,v['k'])
    vgap=target['actual']-init['actual']
    pure=phi(v['q']-u['q'],u['k'])
    if kind=='cut78':
        assert np.array_equal(q,target['q']) and np.array_equal(w[78],y[78])
    avgg=(init['gain']+target['gain'])*.5
    avgi=(inj+u['i'])*.5
    _,D,c,_,_=basis()
    L=((c@D*(avgi@avgg))@Wout(39)).reshape(6,16,256)
    gram=rot(L);real=np.einsum('jhd,hd->hj',L,(get(dst,79).astype('f8')-get(src,79)).reshape(16,256))
    H=computational(dst)-computational(src)
    U=(H.reshape(-1,4,2048)*avgg).sum(1)@(c@D).T
    final=(w[-1].astype('f8')-x[-1])@(c@D).T
    gatechange=((c@D*((inj-u['i'])@avgg))@Wout(39))@((get(dst,79).astype('f8')+get(src,79))*.5)
    segments,m,choice,vc=split(p0,p1,u['v'][np.arange(16)//8],gram*u['f'],gram*f)
    assert np.allclose(np.sign(choice[abs(choice)>1.e-7]),np.sign(ratio[abs(choice)>1.e-7]))
    terms=np.concatenate([segments,(real-segments.sum(0))[None]])
    if kind in ('control','self'):
        for r in [terms,real,ratio,U,final]:assert np.max(abs(r))==0
    return dict(kind=kind,injection_error=inj_error,study=study,layout=i,app=p['app'],sign=d,case=err,source=k,donor=j,mode=p['params'][0],
            mass=m.tolist(),signal=vc.tolist(),query=(d*ratio).tolist(),alternative=(d*alt).tolist(),preference=(d*choice).tolist(),
            gap=(d*vgap).tolist(),samekeys=(d*pure).tolist(),actual=(d*real).tolist(),terms=(d*terms).tolist(),
            stream=(d*U).tolist(),inj=(d*gatechange).tolist(),residual=(d*(U[-2]-U[-3]-real.sum(0)-gatechange)).tolist(),
            measured=(d*final).tolist())
def measure():
    rows=[]
    for k in ('late-evidence','memoryswap','valpair'):
        plan=sorted(read(WORK/'plans'/k/'plan.json'),key=lambda r:r['case'])
        for p in plan:
            a=intervention(k,p)
            if a:rows.append(a)
        print(k,len(rows),flush=True)
    (WORK/'command-route.json').write_text(json.dumps(rows))
def averages(v):
    mean={}
    for name in ['query','alternative','preference','gap','samekeys','actual','terms','signal','mass','measured','residual','stream','inj']:
        X=np.stack([t[name] for t in v])
        mean[name]=X.mean(0).tolist()
        if name in ('query','preference','actual','measured'):
            mean[name+'_n']=(X>0).sum(0).tolist()
    return mean
def report():
    D=read(WORK/'command-route.json');result=[]
    for k in dict.fromkeys(t['kind'] for t in D):
        rows=[t for t in D if t['kind']==k]
        if k in ('self','control'):continue
        def A(t):return np.stack([r[t] for r in rows])
        z=averages(rows)
        by=[dict(err=j,direction=d,**averages([r for r in rows if r['sign']==d and r['case']==j])) for j in S[1:] for d in [1,-1]]
        result.append(dict(kind=k,n=len(rows),**z,by=by))
        h=3
        a=A('query')[:,h];B=A('terms')[:,:,h,0];target=A('actual')[:,h,0]
        print(k,len(rows),'log',round(a.mean(),3),int((a>0).sum()),'vs',round(A('gap')[:,h].mean(),3),
         'id',round(target.mean(),3),int((target>0).sum()),np.round(B.mean(0),3),'actual2',np.round(A('actual')[:,2,:2].mean(0),3))
        if k=='cut78':
            print('worst log',abs(A('query')-A('samekeys')).max(),'3',abs(a-A('samekeys')[:,3]).max())
            print('context',np.round((A('gap')-A('samekeys'))[:,3].std(),3),'3 range',target.min(),target.max())
    (WORK/'command-route-summary.json').write_text(json.dumps(result))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
