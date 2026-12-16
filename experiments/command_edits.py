"""Where the four previously measured weight changes enter the command decision."""
from .command_stats import *
from .livefig import records
ARMS_EDIT=['amp','bound','sham','address']
def compare(r):
    item=r['name'];arm=r['arm'];new=item.startswith('n-')
    assert r['new']==new
    a,x,src=load('obs-pi' if new else 'features',item)
    t,y,c=load('newroles' if new else 'deskprobe',item[2:]+'-0' if new else item)
    z,w,dst=load('obs-'+arm,item)
    assert np.array_equal(x,y) and t['request']==a['request']==z['request']==r['request']
    q0,K,V,y0=unpack(c,9)
    raw,f,i=gates(39,x[78],src[25,78]);ph=rotation(raw,q0,np.arange(8,16))
    u=apply(raw,ph)
    q1,F,I=gates(39,w[78],src[25,78] if arm=='address' else dst[25,78])
    qp=apply(q1,ph)
    _,D,C,start,_=basis()
    final=(w[-1].astype('f8')-x[-1])@(C@D).T
    assert np.isclose(final[4],r['progress'],atol=.0001)
    change=phi(qp-u,K)
    base=dict(arm=arm,item=item,layout=r['layout'],app=r['app'],condition=r['state'],request=r['request'],original=phi(q0,K).tolist(),
           shift=change.tolist(),live=final.tolist(),same=r['raw_same'],pre=contrasts(x[-1]@D.T).tolist(),post=contrasts(w[-1]@D.T).tolist())
    if arm=='address':
        Q,M,N,Y=unpack(dst,9)
        observed=phi(Q,M)-phi(q0,K)
        return dict(**base,log=observed.tolist(),key_only=phi(Q,M-K).tolist(),held=(observed-change).tolist(),
             accuracy=relative(qp,Q),word_change=relative(M[:,POS],K[:,POS]))
    assert relative(I,gain(dst,79).ravel())<.002
    G,H=[residual(d) for d in (src,dst)]
    inj,J=[gain(d,79).ravel() for d in (src,dst)]
    avgg=(G+H)*.5;avgi=(inj+J)*.5
    LL=(C@D)[:,None,:]*avgg
    L=((C@D*(avgi@avgg))@Wout(39)).reshape(6,16,256)
    gram=rot(L)
    y,z=[get(d,79).astype('f8') for d in (src,dst)]
    effect=np.einsum('jhd,hd->hj',L,(z-y).reshape(16,256))
    parts,m,p,signal=split(mass(u,K),mass(qp,K),V[np.arange(16)//8],gram*f,gram*F)
    missing=effect-parts.sum(0)
    S0,S1=[np.stack([d[25,h].ravel() for h in range(72,81)]).astype('f8') for d in (src,dst)]
    dH=S1-S0
    inc=(np.diff(dH,axis=0,prepend=np.zeros_like(dH[:1])))@LL.reshape(6,-1).T
    injterm=(C@D*((J-inj)@avgg))@Wout(39)@((z+y)*.5)
    rem=inc[7]-effect.sum(0)-injterm
    return dict(**base,measured=effect.tolist(),estimated=parts.tolist(),mass=m.tolist(),residual=missing.tolist(),
        increment=inc.tolist(),injection=injterm.tolist(),arithmetic=rem.tolist(),mix=(final-inc.sum(0)).tolist())
def run():
    rows=[]
    for a in ARMS_EDIT:
        for r in records(a):rows.append(compare(r))
    (WORK/'command-edits.json').write_text(json.dumps(rows))
def report():
    rows=read(WORK/'command-edits.json')
    for a in ARMS_EDIT:
        T=[r for r in rows if r['arm']==a]
        assert len(T)==10
        def vals(k):return np.stack([v[k] for v in T])
        print(a,'log3',np.round(vals('shift')[:,3],2),'identity',np.round(vals('live')[:,0],2))
        if a=='address':
            print('actual change',np.round(vals('log')[:,3],2),'K remainder',np.round(vals('held')[:,3],2),'max q',vals('accuracy').max())
            continue
        x=vals('measured')[:,3,0];z=vals('residual')[:,3,0]
        print('head3 code',np.round(x,2),'conditional rel',relative(x-z,x),cosine(x-z,x))
        print('head8',np.round(vals('measured')[:,8,0],2),'case',np.round(vals('live')[:,1],2))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
