"""Account for the actual change across the two writes, late residuals and terminal read."""
from .construct import *
from .liveproof import prepare
from .addresses import maskof,quant,weights
from .supp_eval import identity
from functools import lru_cache

@lru_cache(None)
def terms(arm,h):
    key=SIDES[h]
    W=kernel(key)
    M=edited(arm,key)
    fit=np.load(PROG/'fits.npz')
    if arm=='amp':asked=selected(W,key).astype('f8')
    else:asked=np.outer(fit[key+('-sham' if arm=='sham' else '-v')],fit[key+'-r'])
    return W,M,asked,fit[key+'-v']

def write(arm,h,u,d,A):
    W,M,asked,v=terms(arm,h)
    X,X1=get(u,h),get(d,h)
    if h==73:
        for k in [40,41,60,61]:assert np.array_equal(u[k,h],d[k,h])
    Y,Y1=u[42,h].ravel(),d[42,h].ravel()
    expected=roundbf(M@X1)
    err0=relative(roundbf(W@X),Y);err=relative(expected,Y1)
    assert max(err,err0)<.005,(arm,h,err0,err)
    sel=columns(h)
    g,g1=gain(u,h).reshape(4),gain(d,h).reshape(4)
    B=(g+g1)*.5@A
    # One expansion about the recorded original coordinates. All products in stored basis.
    act=X[sel].astype('f8');dx=(X1-X).astype('f8')
    dw=M[:,sel].astype('f8')-W[:,sel]
    ideal=asked@act;direct=dw@act
    prior=W.astype('f8')@dx if h!=73 else np.zeros_like(ideal)
    cross=dw@dx[sel]
    prod=Y1-Y
    residue=prod-prior-direct-cross
    observed=((d[25,h]-d[25,h-1])-(u[25,h]-u[25,h-1])).reshape(4,2048)
    tot=float((A*observed).sum())
    parts=dict(ideal=B@ideal,coding=B@(direct-ideal),prior=B@prior,cross=B@cross,projection_round=B@residue,
        injection=(g1-g)@A@((Y1+Y)*.5))
    parts['injection_round']=tot-sum(parts.values())
    response=dict(direct=direct,ideal=ideal,prior=prior,cross=cross,projection_round=residue,observed=prod)
    def scalar(z):return dict(mag=float(np.linalg.norm(z)),toward=float(v@z/(v@v)))
    return dict(site=h,sum=tot,parts={k:float(v) for k,v in parts.items()},err=err,control_err=err0,
            exact=float((expected==Y1).mean()),response={k:scalar(z) for k,z in response.items()},
            relative_input=relative(X1,X),direct_angle=cosine(direct,ideal),actual_angle=cosine(prod,ideal),
            code_error=float(np.linalg.norm(direct-ideal)/np.linalg.norm(v)))

@lru_cache(None)
def readw():return loadweights()
def simulate(x,H):
    W=readw()
    out,g,_,_=final(W,H[-1:])
    norm=(1+W['output_hc_norm.weight']).reshape(4,2048)/np.sqrt(np.mean(H[-1].reshape(4,2048)**2,axis=1,keepdims=True)+1e-6)
    A=(norm*g.reshape(4,2048)*contrast()*.25).astype('f8')
    score=out.ravel()@contrast()
    assert abs((A.ravel()@H[-1])-score)<.0001
    return A,float(score),relative(out.ravel(),x[-1])
def path(arm,x,u,z,d):
    def residuals(t):return np.stack([t[25,i].ravel() for i in range(81)])
    H,H1=residuals(u),residuals(d)
    assert np.array_equal(H[:73],H1[:73])
    A,y,e=simulate(x,H);A1,y1,e1=simulate(z,H1)
    assert max(e,e1)<.005
    mu=(A+A1)*.5
    parts={h:write(arm,h,u,d,mu) for h in SIDES}
    delta=np.diff(H1-H,axis=0,prepend=np.zeros_like(H[:1]))@mu.ravel()
    for h in SIDES:assert abs(delta[h]-parts[h]['sum'])<.0001
    mix=float(.5*(H1[-1]+H[-1])@(A1-A).ravel())
    assert abs(delta.sum()+mix-y1+y)<1e-4
    return dict(writers=parts,increments=delta.tolist(),mix=mix,read_errors=[e,e1],read_residual=float((z[-1]-x[-1])@contrast()-(y1-y)))

@lru_cache(None)
def keyweights():
    return kernel(K23),edited('address',K23),1+loadweights('key')['blk.23.attn_k_norm.weight'],np.load(PROG/'fits.npz')[K23+'-v']

def ideal_keys(k):
    _,_,g,v=keyweights()
    # The first 64 rotary channels contribute to RMS, but are not changed before normalization.
    raw=k[:,0,64:].astype('f8')/g[None,64:]
    t=raw@v
    a=k.copy();a[:,0,64:]+=t[:,None]*v[None]*g[None,64:]
    a[:,0]/=np.sqrt(1+3*t[:,None]**2/256)
    return roundbf(a)

def goal(name):
    if name.startswith('n-'):
        r=read(WORK/'replication/manifest.json')[int(name[2:])]
        key=r['target'];target=r['goal'][key];boxes=r['geometry'][key]
        return boxes,target,r['app'],'wrong' if r['wrong'] else 'clean',r['layout']
    i,state=name.split('-');i=int(i)
    boxes=read(P/'binding/boxes.json')[i][:2]
    return boxes,0,str(layout_apps()[i]),state,i

def masks(t,boxes):
    im=t[5,-1].ravel();z=t[4,-1][1:,im];z-=z.min(1,keepdims=True)
    assert np.array_equal(z[0]*30+z[1],np.arange(600))
    X,Y=(z[1]+.5)*32,(z[0]+.5)*32
    a=np.stack([maskof(b,X,Y) for b in boxes])
    return im,a

def attention_stats(t,box,target,replace=None):
    im,mask=masks(t,box)
    q=t[32,5].reshape(16,256)
    k=t[30,5].reshape(-1,2,256) if replace is None else replace
    a=weights(q,quant(k))
    val=quant(t[31,5].reshape(-1,2,256))
    y=np.einsum('hat,thg->hag',a.reshape(2,8,-1),val).reshape(16,256)
    score=a[:,im]@mask.T
    mass=score[:,target]
    pref=mass-(score.sum(1)-mass)/(len(box)-1)
    return dict(image=a[:,im].sum(1).tolist(),goal=mass.tolist(),net=pref.tolist(),response_err=relative(y,t[33,5].reshape(16,256))),y

def checkkey(x,u,d,boxes,target):
    W,M,g,v=keyweights()
    K,L=[t[30,5].reshape(-1,2,256) for t in (u,d)]
    assert np.array_equal(u[32,5],d[32,5]) and np.array_equal(u[31,5],d[31,5])
    assert np.array_equal(K[:,1],L[:,1]) and np.array_equal(u[33,5].reshape(16,256)[8:],d[33,5].reshape(16,256)[8:])
    act=codes(x[46].reshape(16,128))
    def verify(W,K):
        raw=roundbf(W@act).reshape(2,256)
        pred=roundbf(normalize(raw)*g)[:,64:]
        tail=K[-1,:,64:]
        results=dict(error=relative(pred,tail),changed_error=relative(pred[0],tail[0]),exact=float((pred==tail).mean()))
        assert max(results['error'],results['changed_error'])<.005
        return results
    a=verify(W,K);b=verify(M,L)
    H=ideal_keys(K)
    C,Y=attention_stats(u,boxes,target)
    D,Y1=attention_stats(d,boxes,target)
    T,Y2=attention_stats(u,boxes,target,H)
    assert max(C['response_err'],D['response_err'])<.01
    return dict(control=a,edited=b,baseline=C,live=D,ideal=T,recorded_change=relative(L,K),approx_delta_error=relative(H-K,L-K),
                angle=cosine(H-K,L-K),attention_direction=cosine(Y2-Y,Y1-Y),attention_change=relative(Y1,Y))

def measure(arm):
    r=identity(arm);tag='obs-'+arm
    cfg=read(WORK/'relay'/tag/'config.json')
    assert cfg['identity']==[arm,r['digest'],r['model'],r['exe']]
    assert cfg['plugin']==(WORK/'build/stride.log').read_text()
    rows=[];words,H=actions();digits=[words.index(w) for w in ('done','click','Done','Click')]
    for (name,ref,old,_,_),p in prepare(arm):
        boxes,target,app,state,layout=goal(name)
        key=arm=='address';new=ref[0]=='replicate'
        folder=('newroles' if new else 'deskprobe') if key else ('obs-pi' if new else 'features')
        orig=ref[1] if key else name
        a,x,u=load(folder,orig);b,z,d=load(tag,name)
        assert a['request']==b['request']==old['request'] and a['version']==b['version']==old['sha']
        if new:
            assert (b['answer'],b['finish'])==(old['answer'],old['finish'])
            old_a,old_x,_=load('newroles',ref[1]);assert np.array_equal(old_x,x) and old_a['request']==a['request']
        assert all(np.array_equal(u[k,-1],d[k,-1]) for k in (2,3,4,5))
        stop=47 if key else 73
        assert np.array_equal(x[:stop],z[:stop]),name
        before=x[-1]@H.T;after=z[-1]@H.T
        row=dict(arm=arm,name=name,app=app,layout=layout,state=state,request=a['request'],new=new,
              progress=float((z[-1]-x[-1])@contrast()),control=float(x[-1]@contrast()),live=float(z[-1]@contrast()),
              before=before[digits].tolist(),after=after[digits].tolist(),vocabulary=[words[j] for j in digits],
              raw_same=a['answer']==b['answer'] and a['finish']==b['finish'],
              hidden_drift=(np.linalg.norm(z-x,axis=1)/np.linalg.norm(x,axis=1)).tolist())
        if key:row['attention']=checkkey(x,u,d,boxes,target)
        else:row['residual']=path(arm,x,u,z,d)
        rows.append(row)
    assert len(rows)==10
    (PROG/(tag+'.json')).write_text(json.dumps(dict(artifact=r['digest'],rows=rows),indent=2))
    print(arm,'mean delta',np.mean([t['progress'] for t in rows]),'max error',max(
        (v['attention']['edited']['changed_error'] if key else max(t['err'] for t in v['residual']['writers'].values())) for v in rows))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
