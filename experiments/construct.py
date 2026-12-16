"""Four fixed development edits, in the exact encoded group basis. No access to new outcomes."""
from .population import *
from .radplanes import B36,B38,K23,PAIRS,SHAPES,NAMES,region,targets,read_program,apply
from .screen import tensor_info
from .interaction import P
from pathlib import Path
from functools import lru_cache
import gzip,hashlib
PROG=WORK/'programs'
SIDES={73:B36,77:B38}

@lru_cache(None)
def blob(key):
    folder='key' if key==K23 else 'recurrent'
    with (WORK/'audit'/(folder+'.bin')).open('rb') as f:
        while line:=f.readline():
            k,n,shape,enc,dtype,sig,layout,planes=json.loads(line)
            data=f.read(n)
            if k==key:
                assert sha(data)==sig==tensor_info()[k][6] and tuple(shape)==SHAPES[k]
                assert enc==3 and dtype is None
                assert layout==['affine','fwht128'] and planes==[['codes',8,1,1],['scale',3,1,128]]
                return data
    raise ValueError(key)
def planes(key,raw=None):
    if raw is None:raw=blob(key)
    shape=SHAPES[key];size=math.prod(shape)
    q=np.frombuffer(raw,dtype='i1',count=size).reshape(shape)
    z=bf(raw[size:]).reshape(shape[0],-1)
    assert np.all(q>=-127) and np.all(z>0) and np.isfinite(z).all()
    return q,z
def kernel(key,raw=None):
    q,z=planes(key,raw)
    return (q.reshape(-1,128)*z.reshape(-1,1)).reshape(q.shape)
def selected(a,key):
    l,h,p,q=region(key)
    return a[l:h,p:q]
def encode(q,s,change):
    """Return changed signed codes and number of entries needing saturation."""
    assert q.shape[1]%128==0 and q.shape==change.shape
    assert np.all(np.isfinite(change)) and np.all(s>0)
    z=np.rint(q.astype('f8')+change/s.repeat(128,axis=1))
    return z.clip(-127,127).astype('i1'),int((abs(z)>127).sum())
def null(A):
    U,s,V=np.linalg.svd(A,full_matrices=True)
    rank=int(np.sum(s>(max(A.shape)*np.finfo(A.dtype).eps*s.max())))
    return V[rank:].T,rank,s
def precondition(d,A,C):
    D=len(d);N,rank,s=null(A)
    assert len(N)==D and N.shape[1]>0
    x=N.T@C@N
    z=N@np.linalg.solve(x,N.T@d)
    assert z@d>1e-14 and np.all(np.isfinite(z))
    r=z/(z@d)
    assert np.max(abs(A@r))<1e-8 and abs(d@r-1)<1e-8
    return r,dict(rows=len(A),rank=rank,null_dim=N.shape[1],condition=float(np.linalg.cond(x)),
       retained=float(np.linalg.norm(N.T@d)/np.linalg.norm(d)),constraint_max=float(np.max(abs(A@r))),
       minimum_energy=float(r@C@r),singular=s.tolist())
def randomized(v,seed):
    assert len(v)%2==0
    rng=np.random.default_rng(seed)
    p=rng.permutation(len(v)).reshape(-1,2)
    x=v[p]
    y=np.empty_like(v)
    y[p]=np.stack([-x[:,1],x[:,0]],-1)*rng.choice([-1.,1.],size=(len(x),1))
    assert abs(v@y)<1e-10 and np.isclose(v@v,y@y)
    return y

def samples(folder,name,h):
    a,x,d=load(folder,name)
    q=d[60,h].reshape(-1,32,128)
    s=d[61,h]
    assert np.array_equal(q[-1].ravel(),d[40,h].ravel()) and np.array_equal(s[-1],d[41,h].ravel())
    assert len(q)==len(s)==a['usage']['prompt_tokens']
    j=TARGET[h]
    return q[:,j].astype('f8')*s[:,j,None].astype('f8')
@lru_cache(None)
def moment(h):
    mask=layout_apps()=='shelf'
    names=[f'{i}-{c}' for i in np.where(mask)[0] for c in S]
    cov=[]
    for folder,items in [('features',names),('neutral',list(map(str,range(28))))]:
        SS=np.zeros((128,128));n=0
        for item in items:
            x=samples(folder,item,h)[:-1]
            SS+=x.T@x;n+=len(x)
        cov.append(SS/n)
    C=(cov[0]+cov[1])*.5
    C+=.01*np.trace(C)/128*np.eye(128)
    return C
def build_writer(h):
    X,N=features(h);z=X[layout_apps()=='shelf']
    assert z.shape==(12,3,128) and N.shape==(28,128)
    d=(z[:,0]-z[:,1:].mean(1)).mean(0)
    A=np.vstack([z[:,1:].reshape(24,128),N])
    C=moment(h)
    r,check=precondition(d,A,C)
    assert check['rank']==len(A)
    W=selected(kernel(SIDES[h]),SIDES[h]).astype('f8')
    v=W@d
    control=randomized(v,61103+(h-1)//2)
    stats=dict(**check,signal=np.linalg.norm(d),unit_gain=d@r,writer_change=np.linalg.norm(v),sham_cos=cosine(v,control))
    return dict(W=W,r=r,v=v,d=d,sham=control,A=A,C=C),stats

def build_address():
    Wk=kernel(K23)
    gain=1.+loadweights('key')['blk.23.attn_k_norm.weight'].astype('f8')
    assert np.all(gain>0)
    X=np.load(P/'binding/boxfeatures.npy',mmap_mode='r')
    meta=read(P/'binding/allboxes.json')
    ids=[int(i) for i in np.unique(np.load(P/'binding/keymap.npz')['case']) if meta[i]['app']=='shelf']
    assert len(ids)==8
    support=slice(64,256)
    mean=[];deltas=[]
    for i in ids:
        a,b=meta[i]['targets']
        ng=len(meta[i]['name'])
        z=X[i,:,:,:,0,5,:ng,support].astype('f8')/gain[support]
        diff=(z[0]-z[1]).mean((0,1))
        deltas.append((diff[a]-diff[b])/2)
        m=z.mean((0,1,2))
        mean.extend([m.mean(0),(m[a]+m[b])/2])
    W=Wk[support].astype('f8')
    neutral=[]
    for i in range(28):
        _,x,d=load('neutral',i)
        # HC readout is the BF16 activation seen by had_quant_act_i8g.
        projected=roundbf(Wk@codes(x[46].reshape(16,128))).reshape(2,256)
        neutral.append(projected[0,support])
    A=np.vstack([mean,neutral]).astype('f8')
    d=np.mean(deltas,axis=0)
    N,rank,s=null(A)
    assert rank==len(A)
    u=N@(N.T@d);gain_norm=np.linalg.norm(u)
    assert gain_norm>1e-8
    u/=gain_norm
    assert np.max(abs(A@u))<1e-8
    info=dict(rows=len(A),rank=rank,ids=ids,null_dim=N.shape[1],retained=float(gain_norm/np.linalg.norm(d)),
              singular=s.tolist(),constraint_max=float(np.max(abs(A@u))),varied=[float(v@u) for v in deltas])
    return dict(W=W,v=u,r=W.T@u,A=A,d=d),info
def change(arm,key,maths):
    v=maths['sham'] if arm=='sham' else maths['v']
    delta=maths['W'] if arm=='amp' else np.outer(v,maths['r'])
    assert delta.shape==maths['W'].shape
    q,z=planes(key)
    values=selected(q,key)
    l,h,a,b=region(key)
    outq=q.copy();outz=z.copy()
    if arm=='amp':
        outz[l:h,a//128:b//128]*=2.
        body=b''
        changed=int(np.sum(z!=outz))
        clipped=0
    else:
        alt,clipped=encode(values,z[l:h,a//128:b//128],delta)
        selected(outq,key)[:]=alt
        body=(alt.astype('<i2')-values.astype('<i2')).tobytes()
        changed=int((q!=outq).sum())
    result=outq.tobytes()+tobf(outz)
    dw=selected(kernel(key,result),key).astype('f8')-maths['W']
    assert cosine(dw,delta)>0
    manifest=dict(source=sha(blob(key)),result=sha(result),delta=sha(body),changed=changed)
    stats=dict(**manifest,values=dw.size,saturations=clipped,cos=cosine(dw,delta),
         intended=float(np.linalg.norm(delta)),realized=float(np.linalg.norm(dw)),rel_error=relative(dw,delta),
         rel_change=float(np.linalg.norm(dw)/np.linalg.norm(kernel(key))))
    if arm=='amp':assert np.array_equal(dw,delta)
    print(arm,key,changed,clipped,'cos',round(stats['cos'],5),'roundoff',round(stats['rel_error'],5),'relative',round(stats['rel_change'],5),flush=True)
    return manifest,body,stats
def edited(arm,key,folder=PROG):
    p,code=read_program(arm,folder)
    assert code==read(folder/'locked.json')[arm]
    return kernel(key,apply(arm,key,blob(key),SHAPES[key],p)[0])
def construct():
    assert not (PROG/'locked.json').exists()
    PROG.mkdir(exist_ok=True)
    mathset={};diagnostics={};details={}
    for h,key in SIDES.items():mathset[key],diagnostics[key]=build_writer(h)
    mathset[K23],diagnostics[K23]=build_address()
    np.savez(PROG/'fits.npz',**{f'{k}-{word}':v for k,d in mathset.items() for word,v in d.items() if word!='W'})
    inventory={}
    for k,d in diagnostics.items():print(k,{key:v for key,v in d.items() if key!='singular'},flush=True)
    for arm in NAMES:
        table={};payload=[];details[arm]={}
        for key in targets(arm):
            item,body,stats=change(arm,key,mathset[key])
            table[key]=item;payload.append(body);details[arm][key]=stats
        raw=json.dumps(dict(arm=arm,version=1,tensors=table)).encode()+b'\n'+b''.join(payload)
        buf=gzip.compress(raw,compresslevel=8,mtime=0)
        path=PROG/(arm+'.gz')
        if path.exists():assert path.read_bytes()==buf
        else:path.write_bytes(buf)
        params,inventory[arm]=read_program(arm,PROG)
        for key in targets(arm):
            apply(arm,key,blob(key),SHAPES[key],params)
    info=dict(fit=diagnostics,details=details,lock=inventory,code=sha(Path(__file__).read_bytes()),
         protocol=sha(Path('experiments/supplement.md').read_bytes()))
    (PROG/'math.json').write_text(json.dumps(info,indent=2))
    (PROG/'locked.json').write_text(json.dumps(inventory,indent=2))
    print('locked',inventory)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
