"""Exact finite accounting for an unsigned or signed spatial response in full attention."""
from .axis import *
from .attention import quant
from .weightpath import masks
from .signed_attention import split
from .interaction import contrasts
from .transfer_read import components
from .match_transport import SUFFIX
STAGES=[(5,[0,4]),(5,[10,13]),(7,[5,6]),(8,[5,7,8,10]),(9,[8,11])]
REGIONS=['Prefix','Source','Options','Labels','Other','Suffix']
METRICS=['Axis','East − west','South − north']
def geometry(f):
    if f=='rotate':
        source=[379,40,202,202]
        slots=[[64+226*j,335,154,154] for j in range(4)]
        labels=[[106+226*j,504,70,60] for j in range(4)]
    elif f=='occlusion':
        source=[20,153,346,346]
        slots=[[767+110*x-42,326+110*y-42,84,84] for x,y in [(1,0),(0,1),(-1,0),(0,-1)]]
        labels=[]
    elif f=='route':
        source=[0,0,960,102]
        slots=[[480+x*98-49,356+y*98-49,98,98] for x,y in [(1,0),(0,1),(-1,0),(0,-1)]]
        labels=[]
    else:raise ValueError(f)
    return [source]+slots+labels
def areas(g,t):
    r=bysrc(g)[0];L=geometry(r['f'])
    im,z=masks(t,L)
    n=t[2,-1].size
    a=np.zeros((n,len(REGIONS)))
    a[:im[0],0]=1;a[im[-1]+1:,5]=1
    a[im,1]=z[0];a[im,2]=z[1:5].sum(0);a[im,3]=z[5:].sum(0);a[im,4]=1-z.sum(0)
    assert np.all(a>=0) and np.allclose(a.sum(1),1.)
    cols=np.argsort(r['directions'])
    sub=np.zeros((n,4));sub[im]=z[1:5][cols].T
    return a,sub,im
@lru_cache(2)
def obs(g):
    i=int(g.split('-')[1])
    assert i in (0,1)
    folder=['att-bridge1','confirm-bridge1'][i]
    ids=bysrc(g)
    t=[]
    for r in ids:
        a,x,d=load(folder,r['i'])
        assert a['ref']==['bridge1',r['key']] and np.array_equal(x,X(g)[0][r['label']])
        t.append(d)
    return t
def stack(g,h):
    u=obs(g)
    k,v=[quant(np.stack([x[j,h].reshape(-1,2,256) for x in u])).astype('f8') for j in (30,31)]
    q,y=[np.stack([x[j,h].reshape(16,256) for x in u]).astype('f8') for j in (32,33)]
    return q,k,v,y
def pairs(a):
    I=np.flatnonzero(a>0);J=np.flatnonzero(a<0)
    for i in I:
        for j in J:yield i,j,a[i]/len(J)
def mass(q,k,M,order):
    s=np.einsum('ifad,itfd->ifat',q.reshape(4,2,8,256),k).reshape(4,16,-1)/16
    a=np.exp(s-s.max(-1,keepdims=True));p=a/a.sum(-1,keepdims=True)
    m=(p@M)*100
    i=np.arange(4)
    # All variants represented exactly once per role.
    raw=m[:,:,order];next_axis=np.stack([raw[i,:,(i+j)%4].mean(0) for j in range(4)])
    return next_axis,m,p
def per_head(q,k,v,A,coeff):
    # A is the signed response of the head to this angular contrast.
    allparts=[]
    for group in (0,1):
        ids=slice(group*8,group*8+8)
        result=[]
        for i,j,r in pairs(coeff):
            U=[np.broadcast_to(t[x,:,group],(8,len(t[x]),256)) for t in (k,v) for x in (j,i)]
            part,_=split(q[j,ids],q[i,ids],*U,A[ids])
            result.append(part*r)
        allparts.append(sum(result))
    return np.concatenate(allparts)
def analyze(g,h,other):
    q,k,v,y=stack(g,h)
    R,M,im=areas(g,obs(g)[0])
    order=np.array([r['destination'] for r in bysrc(g)])
    offset,m,p=mass(q,k,M,order)
    Y=np.einsum('sha,shad->shd',p,v[:,:,np.arange(16)//8].transpose(0,2,1,3))
    err=relative(Y,y);assert err<.01
    contrast=decomposition(y)[0]
    control=decomposition(stack(other,h)[-1])[0]
    scale=(contrast*contrast).sum(-1)
    response=[];transfer=[]
    for i,b in enumerate(C[1:]):
        Z=per_head(q,k,v,contrast[i],b)
        residual=scale[i]-Z.sum((1,2))
        assert np.allclose(np.einsum('hd,hd->h',contrast[i],decomposition(y-Y)[0][i]),residual,atol=1.e-8)
        ctr=per_head(q,k,v,control[i],b)
        def store(x,rem):
            return dict(attr=(x@R).tolist(),per_token=x[:,:,-8:].tolist(),residual=rem.tolist())
        response.append(store(Z,residual))
        transfer.append(store(ctr,(control[i]*contrast[i]).sum(-1)-ctr.sum((1,2))))
    return dict(group=g,layer=h,acc=err,energy=scale.tolist(),shift=offset.tolist(),matrix=m.tolist(),
             attention=(p@R).tolist(),terms=response,transfer=transfer)
def run():
    output=[]
    for f in FAMILY:
        for i in [0,1]:
            a=f'{f}-{i}-1';b=f'{f}-{1-i}-1'
            for h in sorted(set(k for k,ids in STAGES)):
                output.append(analyze(a,h,b))
    (WORK/'angle-attention.json').write_text(json.dumps(output))
def unpack(r,H,field='terms'):
    H=np.asarray(H)
    X=np.stack([np.array(t['attr'])[H].sum(0) for t in r[field]])
    a=np.array(r['energy'])[:,H].sum(1)
    z=X/a.sum()
    mass=np.array(r['shift'])[:,H].mean(1)
    return z,mass,a/a.sum()
def report():
    data=read(WORK/'angle-attention.json')
    for r in data:
        if r['group'].split('-')[0]!='rotate':continue
        for h,H in STAGES:
            if h!=r['layer']:continue
            z,m,a=unpack(r,H)
            print(r['group'],4*h+3,H,'axis',round(a[0],2),'QKV',np.round(z[0].sum(-1),2),'KV areas',np.round(z[0,1:].sum(0),2),'mass',np.round(m,2),'other',np.round(unpack(r,H,'transfer')[0][0].sum(),3))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
