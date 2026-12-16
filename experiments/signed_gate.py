"""Signed four-stream projection of observed attention reads. This is a direct-path decomposition."""
import sys,json
from functools import lru_cache
import numpy as np
from .attention_gate import observed,project,w,BLOCKS,WORK,roundbf,rot,load,root
from .residual_axis import gather,effects,read,C,bysrc,head
from .signed_attention import unpack,split
from .angle_attention import obs,areas,pairs,FAMILY,REGIONS
from .state import S
from tools.studio import plt,publish,Image
from .writers import sha
PARTS=['Q','K','V','Read residual','Sigmoid','BF16 product','Activation INT8']
REST=['Projection BF16','Injection','Residual BF16','Numerical error']

@lru_cache(None)
def Wout(b):return w(b,'output').astype('f8')
def one(x,d,H,b):
    h=b*2+1;l=(b-3)//4
    q,k,v,y=unpack(d,l)
    prev=H[h-1].reshape(4,2048);post=H[h].reshape(4,2048)
    q0,f,i,z,p,s=project(b,x[h-1],prev,y.astype('f4'))
    return dict(x=x[h-1],q=q,k=k,v=v,y=y,f=f.astype('f8'),i=i.astype('f8'),
                z=z.astype('f8'),p=p.astype('f8'),s=(s-prev).astype('f8'),d=(post-prev).astype('f8'))
def compare(a,b,L,M,block,keep=False):
    """Signed change b - a. M sums to one by token. L[stream,channel] reads a write."""
    assert L.shape==(4,2048) and np.allclose(M.sum(1),1,atol=1.e-10)
    avg=lambda k:(b[k]+a[k])*.5
    diff=lambda k:b[k]-a[k]
    inj=avg('i')@L # common gain on writer
    W=Wout(block)
    weight=(inj@W).reshape(16,256)
    basis=rot(weight)
    front=basis*avg('f')
    effect=[]
    for r in (0,1):
        sl=slice(8*r,8*(r+1))
        banks=[np.broadcast_to(t[j][r],(8,*t[j][r].shape)) for j in ['k','v'] for t in (a,b)]
        terms,_=split(a['q'][sl],b['q'][sl],*banks,front[sl])
        effect.append(terms)
    token=np.concatenate(effect)
    decomposition=token@M
    real=(front*diff('y')).sum(1)
    residue=real-token.sum((1,2))
    gate=(avg('y')*diff('f')*basis).sum(1)
    def prod(t):return roundbf(t['f']*t['y']).astype('f8')
    pr=((prod(b)-prod(a))*basis).sum(1)
    head=(weight*diff('z').reshape(16,256)).sum(1)
    byhead=np.column_stack([token.sum(2),residue,gate,pr-real-gate,head-pr])
    other=[inj@diff('p')-head.sum(),diff('i')@L@avg('p'),(diff('s')*L).sum() - (inj@diff('p')+diff('i')@L@avg('p')),
           ((diff('d')-diff('s'))*L).sum()]
    total=(diff('d')*L).sum()
    assert np.allclose(head,byhead.sum(1),atol=1.e-9)
    assert abs(total-byhead.sum()-sum(other))<1.e-8
    assert np.allclose(byhead[:,:3],decomposition.sum(-1),atol=1.e-9)
    out=dict(regions=decomposition,per_head=byhead,remainder=np.array(other),total=total,
             tail=token[:,:,-8:])
    if keep:out.update(terms=token,linear=basis)
    return out
def pool(group):
    return {k:sum(scale*a[k] for scale,a in group) for k in group[0][1]}
def num(z):return {k:v.tolist() for k,v in z.items()}

def spatial(g):
    r=bysrc(g)
    d=obs(g)
    H,x,order=gather(g)
    A,raw,err=effects(H,x,order)
    M,m,ix=areas(g,d[0])
    rec=[]
    for b in BLOCKS:
        samples=[one(x[i],d[i],H[i],b) for i in range(4)]
        for j,c in enumerate(C[1:]):
            # A separate direct output angle vector for each centered spatial contrast.
            L=(.5*c@A).reshape(4,2048)
            agg=pool([(s,compare(samples[v],samples[u],L,M,b)) for u,v,s in pairs(c)])
            rec.append(dict(group=g,contrast=j,block=b,**num(agg)))
        for t in (0,1):
            assert abs(sum(s['total'] for s in rec if s['block']==b and int(s['contrast']>0)==t)-raw[t,b*2+1])<1.e-7
    return rec
def region(i,c,t):
    def render(k):return np.array(Image.open(WORK/'repair/resume-strict'/f'{i}-{k}/0.png').convert('RGB'))
    delta=(render(c)!=render('clean')).any(-1).reshape(20,32,30,32).any((1,3))
    assert delta.any()
    exact=delta.ravel()
    near=np.lib.stride_tricks.sliding_window_view(np.pad(delta,1),(3,3)).any((-2,-1)).ravel()
    im=t[5,-1].ravel();n=t[2,-1].size;M=np.zeros((n,5))
    assert len(im)==600
    M[:im[0],0]=1;M[im,1]=exact;M[im,2]=near&~exact;M[im,3]=~near;M[im[-1]+1:,4]=1
    return M
def desktop():
    data=np.load(root('desk-writer')/'decomp.npz')
    A=data['A'].astype('f8')
    records=read(root('desk-writer')/'write.json')['pairs']
    rec=[]
    for i in range(24):
        triples=[]
        for c in S:
            name=f'{i}-{c}'
            a,x,d=load('deskprobe',name);u,y,t=load('desk-writer',name)
            assert a['request']==u['request'] and np.array_equal(x,y)
            assert all(np.array_equal(d[k,l],t[k,l]) for k in (32,33) for l in range(10))
            H=np.stack([t[25,l].ravel() for l in range(81)])
            triples.append((x,d,H))
        for b in BLOCKS:
            samples=[one(*q,b) for q in triples]
            for j,c in enumerate(S[1:],1):
                L=((A[i,0]+A[i,j])*.5).reshape(4,2048)
                M=region(i,c,triples[j][1])
                z=compare(samples[j],samples[0],L,M,b)
                assert abs(z['total']-records[j-1]['direct'][i][2*b+1])<1.e-4
                rec.append(dict(group=c,case=i,block=b,**num(z)))
    return rec
def run():
    D=[]
    for f in FAMILY:
        for k in [0,1]:
            g=f'{f}-{k}-1'
            D.extend(spatial(g))
    (WORK/'signed-spatial.json').write_text(json.dumps(D))
    (WORK/'signed-desktop.json').write_text(json.dumps(desktop()))
def collect(name,b,mode=0):
    data=read(WORK/('signed-desktop.json' if name in S else 'signed-spatial.json'))
    r=[t for t in data if t['block']==b and t['group'].split('-')[0]==name and int(t.get('contrast',0)>0)==mode]
    assert len(r)==(24 if name in S else 2*(mode+1))
    def f(k):
        d=np.array([x[k] for x in r])
        return d.reshape((len(d)//(mode+1),mode+1)+d.shape[1:]).sum(1)
    return {k:f(k) for k in ('regions','per_head','remainder','total','tail')}
def report():
    for name,mode in [('rotate',0),('rotate',1),('occlusion',0),('route',1),('pending',0),('wrong',0)]:
        print(name,mode)
        for b in BLOCKS:
            z=collect(name,b,mode)
            A=z['per_head'].mean(0)
            val=A.sum(1);rank=np.argsort(-abs(val))[:4]
            print(b,'total',round(z['total'].mean(),4),'terms',np.round(A.sum(0)[:5],3),'rem',np.round(z['remainder'].mean(0),4),
                  'top',[(int(i),round(float(val[i]),3)) for i in rank])
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
