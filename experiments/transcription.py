"""Frozen direct writer. Split option address, contextual value and their product."""
import sys,json
import numpy as np
from .attention_gate import BLOCKS,observed,project,WORK,rot,sha
from .signed_gate import Wout
from .residual_axis import final_effect,harmonic
from .transfer_angle import TESTS,BASE,ADDITIONAL,roster,fields,measured,matrix,probability,readout,head
from .axis import C
from .weightpath import masks
from .angle_attention import geometry
from .recurrent import relative
from tools.studio import publish,plt,Image
from tools.runner import read
from .gate_figures import palette
CONTRAST=np.stack([(np.eye(4)-.25)/3,.5*np.outer(C[1],C[1]),.5*C[2:].T@C[2:]])
assert np.allclose(CONTRAST[0],2/3*(CONTRAST[1]+CONTRAST[2]))
AREAS=['Prefix','Source','Symbol','Label','Frame','Bottom','Remainder','Suffix']
LABEL=['Required − alternatives','Axis','Polarity']
PARTS=['Address','Value','Product','Kernel','Gates','Encoding']
def region(g):
    r=roster(g)[0];f=r['f']
    M,im=fields(g)
    t=measured(g)[0];n=t[2,-1].size
    Z=np.zeros((n,len(AREAS)))
    Z[:im[0],0]=1;Z[im[-1]+1:,7]=1
    Z[:,2]=M[1].sum(-1)
    if f not in ('occlusion','route'):Z[:,3]=M[2].sum(-1)
    Z[:,4]=M[0].sum(-1)-Z[:,2]-Z[:,3]
    if f in ('rotate','texture','occlusion','route'):
        source=geometry('rotate' if f=='texture' else f)[0]
        if f=='texture':source=[364,31,232,232]
        Z[im,1]=masks(t,[source])[1].ravel()
        if f in ('rotate','texture'):Z[im[-60:],5]=1
    if f=='relation':
        Z[im,1]=masks(t,[[0,0,448,640]])[1].ravel()
    if f in ('perception','spatial'):Z[im[:30*9],1]=1;Z[im[-90:],5]=1
    if f=='abstraction':
        from .transfer_angle import compass_masks
        Z[im,1]=compass_masks(t,[[0,0,535,600]])[1].ravel()
        # Shared 5-pixel strip is assigned once to the label. Raw copy regions keep both boxes.
        overlap=compass_masks(t,[[620+180*(j%2),220+244*(j//2),60,5] for j in range(4)])[1].sum(0)
        Z[im,2]-=overlap;Z[im,4]+=overlap
    Z[:,6]=1-Z.sum(1)
    assert Z.min()>-1.e-10 and np.allclose(Z.sum(1),1.),(g,Z.min())
    return Z,M,im
def context(g):
    j=int(g.split('-')[1]);f=g.split('-')[0]
    folder=['att-','confirm-'][j]+('compass' if f in ADDITIONAL else 'bridge1')
    H=[];X=[];order=[]
    for r in roster(g):
        x,d,t,h=observed(str(r['i']),folder)
        H.append(h);X.append(x);order.append(r['label'])
    H=np.stack(H)
    F,y=final_effect(H[:,-1]);x=np.stack(X)
    assert relative(y,x[:,-1])<.005
    labels=head()[order].astype('f8')
    A=labels[:,None,:]*F.mean(0)[None]
    return H,x,A,order
def demean(D):
    return D-D.mean(-1,keepdims=True)-D.mean(-2,keepdims=True)+D.mean((-2,-1),keepdims=True)
def signs(y):
    """Output per head and contrast when result is [4,heads,4]."""
    return np.einsum('cij,ihj->ch',CONTRAST,y)
def copy(base,regions,avg):
    # Per-position projection on the four possible digits through frozen output coefficients.
    # Each region matrix is in physical slot order, rearranged to the same order as possible responses.
    data=[]
    for M in regions:
        W=(M/M.sum(0))
        natural=np.einsum('hsj,si->hij',base,W)
        amass=avg@M
        mass=np.einsum('hsj,hsi->hij',base,avg[:,:,None]*M[None])/np.maximum(amass[:,:,None],1.e-25)
        data.append(dict(uniform=natural.tolist(),weighted=mass.tolist(),mass=amass.tolist()))
    return data
def basis(b,A,I,F):
    # I is the injection into each stream, F the rounded gate for each attention head.
    R=np.einsum('s,jsd->jd',I,A)
    L=(R@Wout(b)).reshape(4,16,256)
    return L,rot(L)*F
def measure(g,b,H,x,A,order):
    t=measured(g);Z,M,im=region(g)
    slots=[r['slot'] for r in roster(g)]
    M=M[:,:,slots]
    q,k,v,obs=matrix(g,b//4);h=2*b+1
    y=[project(b,x[i,h-1],H[i,h-1],obs[i].astype('f4')) for i in range(4)]
    f,inj,z=[np.stack([a[j] for a in y]).astype('f8') for j in (1,2,3)]
    L,B=basis(b,A,inj.mean(0),f.mean(0))
    s=np.einsum('imhd,itmd->imht',q.reshape(4,2,8,256),k).reshape(4,16,-1)/16
    p=probability(s);Y=readout(p,v)
    assert relative(Y,obs)<.01
    avg=p.mean(0);dp=p-avg[None]
    vp=np.einsum('itmd,jmhd->imhtj',v,B.reshape(4,2,8,256)).reshape(4,16,-1,4)
    mean=vp.mean(0);dv=vp-mean[None]
    raw=np.einsum('ihd,jhd->ihj',Y,B)
    position=np.stack([dp[:,:,:,None]*mean,avg[None,:,:,None]*dv,dp[:,:,:,None]*dv])
    assert np.allclose(position.sum((0,3))+np.einsum('hs,hsj->hj',avg,mean)[None],raw,atol=1.e-10)
    token=np.einsum('cij,aihkj->cahk',CONTRAST,position)
    parts=np.einsum('cahk,kr->cahr',token,Z)
    common=signs(np.einsum('ihd,jhd->ihj',obs,B))
    fix=common-signs(raw)
    variable=[basis(b,A,inj[i],f[i]) for i in range(4)]
    true=signs(np.einsum('ihd,ijhd->ihj',obs,np.stack([u[1] for u in variable])))
    realized=signs(np.einsum('ihd,ijhd->ihj',z.reshape(4,16,256),np.stack([u[0] for u in variable])))
    terms=np.concatenate([parts.sum(-1),np.stack([fix,true-common,realized-true],1)],1)
    assert np.allclose(terms.sum(1),realized,atol=1.e-8)
    assert np.allclose(parts.sum((1,3)),signs(raw),atol=1.e-9)
    actual=(H[:,h]-H[:,h-1])@A.reshape(4,-1).T
    totals=np.einsum('cij,ij->c',CONTRAST,actual)
    assert np.allclose(totals[1:],harmonic(actual))
    remainder=totals-realized.sum(1)
    return dict(group=g,block=b,order=order,slots=slots,attention=(p@M[0]).tolist(),copy=copy(mean,M,avg),
          parts=parts.tolist(),terms=terms.tolist(),totals=totals.tolist(),remainder=remainder.tolist(),
          token=token[:,:, [0,4,5,6,8,10,13],:].tolist() if b in (31,35,39) and g.startswith('rotate') else None)
def name(f,j):return f'{f}-{j}'+('-1' if f in BASE else '')
def run():
    out=[]
    for f in TESTS:
        for j in (0,1):
            g=name(f,j)
            ctx=context(g)
            for b in BLOCKS:out.append(measure(g,b,*ctx))
        print(f,flush=True)
    (WORK/'transcription.json').write_text(json.dumps(out))
def subset(data,f,b):
    r=[t for t in data if t['group'].split('-')[0]==f and t['block']==b]
    assert len(r)==2
    return r
def summary(z,typ='uniform'):
    v=np.array([p[typ] for p in z['copy']])
    u=demean(v)
    diag=np.einsum('ahij,ij->ah',v,CONTRAST[0])
    counts=np.trace(u==u.max(3,keepdims=True),axis1=-2,axis2=-1)
    m=np.array(z['attention'])
    ma=np.einsum('ihj,ij->h',m,CONTRAST[0])
    hits=np.trace(demean(m.transpose(1,0,2))==demean(m.transpose(1,0,2)).max(-1,keepdims=True),axis1=-2,axis2=-1)
    return diag,counts,ma,hits
def report():
    D=read(WORK/'transcription.json')
    for f in TESTS:
        print(f)
        for b,h in [(31,6),(35,5),(39,8)]:
            u=subset(D,f,b)
            s=np.stack([summary(t)[0][:,h] for t in u]);c=np.stack([summary(t)[1][:,h] for t in u])
            print(b,h,'static label', np.round(s[:,2],2),'n',c[:,2],
                  'target mass differential',np.round([summary(t)[2][h] for t in u],3),'direct',np.round([np.array(t['terms'])[0,:,h].sum() for t in u],3))
    for b,h in [(31,6),(35,5),(39,8)]:
        for t in subset(D,'rotate',b):
            a=np.array(t['terms'])[1:,:,h];m=np.array(t['parts'])[1:,:,h]
            print(t['group'],b,h,'axis and polarity',a.sum(1).round(3),'terms',np.round(a,3).tolist(),'polarity by V region',np.round(m[1,1],3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
