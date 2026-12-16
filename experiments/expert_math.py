"""Independently reconstruct two routed feed-forward layers for an observed local discrepancy."""
from .prefix_audit import collect
from .screen import tensor_info
from .recurrent import relative,cosine,codes
from .writers import roundbf,sigmoid,sha,WORK
from functools import lru_cache
import json,sys
import numpy as np

def parts(d,n=96):
    slots=d[0,2]
    order=d[0,3].ravel()
    assert np.array_equal(order,d[0,5].ravel())
    assert np.array_equal(order,np.argsort(slots.ravel(),kind='stable'))
    assert np.array_equal(d[0,4].ravel(),np.r_[0,np.bincount(slots.ravel(),minlength=256).cumsum()])
    inv=np.argsort(order)
    y=d[351,2].reshape(-1,2048)[inv[:8*n]].reshape(n,8,2048)
    return slots[:n],y,d[350,2][:n],d[352,2][:n],d[353,2][:n]

def gather(slots,y,weight,shared,gate):
    return roundbf(roundbf((weight[:,:,None]*y).sum(1))+roundbf(shared*sigmoid(gate)))

@lru_cache(None)
def planes():
    p=tensor_info();ans=[]
    with (WORK/'audit/expert62.bin').open('rb') as f:
        for op in ['gate_up','down']:
            k,n,(r,c),enc,digest,pl=json.loads(f.readline())
            data=f.read(n)
            assert k==f'blk.0.ffn_{op}_exps.62.weight' and sha(data)==digest==p[k][6]
            assert pl[0][1]==19 and pl[2][5]==65536
            rb=pl[2][3]
            N=r*c//2
            packed=np.frombuffer(data,'u1',N)
            scale=np.frombuffer(data,'<f4',r,N)
            table=np.frombuffer(data,'i1',65536,N+r*4)
            mad=np.frombuffer(data,'<u4',2,N+r*4+65536)
            col=np.frombuffer(data,'<f4',c//128,N+r*4+65536+256)
            assert (col==1).all()
            ans.append((packed.reshape(r,c//2),rb,scale,table,mad))
        assert f.read()==b''
    return ans

def matrix(op,orient=0,right=False,reverse=False,shift=0):
    by,rb,sc,table,mad=planes()[op]
    r,c=by.shape
    if orient<2:
        u=by.reshape(-1,rb,c,1)
        nib=((u>>np.array([0,4] if not orient else [4,0],np.uint8))&15).reshape(-1,rb,2*c)
    else:
        u=by.reshape(-1,rb//2,1,c*2)
        nib=((u>>np.array([0,4] if orient==2 else [4,0],np.uint8)[:,None])&15).reshape(-1,rb,2*c)
    state=np.zeros_like(nib,dtype='u2')
    for j in range(4):
        state|=np.roll(nib,(-1 if reverse else 1)*(j+shift),axis=1).astype('u2')<<(4*(3-j if right else j))
    return np.asarray(table[state].reshape(r,-1)*sc[:,None],'f4')

def forward(H,D,x,rev=False):
    def pair(a):return codes(a.reshape(-1,128))
    gu=roundbf(H@pair(x))
    g,u=gu.reshape(2,-1)[::(-1 if rev else 1)]
    z=g*sigmoid(g)*u
    y=roundbf(D@pair(roundbf(z)))
    return y

def sample(t,pos=25):
    a,b,c,d,e=parts(t)
    j,=np.flatnonzero(a[pos]==62)
    return t[65,1][pos], b[pos,j]

def calibrate():
    t=collect()[0]
    x,y=sample(t)
    print('target',y.std())
    results=[]
    import itertools
    for args in itertools.product(range(4),range(2),range(2),[0]):
        H,D=[matrix(i,*args) for i in range(2)]
        for rev in [True,False]:
            z=forward(H,D,x,rev)
            results.append([cosine(z,y),relative(z,y),args,rev,z.std()])
    for row in sorted(results,reverse=True)[:7]:print(row)
def infer(D,y,tr):
    """A small inverse problem constrained to four symmetric integer groups. Fit only on tr."""
    M=D[tr].astype('f8');target=y[tr].astype('f8')
    w=np.maximum(abs(target),.15*target.std())
    x1=np.linalg.lstsq(M/w[:,None],target/w,rcond=None)[0].reshape(4,128)
    s=abs(x1).max(1)/127
    for _ in range(4):
        code=np.rint(x1/s[:,None]).clip(-127,127)
        model=(M.reshape(-1,4,128)*code).sum(-1)
        s=np.linalg.lstsq(model/w[:,None],target/w,rcond=None)[0]
    assert np.all(s>0)
    return code,s,x1

def predict(D,c,s):return roundbf(D@(c*s[:,None]).ravel())

def checkchange(rows,pos,D,H):
    x,y=sample(rows[0],pos);u,z=sample(rows[1],pos)
    assert np.array_equal(x,u)
    tr=np.arange(len(y))%4!=3
    c,s,_=infer(D,y,tr);d,t,_=infer(D,z,tr)
    full=forward(H,D,x)
    p,q=predict(D,c,s),predict(D,d,t)
    d0=(z-y)[~tr]
    truth=np.stack([y,z])[:,~tr]
    def err(h,k):return relative((k-h)[~tr],d0)
    def norm(h):return float(np.linalg.norm(h))
    def aggregate(j,h):
        return [relative(j,h),float((j==h).mean())]
    assert np.max(abs(d-c))<=1
    goal=np.stack([p,q])[:,~tr]
    # Exact code vs scale finite differences on the *unrounded* alternative predictor.
    code=(D@((d-c)*((s+t)/2)[:,None]).ravel())[~tr]
    scale=(D@(((t-s)[:,None])*((d+c)/2)).ravel())[~tr]
    def part(e):return float(e@d0/(d0@d0))
    trial=dict(position=pos,full_forward=[aggregate(full,a) for a in (y,z)],
         relative_difference=relative(z,y),withheld_rows=int((~tr).sum()),
         predictive=[aggregate(j,h) for j,h in zip(goal,truth)],
         scale_only_error=err(p,predict(D,c,t)),recovered_delta_error=err(p,q),
         cosine=cosine((q-p)[~tr],d0),changed_codes=int((c!=d).sum()),
         changed_by_group=(c!=d).sum(1).tolist(),fitted_scale_ratio=(t/s).tolist(),
         code_signed=part(code),scale_signed=part(scale),
         remaining=1-part(code)-part(scale),delta_count=int((z!=y).sum()))
    return trial

def proof():
    from tools.studio import publish,plt
    from .prefix_audit import describe,path,CASES
    a=collect()
    split=[parts(t) for t in a]
    assert all(np.array_equal(gather(*q),t[354,2][:96]) and np.array_equal(t[354,2][:96],t[66,2]) for t,q in zip(a,split))
    assert all(np.array_equal(a[0][k],a[4][k]) for k in a[0])
    H,D=[matrix(i) for i in range(2)]
    slots,y,w,sh,g=split[0];other=split[1][1]
    assert all(np.array_equal(q,r) for i,(q,r) in enumerate(zip(split[0],split[1])) if i!=1)
    assert all(np.array_equal(q,r) for q,r in zip(split[2],split[3]))
    routed=(y!=other).any(-1)
    assert np.array_equal(routed,slots==62)
    # Swap just the named expert slot back into the second mixture.
    undo=other.copy();undo[routed]=y[routed]
    assert np.array_equal(gather(slots,undo,w,sh,g),a[0][66,2])
    affected=np.where(routed.any(1))[0].tolist()
    assert affected==[25,43]
    records=[checkchange(a,i,D,H) for i in affected]
    for r in records:print(r)
    hh=sorted(h for k,h in a[0] if k==65)
    occupancy=[]
    for t in a:
        row,ix=np.where(t[0,2]==62)
        occupancy.append(dict(positions=row.tolist(),slots=ix.tolist(),
             image=[int(v) for v in row if v in t[5,-1]]))
    detail=[]
    f,axs=plt.subplots(2,2,figsize=(15.2,8.3),layout='constrained')
    for ix,(i,j) in enumerate([(0,1),(2,3),(0,4)]):
        assert all(np.array_equal(a[i][k,-1],a[j][k,-1]) for k in [2,3,4,5])
        mat=[];cross=[]
        for h in hh:
            b,c=a[i][65,h],a[j][65,h]
            mat.append(np.linalg.norm(b-c,axis=-1)/np.linalg.norm(b,axis=-1))
            d=describe(c,b)
            d['h']=h
            if h>0:
                br,bs=a[i][66,h],a[j][66,h]
                d.update(branch=describe(bs,br),writes=np.flatnonzero((br!=bs).any(-1)).tolist(),
                         unexplained=np.flatnonzero((b!=c).any(-1)&(br==bs).all(-1)).tolist())
            cross.append(d)
        mat=np.stack(mat)
        detail.append(dict(cases=[CASES[i],CASES[j]],summary=cross,relative_by_row=mat.tolist()))
        if ix==2:
            assert np.all(mat==0)
            continue
        p=axs[0,ix]
        im=p.imshow(np.ma.masked_where(mat==0,np.log10(np.maximum(mat,1.e-7))),cmap='inferno',aspect='auto',vmin=-5,vmax=0,interpolation='nearest')
        p.set(xlabel='Position in common text before the image',ylabel='Read number  h',title=['Shelf    ·    change stored status','Wires    ·    change selection'][ix])
        ticks=[j for j,h in enumerate(hh) if h in [0,2,4,6,8,12,16,24,40,56,80]]
        p.set_yticks(ticks,[hh[k] for k in ticks])
        if ix==1:f.colorbar(im,ax=p,label='log₁₀ relative difference   ·   blank = exact')
        p=axs[1,0]
        for typ in range(2):
            p.plot(hh,[r['relative'] if not typ else r.get('branch',{}).get('relative',0.) for r in cross],
                   marker='o' if not typ else None,ms=3,lw=1.6,ls='--' if typ else '-',c=['#ffa960','#74dbc9'][ix],
                   label=('Shelf' if not ix else 'Wires')+('   branch' if typ else '   read'))
    p.set(yscale='log',ylabel='Relative difference  ·  nonzero sites',xlabel='Read number  h',
          title='Identical request replay is exact throughout')
    p.legend(ncols=2,fontsize=8)
    assert detail[0]['summary'][2]['writes']==affected
    assert detail[0]['summary'][2]['unexplained']==[28,34,52]
    ax=axs[1,1]
    for k,t in enumerate(records):
        x=[1,t['scale_only_error'],t['recovered_delta_error']]
        rects=ax.bar(np.arange(3)+(.5-k)*-.32,x,width=.3,color=['#e7ac75','#6ed9cf'][k],
                 label=f"Position {t['position']}   ·   {t['changed_codes']} inferred codes change")
        ax.bar_label(rects,fmt='%.2f',padding=2)
    ax.set(xticks=range(3),xticklabels=['Constant input','Scale change only','Codes + scales'],
           ylabel='Relative error in output difference',title='Expert 62    ·    512 withheld output coordinates',ylim=(0,1.38))
    ax.legend(fontsize=9)
    f.suptitle('First 96 text positions    /    same IDs and geometry, modified image later in prompt')
    publish('prefix-source',f,dict(detail=detail,expert=records,occupancy=occupancy,verified_mix_cells=5*96*2048,
            source=sha((WORK/'audit/expert62.bin').read_bytes())))
if __name__=='__main__':globals()[sys.argv[1]]()
