"""Read and anti-read geometry in the stored output projections and their actual use."""
from .digit_channel import *
from .state import actions
from .signed_attention import unpack
from .attention import weights as softmax
from .recurrent import relative,cosine
from .transcription import demean
from .writers import rot
from .transfer_angle import LABELS

def compare(Y):
    v=(Y-Y.mean(0)).transpose(1,0,2).reshape(16,-1)
    u=v/np.linalg.norm(v,axis=1,keepdims=True)
    s=np.linalg.svd(v.reshape(2,8,-1),compute_uv=False)**2
    t=np.linalg.svd(u.reshape(2,8,-1),compute_uv=False)**2
    return dict(norm=np.linalg.norm(v,axis=1).tolist(),cos=(u@u.T).tolist(),
                power=(s/s.sum(1,keepdims=True)).tolist(),unit=(t/t.sum(1,keepdims=True)).tolist())
def output(b,rows):
    coeff=np.mean((1+W()['output_hc_norm.weight']).reshape(4,2048),0)
    A=coeff*rows.astype('f8')
    return rot((A@Wout(b)).reshape(len(rows),16,256))
def geometry():
    words,A=actions()
    out=[]
    for b in BLOCKS:
        digits=output(b,head())
        assert np.allclose(digits,fixed(b)[1].reshape(4,16,256),atol=1.e-5)
        out.append(dict(block=b,ideal=compare(digits),first=compare(fixed(b)[0].reshape(4,16,256)),
             words=compare(output(b,A)),contrast=compare(output(b,A[[words.index('done'),words.index('click')]]))))
    (WORK/'opposition.json').write_text(json.dumps(out))
    for e in out:
        h={23:0,31:6,35:5,39:0}[e['block']]
        for key in ['ideal','first','words','contrast']:
            print(e['block'],key,'s1',round(e[key]['power'][0][0],2),'cos',np.round(e[key]['cos'][h][:8],2))
def shift_mask(M):
    """Exactly the same measurement and perturbation area on unused rows."""
    n=M.shape[1];z=M.reshape(len(M),-1,30)
    for dx in range(30):
        for dy in range(5,n//30+1):
            y=np.roll(z,(dy,dx),axis=(1,2)).reshape(len(M),n)
            if not np.any(M.sum(0)*y.sum(0)>0):
                assert np.allclose(M.sum(1),y.sum(1))
                return y,[dy,dx]
    raise ValueError('cannot move without overlap')
def primitives(r):
    x,t,_,H=observed(str(r['i']),r['folder'])
    pos,im,M,xy,a=raster(r,t);n=t[2,-1].size
    region=M[0]*a[0,:,None]
    region/=np.maximum(region.sum(0),1)
    ctrl,delta=shift_mask(region)
    T=np.zeros((len(region),n));T[:,im]=region
    L=np.zeros_like(T);L[:,im]=ctrl
    mask=np.zeros((n,6))
    mask[:im[0],0]=1;mask[im[-1]+1:,5]=1
    ids=t[2,-1].ravel()
    mask[:im[0],1]=np.isin(ids[:im[0]],np.arange(15,19))
    mask[:,0]-=mask[:,1]
    mask[:,2]=T.sum(0);mask[:,3]=L.sum(0);mask[im,4]=1-mask[im].sum(1)
    assert mask.min()>-1.e-8 and np.allclose(mask.sum(1),1.)
    mix=final_effect(H[-1:])[0][0]
    return x,t,H,mix,mask,T,L,delta
def permute(T,L,p,Y):
    # Y(t,j) = projection of value at t onto digit j. Linear map, exact before rounding.
    U=T/T.sum(1,keepdims=True)
    means=np.einsum('lt,htd->hld',U,Y)
    gain=p@T.T;control=p@L.T
    y=[];z=[]
    for a in range(1,len(T)):
        change=np.roll(means,-a,axis=1)-means
        assert np.max(abs(change.sum(1)))<1.e-7
        y.append(np.einsum('hl,hld->hd',gain,change))
        z.append(np.einsum('hl,hld->hd',control,change))
    return np.stack(y),np.stack(z)
def calc(r,x,t,H,mix,mask,T,L,delta,b):
    h=b*2+1;i=b//4
    q,k,v,y=unpack(t,i)
    p=softmax(q,k.transpose(1,0,2));raw=np.einsum('ht,htd->hd',p,v[np.arange(16)//8])
    assert relative(raw,y)<.01
    _,gate,inj=gates(b,x[h-1],H[h-1])
    D=active(b,mix,gate,inj).reshape(4,16,256)
    Y=np.einsum('htd,jhd->htj',v[np.arange(16)//8],D)
    s=np.einsum('ht,htj,tk->hkj',p,Y,mask)
    full=np.einsum('hd,jhd->hj',y,D)
    assert np.allclose(np.einsum('hd,jhd->hj',raw,D),s.sum(1))
    a,c=permute(T,L,p,Y)
    return dict(b=b,mass=p@mask,affinity=p@T.T,digit=s,
            residual=full-s.sum(1),change=a,control=c,overlap=np.sqrt(p)@np.sqrt(p).T)
def run():
    records=[]
    for i,r in enumerate(cohort()):
        args=primitives(r)
        g=dict(group=r['group'],idx=r['i'],task=r['f'],label=r['label'],offset=args[-1],pred=int((args[0][-1]@head().T).argmax()),blocks=[])
        for b in BLOCKS:g['blocks'].append({k:u.tolist() if type(u)==np.ndarray else u for k,u in calc(r,*args,b).items()})
        records.append(g)
    (WORK/'position-permutations.json').write_text(json.dumps(records))
def margin(x,y):
    assert x.shape[-1]==4
    return ((x[...,y]-x.mean(-1))*4/3)
def group(data,b,task=None):
    z=[r for r in data if task is None or r['task']==task]
    Q=[]
    for r in z:
        v=r['blocks'][BLOCKS.index(b)]
        assert b==v['b']
        target=r['label']
        signed=lambda x:margin(np.asarray(v[x]),target)
        Q.append(dict(mass=np.array(v['mass']),association=margin(np.array(v['affinity']),target) if len(v['affinity'][0])==4 else np.zeros(16),
                delta=signed('change').mean(0),control=signed('control').mean(0),
                overlap=np.array(v['overlap']),areas=signed('digit'),total=signed('digit').sum(1)+signed('residual')))
    return {k:np.stack([q[k] for q in Q]) for k in Q[0]}
def report():
    data=read(WORK/'position-permutations.json')
    for b,n in [(31,6),(35,5),(39,0)]:
        D=group([r for r in data if r['task'] not in ('verification','audit')],b)
        print('B',b)
        for h in {31:[1,2,5,6,7],35:[2,3,4,5,6,7],39:[0,4,8]}[b]:
            print(h,'mass',np.round(D['mass'][:,h].mean(0)*100,1),'overlap %.2f'%D['overlap'][:,h,n].mean(),
                    'true mass pp %.2f'%(100*D['association'][:,h].mean()),'d/control/total',np.round([D[k][:,h].mean() for k in ('delta','control','total')],3))
    for f in TRIALS+EXTRA:
        D=group(data,35,f);print(f,'head 5/dxy',np.round([D[k][:,5].mean() for k in ('delta','control','total')],3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
