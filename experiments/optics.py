"""Independent vectorized replay of plain-BF16 edits and measured 2×2 spatial mixing."""
from .writers import *
from .screen import artifact
def transformed(key,w,delta):
    x=w.astype('f8')
    if key=='v.merger.fc1.weight':x=x.reshape(-1,4,1152);mean=x.mean(1,keepdims=True)
    elif key=='v.pos.weight':mean=x.mean(0,keepdims=True)
    elif key=='v.patch.weight':mean=x.mean((-1,-2),keepdims=True)
    elif key.startswith('v.merger.fc2.'):mean=0.
    elif key=='blk.31.attn_q_norm.weight':mean=-1.
    else:raise KeyError(key)
    full=(x+(x-mean)*delta).reshape(w.shape).astype('f4')
    return full,roundbf(full)
def check(*names):
    W=loadweights('vision');W['blk.31.attn_q_norm.weight']=bf((WORK/'audit/qnorm.bin').read_bytes()).reshape(10,256)[7]
    from glob import glob
    names=names or ['scr-'+a for a in 'merge_low merge_high patch_low patch_high gain_low gain_high pos_low pos_high query_low query_high'.split()]
    for n in names:
        rec=artifact(n)['export'];proof=[]
        for v in rec['edits']:
            key=v['key'];w=W[key]
            assert sha(tobf(w))==v['source']
            full,y=transformed(key,w,rec['delta'])
            assert sha(tobf(y))==v['result']
            norm=np.linalg.norm
            proof.append(dict(key=key,verified=v['result'],relative_roundoff=float(norm(y-full)/norm(w)),relative_edit=float(norm(y-w)/norm(w)),
                      changed=int((y!=w).sum()),requested=rec['delta']))
        out=WORK/'audit'/('verify-'+n+'.json');out.write_text(json.dumps(proof))
        print(n,[(r['changed'],round(r['relative_roundoff'],6)) for r in proof])
def merger(W,x,delta=0,eps=1e-6,exact=False):
    xr=x-x.mean(-1,keepdims=True)
    xn=xr/np.sqrt(np.mean(xr*xr,axis=1,keepdims=True)+eps)
    norm=roundbf(xn*W['v.merger.norm.weight']+W['v.merger.norm.bias']).reshape(-1,4608)
    key='v.merger.fc1.weight'
    fc1=W[key] if delta==0 else transformed(key,W[key],delta)[1]
    out=norm@fc1.T+W['v.merger.fc1.bias']
    if exact:
        a=abs(out)/np.sqrt(np.float32(2)); t=1/(1+.3275911*a)
        erf=np.sign(out)*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*np.exp(-a*a))
        act=roundbf(out*.5*(1+erf))
    else:act=roundbf(out*.5*(1+np.tanh(.79788456*out*(1+.044715*out*out))))
    embedding=roundbf(act@W['v.merger.fc2.weight'].T+W['v.merger.fc2.bias'])
    return embedding,norm,out,act
def test(i='0'):
    W=loadweights('vision')
    hd,d=decode(WORK/'trace/maps-c'/i/'v.trace')
    a,x,e=load('maps-c',i);gold=e[6,-1]
    for exact in [False,True]:
        for eps in (1e-5,1e-6):
            sim,n,z,t=merger(W,d[10,54],eps=eps,exact=exact)
            err=np.linalg.norm(sim-gold)/np.linalg.norm(gold)
            print(exact,eps,err,np.mean(gold==sim),np.std(gold),np.std(sim))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
