"""Forward propagation of exact finite differences in two scalar-projected recurrent states."""
from .recparts import *
from .match_transport import SUFFIX
from .construct import TARGET
from pathlib import Path
from itertools import product
WHERE=PARTS[:6]+SUFFIX
COMP=['Decay','Key','Write factor','Value']
def finite_pair(q,k,v,b,a,loc,check=False):
    """Two endpoints × sequence × width. v already projected. Each row of loc sums to one."""
    c,n,d=k.shape;assert c==2 and q.shape==(2,d) and b.shape==a.shape==v.shape==(2,n)
    assert len(loc)==n and np.allclose(loc.sum(1),1)
    # The paired operators are fixed by their measured inputs. Decompose each product symmetrically.
    state=np.zeros((2,d))
    record=np.zeros((4,loc.shape[1],d))
    for j in range(n):
        x=loc[j];J=x[:,None]
        k0,k1=k[:,j];km=(k0+k1)*.5;dk=k0-k1
        a0,a1=a[:,j];b0,b1=b[:,j]
        record*=(a0+a1)*.5
        record[0]+=(a0-a1)*.5*J*(state[0]+state[1])
        z=state*a[:,j,None]
        e=v[:,j]-(z*k[:,j]).sum(-1)
        w=e*b[:,j]
        r=-(record@km)
        r[1]-=x*(dk@((z[0]+z[1])*.5))
        r[3]+=x*(v[0,j]-v[1,j])
        r*=(b0+b1)*.5
        r[2]+=x*(b0-b1)*.5*(e[0]+e[1])
        record+=r[...,None]*km
        record[1]+=(w[0]+w[1])*.5*J*dk
        state=z+w[:,None]*k[:,j]
        if check:assert np.allclose(state[0]-state[1],record.sum((0,1)),atol=1.e-10)
    diffq=(q[0]-q[1])*.5@(state[0]+state[1])*d**-.5
    bysite=(record@((q[0]+q[1])*.5))*d**-.5
    actual=(state*q).sum(-1)*d**-.5
    assert np.isclose(actual[0]-actual[1],bysite.sum()+diffq,atol=1.e-8)
    return bysite,float(diffq),actual

def location(t,i):
    R=segmentation(t,i)
    assert np.all(R[:6,-8:]==0) and np.array_equal(t[2,-1].ravel()[-8:],[248054,248046,198,248045,74455,198,248068,248069])
    loc=np.zeros((len(WHERE),R.shape[-1]))
    loc[:6]=R[:6];loc[-8:,-8:]=np.eye(8)
    assert np.allclose(loc.sum(0),1)
    return loc.T

def project_pair(f,g,W,A,loc):
    def mu(k):return (f[k]+g[k])*.5
    def delta(k):return f[k]-g[k]
    B=mu('injected')@A
    U=(B@W).reshape(32,128)
    pre=rot(U)*f['W'] # value x channels in original coordinates after RMS gain
    D=pre*((f['scale']*f['wave']+g['scale']*g['wave'])*.5)
    z=pre*mu('x')
    gate=(z*mu('scale')*delta('wave')).sum(1)
    norm=(z*mu('wave')*delta('scale')).sum(1)
    result=(U*delta('activation')).sum(1)
    rec=(D*delta('x')).sum(1)
    addr=delta('weight')*np.einsum('thd,hd->th',mu('value'),D)
    val=mu('weight')*np.einsum('thd,hd->th',delta('value'),D)
    src=np.stack([loc.T@addr,loc.T@val])
    return D,src,np.stack([result,rec,gate,norm,result-rec-gate-norm,rec-src.sum((0,1))])
def operands(t,h,i,D):
    q,k,v,b,a,*_=tensors(t,h,64,'repeat')
    return q[i],k[:,i],v[:,i]@D,b[:,i],np.exp(a[:,i])
def analyze():
    folder='features';rootdir=root(folder)
    config=read(rootdir/'recurrent.json');assert config['chunk']==64 and config['scheme']=='repeat'
    old=read(rootdir/'recparts.json')
    A=np.load(WORK/'trace/desk-writer/decomp.npz')['A'].reshape(24,3,4,2048)
    W=loadweights('recurrent')
    data=[]
    for i in range(24):
        raw=[load(folder,f'{i}-{c}')[2] for c in S]
        loc=location(raw[0],i)
        for t in raw:assert np.array_equal(loc,location(t,i))
        for h in LAYERS:
            w=W[f'blk.{(h-1)//2}.ssm_out.weight']
            part=[factors(t,h,64,'repeat',1.e-6) for t in raw]
            for j in (1,2):
                oldref,=[r for r in old if r['i']==i and r['case']==S[j] and r['h']==h]
                D,Y,Z=project_pair(part[0],part[j],w,(A[i,0]+A[i,j])*.5,loc)
                assert np.allclose(Z[0],oldref['head'],atol=1.e-5)
                assert np.allclose(Y[:,:6],np.array(oldref['by_location'])[:,:6],atol=1.e-5)
                assert np.allclose(Y[:,-8:].sum((0,2)),oldref['curve'][-8:],atol=1.e-5)
                checks=[]
                for index in [9,12]:
                    f=[operands(raw[z],h,index,D[index]) for z in [0,j]]
                    s,q,x=finite_pair(*(np.stack(pair).astype('f8') for pair in zip(*f)),loc)
                    assert abs(s.sum()+q-Y[:,:,index].sum())<2.e-5
                    checks.append(dict(index=index,query=q,states=x.tolist(),parts=s.tolist()))
                data.append(dict(i=i,app=oldref['app'],condition=S[j],h=h,terms=Z.tolist(),source=Y.tolist(),finite=checks))
        if (i+1)%4==0:print('checked',i+1,flush=True)
    (rootdir/'recurrent-route.json').write_text(json.dumps(data))
def summary():
    rows=read(root('features')/'recurrent-route.json')
    for h in LAYERS:
        for j,head in enumerate([9,12]):
            for k in S[1:]:
                x=[r for r in rows if r['h']==h and r['condition']==k];assert len(x)==24
                B=np.stack([r['finite'][j]['parts'] for r in x])
                Q=np.array([r['finite'][j]['query'] for r in x])
                T=np.array([r['terms'] for r in x])[:,:,head]
                print(h,head,k,'all rec gate norm',np.round(T.mean(0)[:4],3),'qty',np.round(np.r_[Q.mean(),B.mean(0).sum(1)],3),'pos',np.round(B.mean(0).sum(0),3))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
