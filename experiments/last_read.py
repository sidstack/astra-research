"""Reciprocal last-state conditioning of the terminal attention read at B39."""
import sys,json,numpy as np
from functools import lru_cache
from .signed_gate import one,compare,region,read,S,root,Wout,load,WORK,sha
from .state_effect import contrast
from .latepaths import twelve
from .recurrent import relative,cosine,get,gain,codes
from .writers import roundbf
from .attention import weights
from .attention_gate import project
from .match_transport import SUFFIX
from tools.studio import plt,publish
from .gate_figures import palette
@lru_cache(None)
def criteria():return np.load(root('desk-writer')/'decomp.npz')['A'].astype('f8')
def coeff(i,c):return criteria()[i,[0,S.index(c)]].mean(0).reshape(4,2048)
@lru_cache(6)
def info(i,c):
    name=f'{i}-{c}'
    a,x,d=load('features',name)
    b,u,t=load('deskprobe',name)
    assert np.array_equal(x,u) and a['request']==b['request']
    H=np.stack([d[25,k].ravel() for k in range(81)])
    r=one(x,t,H,39)
    assert np.array_equal(r['i'],gain(d,79).ravel())
    return a,x,d,t,r
def mix(a,b,d,x):
    """a holds the preceding positions, b holds the incoming terminal position."""
    ta,xa,da,sa,u=a;tb,xb,db,sb,v=b
    assert all(np.array_equal(sa[k,-1],sb[k,-1]) for k in (2,3,4,5))
    assert np.array_equal(x[78],xb[78]) and np.array_equal(d[25,78],db[25,78])
    assert np.array_equal(d[27,79],db[27,79])
    q=v['q']
    k,val=[np.concatenate([u[z][:,:-1],v[z][:,-1:]],axis=1) for z in ('k','v')]
    p=weights(q,k.transpose(1,0,2))
    y=np.einsum('ht,htd->hd',p,val[np.arange(16)//8])
    prior=d[25,78].reshape(4,2048)
    q0,f,g,z,proj,out=project(39,x[78],prior,roundbf(y))
    assert np.array_equal(f,v['f']) and np.array_equal(g,v['i'])
    actual=get(d,79)
    checks=dict(coded=relative(z,actual),proj=relative(proj,d[42,79].ravel()),
          actual=relative(out-prior,d[25,79].reshape(4,2048)-prior),q=relative(q0[:,64:],q[:,64:]))
    if a is b:checks['y']=relative(y,u['y'])
    # Adopt measured coded inputs and outputs, with simulated attention. Error stays in residual terms.
    return dict(q=q,k=k,v=val,y=y,f=f.astype('f8'),i=g.astype('f8'),z=actual.astype('f8'),p=d[42,79].ravel().astype('f8'),
         s=(out-prior).astype('f8'),d=(d[25,79].reshape(4,2048)-prior).astype('f8'),
         full=float(x[-1]@contrast()),checks=checks)
def paths(v):
    # Returns contributions of context and final row, plus interaction and both conditional effects.
    early=(v[1]-v[0]);row=v[:,1]-v[:,0]
    assert np.allclose(early[1]-early[0],row[1]-row[0])
    D=np.stack([early.mean(0),row.mean(0),row[1]-row[0],early[0],early[1],row[0],row[1]])
    assert np.allclose(D[0]+D[1],v[1,1]-v[0,0])
    return D
def products(z,L):
    return np.sum((z['i']@L@Wout(39)*z['z']).reshape(16,256),axis=1)
def do(i,app,c):
    a=info(i,c);b=info(i,'clean')
    R=[[None]*2 for j in range(2)]
    for j,u in enumerate([a,b]):
        for k,v in enumerate([a,b]):
            if j==k:t,x,d=u[:3]
            else:
                src,dst=(c,'clean') if j==0 else ('clean',c)
                t,x,d=load('late-evidence',f'{i}-{src}-{dst}-cut78')
                assert t['request']==u[0]['request'] and np.array_equal(x[:78],u[1][:78])
            R[j][k]=mix(u,v,d,x)
    L=coeff(i,c)
    def calc(f):
        grid=np.stack([[f(r) for r in s] for s in R])
        return paths(grid).tolist()
    V=calc(lambda r:r['full']);h=calc(lambda r:products(r,L))
    M=region(i,c,a[3])
    cross=[]
    for path in (0,1):
        A=np.array(R,dtype=object) if path==0 else np.array(R,dtype=object).T
        order=[compare(A[0,k],A[1,k],L,M,39) for k in range(2)]
        z={key:(order[0][key]+order[1][key])*.5 for key in order[0]}
        for k,m in enumerate(order):
            assert abs(m['total']-((A[1,k]['d']-A[0,k]['d'])*L).sum())<1.e-9
        cross.append({key:v.tolist() for key,v in z.items()})
    # Context, at the same last state, alters only K,V, and numerics.
    early=np.array(cross[0]['regions'])
    assert np.allclose(early[:,0],0) and np.allclose(np.array(cross[0]['tail'])[:,:,-1],0)
    # Incoming state with earlier bank fixed has K,V changes only at one final position.
    other=np.array(cross[1]['regions']);last=np.array(cross[1]['tail'])
    assert np.allclose(other[:,1:,:-1],0) and np.allclose(last[:,1:,:-1],0)
    assert np.allclose(h[0],np.sum(cross[0]['per_head'],axis=1))
    total=calc(lambda r:np.sum(L*r['d']))
    assert np.allclose([r['total'] for r in cross],total[:2])
    return dict(case=i,app=app,error=c,moves=V,per_head=h,total=total,
            conditions=[[r['checks'] for r in s] for s in R],paths=cross)
def run():
    rows=[do(i,app,c) for i,app in twelve() for c in S[1:]]
    (WORK/'last-read.json').write_text(json.dumps(rows))
    verify(rows)
def verify(rows):
    for key in ['coded','proj','actual','q','y']:
        data=[d[key] for t in rows for k,row in enumerate(t['conditions']) for j,d in enumerate(row) if key in d]
        print(key,len(data),np.round([np.median(data),np.mean(data),max(data)],5))
        assert np.mean(data)<.015
def report():
    data=read(WORK/'last-read.json');verify(data)
    for c in S[1:]:
        R=[r for r in data if r['error']==c]
        for val in ['moves','total','per_head']:
            z=np.array([r[val] for r in R]).mean(0)
            if val=='per_head':
                for h in (8,3,15,4):print(c,h,z[:,h].round(3))
            else: print(c,val,z.round(3))
        for j in (0,1):
            d=np.array([r['paths'][j]['per_head'] for r in R]).mean(0)
            s=np.array([r['paths'][j]['tail'] for r in R]).mean(0)
            print('branch',j,'8 terms',d[8].round(4),'tail V',s[8,2].round(3),'3 terms',d[3].round(3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
