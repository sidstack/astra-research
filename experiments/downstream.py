"""What really changes at B39 under earlier interventions, from live coded inputs to terminal read."""
import numpy as np
from .last_read import *
from .state import tobf
def measured(t):
    return t[25,79].ravel()-t[25,78].ravel()
def contribution(L,s,d):
    O=Wout(39)
    a,b=[get(x,79).astype('f8') for x in [s,d]]
    i,j=[gain(x,79).ravel().astype('f8') for x in [s,d]]
    w=((i+j)*.5@L)@O
    codes=(w*(b-a)).reshape(16,256).sum(1)
    gates=(((j-i)@L@O)*((b+a)*.5)).reshape(16,256).sum(1)
    direct=L.ravel()@(measured(d)-measured(s))
    return dict(codes=codes,gates=gates,direct=direct,remainder=direct-codes.sum()-gates.sum())
def computational(u):
    return np.stack([u[25,j].ravel() for j in range(72,81)]).astype('f8')
def measure(folder,t):
    i=t['case'];source=t['condition'];target=t['donor']
    error=next((a for a in (source,target) if a!='clean'),None)
    if error is None:return
    kind=t.get('kind','')
    if folder=='late-evidence' and kind in ('self','write79','write80'):return
    if folder=='memoryswap':kind=t['factor']+str(t['site'])
    if folder=='valpair':kind+=str(t['site'])
    assert error in S[1:] and (source=='clean')!=(target=='clean')
    a,x,d=info(i,source)[:3];b,y,e=info(i,target)[:3]
    p,u,m=load(folder,t['tag'])
    assert a['request']==p['request'] and p['donor']==t['sha']
    if not kind.startswith('cut'):assert np.array_equal(d[25,72],m[25,72])
    orient=1 if target=='clean' else -1
    L=coeff(i,error)*orient
    effect=contribution(L,d,m)
    assert np.array_equal(m[42,79],m[26,79]) and np.array_equal(d[42,79],d[26,79])
    z=computational(m)-computational(d)
    D=np.diff(z,axis=0,prepend=np.zeros_like(z[:1]))@L.ravel()
    truth=float(orient*(u[-1]-x[-1])@contrast())
    gap=float(orient*(y[-1]-x[-1])@contrast());assert gap>0
    assert abs(D[7]-effect['direct'])<1.e-7
    return dict(case=i,condition=error,orient=orient,app=t['app'],site=kind,observed=truth,gap=gap,
        writes=D.tolist(),mix=truth-D.sum(),gain=effect['gates'].tolist(),coded=effect['codes'].tolist(),
        error=effect['remainder'],run=folder,tag=t['tag'])
def run():
    out=[]
    for folder in ('late-evidence','memoryswap','valpair'):
        rows=sorted(read(root(folder)/'scores.json'),key=lambda r:r['case'])
        for t in rows:
            r=measure(folder,t)
            if r:out.append(r)
        print(folder,len(out),flush=True)
    assert len(out)==12*4*6+8*4*4+8*4*4
    (WORK/'secondary-response.json').write_text(json.dumps(out))
ORDERS=['cut72','cut76','cut78','write73','write75','write77','state73','gate73','state77','gate77','head73','orth73','head77','orth77']
def splitcases(rows,site,err):
    use=[r for r in rows if r['site']==site and r['condition']==err]
    ids=sorted(set(r['case'] for r in use))
    def avg(k):
        v=np.stack([[next(r[k] for r in use if r['case']==i and r['orient']==j) for j in (1,-1)] for i in ids])
        return v.mean(1)
    out={k:avg(k) for k in ('observed','gap','coded','gain','error','writes','mix')}
    out['heads']=out['coded']+out['gain']
    assert np.allclose(out['heads'].sum(1)+out['error'],out['writes'][:,7],atol=1.e-6)
    return out
def report():
    data=read(WORK/'secondary-response.json')
    print(sorted(set(r['site'] for r in data)))
    for kind in ORDERS:
        x=[]
        for c in S[1:]:
            r=splitcases(data,kind,c)
            g=r['heads'];a=r['observed'];p=r['writes']
            x.append(np.round([a.mean(),p[:,:7].sum(1).mean(),g[:,3].mean(),g[:,8].mean(),p[:,7].mean(),p[:,8].mean(),r['mix'].mean()],3))
        print(kind,x[0],x[1])
    for site in ['73','77']:
        for c in S[1:]:
            a,b=[splitcases(data,k+site,c) for k in ('head','orth')]
            print(c,site,'pos',((a['heads']-b['heads'])>0).sum(0),'mean',np.round((a['heads']-b['heads']).mean(0),3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
