"""From the stored Q map and two preceding command keys to one signed linear functional."""
from .command_route import *
from .attention_gate import w
from .recurrent import codes
from .interaction import origin
from .attention import quant
from .action_path import label
from .writers import normalize
from .state import S
from .binding import P
from .command_stats import restore
from pathlib import Path
FORMS=['Measured','Raw','Coded','Gain','Fixed','Fixed keys','Fixed phase','Fixed raw','Output']
PANELS=['shelf','wires','stamp','studio','studio reversed','review','other goal','crossed']
def sources():
    for t in read(P/'binding/rows.json'):
        yield dict(app=t['app'],layout=t['i'],group='crossed',goal=t['q'],cond=label(t['q']!=t['s'],t['b']),
             location=list(origin(t)),primary=bool(t['prior']))
    DD=read(WORK/'replication/manifest.json')
    for i,r in enumerate(DD):
        for j in range(len(set(r['request']))):
            yield dict(app=r['app'],layout=r['layout'],group='new',goal=j,cond=label(r['wrong'],r['saved']),location=['newroles',f'{i}-{j}'],primary=j==0)
    apps={v['layout']:v['app'] for v in read(WORK/'actions.json') if v['arm']=='strict'}
    for i in range(24):
        for k in S:
            yield dict(app=apps[i],layout=i,group='review',cond=k,goal=0,location=['deskreview',f'{i}-{k}'],primary=True)
def keys(d):
    k=quant(d[30,9].reshape(-1,2,256)[POS]).astype('f8')
    return (k[1]-k[0])[np.arange(16)//8]
def gain39():return w(39,'q_norm').astype('f8')+1.
def direction(k,phase):return apply(k,phase.conj())*gain39()/16
@lru_cache(None)
def query_W():return w(39,'qg').reshape(16,2,256,2048)[:,0]
def operator(r):
    return rot(np.einsum('hd,hdc->hc',r,query_W(),optimize=True))
def compute():
    table=[]
    work=[];m=0
    for r in sources():
        a,x,d=load(*r['location']);t,_=masks(d,r['group']=='review')
        F=codes(x[78].reshape(16,128))
        zraw=(query_W()@F)
        z=roundbf(zraw)
        q=roundbf(normalize(z)*gain39().astype('f4'))
        observed=d[32,9].reshape(16,256).astype('f8')
        ph=rotation(q,observed,np.arange(8,16))
        g=keys(d)
        A=direction(g,ph)
        L=operator(A)
        den=np.sqrt(np.mean(z.astype('f8')**2,axis=1)+1.e-6)
        t=(g*observed).sum(1)/16
        y1=L@x[78]/den
        y2=(A*zraw).sum(1)/den
        y3=(A*z).sum(1)/den
        actual=(g*apply(q,ph)).sum(1)/16
        diff=abs(t-actual).max()
        m=max(m,diff)
        work.append(dict(phase=ph,k=g,A=A,den=den,x=x[78],L=L[3],z=z,zraw=zraw,t=t,phased=actual,
                 base=y1,coded=y2,normed=y3,lens=x@basis()[1].T@basis()[2].T))
        table.append(dict(**r,request=a['request'],position=d[4,-1][:,-1].tolist()))
        if len(table)%48==0:print(len(table),flush=True)
    print('max log error',m)
    assert len(table)==336
    (WORK/'command-linear.json').write_text(json.dumps(table))
    np.savez(WORK/'command-linear.npz',**{k:np.stack([r[k] for r in work]) for k in work[0]})
def selected(D,name):
    def check(r):
        if name=='review':return r['group']=='review'
        if name=='crossed':return r['group']=='crossed'
        if name=='other goal':return r['group']=='crossed' and r['goal']==1
        if name=='studio reversed':return r['group']=='new' and r['goal']==1
        return r['group']!='review' and r['primary'] and r['app']==name
    return np.where([check(t) for t in D])[0]
def groups(D,name):
    ids=selected(D,name)
    order=sorted(set(D[i]['layout'] for i in ids))
    rows=[]
    for j in order:
        records=[i for i in ids if D[i]['layout']==j]
        q=sorted(set(D[i]['goal'] for i in records))
        z=[]
        for g in q:
            p={D[i]['cond']:i for i in records if D[i]['goal']==g}
            z.append([p[k] for k in OLD if k in p])
        rows.append(z)
    return np.array(rows)
def assess(y,g):
    t=y[g];left=t[:,:,0].min(1);right=t[:,:,1:].max((1,2))
    delta=left-right
    v0=t[:,:,0:1]-t[:,:,1:]
    return dict(n=len(g),order=(delta>0).sum(0).tolist(),separate=((left>0)&(right<0)).sum(0).tolist(),clean=(left>0).sum(0).tolist(),
             gap=delta.mean(0).tolist(),change=v0.mean((0,1,2)).tolist(),events=v0.reshape(-1,*v0.shape[3:]).tolist())
def dataset():
    return read(WORK/'command-linear.json'),dict(np.load(WORK/'command-linear.npz'))
def derive(D,T):
    ix=selected(D,'shelf');assert len(ix)==36
    def train(k):return T[k][ix].mean(0)
    k=train('k');p=train('phase');p=p/abs(p)
    A=train('A')
    L=operator(A)
    rng=np.random.default_rng(91307)
    controls=np.stack([np.concatenate([rng.permutation(v)*rng.choice([-1,1],len(v)) for v in [A[3,:64],A[3,64:]]]) for _ in range(64)])
    assert np.allclose(np.linalg.norm(controls,axis=1),np.linalg.norm(A[3]))
    q=T['z']/T['den'][:,:,None]
    def project(A):return (A*q).sum(-1)
    frozen=project(A)
    frozenK=project(np.stack([direction(k,b) for b in T['phase']]))
    frozenP=project(np.stack([direction(x,p) for x in T['k']]))
    ref=(T['x'].astype('f8')@L.T)
    allscores=np.stack([T['t'],T['base'],T['coded'],T['normed'],frozen,frozenK,frozenP,ref/T['den'],
              np.broadcast_to(T['lens'][:,78,4:5],T['den'].shape)],-1)
    return A,L,allscores,q[:,3]@controls.T
def difference(T,i,j):
    # orientation i minus j, scalar comparison at 39/3
    M=T['L'];g=1/T['den'][:,3];x=T['x'].astype('f8')
    s=T['base'][:,3]
    p=T['coded'][:,3];b=T['normed'][:,3];u=T['t'][:,3]
    def avg(z):return (z[i]+z[j])*.5
    def diff(z):return z[i]-z[j]
    out=[float((avg(M)@diff(x))*avg(g)),float(diff(M)@avg(x)*avg(g)),float(avg(s/g)*diff(g)),
         diff(p-s),diff(b-p),diff(u-b)]
    assert np.allclose(sum(out),diff(u))
    return out
def summarize():
    D,T=dataset()
    A,L,Y,U=derive(D,T)
    regions=[]
    for name in PANELS:
        idx=selected(D,name);grp=groups(D,name);xx=Y[:,3]
        a=assess(xx,grp);ctrl=assess(U,grp);all_h=assess(Y[:,:,4],grp)
        delta=np.stack([difference(T,j[0],k) for groupset in grp for j in groupset for k in j[1:]])
        same=T['A'][idx,3]@A[3]/(np.linalg.norm(A[3])*np.linalg.norm(T['A'][idx,3],axis=1))
        refa=T['L'][idx]@L[3]/(np.linalg.norm(L[3])*np.linalg.norm(T['L'][idx],axis=1))
        sh=np.array([cosine(xx[idx,0],xx[idx,j]) for j in range(xx.shape[1])])
        a.update(error=np.max(abs(xx[idx]-xx[idx,:1]),0).tolist())
        print(name,a['n'],a['order'],a['separate'],np.round([same.mean(),refa.mean(),sh[4]],3),np.round(delta.mean(0),3),
             'other',max(ctrl['order']),max(all_h['order']))
        regions.append(dict(name=name,metrics=a,ctrl=ctrl,heads=all_h,terms=delta.tolist(),q_cos=same.tolist(),lin_cos=refa.tolist(),rawcos=sh.tolist()))
    err=np.array([np.max(abs(T[k]-T['t']),0) for k in ['base','coded','normed','phased']])
    print('worst reconstruction',err[:,3])
    words,O,c,_,_=basis()
    m=np.stack([np.array([cosine(w,r) for w in c@O]) for r in L])
    print('weight-output cosine',np.round(m[3],3))
    (WORK/'command-linear-summary.json').write_text(json.dumps(dict(entries=regions,worst=err.tolist(),alignment=m.tolist(),scores=Y[:,3].tolist(),forms=FORMS)))
    np.savez(WORK/'command-fixed.npz',A=A,L=L,measured=Y,controls=U)
def curve():
    D=read(WORK/'command-linear.json')
    Z=np.load(WORK/'command-fixed.npz');L=Z['L']
    v=[]
    for r in D:
        a,x,d=load(*r['location'])
        assert a['request']==r['request']
        v.append(x.astype('f8')@L.T)
    Y=np.stack(v)
    ans={s:assess(Y,groups(D,s)) for s in PANELS}
    for name,r in ans.items():
        z=np.array(r['order'])[:,3]
        print(name,z[[0,15,31,47,55,63,69,71,72,73,75,76,77,78,79,80]])
    (WORK/'command-trajectory.json').write_text(json.dumps(ans))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
