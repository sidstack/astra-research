"""Signed direct effects versus observed downstream changes under the actual last-query patches."""
from .opponents import *
from .writers import final,roundbf,load
from .recurrent import codes
from .angle_attention import C
from .transcription import CONTRAST
from .state import tobf
def normalize(z):return z-z.mean(-1,keepdims=True)
def signed(z,l):
    return float((z[l]-z.mean())*4/3)
def sources():
    data={}
    for ds in ['bridge1','compass']:
        for run in ['temp-'+ds,'cand-'+ds]:
            for t in read(WORK/'trace'/run/'scores.json'):
                if t['block'] in (31,35,39):
                    data.setdefault((t['folder'],int(t['i'])),[]).append((run,t))
    assert len(data)==112
    return data
def write(y,f,Wp,g,pr):
    z=codes(roundbf(y.astype('f4')*f).reshape(32,128))
    o=roundbf(Wp@z)
    return z,roundbf(pr+g[:,None]*o).astype('f8')-pr
def projection(s,v):return np.einsum('ht,htd->hd',s,v)
def one(r,args,run,t,D):
    x,ctx,H,mix,mask,T,L,delta=args
    b=t['block'];h=2*b+1
    a,u,z=load(run,t['tag'])
    assert a['ref']==t['ref']==[r['ds'],r['key']]
    assert np.array_equal(x[:h],u[:h])
    baseq,k,v,y=unpack(ctx,b//4)
    newq=z[32,b//4].reshape(16,256)
    assert sha(tobf(newq))==t['sha']
    assert np.array_equal(newq,roundbf(baseq*(t['gain']/100)))
    p,p1=[softmax(q.astype('f8'),k.transpose(1,0,2)) for q in (baseq,newq)]
    V=v[np.arange(16)//8]
    y0,y1=[projection(s,V) for s in [p,p1]]
    assert relative(y0,y)<.01
    _,f,g=gates(b,x[h-1],H[h-1])
    U=w(b,'output');pr=H[h-1].reshape(4,2048)
    z0,s=write(y0,f,U,g,pr);z1,s1=write(y1,f,U,g,pr);real,recorded=write(y,f,U,g,pr)
    ref=(H[h]-H[h-1]).reshape(4,2048)
    A=D[:,None,:]*mix
    B,linear=map_read(b,A,g,f)
    zhead=np.einsum('jhd,hd->hj',B,(z1-z0).reshape(16,256))
    per=np.einsum('ti,ht,htd,jhd->hij',mask,p1-p,V,linear,optimize=True)
    clean=np.einsum('jhd,hd->hj',linear,y1-y0)
    assert np.allclose(per.sum(1),clean)
    direct=normalize(A.reshape(4,-1)@(s1-s).ravel())
    base_err=normalize(A.reshape(4,-1)@(s-ref).ravel())
    output_err=normalize(A.reshape(4,-1)@(recorded-ref).ravel())
    asis=H[-1]
    plus=(asis+(s1-s).ravel()).astype('f4')
    recomputed=final(W(),np.stack([asis,plus]))[0]@D.T
    terminal=normalize(recomputed[1]-recomputed[0])
    truth=normalize((u[-1]-x[-1])@D.T)
    assert np.allclose(truth,t['diff'],atol=.0001)
    assert t['before']==int((x[-1]@D.T).argmax()) and t['after']==int((u[-1]@D.T).argmax())
    if t['gain']==100:
        assert np.array_equal(x,u) and np.all(truth==0.) and np.all(terminal==0.) and np.all(clean==0.)
    def orient(r):return normalize(r).tolist()
    return dict(group=r['group'],task=r['f'],key=r['key'],block=b,label=r['label'],gain=t['gain'],source=run,
       before=t['before'],after=t['after'],move=orient(truth),static=orient(direct),read=orient(terminal),head=orient(zhead),
       regions=orient(per),mass=((p1-p)@mask).tolist(),area_as_read=orient(clean),base_err=orient(base_err),proj_err=orient(output_err),
       transfer=orient((u[h:]-x[h:])@D.T),error=relative(s,ref),chosen=[int(j) for j in (np.argmax(x[-1]@D.T+terminal),np.argmax(x[-1]@D.T+direct))])
def run():
    src=sources()
    rows=[];D=head().astype('f8')
    for j,r in enumerate(cohort()):
        arg=primitives(r)
        for name,t in src[r['folder'],r['i']]:
            rows.append(one(r,arg,name,t,D))
        if j%28==27:print(j+1,flush=True)
    assert len(rows)==504
    (WORK/'query-account.json').write_text(json.dumps(rows))
def r2(y,x):
    n=np.linalg.norm(x)
    if n==0:return None
    c=np.linalg.norm(y)
    return dict(cosine=cosine(y,x),norm=float(n/c),along=float((y*x).sum()/c**2),
                remaining=float(np.linalg.norm(y-x)/c),scale=float((y*x).sum()/n**2))
def grouped(rows,b,stage,gain):
    block=[t for t in rows if t['block']==b and t['source'].startswith(stage) and t['gain']==gain]
    assert len(block)==56
    order=np.arange(56);target=np.array([t['label'] for t in block])
    signal=lambda k:np.stack([t[k] for t in block])
    u=signal('move')
    def means(v):return np.take_along_axis(v,target.reshape([len(v)]+[1]*(v.ndim-1)),axis=-1).mean(0).squeeze()
    comparisons={k:r2(u,signal(k)) for k in ('static','read','base_err','proj_err')}
    heads={k:signal(k) for k in ('head','area_as_read','regions')}
    sig=signal('static')
    checks=dict(relative_error=relative(signal('base_err'),sig),maximum_full_error=max(t['error'] for t in block))
    choices=np.array([t['chosen'] for t in block])
    flips=np.array([t['before']!=t['after'] for t in block])
    correct=[(choices[:,j]==signal('after'))&flips for j in range(2)]
    out=dict(stage=stage,block=b,gain=gain,means={k:means(signal(k)).tolist() for k in ('move','static','read','base_err')},
             comparison=comparisons,checks=checks,flips=int(flips.sum()),repeated=[int(k.sum()) for k in correct],
             would_flip=(choices!=signal('before')[:,None]).sum(0).tolist(),
             term=[r2(u,heads['head'][:,j]) for j in range(16)],head_means=means(heads['head']).tolist(),
             write_energy=np.sqrt(np.square(heads['head']).sum((0,2))).tolist(),
             area_means=means(heads['regions']).tolist(),order=target.tolist())
    return out
def summarize():
    rows=read(WORK/'query-account.json');results=[]
    for b,stage in [(31,'temp'),(31,'cand'),(35,'temp'),(39,'temp')]:
        for g in [75,125]:
            r=grouped(rows,b,stage,g)
            print(b,stage,g,'means',np.array(list(r['means'].values())).round(3),'static/read/sim_error',
                 [(round(t['cosine'],3),round(t['norm'],3)) for t in list(r['comparison'].values())[:3]],'flips',r['flips'],r['repeated'])
            results.append(r)
    (WORK/'query-account-summary.json').write_text(json.dumps(results))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
