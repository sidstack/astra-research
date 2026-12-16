"""Offline final-content projections, reciprocal FFN substitution and downstream final-read controls."""
from functools import lru_cache
import sys,json
import numpy as np
from .action_path import basis,COORDS
from .features import gain
from .writers import roundbf,final
from .residual_axis import W
from .readtrace import WORK,load,read
from .metrics import episodes
from .state import S
from tools.studio import publish,plt

norm=np.linalg.norm
def unit(x):
    assert norm(x)>0
    return x/norm(x)
def projection(x,u):
    return (x@u)[...,None]*u
def parts(core,a,b,both):
    A=((a-core)+(both-b))*.5
    B=((b-core)+(both-a))*.5
    assert np.allclose(A+B,both-core,rtol=1.e-6,atol=1.e-6)
    return A,B,(both-a)-(b-core)
@lru_cache(None)
def rows():
    _,D,C,_,_=basis()
    return C@D
def capture(run,tag):
    a,x,d=load(run,tag)
    return dict(v=x[-1].copy(),h=d[25,79].reshape(4,-1).copy(),g=gain(d,80).reshape(4,1).copy(),
                y=d[26,80].ravel().copy(),post=d[25,80].reshape(4,-1).copy(),request=a['request'],donor=a['donor'])
@lru_cache(None)
def original(i,state):return capture('features',f'{i}-{state}')
def output(post):
    return final(W(),post.reshape(-1,8192))[0].astype('f8')@rows().T
def inject(h,g,y):
    return roundbf(h+g*roundbf(y)[...,None,:])
def app_axes():
    axes={}
    for name in ['shelf','wires']:
        I=[r['id'] for r in episodes('stock-dev') if r['app']==name]
        Y=np.asarray([[original(i,k)['y'] for k in S] for i in I],'f8')
        diffs=(Y[:,0,None]-Y[:,1:]).reshape(-1,2048)
        v=unit(diffs.mean(0))
        _,sv,V=np.linalg.svd(diffs,full_matrices=False)
        w=unit((Y[::2]-Y[1::2]).mean((0,1)))
        axes[name]=np.stack([v,V[0],w])
        print(name,'PC1 var %.4f, |cos| %.4f, nuisance %.4f'%(sv[0]**2/(sv@sv),abs(v@V[0]),abs(v@w)))
    print('cross app mean direction dot',axes['shelf'][0]@axes['wires'][0])
    return axes
def gather():
    base=[];mod=[];desc=[]
    for run in ['late-evidence','memoryswap','valpair']:
        for p in read(WORK/'plans'/run/'plan.json'):
            i=p['case'];j=p['condition'];k=p['donor']
            if p.get('kind')=='self' or j==k:continue
            a=original(i,j)
            b=capture(run,p['tag'])
            assert a['request']==b['request'] and b['donor']==p['sha']
            kind=p.get('kind',p.get('factor'))
            if run!='late-evidence':kind+=str(p['params'][1])
            if kind=='write80':
                assert np.array_equal(a['h'],b['h']) and np.array_equal(a['g'],b['g'])
                assert np.array_equal(b['y'],original(i,k)['y'])
            sign=1 if k=='clean' else -1
            desc.append(dict(layout=i,app=p['app'],kind=kind,sign=sign,error=p.get('pair',k if sign<0 else j)))
            base.append(a);mod.append(b)
    assert len(desc)==640
    def stacks(data):return {k:np.stack([t[k] for t in data]) for k in ('v','h','g','y','post')}
    return stacks(base),stacks(mod),desc
def chunked(h,g,y,chunk=160):
    a=[]
    for j in range(0,len(h),chunk):
        sl=slice(j,j+chunk)
        a.append(output(inject(h[sl],g[sl],y[sl])))
    return np.concatenate(a)
def rel(a,b):return norm(a-b,axis=0)/np.maximum(norm(b,axis=0),1.e-10)
def run():
    axes=app_axes()
    A,B,desc=gather()
    s=np.array([r['sign'] for r in desc])[:,None]
    y=A['y'].astype('f8')
    dy=B['y']-y
    old=A['v'].astype('f8')@rows().T
    new=B['v'].astype('f8')@rows().T
    h,g=B['h'],B['g']
    full=chunked(h,g,y+dy)
    core=chunked(h,g,y)
    prev=chunked(A['h'],A['g'],y)
    with_post=output(B['post'])-output(A['post'])
    exact=new-old
    idx=np.array([t['kind']=='write80' for t in desc])
    assert idx.sum()==48 and np.allclose(core[idx],prev[idx],atol=1.e-6)
    err=rel((full-core)[idx],exact[idx])
    print('actual FFN swap vs reconstruction, rel RMS',err.round(5),'exact post',rel(with_post[idx],exact[idx]).round(5))
    print('relative post-injection error',norm(inject(h,g,y+dy)-B['post'])/norm(B['post']))
    for r in (A,B):
        print('actual individual final vs approximate',rel(output(r['post']),r['v']@rows().T).round(5))
    assert np.all(err[:2]<.05)
    rng=np.random.default_rng(31294)
    projections={}
    additional=[]
    for app,opposite in [('shelf','wires'),('wires','shelf')]:
        U=axes[opposite];v=U[0]
        P=[]
        for _ in range(32):
            z=rng.permutation(v)*rng.choice([1,-1],size=len(v))
            P.append(unit(z-(v@z)*v))
        projections[app]=np.vstack([U,P])
        additional.append(dict(fit=opposite,n=12,axis_cos=float(abs(U[0]@U[1])),nuisance=float(U[0]@U[2])))
    M=np.stack([projections[r['app']][:3] for r in desc])
    values=np.einsum('nd,nkd->nk',dy,M)
    sq=np.square(dy).sum(1)
    effects=[];controls=[]
    for i,name in enumerate(['mean','first','odd_even']):
        d=values[:,i,None]*M[:,i]
        pa=chunked(h,g,y+d)
        pb=chunked(h,g,y+dy-d)
        a,b,ab=parts(core,pa,pb,full)
        effects.append(dict(proj=s*a,comp=s*b,cross=s*ab,only=s*(pa-core),energy=np.square(values[:,i])/np.maximum(1.e-10,sq)))
    print('starting matched random movement')
    # Compare equal-length moves on 32 independent orthogonal axes. Orientation is the sign
    # of the score on the *same* fitted state direction as for the measured displacement.
    for t in range(3,35):
        m=np.stack([projections[q['app']][t] for q in desc])
        d=values[:,0,None]*m
        assert np.allclose(norm(d,axis=1),abs(values[:,0]))
        control=chunked(h,g,y+d)-core
        controls.append(s*control)
    out=dict(design=additional,cos=float(axes['shelf'][0]@axes['wires'][0]),rms=err.tolist(),results=[])
    C=np.stack(controls,1)
    for i,r in enumerate(desc):
        m=dict(**r,energy=float(sq[i]),score=float(s[i,0]*values[i,0]),actual=(s*exact)[i].tolist(),
            replay=(s*(full-prev))[i].tolist(),content=(s*(full-core))[i].tolist(),context=(s*(core-prev))[i].tolist(),
            random=C[i,:,:2].tolist())
        for j,k in enumerate(['mean','first','odd_even']):m[k]={key:v[i].tolist() for key,v in effects[j].items()}
        out['results'].append(m)
    (WORK/'ffn-content.json').write_text(json.dumps(out,allow_nan=False))
def group(q):
    D=np.stack([r['content'] for r in q])
    result=dict(n=len(q),layouts=len(set(r['layout'] for r in q)),scores=int(sum(r['score']>0 for r in q)),
                content=D.mean(0).tolist(),total=np.mean([r['actual'] for r in q],0).tolist())
    for k in ['mean','first','odd_even']:
        R=[t[k] for t in q]
        a,b,h,c=[np.stack([r[z] for r in R]) for z in ('proj','comp','cross','only')]
        assert np.allclose(a+b,D,atol=1.e-5)
        result[k]=dict(energy=sum(x['energy']*m['energy'] for x,m in zip(R,q))/sum(r['energy'] for r in q),
            proj=a.mean(0).tolist(),remainder=b.mean(0).tolist(),residual=rel(a,D).tolist(),
            cross_rms=(np.square(h).mean(0)**.5).tolist(),alone=c.mean(0).tolist())
    random=np.stack([r['random'] for r in q])
    result['matched_abs_max']=abs(random.mean(0)).max(0).tolist()
    result['matched_abs_mean']=abs(random.mean(0)).mean(0).tolist()
    result['coupling']=float(np.corrcoef(D[:,:2].T)[0,1])
    return result
def report():
    r=read(WORK/'ffn-content.json')['results'];out={}
    v=lambda x:np.array(x)[:2].round(3)
    for kind in dict.fromkeys(t['kind'] for t in r):
        for app in ['all','shelf','wires']:
            q=[t for t in r if t['kind']==kind and app in ('all',t['app'])]
            g=group(q);out[kind+'-'+app]=g
            if app=='all' or kind in ('write79','write80'):
                print(kind,app,g['scores'],'of',len(q),'energy %.3f'%g['mean']['energy'],'Y',v(g['content']),'project',v(g['mean']['proj']),
                    'rest RMS',v(g['mean']['residual']),'odd',v(g['odd_even']['proj']),'rndmax',v(g['matched_abs_max']),'r %.2f'%g['coupling'])
        for k,vals in [('sign',[1,-1]),('error',['pending','wrong'])]:
            for a in vals:out[kind+'-'+str(a)]=group([t for t in r if t['kind']==kind and t[k]==a])
    (WORK/'ffn-summary.json').write_text(json.dumps(out,allow_nan=False))
def figure():
    d=read(WORK/'ffn-content.json');R=d['results']
    B=read(WORK/'ffn-summary.json')
    colors=['#70e2c2','#ffb770','#cc9efa','#63baf1']
    f,A=plt.subplots(2,3,figsize=(15,8.4),layout='constrained')
    for row,k in enumerate(['write80','write79']):
        t=[r for r in R if r['kind']==k]
        panel=['FFN exchanged','Attention exchanged'][row]
        a=A[row,0]
        for j,app in enumerate(['shelf','wires']):
            q=[r for r in t if r['app']==app]
            v=np.stack([r['content'] for r in q])
            u=np.stack([r['mean']['proj'] for r in q])
            a.scatter(*v[:,:2].T,c=colors[j],alpha=.8,s=19,label=app.title())
            a.scatter(*u[:,:2].mean(0),c=colors[j],marker='D',s=90,edgecolor='white')
            a.scatter(*v[:,:2].mean(0),c=colors[j],marker='X',s=108,edgecolor='white')
        a.axhline(0,c='white',alpha=.35);a.axvline(0,c='white',alpha=.35)
        a.set(title=panel+'  ·  FFN content only',xlabel='Action identity  ·  logits',ylabel='Lowercase  ·  logits')
        a.legend(fontsize=8,title='× mean   ◇ shared',title_fontsize=8)
        a=A[row,1]
        means=B[k+'-all']
        for j,target in enumerate(['Identity','Lowercase']):
            z=np.array([means['content'][j]]+[means[key]['proj'][j] for key in ['mean','first','odd_even']])
            z=np.r_[z,0]
            x=np.arange(5)+.36*(j-.5)
            a.bar(x,z,color=colors[j],width=.35,label=target)
            for ix,r in enumerate(['content','mean','first','odd_even']):
                for group in ['pending','wrong']:
                    b=B[k+'-'+group]
                    h=(b[r] if r=='content' else b[r]['proj'])[j]
                    a.plot(x[ix],h,'_',color='white',ms=8)
            a.vlines(x[-1],-means['matched_abs_max'][j],means['matched_abs_max'][j],color=colors[j],lw=4)
        a.set(xticks=range(5),xticklabels=['All','Mean','PC1','Layout','Random'],title='Mean effect   ·   two error types in white',ylabel='Oriented logit change')
        a.axhline(0,c='white',alpha=.4)
        a.legend(fontsize=8,loc='lower right')
        a=A[row,2]
        z=np.arange(4);keys=['mean','first','odd_even']
        for j,key in enumerate(keys):
            score=means[key]
            y=np.array([score['energy']]+score['residual'][:2]+[np.mean(score['cross_rms'][:2])])
            a.bar(z+(j-1)*.26,y,width=.25,color=[colors[0],colors[2],colors[3]][j],label=['Mean','PC1','Layout'][j])
        a.set(title='What a single coordinate misses',xticks=z,xticklabels=['Energy\nretained','Identity\nrel. RMS','Case\nrel. RMS','Interaction\nRMS logits'])
        a.axhline(1,alpha=.32,c='white',lw=1);a.legend(loc='upper left',fontsize=8)
        a.set_ylim(0,1.4)
    f.suptitle('Last feed-forward branch   /   opposite-app projections · 12 layouts · both directions · fixed recipient input to final write',fontsize=15)
    f.text(.5,-.018,'Mean and PC1 use clean vs error in the other app. Layout compares odd and even IDs. Random bars bound 32 matched rotations. All results are offline replays.',ha='center',fontsize=10)
    publish('ffn-content',f,dict(summary=B,rows=d,coords=COORDS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
