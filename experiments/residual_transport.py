"""Replay effect of each already exchanged head output at the measured final streams."""
from .status_use import *
from .attention_gate import project
from .residual_axis import final_effect
from .signed_gate import Wout
from .features import get
from .writers import rot

MESSAGES=['Direct','Final rounding','Re-round each step','Fixed mixer','Coded columns','Before input coding','Actual']
def fast_read(h):
    v=h.reshape(-1,8192).astype('f4')
    return final(W(),v)[0].astype('f8')@rows().T
def with_frozen_updates(H,D):
    # Alternative sensitivity case. Round at each observed increment. Its D=0 baseline closes exactly.
    h=H[0].astype('f4')+D
    for dy in np.diff(H,axis=0):
        h=roundbf(h+dy)
    return h
@lru_cache(6)
def original_site(i,c,b):
    a,x,d=load('features',f'{i}-{c}')
    z,t,p=load('deskprobe',f'{i}-{c}')
    assert a['request']==z['request'] and np.array_equal(x,t)
    h=2*b+1
    H=np.stack([d[25,k].reshape(4,2048) for k in range(81)])
    F=final_effect(H[-1,None])[0][0]
    Y=p[33,b//4].reshape(16,256)
    q,f,inj,u,projection,y=project(b,x[h-1],H[h-1],Y)
    assert np.array_equal(inj,gain(d,h).ravel())
    checks=[relative(y-H[h-1],H[h]-H[h-1]),relative(u,get(d,h)),relative(projection,d[26,h].ravel())]
    assert max(checks)<.02
    ref=rows()
    R=(ref*(inj@F))@Wout(b)
    assert np.array_equal(with_frozen_updates(H[h:],np.zeros_like(H[-1])),H[-1])
    return a,x,H,F,Y,f,inj,u,projection,y,checks,R
def run():
    result=[]
    records=read(WORK/'status-live.json')
    for t,ctrl in zip(read(WORK/'plans/headtest/plan.json'),records,strict=True):
        i=t['case'];c=t['condition'];s=1 if t['donor']=='clean' else -1
        b=4*t['params'][1]+3;h=2*b+1
        a,x,H,F,Y,f,inj,z0,p0,v0,checks,R=original_site(i,c,b)
        u,y,r=load('headtest',t['tag'])
        assert u['donor']==sha(tobf(r[33,b//4]))==t['sha']
        assert u['request']==a['request'] and np.array_equal(x[:h],y[:h])
        A=r[33,b//4].reshape(16,256)
        q,alt,k,z1,p1,v1=project(b,x[h-1],H[h-1],A)
        assert np.array_equal(f,alt) and np.array_equal(k,inj)
        dz=z1.astype('f8')-z0
        df=rot((A.astype('f8')-Y)*f).reshape(4096)
        columns=np.stack([(R*d).reshape(6,16,256).sum(-1) for d in [dz,df]])
        mask=sorted(set(range(16))-set(t['heads']))
        assert not columns[:,:,mask].any()
        # Check exact decomposition with projection and residual rounding.
        delta=v1-v0
        unrounded=inj[:,None]*(p1.astype('f8')-p0)
        final0=H[80].copy()
        early=final0+delta
        storage=with_frozen_updates(H[h:],delta)
        estimates=fast_read(np.stack([final0,early,roundbf(early),storage]))
        frozen=lambda d:((F*d).sum(0))@rows().T
        terms=np.stack([columns[0].sum(1),frozen(unrounded)-columns[0].sum(1),frozen(delta-unrounded)])
        assert np.allclose(terms.sum(0),frozen(delta),atol=1.e-8)
        observed=(y[-1].astype('f8')-x[-1])@rows().T
        vals=s*np.vstack([estimates[1:]-estimates[0],frozen(delta),columns.sum(2),observed])
        assert abs(vals[-1,4]-ctrl['effect'][8])<1.e-6
        if t['kind']=='self':assert not vals.any()
        result.append(dict(kind=t['kind'],layout=i,app=t['app'],direction=s,condition=t['pair'],checks=checks,
              changes=vals.tolist(),columns=(s*columns).tolist(),arithmetic=(s*terms).tolist()))
    (WORK/'direct-transport.json').write_text(json.dumps(result,allow_nan=False))
def report():
    R=read(WORK/'direct-transport.json')
    print('max original reconstruction errors',np.max([t['checks'] for t in R],0))
    for k in ['goal','chosen','all23','relation','all31']:
        for c in S[1:]:
            r=[t for t in R if t['kind']==k and t['condition']==c]
            change=np.stack([v['changes'] for v in r])
            a=change[:,:,4]
            e=a[:,-1]-a[:,0]
            print(k,c,'gap',a.mean(0).round(3),'id',change[:,[0,-1],0].mean(0).round(3),'unassigned +',sum(e>0),
               'corr %.3f'%np.corrcoef(a[:,0],a[:,-1])[0,1])
            if k=='all31':
                print('head terms',np.mean([t['columns'][0][4] for t in r],0).round(3))
                for tag,t in zip([v for v in R if v['kind']=='relation' and v['condition']==c],r):
                    assert tag['layout']==t['layout'] and tag['direction']==t['direction']
                    assert np.array_equal(np.array(t['columns'])[:,:,[5,6]],np.array(tag['columns'])[:,:,[5,6]])
def view():
    R=read(WORK/'direct-transport.json')
    f,A=plt.subplots(2,3,figsize=(15.6,8.8),layout='constrained')
    tags=['goal','chosen','both','random','all23','relation','all31']
    labs=['23 / 0,4','23 / 8,14','Joint','Random','All 23','31 / 5,6','All 31']
    for j,c in enumerate(S[1:]):
        def select(tag):return [t for t in R if t['condition']==c and t['kind']==tag]
        z=np.array([[t['changes'] for t in select(k)] for k in tags])
        y=np.arange(len(tags));a=A[j,0]
        for i,ix in enumerate([0,-1]):
            a.barh(y+.34*(i-.5),z[:,:,ix,4].mean(1),height=.32,color=C[i],label=['Direct only','Live response'][i])
        a.axvline(0,c='white',alpha=.34)
        a.set(yticks=y,yticklabels=labs,title=['Pending','Wrong saved'][j]+'  ·  measured gap versus direct estimate',xlabel='Change in done − click  ·  logits',ylim=(6.5,-.5),xlim=(-.32,.76))
        a.legend(loc='upper right',fontsize=8)
        a=A[j,1];k=select('all31')
        y=np.arange(16)
        for i in range(2):
            d=np.stack([t['columns'][i][4] for t in k])
            if i==0:
                a.bar(y,d.mean(0),color=[C[0] if b in [5,6] else C[2] if b==1 else C[4] for b in y])
            else:
                a.scatter(y,d.mean(0),marker='_',color='white',s=32,zorder=4)
        a.axhline(0,c='white',alpha=.45)
        a.set(xticks=y,title='B31  ·  direct signed column terms',xlabel='Head   ·   white marks pre-coding estimate',ylabel='Logits at fixed mixer',ylim=(-.135,.107))
        a=A[j,2]
        for i,tag in enumerate(['relation','all31']):
            x=np.stack([t['changes'] for t in select(tag)])
            v=x[:,:3,4];q=x[:,-1,4]
            a.hlines(q,v.min(1),v.max(1),color=C[i],lw=.8)
            a.scatter(v[:,0],q,s=17,alpha=.73,color=C[i],label=['31 / 5,6','All 31'][i])
        a.axhline(0,c='white',alpha=.37);a.axvline(0,c='white',alpha=.37)
        a.set(title='Each orientation  ·  12 layouts',xlabel='Frozen later updates  ·  logits',ylabel='Live response  ·  logits')
        a.legend(loc='lower right',fontsize=8)
    f.suptitle('An early write cannot predict its full downstream effect   /    changing selected heads at the last token',fontsize=15)
    f.text(.5,-.014,'Direct estimates transport the changed residual into the original final streams. Horizontal spans on the right include two alternative rounding choices. No patched policies are scored.',ha='center',fontsize=9.6)
    publish('direct-transport',f,dict(measures=MESSAGES,coords=COORDS,raw=R))
if __name__=='__main__':
    for operation in sys.argv[1:]:globals()[operation]()
