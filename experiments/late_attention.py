"""Conditional write under the *measured* downstream queries of prior reciprocal exchanges."""
import json, sys
from functools import lru_cache
import numpy as np
from .residual_transport import original_site,COORDS,WORK,read,C,load,S,KINDS
from .signed_attention import unpack
from .command_route import mass,split,phi,POS
from .attention_gate import gates
from .recurrent import codes,relative,get,rot,roundbf
from tools.studio import plt,publish

TERMS=['Cue choice','Cue mass','Other positions','Gate','Activation coding']
VARIANTS=['Fixed receiver','No self','Fixed donor self']
@lru_cache(4)
def bank(i,c):
    a,x,d=load('deskprobe',f'{i}-{c}')
    assert d[2,-1].ravel()[POS].tolist()==[4066,2725]
    return {b:unpack(d,b//4) for b in [35,39]}
def projected(q,k,v,f):
    p=mass(q,k)
    y=np.einsum('ht,htd->hd',p,v)
    z=codes(roundbf(roundbf(y)*f).reshape(32,128))
    return p,y,z
def delta(R,z1,z0):
    return ((z1.astype('f8')-z0)*R).reshape(6,16,256).sum(2).T
def record(p,late=False):
    i=p['case'];c=p['condition'];j=p['donor']
    sg=1 if j=='clean' else -1
    name='late-evidence' if late else 'headtest'
    u,Y,d=load(name,p['tag'])
    assert p['sha']==u['donor']
    row=dict(layout=i,arm=p['kind'],condition=(j if c=='clean' else c),sign=sg,app=p['app'])
    for b in ([39] if late else [35,39]):
        a,x,H,F,T,f,inj,z0,p0,v0,ch,R=original_site(i,c,b)
        assert a['request']==u['request']
        q0,k,v,y=bank(i,c)[b]
        t,K,V,_=bank(i,j)[b]
        assert np.array_equal(y,T)
        if late:
            assert np.array_equal(Y[78],original_site(i,j,b)[1][78])
            q1=t
        else:q1=d[32,b//4].reshape(16,256).astype('f8')
        q,f1,_=gates(b,Y[2*b],H[2*b])
        validate=[relative(q[:,64:],q1[:,64:])]
        lens=rot(R.reshape(6,16,256))
        changes=[]
        for variant in range(3):
            if not variant:k0,vb=k,v
            elif variant==1:k0,vb=k[:,:-1],v[:,:-1]
            else:k0,vb=[np.concatenate([r[:,:-1],s[:,-1:]],axis=1) for r,s in ((k,K),(v,V))]
            va=vb[np.arange(16)//8]
            m0,y0,w0=projected(q0,k0,va,f)
            m1,y1,w1=projected(q1,k0,va,f1)
            code=sg*delta(R,w1,w0)
            changes.append(code)
            if not variant:
                validate.extend([relative(y0,T),relative(w0,z0)])
                ideal=sg*split(m0,m1,va,lens*f,lens*f1)[0]
                parts=np.concatenate([ideal,(code-ideal.sum(0))[None]])
                assert np.allclose(parts.sum(0),code,atol=1e-9)
                ratio=sg*phi(q1-q0,k)
        if p['kind']=='self':
            assert not parts.any() and not np.array(changes).any() and not ratio.any()
        z=dict(ratio=ratio.tolist(),changes=np.stack(changes).tolist(),parts=parts.tolist(),checks=validate)
        if late:
            z['actual']= (sg*delta(R,get(d,79),z0)).tolist()
        row[str(b)]=z
    return row

def collect():
    H=read(WORK/'plans/headtest/plan.json')
    T=[r for r in read(WORK/'plans/late-evidence/plan.json') if r['kind']=='cut78']
    assert (len(H),len(T))==(384,48)
    records=[]
    for r in H+T:
        records.append(record(r,r['kind']=='cut78'))
        if len(records)%48==0:print(len(records),flush=True)
    assert all(np.allclose(t['39']['ratio'][3],u['effect'][5]) for t,u in zip(records,read(WORK/'status-live.json')))
    (WORK/'late-attention.json').write_text(json.dumps(records,allow_nan=False))
def summary():
    Z=read(WORK/'late-attention.json')
    for b in ['35','39']:
        a=[r[b]['checks'] for r in Z if b in r]
        print('checks',b,np.max(a,0))
        assert np.max(a)<.02
    ref=[t['39'] for t in Z if t['arm']=='cut78']
    actual=np.stack([r['actual'] for r in ref])
    u=np.stack([r['changes'] for r in ref])
    for h in [3,'all']:
        t=actual[:,3] if h==3 else actual.sum(1)
        y=u[:,:,3] if h==3 else u.sum(2)
        print(h,'observed',t[:,[0,4]].mean(0).round(4),'est',y[:,:,[0,4]].mean(0).round(4).T,'rms',
              np.sqrt(np.mean((y[:,:,4]-t[:,None,4])**2,0)).round(4),'abs err',np.mean(abs(y[:,:,4]-t[:,None,4]),0).round(4))
    for c in S[1:]:
        for k in KINDS[1:]:
            z=[t for t in Z if t['arm']==k and t['condition']==c]
            assert len(z)==24
            for b in ['35','39']:
                v=np.stack([r[b]['changes'] for r in z])[:,:,:,4]
                p=np.stack([r[b]['parts'] for r in z])[:,:,3,4]
                print(c,k,b,'ratio %.4f'%np.mean([r[b]['ratio'][3] for r in z]),'h3',v[:,:,3].mean(0).round(4),
                    'all',v.sum(2).mean(0).round(4),'terms',p.mean(0).round(4))
                if k in ['relation','all31'] and c=='wrong':
                    print('heads',v[:,0].mean(0).round(4))
                    assert all(z[i]['layout']==z[i+1]['layout'] for i in range(0,24,2))
                    print('orientation',v[:,0,3].reshape(12,2).mean(0).round(4),'positive',sum(v[:,0,3].reshape(12,2).mean(1)>0))
def draw():
    Z=read(WORK/'late-attention.json')
    f,ax=plt.subplots(2,3,layout='constrained',figsize=(15.9,8.6),width_ratios=[1.3,1,1])
    labels=['23 / 0,4','23 / 8,14','Joint','Random','All 23','31 / 5,6','All 31']
    def group(k,b,c):return [r[b] for r in Z if r['arm']==k and r['condition']==c]
    for j,b in enumerate(['35','39']):
        a=ax[j,0]
        trials=[group(k,b,'wrong') for k in KINDS[1:]]
        grid=np.array([[r['changes'][0] for r in z] for z in trials]).mean(1)[:,:,4]
        im=a.imshow(grid,cmap='coolwarm',vmin=-.052,vmax=.052,aspect='auto')
        a.set(yticks=range(len(labels)),yticklabels=labels,xticks=np.arange(16),
            xlabel='Head   ·   wrong saved',title=f'B{b}   /   conditional direct contribution')
        f.colorbar(im,ax=a,location='bottom',shrink=.85,pad=.08,aspect=35,label='Change in done − click   ·   logits')
        a=ax[j,1]
        for ix,m in enumerate([-2,-1]):
            for s,condition in enumerate(['wrong','pending']):
                y=np.array([r['parts'] for r in group(KINDS[m],b,condition)])[:,:,3,4].mean(0)
                a.bar(np.arange(5)+.2*(ix+2*s-1.5),y,color=C[ix],width=.193,alpha=1-.58*s,
                    label=labels[m]+'   '+condition)
        a.axhline(0,c='white',alpha=.65,lw=.8)
        a.set(title=f'B{b} / 3   ·   conditional gap',ylabel='Logits',xticks=range(5),xticklabels=['Choice','Mass','Other','Gate','Coding'])
        if not j:a.legend(loc='lower left',ncols=2,fontsize=7.5);a.set_ylim(-.012,.006)
        a=ax[j,2]
        v=group('cut78','39','wrong')+group('cut78','39','pending')
        def choose(z):return z[...,3,4] if not j else z[...,4].sum(-1)
        x=choose(np.stack([r['actual'] for r in v]))
        t=choose(np.stack([r['changes'] for r in v]))
        a.vlines(x,t.min(1),t.max(1),lw=.8,color='white',alpha=.4)
        a.scatter(x,t[:,0],color=C[j],alpha=.76,s=21)
        lo=min(a.get_ylim()[0],a.get_xlim()[0]);hi=max(a.get_ylim()[1],a.get_xlim()[1])
        a.plot([lo,hi],[lo,hi],'--',color='white',alpha=.7)
        a.set(xlim=(lo,hi),ylim=(lo,hi),title='h78 check   /   '+['39 / 3','all at 39'][j],xlabel='Observed coded write  ·  logits',ylabel='Held K,V   ·   logits')
    f.suptitle('After an earlier intervention   /   observed queries, recomputed sigmoid and the original key and value bank',fontsize=15)
    f.text(.50,-.018,'The 39 / 3 estimate survives calibration. The whole-block estimate misses a substantial effect. Lines span three choices for the last position. Fixed injection and final mixer.',ha='center',fontsize=9.6)
    publish('late-attention',f,dict(cases=Z,measures=COORDS,terms=TERMS,banks=VARIANTS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
