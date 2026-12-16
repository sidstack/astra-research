"""Analyze the goal by choice interaction at a given displayed item."""
from .raster_path import *
from .comparator import SITES
from .recurrent import relative
from functools import lru_cache
from itertools import product
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-15)
def dot(a,b):return (a*b).sum(-1)
def remove(a,*dirs):
    for v in dirs:a=a-dot(a,v)[...,None]*v
    return a

def effects(z):
    assert z.shape[:3]==(2,2,2) # goal, choice and local button
    a=(z[0,0,0]+z[1,1,1])*.5
    b=(z[0,1,0]+z[1,0,1])*.5
    c=(z[1,0,0]+z[0,1,1])*.5
    d=(z[1,1,0]+z[0,0,1])*.5
    # a requested and selected, b requested but not selected, c selected only, d neither
    G=(a+b-c-d)*.5;S=(a+c-b-d)*.5;M=(a+d-b-c)*.5
    assert np.allclose(a-b,S+M,atol=1.e-6) and np.allclose(c-d,S-M,atol=1.e-6)
    return np.stack([G,S,M])
@lru_cache(None)
def original():
    m=old_meta()[0];raw=np.load(P/'binding/boxfeatures.npy',mmap_mode='r');out=[]
    for i,t in enumerate(m):
        z=raw[i].astype('f8').mean(2).take(t['targets'],axis=4)
        z=np.moveaxis(z,4,2)
        out.append(effects(z))
    return np.stack(out)
@lru_cache(None)
def novel():
    vec=[]
    for i in range(12):
        idx=ordered()[4*i:4*i+4]
        rows=[]
        for j in idx:
            d=archived()[j];a,x,u=load('newroles',f'{j}-0')
            assert a['version']==d['sha']
            c=d['geometry'][d['target']];target=d['goal'][d['target']]
            im,w=masks(u,[c[target],c[pixel_alts()[i]]])
            w=w/w.sum(-1,keepdims=True)
            M=np.stack([[w@quant(u[30+k,h][im].reshape(-1,2,256)).reshape(600,512) for h in range(10)] for k in range(2)])
            rows.append(M)
        u=(rows[0]+rows[1]-rows[2]-rows[3])*.5
        A=u[:,:,0];B=-u[:,:,1]
        vec.append(np.stack([np.zeros_like(A),(A+B)*.5,(A-B)*.5]))
    return np.stack(vec)

def basis(G,S,M):
    eS=unit(S)
    eG=unit(remove(G,eS))
    residual=remove(M,eS,eG)
    return np.stack([eS,eG,unit(residual)])
def check_ortho(b):
    gram=np.einsum('i...d,j...d->...ij',b,b)
    assert np.allclose(gram,np.eye(len(b)),atol=1.e-6)
def orientation(app,i,old):
    if old:
        x,y=[old_meta()[0][i]['rect'][j][:2] for j in old_meta()[0][i]['targets']]
    else:
        r=archived()[ordered()[4*i]];g=r['target'];b=r['geometry'][g]
        x,y=b[r['goal'][g]][:2],b[pixel_alts()[i]][:2]
    return 1 if x[::-1]<y[::-1] else -1
def measure():
    cohort=[(j,True) for j in needed()[2]]+[(j,False) for j in range(12)]
    checks=[];meta=[];rand=[]
    for i,old in cohort:
        _,keep=angles(i,old)
        learn=original()[keep].mean(0);raw=(original() if old else novel())[i]
        G,S,M=learn;g,s,m=raw
        b=basis(G,S,M)
        check_ortho(b)
        uS,uG,uM=b
        comps=dot(M,b)[...,None]*b
        assert np.allclose(comps.sum(0),M)
        sm=unit(M)
        app=old_meta()[0][i]['app'] if old else archived()[ordered()[4*i]]['app']
        # Spatial order swaps fix only the name that gets credit, not the pixels.
        order=orientation(app,i,old)
        record=dict(sel=dot(uS,s),match=dot(sm,m),res=dot(uM,m),parallel=dot(uS,m),
          goal_res=dot(uG,m),sel_on_match=dot(sm,s),local_target=dot(sm,s+m),local_alternative=dot(sm,m-s),
          align=dot(sm,uS),goal=dot(sm,uG),novel=dot(sm,uM),pseudo=order*dot(sm,s),pseudo_res=order*dot(uM,s),
          target=dot(uS,s+m),other=dot(uS,s-m),gain_only=dot(sm,uS)*dot(uS,m),specific=dot(sm,uM)*dot(uM,m),
          target_res=dot(uM,s+m),other_res=dot(uM,m-s))
        assert np.allclose(record['local_target']+record['local_alternative'],2*record['match'])
        assert np.allclose(record['gain_only']+record['specific']+dot(sm,uG)*dot(uG,m),record['match'])
        # A different random control for every layout. Norm and number of tested axes identical.
        rng=np.random.default_rng(76451+i+100*old)
        noise=unit(remove(rng.normal(size=(64,)+m.shape),*b))
        rand.append(dot(noise,m))
        meta.append(dict(case=i,old=old,app=app,order=order,keep=keep))
        checks.append(record)
    f=DIR/'local-match.npz'
    np.savez(f,**{k:np.stack([c[k] for c in checks]) for k in checks[0]},meta=json.dumps(meta),random=rand)
def report():
    r=np.load(DIR/'local-match.npz');meta=json.loads(str(r['meta']))
    for app in ['old','new']:
        y=np.array([q['old']==(app=='old') for q in meta])
        print(app)
        print('blocks',np.arange(3,40,4))
        for k in ['align','goal','novel','sel','match','res','parallel','specific','gain_only','pseudo_res','local_target','local_alternative']:
            val=r[k][y].mean(1)
            print(k,np.round(val.mean(0),2),'positive',(val>0).sum(0) if k in ['res','match','parallel'] else '')
def plot():
    path=DIR/'local-match.npz';r=np.load(path)
    meta=json.loads(str(r['meta']))
    items=['sel','match','res','parallel','goal_res']
    # Positions tested jointly in both K and V.
    tail=maxflip(np.moveaxis(np.stack([r[k][18:] for k in items]),1,-1))
    f,axs=plt.subplots(3,2,figsize=(15.4,11.8),layout='constrained')
    cells=[]
    B=np.arange(3,40,4)
    for j,g in enumerate([slice(0,18),slice(18,None)]):
        top=np.array([q['order'] for q in meta[g]])
        rr={k:r[k][g].mean(1) for k in r if k not in ['random','meta']}
        print('new',bool(j),'B23 selection, goal, independent',np.round([rr[k][:,5].mean() for k in ('gain_only','match','specific')],3))
        rnd=r['random'][g].mean(2).mean(0)
        p=axs[0,j];full=rr['match']
        vals=[rr['gain_only'],full-rr['gain_only']-rr['specific'],rr['specific']]
        for k,x in enumerate(vals):
            p.bar(B+(k-1)*1.04,x.mean(0),width=1,color=['#e3a86c','#bc9cfd','#72dac3'][k],label=['Along selection','Remaining goal','Independent'][k])
        p.scatter(B,full.mean(0),marker='D',s=19,zorder=5,color='white',label='Net')
        p.legend(ncols=2,fontsize=8)
        p.set(title=['Original apps    ·    18 cross-app folds','New apps    ·    12 layouts, fixed basis'][j],ylabel='Transferred match projection')
        p=axs[1,j]
        for k,typ in enumerate(['local_target','local_alternative','target_res','other_res']):
            p.plot(B,rr[typ].mean(0),c=['#87c0f7','#f8b461'][k%2],ls='--' if k<2 else '-',marker=None if k<2 else 'o',ms=4,
                label=['Requested, raw','Alternative, raw','Requested, independent','Alternative, independent'][k])
        p.set(title='Align each change toward the correct setting',ylabel='Projection per item')
        p.legend(fontsize=8,ncols=2)
        p=axs[2,j]
        for k,typ in enumerate(['sel','res','parallel']):
            s=rr[typ]
            p.plot(B,s.mean(0),marker='o',ms=4,label=['Selection','Independent match','Match on selection axis'][k],c=['#e5a96c','#74dbbf','#cb9cee'][k])
        p.fill_between(B,*np.percentile(rnd,[2.5,97.5],axis=0),alpha=.4,color='#8ea7c8',label='64 orthogonal controls')
        e=(rr['res']*top[:,None])
        if j:p.plot(B,e.mean(0),ls='--',label='Spatial pseudo-goal',color='#eb747c')
        p.set(ylabel='Contrast on each axis',xlabel='Attention block',title='Independent axis survives removing both simple effects')
        p.legend(fontsize=8,ncols=2)
        for a in axs[:,j]:a.axhline(0,c='white',lw=.6);a.set_xticks(B)
        cells.append(dict(group=meta[g],layers=B.tolist(),observed={k:v.tolist() for k,v in rr.items()},
              control=rnd.tolist(),spatial=e.tolist()))
    f.suptitle('Selection and match at the two changing controls    /    mean of key and value projections')
    publish('local-match',f,dict(cells=cells,tests=items,tail=tail.tolist(),source=sha(path.read_bytes())))
if __name__=='__main__':
    for n in sys.argv[1:]:globals()[n]()
