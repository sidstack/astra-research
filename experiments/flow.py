"""Forward representational geometry measured on balanced development quartets."""
from .readtrace import *
from tools.studio import publish,plt,Image
def group_data(folder):
    paths=sorted((WORK/'trace'/folder).glob('*/answer.json'),key=lambda p:int(p.parent.name))
    ds=read(paths[0])['ref'][0]
    data,version,refs=manifest(ds);index={r['sha']:r for r in refs}
    assert len(paths)==len(index)
    rows=[];ids=set();files={}
    for path in paths:
        i=int(path.parent.name)
        ans,x,d=load(folder,i)
        assert ans['ref'][0]==ds and ans['version']==version
        r=index[ans['ref'][1]]
        ids.add(r['sha']);files[r['sha']]=i
        rows.append(dict(**r,i=i,x=x,pred=ans['pred'],mm=d[5,-1].size,ids=sha(d[2,-1].tobytes()),request=ans['request']))
    assert len(ids)==len(index)
    rows.sort(key=lambda x:(x['group'],x['answer']))
    groups=[rows[j:j+4] for j in range(0,len(rows),4)]
    for g in groups:
        assert [r['answer'] for r in g]==list(range(4))
        assert len({r['ids'] for r in g})==len({r['question'] for r in g})==len({r['group'] for r in g})==1
    return groups
def geometry(folder):
    groups=group_data(folder)
    X=np.stack([[r['x'] for r in g] for g in groups])
    pred=np.array([[r['pred'] for r in g] for g in groups])
    lens=X@head().T
    winners=lens.argmax(-1)
    parity=pred==winners[:,:,-1]
    own=np.einsum('gili->gil',lens)
    others=np.where(np.eye(4,dtype=bool)[None,:,None,:],-np.inf,lens).max(-1)
    margin=own-others
    centered=X-X.mean(1,keepdims=True)
    rms=lambda a:np.sqrt(np.mean(a*a,axis=-1))
    variation=(rms(centered)/np.maximum(rms(X),1e-12)).mean(1)
    energy=rms(centered).mean(1)
    c=lens-lens.mean(-1,keepdims=True)
    gap=np.einsum('gili->gil',c-c.mean(1,keepdims=True))
    correct=winners==np.arange(4)[None,:,None]
    signatures=[dict(group=g[0]['group'],family=g[0]['family'],items=[{k:r[k] for k in ('i','sha','ids','request','pred','mm')} for r in g]) for g in groups]
    m=dict(config=read(WORK/'relay'/folder/'config.json'),groups=signatures,parity=int(parity.sum()),n=int(parity.size),
           margin=margin.tolist(),centered_diagonal=gap.tolist(),delta_fraction=variation.tolist(),residual_rms=energy.tolist(),lens=lens.tolist(),
           lens_fraction=correct.mean((0,1)).tolist(),predictions=pred.tolist())
    fig,ax=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    xx=np.arange(lens.shape[2])*.5
    for j,(v,title) in enumerate([(variation,'Stimulus variation / RMS at last prompt position'),(gap.mean(1),'Target logit after removing within-quartet label preference')]):
        a=ax[0,j];z=np.log10(v.clip(1.e-6)) if j==0 else v
        mx=np.quantile(abs(z),.97)
        kw=dict(vmin=-mx,vmax=mx,cmap='RdBu_r') if j else dict(vmin=-5,vmax=0,cmap='magma')
        pic=a.imshow(z,aspect='auto',interpolation='nearest',extent=(-.25,xx[-1]+.25,len(groups)-.5,-.5),**kw)
        fig.colorbar(pic,ax=a,label='log10' if j==0 else 'logit')
        a.set(title=title,xlabel='Block   ·   attention then FFN',yticks=np.arange(len(groups)),yticklabels=[g['group'] for g in signatures])
        a.tick_params(axis='y',labelsize=7)
    a=ax[1,0]
    for fam in sorted({g[0]['family'] for g in groups}):
        idx=[i for i,g in enumerate(groups) if g[0]['family']==fam]
        a.plot(xx,variation[idx].mean(0).clip(1e-7),label=fam,lw=1.45)
    a.set(yscale='log',title='Same token sequence, different image',xlabel='Block',ylabel='Relative RMS variation')
    a.legend(ncols=2,fontsize=8)
    a=ax[1,1]
    a.plot(xx,correct.mean((0,1)),label='Correct label',color='#6fe4ba')
    a.plot(xx,(winners==pred[:,:,None]).mean((0,1)),label='Final choice',color='#efa962')
    a.axhline(.25,color='white',ls=':',lw=1)
    a.set(title=f'Four-token lens   ·   final agreement {parity.sum()} / {parity.size}',ylim=(0,1.04),xlabel='Block   ·   intermediate reads are proxies',ylabel='Fraction')
    a.legend()
    publish('flow-'+folder,fig,m)
    print('X',X.shape,'parity',int(parity.sum()),'mean accuracy',correct.mean((0,1))[::8],'relative change',variation.mean(0)[::8])
if __name__=='__main__':geometry(sys.argv[1])
