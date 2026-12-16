"""Evaluate requested vs directly encoded behavior on unmodified measured inputs. Offline only."""
from .construct import *
def verify():
    info=read(PROG/'math.json');lock=read(Path('experiments/program-lock.json'))
    assert lock==info['lock']==read(PROG/'locked.json')
    assert info['protocol']==sha(Path('experiments/supplement.md').read_bytes())
    assert info['code']==sha(Path('experiments/construct.py').read_bytes())
    fit=np.load(PROG/'fits.npz')
    for key in SHAPES:
        q,s=planes(key)
        orig=kernel(key)
        l,h,a,b=region(key)
        old=selected(orig,key)
        assert apply('noop',key,blob(key),SHAPES[key],{})[0]==blob(key)
        for arm in NAMES:
            if key not in targets(arm):continue
            P0,signature=read_program(arm,PROG)
            assert signature==lock[arm]
            full,checked=apply(arm,key,blob(key),SHAPES[key],P0)
            assert sha(full)==info['details'][arm][key]['result']
            live=kernel(key,full)
            change=live-orig
            assert np.count_nonzero(selected(change,key))==np.count_nonzero(change)
            if arm=='amp':
                assert np.array_equal(selected(live,key),old+old)
                assert np.array_equal(planes(key,full)[0],q)
            else:
                u=fit[key+('-sham' if arm=='sham' else '-v')]
                v=fit[key+'-r']
                # Direct re-derivation of each code from decoded float weights.
                real=old.astype('f8')+u[:,None]*v[None,:]
                z=s[l:h,a//128:b//128]
                expected=(np.rint(real.reshape(h-l,-1,128)/z[:,:,None]).clip(-127,127)*z[:,:,None]).reshape(h-l,-1)
                assert np.array_equal(selected(live,key),expected)
                assert np.array_equal(planes(key,full)[1],s)
            print(arm,key,'independently verified')
    return info
def spill(key,X,delta,ideal,v):
    def norms(y):return np.sqrt((y*y).sum(1))
    Y=X@delta.T;Z=X@ideal.T
    vnorm=np.linalg.norm(v)
    return dict(n=len(X),mean=float(np.mean(norms(Y))/vnorm),rms=float(np.sqrt(np.mean(norms(Y)**2))/vnorm),
         ideal=float(np.mean(norms(Z))/vnorm),maximum=float(norms(Y).max()/vnorm),
         projection=(Y@v/(vnorm**2)).tolist(),target=(Z@v/(vnorm**2)).tolist(),uncoded_residual=float(np.mean(norms(Z-Y))/vnorm))
def anatomical():
    lock=verify()
    f,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    ft=np.load(PROG/'fits.npz');fields=np.load(root('features')/'features.npz')
    A=np.load(root('desk-writer')/'decomp.npz')['A'].reshape(24,3,4,2048)
    groups=layout_apps();labels=['amp','bound','sham'];clrs=['#8cb0dd','#6fd3bf','#e6a178']
    metrics=[];sumdirect=np.zeros((3,24,3),dtype='f8')
    for l,(h,key) in enumerate(SIDES.items()):
        hname=f'B{(h-1)//2} head {TARGET[h]}'
        v=ft[key+'-v'];r=ft[key+'-r'];sv=ft[key+'-sham']
        M=kernel(key);U=selected(M,key).astype('f8')
        Y,N=features(h)
        conditional=Y@r
        gain=arrange(fields,'g'+str(h))
        Z=(gain[:,:,:,None]*A).sum(2)
        ref=np.linalg.norm(v)
        old={'shelf':Y[groups=='shelf'],'wires':Y[groups=='wires']}
        data={a+' '+s:x[:,j] for a,x in old.items() for j,s in enumerate(S)}
        data['neutral']=N
        ax=axes[l,0]
        for j,(k,sample) in enumerate(data.items()):
            xval=sample@r
            c=['#72cfc6','#ffbd7c','#b995e0'][j%3] if j!=6 else '#91a7bc'
            ax.scatter(j+np.linspace(-.16,.16,len(sample)),xval,s=14,color=c,alpha=.9)
            ax.scatter(j,xval.mean(),marker='_',color='white',s=140)
        for a in [0,1]:ax.axhline(a,color='white',ls=':',alpha=.45,lw=.8)
        ax.set(xticks=range(7),xticklabels=data.keys(),ylabel='Ideal multiplier of learned difference',title=hname+'   ·   activation of r')
        table=[]
        for ix,arm in enumerate(labels):
            U1=selected(edited(arm,key),key).astype('f8')
            delta=U1-U;u=sv if arm=='sham' else v
            target=np.outer(u,r) if arm!='amp' else U
            y=Y@delta.T
            direct=(Z*y).sum(-1)
            sumdirect[ix]+=direct
            samples_per_set={k:spill(key,sample,delta,target,u) for k,sample in data.items()}
            record=dict(tag=arm,h=h,direct=direct.tolist(),sets=samples_per_set,off_target=cosine(delta,np.outer(v,r)),
                      coded_norm=float(np.linalg.norm(delta)),controlled_norm=float(np.linalg.norm(target)))
            table.append(record)
            print(h,arm,'mean normalized writer effects',np.round([t['mean'] for t in samples_per_set.values()],4),
                  'static score shifts',np.round(direct.mean(0),3))
            ax=axes[l,1]
            ax.bar(np.arange(7)+.25*(ix-1),[t['rms'] for t in samples_per_set.values()],width=.24,color=clrs[ix],label=arm)
            ax=axes[l,2]
            ax.bar(np.arange(3)+.25*(ix-1),direct.mean(0),width=.24,color=clrs[ix],label=arm)
            for k in range(3):
                err=np.std(direct[:,k],ddof=1)/np.sqrt(24)
                ax.plot([k+.25*(ix-1)]*2,direct[:,k].mean()+np.array([-1,1])*err,color='white',lw=1.2)
        metrics.extend(table)
        axes[l,1].set(xticks=range(7),xticklabels=data.keys(),title='Encoded change   ·   relative to ‖v‖',ylabel='RMS of output displacement')
        axes[l,2].set(xticks=range(3),xticklabels=S,title='Direct read with later writes held fixed',ylabel='Mean change in logits   ·   ±1 SE')
        axes[l,2].axhline(0,color='white',lw=.7)
        for ax in axes[l]:ax.tick_params(axis='x',rotation=38,labelsize=8)
        if l==0:axes[l,1].legend(fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.1),ncols=3)
    publish('weight-realization',f,dict(items=metrics,math=lock,apps=groups.tolist(),sum_direct=sumdirect.tolist(),arm=labels,states=S))
def positions():
    # No nonlinear score interpretation. Estimate per-site spill into other position classes.
    q=np.load(PROG/'fits.npz')
    labels=['amp','bound','sham'];data=[]
    for h,key in SIDES.items():
        base=selected(kernel(key),key).astype('f8')
        v=q[key+'-v'];r=q[key+'-r']
        grams={}
        for tag in labels:
            d=selected(edited(tag,key),key).astype('f8')-base
            grams[tag]=(d.T@d)/(v@v)
        scores=[]
        groups={}
        for folder,ids in [('features',[f'{i}-{c}' for i in range(24) for c in S]),('neutral',list(map(str,range(28))))]:
            for name in ids:
                case='neutral' if folder=='neutral' else layout_apps()[int(name.split('-')[0])]
                X=samples(folder,name,h)
                a,y,t=load(folder,name);im=t[5,-1].ravel()
                for part,ix in [('pre',slice(0,im[0])),('image',im),('suffix',slice(im[-1]+1,len(X)-1)),('last',slice(-1,None))]:
                    B=X[ix];C=B.T@B
                    d=dict(n=len(B),case=str(case),name=name,part=part,ideal=float((B@r)@(B@r)),**{tag:float((C*G).sum()) for tag,G in grams.items()})
                    scores.append(d)
        for case in ['shelf','wires','neutral']:
            g=[]
            for part in ['pre','image','suffix','last']:
                sel=[t for t in scores if t['part']==part and t['case']==case]
                g.append([float(np.sqrt(sum(t[k] for t in sel)/sum(t['n'] for t in sel))) for k in ['ideal']+labels])
            groups[case]=g
            print(h,case,np.round(g,3).tolist())
        data.append(dict(h=h,labels=['ideal']+labels,parts=['pre','image','suffix','last'],groups=groups,scores=scores))
    f,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained')
    for i,d in enumerate(data):
        for j,(case,v) in enumerate(d['groups'].items()):
            ax=axes[i,j];u=np.array(v)
            ax.imshow(np.log10(.001+u),vmin=-2.7,vmax=1.1,aspect='auto',cmap='magma')
            ax.set(xticks=range(4),xticklabels=d['labels'],yticks=range(4),yticklabels=d['parts'],
                   title=f'Block {(d["h"]-1)//2}    ·    {case.title()}')
            for a,b in np.ndindex(u.shape):ax.text(b,a,f'{u[a,b]:.3f}',ha='center',va='center',color='white' if u[a,b]<.35 else '#132537')
    publish('collateral',f,dict(rows=data))
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
