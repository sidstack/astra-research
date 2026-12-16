"""Read a residual trace of the mark at an incorrect position? Factor key and query contributions."""
from .moving_mark import *
from .transcription import context,basis
from .attention_gate import observed,gates,BLOCKS
from .readtrace import head
from .recurrent import relative
from .attention import weights
from .digit_channel import Wout
from .command_figures import Patch
def factorial(X):
    # [query condition, key condition, indexed answer, head]
    assert X.shape[:3]==(4,4,4)
    F=X[np.arange(4),np.arange(4)]
    Q=X.mean(1);K=X.mean(0);R=F-Q-K+X.mean((0,1))
    return np.stack([shifts(x) for x in (F,Q,K,R)])
def run():
    groups=[t['group'] for t in read(WORK/'moving.json')]
    levels=[collect(g) for g in groups]
    data=[]
    for j in range(2):
        info,L,c=levels[j];g=info['group'];assert info['fixed'][-1]==1
        ref=[np.mean([vector(u[1][k]) for u in levels[2:]],0) for k in range(len(NAMES))]
        cases=sorted([r for r in cohort() if r['group']==g],key=lambda r:r['source'])
        H,x,A,order=context(g);look=[]
        for i,r in enumerate(cases):
            Y,t,d,h=observed(str(r['i']),r['folder'])
            assert np.array_equal(x[i],Y) and order[i]==r['label']
            im,M=masks(t,[[u-25,v-25,50,50] for u,v in info['coords'][-1]])
            look.append(t)
        assert np.max(M.sum(0))<=1+1.e-10
        choice=x[:,-1]@head()[order].T
        units=[]
        for l in range(10):
            b=4*l+3
            Q,K,V,Y=[np.stack(r) for r in zip(*[unpack(t,l) for t in look])]
            v=ref[2*l+1].reshape(2,256)
            v=v/np.linalg.norm(v)
            theta=K[:,:,im]-K[:,:,im].mean(0)
            K2=K.copy()
            K2[:,:,im]-=np.einsum('cthd,td->ch',theta,v)[:,None,:,None]*v[None,:,None,:]
            accum=[]
            for bank in [K,K2]:
                p=np.stack([[weights(q,k.transpose(1,0,2)) for k in bank] for q in Q])
                a=p[:,:,:,im]@M.T
                out=factorial(a.transpose(0,1,3,2))
                assert np.allclose(out[0],out[1:].sum(0),atol=1.e-10)
                accum.append(out)
            base=accum[0]
            assert np.allclose(base[0],shifts(c[-1])[:,16*l:16*(l+1)])
            item=dict(block=b,full=base.tolist(),erased=(base-accum[1]).tolist())
            if b in BLOCKS:
                hh=2*b
                _,F,I=map(np.stack,zip(*[gates(b,x[i,hh],H[i,hh]) for i in range(4)]))
                _,B=basis(b,A,I.mean(0),F.mean(0))
                P=np.stack([weights(q,k.transpose(1,0,2)) for q,k in zip(Q,K)])
                U=V[:,np.arange(16)//8]
                inside=np.einsum('cht,chtg,t->chg',P[:,:,im],U[:,:,im],M.sum(0))
                allp=np.einsum('cht,chtg->chg',P,U)
                assert relative(allp,Y)<.01
                item['total']=shifts(np.einsum('chg,jhg->cjh',allp,B)).tolist()
                item['inside']=shifts(np.einsum('chg,jhg->cjh',inside,B)).tolist()
            units.append(item)
        data.append(dict(group=g,units=units,choices=shifts(choice).tolist()))
    (WORK/'mark-use.json').write_text(json.dumps(data))
def summary():
    for t in read(WORK/'mark-use.json'):
        print(t['group'],'preference',np.round(t['choices'],3))
        for b,h in [(23,0),(23,4),(31,6),(35,5)]:
            v=t['units'][b//4]
            print(b,h,'copy mass decomposition',np.round(100*np.array(v['full'])[:,1,h],3),'red',round(v['erased'][0][1][h]*100,3),
                'total',np.round(np.array(v['total'])[:2,h],3),'local',np.round(np.array(v['inside'])[:2,h],3))
def figure():
    D=read(WORK/'mark-use.json')
    f,A=plt.subplots(2,3,figsize=(15.9,8.8),layout='constrained',width_ratios=[1.17,.96,1.12])
    selected=[(23,0),(23,4),(31,6),(35,5)]
    signals=np.array([np.stack([np.array(u['full'])[0,1] for u in r['units']])*100 for r in D])
    maxval=np.max(abs(signals))
    for j,r in enumerate(D):
        a,b,c=A[j]
        z=a.imshow(signals[j],aspect='auto',interpolation='nearest',cmap='RdBu_r',vmin=-maxval,vmax=maxval)
        a.set(yticks=range(10),yticklabels=range(3,40,4),xticks=range(0,16,2),xlabel='Head',ylabel='Block',title=f"Layout {j}   ·   unturned preference (pp)")
        f.colorbar(z,ax=a,shrink=.72)
        for layer,h in selected:a.add_patch(plt.Rectangle((h-.45,layer//4-.45),.90,.90,fill=False,color='#0d1924'))
        Y=[r['units'][l//4] for l,_ in selected];names=[f'{l}/{h}' for l,h in selected]
        terms=np.stack([np.array(v['full'])[:,1,h] for v,(l,h) in zip(Y,selected)])*100
        neg=np.zeros(4);pos=neg.copy()
        for m,label in enumerate(['Query','Keys','Interaction']):
            q=terms[:,m+1]
            b.bar(range(4),q,bottom=np.where(q>0,pos,neg),width=.6,color=palette[m],label=label)
            neg+=np.minimum(q,0);pos+=np.maximum(q,0)
        red=[100*v['erased'][0][1][h] for v,(l,h) in zip(Y,selected)]
        b.scatter(range(4),red,marker='D',color='white',s=24,label='Red coordinate',zorder=3)
        b.set(xticks=range(4),xticklabels=names,title='Mass contrast at initial position',ylabel='Percentage points',ylim=(-.55,1.9))
        b.axhline(0,c='white',alpha=.5);b.legend(ncol=2,fontsize=8)
        for t,l in enumerate(['Turned','Unturned']):
            q=[v['total'][t][h] for v,(u,h) in zip(Y,selected)]
            z=[v['inside'][t][h] for v,(u,h) in zip(Y,selected)]
            x=np.arange(4)+.36*(t-.5)
            c.bar(x,q,width=.36,label=l,color=palette[t])
            c.scatter(x,z,marker='_',s=76,c='white',label='Label boxes' if not t else None)
        c.set(xticks=range(4),xticklabels=names,title='Signed aggregate at held gains',ylabel='Digit-logit contrast')
        c.axhline(0,c='white',alpha=.45);c.legend(fontsize=8)
    f.suptitle('Covered quarter turns    /    attention at the original bearing in the finish panel, after removing fixed slot bias')
    publish('marker-receivers',f,dict(data=D,fields=['total','Q','K','interaction'],source=sha((WORK/'moving.json').read_bytes())))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
