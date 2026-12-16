"""Observed transfer from a terminal position into the measured attention output, at fixed Q,K."""
from .value_split import frame,unit
from .value_origin import *
from .signed_attention import unpack
from .attention import weights
from .recurrent import relative
from functools import lru_cache
NAMES=['Assistant common','Assistant difference','Assistant remainder','Last common','Last difference','Last remainder',
       'Other values','Attention change','Reconstruction residual','Measured']
def operands(d,b):
    q,k,v,y=unpack(d,b//4)
    p=weights(q,k.transpose(1,0,2))[8:]
    v=v[1];z=y[8:];assert relative(p@v,z)<.01
    return p,v,z
def keyrows(D):
    for i,r in enumerate(D):
        yield i,load(*r['location'])[2]
def basis(D,Y):
    z=[]
    for i,d in keyrows(D):z.append(np.stack([d[33,b//4].reshape(16,256)[8:] for b in (27,39)]))
    z=np.stack(z).astype('f8')
    return np.stack([np.stack([np.mean([z[i]-z[j] for i,j,p,t,l,g in Y if p==q and t==k],0) for k in (0,1)]) for q in PANELS[:2]])
def parts(u,w,R,L,check=False):
    p,v,y=u;r,t,z=w
    mean=(p+r)*.5
    dv=v-t
    out=[];suffix=0
    for k in [-4,-1]:
        c,d=R[:,k]
        V=dv[k]
        a=c*(c@V);b=d*(d@V)
        m=mean[:,k]
        for coef in [a,b,V-a-b]:out.append(m*(L@coef))
        if check:
            before=p@v;after=r@t
            for coef,target in zip((a,b),out[-3:-1]):
                u0=v.copy();u0[k]-=coef
                u1=t.copy();u1[k]+=coef
                recovered=(before-p@u0+r@u1-after)*.5
                assert np.allclose((recovered*L).sum(1),target,atol=5.e-12)
        suffix=suffix+m[:,None]*V
    calc=lambda x:np.einsum('hd,hd->h',x,L)
    total=calc(y-z)
    out.append(calc(mean@dv-suffix))
    out.append(calc((p-r)@((v+t)*.5)))
    out.extend([total-np.sum(out,axis=0),total])
    G=np.stack(out,1)
    assert np.allclose(G[:,:-1].sum(-1),total)
    for k,j in enumerate([-4,-1]):
        assert np.allclose(G[:,3*k:3*k+3].sum(1),mean[:,j]*(L@dv[j]))
    return G
def compute():
    D,X,Y,B,L=references()
    base=basis(D,Y)
    Z=base.mean(1);different=base[:,0]-base[:,1]
    raw=np.load(WORK/'shared-value.npz')
    F=np.stack([np.stack([frame(t)[3],frame(t)[2]]) for t in B])
    @lru_cache(16)
    def obs(i):
        a,x,d=load(*D[i]['location'])
        assert a['request']==D[i]['request']
        return d[2,-1],{b:operands(d,b) for b in (27,39)}
    cases=[]
    for i,j,p,t,l,g in Y:
        if t not in (0,1):continue
        m,z=obs(i);n,w=obs(j)
        assert np.array_equal(m,n)
        app=D[i]['app'].title()
        refs=[1-PANELS.index(app)] if app in PANELS[:2] else [0,1]
        for r,b in enumerate([27,39]):
            u,v=z[b],w[b];probs=(u[0]+v[0])*.5
            M=np.stack([parts(u,v,F[f,:,b//4],unit(Z[f,r])) for f in refs])
            N=np.stack([parts(u,v,F[f,:,b//4],unit(different[f,r]),check=f==refs[0]) for f in refs])
            record=dict(differential=(N*(1-2*t)).tolist(),i=i,j=j,panel=p,ref=refs,layout=l,goal=g,contrast=t,b=b,n=m.size,p=probs[:,-8:].tolist(),
                     norms=norm(Z[refs,r],axis=-1).tolist(),projection=M.tolist())
            if b==39:
                ideal=np.stack([parts(u,v,F[f,:,b//4],L) for f in refs])
                record['weighted']=ideal.tolist()
                gate=raw['fixed'];lens=raw['L'][:,4,:]
                output=np.stack([raw['full'][k,:,4]+((gate-raw['gate'][k])*lens*y[2]).sum(1) for k,y in [(i,u),(j,v)]])
                assert np.allclose(ideal[:,:,9],output[0]-output[1])
                assert np.allclose(ideal[:,:,9],((u[2]-v[2])*L).sum(-1))
            cases.append(record)
    assert len(cases)==2*(96+24+12+48)
    (WORK/'value-receivers.json').write_text(json.dumps(cases,allow_nan=False))
def summary(panels,b,key,t=None):
    r=[v for v in read(WORK/'value-receivers.json') if v['panel'] in panels and v['b']==b and (t is None or t==v['contrast'])]
    m=np.array([v['p'] for v in r])
    G=np.stack([np.mean(v[key],axis=0) for v in r])
    return m,G,np.mean([1/v['n'] for v in r])
def report():
    for b in [27,39]:
        for a in [PANELS[:2],PANELS[2:4]]:
            p,v,average=summary(a,b,'projection')
            print(b,a,'uniform',round(average,6))
            H=v.mean(0)
            for i,h in enumerate(H):
                print(i+8,'mass',np.round(p[:,i,[-4,-1]].mean(0),4),'terms',h.round(4))
            for key in ['projection','differential']:
                for t in (0,1,None):
                    _,G,_=summary(a,b,key,t)
                    print('uptake',b,a[0],key,t, G.mean((0,1)).round(5))
            if b==39:
                for t in [0,1]:
                    p,Y,_=summary(a,b,'weighted',t)
                    print(t,'weighted 8',Y[:,0].mean(0).round(4))
                    print(t,'weighted 15',Y[:,7].mean(0).round(4))
def recap():
    R=read(WORK/'value-receivers.json')
    for b in [27,39]:
        for lab in [PANELS[:2],PANELS[2:4]]:
            for key,j in [('projection',0),('differential',1)]:
                V=[v for v in R if v['panel'] in lab and v['b']==b]
                idx=sorted({v['layout'] for v in V})
                Y=np.stack([np.mean([r[key] for r in V if r['layout']==i],(0,1)) for i in idx])
                G=Y.mean(1)
                u=G[:,j];y=G[:,-1]
                ref=Y.mean(0)
                print(lab[0],b,key,'layout n',len(G),'assist mean %.6f positive %d'%(u.mean(),sum(u>0)),
                      'assist+last %.6f'%(u+G[:,j+3]).mean(),'med total %.5f'%np.median(y),'total positive',sum(y>0),
                      'attention > assist',sum(G[:,7]>u),'range per head',(ref[:,j].min(),ref[:,j].max()))
    for p in (PANELS[:2],PANELS[2:4]):
        for t in [0,1]:
            _,v,_=summary(p,39,'weighted',t)
            print('weighted',p,t,v[:,0].mean(0).round(4))
def draw():
    f,ax=plt.subplots(2,3,figsize=(16.3,8.85),layout='constrained',width_ratios=[1.09,1.15,1])
    x=np.arange(8);lab=[str(i) for i in range(8,16)]
    for j,group in enumerate((PANELS[:2],PANELS[2:4])):
        tag=['Original','New'][j]
        p,u,ref=summary(group,27,'projection')
        a=ax[j,0];H=p.mean(0)
        im=a.imshow(H*100,cmap='magma',vmin=0,vmax=20,aspect='auto')
        for (h,k),n in np.ndenumerate(H):a.text(k,h,f'{100*n:.1f}',ha='center',va='center',fontsize=8,color='white' if n<.119 else '#11202c')
        a.set(xticks=x,xticklabels=['Img','End','LF','Start','Asst','LF','Open','Last'],yticks=x,yticklabels=lab,
              title=tag+'   /   B27 suffix attention   ·   %',ylabel='Head',xlabel=f'Equal mass across all positions ≈ {100*ref:.3f}%')
        a=ax[j,1]
        for k,(key,q) in enumerate([('projection',0),('differential',1)]):
            _,z,_=summary(group,27,key)
            H=z.mean(0)
            for l,idx in enumerate([q,7,9]):
                a.barh(x+.13*(3*k+l-2.5),H[:,idx],height=.125,color=C[l],alpha=[1,.5][k],
                       label=['Assistant','Attention','Measured'][l]+['  common','  error'][k])
        a.axvline(0,color='white',lw=.5)
        a.set(yticks=x,yticklabels=lab,ylim=(7.55,-.55),xlabel='Cross-application projection',title='B27   /   two output directions',ylabel='Head')
        a.legend(fontsize=7,loc='lower right',ncols=1)
        a=ax[j,2]
        X=np.arange(5)
        for k in [0,1]:
            _,z,_=summary(group,39,'weighted',k)
            v=z[:,0].mean(0)
            y=[v[0]+v[3],v[1]+v[4],v[2]+v[5]+v[6],v[7],v[9]]
            a.barh(X+.34*(k-.5),y,color=C[k],height=.33,label=['Status','Selection'][k])
        a.axvline(0,color='white',lw=.5)
        a.set(yticks=X,yticklabels=['Shared V','Differential V','Remaining V','Attention','Measured Y'],ylim=(4.5,-.5),
              title='39 / 8   /   frozen-gate gap',xlabel='Direct terms   ·   logits')
        a.legend(fontsize=8)
    f.suptitle('Which signals reach the reader?   /   changing measured values at fixed attention in each direction',fontsize=15)
    f.text(.5,-.014,'B27 uses directions in pre-gate output space. The assistant term takes only the indicated coordinate. B39 combines assistant and last coordinates. The measured total also includes rounding.',ha='center',fontsize=9.4)
    publish('value-receivers',f,dict(rows=read(WORK/'value-receivers.json'),items=NAMES,panels=PANELS,positions=SUFFIX))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
