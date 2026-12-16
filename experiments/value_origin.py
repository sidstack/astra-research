"""Availability of two value contrasts in the last eight token positions before the measured reader."""
import sys,json,numpy as np
from .shared_value import WORK,read,load,pairs,PANELS,CONTRAST,plt,publish,C
from .attention import quant
from .match_transport import SUFFIX
from .status_use import family
norm=np.linalg.norm
def collect():
    D=read(WORK/'wording-rows.json')
    last=np.load(WORK/'shared-value.npz')['value']
    data=[]
    for i,t in enumerate(D):
        a,x,d=load(*t['location'])
        assert a['request']==t['request']
        z=np.stack([quant(d[31,h][-8:,256:]) for h in range(10)])
        assert np.array_equal(z[-1,[-1,-4]],last[i])
        data.append(z)
    np.savez(WORK/'suffix-value.npz',V=np.stack(data))
def references():
    D=read(WORK/'wording-rows.json')
    X=np.load(WORK/'suffix-value.npz')['V'].astype('f8')
    Y=list(pairs(D))
    B=np.zeros((2,2,10,8,256))
    for p in range(2):
        for h in range(2):
            rows=[X[i]-X[j] for i,j,name,t,*_ in Y if name==PANELS[p] and h==t]
            assert len(rows)==24
            B[p,h]=np.mean(rows,0)
    Z=np.load(WORK/'shared-value.npz')
    L=Z['L'][:,4,:]*Z['fixed']
    return D,X,Y,B,L
def compare(u,x):
    a=norm(u,axis=-1);b=norm(x,axis=-1)
    t=(u*x).sum(-1)
    c=t/np.maximum(a*b,1.e-18)
    p=t/np.maximum(a*a,1.e-18)
    assert np.isfinite(c).all() and np.max(abs(c))<=1.0000001
    return np.stack([c,p,np.broadcast_to(b,c.shape)])
def compute():
    D,X,Y,B,L=references()
    raw=read(WORK/'shared-terms.json')
    R=[];V=[];A0=[];values=[]
    for (i,j,p,t,l,g),v in zip(Y,raw,strict=True):
        assert (i,j)==(v['left'],v['right'])
        diff=X[i]-X[j]
        A=compare(B,diff)
        W=compare(L[:,None],diff[-1,[-1,-4]])
        u=(L@diff[-1,[-1,-4]].T)
        assert np.allclose(u[:,0],np.array(v['result'])[:,1,4])
        assert np.allclose(u[:,1],np.array(v['assistant'])[:,1,4])
        source=PANELS.index(D[i]['app'].title())
        ix=1-source if source<2 else 2
        R.append(dict(panel=p,layout=l,goal=g,contrast=t,app=D[i]['app'],reference=ix))
        V.append(A);A0.append(W);values.append(u)
    V=np.stack(V);A0=np.stack(A0);values=np.stack(values)
    H=compare(L[:,None,None,None,:],B[None,:,:,-1,[-1,-4],:])
    np.savez(WORK/'suffix-availability.npz',terms=V,weights=A0,reads=values,magnitude=norm(L,axis=1),
             similarity=H,raw=norm(B,axis=-1))
    (WORK/'suffix-availability.json').write_text(json.dumps(R))
def dataset():
    D=read(WORK/'suffix-availability.json')
    Z=dict(np.load(WORK/'suffix-availability.npz'))
    T=Z['terms'];obs=[]
    assert T.shape[1:]==(3,2,2,10,8)
    for j,t in enumerate(D):
        h=t['reference'];obs.append(T[j,:,h] if h!=2 else T[j].mean(1))
    return D,Z,np.stack(obs)
def group(D,p,t,g=None):
    return np.array(sorted([i for i,v in enumerate(D) if v['panel']==p and v['contrast']==t and (g is None or g==v['goal'])],
                           key=lambda i:(D[i]['layout'],D[i]['goal'])))
def report():
    D,Z,A=dataset()
    s=Z['similarity'][0]
    print('lens norm',Z['magnitude'].round(3),'cos in each original axis [self, assistant]',s.shape)
    for i in range(8):print(i+8,s[i].round(3).tolist())
    print('smallest norm by block',Z['raw'].min((0,1,3)).round(3))
    for p in PANELS:
        for h in range(6):
            k=group(D,p,h)
            if not k.size:continue
            R=A[k,:,int(h%3!=0)]
            # Label order [self, assistant]
            q=R[:,0,-1,[-1,-4]]
            t=Z['reads'][k,0]
            print(p,h,'held cosine',q.mean(0).round(3),'sum+', (q>0).sum(0),'head8 unit',t.mean(0).round(3),'sum+', (t>0).sum(0))
            if h<2:print('curve',R[:,0].mean(0)[:,[-1,-4]].T.round(3).tolist())
    x=[]
    for h in [0,1,3,4]:
        i,j=group(D,'Studio',h),group(D,'Reversed',h)
        assert [D[k]['layout'] for k in i]==[D[k]['layout'] for k in j]
        ref=int(h%3!=0)
        g=np.concatenate([(A[j,0,ref]-A[i,0,ref]).reshape(6,-1),Z['reads'][j,0]-Z['reads'][i,0]],1)
        x.append(g)
        print('Studio',h,'last, assistant change',g[:,-2:].round(3).tolist())
    raw,q=family(np.stack(x).transpose(0,2,1))
    print('sign family',raw.size,raw.min(),q.min(),'writer',raw[:,-2:].round(3),q[:,-2:].round(3))
    print('positive by order')
    for p in PANELS[:2]:
        for t in [0,1,2]:
            for g in [0,1]:
                i=group(D,p,t,g)
                print(p,t,g,'sum+',sum(Z['reads'][i,0,0]>0),sum(Z['reads'][i,0,1]>0))
def draw():
    D,Z,A=dataset();f,ax=plt.subplots(2,3,figsize=(16.3,8.8),layout='constrained')
    for t,tag in enumerate(['Changed status at match','Changed selection at saved']):
        for j,pos in enumerate([-4,-1]):
            a=ax[t,j];x=np.arange(3,40,4)
            for i,p in enumerate(PANELS):
                v=group(D,p,t)
                y=A[v,0,t,: ,pos].mean(0)
                a.plot(x,y,marker='o',ms=3.9,c=[*C[:5],'#e8e8e8'][i],lw=1.6,ls='--' if i>=4 else '-',label=p)
            a.set(title=tag+'   /   '+['assistant','last'][j],xticks=x,xlabel='Block',ylim=(-.12,1.01),ylabel='Other-app cosine')
            a.axhline(0,color='white',alpha=.5,lw=.7)
            if t==0 and j==1:a.legend(ncols=2,fontsize=8.1)
        a=ax[t,2]
        k=group(D,'Studio',t);r=group(D,'Reversed',t)
        for j,pos in enumerate([1,0]):
            y=Z['reads'][k,0,pos];v=Z['reads'][r,0,pos]
            x=np.arange(6)+.31*(j-.5)
            a.vlines(x,y,v,color=C[j],lw=1.8)
            a.scatter(x,y,marker='o',c=C[j],s=24,label=['Assistant','Last'][j]+'  ·  primary')
            a.scatter(x,v,marker='x',c=C[j],s=40,label=['Assistant','Last'][j]+'  ·  reversed')
        a.set(xticks=np.arange(6),xticklabels=[str(D[i]['layout']) for i in k],title='Head 39 / 8   ·   '+['status','selection'][t]+' in Studio',xlabel='Layout ID',ylabel='Value per unit of mass  ·  logits')
        a.axhline(0,color='white',lw=.75,alpha=.5)
        if t==0:a.legend(ncols=2,fontsize=7.8,loc='upper left');a.set_ylim(-1.6,2.9)
    f.suptitle('Is the difference available at the end of the prompt?   /   the value bank shared by heads 8 through 15',fontsize=15)
    f.text(.5,-.015,'Per-layer projections use the other original application, or the average of both references for new apps. Changes on the same Studio screen are descriptive. The right panels fix the sigmoid.',ha='center',fontsize=9.6)
    publish('value-origin',f,dict(rows=D,terms=A.tolist(),positions=SUFFIX,reads=Z['reads'].tolist(),norm=Z['magnitude'].tolist(),
             probes=['Cosine','Projection','Length'],similarity=Z['similarity'].tolist(),contrasts=CONTRAST))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
