"""Read the SAME contextual V using each of its eight actual receivers, on all available dev rows."""
import json,sys
import numpy as np
from .action_copy import origins,projection,gates,basis,softmax,relative
from .signed_attention import unpack
from .ffn_content import load,read,WORK,COORDS
from .status_use import C
from tools.studio import plt,publish
NAMES=['Half gate','Fixed gate','Actual unit','Value','Gate','Mass','Self','Assistant','Others','Full head']
PANELS=['Shelf','Wires','Stamp','Studio','Reversed','Reminder']
CONTRAST=['Status','Selection','Goal','Status if wrong','Selection if pending','Goal if pending']
def lens(I,G):
    return np.einsum('mt,thd->hmd',basis()[2],projection(39,I,G))[8:]
def gather():
    D=read(WORK/'wording-rows.json')
    I,G,H=origins();L=lens(I[-1],G)
    Z=[];checks=[]
    for t in D:
        a,x,d=load(*t['location']);assert a['request']==t['request']
        assert d[2,-1][0,-8:].tolist()==[248054,248046,198,248045,74455,198,248068,248069]
        q,k,v,y=unpack(d,9)
        pos=np.array([-1,-4])
        q0,F,inj=gates(39,x[78],H[0,'clean'][2][78])
        assert relative(q0[:,64:],q[:,64:])<.005
        p=softmax(q,k.transpose(1,0,2))[8:];V=v[1]
        assert relative(p@V,y[8:])<.006
        f=F[8:].astype('f8')
        unit=np.einsum('hkd,sd->hsk',L*f[:,None,:],V[pos])
        suffix=unit*p[:,pos,None]
        total=np.einsum('hkd,hd->hk',L*f[:,None,:],y[8:])
        if t['primary'] and t['group']=='crossed':
            i,g,_=H[t['layout'],t['cond']]
            T=lens(i[-1],g)*f[:,None,:]
            checks.append(dict(whole=total,meas=np.einsum('hkd,hd->hk',T,y[8:]),suffix=suffix,
                     local=np.einsum('hkd,sd->hsk',T,V[pos])*p[:,pos,None],f=f))
        Z.append(dict(gate=f,value=V[pos],mass=p[:,pos],suffix=suffix,unit=unit,full=total))
    assert len(checks)==72
    a={k:np.stack([r[k] for r in checks]) for k in checks[0]}
    for u,v in [('whole','meas'),('suffix','local')]:
        print(u,'overall',relative(a[u],a[v]),'h8',relative(a[u][:,0],a[v][:,0]),'h11',relative(a[u][:,3],a[v][:,3]))
    np.savez(WORK/'shared-value.npz',**{k:np.stack([r[k] for r in Z]) for k in Z[0]},
             L=L,fixed=a['f'].mean(0),**{'check_'+k:t for k,t in a.items()})
def pieces(L,base,u,w):
    # V[2,256] is identical across all eight heads. The attention probabilities differ.
    dm=u['mass']-w['mass'];m=(u['mass']+w['mass'])/2
    dV=u['value']-w['value'];V=(u['value']+w['value'])/2
    df=u['gate']-w['gate'];f=(u['gate']+w['gate'])/2
    A=lambda p,z:np.einsum('htd,sd->hst',L*p[:,None,:],z)
    value=A(f,dV);gate=A(df,V);unit=u['unit']-w['unit']
    assert np.allclose(value+gate,unit)
    v=m[:,:,None]*value
    g=m[:,:,None]*gate
    a=dm[:,:,None]*(u['unit']+w['unit'])/2
    suffix=u['suffix']-w['suffix']
    assert np.allclose(v+g+a,suffix)
    full=u['full']-w['full']
    measure=np.stack([A(np.full_like(base,.5),dV),A(base,dV),unit,v,g,a,suffix],2)
    T=np.concatenate([measure[:,0],suffix[:,1,None],(full-suffix.sum(1))[:,None],full[:,None]],1)
    assert np.allclose(T[:,6:9].sum(1),T[:,-1])
    return T,measure[:,1]
def pairs(D):
    keys={(r['group'],r['layout'],r['goal'],r['cond']):j for j,r in enumerate(D)}
    assert len(keys)==len(D)
    for j,t in enumerate(D):
        c=t['cond'];g=t['goal'];i=t['layout'];a=t['app'];k=t['group']
        name='Reminder' if k=='review' else 'Reversed' if k=='new' and g==1 else a.title()
        for h,(s,e) in enumerate([('clean','pending'),('clean','wrong'),('clean','wrong'),('wrong','both'),('pending','both'),('pending','both')]):
            if s!=c or (h in (2,5) and k!='crossed'):continue
            other=keys.get((k,i,1-g if h in (2,5) else g,e))
            if other is not None:yield j,other,name,h,i,g
def compute():
    Z=dict(np.load(WORK/'shared-value.npz'));D=read(WORK/'wording-rows.json')
    def row(i):return {k:Z[k][i] for k in ['value','gate','mass','unit','suffix','full']}
    out=[]
    for j,k,name,h,i,g in pairs(D):
        y,z=pieces(Z['L'],Z['fixed'],row(j),row(k))
        out.append(dict(panel=name,contrast=h,layout=i,goal=g,left=j,right=k,result=y.tolist(),assistant=z.tolist()))
    (WORK/'shared-terms.json').write_text(json.dumps(out,allow_nan=False))
def grid():
    Y=read(WORK/'shared-terms.json')
    for p in PANELS:
        for h,t in enumerate(CONTRAST):
            r=[v for v in Y if v['contrast']==h and v['panel']==p]
            if r:yield p,h,t,r,np.stack([v['result'] for v in r])
def report():
    for p,h,t,r,Z in grid():
        U=Z.mean(0)[:,:,4]
        print(p,t,len(Z),'h8',U[0].round(3),'h11',U[3,[0,1,2,3,4,5,6,9]].round(3),
            'signs',np.sum(Z[:,0,[1,3,6,9],4]>0,0))
    U=read(WORK/'shared-terms.json')
    for p in [PANELS[:2],PANELS[2:4]]:
        S=[r for r in U if r['panel'] in p and r['contrast'] in (0,1)]
        z=np.stack([r['result'] for r in S])
        a=np.stack([r['assistant'] for r in S])
        print(p,'all heads',z.mean(0)[:,:,4].round(3),'on 8',z[:,0].mean(0)[:,[0,1,4]].round(3),'assistant',a[:,0].mean(0)[:,4].round(3))
def draw():
    Z=dict(np.load(WORK/'shared-value.npz'))
    V=read(WORK/'shared-terms.json')
    Y=read(WORK/'wording-rows.json')
    f,ax=plt.subplots(2,3,figsize=(16.2,8.55),layout='constrained',width_ratios=[1,1,1.16])
    W=Z['L'][:,4,:]*Z['fixed']
    def normalize(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
    dot=normalize(W)@normalize(W).T
    print('cosine',dot[0,-1])
    on=normalize(Z['gate']*Z['L'][None,:,4,:])
    cos=(on[:,0]*on[:,-1]).sum(-1)
    print('instant',np.round([cos.min(),cos.mean(),cos.max()],4))
    a=ax[0,0]
    m=a.imshow(dot,vmin=-1,vmax=1,cmap='coolwarm')
    for (i,j),x in np.ndenumerate(dot):
        a.text(j,i,f'{x:.2f}',ha='center',va='center',color='white' if abs(x)>.59 else '#0c1726',fontsize=8)
    a.set(title='Same V   /   fixed weight cosine',xticks=range(8),xticklabels=range(8,16),yticks=range(8),yticklabels=range(8,16),xlabel='Block 39  ·  head')
    a=ax[1,0];u=np.arange(8)
    for h,p in enumerate([PANELS[:2],PANELS[2:4]]):
        r=[r for r in V if r['panel'] in p and r['contrast'] in [0,1]]
        units=np.stack([t['result'] for t in r])[:,:,1,4]
        m=Z['mass'][[t[k] for t in r for k in ('left','right')],:,0].mean(0)
        a.scatter(m,units.mean(0),s=60,color=C[h],label=['Original','New'][h],alpha=.85)
        for j in [0,3,7]:a.annotate(str(j+8),(m[j],units.mean(0)[j]),xytext=(3,-13 if j==3 and h else 5),textcoords='offset points',fontsize=9)
    a.axhline(0,c='white',lw=.7)
    a.set(title='Strength per unit of attention',xlabel='Mean attention to self',ylabel='Fixed projection  ·  logits',ylim=(-.8,1.2),xlim=(-.07,1.04))
    a.legend(loc='lower right',fontsize=8)
    for h in [0,1]:
        v=[np.stack([r['result'] for r in V if r['panel']==p and r['contrast']==h]) for p in PANELS]
        a=ax[h,1];x=np.arange(len(v))
        for j,k in enumerate([0,3,7]):
            a.barh(x+.27*(j-1),[r[:,k,1,4].mean() for r in v],color=C[j],height=.25,label='39 / '+str(k+8))
        a.axvline(0,c='white',alpha=.5,lw=.9)
        a.set(yticks=x,yticklabels=PANELS,ylim=(5.6,-.6),title=CONTRAST[h]+'  ·  same last value change',xlabel='Fixed gate  ·   logit change per unit mass')
        if h==0:a.legend(ncols=1,fontsize=8,loc='upper right')
        a=ax[h,2]
        for j,k in enumerate([6,7,8,9]):
            a.barh(x+.225*(j-1.5),[r[:,0,k,4].mean() for r in v],color=[*C[:3],'#e5f0ff'][j],height=.20,label=NAMES[k])
        a.axvline(0,c='white',alpha=.6,lw=.8)
        a.set(yticks=x,yticklabels=PANELS,ylim=(5.6,-.6),title='39 / 8  ·  '+CONTRAST[h].lower()+' and source',xlabel='Actual attention and gate   ·   direct logits',xlim=(-.43,1.75))
        if h==0:a.legend(ncols=1,loc='upper right',fontsize=8)
    f.suptitle('The output projection changes how the same information is used   /   block 39, second value bank',fontsize=15.2)
    f.text(.5,-.012,'Saved match vs pending match or saved mismatch. Old apps use both goals. Reversed changes Studio phrase order. Reminder changes the original instructions. Common injection and final mixer.',ha='center',fontsize=9.3)
    publish('shared-value',f,dict(rows=V,measures=COORDS,origins=NAMES,labels=CONTRAST,cosines=dot.tolist(),
           instant=cos.tolist(),mass=Z['mass'].tolist(),norm=np.linalg.norm(W,axis=1).tolist(),cases=[t['request'] for t in Y]))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
