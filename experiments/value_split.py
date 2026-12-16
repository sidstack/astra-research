"""Distinguish a shared state change at the assistant position from the source of the error."""
from .value_origin import *
TITLES=['Status toward status','Status toward selection','Selection toward status','Selection toward selection',
        'Common','Differential','Directional differential','Both closer','Status when wrong','Selection when pending']
def unit(x):
    y=norm(x,axis=-1,keepdims=True)
    return x/np.maximum(y,1e-15)
def frame(R):
    s,m=unit(R)
    d=unit(s-m);c=unit(s+m)
    dot=(s*m).sum(-1)
    assert np.max(abs((d*c).sum(-1)))<1.e-9 and abs(dot).max()<1
    sv=np.sqrt(np.stack([1+abs(dot),1-abs(dot)]))
    return s,m,d,c,dot,sv
def readout(U,F,more=None):
    a,b=U
    s,m,d,c,_,_=F
    x,y=unit(a),unit(b)
    dot=lambda x,z:(x*z).sum(-1)
    q=dot(x,s);w=dot(x,m);e=dot(y,s);r=dot(y,m)
    both=(q>w)&(r>e)
    common=dot(unit(a+b),c)
    raw=dot(unit(a-b),d)
    same=dot(unit(x-y),d)
    z=np.stack([q,w,e,r,common,raw,same,both])
    if more is not None:
        u,v=map(unit,more)
        z=np.concatenate([z,np.stack([dot(u,s),dot(v,m)])])
    return z
def compute():
    D,X,Y,B,L=references()
    meta=[]
    for i,j,p,t,l,g in Y:
        if t!=0:continue
        subset=[(r,s,h) for r,s,n,h,k,q in Y if p==n and k==l and g==q and h in (0,1,3,4)]
        subset.sort(key=lambda x:x[2])
        assert len(subset)==(2 if p=='Reminder' else 4)
        assert i==subset[1][0]
        if len(subset)>2:assert subset[2][0]==subset[1][1] and subset[3][0]==j and subset[2][1]==subset[3][1]
        meta.append(dict(panel=p,app=D[i]['app'],layout=l,goal=g,indices=[i,j,subset[1][1]]+([subset[2][1]] if len(subset)>2 else [])))
    assert len(meta)==90
    allrows=[]
    for Z in [X,unit(X)]:
        base=[]
        for p in PANELS[:2]:
            ix=np.stack([r['indices'] for r in meta if r['panel']==p])
            y=Z[ix].mean(0)
            base.append(np.stack([y[0]-y[1],y[0]-y[2]]))
        if Z is X:assert np.allclose(base,B)
        T=list(map(frame,base))
        rows=[]
        for r in meta:
            u=Z[r['indices']]
            other=None if len(u)==3 else [u[2]-u[3],u[1]-u[3]]
            refs=[1-PANELS.index(r['app'].title())] if r['app'].title() in PANELS[:2] else [0,1]
            a=np.stack([readout([u[0]-u[1],u[0]-u[2]],T[i],other) for i in refs])
            if len(refs)>1:a[:,7]=np.min(a[:,7],axis=0)
            v=a.mean(0)
            rows.append(v)
        allrows.append(dict(dot=np.stack([t[4] for t in T]).tolist(),sv=np.stack([t[5] for t in T]).tolist(),
                            trials=[a.tolist() for a in rows]))
    path=WORK/'value-split.json'
    path.write_text(json.dumps(dict(trials=meta,variants=allrows,stats=TITLES,positions=SUFFIX),allow_nan=False))
def table(r,p):
    ix=[i for i,t in enumerate(r['trials']) if t['panel']==p]
    return np.stack([[a['trials'][i] for i in ix] for a in r['variants']])
def report():
    R=read(WORK/'value-split.json')
    for j,x in enumerate(R['variants']):
        print('Normalized',bool(j))
        for t in np.array(x['dot']):print(t[:,[-4,-1]].T.round(3))
    for p in PANELS:
        T=table(R,p)
        for h,pos in [(6,-4),(9,-4),(9,-1)]:
            z=T[:,:,:,h,pos]
            print(p,3+4*h,pos,'n',z.shape[1],'raw',z[0].mean(0).round(3),'norm',z[1].mean(0)[4:8].round(3),'diff+',(z[:,:,5]>0).sum(1))
def draw():
    R=read(WORK/'value-split.json')
    f,ax=plt.subplots(2,3,layout='constrained',figsize=(16.3,8.5))
    colors=[*C[:5],'#ececec']
    x=np.arange(3,40,4)
    for j,pos in enumerate([-4,-1]):
        a=ax[j,0]
        for k,v in enumerate(R['variants']):
            for i,y in enumerate(v['dot']):
                a.plot(x,np.array(y)[:,pos],color=C[i],lw=1.8,ls=['-','--'][k],marker=['o','x'][k],ms=4,label=PANELS[i]+['',' norm'][k])
        a.set(ylim=(-.24,1.075),xticks=x,ylabel='Cosine',xlabel='Block',title=['Assistant','Last'][j]+'   /   alignment of two contrasts')
        a.axhline(0,lw=.65,c='white',alpha=.6)
        if not j:a.legend(ncols=2,loc='lower right',fontsize=8)
        for m,h in enumerate([4,5]):
            a=ax[j,m+1]
            for q,p in enumerate(PANELS):
                t=table(R,p)[0,: ,h,:,pos].mean(0)
                a.plot(x,t,lw=1.75,c=colors[q],marker='o',ms=3.9,ls='--' if q>=4 else '-',label=p)
            a.axhline(0,c='white',alpha=.5,lw=.65)
            a.set(xticks=x,ylim=(-.25,1.01),title=['Assistant','Last'][j]+'   /   '+['common change','difference between errors'][m],
              xlabel='Block',ylabel='Cosine to original direction')
            if j==0 and m==1:a.legend(fontsize=8,ncols=2,loc='upper right')
    f.suptitle('Changing either condition produces a shared shift   /   a smaller contrast still distinguishes the two errors',fontsize=15)
    f.text(.50,-.014,'Left compares clean − pending to clean − wrong saved. Middle and right use their normalized sum and difference from the other original application. New layouts use the mean of both references.',ha='center',fontsize=9.5)
    publish('value-split',f,R)
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
