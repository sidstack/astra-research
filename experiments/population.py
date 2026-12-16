"""Geometry of the two preselected memory readouts. Only development calibration and 28 neutral cases."""
from .onehead import *
def layout_apps():
    return np.asarray(read(WORK/'figures/state-readout.json')['metrics']['deskprobe']['apps'])

def arrange(file,field):
    return np.stack([file[field][list(file['tags']).index(f'{i}-{c}')] for i in range(24) for c in S]).reshape(24,3,-1)
def columns(h):return slice(TARGET[h]*128,(TARGET[h]+1)*128)
def features(h):
    c=np.load(root('features')/'features.npz')
    n=np.load(root('neutral')/'features.npz')
    x=arrange(c,'x'+str(h))[:,:,columns(h)]
    neutral=n['x'+str(h)][:,columns(h)]
    return x.astype('f8'),neutral.astype('f8')
def geom():
    apps=layout_apps();a=apps=='shelf'
    f,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    out=[]
    for j,(h,b) in enumerate(TARGET.items()):
        X,N=features(h)
        cols=columns(h)
        W=loadweights('recurrent')[f'blk.{(h-1)//2}.ssm_out.weight'][:,cols].astype('f8')
        M=X[a].mean(0);T=X[~a].mean(0)
        v=M[0]-M[1:].mean(0);r=T[0]-T[1:].mean(0)
        g=M[2]-M[1];u=g-v*(v@g)/(v@v)
        L=np.stack([v/(v@v),u/(u@u)]).T
        center=M[1:].mean(0)
        z=(X-center)@L;nu=(N-center)@L
        info=dict(h=h,head=b,data=z.tolist(),neutral=nu.tolist(),applications=apps.tolist(),
            cos=cosine(v,r),within=cosine(M[0]-M[1],M[0]-M[2]),write_cos=cosine(W@v,W@r),
            neutral_norm=np.linalg.norm(N,axis=1).tolist(),net_write=float(np.linalg.norm(W@v)),
            projection_accuracy=[int(np.sum(z[~a,0,0]>z[~a,ix,0])) for ix in [1,2]],
            singular=np.linalg.svd(X[a].reshape(-1,128),compute_uv=False).tolist())
        out.append(info)
        print(h,info['cos'],info['write_cos'],info['projection_accuracy'])
        colors=['#6ed2be','#ffb56b','#b997ed']
        for k,(ix,app) in enumerate([(a,'Shelf'),(~a,'Wires')]):
            p=ax[j,k]
            for row in z[ix]:
                p.plot(row[[1,0,2],0],row[[1,0,2],1],color='#89a2bd',alpha=.25,lw=1)
            for l,lab in enumerate(['Clean','Pending','Wrong']):
                p.scatter(*z[ix,l].T,color=colors[l],label=lab,s=22)
            p.scatter(*nu.T,marker='x',s=15,color='#aab1c1',label='Neutral',alpha=.75)
            p.set(title=f'B{(h-1)//2} head {b}   ·   {app}',xlabel='Clean − mean failure',ylabel='Wrong − pending (orthogonalized)')
            p.axvline(.5,color='white',alpha=.45,ls=':')
            p.set_xlim(min(-.4,np.min(z[...,0])-.05,np.min(nu[:,0])-.05),max(1.5,np.max(z[...,0])+.05,np.max(nu[:,0])+.05))
            p.set_ylim(min(-.5,np.min(z[...,1])-.05,np.min(nu[:,1])-.05),max(.5,np.max(z[...,1])+.05,np.max(nu[:,1])+.05))
            if not j and not k:p.legend(ncols=4,loc='lower left',bbox_to_anchor=(0,1.08),fontsize=8)
        p=ax[j,2]
        for ix,group in enumerate([a,~a]):
            for li in [0,1,2]:
                vec=z[group,li,0];center=ix+(li-1)*.25
                p.scatter(center+np.linspace(-.065,.065,len(vec)),vec,color=colors[li],s=18)
                p.scatter(center,vec.mean(),marker='_',color='white',s=190)
        p.axhline(.5,color='white',alpha=.45,ls=':')
        p.set(xticks=range(2),xticklabels=['Shelf (fit)','Wires'],ylabel='Projection onto Shelf state difference',title='Paired ordering in Wires   ·   '+', '.join(f'{x}/12' for x in info['projection_accuracy']))
    publish('head-geometry',f,dict(heads=out))
if __name__=='__main__':geom()
