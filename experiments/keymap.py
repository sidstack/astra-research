"""Same image, different text. Locate goal-dependent keys relative to matched and sham rectangles."""
from .addresses import *
def analysis():
    rows=read(P/'binding/rows.json');boxes=read(P/'binding/boxes.json')
    samples=[]
    for i in range(24):
        items={tuple(r[k] for k in ('q','s','b')):r for r in rows if r['i']==i}
        for s,b in product(range(2),repeat=2):
            a,alt=items[0,s,b],items[1,s,b]
            assert a['sha']==alt['sha']
            A,B=readkeys(a),readkeys(alt)
            if not np.array_equal(A[4],B[4]):continue
            assert np.array_equal(A[3],B[3])
            n=len(A[1][0]);im=np.zeros(n,bool);im[A[3]]=1
            rc=A[4][1:,A[3]];rc=rc-rc.min(1,keepdims=True)
            x,y=(rc[1]+.5)*32,(rc[0]+.5)*32
            r0,r1,*_= [maskof(k,x,y) for k in boxes[i]]
            control=np.zeros(n,bool);control[im]=(r0+r1)>0
            roi=np.zeros(n);roi[im]=r0-r1
            ov=np.zeros(n);ov[im]=r0/r0.sum()-r1/r1.sum()
            # 2 queries × 2 observed key arrays. No hand-selected threshold.
            ab=[B,A];sc=np.empty((2,2,10,16,n),np.float32)
            for j,k in product(range(2),repeat=2):sc[j,k]=np.einsum('lhat,lght->lhag',ab[j][0],ab[k][1]).reshape(10,16,n)/16
            g=np.where(control,0,np.where(im,1,2))
            ee=np.exp(sc-sc.max(axis=(0,1,4),keepdims=True))
            denominator=np.stack([ee[...,g==k].sum(-1) for k in range(3)],0)
            num=ee@roi
            effects={q+2*k+4*j+8*t:num[q,k]/(denominator[0,q,k]+denominator[1,q,j]+denominator[2,q,t])
                for q,k,j,t in product(range(2),repeat=4)}
            vals=phi(effects)
            assert np.allclose(vals.sum(0),effects[15]-effects[0],atol=1.e-6)
            # Linear goal x local identity contrast, counterbalanced over selected state.
            delta=[np.einsum('lght,g->lht',A[k]-B[k],ov).astype('f4')*.5 for k in [1,2]]
            # Value and key positions. The image, geometry and status stay fixed for this goal contrast.
            rmse=[np.sqrt(np.mean((A[k][:,im]-B[k][:,im])**2,axis=(2,3))) for k in [1,2]]
            samples.append((i,a['app'],s,b,vals,np.stack(delta),np.stack(rmse),ov[im]))
        if i%6==5:print(i,len(samples),flush=True)
    dest=P/'binding/keymap.npz'
    np.savez(dest,**{k:np.stack([r[j] for r in samples]) for j,k in enumerate(['case','app','s','b','parts','delta','rmse','roi'])})
def plot():
    path=P/'binding/keymap.npz';data=np.load(path)
    ids=np.unique(data['case']);apps=np.array([data['app'][data['case']==i][0] for i in ids])
    def avg(x):return np.stack([x[data['case']==i].mean(0) for i in ids])
    assert len(ids)==18 and all((data['case']==i).sum()==4 for i in ids)
    z=avg(data['parts']);d=avg(data['delta'])
    roi=avg(data['roi']);rmse=avg(data['rmse'])
    def signature(v):
        held=apps=='shelf';p=v[held].mean(0);q=v[~held].mean(0)
        scores=np.einsum('jkld,jkld->jkl',v,np.where(held[:,None,None,None],q,p))
        rate=sign(scores)
        return dict(score=scores.tolist(),rate=rate.tolist(),mean_norm=np.linalg.norm(v,axis=-1).mean(0).tolist())
    probes=[signature(d[:,k]) for k in range(2)]
    m=z.mean(0);pick=z[:,:,(5,5),(0,4)].mean(-1)
    stats=dict(ids=ids.tolist(),apps=apps.tolist(),parts=z.tolist(),probes=probes,selected=pick.tolist(),key=sha(path.read_bytes()))
    print('layouts',len(ids),sum(apps=='shelf'),'mean',pick.mean(0),'shelf',pick[apps=='shelf'].mean(0),'wires',pick[apps=='wires'].mean(0))
    print('key, value rate',np.round([p['rate'] for p in probes],2))
    print('sign localized',np.sum(pick[:,1]>0),'of',len(ids))
    names=['Last query','Keys at both controls','Other image keys','Non-image keys']
    f,ax=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for j in range(2):
        a=ax[0,j];k=probes[j];avgscore=np.array(k['rate'])
        for b in range(2):
            a.plot(range(3,40,4),avgscore[:,b],marker='o',label=f'KV group {b}')
        a.axhline(.5,color='white',ls=':',alpha=.6)
        a.set(xticks=range(3,40,4),ylim=(-.02,1.07),xlabel='Full attention block',ylabel='Fraction ordered   ·   other-app direction',title=('Key' if not j else 'Value')+'   ·   goal × control identity')
        a.legend(fontsize=8,loc='lower right')
    a=ax[0,2]
    for i,u in enumerate(pick):
        a.scatter(np.arange(4)+.2*(i-8.5)/9,u*100,color='#7adac7' if apps[i]=='shelf' else '#ffb476',s=19,alpha=.7)
    a.scatter(range(4),pick.mean(0)*100,s=45,color='white',marker='_')
    a.axhline(0,color='white',lw=.8)
    a.set(xticks=range(4),xticklabels=['Query','Control keys','Other image','Text etc.'],ylabel='Change in mass contrast   ·   pp',title='B23 heads 0, 4   ·   same image')
    a.tick_params(axis='x',labelsize=8)
    for j,app in enumerate(['shelf','wires']):
        idx=next(t for t,a in enumerate(apps) if a==app)
        pic=rmse[idx,0,5].reshape(20,30)
        im=Image.open(P/'binding'/f'{ids[idx]}-00.png')
        a=ax[1,j];a.imshow(im,extent=(0,30,20,0));a.imshow(pic,extent=(0,30,20,0),alpha=.66,vmin=0,vmax=max(pic.max(),1e-6),cmap='inferno')
        a.contour(np.abs(roi[idx].reshape(20,30)),levels=[1.e-6],colors=['#7adac7'],linewidths=1.4,extent=(0,30,20,0),origin='upper')
        a.axis('off');a.set_title(f'{app.title()}   ·   B23 key change, own scale')
    a=ax[1,2];pic=a.imshow(100*m[1],aspect='auto',cmap='BrBG',vmin=-4,vmax=4)
    a.set(xticks=range(0,16,2),yticks=range(10),yticklabels=range(3,40,4),title='Contribution of keys at both controls',xlabel='Head',ylabel='Block')
    f.colorbar(pic,ax=a,label='Mass contrast   ·   pp')
    publish('key-binding',f,stats)
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
