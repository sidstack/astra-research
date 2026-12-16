"""An exact Walsh partition of match vs mismatch in each full attention read."""
from .factor_attention import *
from .weightpath import masks
from .interaction import origin
from pathlib import Path
G=np.array([1,1,-1,-1.],float)
U=np.array([1,-1,1,-1.],float)
E=G*U
H=np.stack((np.ones(4),G,U,E))
PARTS=['Q prior','Q nonlinear','KV prior','Softmax','K goal × V choice','K choice × V goal','Q goal × bank choice','Q choice × bank goal','Kernel']
AREAS=['Pre-image','Two buttons','Other image','Suffix']
SITES=[(3,[12]),(11,[6]),(15,[1,6]),(19,[1,4]),(23,[0,4]),(23,[8,14]),(31,[5,6]),(35,[3])]
OUT=WORK/'trace/binding'
def fw(q,k,v):
    # q [four states, h heads, d], K shared by h, v [four states, n, h].
    a,h,d=q.shape
    raw=(q.reshape(-1,d)@k.reshape(-1,d).T).reshape(4,h,4,-1)*d**-.5
    p=np.exp(raw-raw.max(3,keepdims=True));p/=p.sum(3,keepdims=True)
    u=p*v.transpose(2,0,1)[None]
    return p,u.sum(-1)
def cross(p,v,head,bank,y):
    w=(head[:,None]*bank[None,:])*.125
    centered=v.transpose(2,0,1)-y[:,None,None]
    return ((p*w[:,None,:,None]).sum(0)*centered).sum(1)
def select(q,k,v,truth,masks):
    p,z=fw(q,k,v)
    _,x=fw(without(q),k,v)
    K,V=without(k),without(v)
    a,b=fw(q,K,V)
    real=np.einsum('ai,ihj,bj->hab',H,z,H)*.125
    qpart=(E@x.mean(2))*.5
    bankpart=(b.mean(0)@E)*.5
    diag=np.einsum('ihi,i->h',z,E)*.5
    assert np.allclose(diag,real[:,3,0]+real[:,0,3]+real[:,1,2]+real[:,2,1])
    P=a.mean(0)
    vbar=V.mean(0).T
    def project(u,m):return np.einsum('i,hit->ht',u,m)
    a0=project(E,P)*(vbar-b.mean((0,2))[:,None])*.5
    a1=project(G,P)*project(U,V.transpose(2,0,1))*.125
    a2=project(U,P)*project(G,V.transpose(2,0,1))*.125
    assert np.allclose((a0+a1+a2).sum(1),bankpart)
    a3=cross(p,v,G,U,real[:,0,0]/2)
    a4=cross(p,v,U,G,real[:,0,0]/2)
    assert np.allclose(a3.sum(1),real[:,1,2]) and np.allclose(a4.sum(1),real[:,2,1])
    R=np.stack([a0,a1,a2,a3,a4],1)@masks.T
    y=E@truth*.5
    pieces=np.column_stack([real[:,3,0]-qpart,qpart,real[:,0,3]-bankpart,R.sum(-1),y-diag])
    assert np.allclose(pieces.sum(1),y)
    return pieces,R

def train(i,meta,old):
    def names(r):return {r['name'][j] for j in r['targets']}
    cohort=[j for j,r in enumerate(meta) if r['app']!=meta[i]['app'] and not names(r)&names(meta[i])]
    assert len(cohort)>=8
    V=old[cohort].mean(0).astype('f8')
    return V/np.maximum(np.linalg.norm(V,axis=-1,keepdims=True),1e-12),cohort
def field(i,d):
    boxes=read(P/'binding/boxes.json')[i][:2]
    im,roi=masks(d,boxes)
    R=np.zeros((4,d[2,-1].size))
    R[0,:im[0]]=1;R[1,im]=roi.sum(0);R[2,im]=1-R[1,im];R[3,im[-1]+1:]=1
    assert np.allclose(R.sum(0),1) and np.all(R>=0)
    return R

def one(ts,w,R):
    results=[];bypos=[]
    for l in range(10):
        q=np.stack([t[32,l].reshape(16,256) for t in ts]).astype('f8')
        k=quant(np.stack([t[30,l].reshape(-1,2,256) for t in ts])).astype('f8')
        v=quant(np.stack([t[31,l].reshape(-1,2,256) for t in ts])).astype('f8')
        truth=(np.stack([t[33,l].reshape(16,256) for t in ts])*w[l]).sum(-1)
        a=[];b=[]
        for j in range(2):
            z=slice(8*j,8*j+8)
            part,region=select(q[:,z],k[:,:,j],v[:,:,j]@w[l,z].T,truth[:,z],R)
            a.append(part);b.append(region)
        results.append(np.concatenate(a));bypos.append(np.concatenate(b))
    return np.stack(results),np.stack(bypos)
def collect():
    recs=read(P/'binding/rows.json')
    meta=read(P/'binding/allboxes.json')
    ids=np.unique(np.load(P/'binding/keymap.npz')['case'])
    assert len(ids)==18
    old=contrasts(np.load(OUT/'cube.npz')['Z'])['Goal match']
    vals=[];roi=[];apps=[];folds=[]
    for i in ids:
        w,j=train(i,meta,old);apps.append(meta[i]['app']);folds.append(j)
        pair=[];reg=[]
        for stored in [0,1]:
            records=sorted([r for r in recs if r['i']==i and r['b']==stored],key=lambda r:(r['q'],r['s']))
            ts=[load(*origin(r))[2] for r in records]
            assert all(np.array_equal(t[k,-1],ts[0][k,-1]) for t in ts for k in (3,4,5))
            assert all(np.array_equal(ts[k][2,-1],ts[k+1][2,-1]) for k in (0,2))
            assert (ts[0][2,-1]!=ts[2][2,-1]).sum()==1
            p,a=one(ts,w,field(i,ts[0]));pair.append(p);reg.append(a)
        assert np.allclose(np.mean(pair,0).sum(-1),(old[i]*w).sum(-1),atol=.0001)
        vals.append(pair);roi.append(reg)
        print('layout',i,flush=True)
    np.savez(OUT/'comparator.npz',ids=ids,parts=vals,areas=roi,apps=apps)
    (OUT/'comparator-folds.json').write_text(json.dumps(folds))
def plot():
    file=OUT/'comparator.npz';t=np.load(file)
    data=t['parts'];R=t['areas'];apps=t['apps'];cells=data.mean(1)
    scores=cells.sum(-1);s=(scores>0).sum(0)
    mu=scores.mean(0);raw=cells.mean(0);absve=np.abs(cells).sum(-1).mean(0)
    assert (absve>0).all()
    by=raw/absve[...,None];z=np.stack([data[:,:,(k-3)//4][:,:,ids].mean(2) for k,ids in SITES],axis=2)
    pos=np.stack([R[:,:,(k-3)//4][:,:,ids].mean(2) for k,ids in SITES],axis=2)
    mean_proj=z.mean(1)
    summary=mean_proj.mean(0)/abs(mean_proj).sum(-1).mean(0)[:,None]
    names=[str(k)+' / '+','.join(map(str,ids)) for k,ids in SITES]
    for j,name in enumerate(names):
        print(name,'positive',int((mean_proj[:,j].sum(1)>0).sum()),'sum',round(float(z[:,:,j].sum(-1).mean()),3),
           'fractions',np.round(summary[j],2),'byapp',np.round([mean_proj[apps==a,j].sum(-1).mean() for a in ['shelf','wires']],3))
    f,axes=plt.subplots(2,2,figsize=(17,10),height_ratios=[1,1.12],width_ratios=[1,1.25],layout='constrained')
    p=axes[0,0];p.imshow(s,cmap='BrBG',vmin=0,vmax=18,aspect='auto')
    for a,b in np.ndindex(s.shape):p.text(b,a,str(s[a,b]),color='white' if abs(s[a,b]-9)>6 else '#0c1521',ha='center',va='center',fontsize=8)
    p.set(title='Sign of match contrast   ·   other app, varied names excluded',xticks=range(16),yticks=range(10),yticklabels=range(3,40,4),xlabel='Head',ylabel='Block')
    def heat(p,m,labels,xtext,title):
        p.imshow(m,cmap='BrBG',vmin=-.8,vmax=.8,aspect='auto')
        for i,j in np.ndindex(m.shape):
            q=m[i,j];p.text(j,i,str(round(q*100)),color='white' if abs(q)>.45 else '#0c1521',ha='center',va='center',fontsize=8.5)
        p.set(xticks=range(len(xtext)),xticklabels=xtext,yticks=range(len(labels)),yticklabels=labels,title=title)
        p.tick_params(axis='x',labelsize=8.5,rotation=35)
    short=['Q prior','Q nonlinear','KV prior','Softmax','K goal × V choice','K choice × V goal','Q goal × bank choice','Q choice × bank goal','Residual','Net']
    heat(axes[0,1],np.column_stack((summary,summary.sum(1))),names,short,'Where a comparison enters   ·   % of unsigned scale')
    for col,ix in enumerate([4,6]):
        u=pos[:,:,ix].mean(1);panel=u.mean(0)/np.maximum(abs(u).sum(2).mean(0)[:,None],1.e-8)
        heat(axes[1,col],np.column_stack([panel,panel.sum(1)]),short[3:8],AREAS+['Net'],names[ix]+'    ·    % per interaction term')
    f.suptitle('Two requested names × two selected controls     /     18 token-aligned layouts, averaged over save state')
    publish('comparator',f,dict(source=sha(file.read_bytes()),ids=t['ids'].tolist(),apps=apps.tolist(),splits=read(OUT/'comparator-folds.json'),
       labels=PARTS,sites=names,parts=z.tolist(),locations=pos.tolist(),regions=AREAS,positive=s.tolist(),mean=mu.tolist(),by_term=by.tolist(),summary=summary.tolist()))
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
