"""Decompose a changed row's logit into detecting any change and locating the row."""
from .change_boards import *
from .signed_gate import one,compare,num
from .residual_axis import final_effect
from .attention_gate import BLOCKS,observed
REGION=['Other prefix','Prefix 0–2','Prefix 3','Left cell','Right cell','Row number','Other raster','Suffix']
def oddity(x,row,col):
    X=x[1].reshape(-1,x.shape[-1]);X=X/np.linalg.norm(X,axis=1,keepdims=True)
    a=1-X@X.T;shape=x.shape[1:3]
    mean=a.sum(1)/(len(a)-1);np.fill_diagonal(a,np.inf)
    return dict(nearest=ranks(a.min(1).reshape(shape),row,col),mean=ranks(mean.reshape(shape),row,col))
def regions(t,f,row,col):
    g=coords(f)
    centers=g[:,row,col].tolist()+[([45,166+146*row] if f=='verification' else [46,204+145*row])]
    boxes=[[x-25,y-25,50,50] for x,y in centers]
    r,m=(compass_masks if f=='verification' else masks)(t,boxes)
    u=t[2,-1].ravel();Z=np.zeros((len(u),len(REGION)))
    Z[:r[0],1]=np.isin(u[:r[0]],[15,16,17])
    Z[:r[0],2]=u[:r[0]]==18
    Z[:r[0],0]=1-Z[:r[0]].sum(1)
    Z[r,3:6]=m.T
    Z[r,6]=1-Z[r].sum(1);Z[r[-1]+1:,7]=1
    assert Z.min()>-1.e-12 and np.allclose(Z.sum(1),1)
    return Z
def decomposition(H,x,j):
    coeff,y=final_effect(H[:,-1]);A=coeff.mean(0)
    digit=head().astype('f8')
    binary=digit[:3].mean(0)-digit[3];local=digit[j]-digit[:3].mean(0)
    read=np.stack([binary,local])
    F=read[:,None,:]*A
    delta=H[1].astype('f8')-H[0]
    updates=np.diff(delta,axis=0,prepend=np.zeros_like(delta[:1]))
    raw=F.reshape(2,-1)@updates.T
    state=H[:,-1].mean(0).reshape(4,2048)
    mix=read@(state*(coeff[1]-coeff[0])).sum(0)
    calc=read@(y[1]-y[0])
    assert np.allclose(raw.sum(1)+mix,calc,atol=2.e-4)
    obs=read@(x[1,-1]-x[0,-1])
    return F,np.column_stack([raw,mix,obs-raw.sum(1)-mix]),obs
def measure(ds,q):
    s='b' if ds=='bridge1' else 'c'
    f=q[0]['f'];l=int(q[0]['group'].split('-')[1]);full=l<2
    d=[];H=[];X=[];opaque=[];pos=coords(f)
    for r in q:
        i=r['i']
        a,x,t=load('residual-'+s,i)
        assert a['ref']==[ds,r['key']]
        H.append(np.stack([t[23,h].ravel() for h in range(81)]));X.append(x)
        u,y,v=load('flow-'+s,i)
        assert np.array_equal(x,y)
        if full:
            b,t1,y1=load(['att-','confirm-'][l]+ds,i)
            assert b['request']==u['request'] and np.array_equal(x,t1)
            d.append(y1)
        if r['label']!=3:
            boxes=[[x-25,y-25,50,50] for x,y in pos.reshape(-1,2)]
            im,M=(compass_masks if f=='verification' else masks)(v,boxes)
            M=M/M.sum(1,keepdims=True)
            cells=[v[6,-1]]
            if full:
                cells+=[quant(y1[k,a][im].reshape(-1,2,256)).reshape(-1,512) for a in range(10) for k in [30,31]]
            opaque.append([oddity((M@X).reshape(*pos.shape[:-1],-1),r['label'],r['column']) for X in cells])
    H=np.stack(H);X=np.stack(X)
    observations=[]
    for j in range(3):
        S,u,z=decomposition(H[[3,j]],X[[3,j]],j)
        record=dict(group=q[j]['group'],ds=ds,row=j,writes=u.tolist(),gap=z.tolist(),oddity=opaque[j],attention=[])
        if full:
            Z=regions(d[j],f,j,q[j]['column'])
            for b in BLOCKS:
                args=[one(X[k],d[k],H[k],b) for k in (3,j)]
                paths=[num(compare(*args,m,Z,b)) for m in S]
                assert np.allclose([a['total'] for a in paths],u[:,2*b+1])
                record['attention'].append(paths)
        observations.append(record)
    return observations
def run():
    records=[]
    old=read(WORK/'comparison-boards.json')
    for ds in ['compass','bridge1']:
        for q in layout(ds):
            records.extend(measure(ds,q))
    assert all(t['group']==r['group'] and t['row']==r['row'] and abs(sum(r['gap'])-t['pi']['row'][-1])<.0001 for t,r in zip(old,records))
    (WORK/'board-contributions.json').write_text(json.dumps(records))
def report():
    records=read(WORK/'board-contributions.json')
    for ds in ['compass','bridge1']:
        z=[r for r in records if r['ds']==ds]
        valid=[r for r in z if r['attention']]
        S=np.stack([r['writes'] for r in z]);V=np.stack([r['gap'] for r in z])
        print(ds,'gaps',V.mean(0).round(3),'positive',(V>0).sum(0))
        for u in S.mean(0):
            idx=np.argsort(-abs(u))[:7];print([(int(k),round(float(u[k]),2)) for k in idx])
        for k in ['nearest','mean']:
            print('right only',k,np.round([sum(r['oddity'][l][k]['global_rank'][1] for r in (z if l==0 else valid)) for l in [0,1,7,11,12,15,17,18,19,20]],2))
        for m in (0,1):
            P=np.stack([[[h[m]['per_head'] for h in r['attention']][b] for b in range(4)] for r in valid]).mean(0).sum(-1)
            idx=np.argsort(-abs(P.ravel()))[:4]
            for i in idx:
                b,h=divmod(int(i),16)
                a=np.array([r['attention'][b][m]['regions'][h] for r in valid]).mean(0)
                print(m,BLOCKS[b],h,'%.3f'%P[b,h],'q %.2f'%a[0].sum(),'kv',np.round(a[1:].sum(0),2))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
