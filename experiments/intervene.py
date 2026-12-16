"""Prepare activation substitution trials from actual same-prompt donor passes (development only)."""
from .readtrace import *
from PIL import Image
def quartet(dataset):
    p,version,rows=manifest(dataset)
    assert dataset in ['compass','bridge1','bridge0','repeat']
    for index,g in enumerate(sorted(set(r['group'] for r in rows))):
        members={r['answer']:j for j,r in enumerate(rows) if r['group']==g}
        assert len(members)==4
        yield g,members[index%4],members[(index+2)%4]
def mask(dataset,i,j,folder):
    p,_,rows=manifest(dataset)
    def raster(l):return np.asarray(Image.open(p/(rows[l]['sha']+'.png')).convert('RGB'))
    A,B=raster(i),raster(j)
    assert A.shape==B.shape and rows[i]['question']==rows[j]['question']
    vfile=WORK/'trace'/folder/str(i)/'v.trace'
    if not vfile.exists():vfile=next((WORK/'trace'/folder).glob('*/v.trace'))
    hd,v=decode(vfile)
    grid=v[1,-1];h,w=map(int,grid[2:,0])
    assert (grid[2:]==grid[2:,:1]).all() and h*w==grid.shape[1] and h%2==w%2==0
    rc=grid[:2].T.reshape(-1,4,2)//2
    assert (rc==rc[:,:1,:]).all()
    r,c=rc[:,0].T;h//=2;w//=2
    assert np.array_equal(np.arange(h*w),r*w+c)
    y,x=np.nonzero(np.any(A!=B,axis=-1))
    m=np.zeros((h,w),bool);m[y*h//A.shape[0],x*w//A.shape[1]]=1
    padded=np.pad(m,1)
    more=np.lib.stride_tricks.sliding_window_view(padded,(3,3)).any((-2,-1))
    dist=np.minimum.reduce([(r-a)**2+(c-b)**2 for a,b in zip(*np.where(m))])
    far=np.zeros_like(m).ravel();far[np.argsort(-dist,kind='stable')[:more.sum()]]=True
    assert len(y)>0
    return m,more,far.reshape(h,w)
def tobf(x):
    assert np.isfinite(x).all()
    b=(x.astype('<f4').view('<u4')>>16).astype('<u2').tobytes()
    assert np.array_equal(bf(b),x.ravel())
    return b
def prepare(folder,dataset,dest,kind='mm'):
    dest=WORK/'plans'/dest;dest.mkdir(exist_ok=False,parents=True)
    p,_,rows=manifest(dataset)
    trials=[]
    for g,i,j in quartet(dataset):
        ai,xi,di=load(folder,i);aj,xj,dj=load(folder,j)
        assert ai['ref']==[dataset,rows[i]['sha']] and aj['ref']==[dataset,rows[j]['sha']]
        for k in [2,3,4,5]:assert np.array_equal(di[k,-1],dj[k,-1])
        def insert(tag,mode,layer,row,x):
            ref=f'{g}-{tag}'
            b=tobf(x)
            (dest/(ref+'.bin')).write_bytes(b)
            trials.append(dict(tag=ref,kind=tag,group=g,folder=folder,i=i,j=j,ref=ai['ref'],params=[mode,layer,row,len(x)],sha=sha(b)))
        if kind=='mm':
            a,b=[d[6,-1] for d in (di,dj)]
            assert not np.array_equal(a,b)
            m,d,f=mask(dataset,i,j,folder)
            for tag,t in [('self',np.zeros_like(m)),('whole',np.ones_like(m)),('local',d),('outside',~d),('far',f),('exact',m)]:
                if tag=='far' and (f&d).any():continue
                insert(tag,4,-1,0,np.where(t.reshape(-1,1),b,a))
        elif kind=='resid':
            assert all((23,h) in dj for h in range(80))
            for h in [0,8,16,24,32,40,48,56,64,72,78]:
                insert('h'+str(h),6,h,-1,dj[23,h])
            insert('self',6,40,-1,di[23,40])
        else:raise ValueError
    (dest/'plan.json').write_text(json.dumps(trials))
    print(len(trials))
def assess(name):
    plan=read(WORK/'plans'/name/'plan.json')
    results=[]
    for t in plan:
        folder=t['folder'];i=t['i'];j=t['j']
        ai,xi,di=load(folder,i);aj,xj,dj=load(folder,j)
        root=WORK/'trace'/name/t['tag']
        hd,dp=decode(root/'d.trace');assert hd['swap']==1 and not hd['bad']
        ans,xp,dp=load(name,t['tag'])
        assert ai['request']==ans['request'] and np.array_equal(di[2,-1],dp[2,-1])
        assert ans['donor']==t['sha']
        if hd['mode']==4:
            assert sha(tobf(dp[6,-1]))==t['sha']
        h=head()
        A,B,P=[x[-1]@h.T for x in (xi,xj,xp)]
        delta=B-A;delta-=delta.mean()
        gain=float((P-A)@delta/(delta@delta)) if np.linalg.norm(delta)>1.e-5 else None
        results.append(dict(**t,src=ai['pred'],donor=aj['pred'],out=ans['pred'],aligned=gain,
            norm=float(np.linalg.norm(delta)),errA=float(np.linalg.norm(P-A)),errB=float(np.linalg.norm(P-B)),path_equal=bool(np.array_equal(xp,xi))))
    (WORK/'trace'/name/'scores.json').write_text(json.dumps(results))
    for tag in dict.fromkeys(t['kind'] for t in results):
        rr=[t for t in results if t['kind']==tag]
        live=[t for t in rr if t['src']!=t['donor']]
        gain=[t['aligned'] for t in rr if t['aligned'] is not None]
        print(tag,len(rr),sum(t['out']==t['donor'] for t in live),len(live),round(float(np.median(gain)),3) if gain else None,
              round(max(t['errA'] for t in rr),4),round(max(t['errB'] for t in rr),4))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
