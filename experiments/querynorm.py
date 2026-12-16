"""Verify resolved Q norm offset, de-interleaving and scaled dot products in the actual engine."""
from .query import *
def verify(run,geo):
    a=np.loadtxt(geo)
    assert a.shape==(10,4) and np.array_equal(a[:,0],np.arange(10))
    w=bf((WORK/'audit/qnorm.bin').read_bytes()).reshape(10,256)
    errs=[]
    paths=sorted((WORK/'trace'/run).glob('*/d.trace'))
    for path in paths:
        ans,x,d=load(run,path.parent.name)
        for j,(_,wadd,eps,rot) in enumerate(a):
            assert int(rot)==rot and 0<=rot<256 and 0<=eps<=1.e-4 and wadd in [0,1]
            t=d[34,j].reshape(16,2,256)[:,0,:] if (34,j) in d else np.stack([d[100+k,j].ravel() for k in range(16)])
            q=d[32 if rot else 35,j].reshape(16,256)
            norm=t/np.sqrt(np.mean(t**2,axis=1,keepdims=True)+np.float32(eps))
            def difference(shift):
                pred=norm*(w[j]+shift)
                r=int(rot)
                return float(np.linalg.norm(pred[:,r:]-q[:,r:])/np.linalg.norm(q[:,r:]))
            errs.append([j,difference(np.float32(wadd)),difference(np.float32(1-wadd))])
    m=np.array(errs)
    print('N',len(paths),'offset',a[:,1].tolist(),'rot',a[:,3],'actual max err',m[:,1].max(),'alt min err',m[:,2].min())
    assert m[:,1].max()<.005 and m[:,2].min()>.25
    (WORK/'trace'/run/'qnorm.json').write_text(json.dumps(dict(geometry=a.tolist(),errors=errs)))
if __name__=='__main__':verify(*sys.argv[1:])
