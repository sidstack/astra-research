"""Factor actual complete-branch substitutions and final read. The engine ran all later operations."""
from .command_edits import *
from .writers import final
from .residual_axis import W
from .action_path import basis
from .command_stats import restore
from .features import gain
STEPS=['Through h78','Attention 39','FFN 39','Final scale','Final sigmoid','Drift']
def unpack_final(H):
    A,G,N,_=final(W(),H.astype('f4'))
    raw=H.astype('f8').reshape(-1,4,2048)
    norm=(W()['output_hc_norm.weight']+1).reshape(1,4,2048)/np.sqrt(np.square(raw).mean(-1,keepdims=True)+1.e-6)
    g=G.astype('f8').reshape(-1,4,2048)*.25
    assert np.allclose(A,(raw*norm*g).sum(1),atol=.0001)
    return norm,g
def extract(before,after):
    # Branch = gain times broadcast content with actual storage and injection rounding.
    def fetch(h):return np.concatenate([z[25,h] for z in (before,after)]).reshape(2,4,2048).astype('f8')
    ans=[]
    for h in (79,80):
        i=np.stack([gain(z,h).ravel() for z in (before,after)]).astype('f8')[:,:,None]
        a=np.stack([z[26,h].ravel() for z in (before,after)]).astype('f8')[:,None,:]
        block=fetch(h)-fetch(h-1)
        out=np.stack([i.mean(0)*(a[1]-a[0]),(i[1]-i[0])*a.mean(0),np.diff(block-i*a,axis=0)[0]])
        assert np.allclose(out.sum(0),block[1]-block[0])
        ans.append(out)
    return np.stack([fetch(i) for i in (78,79,80)]),np.stack(ans)
def explain(x0,src,x1,dst):
    I,branches=extract(src,dst);D=I[:,1]-I[:,0]
    T=I[-1];eff=T.mean(0)
    n,g=unpack_final(T);A=(n*g).mean(0)
    words,H,c,start,other=basis()
    def toread(v):return (v.sum(-2))@(c@H).T
    diff=contrasts((x1[-1].astype('f8')-x0[-1])@H.T)
    increments=np.diff(D,axis=0,prepend=np.zeros_like(D[:1]))
    projected=toread(increments*A)
    control=toread(branches*A)
    assert np.allclose(projected[1:],control.sum(1))
    norm=toread((n[1]-n[0])*g.mean(0)*eff)
    gate=toread((g[1]-g[0])*n.mean(0)*eff)
    parts=np.vstack([projected,norm,gate])
    residual=diff-parts.sum(0)
    assert np.allclose(diff-residual,toread((T*n*g)[1]-(T*n*g)[0]))
    return diff,np.vstack([parts,residual]),control
def experiment():
    out=[]
    for t in sorted(read(WORK/'plans/late-evidence/plan.json'),key=lambda t:t['case']):
        i,k,j=t['case'],t['condition'],t['donor']
        err=k if k!='clean' else j
        a,x,src=info(i,k)[:3]
        v,y,don=info(i,j)[:3]
        z,w,dst=load('late-evidence',t['tag'])
        assert z['request']==a['request'] and z['donor']==t['sha']
        h=t['params'][1]
        if t['kind'].startswith('write'):
            assert np.array_equal(dst[26,h],don[26,h]) and np.array_equal(gain(src,h).ravel(),gain(dst,h).ravel())
        if t['kind'].startswith('cut'):
            assert np.array_equal(dst[25,h],don[25,h])
        total,c,parts=explain(x,src,w,dst)
        if t['kind']=='self':assert not (c.any() or total.any() or parts.any())
        d=1 if j=='clean' else -1
        out.append(dict(layout=i,app=t['app'],case=err,sign=d,kind=t['kind'],total=(d*total).tolist(),pieces=(d*c).tolist(),branches=(d*parts).tolist()))
    assert len(out)==432
    (WORK/'command-ffn.json').write_text(json.dumps(out))
    live=[]
    for arm in ['amp','bound','sham']:
        for t in records(arm):
            name=t['name']
            a,x,src=load('obs-pi' if t['new'] else 'features',name)
            z,w,dst=load('obs-'+arm,name)
            assert a['request']==z['request']==t['request']
            total,c,parts=explain(x,src,w,dst)
            assert np.isclose(total[4],t['progress'],atol=.0001)
            live.append(dict(item=name,arm=arm,app=t['app'],condition=t['state'],total=total.tolist(),pieces=c.tolist(),branches=parts.tolist()))
    (WORK/'command-ffn-edits.json').write_text(json.dumps(live))
def report():
    R=read(WORK/'command-ffn.json')
    print('max drift',np.max(abs(np.array([r['pieces'][-1] for r in R]))))
    for kind in ['cut78','write73','write77','write79','write80']:
        t=[r for r in R if r['kind']==kind]
        c=np.stack([r['pieces'] for r in t]);b=np.stack([r['branches'] for r in t]);f=c.sum(1)
        print(kind,'action',np.round(c[:,:,0].mean(0),3),'case',np.round(c[:,:,1].mean(0),3),'last on words',np.round(restore(c[:,2]).mean(0),2))
        print('ffn content / inj / round',np.round(b[:,1,:,:2].mean(0),3).tolist(),'n positive',np.sum(c[:,2,:2]>0,0))
    for arm in ['amp','bound','sham']:
        V=[r for r in read(WORK/'command-ffn-edits.json') if r['arm']==arm and r['condition']=='clean']
        print(arm,'clean id',np.round(np.mean([r['pieces'] for r in V],0)[:,0],3),'case',np.round(np.mean([r['pieces'] for r in V],0)[:,1],3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
