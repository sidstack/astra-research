"""Directly observe effective Q gain on an instrumented reload. No screening on this path."""
import sys,contextlib
def capture(pod,tag,arm,ds='compass',count='8'):
    from .trace import Trace,manifest,WORK,read
    assert arm in ('query_low','query_high')
    with contextlib.closing(Trace(pod,tag)) as t:
        assert t.identity[0]==arm
        for j,r in enumerate(manifest(ds)[2][:int(count)]):
            b=read(WORK/'runs'/('scr-'+arm+'-'+ds)/(r['sha']+'.json'))
            a,h=t.trial(str(j),(ds,r['sha']),11)
            assert a['request']==b['request'] and a['pred']==b['pred'] and a['finish']==b['finish']
            assert h[0] and not h[0][6]
            if j==0:print('Verified identical served model and request',t.identity[1],flush=True)
def verify(tag):
    from .readtrace import load,read,WORK,manifest,np,json
    from .screen import artifact
    arm,digest,model,exe=read(WORK/'relay'/tag/'config.json')['identity']
    assert digest==artifact('scr-'+arm)['digest']
    delta={'query_low':.75,'query_high':1.25}[arm]
    stats=[]
    for path in sorted((WORK/'trace'/tag).glob('*/d.trace')):
        j=int(path.parent.name)
        a,x,u=load(tag,j)
        ds,sha=a['ref'];g=manifest(ds)[2][j]['group'].split('-')[1]
        assert g in ['0','1']
        b,y,v=load(('att-' if g=='0' else 'confirm-')+ds,j)
        assert a['request']==b['request'] and np.array_equal(x[:63],y[:63])
        for l in range(7):assert np.array_equal(u[32,l],v[32,l])
        p,q=[t[32,7].astype('f8').reshape(16,256) for t in [u,v]]
        gain=(p*q).sum(1)/(q*q).sum(1);norm=np.linalg.norm
        err=norm(p-q*delta)/norm(q*delta)
        assert err<.01
        stats.append(dict(item=j,heads=gain.tolist(),err=err))
    print(arm,len(stats),'maximum relative error',max(r['err'] for r in stats),'mean gain',np.mean([r['heads'] for r in stats]))
    (WORK/'trace'/tag/'effective.json').write_text(json.dumps(stats))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
