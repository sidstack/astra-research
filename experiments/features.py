"""Check on-disk basis against the activations and live writer outputs. No fitted alignment."""
from .writers import *
from .readtrace import head
def root(folder):
    return WORK/'trace'/folder
def get(d,h):
    q=d[40,h].reshape(-1,128)
    s=d[41,h].reshape(-1,1)
    assert q.dtype==np.int8 and np.all(s>0)
    return (q*s).reshape(4096)
def gain(d,h):return d[43,h] if (43,h) in d else d[27,h]
def check(folder):
    paths=list(root(folder).glob('*/d.trace'))
    assert paths
    a,x,d=load(folder,paths[0].parent.name)
    for k in (21,25,26,27,40,41,42,43):
        hit=[i for v,i in d if v==k]
        print(k,len(hit),hit[-10:])
    w=loadweights('recurrent')
    w2=loadweights()
    layers={73:w['blk.36.ssm_out.weight'],75:w['blk.37.ssm_out.weight'],77:w['blk.38.ssm_out.weight'],
        47:w2['blk.23.attn_output.weight'],63:w2['blk.31.attn_output.weight'],71:w2['blk.35.attn_output.weight'],79:w2['blk.39.attn_output.weight']}
    recs=[]
    for p in sorted(paths):
        name=p.parent.name;a,x,d=load(folder,name);item=dict(name=name,request=a['request'],layers={})
        if a['ref'][0]=='resume-strict':
            y,b,m=load('desk-writer',a['ref'][1])
            assert y['answer']==a['answer'] and y['request']==a['request'] and np.array_equal(x,b)
            assert all(np.array_equal(m[25,j],d[25,j]) for j in range(81))
        for h,W in layers.items():
            if (40,h) not in d:continue
            act=get(d,h);pred=act@W.T
            actual=d[42,h].ravel()
            nr=lambda x:float(np.linalg.norm(x))
            r=dict(proj=nr(pred-actual)/nr(actual),rel_bf=nr(roundbf(pred)-actual)/nr(actual),bit=float((roundbf(pred)==actual).mean()))
            if (26,h) in d:
                assert np.array_equal(d[26,h].ravel(),actual)
                if (27,h) in d or (43,h) in d:
                    estimate=roundbf(d[25,h-1].reshape(4,2048)+actual[None]*gain(d,h).reshape(4,1))
                    r['injection']=nr(estimate-d[25,h].reshape(4,2048))/nr(d[25,h]-d[25,h-1])
                    r['residual_equal']=float((estimate==d[25,h].reshape(4,2048)).mean())
            item['layers'][h]=r
        recs.append(item)
    for h in layers:
        g=[t['layers'][h] for t in recs if h in t['layers']]
        if not g:continue
        assert len(g)==len(paths)
        print('h',h,len(g),{k:round(float(np.mean([u[k] for u in g])),6) for k in g[0]})
    (root(folder)/'verified.json').write_text(json.dumps(recs))
    assert all(all(h in t['layers'] and t['layers'][h]['proj']<.008 for h in (73,77)) for t in recs)
def matrix(folder):
    out=root(folder)
    rows=read(out/'verified.json')
    result={};tags=[]
    for t in rows:
        name=t['name'];a,x,d=load(folder,name)
        tags.append(name)
        for h in (73,75,77,79,63,47):
            if str(h) not in t['layers']:continue
            result.setdefault('x'+str(h),[]).append(get(d,h))
            result.setdefault('y'+str(h),[]).append(d[42,h].ravel())
            if (27,h) in d or (43,h) in d:result.setdefault('g'+str(h),[]).append(gain(d,h).ravel())
        result.setdefault('hidden',[]).append(x[-1])
    np.savez(out/'features.npz',tags=tags,**{k:np.stack(v) for k,v in result.items()})
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
