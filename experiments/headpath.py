"""Reciprocal head output substitution on dev. All native downstream computation retained."""
from .state_effect import *
from .readstate import transfer
import random
def prep(dest):
    out=WORK/'plans'/dest;out.mkdir(exist_ok=False,parents=True)
    m=read(WORK/'figures/state-readout.json')['metrics']['deskprobe']['apps']
    rng=random.Random(334721)
    rows=[]
    for app in ['shelf','wires']:
        for i in [i for i,a in enumerate(m) if a==app][:6]:
            other=rng.sample([1,2,3,5,6,7,9,10,11,12,13,15],2)
            for wrong in ['pending','wrong']:
                tags={'self':(23,[]),'goal':(23,[0,4]),'chosen':(23,[8,14]),'both':(23,[0,4,8,14]),
                    'random':(23,other),'all23':(23,list(range(16))),'relation':(31,[5,6]),'all31':(31,list(range(16)))}
                for c,j in [(wrong,'clean'),('clean',wrong)]:
                    src,x,d,y=first('deskprobe',f'{i}-{c}')
                    dst,w,e,z=first('deskprobe',f'{i}-{j}')
                    assert all(np.array_equal(d[k,-1],e[k,-1]) for k in range(2,6))
                    for tag,(layer,heads) in tags.items():
                        block=layer//4
                        u=d[33,block].reshape(16,256).copy();v=e[33,block].reshape(16,256)
                        u[heads]=v[heads]
                        name=f'{i}-{c}-{j}-{tag}';blob=tobf(u)
                        (out/(name+'.bin')).write_bytes(blob)
                        rows.append(dict(tag=name,kind=tag,app=app,case=i,condition=c,donor=j,pair=wrong,heads=heads,params=[10,block,-1,1],
                            sha=sha(blob),move_norm=float(np.linalg.norm(u-d[33,block].reshape(16,256)))))
    (out/'plan.json').write_text(json.dumps(rows))
    print(len(rows),sha((out/'plan.json').read_bytes()))
def assess(folder):
    root=WORK/'trace'/folder
    plan=read(WORK/'plans'/folder/'plan.json')
    rec=[]
    cache={}
    def old(i,c):
        k=f'{i}-{c}'
        if k not in cache:
            a,x,d,y=first('deskprobe',k);cache[k]=(a,x,y)
        return cache[k]
    for t in plan:
        a,x,y=old(t['case'],t['condition']);b,u,v=old(t['case'],t['donor'])
        p,w,d,z=first(folder,t['tag'])
        assert sha(tobf(d[33,t['params'][1]]))==t['sha']==p['donor']
        assert a['request']==p['request']
        before=t['params'][1]*8+7
        assert np.array_equal(x[:before],w[:before])
        if t['kind']=='self':assert np.array_equal(x,w)
        alignment=((w-x)*(u-x)).sum(-1)/np.maximum(((u-x)**2).sum(-1),1.e-15)
        sign=1 if v>y else -1
        rec.append(dict(**t,before=y,after=z,goal=v,sign=sign,change=sign*(z-y),gap=abs(y-v),align=alignment.tolist(),same=p['answer']==a['answer'],swap=p['answer']==b['answer']))
    (root/'scores.json').write_text(json.dumps(rec))
    for tag in dict.fromkeys(r['kind'] for r in rec):
        sub=[r for r in rec if r['kind']==tag]
        print(tag,[(c,round(sum(r['change'] for r in sub if r['pair']==c)/sum(r['gap'] for r in sub if r['pair']==c),3)) for c in S[1:]],sum(r['swap'] for r in sub))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
