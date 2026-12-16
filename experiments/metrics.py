"""Audit resource ceilings and paired behavior. Never infer missing episodes."""
from tools.runner import *
import sys
def budget():
    calls=tokens=fail=ms=0;usage=0
    for c in (WORK/'runs').glob('*/config.json'):
        config=read(c)
        for p in c.parent.glob('*.json'):
            if p==c:continue
            row=read(p);calls+=1;tokens+=config['max_tokens'];ms+=row['ms']
            fail+=row['finish']=='transport';usage+=(row.get('usage') or {}).get('completion_tokens',0)
    for p in (WORK/'relay').glob('*/http.jsonl'):
        for line in p.open():
            row=json.loads(line);calls+=1;tokens+=row['limit'];ms+=row['ms']
            fail+=row['finish']=='transport';usage+=(row.get('usage') or {}).get('completion_tokens',0)
    return dict(calls=calls,max_tokens=tokens,actual_tokens=usage,transport=fail,http_minutes=round(ms/60000,3))
def episodes(run):
    r=read(WORK/'desktop'/label(run)/'episodes.json')
    cfg=read(WORK/'relay'/run/'config.json')
    assert [x['id'] for x in r]==list(range(len(r)))
    assert len(r)=={'dev':24,'validation':40,'final':96}[cfg['args'][0]]
    return r
def summary(rr):
    tt=sorted(sum([r['times'] for r in rr],[]));d={k:sum(x[k] for x in rr) for k in ['steps','invalid','success','premature','done','saved','first']}
    return dict(n=len(rr),**d,median=round(statistics.median(tt),2),p95=tt[math.ceil(.95*len(tt))-1],mean_episode=round(sum(tt)/len(rr),2))
def paired(a,b):
    from itertools import product
    A,B=episodes(a),episodes(b)
    cfg1,cfg2=[read(WORK/'relay'/r/'config.json') for r in (a,b)]
    assert cfg1['args'][0]==cfg2['args'][0] and bool(cfg1['artifact'])==bool(cfg2['artifact']) and cfg1['model']==cfg2['model']
    apps={}
    for x,y in zip(A,B,strict=True):
        assert (x['app'],x['id'])==(y['app'],y['id'])
        apps.setdefault(x['app'],[]).append(int(y['success'])-int(x['success']))
    diffs=[statistics.mean(v) for v in apps.values()]
    rng=random.Random(8021);n=len(diffs)
    boot=sorted(sum(rng.choices(diffs,k=n))/n for _ in range(10000))
    p=sum(abs(sum(u*v for u,v in zip(s,diffs)))>=abs(sum(diffs))-1.e-10 for s in product([-1,1],repeat=n))/(2**n)
    return dict(before=summary(A),after=summary(B),by_app={k:sum(x) for k,x in apps.items()},delta=statistics.mean(diffs),ci=[boot[249],boot[9749]],p=p,
        gained=sum(x.count(1) for x in apps.values()),lost=sum(x.count(-1) for x in apps.values()))
if __name__=='__main__':
    print(budget())
    for n in sys.argv[1:]:
        if ',' in n:print(n,paired(*n.split(',')))
        else:print(n,summary(episodes(n)))
