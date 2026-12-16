"""Comparison checks for complete same-input runs. Reject missing cells."""
from .metrics import *
def equivalence(a,b):
    cfg1,rows1=load_run(a);cfg2,rows2=load_run(b)
    keys=['answer','pred','finish','server']
    pairs=list(zip(rows1,rows2,strict=True));changes=collections.Counter()
    for r,t in pairs:
        assert r['sha']==t['sha']
        p,q=[read(WORK/'runs'/name/(r['sha']+'.json')) for name in (a,b)]
        for key in keys:
            if p[key]!=q[key]:changes[key]+=1
        for key in ['prompt_tokens','completion_tokens']:
            if p['usage'][key]!=q['usage'][key]:changes[key]+=1
        if p['request']!=q['request']:changes['body']+=1
    return dict(n=len(pairs),changes=dict(changes),score=compare(a,b)['overall'])
def guard(tag):
    p=WORK/'guard'/tag/'results.json'
    rows=read(p);counts=collections.Counter()
    assert len(rows)==80
    for row in rows:counts[row['family']]+=row['hit']
    return dict(counts)
def tests(tag):
    p=WORK/'guard'/tag/'results.json';rr=read(p)
    assert len(rr)==16
    return dict(collections.Counter(x['verdict'] for x in rr))
def paired_guard(a,b):
    g={}
    for task,n in [('preserve',80),('codecheck',16)]:
        X,Y=[read(WORK/'guard'/(tag+'-'+task)/'results.json') for tag in [a,b]]
        assert len(X)==len(Y)==n
        for ix,(x,y) in enumerate(zip(X,Y)):
            assert x.get('request',x.get('task'))==y.get('request',y.get('task'))
            key=x.get('family','generation')
            d=g.setdefault(key,dict(before=0,after=0,gains=[],losses=[],drift=[]))
            u=x.get('hit',x.get('verdict')=='pass');v=y.get('hit',y.get('verdict')=='pass')
            d['before']+=u;d['after']+=v
            if u!=v:d['gains' if v else 'losses'].append(ix)
            if x['result']['answer']!=y['result']['answer']:d['drift'].append(ix)
    return g
def parity(tags):
    for t in ['compass','bridge1']:
        a,b=[tag+'-'+t for tag in tags]
        eq=equivalence(a,b);print(a,b,eq)
        assert not eq['changes']
    for task in ['smoke']:
        u,v=[read(WORK/'smoke'/(tag+'-'+task)/'responses.json') for tag in tags]
        for x,y in zip(u,v,strict=True):
            for k in ['answer','finish','request','server']:assert x[k]==y[k]
if __name__=='__main__':
    name,*args=sys.argv[1:]
    if name=='parity':parity(args)
    else:print(globals()[name](*args))
