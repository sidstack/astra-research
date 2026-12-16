"""Recover coordinate conventions from the exact generators behind the observed development scenes."""
from .flow import *
from . import paired
from tools import tasks
from functools import lru_cache
import math,random
from itertools import product,combinations
from collections import Counter
FAMILY=['rotate','occlusion','route']
FRAME=['source','destination','slot','label']
PHASE=['Correct','Unchanged','Inverse','Half turn']
@lru_cache(None)
def marks(ds,f,seed):
    bg=ds.startswith('bridge')
    cases=[]
    for k in range(4):
        pix,q,a=paired.render(f,seed,k,int(ds[-1])) if bg else tasks.render(f,seed,k)
        cases.append((sha(pix),q,a))
    return cases
@lru_cache(None)
def predictions(name):
    c,rows=load_run(name)
    return {r['sha']:r['pred'] for r in rows}
def scene(r,ds):
    bg=ds.startswith('bridge')
    a=r['answer'];f=r['family'][:-1] if bg else r['family'];seed=r['seed']
    assert (r['sha'],r['question'],a) in marks(ds,f,seed)
    out=dict(f=f,group=r['group'],seed=seed,key=r['sha'],label=a)
    if bg:
        hard=int(ds[-1])
        rng=random.Random(f'{f}/bridge/{seed}')
        labels=rng.sample(range(4),4);rng.sample(range(4),4)
        slot=labels.index(a)
        out.update(labels=labels,slot=slot)
        if f in FAMILY:
            if f=='rotate':sign=rng.choice([1,-1]);dirs=rng.sample(range(4),4)
            elif f=='occlusion':sign=rng.choice([-1,1]);dirs=list(range(4))
            else:
                sign=0;dirs=list(range(4));out.update(start_cmd=rng.randrange(4))
            delta=sign if f=='occlusion' else sign*hard
            dest=dirs[slot]
            src=(dest-delta)%4
            # With the explicit visible ball both panels remain rotated.
            alternatives=[labels[dirs.index((src+k*sign)%4)] for k in [1,0,-1,2]] if sign else []
            out.update(source=src,destination=dest,sign=sign,directions=dirs,alternatives=alternatives)
            if hard and sign:assert alternatives[0]==a
        elif f=='depth3':
            dist=rng.sample([0,1,2],3);dist.insert(slot,3)
            h=rng.sample([1,2,3,4],4) if hard else [2]*4
            def xy(t):return int(round(370+(dist[t]-1.5)*70-h[t]*52*math.sqrt(.75)))
            top=[xy(t) for t in range(4)]
            out.update(distance=dist,height=h,top=top,near=labels[np.argmax(dist)],far=labels[np.argmin(dist)],
                lowtop=labels[np.argmax(top)],hightop=labels[np.argmin(top)],tall=labels[np.argmax(h)],short=labels[np.argmin(h)])
            assert out['near']==a
        elif f=='relation':
            mapping=rng.sample(range(4),4)
            item=rng.randrange(4);idx=mapping.index(slot);mapping[item],mapping[idx]=slot,mapping[item]
            order=rng.sample([j for j in range(4) if j!=item],3)
            if not hard:order[1]=item
            known=[labels[mapping[t]] for t in order]
            missing,=set(labels)-set(known)
            assert (missing if hard else known[1])==a
            out.update(item=item,order=order,letters=[mapping[t] for t in order],examples=known,missing=missing)
        elif f=='texture':
            proto=rng.randrange(1,511);flips=rng.sample(range(9),4)
            out.update(masks=[proto^(1<<j) for j in flips],flips=flips)
        elif f=='audit':out.update(column=rng.randrange(6))
    else:
        rng=random.Random(str(seed)+'/'+f);rng.sample(range(4),4)
        if f=='tracking':
            sign=rng.choice([-1,1]);start=rng.choice([0,1]);labels=rng.sample(range(4),4)
            slot=labels.index(a);source=(2*slot+start)%8;dest=(source+sign*5)%8
            finish=[(2*i+start+sign*5)%8 for i in range(4)]
            reverse=labels[finish.index((source-sign*5)%8)]
            out.update(sign=sign,source=source,destination=dest,slot=slot,labels=labels,final=finish,reverse=reverse)
        elif f=='verification':out.update(column=rng.randrange(7),bit=rng.randrange(9))
        elif f=='spatial':out.update(start_option=(a-1)%4,inverse=(a-2)%4)
        elif f=='abstraction':
            turn=rng.choice([1,2,3]);out.update(turn=turn,start_option=(a-turn)%4,inverse=(a-turn*2)%4)
        elif f=='simulation':
            s,t=rng.sample(range(4),2)
            if (s-t)%2==0:t=(s+1)%4
            step=rng.randrange(54,69)
            labels=rng.sample(range(4),4)
            out.update(seq=[s,t,labels.index(a)],slot=labels.index(a),labels=labels,step=step)
        elif f=='depth':
            v=list(range(4));rng.shuffle(v)
            bases=rng.sample([375,428,480,500],4);h=rng.sample([1,2,3],3);h.insert(a,4)
            top=[x-y*66 for x,y in zip(bases,h)]
            out.update(bases=bases,height=h,top=top,hightop=int(np.argmin(top)),lowbase=int(np.argmax(bases)))
    return out

def enumerate_cases():
    data={}
    for ds in ['bridge1','bridge0','compass','repeat']:
        p,v,rows=manifest(ds)
        cases=[dict(i=i,**scene(r,ds)) for i,r in enumerate(rows)]
        assert all(sha((p/(r['key']+'.png')).read_bytes())==r['key'] for r in cases)
        data[ds]=cases
    (WORK/'frames.json').write_text(json.dumps(data))
@lru_cache(None)
def panels():return read(WORK/'frames.json')

def decode():
    for kind in ['rotate','occlusion']:
        for i in range(4):
            x=sorted([r for r in panels()['bridge1'] if r['group']==f'{kind}-{i}-1'],key=lambda r:r['source'])
            print(kind,i,'turn',x[0]['sign'],'answers',[r['label'] for r in x])
            for tag in ['stock-bridge1','refbase-bridge1','pi-bridge-deep']:
                pred=predictions(tag)
                y=[r['alternatives'].index(pred[r['key']]) for r in x]
                print(tag,y,[pred[r['key']] for r in x])
def orient(x):
    """Complex direction analog in two real rows. Opposite differences cancel the group mean."""
    assert len(x)==4
    return x[:2]-x[2:]
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-15)
def similarity(x,y):return (unit(x)*unit(y)).sum(-1).mean(0)
def groups():
    return [f'{f}-{i}-1' for f in FAMILY for i in range(4)]
@lru_cache(None)
def members(group):
    rr=[r for r in panels()['bridge1'] if r['group']==group]
    assert len(rr)==4 and len(set(q['sign'] for q in rr))==1
    assert all(sorted(q[t] for q in rr)==list(range(4)) for t in FRAME)
    return sorted(rr,key=lambda r:r['label'])
@lru_cache(None)
def X(group,source='flow-b'):
    vals=[];patch=[]
    for r in members(group):
        a,x,d=load(source,r['i'])
        assert a['ref']==['bridge1',r['key']] and a['pred']==(x[-1]@head().T).argmax()
        vals.append(x);patch.append(d[6,-1])
    return np.stack(vals),np.stack(patch)
def series(group,role,source='flow-b',merged=False):
    x=X(group,source)[int(merged)]
    y=np.stack([x[r['label']] for r in sorted(members(group),key=lambda a:a[role])])
    return orient(y.reshape(4,-1) if merged else y)
def compare(a,b,source='flow-b',v='source',w=None):
    if w is None:w=v
    p,q=[series(k,t,source) for k,t in [(a,v),(b,w)]]
    M=similarity(series(a,v,source,True),series(b,w,source,True))
    return np.r_[M,similarity(p,q)]
def scan():
    pairs=[];G=groups()
    for a,b in combinations(G,2):
        x,y=[members(s)[0] for s in [a,b]]
        for source in ['flow-b','baseflow-b']:
            source_score=compare(a,b,source)
            target_score=compare(a,b,source,'destination')
            prod=x['sign']*y['sign']
            if prod<0:assert np.allclose(source_score,-target_score,atol=1.e-5)
            elif prod>0:assert np.allclose(source_score,target_score,atol=1.e-5)
            pairs.append(dict(a=a,b=b,source=source,af=x['f'],bf=y['f'],prod=prod,
                start=source_score.tolist(),end=target_score.tolist(),
                slot=compare(a,b,source,'slot').tolist(),digit=compare(a,b,source,'label').tolist()))
    (WORK/'angle.json').write_text(json.dumps(pairs))
def describe():
    P=read(WORK/'angle.json')
    ix=np.array([0,1,9,25,33,41,49,57,65,73,79,81])
    for f,g in combinations(FAMILY,2):
        S=[r for r in P if r['af']==f and r['bf']==g and r['prod']<=0]
        print(f,g)
        for tag in ['flow-b','baseflow-b']:
            for k in ['start','end','digit']:
                s=np.stack([r[k] for r in S if r['source']==tag])
                print(tag,k,np.round(s.mean(0)[ix],3))
    for f in FAMILY[:2]:
        S=[r for r in P if r['af']==r['bf']==f and r['prod']<0 and r['source']=='flow-b']
        print(f,'reversed',np.round(np.stack([r['start'] for r in S])[:,ix],2))
if __name__=='__main__':
    for u in sys.argv[1:]:globals()[u]()
