"""Rebuild actor bodies from this study's own archived inputs. No generation or split lookup."""
import json,base64,struct
from pathlib import Path
from collections import Counter
from functools import lru_cache
import numpy as np
from .study_audit import WORK,OUT,read,digest,write,metrics
from .replay_dev import wire,hashed,judge,preserve,codecheck
from . import interface
from tools.runner import SYSTEM,sha
ROOT=WORK.parent
END=' You are resuming work. Check the current state and finish if needed.'
def encode(im):return base64.b64encode(im).decode()
def desktop(model,task,img,history,style='strict'):
    data=dict(system=judge.system,text=task+'\nActions so far: '+(', '.join(history) if history else 'none'),
              png=encode(img),limit=64)
    interface.setup(data,style)
    return wire(model,data)
@lru_cache(None)
def manifest(ds):
    assert ds in ('compass','repeat','bridge0','bridge1','status')
    p=WORK/'scenes'/ds/'manifest.json'
    raw=read(p)['cases']
    d={r['sha']:r for r in raw}
    assert len(raw)==len(d)
    return digest(p),d
@lru_cache(None)
def choose(ds,key,model,limit,effort,extra):
    _,db=manifest(ds)
    img=(WORK/'scenes'/ds/(key+'.png')).read_bytes()
    assert sha(img)==key
    content=[{'type':'text','text':db[key]['question']},
             {'type':'image_url','image_url':{'url':'data:image/png;base64,'+encode(img)}}]
    req={'model':model,'stream':False,'temperature':0,'max_tokens':limit,'reasoning_effort':effort,
         'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':content}],
         'response_format':{'type':'json_schema','json_schema':{'name':'option','schema':{'type':'integer','enum':[0,1,2,3]}}}}
    if effort=='high':req['reasoning_budget_tokens']=extra
    return hashed(req)
def pred(r):
    return int(r['answer']) if r['finish']=='stop' and r['answer'] in {'0','1','2','3'} else None
def synthetic():
    runs={}
    for p in sorted((WORK/'runs').glob('*/config.json')):
        c=read(p);ds=c['dataset'];sig,db=manifest(ds)
        assert sig==c['sha'] and c['temperature']==0 and c['prompt']==SYSTEM
        n=c['max_tokens']
        assert n in (16,640,2048) and (n==16)==(c['effort']=='off')
        assert c['runner']==digest(ROOT/('experiments/longer.py' if n==2048 else 'tools/runner.py'))
        assert c.get('reasoning_budget_tokens')==(1920 if n==2048 else None)
        assert {z.stem for z in p.parent.glob('*.json') if z!=p}==set(db)
        hits=invalid=0
        for key,m in db.items():
            r=read(p.parent/(key+'.json'))
            assert r['request']==choose(ds,key,c['model'],n,c['effort'],c.get('reasoning_budget_tokens',512))
            assert r['sha']==key and r['pred']==pred(r)
            hits+=int(pred(r)==m['answer'])
            invalid+=pred(r) is None
        s=metrics.grade(p.parent.name)['overall']
        assert (hits,invalid)==(s['correct'],s['invalid'])
        runs[p.parent.name]=dict(count=len(db),correct=hits,invalid=invalid)
    return runs
def turns(p,c,resume=False):
    start,tasks=read(WORK/'repair/first.json')
    assert start==judge.system and all(t.endswith(END) for t in tasks)
    style=c.get('interface','strict')
    if resume:
        root=WORK/'repair'/p.name
        batches=[(root/f"{r['case']}-{r['condition']}",tasks[r['case']]) for r in read(root/'summary.json')]
    else:
        assert c['args']==['dev','work/desktop/'+p.name,'plain','999']
        root=WORK/'desktop'/p.name
        batches=[(root/str(j),t.removesuffix(END)) for j,t in enumerate(tasks)]
    for folder,task in batches:
        hist=[]
        for j,r in enumerate(read(folder/'actions.json')):
            im=(folder/f'{j}.png').read_bytes()
            assert sha(im)==r['sha' if resume else 'image']
            assert desktop(c['model'],task,im,hist,style)==r['request']
            check={'answer':r.get('raw',r['answer']),'finish':r['finish']}
            interface.normalize(check,style)
            assert check['answer']==r['answer']
            raw=check['answer'].strip() if r['finish']=='stop' else ''
            xy=judge.parse(raw)
            assert r['xy']==(list(xy) if xy else None)
            hist.append(raw if xy or raw=='done' else 'invalid')
            yield r,64
def episodes(p,c):
    kind=c['job'];m=c['model']
    if kind in ('repair','referee'):
        yield from turns(p,c,kind=='repair')
    elif kind=='smoke':
        q=WORK/'smoke'/p.name
        rows=read(q/'responses.json')
        assert len(rows)==(1 if p.name=='stock-smoke' else 2)
        for r,w in zip(rows,['FERN','PINE']):
            img=(q/(w+'.png')).read_bytes()
            req=dict(system='Read the image. Reply with the word alone.',text='What word is shown?',png=encode(img),limit=16)
            assert wire(m,req)==r['request'] and r['answer'].upper()==w
            yield r,16
    elif kind=='replicate':
        raw=read(WORK/'replication'/p.name/'results.json')
        for t,r in zip(read(WORK/'replication/manifest.json'),raw,strict=True):
            im=(WORK/'scenes/status'/(t['sha']+'.png')).read_bytes()
            assert sha(im)==t['sha']==r['sha']
            assert desktop(m,t['request'][0],im,[])==r['request']
            yield r,64
    else:
        raw=read(WORK/'guard'/p.name/'results.json')
        if kind=='preserve':
            for (f,d,y),r in zip(preserve.cases(),raw,strict=True):
                assert f==r['family'] and hashed(d)==r['request']
                assert wire(m,d)==r['result']['request']
                assert preserve.grade(f,r['result'],y)==r['hit']
                yield r['result'],d['limit']
        else:
            assert kind=='codecheck'
            for (task,_),r in zip(codecheck.SPECS,raw,strict=True):
                req=dict(system='Return only one Python expression, no markdown. Allowed: x, y, integers, + - * // %, comparisons, and, or, conditional expression, min, max, abs and int.',text='For positive integers x and y, implement this as a Python expression: '+task+'.',limit=64)
                assert task==r['task'] and wire(m,req)==r['result']['request']
                yield r['result'],64
@lru_cache(None)
def trace_body(model,ds,key):
    if ds in ('bridge1','compass'):
        return choose(ds,key,model,16,'off',None),manifest(ds)[0],16
    if ds=='binding':
        r,=[t for t in read(WORK/'repair/binding/rows.json') if t['name']==key]
        img=Path(r['im']).read_bytes()
        assert sha(img)==r['sha']
        return desktop(model,r['task'],img,[]),r['sha'],64
    if ds=='replicate':
        i,j=map(int,key.split('-'))
        row=read(WORK/'replication/manifest.json')[i]
        img=(WORK/'scenes/status'/(row['sha']+'.png')).read_bytes()
        assert sha(img)==row['sha']
        return desktop(model,row['request'][j],img,[]),row['sha'],64
    assert ds in ('resume-strict','resume-review')
    src=WORK/'repair'/ds/key
    img=(src/'0.png').read_bytes()
    task=read(WORK/'repair/first.json')[1][int(key.split('-')[0])]
    req=desktop(model,task,img,[],ds[7:])
    assert req==read(src/'actions.json')[0]['request']
    return req,sha(img),64
def header(p,name,r):
    q=p/(name+'.trace')
    with q.open('rb') as f:
        abi,mode,n,mm,v,h,bad,swap,count,sz=struct.unpack('<10i',f.read(40))
        assert abi==48 and mode==r['mode'][0] and bad==0
        assert (v,h)==((0,81) if name=='d' else (55,0))
        assert swap==int(bool(r['donor']) and name=='d')
        base=40+count*32
        assert q.stat().st_size==base+sz and sz>0
        rows=list(struct.iter_unpack('<8i',f.read(count*32)))
        assert len(rows)==count and len(set((a,b) for a,b,*_ in rows))==count
        assert all(rc==0 and 0<=s<s+size<=sz for a,b,k,m,d,s,size,rc in rows)
        if name=='d':
            assert n==r['usage']['prompt_tokens']
            maps={}
            for a,b,k,m,d,s,size,rc in rows:
                if a in (2,3,5):
                    assert b==-1 and size==m*d*4
                    f.seek(base+s)
                    maps[a]=np.frombuffer(f.read(size),'<i4')
            assert np.array_equal(maps[3],np.arange(n))
            assert np.array_equal(maps[5],np.flatnonzero(maps[2]==248056)) and len(maps[5])==mm
            assert np.all(np.diff(maps[5])==1)
    return n,mm
def traces(p,c):
    m=c['identity'][2]
    engines=[i.parent for i in (WORK/c['pod']).glob('*/identity') if i.read_text().splitlines()==c['identity']]
    assert any((q/'plugins').exists() and (q/'plugins').read_text()==c['plugin'] for q in engines)
    plan=WORK/'plans'/p.name/'plan.json'
    donors={}
    if plan.exists():
        for t in read(plan):
            assert t['tag'] not in donors
            donors[t['tag']]=t
    for a in sorted((WORK/'trace'/p.name).glob('*/answer.json')):
        r=read(a)
        assert trace_body(m,*r['ref'])==(r['request'],r['version'],r['limit'])
        assert pred(r)==r['pred']
        if r['donor']:
            t=donors.pop(a.parent.name)
            assert t['params']==r['mode'] and r['donor']==t['sha']==digest(plan.parent/(t['tag']+'.bin'))
        n,mm=header(a.parent,'d',r)
        v,_=header(a.parent,'v',r)
        assert v==4*mm
        yield r,r['limit']
    assert not donors
def run():
    assert __debug__
    S=synthetic()
    n=sum(t['count'] for t in S.values())
    print('Synthetic',n,flush=True)
    names={};by=Counter();modes=Counter();changed=0
    def key(r,max_tokens):
        return (r['request'],max_tokens,r['ms'],r['finish'],hashed(r['usage']))
    for p in sorted((WORK/'relay').iterdir()):
        c=read(p/'config.json')
        job=c.get('job','trace')
        L=[json.loads(s) for s in (p/'http.jsonl').read_text().splitlines()]
        log=[key(q,q['limit']) for q in L]
        out=[]
        print('Verifying',p.name,len(L),flush=True)
        for r,k in traces(p,c) if job=='trace' else episodes(p,c):
            out.append(key(r,k))
            if job=='trace':
                modes[r['mode'][0]]+=1
                changed+=r['donor'] is not None
        if job=='trace':assert Counter(out)==Counter(log)
        else:assert log==out
        names[p.name]=len(L)
        by[job]+=len(L)
    allcalls=n+sum(by.values())
    assert allcalls==metrics.budget()['calls'] and changed==sum(len(read(t)) for t in (WORK/'plans').glob('*/plan.json'))
    doc=dict(calls=allcalls,synthetic=n,folders=names,by_kind=dict(by),runs=S,trace_modes=dict(modes),donors=changed)
    write(OUT/'requests.json',doc)
    print('Reassembled',allcalls,'requests and verified headers for',by['trace'],'capture pairs with',changed,'donors')
if __name__=='__main__':run()
