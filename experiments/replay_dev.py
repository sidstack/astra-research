"""Isolated Qt development-only replay. No arguments, no inference, no holdout access."""
import json,base64,tempfile
from pathlib import Path
from . import referee as judge,replicate,preserve,codecheck
from .metrics import WORK,read
from .study_audit import digest,write,OUT
CONTROLS=['stock','roundtrip','refbase']
ORIGINAL=['top-patch_high','top-gain_low','top-swap_early']
SUPPLEMENT=['supp-amp','supp-bound','supp-sham','supp-address']
def hashed(r):
    return judge.digest(json.dumps(r).encode())
def strict_request(model,image,task,hist):
    # Independent reassembly of the complete serialized body, including the exact screenshot.
    text=task+'\nActions so far: '+(', '.join(hist) if hist else 'none')
    return wire(model,dict(text=text,png=base64.b64encode(image).decode(),system=judge.system,limit=64))
def wire(model,data):
    text=data['text']
    if 'png' in data:
        text=[dict(type='text',text=text),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+data['png']))]
    body=dict(model=model,stream=False,temperature=0,max_tokens=data['limit'],reasoning_effort='off',
          messages=[dict(role='system',content=data['system']),dict(role='user',content=text)])
    for k in ['response_format','tools','tool_choice','logprobs','top_logprobs']:
        if k in data:body[k]=data[k]
    return hashed(body)
def settings(tag,job):
    c=read(WORK/'relay'/(tag+'-'+job)/'config.json')
    assert c['interface']=='strict' and c['artifact'] and c['name']==tag+'-'+job
    return c['model']
def desktop(tag):
    model=settings(tag,'dev')
    root=WORK/'desktop'/(tag+'-dev')
    counts=dict(layouts=0,turns=0,success=0,saved=0,done=0,invalid=0,first=0)
    tracks=read(root/'episodes.json')
    for j,(row,sig,r) in enumerate(zip(judge.manifest('dev'),judge.check('dev'),tracks,strict=True)):
        assert row[0] in ('shelf','wires')
        with tempfile.TemporaryDirectory(dir=OUT) as path:
            d,task,goal,keys=judge.build(row,Path(path)/'state')
            try:
                assert judge.commitment(row,d.capture(),task,goal)==sig
                actions=read(root/str(j)/'actions.json')
                hist=[];first=False;done=False;invalid=0
                assert len(actions)<=6
                for t,b in enumerate(actions):
                    assert not done
                    im=d.capture()
                    assert im==(root/str(j)/f'{t}.png').read_bytes()
                    assert judge.digest(im)==b['image']
                    assert strict_request(model,im,task,hist)==b['request']
                    raw=b['answer'].strip() if b['finish']=='stop' else ''
                    done=raw=='done'
                    xy=judge.parse(raw)
                    key=d.click(*xy) if xy else None
                    if t==0:first=key in keys[:-1]
                    assert [b['xy'],b['key']]==json.loads(json.dumps([xy,key]))
                    if not (xy or done):invalid+=1
                    hist.append(raw if xy or done else 'invalid')
                assert done or len(actions)==6
                persisted=d.readback()
                saved=persisted==goal
                success=bool(saved and d.saved and d.state==goal and done)
                assert (saved,first,success,done,invalid)==tuple(r[k] for k in ('saved','first','success','done','invalid'))
                assert (done and not success)==r['premature']
                path0=root/str(j)/'state'
                assert (json.loads(path0.read_text()) if path0.exists() else None)==persisted
                for k,v in dict(layouts=1,turns=len(hist),success=success,saved=saved,done=done,invalid=invalid,first=first).items():
                    counts[k]+=v
            finally:judge.close(d)
    return counts
def replication(tag):
    model=settings(tag,'replicate')
    results=read(WORK/'replication'/(tag+'-replicate')/'results.json')
    for t,r in zip(replicate.verify(),results,strict=True):
        with tempfile.TemporaryDirectory(dir=OUT) as path:
            d,m=replicate.build(t['layout'],t['wrong'],t['saved'],Path(path)/'state')
            try:
                assert t==m and strict_request(model,d.capture(),t['request'][0],[])==r['request']
                # Give only raw actor response fields to the unchanged scoring function.
                raw={k:r[k] for k in ['answer','finish','usage','server','calls','logprobs','ms','request']}
                assert json.loads(json.dumps(replicate.score(d,m,raw)))==r
            finally:judge.close(d)
    return dict(rows=len(results),correct=sum(t['hit'] for t in results))
def guard(tag):
    a=settings(tag,'preserve');b=settings(tag,'codecheck');assert a==b
    P=preserve.cases()
    assert hashed(P)=='fe417449c70b229be1b91257b21ef681cefafc9d50d816bdfbdd35665bb23434'
    rows=read(WORK/'guard'/(tag+'-preserve')/'results.json')
    for (f,d,y),row in zip(P,rows,strict=True):
        assert row['request']==hashed(d) and row['family']==f
        assert wire(a,d)==row['result']['request']
        assert preserve.grade(f,row['result'],y)==row['hit']
    synthesis=read(WORK/'guard'/(tag+'-codecheck')/'results.json')
    for (task,fn),r in zip(codecheck.SPECS,synthesis,strict=True):
        q=r['result']
        req=dict(system='Return only one Python expression, no markdown. Allowed: x, y, integers, + - * // %, comparisons, and, or, conditional expression, min, max, abs and int.',text='For positive integers x and y, implement this as a Python expression: '+task+'.',limit=64)
        assert task==r['task'] and wire(b,req)==q['request']
        assert r['verdict']==(codecheck.assess(q['answer'],fn) if q['finish']=='stop' else q['finish'])
    return len(synthesis)+len(rows)
def run():
    assert __debug__
    OUT.mkdir(exist_ok=True)
    trials={}
    for tag in CONTROLS+ORIGINAL+SUPPLEMENT:
        trials[tag]=dict(desktop=desktop(tag),guards=guard(tag))
        print('verified',tag,trials[tag],flush=True)
    for tag in ['supp-pi','supp-noop']+SUPPLEMENT:
        trials.setdefault(tag,{})['replication']=replication(tag)
        print('replication controls verified',tag,flush=True)
    write(OUT/'replay.json',trials)
if __name__=='__main__':run()
