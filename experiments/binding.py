"""Orthogonalize goal, selection and saved state on the two development apps."""
from pathlib import Path
import itertools,base64,json,sys,contextlib
P=Path('work/repair')
prior={(0,0,1):'clean',(0,0,0):'pending',(0,1,1):'wrong'}
def generate():
    from .referee import check,manifest,build,close,commitment,digest
    import tempfile
    sig=check('dev');system,tasks=json.loads((P/'first.json').read_text())
    rows=[];dest=P/'binding';dest.mkdir(exist_ok=False)
    for i,row in enumerate(manifest('dev')):
        with tempfile.TemporaryDirectory(dir='work') as td:
            for s,b in itertools.product(range(2),repeat=2):
                d,task,goal,keys=build(row,Path(td)/f'{s}{b}')
                assert commitment(row,d.capture(),task,goal)==sig[i]
                g,v=keys[-2];n=len(d.selections[g])
                v2=(v+1)%n
                w0,w1=[d.selections[g][v_].text() for v_ in (v,v2)]
                assert tasks[i].count(w0)==1 and w0!=w1
                if s:keys[-2]=(g,v2)
                if not b:keys.pop()
                for key in keys:assert d.click(*d.center(key))==key
                assert d.saved==bool(b)
                im=d.capture();close(d)
                path=dest/f'{i}-{s}{b}.png';path.write_bytes(im)
                for q in range(2):
                    name=f'{i}-{q}{s}{b}'
                    text=tasks[i].replace(w0,w1) if q else tasks[i]
                    origin=prior.get((q,s,b))
                    if origin: assert im==(P/'resume-strict'/f'{i}-{origin}'/'0.png').read_bytes()
                    rows.append(dict(name=name,i=i,app=row[0],q=q,s=s,b=b,prior=origin,task=text,im=str(path),sha=digest(im)))
    assert len({x['sha'] for x in rows})==96
    (dest/'rows.json').write_text(json.dumps(rows))
    print(len(rows),digest((dest/'rows.json').read_bytes()))
def payload(r,model):
    from tools.runner import sha
    sysmsg=json.loads((P/'first.json').read_text())[0]
    im=Path(r['im']).read_bytes();assert sha(im)==r['sha']
    text=[dict(type='text',text=r['task']+'\nActions so far: none'),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))]
    return dict(model=model,stream=False,temperature=0,max_tokens=64,reasoning_effort='off',messages=[dict(role='system',content=sysmsg),dict(role='user',content=text)])
def replay(pod,name,mode='7'):
    from .trace import Trace,sha,read,WORK
    rows=read(P/'binding'/'rows.json')
    with contextlib.closing(Trace(pod,name)) as t:
        for i,r in enumerate(rows):
            body=payload(r,t.model)
            if r['prior']:
                old=read(WORK/'trace'/'deskprobe'/f"{r['i']}-{r['prior']}"/'answer.json')
                assert old['request']==sha(json.dumps(body).encode())
                continue
            a,h=t.capture(r['name'],['binding',r['name']],r['sha'],body,int(mode),-1,0,0,None)
            if i%10==1:print(i,r['name'],h[0],flush=True)
            assert h[0] and not h[0][6] and h[0][2]==a['usage']['prompt_tokens'] and h[0][5]==81
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
