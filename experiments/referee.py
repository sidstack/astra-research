"""The evaluator, executed on Atlas, never receives checkpoint information."""
from .desktops import build,app,W,H
from .splits import P,manifest,digest,DESIGN
from pathlib import Path
import json,sys,re,base64,tempfile,io
from PIL import Image
system=('You control a desktop using screenshots. Return exactly one action per turn. '
        'Use click(x,y) with integer coordinates from 0 to 1000 relative to the whole image, '
        'origin top left, x right, y down. Return done when the requested work has been saved. '
        'Check what changed before continuing. No explanations.')
def sign(obj):
    return digest(json.dumps(obj,sort_keys=True).encode())
def commitment(row,im,task,goal):
    return dict(row=sign(row),start=digest(im),task=sign(task),goal=sign(goal))
def close(d):
    d.close();d.deleteLater();app.processEvents()
def prepare():
    seen=set();paths=set();hashes={}
    for split in DESIGN:
        data=[]
        for row in manifest(split):
            with tempfile.TemporaryDirectory(dir=P) as t:
                path=Path(t)/'saved'
                d,task,goal,keys=build(row,path)
                im=d.capture();c=commitment(row,im,task,goal)
                assert c['start'] not in seen
                seen.add(c['start'])
                assert d.readback() is None and len(keys)<6
                assert d.click(2,2) is None and d.readback() is None
                assert d.click(*d.center('save'))=='save' and d.readback()!=goal
                close(d)
                if path.exists():path.unlink()
                d,task2,goal2,keys2=build(row,path)
                assert commitment(row,d.capture(),task2,goal2)==c and keys2==keys
                if split=='dev' and row[1]==0:(P/(row[0]+'.png')).write_bytes(im)
                track=[]
                for key in keys:
                    x,y=d.center(key)
                    track.append((digest(d.capture()),x,y))
                    assert d.click(x,y)==key
                assert d.readback()==goal and d.saved and d.state==goal
                assert sign(track) not in paths
                paths.add(sign(track));close(d)
                data.append(c)
        payload=json.dumps(data,sort_keys=True).encode()
        hashes[split]=digest(payload);(P/(split+'.freeze')).write_bytes(payload)
    for file in ('desktops','referee','splits'):
        hashes[file]=digest(Path('experiments',file+'.py').read_bytes())
    Path('experiments/frozen.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(len(seen),'unique initial states',len(paths),'unique oracle trajectories')
def check(split):
    h=json.loads(Path('experiments/frozen.json').read_text())
    for file in ('desktops','referee','splits'):
        assert h[file]==digest(Path('experiments',file+'.py').read_bytes())
    raw=(P/(split+'.freeze')).read_bytes()
    assert digest(raw)==h[split]
    return json.loads(raw)
def parse(s):
    match=re.fullmatch(r'click\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)',s.strip())
    if not match:return None
    a,b=map(int,match.groups())
    if max(a,b)>1000:return None
    return min(W-1,round(W*a/1000)),min(H-1,round(H*b/1000))
def send(im,task,hist):
    text=task+'\nActions so far: '+(', '.join(hist) if hist else 'none')
    request=dict(system=system,text=text,png=base64.b64encode(im).decode(),limit=64)
    print(json.dumps(request),flush=True)
    reply=json.loads(input())
    if reply['finish']=='transport':raise RuntimeError('transport')
    return reply
def play(split,folder,kind='plain',limit=999):
    folder=Path(folder)
    folder.mkdir(exist_ok=False,parents=True)
    cases=manifest(split);frozen=check(split)
    assert split=='dev' or limit>=len(cases)
    if split=='final':assert Path('experiments/lock.json').exists()
    total=[]
    for j,(row,sig) in enumerate(zip(cases,frozen,strict=True)):
        if j>=limit:break
        run=folder/str(j);run.mkdir()
        d,task,goal,keys=build(row,run/'state')
        assert commitment(row,d.capture(),task,goal)==sig
        history=[];steps=[];done=False;invalid=0;first=False
        for i in range(6):
            im=d.capture()
            (run/f'{i}.png').write_bytes(im)
            if kind!='plain':
                from .display import transform
                im=transform(im,kind)
            res=send(im,task,history)
            raw=res['answer'].strip() if res['finish']=='stop' else ''
            p=parse(raw)
            done=raw=='done'
            key=None
            if p:
                key=d.click(*p)
                if i==0:first=key in keys[:-1]
            elif not done:invalid+=1
            history.append(raw if done or p else 'invalid')
            steps.append(dict(**res,xy=p,key=key,image=digest(im)))
            (run/'actions.json').write_text(json.dumps(steps))
            if done:break
        saved=d.readback()==goal
        correct=saved and d.saved and d.state==goal
        total.append(dict(app=row[0],id=j,success=correct and done,done=done,premature=done and not correct,
            saved=saved,invalid=invalid,first=first,steps=len(steps),times=[s['ms'] for s in steps],trajectory=sign([(s['image'],s['answer']) for s in steps])))
        (run/'result.json').write_text(json.dumps(total[-1]))
        close(d)
    assert len(set(t['trajectory'] for t in total))==len(total)
    (folder/'episodes.json').write_text(json.dumps(total))
    print('{}',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:play(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]))
