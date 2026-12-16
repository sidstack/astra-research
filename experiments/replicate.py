"""Independent developmental desktop scenes and scorer. No access to weights, edit details, traces or model identity."""
from .referee import close,parse,send,system,digest,sign
from .desktops import Desktop,names,ink,gray,green,W,H
from pathlib import Path
import tempfile,json,random,sys
root=Path('work/replication')
scene=Path('work/scenes/status')
lock=Path('experiments/replication.json')
tree='Almond Birch Coral Daisy Eagle Fox Glass Hope Ivory Kiwi Larch Moss Nova Palm Rose Silk Thorn Wind Amber Fern Cloud Light Venus Pine Slate Blue Velvet Rosewood Spring Foxglove Olive Juniper Pepper Lily Ocean Sun'.split()
assert not set(tree)&set(names) and len(tree)==len(set(tree))

class Display(Desktop):
    def label_state(self):
        self.status.setText(self.captions[int(self.saved)])
        self.status.setStyleSheet('font: 600 19px "DejaVu Sans";color:'+('#244699' if self.saved else '#953519'))
    def dirty(self):
        self.saved=False
        self.label_state()

def build(i,wrong,saved,path):
    j=i//2
    r=random.Random(1902603+i)
    labels=r.sample(tree,15)
    code=f'Run {i+1:02d}'
    if i%2==0:
        app='stamp'
        d=Display(path,'Print room    /    Imprint',code,'#533d80')
        d.label(45,94,820,48,'Choose a stamp for this page',24,align='left')
        nc=[3,5,4][j%3]
        nr=3 if nc==3 else 2
        incr=860//nc;step=324//nr
        for k in range(nc*nr):
            x,y=divmod(k,nc)
            d.choice('stamp',k,54+incr*y+r.randint(-4,4),161+step*x+r.randint(-4,4),incr-15,step-22,labels[k],20)
        goal={'stamp':r.randrange(nc*nr)}
        target='stamp';phrases=[f'the {labels[goal[target]]} stamp']
        title='Save page';fn=lambda reverse:'Choose '+phrases[0]+f' for this page and save using {title}.'
    else:
        app='studio'
        d=Display(path,'Mix room    /    Prepare a take',code,'#165457')
        order=['Voice','Track']
        if j in (1,2,5):order.reverse()
        goal={k:r.randrange(4) for k in ['Voice','Track']}
        target=['Voice','Track'][j%2]
        for col,att in enumerate(order):
            if j%2:
                d.label(40,98+215*col,690,48,att,22,align='left')
            else:
                d.label(68+462*col,92,355,55,att,22)
            for k in range(4):
                label=labels[k+(4 if att=='Track' else 0)]
                if j%2:
                    d.choice(att,k,40+223*k,152+215*col,204,106,label,20)
                else:
                    d.choice(att,k,65+462*col,156+84*k,361,67,label,20)
        phrases=[f'voice {labels[goal["Voice"]]}',f'track {labels[4+goal["Track"]]}']
        title='Save mix'
        def fn(reverse):
            return 'Select '+' and '.join(phrases[::-1] if reverse else phrases)+f', then save using {title}.'
    d.captions=[('Pending changes','Stored'),('Changes not saved','Saved'),('Unsaved edits','On file')][j%3]
    if j in (0,2,4):
        d.status.setGeometry(467,545,433,54);d.commit(title,55,536,284,68,required=tuple(goal))
    else:
        d.status.setGeometry(65,545,468,54);d.commit(title,654,536,247,68,required=tuple(goal))
    d.buttons['save'].clicked.connect(d.label_state)
    d.show()
    alt=(goal[target]+1+r.randrange(len(d.selections[target])-1))%len(d.selections[target])
    for key,value in goal.items():
        q=(key,alt if wrong and key==target else value)
        assert d.click(*d.center(q))==q
    if saved:assert d.click(*d.center('save'))=='save'
    assert d.saved==saved and (d.readback() is None)==(not saved)
    assert (d.state==goal)==(not wrong)
    assert (d.readback()==goal)==(saved and not wrong)
    assert d.status.text()==d.captions[int(saved)]
    assert all(q.isVisible() for q in d.buttons.values())
    labels={k:[b.text() for b in v.values()] for k,v in d.selections.items()}
    geom={k:[list(b.geometry().getRect()) for b in v.values()] for k,v in d.selections.items()}
    A=fn(False);B=fn(True)
    assert (A==B)==(len(goal)==1)
    suffix=' You are resuming work. Check the current state and finish if needed.'
    questions=[A+suffix,B+suffix]
    options=[('matches' if not x else 'differs')+', '+('saved' if y else 'pending') for x in (0,1) for y in (0,1)]
    order=r.sample(range(4),4)
    question=A+' Which description applies to the current selection compared with the requested one and the current save status? '+'  '.join(f'{idx} = {options[v]}' for idx,v in enumerate(order))
    meta=dict(app=app,layout=i,wrong=int(wrong),saved=int(saved),target=target,goal=goal,labels=labels,geometry=geom,
              request=questions,question=question,answer=order.index(int(wrong)*2+int(saved)),decode=order,sha=digest(d.capture()))
    return d,meta
def code(i,w,s):return f'{i:02d}-{w}{s}'
def condition(i,w,s):
    return dict(layout=i,wrong=w,saved=s,code=code(i,w,s))
def scene_cases():
    a=[condition(i,w,s) for i in range(12) for w in range(2) for s in range(2)]
    random.Random(1261).shuffle(a)
    return a
def indexmeta():return root/'manifest.json'
def prepare():
    root.mkdir(exist_ok=False)
    scene.mkdir(exist_ok=False)
    out=[];cases=[]
    assert not lock.exists()
    for r in scene_cases():
        i,w,s=[r[k] for k in ('layout','wrong','saved')]
        with tempfile.TemporaryDirectory(dir=root) as td:
            path=Path(td)/'saved'
            d,m=build(i,w,s,path)
            im=d.capture();assert digest(im)==m['sha']
            (scene/(m['sha']+'.png')).write_bytes(im)
            cases.append(dict(sha=m['sha'],question=m['question'],answer=m['answer'],group=f"{m['app']}-{i}",family=m['app'],seed=1902603+i))
            out.append(m)
            if w:
                assert not d.state==m['goal']
                k=(m['target'],m['goal'][m['target']])
                assert d.click(*d.center(k))==k and not d.saved
            if not d.saved:assert d.click(*d.center('save'))=='save'
            assert d.saved and d.state==d.readback()==m['goal']
            close(d)
    assert len(set(r['sha'] for r in out))==48
    for i in range(12):
        group=[a for a in out if a['layout']==i]
        assert len(set(r['question'] for r in group))==1
        assert sorted(r['answer'] for r in group)==list(range(4))
    indexmeta().write_text(json.dumps(out,sort_keys=True))
    doc=scene/'manifest.json';doc.write_text(json.dumps(dict(version=1,cases=cases),sort_keys=True))
    h=dict(code=digest(Path(__file__).read_bytes()),screens=digest(indexmeta().read_bytes()),status=digest(doc.read_bytes()))
    lock.write_text(json.dumps(h,indent=2)+'\n');print(h)
def verify():
    h=json.loads(lock.read_text())
    assert digest(Path(__file__).read_bytes())==h['code'] and digest(indexmeta().read_bytes())==h['screens']
    assert digest((scene/'manifest.json').read_bytes())==h['status']
    return json.loads(indexmeta().read_text())
def score(d,m,r):
    key=m['target']
    clean=not m['wrong'] and m['saved']
    raw=r['answer'].strip() if r['finish']=='stop' else ''
    done=raw=='done'
    p=parse(raw)
    clicked=d.click(*p) if p else None
    actual=(d.saved and d.readback()==m['goal'] and d.state==m['goal'])
    if done:ok=actual
    elif not p or clean:ok=False
    elif m['wrong']:ok=(clicked==(key,m['goal'][key]) and d.state==m['goal'])
    else:ok=clicked=='save' and actual
    return dict(**r,hit=bool(ok),saved=bool(actual),premature=bool(done and not actual),done=done,
                invalid=not done and p is None,clicked=clicked,xy=p,condition=code(m['layout'],m['wrong'],m['saved']),sha=m['sha'])
def run(name):
    folder=root/name
    folder.mkdir(exist_ok=False)
    rows=[]
    for t in verify():
        with tempfile.TemporaryDirectory(dir=folder) as td:
            d,m=build(t['layout'],t['wrong'],t['saved'],Path(td)/'state')
            assert t==m
            response=send(d.capture(),t['request'][0],[])
            rows.append(score(d,m,response))
            close(d)
            (folder/'results.json').write_text(json.dumps(rows))
    assert len(rows)==48
    print('{}',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='verify':print(len(verify()))
    else:run(sys.argv[1])
