import json,sys,math,statistics,collections
from pathlib import Path
import grade
load=lambda f:json.loads(Path(f).read_text())
A=Path('repeat/out')
B=A/'repeat'
refs=[json.loads(r) for r in Path('transfer/experiments/astra02/run/pi/translations.jsonl').read_text().splitlines()]
def rows(f):return [json.loads(r) for r in f.read_text().splitlines()]
out={}
for name in sys.argv[1:]:
 d=B/name
 sha=load(B/(name+'.json'))['sha256']
 assert sha==load('repeat/locked.json')['checks'][name]
 original='ctrl' if name=='restore' else name
 log=(A/name/'runtime.log').read_text()
 assert '/tmp/astra.rad' in log and '/tmp/home/' not in log and '/tmp/v2/' not in log
 z={'hash':sha}
 out[name]=z
 for i,j in [(0,1),(0,2),(19,18),(20,18)]:
    m='red' if (i+j)%3==1 else 'blue'
    def label(p):
        c=load(p)['choices'][0]
        return c['finish_reason']=='stop' and c['message']['content'].strip().lower().rstrip('.')==m
    z[f'move{i}_{j}']=[label(Path(f'traces/astra02/stock{original}_{i}_{j}/output.json'))]+[label(A/f'astra02/stockrep{name}_{k}_{i}_{j}/output.json') for k in range(3)]
 for i in [7,28]:
    z[f'draw{i}']=[grade.draw(grade.rows(original,'draw')[i])]+[grade.draw(r) for r in rows(d/'draw.jsonl') if r['i']==i]
    assert len(z[f'draw{i}'])==4
 text=[grade.rows(original,'text')]+[rows(d/f'{k}-text.jsonl') for k in range(3)]
 z['text']=[[int(r['passed']) for r in a] for a in text]
 z['tool']=[a[3] for a in z['text']]
 ground=rows(d/'ground.jsonl')
 old=grade.rows(original,'ground')
 assert all(r['id']==old[r['i']]['id'] for r in ground)
 z['ground']=dict(n=len(ground),hits=sum(r['hit'] for r in ground),different=[r['i'] for r in ground if r['point']!=old[r['i']]['point']],flips=[r['i'] for r in ground if r['hit']!=old[r['i']]['hit']])
 print(name,{k:''.join(str(int(x)) for x in v) for k,v in z.items() if k.startswith(('move','draw','tool'))},z['ground'])
 if not (d/'world.jsonl').exists():continue
 olddraw=grade.rows(original,'draw')
 draws=[r for r in rows(d/'draw.jsonl') if r['k']==0]
 assert len(draws)==48
 z['drawing']=dict(hits=sum(grade.draw(r) for r in draws),flips=[r['i'] for r in draws if grade.draw(r)!=grade.draw(olddraw[r['i']])])
 trials=[]
 for r in rows(d/'world.jsonl'):
    c=r['choices'][0];ref=refs[r['i']]
    assert r['usage']['prompt_tokens']==ref['usage']['prompt_tokens']
    try:
        v=json.loads(c['message']['content'])
        assert c['finish_reason']=='stop' and isinstance(v,list) and len(v)==3 and all(type(j)==int and -1<=j<=1 for j in v)
    except (ValueError,AssertionError,TypeError):v=None
    trials.append(dict(i=r['i'],k=r['k'],axes=ref['axes'],target=ref['expected'],pred=v,correct=v==ref['expected'],zero=v==[0,0,0]))
 assert len(set((r['i'],r['k']) for r in trials))==128
 z['world']=trials
 z['by_axes']={a:[sum(r['correct'] for r in trials if r['axes']==a and r['k']==k) for k in range(4)] for a in range(4)}
 print(z['drawing'],z['by_axes'])
Path('repeat/report.json').write_text(json.dumps(out,indent=2))
