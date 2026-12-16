from pathlib import Path
import json,collections
A=Path('transfer/out')
refs=[json.loads(r) for r in Path('transfer/experiments/astra02/run/pi/translations.jsonl').read_text().splitlines()]
def read(p):
 r=json.loads(p.read_text())
 assert not r['usage']['prompt_tokens_details']['cached_tokens']
 c=r['choices'][0]
 try:
    z=json.loads(c['message']['content'])
    assert c['finish_reason']=='stop' and isinstance(z,list) and len(z)==3 and all(type(j)==int and -1<=j<=1 for j in z)
    return z
 except (ValueError,TypeError,AssertionError):return None
rows=[]
for i,j in enumerate(refs):
 clean=read(A/f'world{i}_clean/result.json')
 ident=read(A/f'world{i}_identity/result.json')
 for k in range(4):
    p=A/f'world{i}_null{k}.json'
    if not p.exists():continue
    z=read(p)
    rows.append(dict(i=i,k=k,axes=j['axes'],clean=clean,identity=ident,move=z,expected=j['expected'],correct=z==j['expected'],changed=z!=clean,keep=clean==ident))
def score(t):
 return [len(t),sum(j['correct'] for j in t),sum(j['changed'] for j in t),sum(j['move']==None for j in t)]
print('total',score(rows),'filtered',score([j for j in rows if j['keep']]),'multi',score([j for j in rows if j['axes']>=2]))
print('per trial',[score([j for j in rows if j['k']==k]) for k in range(4)])
print('constant',sum(len({str(j['move']) for j in rows if j['i']==i})==1 for i in range(32)))
Path('transfer/nulls.json').write_text(json.dumps(rows,indent=2))
