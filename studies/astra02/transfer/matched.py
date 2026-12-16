from pathlib import Path
import json,statistics,collections,sys
root=Path('transfer')
A=root/'out'
refs=[json.loads(r) for r in (root/'experiments/astra02/run/pi/translations.jsonl').read_text().splitlines()]
names=['clean','identity']+[k+str(m) for k in ['chosen','control'] for m in [0,1,4]]
chosen=json.loads(Path('focus/selected.json').read_text())
rows=[];mismatch=[];incomplete=[]
for i,ref in enumerate(refs):
 if not all((A/f'world{i}_{k}'/'result.json').exists() for k in names[:2]):
    incomplete.append(i);continue
 pair=[json.loads((A/f'world{i}_{k}'/'result.json').read_text())['choices'][0]['message']['content'] for k in names[:2]]
 if pair[0]!=pair[1]:
    mismatch.append([i,pair]);continue
 if not all((A/f'world{i}_{k}'/'result.json').exists() for k in names):
    incomplete.append(i);continue
 for name in names:
    d=A/f'world{i}_{name}'
    if not (d/'result.json').exists():continue
    r=json.loads((d/'result.json').read_text())
    c=r['choices'][0]
    assert not r['usage']['prompt_tokens_details']['cached_tokens']
    assert r['usage']['prompt_tokens']==ref['usage']['prompt_tokens']
    raw=c['message']['content']
    if name=='clean':clean=raw
    if name=='identity':assert clean==raw
    n=0
    for f in sorted(d.glob('*.ids'),key=lambda p:int(p.stem)):
        assert n==int(f.stem)
        if n<r['usage']['prompt_tokens']:
            assert f.read_bytes()==(A/f'world{i}_clean'/f.name).read_bytes()
        if name!='clean':
            rec=f.with_suffix('.receipt').read_text().split()
            target=chosen['control' if name.startswith('control') else 'chosen']
            assert list(map(int,rec[:3]))==target+[2 if name=='identity' else int(name[-1])]
            assert int(rec[4])*4==f.stat().st_size
        n+=f.stat().st_size//4
    assert n>=r['usage']['total_tokens']-1
    try:
        z=json.loads(raw)
        assert c['finish_reason']=='stop' and isinstance(z,list) and len(z)==3 and all(type(u)==int and abs(u)<=1 for u in z)
    except (ValueError,TypeError,AssertionError):z=None
    t=ref['expected']
    rows.append(dict(i=i,arm=name,axes=ref['axes'],raw=raw,move=z,expected=t,hit=z==t,components=sum(u==v for u,v in zip(z,t)) if z else 0,nonzero=sum(map(abs,z)) if z else -1,same=raw==clean,mtp=raw==ref['raw']))
def score(t):
 return dict(n=len(t),valid=sum(j['move']!=None for j in t),correct=sum(j['hit'] for j in t),matched=sum(j['components'] for j in t),changed=[j['i'] for j in t if not j['same']],n_pred=dict(collections.Counter(j['nonzero'] for j in t)),mtp=sum(j['mtp'] for j in t))
out={'mismatch':mismatch,'incomplete':incomplete}
print('mismatch',len(mismatch),'incomplete',incomplete)
for name in names:
 t=[j for j in rows if j['arm']==name]
 out[name]=dict(all=score(t),multi=score([j for j in t if j['axes']>=2]),single=score([j for j in t if j['axes']==1]),zero=score([j for j in t if j['axes']==0]))
 print(name,out[name]['all']['n'],out[name]['all']['correct'],out[name]['all']['matched'],out[name]['multi']['correct'],out[name]['multi']['n_pred'],out[name]['all']['changed'])
(root/'paired.json').write_text(json.dumps(rows,indent=2))
(root/'grade.json').write_text(json.dumps(out,indent=2))
