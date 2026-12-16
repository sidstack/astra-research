from pathlib import Path
import json,math,statistics,itertools
A=Path('focus')
load=lambda f:json.loads(Path(f).read_text())
geom=load('tower/geometry.json')['items']
chosen=load(A/'selected.json')
rows=[]
for i,g in enumerate(geom):
 base=load(A/'out'/('clean_'+str(i))/'result.json')
 assert base['point']==g['point']
 for name in ['identity','chosen0','chosen1','chosen4','control0','control1','control4']:
    d=A/'out'/(name+'_'+str(i))
    if not (d/'result.json').exists():continue
    r=load(d/'result.json')
    assert not r['usage']['prompt_tokens_details']['cached_tokens']
    assert base['id']==r['id']
    if name=='identity':assert r['content']==base['content']
    pos=0
    key='chosen' if not name.startswith('control') else 'control'
    m=int(name[-1]) if name!='identity' else 2
    for p in sorted(d.glob('*.ids'),key=lambda f:int(f.stem)):
        assert int(p.stem)==pos
        rec=(d/(p.stem+'.receipt')).read_text().split()
        assert [int(k) for k in rec[:3]]==chosen[key]+[m] and int(rec[4])*4==p.stat().st_size
        assert float(rec[5])>0
        if pos<r['usage']['prompt_tokens']:assert p.read_bytes()==(A/'out'/('clean_'+str(i))/p.name).read_bytes()
        pos+=int(rec[4])
    assert pos>=r['usage']['total_tokens']-1
    rows.append(dict(i=i,app=g['app'],arm=name,hit=int(r['hit']),base=int(g['hit']),change=int(r['hit'])-int(g['hit']),label=g['label'],far=g['distance']>30,point=r['point'],moved=r['point']!=g['point'],distance_change=(math.dist(r['point'],g['target']) if r['point'] else math.sqrt(2)*1000)-g['distance']))
def summarize(t):
 return dict(n=len(t),before=sum(j['base'] for j in t),after=sum(j['hit'] for j in t),won=[j['i'] for j in t if j['change']==1],lost=[j['i'] for j in t if j['change']==-1],moved=sum(j['moved'] for j in t),median=statistics.median(j['distance_change'] for j in t),far_delta=sum(j['change'] for j in t if j['far']),text_losses=sum(j['change']==-1 and j['label']=='text' for j in t))
out={}
for name in sorted({j['arm'] for j in rows}):
 t=[j for j in rows if j['arm']==name]
 sets=[t,[j for j in t if j['i']<26],[j for j in t if j['i']>=26]]
 out[name]=[summarize(v) for v in sets if v]
 print(name,out[name][0])
(A/'grade.json').write_text(json.dumps(out,indent=2))
(A/'paired.json').write_text(json.dumps(rows,indent=2))
