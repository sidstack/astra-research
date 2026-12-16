from pathlib import Path
import json,collections,itertools,math,statistics
z=json.loads(Path('repeat/report.json').read_text())
def summarize(t):
 return dict(total=len(t),invalid=sum(r['pred']==None for r in t),hits=sum(r['correct'] for r in t),zero=sum(r['zero'] for r in t),predicted_axes=dict(collections.Counter(sum(map(abs,r['pred'])) for r in t if r['pred'])),components=sum(sum(x==y for x,y in zip(r['pred'],r['target'])) for r in t if r['pred']),distinct_per_scene=statistics.mean(len({str(r['pred']) for r in t if r['i']==i}) for i in set(r['i'] for r in t)))
def signflip(x):
 dist={0:1}
 for a in x:
    d=collections.Counter()
    for b,n in dist.items():d[a+b]+=n;d[b-a]+=n
    dist=d
 return sum(n for k,n in dist.items() if abs(k)>=abs(sum(x)))/sum(dist.values())
out={}
for key,axes in [('all',[0,1,2,3]),('nonzero',[1,2,3]),('multi',[2,3])]:
 a,b=([r for r in z[arm]['world'] if r['axes'] in axes] for arm in ('ctrl','shared'))
 d={}
 for c,s in zip(a,b,strict=True):
    assert (c['i'],c['k'])==(s['i'],s['k'])
    d[c['i']]=d.get(c['i'],0)+int(s['correct'])-int(c['correct'])
 out[key]=dict(ctrl=summarize(a),shared=summarize(b),differences=d,p=signflip(list(d.values())))
 print(key,[(u['hits'],u['total'],u['zero'],u['components']) for u in [out[key]['ctrl'],out[key]['shared']]],out[key]['p'])
Path('repeat/world.json').write_text(json.dumps(out,indent=2))
