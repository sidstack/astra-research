from pathlib import Path
import json,sys,statistics,math
sys.path.insert(0,'axis')
from score import load,dist,stats
results={};allrows=[]
for l in [-1,0,9,18,27]:
 for m in ['x','y']:
    rows=[]
    for i in range(52):
        p=Path('tower/out')/('img'+str(i))/(m+str(l)+'.json')
        if not p.exists():continue
        z=load(p)
        a=int(m=='y')
        old=Path('axis/out')/('img'+str(i))
        c=load(old/'clean.json')
        assert c['point']==load(p.parent/'id0.json')['point']
        e=load(old/('vertical.json' if a else 'horizontal.json'))
        sh=[1000*z[k]/z[n] for k,n in [('dx','nx'),('dy','ny')]]
        delta=[dist(b,v) for b,v in zip(z['point'],c['point'])]
        rows.append(dict(i=i,layer=l,axis=m,app=c['app'],label=c['kind'],hit=c['hit'],baseline=c['point'],answer=z['point'],shift=sh,delta=delta,stationary=math.hypot(*delta),moved=math.hypot(*(dist(x,y) for x,y in zip(delta,sh))),ratio=delta[a]/sh[a],cross=abs(delta[1-a]),aligned=sh[a]*delta[a]>0,post_equal=e['point']==z['point']))
    if not rows:continue
    allrows+=rows
    s=stats(rows)
    results[str(l)+m]=dict(all=s,post_equal=sum(r['post_equal'] for r in rows))
    print(l,m,len(rows),s['ratio'],s['cluster_interval'],s['stationary'],s['moved'],s['closer'],results[str(l)+m]['post_equal'])
Path('tower/summary.json').write_text(json.dumps(results,indent=2))
Path('tower/details.json').write_text(json.dumps(allrows,indent=2))
