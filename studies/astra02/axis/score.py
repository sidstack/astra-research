from pathlib import Path
import json,statistics,math,random
def load(p):return json.loads(p.read_text())
def dist(a,b):return (a-b+500)%1000-500
def axis(i,m):
 d=Path('axis/out')/f'img{i}'
 c=load(d/'clean.json');z=load(d/(m+'.json'));meta=load(d/(m+'.metadata'))
 assert c['point']==load(d/'identity.json')['point']
 sh=[1000*meta[k]/meta[n] for k,n in [('dx','nx'),('dy','ny')]]
 delta=[dist(a,b) for a,b in zip(z['point'],c['point'])]
 a=int(m=='vertical')
 return dict(i=i,app=c['app'],label=c['kind'],hit=c['hit'],baseline=c['point'],answer=z['point'],stimulus=m,shift=sh,delta=delta,stationary=math.hypot(*delta),moved=math.hypot(*(dist(x,y) for x,y in zip(delta,sh))),ratio=delta[a]/sh[a] if sh[a]!=0 else 0,cross=abs(delta[1-a]),aligned=sh[a]*delta[a]>0)
def stats(rows):
 median=lambda k:round(statistics.median(r[k] for r in rows),4)
 n=len(rows)
 groups={}
 for r in rows:groups.setdefault(r['app'],[]).append(r['ratio'])
 rng=random.Random(119)
 boots=sorted(statistics.median(v for a in rng.choices(list(groups),k=len(groups)) for v in groups[a]) for _ in range(2000))
 return dict(n=n,apps=len(groups),ratio=median('ratio'),cluster_interval=[round(boots[i],3) for i in [49,1949]],stationary=median('stationary'),moved=median('moved'),cross=median('cross'),aligned=sum(r['aligned'] for r in rows),closer=sum(r['moved']<r['stationary'] for r in rows))
if __name__=='__main__':
 out={};allrows=[]
 for m in ['horizontal','vertical','permute','small']:
    rows=[axis(i,m) for i in range(12 if m=='small' else 52) if (Path('axis/out')/f'img{i}'/(m+'.metadata')).exists()]
    if not rows:continue
    allrows+=rows
    out[m]=dict(all=stats(rows),hits=stats([r for r in rows if r['hit']]),misses=stats([r for r in rows if not r['hit']]))
    print(m,out[m]['all'])
 Path('axis/summary.json').write_text(json.dumps(out,indent=2))
 Path('axis/details.json').write_text(json.dumps(allrows,indent=2))
