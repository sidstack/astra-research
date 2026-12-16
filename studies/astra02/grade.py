from pathlib import Path
import json,statistics,sys,math
sys.path.insert(0,'experiments/astra')
import geometry
R=Path('traces/results')
def rows(arm,k):return list(map(json.loads,(R/f'{arm}-{k}.jsonl').read_text().splitlines()))
def draw(t):
 w,h=t['w'],t['h']
 kind,_,n,ratio=next(v for v in geometry.targets if v[0]==t['kind'])
 try:
    coords=json.loads(t['content']) if t['finish']=='stop' else []
    path=[(x,y) if t['unit']=='pixels' else (round(x*(w-1)/1000),round(y*(h-1)/1000)) for x,y in coords]
    if any(type(x)!=int or type(y)!=int or not (0<=x<w and 0<=y<h) for x,y in path):path=[]
 except (TypeError,ValueError,OverflowError):path=[]
 return geometry.score(path,w,h,kind,n,ratio)[0]
def grade(a):
 result={}
 times={}
 for k,key,n in [('ground','hit',52),('views','passed',5),('text','passed',6),('draw','hit',48)]:
    r=rows(a,k)
    assert len(r)==n
    assert all('error_type' not in z for z in r)
    times[k]=statistics.median(z['ms'] for z in r)
    if k=='draw':
        for u in ['pixels','normalized']:
            result[u]=[draw(t) for t in r if t['unit']==u]
    else:result[k]=[v[key] for v in r]
 result['motion']=[]
 for j in range(0,24,3):
    for k in (1,2):
        for i,h in [(j+k,j),(j,j+k)]:
            row=json.loads((R.parent/'astra02'/f'stock{a}_{i}_{h}'/'output.json').read_text())
            c=row['choices'][0]
            result['motion'].append(c['finish_reason']=='stop' and c['message']['content'].strip().lower().rstrip('.')==('red' if k==1 else 'blue'))
 result['rescue']=[result['motion'][24]]
 return result,times
def comparison(arm,base):
 now,times=grade(arm)
 out={}
 for k,u in now.items():
    v=base[k]
    gain=[j for j,(a,b) in enumerate(zip(u,v)) if a and not b]
    loss=[j for j,(a,b) in enumerate(zip(u,v)) if b and not a]
    n=len(gain)+len(loss)
    p=min(1,2*sum(math.comb(n,k) for k in range(min(len(gain),len(loss))+1))/2**n)
    out[k]=dict(n=len(u),hit=sum(u),gain=gain,loss=loss,p=p)
 return dict(scores=out,median_ms=times)
if __name__=='__main__':
 base,_=grade('ctrl')
 out={}
 for arm in ['ctrl','delta','neighbor','rank','protected','ablate','shared']:
    path=R/f'{arm}-ground.jsonl'
    if not path.exists() or len(rows(arm,'ground'))<52:continue
    out[arm]=comparison(arm,base)
    print(arm,{k:r['hit'] for k,r in out[arm]['scores'].items()})
 Path('run/grades.json').write_text(json.dumps(out,indent=2))
