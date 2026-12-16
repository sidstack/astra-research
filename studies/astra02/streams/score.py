import collections
from pathlib import Path
import json,itertools,statistics,struct,math,sys
A=Path('streams/out/astra02')
def val(t):
 b=(A/t/'40.logits').read_bytes()
 z=json.loads((A/t/'output.json').read_text())
 assert not z['usage']['prompt_tokens_details']['cached_tokens'] and len(b)==993280
 c=z['choices'][0]
 def l(k):return struct.unpack_from('<f',b,k*4)[0]
 def pair(i,j):
    x,y=l(i),l(j)
    return max(x,y)+math.log1p(math.exp(-abs(x-y)))
 return dict(margin=pair(1114,2438)-pair(11855,6105),answer=c['message']['content'].strip().lower().rstrip('.'))
def one(m,t,d,i,j):
 a=[val(f'{m}{i}_{j}_{k}') for k in range(17)]
 for k,ref in ((0,t),(15,d)):
    for site in ('40.logits','tokens'):
        assert (A/f'{m}{i}_{j}_{k}'/site).read_bytes()==(A/ref/site).read_bytes()
 for k in range(17):
    f=A/f'{m}{i}_{j}_{k}'
    x=(A/t/'40.streams').read_bytes()
    y=(A/d/'40.streams').read_bytes()
    assert (f/'40.streams').read_bytes()==x
    if k<16:assert (f/'40.streams.in').read_bytes()==b''.join((y if k>>h&1 else x)[h*4096:(h+1)*4096] for h in range(4))
 z=[v['margin'] for v in a]
 phi=[sum((z[r|1<<k]-z[r])/(4*math.comb(3,r.bit_count())) for r in range(16) if not (r>>k&1)) for k in range(4)]
 delta=z[15]-z[0]
 assert abs(sum(phi)-delta)<1e-6
 single=[z[1<<k]-z[0] for k in range(4)]
 share=[abs(x)/sum(map(abs,phi)) for x in phi]
 return dict(i=i,j=j,pose=min(i,j)//3,m=m,start=t,end=d,margin=z,choices=[v['answer'] for v in a],phi=phi,share=share,delta=delta,single=single,nonadd=delta-sum(single),shuffled=z[16]-z[0])
rows=[]
for b in range(0,24,3):
 for i,j,u,v in [(b+2,b,b+1,b),(b,b+2,b,b+1)]:
    rows.append(one('sm',f'sp{i}_{j}',f'sp{u}_{v}',i,j))
 if 'both' in sys.argv:
    for k in (1,2):
        for i,j in [(b+k,b),(b,b+k)]:
            rows.append(one('sc',f'sb{i}_{j}',f'sp{i}_{j}',i,j))
out={}
for m in set(r['m'] for r in rows):
 g=[r for r in rows if r['m']==m]
 out[m]={}
 for split,jobs in [('early',[r for r in g if r['pose']<4]),('late',[r for r in g if r['pose']>=4]),('all',g)]:
    avg=lambda k:[round(statistics.mean(r[k][h] for r in jobs),5) for h in range(4)]
    z=dict(n=len(jobs),signed=avg('phi'),absolute_share=avg('share'),mean=statistics.mean(r['delta'] for r in jobs),median_abs_interaction=statistics.median(abs(r['nonadd']) for r in jobs),flipped=[sum(r['choices'][1<<h]!=r['choices'][0] for r in jobs) for h in range(4)],shuffled=collections.Counter(r['choices'][16] for r in jobs))
    out[m][split]=z
    print(m,split,z['absolute_share'],z['signed'],z['flipped'])
Path('streams/paired.json').write_text(json.dumps(rows,indent=2))
Path('streams/report.json').write_text(json.dumps(out,indent=2))
