from pathlib import Path
import statistics
exec(Path('digits/score.py').read_text().split('def score(r)')[0])
A=Path('coalition/out/astra02')
out=[]
for k in jobs:
 t='dspi'+k;d='dsbase'+k
 if not (A/t/'response').is_file():
    stock=Path('digits/traces/astra02')
    assert tok(json.loads((stock/('pi'+k)/'response').read_text()))==tok(json.loads((stock/('base'+k)/'response').read_text()))
    continue
 a,b=result(t),result(d)
 p=a['pos']
 assert tok(a)[:p]==tok(b)[:p]
 x,y=tok(a)[p],tok(b)[p]
 assert x!=y
 z=[];answers=[];grades=[]
 for mask in range(17):
    m=f'dsx{k}_{mask}'
    r=result(m)
    assert tok(r)[:p]==tok(a)[:p]
    l=read(m,'40.logits')
    if mask in (0,15):assert l==read(t if not mask else d,'40.logits')
    z.append(struct.unpack_from('<f',l,y*4)[0]-struct.unpack_from('<f',l,x*4)[0])
    answers.append(tok(r)[p]);grades.append(grade(r))
 phi=[sum((z[r|1<<j]-z[r])/(4*math.comb(3,r.bit_count())) for r in range(16) if not (r>>j&1)) for j in range(4)]
 assert abs(sum(phi)-z[15]+z[0])<1e-5
 share=[abs(v)/sum(map(abs,phi)) for v in phi]
 out.append(dict(job=k,first=p,a=x,b=y,z=z,phi=phi,share=share,decisions=answers,grades=grades,initial=grade(a),donor=grade(b),full=grades[15]))
assert len(out)==11
for key in 'dg':
 g=[r for r in out if r['job'][0]==key]
 print(key,len(g),[round(statistics.mean(r['share'][j] for r in g),4) for j in range(4)])
 print('initial donor full',[(r['job'],int(r['initial']),int(r['donor']),int(r['full'])) for r in g])
Path('coalition/paired.json').write_text(json.dumps(out,indent=2))
