from pathlib import Path
import hashlib,json,sys,statistics,random,math
sys.path.insert(0,'axis')
import score
load=score.load
N=int(sys.argv[1])
rows=load(Path('tower/details.json'))
a=load(Path('axis/details.json'))
assert len(rows)>=N*10 and len(a)==168
checks=0
for i in range(52):
 p=Path(f'axis/out/img{i}')
 b=load(p/'clean.json')
 chunks=(p/'clean.chunks').read_text().splitlines()
 raw=b''
 pos=0
 for line in chunks:
    j,n,code=map(int,line.split())
    buf=(p/f'{j}.raw').read_bytes()
    assert pos==j and len(buf)==4112*n and code==0
    pos+=n
    raw+=buf[16*n:]
 assert hashlib.sha256(raw).hexdigest()==load(p/'identity.metadata')['sha256']
 assert b['usage']['prompt_tokens']==pos
 for f in list(p.glob('*.json'))+(list(Path(f'tower/out/img{i}').glob('*.json')) if i<N else []):
    z=load(f)
    assert z['id']==b['id'] and z['usage']['prompt_tokens']==pos and z['usage']['prompt_tokens_details']['cached_tokens']==0
    if f.stem in ('id0','identity'):assert z['content']==b['content']
    if 'layer' in z:
        assert list(map(int,f.with_suffix('.receipt').read_text().split()))==[z[k] for k in ('layer','dx','dy','nx','ny')]
    checks+=1
print('integrity',checks)
out={}
for m,mode in zip('xy',['horizontal','vertical']):
 sets={str(l):[r for r in rows if r['axis']==m and r['layer']==l and r['i']<N] for l in (-1,0,9,18,27)}
 sets['merged']=[r for r in a if r['stimulus']==mode and r['i']<N]
 for l,t in sets.items():
    assert [r['i'] for r in t]==list(range(N))
    for r in t:r['shiftmetric']=int(r['moved']<r['stationary'])
    vals={'all':t,'text':[r for r in t if r['label']=='text'],'icon':[r for r in t if r['label']=='icon'],'hit':[r for r in t if r['hit']],'miss':[r for r in t if not r['hit']]}
    out[l+m]={k:score.stats(v) for k,v in vals.items() if v}
    post=sets['merged']
    out[l+m]['same']=sum(r['answer']==z['answer'] for r,z in zip(t,post))
    out[l+m]['post_deviation']=statistics.median(math.dist(r['answer'],z['answer']) for r,z in zip(t,post))
 for l1,l2 in [('-1','0'),('0','9'),('-1','merged')]:
    eff={}
    for r,s in zip(sets[l1],sets[l2],strict=True):
        eff.setdefault(r['app'],[]).append(r['shiftmetric']-s['shiftmetric'])
    vals=[sum(g) for g in eff.values()]
    hist={0:1}
    for v in vals:
        h={}
        for k,n in hist.items():
            for u in [-v,v]:h[k+u]=h.get(k+u,0)+n
        hist=h
    p=sum(n for k,n in hist.items() if abs(k)>=abs(sum(vals)))/sum(hist.values())
    out[l1+'vs'+l2+m]=dict(count=sum(vals),clusters=len(vals),p=p)
    print(m,l1,l2,sum(vals),round(p,7))
Path('tower/check.json').write_text(json.dumps(out,indent=2))
