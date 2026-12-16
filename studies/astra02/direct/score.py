from grade import *
B=Path('direct/out')
D=B/'direct'
def readrows(p):return list(map(json.loads,p.read_text().splitlines()))
def check(t,m,u):
 rec=[s.split() for s in (D/(t+'.receipt')).read_text().splitlines()]
 assert all(int(a)==m and math.isfinite(float(z)) and float(z)>=0 for a,b,c,z in rec)
 assert sum(int(c) for a,b,c,z in rec)>=u['prompt_tokens']
 assert not u['prompt_tokens_details']['cached_tokens']
out={}
load=lambda p:json.loads(p.read_text())
for m in range(3):
 z={};out[m]=z
 for family,n in [('cam',24),('alt',36)]:
    r=[]
    for j in range(0,n,3):
        for k in (1,2):
            for a,b in [(j+k,j),(j,j+k)]:
                tag=f'dir{family}{m}_{a}_{b}'
                q=load(B/'astra02'/tag/'output.json')
                check(tag,m,q['usage'])
                txt=q['choices'][0]['message']['content']
                def get(name):
                    p=Path('traces/astra02')/f'stock{name}_{a}_{b}' if family=='cam' else Path('repeat/out/astra02')/f'counter{name}_{a}_{b}'
                    return load(p/'output.json')['choices'][0]['message']['content']
                if m==0:assert txt==get('ctrl')
                r.append(dict(i=a,j=b,answer=txt,hit=txt.strip().lower().rstrip('.')==('red' if k==1 else 'blue'),ctrl=get('ctrl'),shared=get('shared')))
    z[family]=r
    print(m,family,sum(v['hit'] for v in r),[(v['i'],v['j']) for v in r if not v['hit']])
 if (D/f'{m}-text.jsonl').exists():
    a=readrows(D/f'{m}-draw.jsonl')
    b=readrows(D/f'{m}-text.jsonl')
    assert len(a)==2 and len(b)==6
    for k,v in enumerate(a):check(f'drawing{m}_{k}',m,v['usage'])
    for k,v in enumerate(b):check(f'text{m}_{k}',m,v['usage'])
    z['drawing']=[draw(t) for t in a]
    z['text']=[t['passed'] for t in b]
    print(m,z['drawing'],z['text'])
 if (D/f'{m}-ground.jsonl').exists():
    t=readrows(D/f'{m}-ground.jsonl')
    if len(t)!=52:continue
    for i,v in enumerate(t):check(f'screen{m}_{i}',m,v['usage'])
    z['ground']=dict(hits=sum(v['hit'] for v in t),**{name:[i for i,(x,y) in enumerate(zip(t,rows(name,'ground'),strict=True)) if x['point']!=y['point']] for name in ['ctrl','shared']})
    print(m,z['ground'])
Path('direct/report.json').write_text(json.dumps(out,indent=2))
