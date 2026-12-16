from grade import *
import struct,random
A=Path('nulls/out')
D=A/'nulls'
out=[]
for k in range(32):
 u=Path('direct/direction').read_bytes()[:8192]
 v=list(struct.unpack('<2048f',u));random.Random(81231+k).shuffle(v)
 assert (D/f'{k}.vector').read_bytes()==u+struct.pack('<2048f',*v)
 z={'seed':81231+k}
 def check(tag,r):
    assert not r['usage']['prompt_tokens_details']['cached_tokens']
    receipt=[l.split() for l in (D/(tag+'.receipt')).read_text().splitlines()]
    assert sum(int(c) for a,b,c,d in receipt)>=r['usage']['prompt_tokens']
    assert all(int(a)==2 and math.isfinite(float(d)) for a,b,c,d in receipt)
 for a,b in [(0,1),(0,2),(19,18),(20,18)]:
    tag=f'null{k}_{a}_{b}'
    r=json.loads((A/'astra02'/tag/'output.json').read_text());check(tag,r)
    c=r['choices'][0]
    z[f'm{a}_{b}']=int(c['finish_reason']=='stop' and c['message']['content'].strip().lower().rstrip('.')==('red' if (a+b)%3==1 else 'blue'))
 c=0
 for label,n in [('draw',2),('text',6)]:
    t=[json.loads(line) for line in (D/f'{k}-{label}.jsonl').read_text().splitlines()]
    assert len(t)==n
    for i,r in enumerate(t):
        check(f'n{k}r{c}',r);c+=1
        if label=='draw':z['d'+str(r['i'])]=int(draw(r))
        else:z['txt'+str(i)]=int(r['passed'])
 z['both']=z['m0_1']*z['m19_18']
 z['joint']=z['both']*z['d28']*z['d7']*z['m0_2']*z['m20_18']
 out.append(z)
print({k:sum(r[k] for r in out) for k in out[0] if k!='seed'})
Path('nulls/report.json').write_text(json.dumps(out,indent=2))
