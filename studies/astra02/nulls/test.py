from probe import *
import random,math
sys.path.insert(0,'/tmp/experiments/astra')
import ground,regress
D=Path('direct');Z=Path('nulls')
regress.E=Z
def start():
 assert not (D/'arm').exists() and not (D/'receipt').exists()
 (D/'arm').write_text("2")
def finish(tag,u):
 (D/'arm').unlink()
 lines=[l.split() for l in (D/'receipt').read_text().splitlines()]
 assert sum(int(c) for a,b,c,z in lines)>=u['prompt_tokens']
 assert all(int(a)==2 and math.isfinite(float(z)) for a,b,c,z in lines)
 (D/'receipt').rename(Z/(tag+'.receipt'))
def send(body,router=False):
 global cnt
 request('/reset_prefix_cache',{})
 start()
 r=json.loads(request('/v1/chat/completions',body))
 finish(f'n{k}r{cnt}',r['usage'])
 cnt+=1
 return r
regress.send=send
original=(D/'direction').read_bytes()
assert len(original)==16384
try:
 for k in range(32):
    u=list(struct.unpack('<2048f',original[:8192]))
    random.Random(81231+k).shuffle(u)
    z=original[:8192]+struct.pack('<2048f',*u)
    (Z/f'{k}.vector').write_bytes(z)
    (D/'direction').write_bytes(z)
    for i,j in [(0,1),(0,2),(19,18),(20,18)]:
        tag=f'null{k}_{i}_{j}'
        start()
        trial(tag,i,j,tap=False)
        finish(tag,json.loads((A/tag/'output.json').read_text())['usage'])
    cnt=0
    with open(Z/f'{k}-draw.jsonl','x') as f:
        for i in (7,28):
            t=json.load(open('boards.json'))[i]
            r=send(t.pop('body'))
            print(json.dumps(dict(**t,i=i,usage=r['usage'],finish=r['choices'][0]['finish_reason'],content=r['choices'][0]['message']['content'])),file=f)
    regress.check(str(k))
    print('done',k,flush=True)
finally:(D/'direction').write_bytes(original)
