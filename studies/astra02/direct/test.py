from probe import *
sys.path.insert(0,'/tmp/experiments/astra')
import ground,regress,random,math
D=Path('direct')
ground.A=Path('/tmp')
src=Path('probe.py').read_text().split("if __name__")[0]
env={}
exec(src.replace('factor.json','repeat/experiments/astra02/run/counter.json').replace('astra02-factor/','repeat/astra02-scenes/'),env)
def start(m):
 assert not (D/'arm').exists() and not (D/'receipt').exists()
 (D/'arm').write_text(str(m))
def finish(m,tag,u):
 (D/'arm').unlink()
 receipt=[l.split() for l in (D/'receipt').read_text().splitlines()]
 assert all(int(a)==m and math.isfinite(float(z)) and float(z)>=0 for a,b,c,z in receipt)
 assert sum(int(c) for a,b,c,z in receipt)>=u['prompt_tokens']
 (D/'receipt').rename(D/(tag+'.receipt'))
def send(body,router=False):
 global idx
 request('/reset_prefix_cache',{})
 start(m)
 z=json.loads(request('/v1/chat/completions',body))
 assert not z['usage']['prompt_tokens_details']['cached_tokens']
 finish(m,f'{group}{m}_{idx}',z['usage'])
 idx+=1
 return z
ground.send=regress.send=send
regress.E=D
if sys.argv[1]=='motion':
 for family,n,probe in [('cam',24,trial),('alt',36,env['trial'])]:
    for j in range(0,n,3):
        for k in (1,2):
            for a,b in [(j+k,j),(j,j+k)]:
                modes=[0,1,2]
                random.Random(172+a*40+b).shuffle(modes)
                for m in modes:
                    tag=f'dir{family}{m}_{a}_{b}'
                    if (D/(tag+'.receipt')).exists():continue
                    start(m)
                    probe(tag,a,b,tap=False)
                    z=json.load(open(A/tag/'output.json'))
                    finish(m,tag,z['usage'])
                    if m==0:
                        ref=f'rawsp{a}_{b}' if family=='cam' else f'counterctrl_{a}_{b}'
                        assert z['choices'][0]['message']['content']==json.load(open(A/ref/'output.json'))['choices'][0]['message']['content']
if sys.argv[1]=='other':
 for m in (0,1,2):
    group='drawing';idx=0
    with open(D/f'{m}-draw.jsonl','x') as f:
        for i in (7,28):
            t=json.load(open('boards.json'))[i]
            r=send(t.pop('body'))
            print(json.dumps(dict(**t,i=i,usage=r['usage'],finish=r['choices'][0]['finish_reason'],content=r['choices'][0]['message']['content'])),file=f)
    group='text';idx=0
    regress.check(str(m))
    print('other',m,flush=True)
if sys.argv[1]=='ground':
 for m in (0,1):
    group='screen';idx=0
    with open(D/f'{m}-ground.jsonl','x') as f:
        for t in json.load(open('dev.json')):
            r=ground.predict(t,'off',False)
            assert 'error_type' not in r
            print(json.dumps(r),file=f,flush=True)
    print('ground',m,flush=True)
