from probe import *
sys.path.insert(0,'/tmp/experiments/astra')
import ground
G=Path('gains')
arm=sys.argv[1]
assert arm in ['001','011','021','031','101','111','121','131']
ground.A=Path('/tmp')
def start():
 assert not (G/'arm').exists() and not (G/'receipt').exists()
 (G/'arm').write_text(' '.join(arm))
def finish(tag,u):
 (G/'arm').unlink()
 b=(G/'receipt').read_bytes()
 assert len(b)//8 in [u['total_tokens']-1,u['total_tokens']] and max(memoryview(b).cast('H'))<=0x4000
 (G/'receipt').rename(G/(tag+'.receipt'))
def send(body,router=False):
 request('/reset_prefix_cache',{})
 start()
 r=json.loads(request('/v1/chat/completions',body))
 u=r['usage']
 assert not u['prompt_tokens_details']['cached_tokens']
 finish(tag,u)
 return r
ground.send=send
for key in ['draw','ground']:
 fn='boards.json' if key=='draw' else 'dev.json'
 with open(G/(key+'.jsonl'),'x') as f:
    for i,t in enumerate(json.load(open(fn))):
        tag=key+str(i)
        if key=='draw':
            r=send(t.pop('body'))
            z=dict(**t,usage=r['usage'],finish=r['choices'][0]['finish_reason'],content=r['choices'][0]['message']['content'])
        else:z=ground.predict(t,'off',False)
        assert 'error_type' not in z
        print(json.dumps(z),file=f,flush=True)
 print(key,flush=True)
src=Path('probe.py').read_text().split("if __name__")[0]
exec(src.replace('factor.json','repeat/experiments/astra02/run/counter.json').replace('astra02-factor/','repeat/astra02-scenes/'))
for j in range(0,36,3):
 for k in (1,2):
    for i,h in [(j,j+k),(j+k,j)]:
        tag='gaincf_'+str(i)+'_'+str(h)
        start()
        trial(tag,i,h,tap=False)
        finish(tag,json.loads((A/tag/'output.json').read_text())['usage'])
