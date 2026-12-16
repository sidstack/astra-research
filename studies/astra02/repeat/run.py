from probe import *
import random
sys.path.insert(0,'/tmp/experiments/astra')
import ground,regress
ground.A=Path('/tmp')
name=sys.argv[1]
E=Path('repeat')/name
E.mkdir()
def send(body,router=False):
 request('/reset_prefix_cache',{})
 r=json.loads(request('/v1/chat/completions',body))
 assert r['model']==ground.model and not r['usage']['prompt_tokens_details']['cached_tokens']
 return r
ground.send=regress.send=send
regress.E=E
boards=json.load(open('boards.json'))
items=json.load(open('dev.json'))
full=name in ['ctrl','shared']
def save(path,z):
 with (E/(path+'.jsonl')).open('a') as f:print(json.dumps(z),file=f)
for k in range(3):
 for i,j in [(0,1),(0,2),(19,18),(20,18)]:
    trial(f'stockrep{name}_{k}_{i}_{j}',i,j,tap=False)
 regress.check(str(k))
 for i in (range(48) if k==0 and full else [7,28]):
    t=boards[i].copy()
    r=send(t.pop('body'))
    save('draw',dict(**t,i=i,k=k,usage=r['usage'],finish=r['choices'][0]['finish_reason'],content=r['choices'][0]['message']['content']))
 print('done',name,k,flush=True)
for i in (range(52) if full else json.load(open('repeat/locked.json'))['items']):
 r=ground.predict(items[i],'off',False)
 assert 'error_type' not in r
 save('ground',dict(i=i,**r))
print('ground',name,flush=True)
if full:
 order=list(range(32))
 for k in range(4):
    random.Random(711+k).shuffle(order)
    for i in order:
        r=send(json.load(open(f'transfer/jobs/{i}.json')))
        save('world',dict(i=i,k=k,**r))
    print('world',name,k,flush=True)
