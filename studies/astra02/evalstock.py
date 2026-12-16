from probe import *
import hashlib
sys.path.insert(0,'/tmp/experiments/astra')
import ground,regress,views
name=sys.argv[1]
E=Path('results')
E.mkdir(exist_ok=True)
def send(body,router=False):
 r=json.loads(request('/v1/chat/completions',body))
 assert r['model']==ground.model
 return r
for m in [ground,regress,views]:
 m.E=E;m.A=Path('/tmp');m.send=send
if sys.argv[2]=='angles':
 for j in [18,0,3,6,9,12,15,21]:
    for k in [1,2]:
        for i,h in [(j+k,j),(j,j+k)]:
            trial(f'stock{name}_{i}_{h}',i,h,tap=False)
 regress.check(name)
 views.run(name)
if sys.argv[2]=='ground':
 tasks=Path('dev.json').read_bytes()
 assert hashlib.sha256(tasks).hexdigest()=='4c099a65e211a54a21c85fd17f6fc69683398ae5563aebd80d9dff933370764f'
 with open(E/(name+'-ground.jsonl'),'x') as f:
    for t in json.loads(tasks):
        r=ground.predict(t,'off',False)
        print(json.dumps(r),file=f,flush=True)
        assert 'error_type' not in r
