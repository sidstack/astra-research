import os,sys,json,random,struct
from pathlib import Path
os.chdir('/tmp')
sys.path.insert(0,'/tmp/experiments/astra')
import ground
from probe import request
ground.A=Path('/tmp')
ground.send=lambda body,router:json.loads(request('/v1/chat/completions',body))
tasks=json.load(open('dev.json'))
A=Path('focus')
def run(i,label,l=-1,h=0,m=2):
 d=A/(label+'_'+str(i))
 d.mkdir(exist_ok=True)
 out=d/'result.json'
 if out.exists():return
 assert not (A/'arm').exists()
 request('/reset_prefix_cache',{})
 (A/'arm').write_text(f'{d.name} {l} {h} {m}')
 try:r=ground.predict(tasks[i],'off',False)
 finally:(A/'arm').unlink()
 assert not r['usage']['prompt_tokens_details']['cached_tokens']
 base=json.load(open(f'axis/img{i}/clean.json'))
 if label in ['clean','identity']:assert r['content']==base['content'],(i,r['content'],base['content'])
 p=0
 for file in sorted(d.glob('*.ids'),key=lambda f:int(f.stem)):
    assert int(file.stem)==p
    size=file.stat().st_size//4
    if p<r['usage']['prompt_tokens']:
        raw=Path(f'axis/img{i}/{p}.raw')
        if raw.exists():
            with raw.open('rb') as f:assert f.read(4*size)==file.read_bytes()
    if l!=-1:
        k=(d/f'{p}.receipt').read_text().split()
        assert list(map(int,k[:3]))==[l,h,m] and int(k[4])==size
    p+=size
 assert p>=r['usage']['prompt_tokens']+r['usage']['completion_tokens']-1,(p,r['usage'])
 out.write_text(json.dumps(r))
 print(i,label,flush=True)
if __name__=='__main__':
 phase=sys.argv[1]
 for i in range(int(sys.argv[2]),int(sys.argv[3])):
    if phase=='clean':run(i,'clean');continue
    chosen=json.loads((A/'selected.json').read_text())
    cases=[(name+str(m),*chosen[name],m) for name in ['chosen','control'] for m in [0,1,4]]
    random.Random(132+i).shuffle(cases)
    run(i,'identity',*chosen['chosen'],2)
    for a in cases:run(i,*a)
