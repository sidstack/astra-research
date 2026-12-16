import os,sys,json,math,random
from pathlib import Path
os.chdir('/tmp')
sys.path.insert(0,'/tmp/experiments/astra')
import ground
from probe import request
ground.A=Path('/tmp')
ground.send=lambda body,router:json.loads(request('/v1/chat/completions',body))
tasks=json.load(open('dev.json'))
A=Path('tower')
def run(i):
 d=A/('img'+str(i))
 d.mkdir(exist_ok=True)
 ref=Path('axis')/d.name
 expected=json.load(open(ref/'clean.json'))['point']
 s=json.load(open(ref/'identity.metadata'))
 w,h=s['nx'],s['ny']
 sign=1 if i%2==0 else -1
 cases=[(0,'id')]+[(l,m) for l in [-1,0,9,18,27] for m in ['x','y']]
 rng=random.Random(322+i)
 order=cases[1:];rng.shuffle(order)
 for l,m in [cases[0]]+order:
    dest=d/(m+str(l)+'.json')
    if dest.exists():continue
    dx=sign*round(w/8) if m=='x' else 0
    dy=sign*round(h/8) if m=='y' else 0
    code=f'{l} {dx} {dy} {w} {h}'
    assert not (A/'receipt').exists()
    request('/reset_prefix_cache',{})
    (A/'arm').write_text(code)
    try:r=ground.predict(tasks[i],'off',False)
    finally:(A/'arm').unlink()
    assert r['point'] and not r['usage']['prompt_tokens_details']['cached_tokens'],r
    assert (A/'receipt').read_text()==code
    (A/'receipt').rename(dest.with_suffix('.receipt'))
    if m=='id':assert r['point']==expected,(r['point'],expected)
    r.update(layer=l,axis=m,nx=w,ny=h,dx=dx,dy=dy)
    dest.write_text(json.dumps(r))
 print('done',i,flush=True)
if __name__=='__main__':
 for i in range(int(sys.argv[1]),int(sys.argv[2])):run(i)
