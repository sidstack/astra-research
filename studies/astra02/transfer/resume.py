from pathlib import Path
import os,time,json,random,sys
os.chdir('/tmp')
from probe import request
A=Path('focus')
chosen=json.loads((A/'selected.json').read_text())
for i in range(32):
    if i<=4:continue
    body=json.loads(Path(f'transfer/jobs/{i}.json').read_text())
    cases=[(a+str(m),*chosen[a],m) for a in ['chosen','control'] for m in [0,1,4]]
    random.Random(149+i).shuffle(cases)
    for a,l,h,m in [('clean',-1,0,2),('identity',*chosen['chosen'],2)]+cases:
        if time.time()>=int(sys.argv[1]):sys.exit(2)
        d=A/f'world{i}_{a}'
        d.mkdir(exist_ok=True)
        z=d/'result.json'
        if z.exists():continue
        request('/reset_prefix_cache',{})
        assert not (A/'arm').exists()
        (A/'arm').write_text(f'{d.name} {l} {h} {m}')
        try:r=json.loads(request('/v1/chat/completions',body))
        finally:(A/'arm').unlink()
        assert not r['usage']['prompt_tokens_details']['cached_tokens']
        z.write_text(json.dumps(r))
        raw=r['choices'][0]['message']['content']
        if a=='clean':ref=raw
        if a=='identity' and raw!=json.loads((A/f'world{i}_clean'/'result.json').read_text())['choices'][0]['message']['content']:print('mismatch',i,flush=True);break
    print(i,flush=True)
