from pathlib import Path
import os,sys,json,random,time
os.chdir('/tmp')
from probe import request
order=list(range(32))
for k in range(4):
 random.Random(740+k).shuffle(order)
 for i in order:
    if time.time()>=int(sys.argv[1]):sys.exit(2)
    body=json.loads(Path(f'transfer/jobs/{i}.json').read_text())
    z=Path(f'focus/world{i}_null{k}.json')
    assert not Path('focus/arm').exists() and not z.exists()
    request('/reset_prefix_cache',{})
    r=json.loads(request('/v1/chat/completions',body))
    assert not r['usage']['prompt_tokens_details']['cached_tokens']
    z.write_text(json.dumps(r))
 print(k,flush=True)
