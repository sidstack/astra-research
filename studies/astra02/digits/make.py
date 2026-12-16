from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'experiments/astra')
import ground
ground.A=Path.cwd()
out={}
for i,t in enumerate(json.load(open('boards.json'))):
 if i in [1,7,24,26,28,29]:
    out['d'+str(i)]=dict(body=t.pop('body'),meta=t)
class Saved(Exception):pass
for i,t in enumerate(json.load(open('dev.json'))):
 if i in [0,7,31,49,2,3,9,42]:
    def collect(body,router):
        out['g'+str(i)]=dict(body=body,meta=t)
        raise Saved
    ground.send=collect
    try:ground.predict(t,'off',False)
    except Saved:pass
assert len(out)==14
Path('digits/jobs.json').write_text(json.dumps(out))
