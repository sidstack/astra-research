from pathlib import Path
import sys,json
sys.path.insert(0,'experiments/astra')
import geometry
geometry.E=Path('tmp')
class Collected(Exception):pass
bodies=[]
def capture(body,router):
 bodies.append(body)
 return dict(choices=[dict(finish_reason='length',message=dict(content=''))],usage={})
geometry.send=capture
geometry.trials('fixed')
rows=list(map(json.loads,open('tmp/geometry/fixed/raw.jsonl')))
assert len(rows)==len(bodies)==48
Path('boards.json').write_text(json.dumps([dict(body=b,**{k:r[k] for k in ['kind','unit','w','h']}) for b,r in zip(bodies,rows)]))
