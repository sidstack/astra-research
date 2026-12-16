import json,statistics
from pathlib import Path
z=json.loads(Path('coalition/paired.json').read_text())
out={}
for k in [0,4,5,15]:
 t=[r['job'] for r in z if r['grades'][k]!=r['initial']]
 print(k,t,sum(r['grades'][k] for r in z),sum(r['decisions'][k]==r['b'] for r in z))
 out[k]=t
print('leading',sum(r['share'][3]>r['share'][0] for r in z))
Path('coalition/hybrids.json').write_text(json.dumps(out))
