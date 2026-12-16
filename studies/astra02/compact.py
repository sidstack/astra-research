"""Keep a full clean control per input and raw decision logits for regional interventions."""
from pathlib import Path
import os,json,tarfile,sys,hashlib
os.chdir('/tmp')
P=Path('astra02')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as out:
 for d in sorted(P.glob('vis*')):
    if not (d/'output.json').exists():continue
    r=json.loads((d/'output.json').read_text())
    keep=['output.json','40.logits','tokens']
    if not r['patches']:keep+=['-1.image','3.region','19.region','35.region']
    if r['patches']:
        info={k:hashlib.sha256((d/(k+'.in')).read_bytes()).hexdigest() for k in r['patches']}
        (d/'applied.json').write_text(json.dumps(info))
        keep.append('applied.json')
    for name in keep:out.add(d/name)
