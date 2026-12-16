import sys,json,tarfile,os,hashlib
from pathlib import Path
os.chdir('/tmp')
prefix=sys.argv[1]
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as out:
 for d in sorted(Path('astra02').glob(prefix+'*')):
    if not (d/'response').exists():continue
    r=json.loads((d/'response').read_text())
    if not r['changes']:out.add(d);continue
    z={}
    for site in r['changes']:
        z[site]=hashlib.sha256((d/(site+'.in')).read_bytes()).hexdigest()
    (d/'changes.json').write_text(json.dumps(z))
    for file in ('response','40.logits','tokens','changes.json'):
        out.add(d/file)
