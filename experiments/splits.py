"""Commit instance draws without exposing final instances to search."""
from pathlib import Path
import secrets,hashlib,json,random
P=Path("work/referee")
DESIGN=dict(dev=(['shelf','wires'],12),validation=(['agenda','mixer','parcel','turntable'],10),
            final=(['rail','inbox','camera','weave','ledger','map','cabinet','loom'],12))
def digest(data):return hashlib.sha256(data).hexdigest()
def manifest(split):
    b=(P/(split+'.json')).read_bytes()
    assert digest(b)==json.loads(Path('experiments/splits.json').read_text())[split]
    return json.loads(b)
if __name__=='__main__':
    P.mkdir(exist_ok=False)
    hashes={}
    for name,(apps,count) in DESIGN.items():
        rows=[(app,i,secrets.randbits(128)) for app in apps for i in range(count)]
        random.Random(607).shuffle(rows)
        payload=json.dumps(rows,separators=(',',':')).encode()
        (P/(name+'.json')).write_bytes(payload)
        hashes[name]=digest(payload)
    for scene in ['compass','repeat']:
        hashes[scene]=digest(Path('work/scenes',scene,'manifest.json').read_bytes())
    Path('experiments/splits.json').write_text(json.dumps(hashes,indent=2)+'\n')
