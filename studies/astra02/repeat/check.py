import json,sys
from pathlib import Path
A=Path('/tmp/repeat')
name=sys.argv[1]
d=json.loads((A/(name+'.json')).read_text())
assert d['sha256']==json.loads((A/'locked.json').read_text())['checks'][name]
print(name,'verified',flush=True)
