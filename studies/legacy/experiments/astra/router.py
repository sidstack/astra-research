"""Inspect only. Never select another profile on an occupied router."""
from ground import *
import tomllib
cfg=tomllib.loads(Path('opendive.toml').read_text())['inference']
def get(uri):
    auth={'Authorization':'Bearer '+Path(cfg['key_file']).expanduser().read_text().strip()}
    with urllib.request.urlopen(urllib.request.Request(cfg['url'][:-3]+'/'+uri,headers=auth),timeout=10) as r:return json.load(r)
r=get('running')['running']
assert len(r)==1 and r[0]['model']==model and r[0]['state']=='ready'
models=get('v1/models')['data']
doc=dict(time=time.time(),active=model,state=r[0]['state'],ids=[m['id'] for m in models],pi=next(z for z in models if z['id']==model))
print(json.dumps(doc,indent=2))
