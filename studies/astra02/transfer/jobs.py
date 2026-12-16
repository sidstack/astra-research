from pathlib import Path
from PIL import Image
import sys,base64,io,hashlib,json,time
sys.path.insert(0,'experiments/astra')
from ground import model
A=Path('transfer')
def send(body,router):
    (A/'jobs'/f'{i}.json').write_text(json.dumps(body))
    return dict(choices=[dict(finish_reason='stop',message=dict(content=''))],usage={})
s=(A/'experiments/spatial/scene02/actor.py').read_text()
exec(s[s.index('system='):s.index('def check(')]+s[s.index('def request('):s.index('def output(')].replace('1797413160','1797436980'))
for i,line in enumerate((A/'experiments/astra02/run/pi/translations.jsonl').read_text().splitlines()):
 z=json.loads(line)
 raw=request(A/'fresh'/z['id'],'image-off',False)
 assert raw['image_hash']==z['image_hash'],i
print(i+1)
