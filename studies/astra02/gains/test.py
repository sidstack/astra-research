from probe import *
import random
G=Path('gains')
def run(label,i,j,site,k,m):
 tag=f'gain{label}_{i}_{j}'
 d=A/tag
 if (d/'receipt').exists():return
 assert not (G/'receipt').exists() and not (G/'arm').exists()
 (G/'arm').write_text(f'{site} {k} {m}')
 try:trial(tag,i,j,tap=False)
 finally:(G/'arm').unlink()
 z=json.loads((d/'output.json').read_text())
 u=z['usage']
 b=(G/'receipt').read_bytes()
 assert len(b)//8 in [u['total_tokens']-1,u['total_tokens']],(len(b),u)
 assert max(memoryview(b).cast('H'))<=0x4000
 if m==2:
    orig=json.loads((A/f'rawsp{i}_{j}'/'output.json').read_text())
    assert z['choices'][0]['message']['content']==orig['choices'][0]['message']['content']
 (G/'receipt').rename(d/'receipt')
for j in range(0,24,3):
 for v in [1,2]:
    for a,b in [(j+v,j),(j,j+v)]:
        cases=[(f'{site}{k}{m}',site,k,m) for site in range(2) for k in range(4) for m in [0,1]]
        random.Random(831+a*25+b).shuffle(cases)
        for label,site,k,m in [('id',0,0,2)]+cases:run(label,a,b,site,k,m)
