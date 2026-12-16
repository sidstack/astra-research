from pathlib import Path
import json,math,statistics,struct
A=Path('gains/out/astra02')
out={}
for tag in ['id']+[f'{site}{k}{m}' for site in range(2) for k in range(4) for m in [0,1]]:
 rows=[]
 for j in range(0,24,3):
    for v in (1,2):
        for a,b in ((j+v,j),(j,j+v)):
            d=A/f'gain{tag}_{a}_{b}'
            if not (d/'receipt').exists():continue
            z=json.loads((d/'output.json').read_text())
            u=z['usage']
            r=(d/'receipt').read_bytes()
            assert not u['prompt_tokens_details']['cached_tokens']
            assert len(r)//8 in [u['total_tokens']-1,u['total_tokens']]
            assert max(memoryview(r).cast('H'))<=0x4000
            k=8*(u['prompt_tokens']-1)
            gains=list(struct.unpack('<4f',b''.join(b'\0\0'+r[k+t:k+t+2] for t in range(0,8,2))))
            c=z['choices'][0]
            pr=c['logprobs']['content'][0]['top_logprobs']
            prob=lambda col:sum(math.exp(p['logprob']) for p in pr if p['token'] in [col,' '+col])
            m=math.log(prob('red')/prob('blue')) if prob('blue') and prob('red') else None
            ans=c['message']['content'].strip().lower().rstrip('.')
            label='red' if v==1 else 'blue'
            rows.append(dict(i=a,h=b,answer=ans,margin=m,gains=gains,label=label,hit=ans==label and c['finish_reason']=='stop'))
 if not rows:continue
 out[tag]=rows
 print(tag,len(rows),sum(r['hit'] for r in rows),[(r['i'],r['h']) for r in rows if not r['hit']][:8])
Path('gains/paired.json').write_text(json.dumps(out,indent=2))
