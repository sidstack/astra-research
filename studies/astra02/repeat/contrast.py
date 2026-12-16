from pathlib import Path
import json,math,itertools,statistics
A=Path('repeat/out/astra02')
def effect(arm):
 rows=[]
 for j in range(0,36,3):
    for k in [1,2]:
        for i,h in [(j+k,j),(j,j+k)]:
            r=json.loads((A/f'counter{arm}_{i}_{h}'/'output.json').read_text())
            c=r['choices'][0]
            assert r['usage']['prompt_tokens_details']['cached_tokens']==0
            pr=c['logprobs']['content'][0]['top_logprobs']
            prob=lambda col:sum(math.exp(p['logprob']) for p in pr if p['token'] in [col,' '+col])
            m=math.log(prob('red')/prob('blue')) if prob('blue') and prob('red') else None
            ans=c['message']['content'].strip().lower().rstrip('.')
            label='red' if k==1 else 'blue'
            rows.append(dict(i=i,h=h,answer=ans,label=label,margin=m,passed=ans==label and c['finish_reason']=='stop'))
 print(arm,sum(r['passed'] for r in rows),[(r['i'],r['h']) for r in rows if not r['passed']])
 return rows
D={k:{'motion':effect(k)} for k in ('ctrl','shared')}
Path('repeat/contrast.json').write_text(json.dumps(D,indent=2))
src=Path('bias.py').read_text()
exec(src[src.index('def report('):].replace('run/bias.json','repeat/bias.json'))
