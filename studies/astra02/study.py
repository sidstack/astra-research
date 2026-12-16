from grade import *
def effect(a):
 out={}
 for k in ['draw','ground','views','text']:
    c,z=rows('ctrl',k),rows(a,k)
    assert len(c)==len(z)
    if k=='ground':
        assert all(x['id']==y['id'] for x,y in zip(c,z))
        out['points_changed']=sum(x['point']!=y['point'] for x,y in zip(c,z))
        out['median_error']=statistics.median(x['error'] for x in z)
    if k=='draw':
        assert all((x['unit'],x['kind'],x['w'])==(y['unit'],y['kind'],y['w']) for x,y in zip(c,z))
        out['draw_changed']=sum(x['content']!=y['content'] for x,y in zip(c,z))
    if k=='text':
        out['sentinels']=[(x['kind'],x['passed']) for x in z]
 if a!='ctrl':
    r=json.loads((R/(a+'.json')).read_text())
    if 'calibration_leak' in r:out['leak']=statistics.mean(r['calibration_leak'])
 rows2=[]
 for j in range(0,24,3):
    for k in (1,2):
        for i,h in [(j+k,j),(j,j+k)]:
            r=json.loads((R.parent/'astra02'/f'stock{a}_{i}_{h}'/'output.json').read_text())
            c=r['choices'][0]
            assert r['usage']['prompt_tokens_details']['cached_tokens']==0
            pr=c['logprobs']['content'][0]['top_logprobs']
            prob=lambda col:sum(math.exp(p['logprob']) for p in pr if p['token'] in [col,' '+col])
            m=math.log(prob('red')/prob('blue')) if prob('blue') and prob('red') else None
            rows2.append(dict(i=i,h=h,answer=c['message']['content'],label='red' if k==1 else 'blue',margin=m))
 out['selected']=rows2[24]
 out['motion_errors']=[(r['i'],r['h']) for r in rows2 if r['answer'].strip()!=r['label']]
 out['motion']=rows2
 return out
if __name__=='__main__':
 out={a:effect(a) for a in json.loads(Path('run/grades.json').read_text())}
 Path('run/analysis.json').write_text(json.dumps(out,indent=2))
 for a,x in out.items():print(a,x['points_changed'],x['draw_changed'],x['motion_errors'],round(x['selected']['margin'],2))
