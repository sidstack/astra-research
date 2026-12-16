"""Single resident development cost diagnostic. No trace of private deliberation is retained."""
from tools.runner import *
def run(name):
    data,digest,cases=manifest('compass')
    dest=WORK/'runs'/label(name);dest.mkdir(exist_ok=False)
    assert status()==[(ID,'ready')]
    high=read(WORK/'runs/pi-high/config.json')
    assert high['effort']=='high' and high['model']==ID and high['sha']==digest and high['prompt']==SYSTEM
    cfg=dict(high,max_tokens=2048,reasoning_budget_tokens=1920,runner=sha(Path(__file__).read_bytes()))
    (dest/'config.json').write_text(json.dumps(cfg))
    for n,r in enumerate(cases):
        assert status()==[(ID,'ready')]
        im=(data/(r['sha']+'.png')).read_bytes();assert sha(im)==r['sha']
        image=dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))
        payload=dict(model=ID,stream=False,temperature=0,max_tokens=640,reasoning_effort='high',
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=[dict(type='text',text=r['question']),image])],
            response_format=dict(type='json_schema',json_schema={'name':'option','schema':{'type':'integer','enum':[0,1,2,3]}}),reasoning_budget_tokens=512)
        assert sha(json.dumps(payload).encode())==read(WORK/'runs/pi-high'/(r['sha']+'.json'))['request']
        payload.update(max_tokens=2048,reasoning_budget_tokens=1920)
        body=json.dumps(payload).encode()
        t=time.monotonic()
        try:
            z=api('/v1/chat/completions',body)
            assert z['model']==ID
            c=z['choices'][0];finish=c['finish_reason']
            raw=(c['message'].get('content') or '').strip()
            pred=int(raw) if re.fullmatch('[0-3]',raw) and finish=='stop' else None
            row=dict(pred=pred,finish=finish,usage=z.get('usage'),answer=raw,server=z.get('system_fingerprint'))
        except (TimeoutError,OSError) as ex:
            row=dict(pred=None,finish='transport',error=type(ex).__name__)
        row.update(request=sha(body),sha=r['sha'],ms=round((time.monotonic()-t)*1000,2))
        fp=dest/(r['sha']+'.json')
        fp.write_text(json.dumps(row));assert row['finish']!='transport'
        print(f'{n+1}/{len(cases)}',flush=True)
    assert status()==[(ID,'ready')]
if __name__=='__main__':
    import sys
    run(sys.argv[1])
