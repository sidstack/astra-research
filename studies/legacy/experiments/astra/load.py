"""One resident profile only. 20 trios, synchronized launches over separate streams."""
import concurrent.futures as cf
import threading
from ground import *
def work(args):
    role,i,barrier,arm=args
    text=role=='listener'
    questions={'planner':'Choose the next appropriate action to inspect available controls. Respond with one action name only.',
               'observer':'Is a dialog visible in this screenshot? Reply yes or no.',
               'listener':'Is the following directed at a desktop assistant? Reply yes or no. Please pause what you are doing.'}
    parts=[dict(type='text',text=questions[role])]
    if not text:
        row=data[(2*i+int(role=='observer'))%52]
        parts.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode((A/'inputs'/row['sha256']).read_bytes()).decode())))
    body=dict(model=model,temperature=0,max_tokens=24,reasoning_effort='off',stream=True,stream_options=dict(include_usage=True),messages=[dict(role='user',content=parts)])
    h={'Content-Type':'application/json'}
    if arm=='router':h['Authorization']='Bearer '+(Path.home()/'.config/opencode/dev-gpu-key').read_text().strip()
    url='http://127.0.0.1:'+('8098' if arm=='router' else '28105')+'/v1/chat/completions'
    req=urllib.request.Request(url,json.dumps(body).encode(),h)
    barrier.wait(timeout=30)
    t=time.monotonic()
    info=dict(index=i,role=role,started=time.time(),output='',first_ms=None,finish=None)
    try:
        with urllib.request.urlopen(req,timeout=60) as stream:
            for line in stream:
                if not line.startswith(b'data:'):continue
                b=line[5:].strip()
                if b==b'[DONE]':break
                obj=json.loads(b)
                if obj.get('usage'):info['usage']=obj['usage']
                for c in obj.get('choices',[]):
                    frag=c.get('delta',{}).get('content') or ''
                    if frag and info['first_ms']==None:info['first_ms']=round((time.monotonic()-t)*1000)
                    info['output']+=frag
                    if c.get('finish_reason'):info['finish']=c['finish_reason']
    except Exception as e:info['error']=str(e)[:90]
    info['ms']=round((time.monotonic()-t)*1000)
    return info
if __name__=='__main__':
    arm=sys.argv[1];data=json.loads((A/'dev.json').read_text())
    with cf.ThreadPoolExecutor(3) as pool,(E/(arm+'-load.jsonl')).open('x') as out:
        for i in range(20):
            barrier=threading.Barrier(3)
            trio=list(pool.map(work,[(role,i,barrier,arm) for role in ['listener','planner','observer']]))
            for r in trio:print(json.dumps(r),file=out,flush=True)
            if any('error' in r for r in trio):raise RuntimeError('transport')
