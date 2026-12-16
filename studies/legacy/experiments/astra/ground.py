"""Direct Radiance paired grounding. Actor never receives labels."""
from pathlib import Path
import hashlib,json,sys,math,time,urllib.request,urllib.error,base64,statistics
D=Path(__file__).resolve().parent
A=Path('/srv/media0/migration/astra')
E=D/'evidence'
model='qwen4-35b-a3b-iq4r-pi-radiance-mtp-512k'
def send(body,router=False):
    headers={'Content-Type':'application/json'}
    if router:headers['Authorization']='Bearer '+(Path.home()/'.config/opencode/dev-gpu-key').read_text().strip()
    req=urllib.request.Request('http://127.0.0.1:'+('8098' if router else '28105')+'/v1/chat/completions',json.dumps(body).encode(),headers)
    with urllib.request.urlopen(req,timeout=60) as res:
        r=json.load(res)
    assert r['model']==model
    return r
def predict(row,diagnostic,router):
    t=time.monotonic()
    b=(A/'inputs'/row['sha256']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==row['sha256']
    url='data:image/png;base64,'+base64.b64encode(b).decode()
    system='Locate the UI element described by the instruction. Return one point at the center of that element as a JSON array [x,y] with integer coordinates normalized to 0..1000 across the entire screenshot, measured from the top left. Output only the compact array, no whitespace.'
    if diagnostic=='scaffold':
        system+=' Identify the containing panel, compare neighboring labels and align with the target row and column before choosing the interior point. Check against the full image edges.'
    content=[{'type':'text','text':row['instruction']},{'type':'image_url','image_url':{'url':url}}]
    schema=dict(type='array',items=dict(type='integer',minimum=0,maximum=1000),minItems=2,maxItems=2)
    high=diagnostic=='high'
    body=dict(model=model,stream=False,temperature=0,max_tokens=640 if high else 16,reasoning_effort='high' if high else 'off',
              messages=[dict(role='system',content=system),dict(role='user',content=content)],response_format=dict(type='json_schema',json_schema=dict(name='decision',schema=schema)))
    if high:body['reasoning_budget_tokens']=512
    prep=time.monotonic()
    z=dict(id=row['id'],app=row['application'],kind=row['kind'],diagnostic=diagnostic,hit=False,point=None,prep_ms=round(1000*(prep-t),2))
    try:
        r=send(body,router)
        c=r['choices'][0];z.update(finish=c['finish_reason'],usage=r['usage'],content=c['message'].get('content'))
        p=json.loads(z['content'])
        if c['finish_reason']=='stop' and isinstance(p,list) and len(p)==2 and all(type(x)==int and 0<=x<=1000 for x in p):
            w,h=row['img_size'];a,b,f,g=row['bbox'];x,y=p[0]*w/1000,p[1]*h/1000
            z.update(point=p,hit=a<=x<=f and b<=y<=g,error=round(math.hypot(x-(a+f)/2,y-(b+g)/2),3))
    except (TypeError,ValueError,OSError,KeyError) as e:z['error_type']=str(e)[:90]
    z['ms']=round((time.monotonic()-t)*1000,2)
    return z
def run(name,split):
    assert split in ('dev','diag','val','final')
    if split=='final':assert json.load((E/'decision.json').open())['advance']
    s='dev' if split=='diag' else split
    b=(A/(s+'.json')).read_bytes()
    assert hashlib.sha256(b).hexdigest()==json.load((E/'splits.json').open())[s]['sha256']
    tasks=[(r,'off') for r in json.loads(b)]
    if split=='diag':
        ids=[x['id'] for x in json.load((E/'history.json').open())['screenspot'] if not x['hits']['coordinate-v1/pi-pair']][:8]
        tasks=[(r,k) for r,_ in tasks if r['id'] in ids for k in ('off','scaffold','high')]
    path=E/(name+'-'+split+'.jsonl')
    with path.open('x') as out:
        rows=[]
        for row,mode in tasks:
            z=predict(row,mode,name=='router')
            print(json.dumps(z),file=out,flush=True);rows.append(z)
            if len(rows)>=3 and all('error_type' in t and 'finish' not in t for t in rows[-3:]):raise RuntimeError('transport')
    for k in sorted(set(r['diagnostic'] for r in rows)):
        part=[r for r in rows if r['diagnostic']==k]
        print(name,split,k,len(part),sum(r['hit'] for r in part),'invalid',sum(r['point']==None for r in part),round(statistics.median(r['ms'] for r in part)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
