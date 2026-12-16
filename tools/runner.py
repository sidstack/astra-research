"""Controller runs on NAB6. Development inputs and outputs stay in the mounted project."""
import argparse,base64,collections,hashlib,json,math,os,pathlib,random,re,statistics,time,urllib.request
Path=pathlib.Path
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work'
URL='http://127.0.0.1:8098'
ID='qwen4-35b-a3b-iq4r-pi-radiance-mtp-512k'
SYSTEM='Use the image to answer the question. Return only the integer option number from 0 to 3.'
def label(s):
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,53}',s):raise ValueError('use a simple run name')
    return s
def sha(data):return hashlib.sha256(data).hexdigest()
def read(p):return json.loads(p.read_text())
def api(path,data=None,isolated=False):
    headers={'Content-Type':'application/json'}
    if not isolated:
        key=(Path.home()/'.config/opencode/dev-gpu-key').read_text().strip()
        headers['Authorization']='Bearer '+key
    req=urllib.request.Request(('http://127.0.0.1:28105' if isolated else URL)+path,data=data,headers=headers)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=120) as res:
        return json.load(res)
def status():
    d=api('/running')
    return [(m['model'],m['state']) for m in d['running']]
def manifest(s):
    p=WORK/'scenes'/label(s)
    raw=(p/'manifest.json').read_bytes()
    return p,sha(raw),json.loads(raw)['cases']
def run(a):
    data,digest,cases=manifest(a.dataset)
    out=WORK/'runs'/label(a.name)
    isolated=a.endpoint=='isolated'
    if isolated and not a.artifact:raise ValueError('include the isolated artifact digest')
    if not isolated and (a.model!=ID or status()!=[(ID,'ready')]):raise RuntimeError('expected resident Pi. No route changed.')
    record=dict(dataset=a.dataset,sha=digest,model=a.model,endpoint=a.endpoint,artifact=a.artifact,
                effort=a.effort,prompt=SYSTEM,temperature=0,timeout=120,max_tokens=640 if a.effort=='high' else 16,
                runner=sha(Path(__file__).read_bytes()))
    out.mkdir(parents=True,exist_ok=True)
    meta=out/'config.json'
    if meta.exists():
        if read(meta)!=record:raise ValueError('run name already exists with a different protocol')
    else:meta.write_text(json.dumps(record,indent=2))
    for n,r in enumerate(cases):
        dest=out/(r['sha']+'.json')
        if dest.exists():continue
        if not isolated and status()!=[(ID,'ready')]:raise RuntimeError('resident profile changed')
        im=(data/(r['sha']+'.png')).read_bytes()
        if sha(im)!=r['sha']:raise ValueError('image digest mismatch')
        image=dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))
        payload=dict(model=a.model,stream=False,temperature=0,max_tokens=record['max_tokens'],reasoning_effort=a.effort,
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=[dict(type='text',text=r['question']),image])],
            response_format=dict(type='json_schema',json_schema={'name':'option','schema':{'type':'integer','enum':[0,1,2,3]}}))
        if a.effort=='high':payload['reasoning_budget_tokens']=512
        body=json.dumps(payload).encode()
        t=time.monotonic()
        try:
            result=api('/v1/chat/completions',body,isolated)
            if result['model']!=a.model:raise RuntimeError('model mismatch')
            c=result['choices'][0];raw=(c['message'].get('content') or '').strip();finish=c['finish_reason']
            pred=int(raw) if re.fullmatch('[0-3]',raw) and finish=='stop' else None
            row=dict(pred=pred,finish=finish,usage=result.get('usage'),answer=raw,server=result.get('system_fingerprint'))
        except (TimeoutError,OSError) as ex:
            row=dict(pred=None,finish='transport',error=type(ex).__name__)
        row.update(request=sha(body),sha=r['sha'],ms=round((time.monotonic()-t)*1000,2))
        tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(row));tmp.replace(dest)
        if row['finish']=='transport':raise RuntimeError('transport failure recorded. Investigate before resuming.')
        print(f"{n+1}/{len(cases)}",flush=True)
    if not isolated and status()!=[(ID,'ready')]:raise RuntimeError('verify router before leaving')
    print(json.dumps(grade(a.name),indent=2))
def load_run(name):
    folder=WORK/'runs'/label(name);cfg=read(folder/'config.json')
    _,digest,rows=manifest(cfg['dataset'])
    if cfg['sha']!=digest:raise ValueError('changed manifest')
    out=[]
    for r in rows:
        p=read(folder/(r['sha']+'.json'))
        if p['sha']!=r['sha']:raise ValueError('unaligned results')
        out.append(dict(r,pred=p['pred'],hit=p['pred']==r['answer'],ms=p['ms'],finish=p['finish'],request=p['request']))
    return cfg,out
def summarize(rows):
    groups=collections.defaultdict(list)
    for r in rows:groups[r['group']].append(r)
    if not all(sorted(r['answer'] for r in g)==[0,1,2,3] for g in groups.values()):raise ValueError('incomplete group')
    times=sorted(r['ms'] for r in rows)
    out=dict(n=len(rows),correct=sum(r['hit'] for r in rows),groups=len(groups),
       complete=sum(all(r['hit'] for r in g) for g in groups.values()),
       constant=sum(len({r['pred'] for r in g})==1 and g[0]['pred'] is not None for g in groups.values()),
       invalid=sum(r['pred'] is None for r in rows),transport=sum(r['finish']=='transport' for r in rows),
       median_ms=statistics.median(times),p95_ms=times[math.ceil(.95*len(times))-1])
    v=[r for r in rows if r['family']=='verification']
    if v:out.update(false_accepts=sum(r['answer']!=3 and r['pred']==3 for r in v),changed=sum(r['answer']!=3 for r in v),
                    false_rejects=sum(r['answer']==3 and r['pred']!=3 for r in v),identical=sum(r['answer']==3 for r in v))
    return out
def grade(name):
    _,rows=load_run(name)
    return {'overall':summarize(rows),**{k:summarize([r for r in rows if r['family']==k]) for k in sorted({r['family'] for r in rows})}}
def compare(a,b):
    ca,A=load_run(a);cb,B=load_run(b)
    for k in ca:
        if k not in ('artifact','endpoint','model') and ca[k]!=cb[k]:raise ValueError('different protocols: '+k)
    if any(x['finish']=='transport' for x in A+B):raise ValueError('resolve infrastructure failures')
    if any(x['sha']!=y['sha'] for x,y in zip(A,B,strict=True)):raise ValueError('unpaired')
    if ca['model']==cb['model'] and any(x['request']!=y['request'] for x,y in zip(A,B)):raise ValueError('request mismatch')
    def score(ab):
        diffs=collections.defaultdict(int)
        for x,y in ab:diffs[x['group']]+=int(y['hit'])-int(x['hit'])
        d=list(diffs.values());rng=random.Random(9071)
        boot=sorted(sum(rng.choices(d,k=len(d)))/(4*len(d)) for _ in range(3000))
        return dict(fixed=sum(y['hit'] and not x['hit'] for x,y in ab),lost=sum(x['hit'] and not y['hit'] for x,y in ab),
            delta=sum(d)/(4*len(d)),group_bootstrap_95=[boot[74],boot[2924]] if len(d)>=5 else None,
            group_count=len(d),same_endpoint=ca['endpoint']==cb['endpoint'])
    return {'overall':score(list(zip(A,B))),**{k:score([(x,y) for x,y in zip(A,B) if x['family']==k]) for k in sorted({x['family'] for x in A})}}
if __name__=='__main__':
    parser=argparse.ArgumentParser();subs=parser.add_subparsers(dest='op',required=True)
    subs.add_parser('status');r=subs.add_parser('run')
    r.add_argument('dataset',type=label);r.add_argument('name',type=label)
    r.add_argument('--effort',choices=['off','high'],default='off')
    r.add_argument('--model',default=ID);r.add_argument('--endpoint',choices=['resident','isolated'],default='resident')
    r.add_argument('--artifact',type=lambda v:v if re.fullmatch('[0-9a-f]{64}',v) else parser.error('expected SHA-256 digest'))
    subs.add_parser('grade').add_argument('name')
    c=subs.add_parser('compare');c.add_argument('before');c.add_argument('after')
    a=parser.parse_args()
    if a.op=='run':run(a)
    else:print(json.dumps(status() if a.op=='status' else grade(a.name) if a.op=='grade' else compare(a.before,a.after),indent=2))
