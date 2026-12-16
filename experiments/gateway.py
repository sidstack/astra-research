"""Serial NAB6 controller. All generation, scoring and storage are on Atlas."""
import time,subprocess,sys,json,os,hashlib,re
from tools.runner import api,status,ID,WORK,label,sha
def relay(name,job,args):
    from .interface import setup,normalize
    mode=os.environ.get("INTERFACE","strict")
    model=os.environ.get('MODEL',ID);artifact=os.environ.get('ARTIFACT')
    iso=bool(artifact)
    if iso:
        assert re.fullmatch('[0-9a-f]{64}',artifact)
        assert model in [m['id'] for m in api('/v1/models',isolated=True)['data']]
    else:assert model==ID and status()==[(ID,'ready')]
    dest=WORK/'relay'/label(name);dest.mkdir(parents=True,exist_ok=False)
    meta=dict(interface=mode,name=name,job=job,args=args,model=model,artifact=artifact,created=time.time(),script=sha(open(__file__,'rb').read()))
    (dest/'config.json').write_text(json.dumps(meta))
    cmd=['bin/atlas','bash','experiments/qt.sh','-m','experiments.'+label(job),*args]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as p, (dest/'http.jsonl').open('x') as log:
        for i,line in enumerate(p.stdout):
            data=json.loads(line)
            if not data:break
            if not iso:assert status()==[(ID,'ready')]
            if job in ('referee','repair'):setup(data,mode)
            text=data['text']
            if 'png' in data:
                text=[dict(type='text',text=text),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+data['png']))]
            body=dict(model=model,stream=False,temperature=0,max_tokens=data['limit'],reasoning_effort='off',
                messages=[dict(role='system',content=data['system']),dict(role='user',content=text)])
            for k in ('response_format','tools','tool_choice','logprobs','top_logprobs'):
                if k in data:body[k]=data[k]
            body=json.dumps(body).encode()
            t=time.monotonic()
            try:
                result=api('/v1/chat/completions',body,iso)
                assert result['model']==model
                c=result['choices'][0];m=c['message']
                reply=dict(answer=(m.get('content') or '').strip(),finish=c['finish_reason'],usage=result.get('usage'),
                    server=result.get('system_fingerprint'),calls=m.get('tool_calls'),logprobs=c.get('logprobs'))
            except (OSError,TimeoutError) as e:
                reply=dict(answer='',finish='transport',error=type(e).__name__,code=getattr(e,'code',None))
            if job in ('referee','repair'):normalize(reply,mode)
            reply.update(request=sha(body),ms=round((time.monotonic()-t)*1000,2))
            log.write(json.dumps(dict(request=reply['request'],limit=data['limit'],ms=reply['ms'],finish=reply['finish'],usage=reply.get('usage'),code=reply.get('code')))+'\n');log.flush()
            p.stdin.write(json.dumps(reply)+'\n');p.stdin.flush()
            if i%25==0:print(name,i+1,reply['finish'],flush=True)
        p.stdin.close()
        assert p.wait()==0 and not data
    if not iso:assert status()==[(ID,'ready')]
    print(name,'complete',i,flush=True)
if __name__=='__main__':
    name,job,*args=sys.argv[1:]
    if job=='referee':
        args=[args[0],'work/desktop/'+label(name),args[1] if len(args)>1 else 'plain',args[2] if len(args)>2 else '999']
    else:args=[label(name),*args]
    relay(name,job,args)
