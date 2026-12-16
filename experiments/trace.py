"""Serial isolated controller. The actor request matches tools.runner byte for byte by default."""
from tools.runner import *
import struct,subprocess,contextlib,sys
class Trace:
 def __init__(self,pod,name):
    assert re.fullmatch('lab-[a-f0-9]{12}',pod)
    root=WORK/pod
    active=ROOT/(root/'active').read_text().strip()
    self.identity=(active/'identity').read_text().splitlines()
    self.model=self.identity[2]
    assert self.model in [m['id'] for m in api('/v1/models',isolated=True)['data']]
    assert (active/'plugins').exists()
    self.folder=WORK/'trace'/label(name);self.folder.mkdir(exist_ok=False,parents=True)
    self.relay=WORK/'relay'/label(name);self.relay.mkdir(exist_ok=False,parents=True)
    config=dict(pod=pod,identity=self.identity,plugin=(active/'plugins').read_text(),script=sha(Path(__file__).read_bytes()))
    (self.relay/'config.json').write_text(json.dumps(config))
    self.proc=subprocess.Popen(['bin/cluster','k','exec','-i',pod,'-c','editor','--','sh','-ec','cd /tmp;exec python -u worker.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 def close(self):
    self.proc.stdin.close();assert self.proc.wait(timeout=30)==0
 def command(self,args,blob=None):
    self.proc.stdin.write((json.dumps(args)+'\n').encode())
    if blob:self.proc.stdin.write(blob)
    self.proc.stdin.flush()
 def trial(self,case,ref,mode=1,layer=-1,row=0,count=0,donor=None,probs=False):
    dataset,digest=ref
    data,version,rows=manifest(dataset);r=next(r for r in rows if r['sha']==digest)
    im=(data/(digest+'.png')).read_bytes();assert sha(im)==digest
    image=dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))
    payload=dict(model=self.model,stream=False,temperature=0,max_tokens=16,reasoning_effort='off',
       messages=[dict(role='system',content=SYSTEM),dict(role='user',content=[dict(type='text',text=r['question']),image])],
       response_format=dict(type='json_schema',json_schema={'name':'option','schema':{'type':'integer','enum':[0,1,2,3]}}))
    if probs:payload.update(logprobs=True,top_logprobs=4)
    return self.capture(case,ref,version,payload,mode,layer,row,count,donor)
 def capture(self,case,ref,version,payload,mode,layer,row,count,donor):
    target=self.folder/label(case);target.mkdir(exist_ok=False)
    body=json.dumps(payload).encode()
    params=[mode,layer,row,count]
    self.command(['begin',params,len(donor) if donor else 0],donor)
    assert self.proc.stdout.readline()==b'OK\n'
    t=time.monotonic();finish='transport';result={}
    try:
        result=api('/v1/chat/completions',body,True)
        assert result['model']==self.model
        c=result['choices'][0];finish=c['finish_reason']
    finally:
        log=dict(request=sha(body),limit=payload['max_tokens'],ms=(time.monotonic()-t)*1000,finish=finish,usage=result.get('usage'))
        with (self.relay/'http.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
    raw=(c['message'].get('content') or '').strip()
    answer=dict(**log,pred=int(raw) if re.fullmatch('[0-3]',raw) and finish=='stop' else None,answer=raw,probs=c.get('logprobs'),ref=ref,version=version,mode=params,donor=sha(donor) if donor else None)
    (target/'answer.json').write_text(json.dumps(answer))
    self.command(['result'])
    heads=[]
    for part in ['d','v']:
        n=int(self.proc.stdout.readline())
        if not n:heads.append(None);continue
        dest=target/(part+'.trace')
        with dest.open('wb') as f:
            while n>0:
                chunk=self.proc.stdout.read(min(n,256*1024));assert chunk;f.write(chunk);n-=len(chunk)
        with dest.open('rb') as f:heads.append(struct.unpack('<10i',f.read(40)))
    return answer,heads
def main(pod,name,dataset,mode,limit='999',skip='0'):
    with contextlib.closing(Trace(pod,name)) as t:
        rows=manifest(dataset)[2]
        for i,r in enumerate(rows[int(skip):int(skip)+int(limit)],int(skip)):
            a,h=t.trial(str(i),(dataset,r['sha']),int(mode))
            if i%10==0 or int(limit)<=4:print(i,a['pred'],h,flush=True)
            if int(mode):
                assert h[0] and not h[0][6] and h[0][2]==a['usage']['prompt_tokens']
                assert h[0][5]>0
            if dataset in ['compass','bridge1','repeat'] and t.model==ID and t.identity[0]=='pi':
                b=read(WORK/'runs'/('stock-'+dataset)/(r['sha']+'.json'))
                assert a['request']==b['request'] and a['pred']==b['pred'] and a['finish']==b['finish']
if __name__=='__main__':main(*sys.argv[1:])
