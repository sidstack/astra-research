from pathlib import Path
import urllib.request,json,sys,base64,hashlib,struct,time,os
os.chdir('/tmp')
A=Path('astra02')
url='http://127.0.0.1:18105'
def request(uri,body):
 req=urllib.request.Request(url+uri,json.dumps(body).encode(),{'Content-Type':'application/json'})
 try:
    with urllib.request.urlopen(req,timeout=90) as r:return r.read()
 except urllib.error.HTTPError as e:
    print(e.code,e.read()[:200]);raise
def trial(tag,i=19,j=18,changes=None,tap=True):
 folder=A/tag
 folder.mkdir()
 if changes:
    for dest,data in changes.items():(folder/(dest+'.in')).write_bytes(data)
 meta=json.load(open('factor.json'))
 parts=[dict(type='text',text='One object moved. Which moved while the camera stayed fixed? Answer red or blue, one word.')]
 for t in [i,j]:
    b=Path(f'astra02-factor/scene{t}.png').read_bytes()
    assert hashlib.sha256(b).hexdigest()==meta[t]['sha256']
    parts.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(b).decode())))
 body=dict(model='qwen4-35b-a3b-iq4r-pi-radiance-mtp-512k',temperature=0,reasoning_effort='off',messages=[dict(role='user',content=parts)],max_tokens=16,logprobs=True,top_logprobs=20)
 request('/reset_prefix_cache',{})
 if tap:(A/'arm').write_text(tag)
 try:
    t=time.monotonic()
    r=json.loads(request('/v1/chat/completions',body))
    r['time']=time.monotonic()-t
 finally:
    if (A/'arm').exists():(A/'arm').unlink()
 r.update(indices=[i,j],patches=list(changes or {}))
 (folder/'output.json').write_text(json.dumps(r))
 assert not r['usage']['prompt_tokens_details']['cached_tokens']
 ans=r['choices'][0]['message']['content']
 if tap:
    logits=(folder/'40.logits').read_bytes()
    def l(k):return struct.unpack_from('<f',logits,k*4)[0]
    margin=l(1114)-l(6105)
    assert len((folder/'tokens').read_bytes())==4*r['usage']['prompt_tokens']
 else:margin=None
 print(tag,repr(ans),margin,flush=True)
 return margin,ans
if __name__=='__main__':trial(sys.argv[1],*map(int,sys.argv[2:]),tap=not sys.argv[1].startswith('stock'))
