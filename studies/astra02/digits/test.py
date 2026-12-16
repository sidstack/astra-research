from probe import *
from patch import bf,encode
jobs=json.load(open('digits/jobs.json'))
def result(tag):return json.loads((A/tag/'response').read_text())
def tokens(r):return [x['id'] for x in r['choices'][0]['logprobs']['content']]
def text(r):return r['choices'][0]['message']['content']
def trial(t,key,pos=0,changes=None):
 d=A/t
 if (d/'response').exists():return result(t)
 d.mkdir()
 for site,raw in (changes or {}).items():(d/(site+'.in')).write_bytes(raw)
 req=dict(jobs[key]['body'],logprobs=True,top_logprobs=5)
 request('/reset_prefix_cache',{})
 if pos:(A/'arm').write_text(t+' '+str(pos))
 try:
    r=json.loads(request('/v1/chat/completions',req))
 finally:
    if (A/'arm').exists():(A/'arm').unlink()
 r.update(pos=pos,key=key,tag=t,changes=list(changes or {}))
 assert not r['usage']['prompt_tokens_details']['cached_tokens']
 (d/'response').write_text(json.dumps(r))
 if pos:
    assert len((d/'40.logits').read_bytes())==993280
    inp=struct.unpack('<i',(d/'tokens').read_bytes())[0]
    assert inp==tokens(r)[pos-1],(t,inp,tokens(r)[:pos])
 return r
def position(k):
 b,p=[tokens(result(a+k)) for a in ['base','pi']]
 return next((i for i,(x,y) in enumerate(zip(b,p)) if x!=y),1)
def run(m,kind):
 for k in jobs:
    pos=position(k) if kind=='c' else 0
    if kind:assert pos>0
    r=trial(kind+m+k,k,pos)
    print(k,pos,text(r)[:45],flush=True)
    if kind:
        orig=result(m+k)
        assert tokens(r)==tokens(orig),(k,text(orig),text(r))
def read(t,k):return (A/t/k).read_bytes()
def experiment(m,other,key,sites,label,mode='pair'):
 dst,src=['c'+a+key for a in [m,other]]
 p=position(key)
 rb,rs=result(dst),result(src)
 assert tokens(rb)[:p]==tokens(rs)[:p]
 changes={}
 for k in sites:
    v=read(src,k)
    if mode=='id':v=read(dst,k)
    if mode=='shuffle':
        import random
        z=bf(v);random.Random(549).shuffle(z);v=encode(z)
    changes[k]=v
 tag='x'+m+key+'_'+label
 r=trial(tag,key,p,changes)
 assert tokens(r)[:p]==tokens(rb)[:p]
 if mode=='id':assert read(dst,'40.logits')==read(tag,'40.logits')
 a,b=tokens(rb)[p],tokens(rs)[p]
 def margin(k):
    v=read(k,'40.logits')
    return struct.unpack_from('<f',v,4*b)[0]-struct.unpack_from('<f',v,4*a)[0]
 print(tag,round(margin(dst),3),round(margin(tag),3),tokens(r)[p]==b,text(r)[:42],flush=True)
if __name__=='__main__':
 m=sys.argv[1]
 if sys.argv[2] in ['stock','capture']:run(m,'' if sys.argv[2]=='stock' else 'c')
 else:
    other='pi' if m=='base' else 'base'
    for key in jobs:
        if tokens(result(m+key))==tokens(result(other+key)):continue
        experiment(m,other,key,['39.mix'],'identity','id')
        for l in [3,7,11,15,19,23,27,31,35,39]:
            experiment(m,other,key,[f'{l}.mix'],f'm{l}')
        for l in [19,31,35,39]:
            experiment(m,other,key,[f'{l}.ffn'],f'f{l}')
        experiment(m,other,key,['39.shared'],'shared')
