from probe import *
import random,math
def data(tag,f):return (A/tag/f).read_bytes()
def job(tag,i,j,changes=None,stock=False):
 if (A/tag/'output.json').exists():return
 trial(tag,i,j,changes=changes,tap=not stock)
def refs(m):
 for b in range(0,24,3):
    for k in (1,2):
        for i,j in [(b+k,b),(b,b+k)]:
            t=f'{m}{i}_{j}'
            job(t,i,j,stock=m.startswith('raw'))
            if m.startswith('raw'):continue
            assert len(data(t,'40.streams'))==16384
            clean=json.loads(data('raw'+t,'output.json'))['choices'][0]
            r=json.loads(data(t,'output.json'))['choices'][0]
            assert clean['message']['content']==r['message']['content']
            s=clean['logprobs']['content'][0]['top_logprobs']
            h=r['logprobs']['content'][0]['top_logprobs']
            assert [a['token'] for a in h[:5]]==[a['token'] for a in s[:5]]
            assert max(abs(x['logprob']-y['logprob']) for x,y in zip(s[:5],h[:5]))<1e-5
def patchpair(name,t,d,i,j):
 x,y=data(t,'40.streams'),data(d,'40.streams')
 assert data(t,'tokens')==data(d,'tokens')
 for mask in [0,15]+list(range(1,15))+[16]:
    tag=f'{name}{i}_{j}_{mask}'
    if mask!=16:
        v=b''.join((y if mask>>k&1 else x)[k*4096:(k+1)*4096] for k in range(4))
    else:
        v=bytearray()
        for k in range(4):
            ix=list(range(2048));random.Random(i*270+j*17+k).shuffle(ix)
            for idx in ix:v+=y[4096*k+2*idx:4096*k+2*idx+2]
    job(tag,i,j,changes={'40.streams':v})
    assert data(tag,'40.streams')==x
    if mask in [0,15]:assert data(tag,'40.logits')==data(t if mask==0 else d,'40.logits'),tag
if __name__=='__main__':
 mode=sys.argv[1]
 if mode in ['rawsp','rawsb','sp','sb']:refs(mode)
 elif mode=='move':
    for b in range(0,24,3):
        for i,j,u,v in [(b+2,b,b+1,b),(b,b+2,b,b+1)]:
            patchpair('sm',f'sp{i}_{j}',f'sp{u}_{v}',i,j)
 elif mode=='checkpoint':
    for b in range(0,24,3):
        for k in (1,2):
            for i,j in [(b+k,b),(b,b+k)]:
                patchpair('sc',f'sb{i}_{j}',f'sp{i}_{j}',i,j)
