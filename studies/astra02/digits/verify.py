from score import *
import numpy as np
def inspect(t):
 r=result(t);p=r['pos'];key=r['key']
 stock=result(t[1:])
 assert tok(r)==tok(stock)
 assert struct.unpack('<i',read(t,'tokens'))[0]==tok(stock)[p-1]
 x=np.frombuffer(read(t,'40.logits'),'<f4')
 z=stock['choices'][0]['logprobs']['content'][p]['top_logprobs']
 e=[abs(float(x[v['id']]-x[z[0]['id']])-(v['logprob']-z[0]['logprob'])) for v in z if v['logprob']>-100]
 return dict(position=p,input=tok(stock)[p-1],max_error=max(e),n=len(e))
if __name__=='__main__':
 out={}
 for a in ['base','pi']:
    for k in jobs:
        t='c'+a+k
        if (A/t/'response').exists():out[t]=inspect(t)
 print(len(out),max(x['max_error'] for x in out.values()),min(x['n'] for x in out.values()))
 Path('digits/equality.json').write_text(json.dumps(out,indent=2))
