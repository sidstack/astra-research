from pathlib import Path
import json,math,hashlib,collections
import numpy as np
A=Path('traces/astra02')
def read(t,k):return (A/t/k).read_bytes()
def load(t,k,dtype='<u2'):
 v=np.frombuffer(read(t,k),dtype=dtype)
 if dtype=='<u2':return (v.astype('<u4')<<16).view('<f4')
 return v
def margin(t):
 x=load(t,'40.logits','<f4')
 return float(np.logaddexp(x[1114],x[2438])-np.logaddexp(x[6105],x[11855]))
def data(t):return json.loads(read(t,'output.json'))
def ans(t):return data(t)['choices'][0]['message']['content'].strip().lower()
def row(t):return dict(tag=t,margin=margin(t),answer=ans(t))
def routes(t,l):
 site=lambda k,d='<u2':load(t,str(l)+'.'+k,d)
 ids=site('ids','<i4')
 scores=site('router')
 weights=site('weights')
 assert len(set(ids))==8 and min(ids)>=0 and max(ids)<256
 assert min(scores[ids])>=sorted(scores)[-8]
 z=np.exp(scores[ids]-max(scores))
 assert max(abs(z/sum(z)-weights))<.006
 ex=np.stack([site('expert'+str(i)) for i in range(8)])
 contrib=weights[:,None]*ex
 shared=site('shared')
 gate=site('gate')[0]
 ffn=site('ffn')
 err=lambda v:float(np.linalg.norm(ffn-v)/np.linalg.norm(ffn))
 return dict(ids=ids.tolist(),weights=weights.tolist(),norm=np.linalg.norm(contrib,axis=1).tolist(),gate=float(gate),error=err(sum(contrib)+shared*gate),sigerror=err(sum(contrib)+shared/(1+np.exp(-gate))))
def run():
 assert all(read('pi','40.logits')==read(x,'40.logits') for x in ['pi2','piFull','piroute','pimixid'])
 assert data('stockControl')['choices']==data('piFull')['choices']
 for i in range(2):
    file=str(i)+'--logits.bin'
    assert (A.parent/'stockPi2'/file).read_bytes()==(A.parent/'piFull'/file).read_bytes()
 sites=['tokens','-1.visual','-1.wide']+[str(l)+'.'+k for l in range(40) for k in ('read','mix','ffn')]
 diff=[s for s in sites if read('base',s)!=read('pi',s)]
 assert diff[0]=='3.mix'
 result={}
 for t,d in [('pi','base'),('base','pi')]:
    for l in [3,19,35,39]:
        for source in [t,d,d+'cf']:
            m=t+'route'+str(l)+source
            for x in ['ids','weights']:assert read(m,f'{l}.{x}')==read(source,f'{l}.{x}')
    R=[routes(t,l) for l in range(40)]
    result[t]=dict(routes=R)
    print(t, R[-1],max(r['error'] for r in R),max(r['sigerror'] for r in R))
    for k in ['mix','shared','h8']:
        jobs=[t[0]+str(j)+'_'+str(i) for j in (3,6,9,12,15,21) for i in [1,2]]
        scores=[(margin(tag+k)-margin(tag))*(1 if tag.endswith('1') else -1) for tag in jobs]
        hits=[[ans(tag+suffix)==('red' if tag.endswith('1') else 'blue') for tag in jobs] for suffix in ['',k]]
        result[t][k]=dict(delta=scores,hits=hits)
        print(t,k,[sum(h) for h in hits],round(np.mean(scores),3),sum(s>0 for s in scores))
 assert data('base')['indices']==data('pi')['indices']
 trials=[row(p.name) for p in sorted(A.iterdir()) if (p/'40.logits').exists() and (p/'output.json').exists()]
 result.update(trials=trials,first=diff[0])
 Path('run/causal.json').write_text(json.dumps(result,indent=2))
 print('trials',len(trials))
if __name__=='__main__':run()
