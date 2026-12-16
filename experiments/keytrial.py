"""Serial isolated relay for predeclared key swaps. No labels or patch data in the request."""
from .trace import Trace,WORK,sha,read,sys,contextlib
from .binding import payload,P
def run(pod,folder):
    from .trace import Trace
    root=WORK/'plans'/folder
    rows={r['name']:r for r in read(P/'binding/rows.json')}
    with contextlib.closing(Trace(pod,folder)) as t:
        assert t.identity[0]=='pi'
        for i,r in enumerate(read(root/'plan.json')):
            z=rows[r['name']]
            source=payload(z,t.model)
            binary=(root/(r['tag']+'.bin')).read_bytes()
            assert sha(binary)==r['sha']
            a,hd=t.capture(r['tag'],['binding',r['name']],z['sha'],source,*r['params'],binary)
            assert hd[0] and not hd[0][6] and hd[0][7]==1 and hd[0][2]==a['usage']['prompt_tokens']
            if i%20==0:print(i,r['tag'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
