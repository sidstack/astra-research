"""Run frozen intervention plans over the isolated endpoint only."""
from .trace import *
def patches(pod,name,job=None):
    p=WORK/'plans'/label(name)
    with contextlib.closing(Trace(pod,job or name)) as t:
        plan=read(p/'plan.json')
        for i,item in enumerate(plan):
            tag=item['tag'];donor=(p/(tag+'.bin')).read_bytes()
            assert sha(donor)==item['sha'] and item['ref'][0] in ['compass','bridge1','repeat','bridge0']
            ans,heads=t.trial(tag,item['ref'],*item['params'],donor=donor)
            if i%20==0:print(i,tag,ans['pred'],heads[0],flush=True)
            assert heads[0] and heads[0][7]==1 and heads[0][6]==0
if __name__=='__main__':patches(*sys.argv[1:])
