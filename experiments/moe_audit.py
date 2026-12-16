"""Collect only existing forward rows and verify the minimal read-only B39 slices, if available."""
from .readtrace import load,WORK,read,sha
from .writers import loadweights,roundbf
from .screen import tensor_info
from .state import S
from .recurrent import relative
from .action_path import label
from .digit_channel import cohort
from .livefig import records
import itertools,json,numpy as np,sys
A=WORK/'audit'
def capture():
    rows=[];x=[];y=[]
    def add(a,v,d,layer,mask=True,**meta):
        assert v.shape==(81,2048)
        out=d[26,80].ravel() if mask else np.zeros(2048,'f4')
        x.append(v[79]);y.append(out)
        rows.append(dict(layer=layer,observed=mask,request=a['request'],**meta))
    for i in range(24):
        for k in S:
            for run in ['features','deskreview']:
                a,v,d=load(run,f'{i}-{k}')
                add(a,v,d,run,run=='features',i=i,c=k)
    for j,r in enumerate(read(WORK/'replication/manifest.json')):
        a,v,d=load('newroles',f'{j}-0')
        add(a,v,d,'new',False,i=j,c=label(r['wrong'],r['saved']))
    for r in cohort():
        a,v,d=load(r['folder'],r['i'])
        add(a,v,d,'spatial',False,i=r['i'],source=r['folder'],group=r['group'],task=r['f'],label=r['label'])
    for run in ['late-evidence','memoryswap','valpair']:
        for p in read(WORK/'plans'/run/'plan.json'):
            if p.get('kind') in ('self','write80') or p['condition']==p['donor']:continue
            a,v,d=load(run,p['tag'])
            assert p['sha']==a['donor']
            add(a,v,d,run,tag=p['tag'],i=p['case'],c=p['condition'],donor=p['donor'],kind=p.get('kind',p.get('factor')))
    for arm in ['amp','bound','sham']:
        for t in records(arm):
            a,v,d=load('obs-'+arm,t['name'])
            add(a,v,d,arm,tag=t['name'],app=t['app'],c=t['state'])
    print(len(rows),sum(t['observed'] for t in rows))
    (WORK/'expert-rows.json').write_text(json.dumps(rows))
    np.savez(WORK/'expert-rows.npz',x=np.stack(x),y=np.stack(y))
def files(fn):
    with (A/(fn+'.bin')).open('rb') as f:
        while data:=f.readline():
            k,n,s,e,t,d,tr,pl=json.loads(data)
            z=f.read(n);v=tensor_info()[k]
            assert k.startswith('blk.39.') and v[2:6]==[n,s,e,t] and sha(z)==d==v[6]
            yield k,s,e,tr,pl,z
def routing():
    W=loadweights('expert-base')
    U=W['blk.39.ffn_gate_inp.weight']
    a=np.load(WORK/'expert-rows.npz')
    # The known first FFN uses 8 active experts. Bracket round-off ties on the measured score.
    Q=a['x']@U.T
    assert Q.shape==(len(a['x']),256)
    return Q
def choose():
    assert len(list(files('expert-base')))==7
    Q=routing()
    keep=sorted(set(np.argsort(-Q,axis=1,kind='stable')[:,:8].ravel().tolist())|
             set(np.argsort(-roundbf(Q),axis=1,kind='stable')[:,:8].ravel().tolist()))
    assert len(keep)<=180
    (A/'active39.txt').write_text(','.join(map(str,keep)))
    print(len(keep),'active',len(Q),'observations',Q.std())
def verify():
    active=[int(i) for i in (A/'active39.txt').read_text().split(',')]
    found=[k for k,*_ in files('expert-active')]
    assert found==[f'blk.39.ffn_{op}_exps.{i}.weight' for i in active for op in ['gate_up','down']]
    print('verified',len(active),'active B39 pairs')
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
