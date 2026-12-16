"""Original frozen decision logic. No evaluation outside dev unless eligibility has been recorded."""
from .checks import *
from functools import lru_cache
from pathlib import Path
import numpy as np
ARMS='merge_low merge_high patch_low patch_high pos_low pos_high gain_low gain_high swap_early swap_late query_low query_high'.split()
BASE='3e76979973a51a92bbe39a61369cee6d894073d73636d90eeea693e4591f70f5'
PI='29d86083e2f4a926e2e1cd17e76c97d3f7c8b7bbbf9d796b717af52d34cdd99f'
@lru_cache(None)
def tensor_info():
    out={}
    for line in (WORK/'audit/tensors.jsonl').open():
        r=json.loads(line)
        if isinstance(r[0],str):out[r[0]]=r
    return out
def artifact(tag):
    root,=[p.parent for p in WORK.glob('lab-*/'+tag+'/identity')]
    assert not (root/'plugins').exists()
    arm,digest,model,exe=(root/'identity').read_text().splitlines()
    assert len(digest)==64 and exe=='0a70734e3b4e70f4b244288808761773134d30344770a0661360d282e09f522b'
    if arm=='base':assert digest==BASE
    elif arm in ('pi','noop'):assert digest==PI
    else:assert digest not in [BASE,PI]
    assert model==ID.replace('-pi-','-') if arm=='base' else model==ID
    if arm not in ('pi','base'):
        export=read(root/'export.json')
        assert export['name']==arm and export['parent']==PI
        keys=set()
        for e in export['edits']:
            name=e['key']
            assert name not in keys;keys.add(name)
            n,off,num,shape,enc,dtype,p,b=tensor_info()[name]
            assert (e['source'],e['offset'],e['bytes'])==(p,off,num) and (e['result']==p)==(arm=='noop')
            if arm.startswith('swap_'):assert e['result']==b
        assert keys
    else:export=None
    for field in ['ready','health','engine.yaml','startup','source.yaml','warm.log']:
        assert (root/field).is_file()
    assert len(read(WORK/'smoke'/(tag+'-warm')/'responses.json'))==2
    peak=None
    if (root/'memory').exists():
        vals=list(map(int,(root/'memory').read_text().split()))
        assert max(vals)<=34208743424
        peak=max(vals)
    return dict(tag=tag,arm=arm,pod=root.parent.name,digest=digest,model=model,exe=exe,export=export,
        source=sha((root/'source.yaml').read_bytes()),config=sha((root/'engine.yaml').read_bytes()),peak=peak)
def pair(ds,ref,tag):
    name=tag+'-'+ds
    cc,B=load_run(name);baseline,A=load_run(ref+'-'+ds)
    assert cc['endpoint']==baseline['endpoint']=='isolated' and cc['effort']=='off'
    assert cc['artifact']==artifact(tag)['digest'] and baseline['artifact']==artifact(ref)['digest']
    assert [x['sha'] for x in A]==[x['sha'] for x in B]
    if cc['model']==baseline['model']:assert [x['request'] for x in A]==[x['request'] for x in B]
    for k in cc:
        if k not in ('artifact','model'):assert cc[k]==baseline[k]
    def outcome(items):
        a,b=map(list,zip(*items))
        return dict(fixed=sum(y['hit'] and not x['hit'] for x,y in items),
              lost=sum(x['hit'] and not y['hit'] for x,y in items),
              net=sum(int(y['hit'])-int(x['hit']) for x,y in items),
              switch=sum(x['pred']!=y['pred'] for x,y in items),**summarize(b))
    items=list(zip(A,B,strict=True));scores=outcome(items)
    assert not scores['transport']
    keyset=sorted({x['family'] for x in A});scores['family']={f:outcome([p for p in items if p[0]['family']==f]) for f in keyset}
    scores['by_group']=[sum(int(y['hit'])-int(x['hit']) for x,y in items if x['group']==g) for g in sorted({x['group'] for x in A})]
    return scores
def result(tag):
    meta=artifact(tag)
    a,b=[pair(ds,'stock',tag) for ds in ['compass','bridge1']]
    d=a['by_group']+b['by_group']
    samples=np.random.default_rng(8021).choice(d,(10000,len(d)),replace=True).sum(1)/168
    return dict(**meta,compass=a,bridge1=b,n=168,net=sum(d),correct=a['correct']+b['correct'],fixed=a['fixed']+b['fixed'],
        lost=a['lost']+b['lost'],ci=np.percentile(samples,[2.5,97.5]).tolist())
def rank(rows):
    eligible=sorted([x for x in rows if x['net']>0],key=lambda x:(-x['net'],-x['bridge1']['net'],x['arm']))
    return [x['arm'] for x in eligible[:3]]
def collect(partial=False):
    controls=[result(t) for t in ['stock','roundtrip','refbase']]
    assert all(not equivalence('stock-'+d,'roundtrip-'+d)['changes'] for d in ('compass','bridge1','repeat'))
    assert [q['trajectory'] for q in episodes('stock-dev')]==[q['trajectory'] for q in episodes('roundtrip-dev')]
    assert all(not v['losses'] and not v['gains'] for v in paired_guard('stock','roundtrip').values())
    rr=[]
    for arm in ARMS:
        tag='scr-'+arm
        if partial and not list(WORK.glob('lab-*/'+tag+'/stopped')):continue
        r=result(tag);assert r['arm']==arm and r['peak'] is not None
        rr.append(r)
    assert len({x['digest'] for x in rr})==len(rr)
    return dict(controls=controls,rows=rr,promote=None if partial else rank(rr))
def report(mode='summary'):
    q=collect(mode=='partial')
    for r in q['controls']+q['rows']:
        print(r['arm'],r['compass']['correct'],r['bridge1']['correct'],r['net'],r['fixed'],r['lost'])
    if q['promote'] is not None:
        print('PROMOTE',q['promote'])
        p=WORK/'screen.json'
        if p.exists():assert read(p)==q
        else:p.write_text(json.dumps(q,indent=2))
def selected():
    q=read(WORK/'screen.json');assert q==collect()
    print(*q['promote'])
def advance(arm):
    q=read(WORK/'screen.json')
    assert arm in q['promote']
    tag='top-'+arm;meta=artifact(tag);parent=next(r for r in q['rows'] if r['arm']==arm)
    assert meta['digest']==parent['digest'] and meta['export']['edits']==parent['export']['edits'] and meta['config']==parent['config']
    for ds in ['dev','preserve','codecheck']:
        c=read(WORK/'relay'/(tag+'-'+ds)/'config.json')
        assert c['interface']=='strict' and c['artifact']==meta['digest'] and c['model']==ID
    a=paired('stock-dev',tag+'-dev');b=paired('roundtrip-dev',tag+'-dev')
    repeat=pair('repeat','stock',tag)
    guard=paired_guard('stock',tag)
    x=a['after'];y=a['before']
    flags=dict(gain=x['success']>=y['success']+2,noop=x['success']>b['before']['success'],repeat=repeat['net']/168>=-.02,
           false_completion=x['premature']<=y['premature'],median=x['median']<=y['median']*1.1,
           p95=x['p95']<=y['p95']*1.2,tools=not guard['tools']['losses'],
           **{'preserve_'+k:v['after']>=v['before'] for k,v in guard.items()})
    return dict(**meta,eligible=all(flags.values()),flags=flags,paired=a,noop=b,repeat=repeat,guard=guard)
def decision():
    q=read(WORK/'screen.json');assert q==collect()
    rr=[advance(a) for a in q['promote']]
    eligible=[r for r in rr if r['eligible']]
    ranking=sorted(eligible,key=lambda r:(-r['paired']['after']['success'],r['paired']['after']['premature'],r['paired']['after']['p95']))
    decision=ranking[0]['arm'] if ranking else None
    out=dict(arms=rr,selected=decision)
    p=WORK/'original-decision.json'
    if p.exists():assert read(p)==out
    else:p.write_text(json.dumps(out,indent=2))
    print(decision)
    for r in rr:print(r['arm'],r['paired']['after'],[k for k,v in r['flags'].items() if not v])
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
