"""Final checks of evidence, reproducible counts and exact paired tests."""
from pathlib import Path
import json, math, statistics, collections
from report import E,read,dump,desktop,names,pair,p95,rows
from extra import analyze
def p_value(w,l):
    return min(1,2*sum(math.comb(w+l,x) for x in range(1+min(w,l)))/2**(w+l))
def main():
    analyze()
    checks=json.loads((E/'checks.json').read_text())
    assert all(v==1 for v in checks['starts'].values())
    assert not any(checks['mapping_changes'].values())
    assert len(read(E/'router-load.jsonl'))==60
    cases=read(E/'geometry/router/raw.jsonl')
    assert len(cases)==48
    pens=[json.loads(p.read_text()) for p in sorted((E/'pen').glob('*/result.json'))]
    assert len(pens)==24
    summary={}
    for label,cells in [('one_request',cases),('native',pens)]:
        groups=collections.defaultdict(dict)
        for z in cells:groups[(z['kind'],str(z.get('dim',z.get('w'))))][z['unit']]=z
        assert len(cells)==2*len(groups)
        wins=sum(v['pixels']['hit'] and not v['normalized']['hit'] for v in groups.values())
        losses=sum(v['normalized']['hit'] and not v['pixels']['hit'] for v in groups.values())
        total={u:sum(v[u]['hit'] for v in groups.values()) for u in ['normalized','pixels']}
        summary[label]=dict(pairs=len(groups),totals=total,wins=wins,losses=losses,paired_p=p_value(wins,losses),
            families={fam:[sum(v[u]['hit'] for (f,_),v in groups.items() if f==fam) for u in ('normalized','pixels')] for fam in sorted({f for f,_ in groups})},
            times={u:round(sum((z['ms']/1000 if 'ms' in z else z['seconds']) for z in cells if z['unit']==u),2) for u in total})
    load=read(E/'router-load.jsonl')
    mem=[list(map(int,l.split())) for l in (E/'routed-memory.tsv').read_text().splitlines() if len(l.split())==5]
    start,end=min(z['started'] for z in load),max(z['started']+z['ms']/1000 for z in load)
    live=[r for r in mem if start<=r[0]<=end]
    summary['load']=dict(start=start,duration=end-start,seconds_sampled=len(live),peak_vram_gib=max(r[1] for r in live)/2**30 if live else None,peak_cgroup_gib=max(r[2] for r in live)/2**30 if live else None,
                         stream_tokens=sum(r.get('usage',{}).get('completion_tokens',0) for r in load),listener_yes=sum(r['role']=='listener' and r['output'].lower().strip().rstrip('.')=='yes' for r in load))
    summary['native_runs']=[]
    for arm in ['ctrlFixed','early','againControl','againEarly']:
        r=desktop(arm)
        assert len(r)==5
        for k,z in r.items(): assert desktop('ctrlFixed')[k]['start_sha']==z['start_sha']
        summary['native_runs'].append(dict(name=arm,metrics=dict(success=sum(z['success'] for z in r.values()),actions=sum(z['actions'] for z in r.values()),seconds=round(sum(z['seconds'] for z in r.values()),2),false_claims=sum(z['failed_claim'] for z in r.values()))))
    assert json.load((E/'handback.json').open())['state']=='ready'
    assert json.load((E/'export-restore.json').open())['sha256']==json.load((E/'tensors.json').open())['pi']['sha256']
    assert not (E/'decision.json').read_text().count('true')
    assert not list(E.glob('*-final.jsonl'))
    dump('summary.json',summary)
    print(summary)
if __name__=='__main__':main()
