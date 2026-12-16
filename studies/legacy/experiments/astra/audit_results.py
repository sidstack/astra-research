"""Offline review with Python stdlib. Reads only project evidence, no test manifests."""
import hashlib,json,statistics,math
from pathlib import Path
from report import E,read,pair,desktop,names
from select_arm import screen,rows

def receipt(stem):
    return json.loads((E/(stem+'.json')).read_text())

def check():
    control=rows('ctrl')
    arms={k:rows(k) for k in names}
    original=receipt('tensors')['pi']['sha256']
    for step in ('ctrl','ref','restore'):
        export=receipt('export-'+step)
        assert export['sha256']==original and export['planes']==[]
    assert receipt('handback')['state']=='ready'
    assert receipt('handback')['active']==receipt('handback')['pi']['id']
    assert not list(E.glob('*-val.jsonl')) and not list(E.glob('*-final.jsonl'))
    assert receipt('decision')==json.loads(json.dumps(screen()))
    assert not screen()['validate']
    for k in ('plus','minus','early'):
        export=receipt('export-'+k)
        assert export['sha256']!=original
        expected={'v.pos.weight'} if k!='early' else {f'blk.{i}.attn_{x}.weight' for i in (3,7) for x in ('k','qg','v','output')}
        assert {p['name'] for p in export['planes']}==expected
        assert all(p['before']!=p['after'] for p in export['planes'])
    summary=receipt('results')
    for arm,points in arms.items():
        assert all(z['finish']=='stop' and z['point'] and type(z['hit'])==bool for z in points)
        assert pair(control,points)==summary[arm]['grounding']
        assert desktop('ctrlFixed' if arm=='ctrl' else arm)==summary[arm]['native']
        assert sum(z['passed'] for z in read(E/(arm+'-views.jsonl')))==summary[arm]['views']
        assert sum(z['passed'] for z in read(E/(arm+'-text.jsonl')))==summary[arm]['sentinels']
    assert pair(control,rows('repeatControl'))['changed_points']==0
    assert pair(arms[screen()['best']],rows('repeatPicked'))['changed_points']==0
    for app in desktop('ctrlFixed'):
        assert len({desktop(a)[app]['start_sha'] for a in ['ctrlFixed','plus','minus','early','againControl','againEarly']})==1
    screen_counts=[]
    for arm,points in arms.items():
        metrics={}
        for kind in ['text','icon']:
            subset=[z for z in points if z['kind']==kind]
            assert len(subset)==26
            metrics[kind+' / 26']=sum(z['hit'] for z in subset)
        metrics['wrong in all arms']=sum(not r['hit'] and not any(x['hit'] for x in group) for r,group in zip(points,zip(*arms.values())))
        metrics['moved closer']=sum(z['error']<r['error'] for z,r in zip(points,control))
        metrics['moved farther']=sum(z['error']>r['error'] for z,r in zip(points,control))
        screen_counts.append(dict(name=names[arm],metrics=metrics))
    # Count actual target outcomes, including base-only and Pi-only development successes.
    history=receipt('history')['screenspot']
    cases=[]
    for i,z in enumerate(control):
        hi=next(r['hits'] for r in history if r['id']==z['id'])
        cases.append(dict(id=z['id'],kind=z['kind'],application=z['app'],historical_pi=hi['dev-pi-1824'],
                          historical_base=hi['dev-base-1826'],matched={k:v[i]['hit'] for k,v in arms.items()}))
    old=[z for z in cases if z['historical_base'] and not z['historical_pi']]
    assert all(x['id']==y['id'] for x,y in zip(cases,control))
    return dict(screen=screen_counts,base_only=len(old),
                recovered={arm:sum(z['matched'][arm] for z in old) for arm in names},cases=cases)
if __name__=='__main__':
    report=check()
    path=E/'diagnostic.json'
    if path.exists():assert json.loads(path.read_text())==report
    else:path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
