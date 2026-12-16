"""Apply predeclared screen and holdout gates. Never read the final manifest."""
from ground import E
import json,statistics
def rows(arm,split='dev'):
    b=list(map(json.loads,(E/(arm+'-'+split+'.jsonl')).read_text().splitlines()))
    assert len(b)==dict(dev=52,val=36,final=48)[split]
    return b
def screen():
    before=rows('ctrl')
    gain={}
    for arm in ('plus','minus','early'):
        r=rows(arm)
        assert [z['id'] for z in r]==[z['id'] for z in before]
        gain[arm]=(sum(z['hit'] for z in r)-sum(z['hit'] for z in before),-statistics.median(z.get('error',float('inf')) for z in r))
    best=max(gain,key=gain.get)
    d=dict(dev=gain,best=best,validate=gain[best][0]>=2,advance=False)
    if d['validate'] and (E/'control2-val.jsonl').exists() and (E/'picked2-val.jsonl').exists():
        wins=[]
        for i in (1,2):
            r=rows('picked'+str(i),'val');c=rows('control'+str(i),'val')
            assert [t['id'] for t in c]==[t['id'] for t in r]
            wins.append(sum(z['hit'] for z in r)-sum(z['hit'] for z in c))
        def text(arm):return [z['passed'] for z in map(json.loads,(E/(arm+'-text.jsonl')).read_text().splitlines())]
        def native(arm):return {p.parent.name:json.load(p.open())['success'] for p in (E/'desktop'/arm).glob('*/result.json')}
        a,b=native('ctrlFixed'),native(best)
        assert a.keys()==b.keys() and len(a)==5 and len(text('ctrl'))==len(text(best))==6
        d.update(validation=wins,lost_text=[i for i,(s,t) in enumerate(zip(text('ctrl'),text(best))) if s and not t],lost_desktop=[k for k in a if a[k] and not b[k]])
        d['advance']=min(wins)>=2 and not d['lost_text'] and not d['lost_desktop']
    return d
if __name__=='__main__':
    decision=screen()
    (E/'decision.json').write_text(json.dumps(decision,indent=2))
    print(decision)
