"""Sanitised development inventory. Never copy task text or gate-protected pixels."""
import collections,json,re,statistics,hashlib
from pathlib import Path
E=Path(__file__).parent/'evidence'
S=Path('artifacts/screenspot')
def records(stem):
    rows=list(map(json.loads,(S/(stem+'.jsonl')).read_text().splitlines()))
    assert len(rows)==52
    return {r['id']:r for r in rows}
files=['dev-pi-1824','dev-base-1826','strelka-router','coordinate-v1/pi-pair','coordinate-v1/pi-object','coordinate-v1/pi144-pair']
q={s:records(s) for s in files}
out=[]
for key,r in q[files[0]].items():
    a,b,c,d=r['bbox'];w,h=r['img_size']
    hits={}
    for k,items in q.items():
        z=items[key];x,y=z['point'];x*=w/1000;y*=h/1000
        assert z['hit']==(a<=x<=c and b<=y<=d)
        hits[k]=z['hit']
    x,y=r['point'];dx=x*w/1000-(a+c)/2;dy=y*h/1000-(b+d)/2
    out.append(dict(id=key,app=r['application'],kind=r['ui_type'],hits=hits,error_pixels=[round(dx,2),round(dy,2)],
                    diagnosis='hit' if hits[files[0]] else 'near miss' if abs(dx)<=(c-a)*1.5 and abs(dy)<=(d-b)*1.5 else 'grounding or referent ambiguous'))
c=json.loads((S/'crop-v1/paired.json').read_text())
crop={k:sum(r['hit'] for r in v) for k,v in c.items()}
history={}
for suffix in ['verified','verified-sol-pi','v2.1','v2.1-pi50']:
    b=Path('/srv/media0/migration/opendive-osworld-'+suffix)
    rows=[]
    for f in sorted(b.glob('results/pi/*/result.json')):
        d=json.loads(f.read_text());s=(f.parent/'agent.log').read_text()
        other,before=(b/'results/sol'/f.parent.name/'result.json',f.parent/'initial.png')
        trace=[json.loads(l.split(' proposed ',1)[1]) for l in s.splitlines() if l.startswith('Step ') and ' proposed {' in l]
        repeat=sum(a==b and a['action'] not in ('type','replace_line','done') for a,b in zip(trace,trace[1:]))
        signals=[]
        if 'unavailable on this layout' in s or 'Unsupported key' in s:signals+=['keyboard dispatch failure']
        if 'Step limit' in s:signals+=['budget exhausted']
        if 'token limit' in s:signals+=['response truncated']
        if 'Unable to ' in s:signals+=['unverified outcome']
        if d['exit']==0 and not signals and d['score']==0:signals+=['possible false completion or grading mismatch']
        if repeat>1:signals+=['repeated proposals, recovery uncertain']
        if d['exit'] and not signals:signals+=['unclassified error']
        rows.append(dict(task=d['task'],score=d['score'],sol=json.load(other.open())['score'] if other.exists() else None,seconds=round(d['seconds'],2),
                         steps=d['steps'],executed=s.count('Executed '),repeats=repeat,signals=signals,log_sha256=hashlib.sha256(s.encode()).hexdigest(),
                         screens=[x.name for x in f.parent.glob('*.png')],tail=[x['action'] for x in trace[-8:]]))
    history[suffix]=rows
result=dict(sources=files,screenspot=out,crops=crop,osworld=history,rocket=json.load(open('artifacts/rocket/table.json')))
(E/'history.json').write_text(json.dumps(result,indent=2))
print(collections.Counter(r['diagnosis'] for r in out),crop)
for suffix,rows in history.items():
    print(suffix,len(rows),sum(r['score'] for r in rows),collections.Counter(s for r in rows for s in r['signals']))
