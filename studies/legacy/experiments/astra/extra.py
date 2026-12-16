"""Secondary analyses. Never reads held-out prompts or labels."""
import json, statistics, re
from collections import Counter
from PIL import Image
from report import A,E,read,dump,desktop,names,pair,p95,rows
def analyze():
    result={}
    cases={}
    for name in names:
        d=E/'desktop'/('ctrlFixed' if name=='ctrl' else name)
        with Image.open(d/'draw'/'final.png') as im:
            im=im.convert('RGB')
            x,y=zip(*[(i,j) for j in range(im.height) for i in range(im.width) if im.getpixel((i,j))==(18,72,128)])
        cases[name]=dict(ink_width=max(x)-min(x),ink_height=max(y)-min(y),aspect=round((max(y)-min(y))/(max(x)-min(x)),4),blender=json.loads((d/'blender'/'result.json').read_text()))
    result['constructions']=cases
    diag=read(E/'router-diag.jsonl')
    result['diagnoses']=[]
    for k in ['off','scaffold','high']:
        r=[z for z in diag if z['diagnostic']==k]
        result['diagnoses'].append(dict(name=k,metrics={'hits / 8':sum(z['hit'] for z in r),'median ms':statistics.median(z['ms'] for z in r),'total reasoning tokens':sum(z['usage']['completion_tokens_details']['reasoning_tokens'] for z in r)}))
    result['router_to_control']=pair(rows('router'),rows('ctrl'))
    labels=json.loads((A/'dev.json').read_text())
    def physical(r,z):
        a,b,c,d=r['bbox'];w,h=r['img_size'];x,y=z['point']
        return a<=(x*(w-1)+500)//1000<=c and b<=(y*(h-1)+500)//1000<=d
    result['mapping_changes']={k:[r['id'] for r,z in zip(labels,rows(k)) if physical(r,z)!=z['hit']] for k in names}
    result['private_requests']=sum(len(read(E/(arm+'-inference.jsonl'))) for arm in names)
    result['private_decode']=sum(z['generated'] for arm in names for z in read(E/(arm+'-inference.jsonl')))
    result['starts']={app:len({desktop(arm)[app]['start_sha'] for arm in ('ctrlFixed','plus','minus','early')}) for app in desktop('ctrlFixed')}
    if (E/'repeatControl-dev.end').exists():
        best=json.loads((E/'decision.json').read_text())['best']
        result['repeat']=dict(best=best,paired=pair(rows('repeatControl'),rows('repeatPicked')),control_stability=pair(rows('ctrl'),rows('repeatControl')),candidate_stability=pair(rows(best),rows('repeatPicked')))
    path=E/'router-load.jsonl'
    if path.exists():
        result['contention']=[]
        for role in ['planner','observer','listener']:
            a=[z for z in read(path) if z['role']==role]
            first=[z['first_ms'] for z in a if z['first_ms']!=None]
            result['contention'].append(dict(name=role,metrics={'requests':len(a),'first p95 ms':p95(first) if first else None,'complete p95 ms':p95([z['ms'] for z in a]),'nonstop':sum(z['finish']!='stop' for z in a)}))
    geo=E/'geometry/router/raw.jsonl'
    if geo.exists():
        groups={}
        for row in read(geo):
            groups.setdefault(row['kind'],{}).setdefault(row['unit'],{})[row['w']]=row['hit']
        result['geometry']={k:{u:sum(r.values()) for u,r in d.items()} for k,d in groups.items()}
        results=Counter((v,d['pixels'][w]) for d in groups.values() for w,v in d['normalized'].items())
        result['geometry_changes']={'wins':results[False,True],'losses':results[True,False],'ties':results[True,True]+results[False,False]}
    outside=[E/x for x in ['router-diag.jsonl','router-dev.jsonl','router-load.jsonl','repeatPicked-dev.jsonl','repeatControl-dev.jsonl','repeatPicked-text.jsonl','repeatControl-text.jsonl']]+[geo]
    external=[r for p in outside if p.exists() for r in read(p)]
    result['calls']=result['private_requests']+len(external)
    result['decode_upper_bound']=result['private_decode']+sum(r.get('usage',{}).get('completion_tokens',24) for r in external)
    result['replication']={}
    for label in ['againControl','againEarly']:
        if not (A/f'{label}-after.log').exists():continue
        before=(A/f'{label}-before.log').read_text()
        after=(A/f'{label}-after.log').read_text()
        assert after.startswith(before)
        records=[dict(decoded=int(n),first_s=float(t),complete_s=float(elapsed)) for n,t,elapsed in re.findall(r' gen=(\d+) reason=\d+ ttft=([.\d]+)s [.\d]+ tok/s ([.\d]+)s',after[len(before):])]
        assert len(records)==after[len(before):].count(' done from ')
        dump(label+'-times.json',records)
        result['calls']+=len(records)
        result['decode_upper_bound']+=sum(r['decoded'] for r in records)
        result['replication'][label]=desktop(label)
    pens=[json.loads(f.read_text()) for f in (E/'pen').glob('*/result.json')]
    if pens:
        pairs={}
        for r in pens:
            pairs.setdefault((r['kind'],r['dim']),{})[r['unit']]=r
            result['calls']+=len(r['usage'])
            result['decode_upper_bound']+=sum(z['completion_tokens'] for z in r['usage'])
        full=[d for d in pairs.values() if len(d)==2]
        assert all(d['pixels']['initial']==d['normalized']['initial'] for d in full)
        result['pen']=[]
        for unit in ['normalized','pixels']:
            part=[d[unit] for d in full]
            result['pen'].append(dict(name=unit,metrics={'passed':sum(r['hit'] for r in part),'paired':len(part),'actions':sum(r['actions'] for r in part),'elapsed s':round(sum(r['seconds'] for r in part),1),'nonzero exits':sum(bool(r['exit']) for r in part)}))
        result['pen_changes']={k:sum(d[k]['hit'] and not d[other]['hit'] for d in full) for k,other in [('pixels','normalized'),('normalized','pixels')]}
    assert result['calls']<=1200 and result['decode_upper_bound']<=80000
    dump('checks.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='constructions'},indent=1))
if __name__=='__main__':analyze()
