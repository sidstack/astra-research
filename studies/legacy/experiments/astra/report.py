"""Aggregate paired hits, actual desktop state and engine timings, no task text."""
import collections,hashlib,json,math,re,statistics,sys
from ground import A,E
from select_arm import rows
names={'ctrl':'Pi control','plus':'Position +8%','minus':'Position −8%','early':'Base blocks 3 + 7'}
def read(f):return [json.loads(x) for x in f.read_text().splitlines()]
def p95(values):return sorted(values)[math.ceil(.95*len(values))-1]
def dump(file,data):(E/file).write_text(json.dumps(data,indent=2)+'\n')
def pair(a,b):
    assert [r['id'] for r in a]==[r['id'] for r in b]
    w=sum(not r['hit'] and z['hit'] for r,z in zip(a,b))
    l=sum(r['hit'] and not z['hit'] for r,z in zip(a,b))
    n=w+l
    prob=min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n)
    return dict(n=len(a),hits=sum(z['hit'] for z in b),gained=w,lost=l,sign_p=round(prob,4),changed_points=sum(r['point']!=z['point'] for r,z in zip(a,b)),invalid=sum(r['point'] is None for r in b),
                median_error_px=round(statistics.median(z['error'] for z in b if z['point']),1),p95_ms=p95([z['ms'] for z in b]),median_ms=round(statistics.median(z['ms'] for z in b),1),
                total_s=round(sum(z['ms'] for z in b)/1000,2),prep_ms_total=round(sum(z['prep_ms'] for z in b),1),
                icons=sum(z['hit'] for z in b if z['kind']=='icon'),text=sum(z['hit'] for z in b if z['kind']=='text'))
def desktop(name):
    results={}
    for f in sorted((E/'desktop'/name).glob('*/result.json')):
        z=json.loads(f.read_text())
        data=(f.parent/'agent.log').read_text()
        lines=data.splitlines()
        proposals=[(i,json.loads(l.split(' proposed ',1)[1])) for i,l in enumerate(lines) if l.startswith('Step ') and ' proposed {' in l]
        # The trace redacts typed strings. Count only schema violations we can prove.
        invalid=0
        for i,r in proposals:
            args={'click':{'x','y'},'double_click':{'x','y'},'right_click':{'x','y'},'move':{'x','y'},'press':{'key'},'type':set(),'replace_line':set(),'done':set(),'stroke':{'points'}}
            if r['action'] in args and set(r)-{'action'}!=args[r['action']]:invalid+=1
        repeat=sum(a==b and a['action'] not in ('type','replace_line','done') for (_,a),(_,b) in zip(proposals,proposals[1:]))
        results[f.parent.name]=dict(success=z['success'],seconds=z['seconds'],actions=z['actions'],proposals=len(proposals),invalid_lower_bound=invalid,repeated_proposals_lower_bound=repeat,
                    failed_claim=not z['success'] and z['claims_success'],exit=z['exit'],inference_ms=z.get('inference_ms'),
                    save_attempts=z.get('save_attempts'),start_sha=hashlib.sha256((f.parent/'initial.png').read_bytes()).hexdigest())
    return results
def summarize():
    a=rows('ctrl')
    items={}
    mem=[list(map(int,l.split())) for l in (E/'memory.tsv').read_text().splitlines() if len(l.split())==5]
    for arm in names:
        b=rows(arm)
        ts=[int((E/f'{arm}-dev.{k}').read_text()) for k in ('start','end')]
        sample=[z for z in mem if ts[0]<=z[0]<=ts[1]]
        log=A/(arm+'-server.log')
        path=E/(arm+'-inference.jsonl')
        if log.exists():
            hits=re.findall(r'finish=(\w+) prompt=(\d+) \(cache (\d+)\) gen=(\d+) reason=(\d+) ttft=([.\d]+)s ([.\d]+) tok/s ([.\d]+)s',log.read_text())
            assert len(hits)>=63
            path.write_text(''.join(json.dumps(dict(finish=z[0],prompt=int(z[1]),cache=int(z[2]),generated=int(z[3]),reason=int(z[4]),ttft_s=float(z[5]),decode_tps=float(z[6]),total_s=float(z[7])))+'\n' for z in hits))
        timings=read(path)[:52]
        assert all(x['usage']['completion_tokens']==y['generated'] for x,y in zip(b,timings))
        native=desktop('ctrlFixed' if arm=='ctrl' else arm)
        assert len(native)==5
        good=[z for z in native.values() if z['success']]
        items[arm]=dict(name=names[arm],grounding=pair(a,b),native=native,
            totals=dict(success=len(good),actions=sum(d['actions'] for d in native.values()),actions_per_success=round(sum(d['actions'] for d in good)/len(good),2) if good else None,
                seconds=round(sum(z['seconds'] for z in native.values()),1),false_claims=sum(z['failed_claim'] for z in native.values()),invalid_min=sum(z['invalid_lower_bound'] for z in native.values()),repeats_min=sum(z['repeated_proposals_lower_bound'] for z in native.values())),
            views=sum(z['passed'] for z in read(E/(arm+'-views.jsonl'))),sentinels=sum(z['passed'] for z in read(E/(arm+'-text.jsonl'))),
            applications={app:sum(z['hit'] for z in b if z['app']==app) for app in sorted(set(z['app'] for z in b))},
            runtime=dict(samples=len(sample),peak_vram_gib=round(max(z[1] for z in sample)/2**30,3),peak_cgroup_gib=round(max(z[2] for z in sample)/2**30,3),peak_anon_gib=round(max(z[3] for z in sample)/2**30,3),
                min_available_gib=round(min(z[4] for z in sample)/2**20,3),ttft_p95_s=p95([z['ttft_s'] for z in timings]),inference_s=round(sum(z['total_s'] for z in timings),2),median_decode_tps=statistics.median(z['decode_tps'] for z in timings)))
    dump('results.json',items)
    dump('bench.json',[dict(name=z['name'],metrics={'hits / 52':z['grounding']['hits'],'desktop / 5':z['totals']['success'],'views / 5':z['views'],'actions':z['totals']['actions'],'desktop s':z['totals']['seconds'],'point p95 ms':z['grounding']['p95_ms'],'VRAM GiB':z['runtime']['peak_vram_gib']}) for z in items.values()])
    print(json.load((E/'bench.json').open()))
if __name__=='__main__':summarize()
