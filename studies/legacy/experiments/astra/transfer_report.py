"""Regrade every browser screenshot from disk, then test directions by motif."""
import json, hashlib
from collections import defaultdict
from PIL import Image
from transfer import cases,dims,grade,E
from finish import p_value
from report import dump,p95

units=['normalized','pixels']

def group(rows):
    wins=sum(d['pixels']['hit'] and not d['normalized']['hit'] for d in rows)
    lost=sum(d['normalized']['hit'] and not d['pixels']['hit'] for d in rows)
    return dict(pairs=len(rows),**{u:sum(d[u]['hit'] for d in rows) for u in units},
                wins=wins,losses=lost,ties=len(rows)-wins-lost)

def main():
    groups=defaultdict(dict)
    for path in sorted((E/'transfer').glob('*/result.json')):
        z=json.loads(path.read_text())
        k,d,u=z['kind'],z['dim'],z['unit']
        assert (k in cases and d in dims and u in units and u not in groups[k,d])
        with Image.open(path.parent/'initial.png') as start:
            assert z['initial']==hashlib.sha256(start.tobytes()).hexdigest()
        with Image.open(path.parent/'final.png') as im:
            scored=grade(im,k)
            assert all(z[key]==v for key,v in json.loads(json.dumps(scored)).items())
        groups[k,d][u]=z
    assert len(groups)==len(cases)*len(dims)
    assert all(g['normalized']['initial']==g['pixels']['initial'] for g in groups.values())
    layout={d:group([groups[k,d] for k in cases]) for d in dims}
    motifs={k:group([groups[k,d] for d in dims]) for k in cases}
    overall=group(list(groups.values()))
    mw=sum(x['wins']>x['losses'] for x in motifs.values())
    ml=sum(x['wins']<x['losses'] for x in motifs.values())
    p=p_value(mw,ml)
    passed=mw>=4 and all(x['wins']>x['losses'] for x in layout.values()) and p<.05
    before=json.loads((E/'checks.json').read_text())
    calls=before['calls'];tokens=before['decode_upper_bound']
    bench=[]
    for u in units:
        rows=[v[u] for v in groups.values()]
        requests=[r for x in rows for r in x['calls']]
        calls+=len(requests)
        tokens+=sum(r['usage']['completion_tokens'] for r in requests)
        successes=[x for x in rows if x['hit']]
        bench.append(dict(name=u,metrics={
            'passed / 20':len(successes),'actions':sum(x['actions'] for x in rows),
            'actions per pass':round(sum(x['actions'] for x in successes)/len(successes),2) if successes else None,
            'elapsed s':round(sum(x['seconds'] for x in rows),2),
            'inference round trips s':round(sum(r['seconds'] for r in requests),2),
            'request p95 ms':round(1000*p95([r['seconds'] for r in requests])),
            'requests':len(requests),'truncated':sum(r['finish']=='length' for r in requests),
            'nonzero exits':sum(bool(r['exit']) for r in rows),
            'timeouts':sum(r['exit']==124 for r in rows)}))
    assert calls<=1200 and tokens<=80000
    res=dict(bench=bench,overall=overall,layouts=layout,motifs=motifs,winning_motifs=mw,losing_motifs=ml,
             motif_p=p,replicated=passed,all_calls=calls,all_decode_bound=tokens)
    dump('transfer.json',res)
    print(json.dumps(res,indent=2))

if __name__=='__main__':main()
