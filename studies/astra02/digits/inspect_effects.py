from score import *
def audit():
 d=json.load(open('digits/paired.json'))
 sets=collections.defaultdict(dict)
 for t in d:sets[t['site']][(t['job'],t['model'])]=t
 for site,g in sets.items():
    print(site,' '.join(f"{job}/{m}"+('+' if v['final'] else '-') for (job,m),v in g.items() if v['initial']!=v['final']))
 for k in jobs:
    z=[x for x in d if x['job']==k]
    if z:print(k,len(z),sum(x['flip'] for x in z),sum(x['final']!=x['initial'] for x in z))
audit()
