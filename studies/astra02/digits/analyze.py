from score import *
import statistics
rows=json.load(open('digits/paired.json'))
data={(r['site'],r['job'],r['model']):r for r in rows}
for r in rows:
 tag=r['tag'];base='c'+r['model']+r['job']
 if r['site']=='identity':
    assert read(tag,'40.logits')==read(base,'40.logits')
    assert tok(result(tag))==tok(result(base))
 r['first_changed']=tok(result(tag))[result(tag)['pos']]!=tok(result(base))[result(tag)['pos']]
 r['any_change']=tok(result(tag))!=tok(result(base))
 r['gain']=int(r['final'])-int(r['initial'])
 r['toward']=r['after']-r['before']
 r['family']='draw' if r['job'].startswith('d') else 'ground'
 assert not result(tag)['usage']['prompt_tokens_details']['cached_tokens']
def summary(part):
 return dict(n=len(part),flip=sum(x['flip'] for x in part),improved=sum(x['gain']==1 for x in part),lost=sum(x['gain']==-1 for x in part),post_only=sum(x['gain']!=0 and not x['first_changed'] for x in part),median_margin=round(statistics.median(x['toward'] for x in part),3))
out={}
for m in ['pi','base']:
 for family in ['draw','ground']:
    sub=[r for r in rows if r['model']==m and r['family']==family]
    if not sub:continue
    print(m,family,summary(sub))
    out[m+family]={k:summary([r for r in sub if r['site']==k]) for k in sorted(set(r['site'] for r in sub))}
cross={}
for (site,k,m),p in data.items():
 if m!='pi' or (site,k,'base') not in data:continue
 b=data[site,k,'base']
 if p['gain']*b['gain']==-1:
    cross.setdefault(site,[]).append(k)
print('both endpoints reversed',cross)
out['reversed']=cross
Path('digits/summary.json').write_text(json.dumps(out,indent=2))
