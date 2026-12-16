from score import *
out={}
for m in ['pi','base']:
 geom=list(map(json.loads,open('digits/'+m+'/geometry/router/raw.jsonl')))
 ground=list(map(json.loads,open('digits/'+m+'/router-dev.jsonl')))
 for k in jobs:
    if not (A/(m+k)/'response').exists():continue
    v=result(m+k)
    old=(geom if k[0]=='d' else ground)[int(k[1:])]
    out[m+k]=dict(serial_hit=grade(v),archived_hit=old['hit'],match=json.loads(old['content'])==json.loads(v['choices'][0]['message']['content']))
    if (A/('c'+m+k)/'response').exists():
        z=result('c'+m+k)
        out[m+k].update(capture_equal=tok(z)==tok(v),pos=z['pos'])
for k in jobs:
 if 'pi'+k in out and 'base'+k in out:
    print(k,[(out[m+k]['serial_hit'],out[m+k]['match']) for m in ['pi','base']],tok(result('pi'+k))!=tok(result('base'+k)))
Path('digits/parity.json').write_text(json.dumps(out,indent=2))
