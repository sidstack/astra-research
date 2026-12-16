from pathlib import Path
import json,sys,math,struct,collections
sys.path.insert(0,'experiments/astra')
import geometry
A=Path('digits/traces/astra02')
jobs=json.load(open('digits/jobs.json'))
def read(t,k):return (A/t/k).read_bytes()
def result(t):return json.loads(read(t,'response'))
def tok(r):return [x['id'] for x in r['choices'][0]['logprobs']['content']]
def grade(r):
 t=jobs[r['key']]['meta']
 c=r['choices'][0]
 if c['finish_reason']!='stop':return False
 try:
    v=json.loads(c['message']['content'])
    if r['key'].startswith('g'):
        x,y=v
        a,b,w,h=t['bbox']
        return a<=x*t['img_size'][0]/1000<=w and b<=y*t['img_size'][1]/1000<=h
    k,_,n,ratio=next(z for z in geometry.targets if z[0]==t['kind'])
    w,h=t['w'],t['h']
    path=[(x,y) if t['unit']=='pixels' else (round(x*(w-1)/1000),round(y*(h-1)/1000)) for x,y in v]
    if any(type(x)!=int or type(y)!=int or not (0<=x<w and 0<=y<h) for x,y in path):return False
    return geometry.score(path,w,h,k,n,ratio)[0]
 except (ValueError,TypeError,OverflowError,ZeroDivisionError):return False
def score(r):
 t=r['tag'];p=r['pos'];k=r['key'];m='pi' if t.startswith('xpi') else 'base'
 a,b=['c'+v+k for v in (m,'base' if m=='pi' else 'pi')]
 u,v=result(a),result(b)
 assert tok(r)[:p]==tok(u)[:p]==tok(v)[:p]
 z,w=tok(u)[p],tok(v)[p]
 def margin(tag):
    logits=read(tag,'40.logits')
    return struct.unpack_from('<f',logits,4*w)[0]-struct.unpack_from('<f',logits,4*z)[0]
 return dict(tag=t,model=m,job=k,site=t.split('_',1)[1],initial=grade(u),donor=grade(v),final=grade(r),flip=tok(r)[p]==w,before=margin(a),after=margin(t))
if __name__=='__main__':
 records=[score(json.loads(p.read_text())) for p in sorted(A.glob('x*/response'))]
 print('interventions',len(records))
 for site in sorted(set(z['site'] for z in records)):
    rows=[z for z in records if z['site']==site]
    print(site,len(rows),sum(z['flip'] for z in rows),sum(z['final'] and not z['initial'] for z in rows),sum(z['initial'] and not z['final'] for z in rows))
 Path('digits/paired.json').write_text(json.dumps(records,indent=2))
