from patch import *
def margin(d):
 v=(d/'40.logits').read_bytes()
 def l(i):return struct.unpack_from('<f',v,4*i)[0]
 return math.log((math.exp(l(1114))+math.exp(l(2438)))/(math.exp(l(6105))+math.exp(l(11855))))
def summaries(prefix):
 for d in sorted(A.glob(prefix+'*')):
    if not (d/'output.json').exists() or not (d/'40.logits').exists():continue
    r=json.loads((d/'output.json').read_text())
    yield dict(tag=d.name,margin=margin(d),answer=r['choices'][0]['message']['content'],patch=r['patches'],ms=r['time']*1000)
if __name__=='__main__':
 rows=list(summaries(sys.argv[1]))
 print(len(rows))
 for r in sorted(rows,key=lambda r:r['margin'])[:4]+sorted(rows,key=lambda r:r['margin'])[-4:]:print(r['tag'],round(r['margin'],3),r['answer'])
