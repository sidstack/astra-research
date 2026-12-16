from pathlib import Path
import json,hashlib,numpy as np,math,struct
from numpy.linalg import norm
raw=Path('direct/plane.raw').read_bytes()
p=json.load(open('traces/results/shared.json'))['planes'][2:]
parts=raw[:1<<20],raw[1<<20:]
def verify(bs,key):
 for x,y in zip(p,bs,strict=True):assert hashlib.sha256(y).hexdigest()==x[key]
verify(parts,'before')
def bf(b):return (np.frombuffer(b,'<u2').astype('u4')<<16).view('f4').astype('d')
def encode(v):
 x=v.astype('f4').view('u4')
 return ((x+32767+((x>>16)&1))>>16).astype('<u2').tobytes()
def matrix(b):
 return (np.frombuffer(b[0],'i1').reshape(-1,128)*bf(b[1])[:,None]).reshape(2048,512)
def quant(w):
 z=w.reshape(-1,128)
 ss=encode(np.max(np.abs(z),axis=1)/127)
 q=np.rint(z/bf(ss)[:,None]).clip(-127,127).astype('i1')
 return q.tobytes(),ss
w=matrix(parts)
a,b=[bf(Path('traces/astra02',t,'39.shared').read_bytes()) for t in ('pi','base')]
u=(a-b)/norm(a-b)
ideal=w-np.outer(u,u@w)
under=quant(ideal)
verify(under,'after')
v=matrix(under)
r=matrix(quant(w))
effect=ideal-w
z=dict(projected=float(norm(effect)/norm(w)),actual=float(norm(v-w)/norm(w)),error_over_intended=float(norm(v-ideal)/norm(effect)),direction_remaining=float(norm(u@v)/norm(u@w)),cos=float(np.vdot(v-w,effect)/(norm(v-w)*norm(effect))),plain_repack=float(norm(r-w)/norm(w)),plain_cos=float(np.vdot(r-w,v-ideal)/(norm(r-w)*norm(v-ideal))))
Path('direct/quant.json').write_text(json.dumps(z,indent=2))
print(z)
