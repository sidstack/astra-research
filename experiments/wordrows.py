"""Read a bounded set of token output rows in the scratch editor, for action preference probes."""
from rad import *
p=Rad('pi')
a=struct.unpack('<4sI30Q',p.read(0,248))
_,nv,off=struct.unpack('<II8xQ',p.read(a[18],24))
assert 200000<=nv<=248320
ids=struct.unpack('<%dQ'%nv,p.read(off,nv*8))
s=p.read(a[8],a[9])
def word(j):
 k=ids[j]
 return s[k:s.index(b'\0',k)]
words='done click Done Click The We I Complete Already Current To Right'.split()
indices={word(j).decode():j for j in range(nv) if word(j) in [w.encode() for w in words]}
assert 'done' in indices and 'click' in indices,indices
print(indices,file=sys.stderr)
for i in range(350):
 t=struct.unpack('<17Q',p.read(a[12]+136*i,136))
 if t[13]!=p.entries['output.weight'][0]:continue
 assert t[3]&0xffffffff==6
 co,cn,so,sn=struct.unpack('<4Q',p.read(a[14]+16*t[12],32))
 assert cn==248320*2048 and sn==248320*32
 sys.stdout.buffer.write(json.dumps(indices).encode()+b'\n')
 for j in indices.values():
    sys.stdout.buffer.write(p.read(co+j*2048,2048)+p.read(so+j*32,32))
 break
else:raise RuntimeError
