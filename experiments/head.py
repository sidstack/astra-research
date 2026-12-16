"""Recover four read-only vocabulary rows for a diagnostic logit lens on Atlas."""
from rad import *
p=Rad('pi')
a=struct.unpack('<4sI30Q',p.read(0,248))
off=struct.unpack_from('<Q',p.read(a[18],128),16)[0]
ids=struct.unpack('<4Q',p.read(off+15*8,32))
assert [p.read(a[8]+t,2) for t in ids]==[bytes([j,0]) for j in range(48,52)]
for i in range(350):
 t=struct.unpack('<17Q',p.read(a[12]+136*i,136))
 if t[13]!=p.entries['output.weight'][0]:continue
 assert t[3]&0xffffffff==6
 co,cn,so,sn=struct.unpack('<4Q',p.read(a[14]+16*t[12],32))
 assert cn==248320*2048 and sn==248320*32
 sys.stdout.buffer.write(p.read(co+15*2048,4*2048)+p.read(so+15*32,4*32))
 break
else:raise RuntimeError
