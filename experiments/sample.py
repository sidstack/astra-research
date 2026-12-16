"""Emit only bounded BF16 slices within Atlas. Compare relocated vocab sections."""
from rad import *
p,b=Rad('pi'),Rad('base')
def norm(m):
 m.f.seek(0);a=struct.unpack('<4sI30Q',m.f.read(248))
 v=bytearray(m.read(a[18],a[19]))
 for i in (16,32,40,48):
    n,=struct.unpack_from('<Q',v,i)
    assert a[18]<=n<a[18]+a[19]
    struct.pack_into('<Q',v,i,n-a[18])
 return [sha(v),sha(m.read(a[8],a[3])),sha(m.read(a[10],a[11]*24))]
print(norm(p),norm(b),file=sys.stderr)
for name,step in [('v.merger.fc1.weight',9),('v.patch.weight',4),('v.pos.weight',1)]:
 off,n,shape,_,dtype=p.entries[name]
 assert dtype==3 and n==math.prod(shape)*2
 stride=n//shape[0]
 for j in range(0,shape[0],step):
    sys.stdout.buffer.write(p.read(off+j*stride,stride if step>1 else 256))
