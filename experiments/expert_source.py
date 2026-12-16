"""Two original, digest-bound tensors of the first observed numerical divergence, no writes."""
from rad import *
p=Rad('pi')
a=struct.unpack('<4sI30Q',p.read(0,248))
for kind in ('gate_up','down'):
    key='blk.0.ffn_'+kind+'_exps.62.weight'
    off,n,shape,enc,dtype=p.entries[key]
    record=p.read(a[16]+568*enc,568)
    tr=struct.unpack_from('<24s24si',record)
    assert [b.strip(b'\0') for b in tr[:2]]==[b'trellis',b'fwht128'] and n<2<<20
    raw=p.read(off,n)
    planes=[]
    for i in range(tr[2]):
        name,d,role,r,c,R,C=struct.unpack_from('<24sII4q',record,56+64*i)
        planes.append([name.strip(b'\0').decode(),d,role,r,c,R,C])
    hdr=json.dumps([key,n,shape,enc,sha(raw),planes])
    sys.stdout.buffer.write(hdr.encode()+b'\n'+raw)
