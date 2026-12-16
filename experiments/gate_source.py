"""In the audit editor. Only the missing four attention gates and their scalar norms."""
from rad import Rad,sha,struct,json,sys
p=Rad('pi')
a=struct.unpack('<4sI30Q',p.read(0,248))
for i in [23,31,35,39]:
    for kind in ['qg','q_norm','hc_norm']:
        name=f'blk.{i}.attn_{kind}.weight'
        off,n,shape,enc,dtype=p.entries[name]
        assert n<=11<<20 and shape in [(8192,2048),(8192,),(256,)]
        raw=p.read(off,n)
        record=p.read(a[16]+568*enc,568)
        sc,tr,num=struct.unpack_from('<24s24si',record)
        planes=[]
        for j in range(num):
            key,*v=struct.unpack_from('<24sII4q',record,56+64*j)
            planes.append([key.rstrip(b'\0').decode(),*v])
        hdr=[name,n,shape,enc,dtype,sha(raw),[s.rstrip(b'\0').decode() for s in [sc,tr]],planes]
        sys.stdout.buffer.write(json.dumps(hdr).encode()+b'\n'+raw)
