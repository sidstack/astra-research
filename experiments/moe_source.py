"""Read-only CPU audit of Pi B39. Only router, shared branch, attention receiver, and named active experts."""
from rad import Rad,sha,sys,struct,json
keys=['attn_k','attn_v','attn_k_norm','ffn_gate_inp','ffn_gate_shexp','ffn_gate_up_shexp','ffn_down_shexp']
if len(sys.argv)==2:
    ids=[int(v) for v in sys.argv[1].split(',')]
    assert ids==sorted(set(ids)) and min(ids)>=0 and max(ids)<256 and len(ids)<=180
    keys=[f'ffn_{op}_exps.{i}' for i in ids for op in ['gate_up','down']]
else:assert len(sys.argv)==1
p=Rad('pi')
a=struct.unpack('<4sI30Q',p.read(0,248))
for stem in keys:
    k='blk.39.'+stem+'.weight'
    off,n,shape,enc,dtype=p.entries[k]
    record=p.read(a[16]+568*enc,568)
    tr=struct.unpack_from('<24s24si',record)
    assert enc in (1,3,8,9) and n<3<<20
    raw=p.read(off,n)
    planes=[]
    for i in range(tr[2]):
        name,d,kind,r,c,R,C=struct.unpack_from('<24sII4q',record,56+64*i)
        planes.append([name.strip(b'\0').decode(),d,r,c] if enc in (1,3) else [name.strip(b'\0').decode(),d,kind,r,c,R,C])
    hdr=[k,n,shape,enc,dtype,sha(raw),[t.rstrip(b'\0').decode() for t in tr[:2]],planes]
    sys.stdout.buffer.write(json.dumps(hdr).encode()+b'\n'+raw)
