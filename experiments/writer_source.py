"""Stream a small predeclared subset for independent forward reconstruction on Atlas."""
from rad import *
p=Rad('pi');a=struct.unpack('<4sI30Q',p.read(0,248))
keys=[f'blk.{i}.attn_output.weight' for i in (23,31,35,39)]
keys+=['output_hc_'+j+'.weight' for j in ['norm','down','up']]
keys+=[f'blk.{i}.attn_hc_inject.weight' for i in (23,31,35,39)]
keys+=['blk.31.attn_q_norm.weight']
if len(sys.argv)>1 and sys.argv[1]=='recurrent':keys=[f'blk.{i}.ssm_out.weight' for i in (36,37,38)]
if len(sys.argv)>1 and sys.argv[1]=='vision':keys=[k for k in p.entries if k.startswith('v.merger.') or k in ('v.pos.weight','v.patch.weight')]
if len(sys.argv)>1 and sys.argv[1]=="key":keys=["blk.23.attn_k.weight","blk.23.attn_k_norm.weight"]
for k in keys:
    off,n,shape,enc,dtype=p.entries[k]
    raw=p.read(off,n)
    record=p.read(a[16]+568*enc,568)
    tr=struct.unpack_from('<24s24si',record)
    planes=[]
    for j in range(tr[2]):
        name,d,kind,r,c=struct.unpack_from('<24sII2q',record,56+64*j)
        assert kind==0
        planes.append((name.rstrip(b'\0').decode(),d,r,c))
    hdr=[k,n,shape,enc,dtype,sha(raw),[x.rstrip(b'\0').decode() for x in tr[:2]],planes]
    sys.stdout.buffer.write(json.dumps(hdr).encode()+b'\n'+raw)
