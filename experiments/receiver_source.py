"""Editor only. Late attention input projections and limited identity rows, read only."""
from rad import Rad,sha,sys,struct,hashlib,json
p=Rad('pi')
a=struct.unpack('<4sI30Q',p.read(0,248))
for b in [23,31,35,39]:
    for op in (['v'] if b==23 else ['v','k','k_norm']):
        key=f'blk.{b}.attn_{op}.weight'
        off,n,shape,enc,dtype=p.entries[key]
        assert shape in [(512,2048),(256,)] and n<=1064960 and enc in (1,3)
        raw=p.read(off,n)
        record=p.read(a[16]+568*enc,568)
        tr=struct.unpack_from('<24s24si',record)
        planes=[]
        for j in range(tr[2]):
            name,d,kind,r,c=struct.unpack_from('<24sII2q',record,56+64*j)
            assert kind==0
            planes.append((name.rstrip(b'\0').decode(),d,r,c))
        line=[key,n,shape,enc,dtype,sha(raw),[x.rstrip(b'\0').decode() for x in tr[:2]],planes]
        sys.stdout.buffer.write(json.dumps(line).encode()+b'\n'+raw)

# Same strict prompt for both apps. Include the adjacent fixed command syntax tokens.
keep=sorted(set(range(94))|{760,1206,1596,2525,3552,5237,5791,10128,12188,16936,37098,4066,2007,7127,2725,948,3301,5272})
assert len(keep)<=112
_,nv,off=struct.unpack('<II8xQ',p.read(a[18],24))
ids=struct.unpack('<%dQ'%nv,p.read(off,nv*8))
def token(j):return p.read(a[8]+ids[j],64).split(b'\0',1)[0].decode()
assert all(token(j)==chr(33+j) for j in range(94))
def full(k):
    off,n,*_=p.entries[k];h=hashlib.sha256()
    for i in range(0,n,8<<20):h.update(p.read(off+i,min(n-i,8<<20)))
    return h.hexdigest()
eo,en,es,ec,ed=p.entries['token_embd.weight']
assert es==(248320,2048) and en==248320*4096 and ec==1 and ed==3
for i in range(350):
    t=struct.unpack('<17Q',p.read(a[12]+136*i,136))
    if t[13]==p.entries['output.weight'][0]:break
else:raise ValueError
assert t[3]&0xffffffff==6
co,cn,so,sn=struct.unpack('<4Q',p.read(a[14]+16*t[12],32))
assert cn==248320*2048 and sn==248320*32
rows=b''.join(p.read(eo+i*4096,4096)+p.read(co+i*2048,2048)+p.read(so+i*32,32) for i in keep)
hdr=[keep,[token(j) for j in keep],full('token_embd.weight'),full('output.weight'),sha(rows)]
sys.stdout.buffer.write(json.dumps(hdr).encode()+b'\n'+rows)
