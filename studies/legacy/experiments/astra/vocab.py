"""Hash referenced strings, scores, token types, merge IDs and processing steps
independently of absolute offsets, which include checkpoint-specific paths."""
import hashlib,json,struct
from pathlib import Path
def scan(folder):
    with next(Path(folder).glob('*.rad')).open('rb') as f:
        b=f.read(14680064)
    h=struct.unpack_from('<II30Q',b)
    st=h[8];vo=h[18]
    v=struct.unpack_from('<4I5Q6i2I2Q',b,vo)
    kind,n,m,s,ts,sc,types,merges,steps=v[:9]
    assert kind==1 and n==248077 and not sc
    def string(off):
        i=st+off
        return b[i:b.index(b'\0',i)]
    def sha(data):return hashlib.sha256(data).hexdigest()
    def internal(offset):
        return offset if vo<=offset<vo+h[19] else vo+offset
    coords=[internal(i) for i in (ts,types,merges,steps)]
    ts,types,merges,steps=coords
    digest=hashlib.sha256()
    for off, in struct.iter_unpack('<Q',b[ts:ts+8*n]):
        t=string(off);digest.update(struct.pack('<I',len(t)));digest.update(t)
    chain=[]
    for i in range(s):
        k,flags,a,c,j=struct.unpack_from('<IIQQq',b,steps+32*i)
        chain.append([k,flags,sha(string(a)),sha(string(c)),j])
    return dict(kind=kind,n=n,m=m,ids=v[9:17],tokens=digest.hexdigest(),chain=chain,types=sha(b[types:types+n]),merges=sha(b[merges:merges+8*m]),template=sha(string(v[-2])),flags=v[-1])
a=scan('/models');b=scan('/base')
print(json.dumps(dict(pi=a,base=b,matched=a==b),indent=2))
