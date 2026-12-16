"""RAD v2 little-endian, RAD_MAX_RANK=6. No writes to mounted originals."""
from pathlib import Path
import collections, hashlib,struct,json,sys
H=hashlib.sha256
def inventory(root,expected):
    p,=Path(root).glob('*.rad')
    with p.open('rb') as f:
        header=struct.unpack('<II30Q',f.read(248))
        assert header[:3]==(0x31444152,2,p.stat().st_size)
        st,ns,_,_,dr,n,po,np,enc,ne,vo,nv,_,_,data,_=header[8:24]
        assert data<32<<20 and n==22149 and po-dr==136*n
        f.seek(0); prefix=f.read(data)
        def string(i):
            assert 0<=i<ns
            return prefix[st+i:prefix.index(b'\0',st+i)].decode()
        desc=[]
        for i in range(n):
            a=struct.unpack_from('<3QII6qiiiI5Q',prefix,dr+136*i)
            name=string(a[0]); offset,size=a[-4:-2]
            assert data<=offset<offset+size<=header[2]
            planes=[struct.unpack_from('<QQ',prefix,po+j*16) for j in range(a[-5],a[-5]+a[14])]
            assert planes[0][0]==offset and sum(x[1] for x in planes)<=size
            desc.append((offset,name,a,planes))
        digest=H(prefix); cursor=data; entries={}
        def consume(count,h=None):
            nonlocal cursor
            assert count>=0
            while count:
                b=f.read(min(count,4<<20)); assert b
                digest.update(b)
                if h is not None: h.update(b)
                count-=len(b);cursor+=len(b)
        for offset,name,a,planes in sorted(desc):
            h=H()
            for pos,length in planes:
                consume(pos-cursor);consume(length,h)
            assert name not in entries
            entries[name]=(h.hexdigest(),a[5:5+a[4]],string(a[1]),string(a[2]),[b for _,b in planes])
        consume(header[2]-cursor)
        assert digest.hexdigest()==expected,digest.hexdigest()
        t=struct.unpack_from('<4I5Q6i2I2Q',prefix,vo)
        return dict(file=p.name,created=string(header[7]),bytes=cursor,sha256=digest.hexdigest(),tensors=len(entries),
                    vocab_section=H(prefix[vo:vo+nv]).hexdigest(),template=H(string(t[-2]).encode()).hexdigest(),
                    strings=H(prefix[st:st+ns]).hexdigest(),recipe=H(string(header[6]).encode()).hexdigest(),
                    position=entries['v.pos.weight']),entries
out={}
out['pi'],a=inventory('/models','29d86083e2f4a926e2e1cd17e76c97d3f7c8b7bbbf9d796b717af52d34cdd99f')
out['base'],b=inventory('/base','3e76979973a51a92bbe39a61369cee6d894073d73636d90eeea693e4591f70f5')
assert a.keys()==b.keys()
out['different']=[k for k in a if a[k]!=b[k]]
out['format_differences']=[k for k in a if a[k][1:]!=b[k][1:]]
print(json.dumps(out,indent=2))
