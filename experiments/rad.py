"""Atlas editor only. RAD v2 layout from the installed radiance headers."""
import hashlib,glob,struct,os,json,sys,math
def sha(b):return hashlib.sha256(b).hexdigest()
class Rad:
 def __init__(self,root):
    self.path,=glob.glob('/'+root+'/*.rad')
    self.f=f=open(self.path,'rb')
    a=struct.unpack('<4sI30Q',f.read(248))
    assert a[:2]==(b'RAD1',2) and a[2]==os.fstat(f.fileno()).st_size==a[22]+a[23]
    self.size=a[2]
    f.seek(0); s=f.read(a[22])
    def string(k):
        assert k<a[9]
        return s[a[8]+k:s.index(b'\0',a[8]+k)].decode()
    self.summary=dict(size=a[2],arch=string(a[3]),creator=string(a[7]),recipe=sha(string(a[6]).encode()),
        vocab=sha(s[a[18]:a[18]+a[19]]),strings=sha(s[a[8]:a[8]+a[9]]),enc=sha(s[a[16]:a[16]+568*a[17]]))
    self.entries={}
    prev=0
    for i in range(a[13]):
        t=struct.unpack_from('<3QII6qiiiI5Q',s,a[12]+136*i)
        name=string(t[0]); rank=t[4]; shape=t[5:5+rank]
        enc=struct.unpack_from('<24s24sii24sI',s,a[16]+568*t[3])
        first=struct.unpack_from('<QQ',s,a[14]+16*t[15])
        offset,n=t[16:18]
        assert first[0]==offset and prev<=offset and offset+n<=a[2] and name not in self.entries
        prev=offset+n
        plain=enc[0].rstrip(b'\0')==b'plain' and enc[2]==t[14]==1 and first[1]==n
        self.entries[name]=(offset,n,shape,t[3],enc[-1] if plain else None)
 def read(self,off,n):
    self.f.seek(off);b=self.f.read(n);assert len(b)==n
    return b
def audit():
    p,b=Rad('pi'),Rad('base')
    assert p.entries==b.entries
    print(json.dumps([p.summary,b.summary]),flush=True)
    for name,(off,n,shape,enc,dtype) in p.entries.items():
        hp,hb=hashlib.sha256(),hashlib.sha256()
        for i in range(0,n,8<<20):
            size=min(8<<20,n-i)
            hp.update(p.read(off+i,size));hb.update(b.read(off+i,size))
        print(json.dumps([name,off,n,shape,enc,dtype,hp.hexdigest(),hb.hexdigest()]))
if __name__=='__main__': audit()
