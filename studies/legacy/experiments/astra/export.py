"""Isolated RAD v2 export, Python stdlib. Run only in the private CPU sidecar.
Both inputs are mounted read-only. The only mutable model is /tmp/astra.rad.
"""
import array,struct,hashlib,os,math,sys,json,time
from pathlib import Path
H=hashlib.sha256
output=Path('/tmp/astra.rad')
pi,=Path('/models').glob('*.rad')
base,=Path('/base').glob('*.rad')
expected='29d86083e2f4a926e2e1cd17e76c97d3f7c8b7bbbf9d796b717af52d34cdd99f'
pos_sha='b2057140084c50a033ae75d3bcfef80cf6a681044fc10314bb9233244e9437e6'
attention={f'blk.{i}.attn_{x}.weight' for i in (3,7) for x in ('k','qg','v','output')}
def directory(f):
    f.seek(0)
    h=struct.unpack('<II30Q',f.read(248))
    assert h[:3]==(0x31444152,2,42733756416)
    st,ns,_,_,dr,n,po,np,enc,ne,vo,nv,_,_,data,_=h[8:24]
    assert n==22149 and po-dr==136*n and data<32<<20
    f.seek(0);prefix=f.read(data)
    def string(k):
        assert k<ns
        return prefix[st+k:prefix.index(b'\0',st+k)]
    ret={}
    for i in range(n):
        a=struct.unpack_from('<3QII6qiiiI5Q',prefix,dr+136*i)
        name=string(a[0]).decode()
        if name not in attention|{'v.pos.weight'}:continue
        assert a[15]+a[14]<=np
        planes=[struct.unpack_from('<QQ',prefix,po+16*j) for j in range(a[15],a[15]+a[14])]
        assert all(data<=offset<offset+length<=h[2] for offset,length in planes)
        ret[name]=(a[3],a[5:5+a[4]],string(a[1]),string(a[2]),planes)
    # Compare raw encoding table too, not just numeric IDs.
    assert ret.keys()==attention|{'v.pos.weight'}
    assert ret['v.pos.weight'][1:]==((2304,1152),b'',b'',[(22490689536,5308416)])
    return ret,prefix[enc:vo]
def position(b,amount):
    assert H(b).hexdigest()==pos_sha and sys.byteorder=='little'
    words=array.array('H',b)
    values=array.array('f',array.array('I',(x<<16 for x in words)).tobytes())
    mean=[math.fsum(values[i::1152])/2304 for i in range(1152)]
    if amount:
        for i,x in enumerate(values):values[i]=x+amount*(x-mean[i%1152])
    assert all(map(math.isfinite,values))
    raw=array.array('I',values.tobytes())
    return array.array('H',((x+0x7fff+((x>>16)&1))>>16 for x in raw)).tobytes()
def get(f,p,n):
    f.seek(p);b=f.read(n);assert len(b)==n
    return b
def main(mode):
    assert mode in ['ctrl','plus','minus','early','restore']
    start=time.time()
    with pi.open('rb') as p,base.open('rb') as basefile:
        layout,enc=directory(p)
        assert (layout,enc)==directory(basefile)
        if mode=='ctrl' or not output.exists():
            p.seek(0)
            with output.open('xb') as w:
                while chunk:=p.read(4<<20): w.write(chunk)
                w.flush();os.fsync(w.fileno())
        assert not output.is_symlink() and output.stat().st_nlink==1
        changes=[]
        with output.open('r+b') as w:
            assert directory(w)==(layout,enc)
            for name,entry in sorted(layout.items()):
                for off,size in entry[-1]:
                    b=get(p,off,size)
                    if name=='v.pos.weight':
                        new=position(b,{'plus':.08,'minus':-.08}.get(mode,0))
                        if mode not in ('plus','minus'):assert new==b
                    elif mode=='early':
                        new=get(basefile,off,size)
                    else:new=b
                    if get(w,off,size)!=new:
                        w.seek(off);assert w.write(new)==size
                    if new!=b:
                        changes.append(dict(name=name,offset=off,bytes=size,before=H(b).hexdigest(),after=H(new).hexdigest()))
                    assert get(w,off,size)==new
            w.flush();os.fsync(w.fileno())
            w.seek(0);sha=hashlib.file_digest(w,'sha256').hexdigest()
        assert (sha==expected)==(mode in ('ctrl','restore'))
        if mode=='early':assert {c['name'] for c in changes}==attention
        print(json.dumps(dict(arm=mode,sha256=sha,seconds=round(time.time()-start,2),planes=changes),indent=2))
if __name__=='__main__':main(sys.argv[1])
