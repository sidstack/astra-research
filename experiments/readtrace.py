"""Offline decoding and integrity tests for v48 captures."""
from tools.runner import *
from pathlib import Path
import numpy as np,struct,sys
def bf(b):return (np.frombuffer(b,'<u2').astype('<u4')<<16).view('<f4')
def head():
    b=(WORK/'audit/head.bin').read_bytes()
    assert len(b)==8320
    return (np.frombuffer(b[:8192],'i1').reshape(4,16,128)*bf(b[8192:]).reshape(4,16,1)).reshape(4,2048)
def decode(path):
    raw=path.read_bytes()
    version,mode,n,mm,v,h,bad,swap,count,length=struct.unpack_from('<10i',raw)
    assert version==48 and 40+count*32+length==len(raw)
    header=dict(mode=mode,n=n,mm=mm,v=v,h=h,bad=bad,swap=swap,count=count,length=length)
    data=memoryview(raw)[40+count*32:];out={}
    for j in range(count):
        k,layer,r,m,d,start,size,rc=struct.unpack_from('<8i',raw,40+j*32)
        assert (k,layer) not in out and rc==0 and 0<=start<start+size<=length
        blob=data[start:start+size]
        if k<=5:x=np.frombuffer(blob,'<i4')
        elif k>=150 and k%100 in range(50,60):
            dtype=k//100
            if dtype==3:x=bf(blob)
            else:x=np.frombuffer(blob,{1:'<f4',2:'<f2',8:'i1'}[dtype])
        elif k in (40,60):x=np.frombuffer(blob,'i1')
        elif k in (41,43,61):x=np.frombuffer(blob,'<f4')
        else:x=bf(blob)
        out[k,layer]=x.reshape(m,d)
    return header,out
def load(folder,i):
    p=WORK/'trace'/folder/str(i)
    ans=read(p/'answer.json')
    hd,d=decode(p/'d.trace')
    assert not hd['bad'] and hd['n']==ans['usage']['prompt_tokens']
    ids=d[2,-1].ravel();pos=d[3,-1].ravel();rows=d[5,-1].ravel()
    assert np.array_equal(pos,np.arange(len(ids))) and np.array_equal(np.flatnonzero(ids==248056),rows)
    assert np.all(np.diff(rows)==1)
    x=np.concatenate([d[21,j] for j in range(hd['h'])])
    assert np.isfinite(x).all()
    return ans,x,d
if __name__=='__main__':
    p=WORK/'trace'/sys.argv[1]/sys.argv[2]
    for part in ['v','d']:
        f=p/(part+'.trace')
        if not f.exists():print('missing',part);continue
        hd,u=decode(f);print(part,hd,collections.Counter(k[0] for k in u))
        if part=='v':print(u[1,-1][:,:8]);continue
        for k in range(2,6):
            if (k,-1) in u:print(k,u[k,-1][:,:7],u[k,-1][:,-7:])
        if hd['h']:
            x=np.concatenate([u[21,j] for j in range(hd['h'])])
            print('logits',(x@head().T)[-3:]);print('rms',np.mean(x**2,axis=-1)[::10]**.5)
    print(read(p/'answer.json'))
