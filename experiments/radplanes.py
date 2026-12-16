"""Bounded RAD v2 edit format for the verified INT8-Hadamard planes. Stdlib on the isolated editor."""
import array, gzip, hashlib, json, math, struct, sys
from pathlib import Path
B36='blk.36.ssm_out.weight'
B38='blk.38.ssm_out.weight'
K23='blk.23.attn_k.weight'
PAIRS={B36:9,B38:12}
SHAPES={B36:(2048,4096),B38:(2048,4096),K23:(512,2048)}
NAMES=('amp','bound','sham','address')
def targets(name):
    if name not in NAMES:raise ValueError('unknown supplement')
    return [K23] if name=='address' else list(PAIRS)
def region(key):
    if key==K23:return 64,256,0,2048
    a=PAIRS[key]*128
    return 0,2048,a,a+128
def digest(data):return hashlib.sha256(data).hexdigest()
def read_program(name,folder=Path('/tmp/programs')):
    path=folder/(name+'.gz')
    raw=path.read_bytes()
    assert len(raw)<4<<20
    out={}
    with gzip.open(path,'rb') as f:
        header=json.loads(f.readline(8192))
        assert header['arm']==name and header['version']==1 and list(header['tensors'])==targets(name)
        for key,t in header['tensors'].items():
            lo,hi,a,b=region(key)
            size=0 if name=='amp' else 2*(hi-lo)*(b-a)
            data=f.read(size)
            assert digest(data)==t['delta'] and len(data)==size
            out[key]=(t,data)
        assert not f.read(1)
    return out,digest(raw)
def apply(name,key,raw,shape,params):
    assert sys.byteorder=='little'
    assert tuple(shape)==SHAPES[key]
    R,C=shape
    n=R*C
    assert len(raw)==n+n//64
    if name=='noop':
        # Reassemble both planes from signed codes and little-endian BF16 scale words.
        q=array.array('b',raw[:n])
        scales=array.array('H',raw[n:])
        assert len(q)==n and len(scales)==n//128 and min(q)>=-127 and max(q)<=127
        assert all(0<s<0x7f80 for s in scales)
        result=q.tobytes()+scales.tobytes()
        assert result==raw
        return result,dict(rebuilt='i8,bf16',changed=0)
    assert key in targets(name)
    header,data=params[key]
    assert digest(raw)==header['source']
    buf=bytearray(raw)
    lo,hi,a,b=region(key);count=0
    if name=='amp':
        assert not data and key in PAIRS
        scales=memoryview(buf)[n:].cast('H')
        for r in range(R):
            j=r*(C//128)+PAIRS[key]
            word=scales[j]
            assert 0x80<=word<0x7f00
            scales[j]=word+0x80;count+=1
        kind='bf16-scale'
    else:
        values=memoryview(buf)[:n].cast('b')
        inc=memoryview(data).cast('h')
        assert len(inc)==(hi-lo)*(b-a)
        for j,d in enumerate(inc):
            if not d:continue
            r,c=divmod(j,b-a);k=(r+lo)*C+a+c
            new=values[k]+d
            assert -127<=new<=127
            values[k]=new;count+=1
        kind='int8-codes'
    assert digest(buf)==header['result'] and count==header['changed'] and count>0
    return bytes(buf),dict(changed=count,delta_sha=header['delta'],plane=kind)
