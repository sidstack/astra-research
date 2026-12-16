"""Left-project the shared expert down matrix in its stored FWHT basis."""
from patch import *
import array,hashlib
exec(Path('experiments/astra/export.py').read_text().split('def main(')[0])
attention={'blk.39.attn_output.weight','blk.39.ffn_down_shexp.weight'}
assert sys.byteorder=='little' and output.is_file() and not output.is_symlink() and output.stat().st_nlink==1
mode=sys.argv[1]
assert mode in ['shared','restore']
with pi.open('rb') as p,output.open('r+b') as w:
 layout,e=directory(p)
 assert directory(w)==(layout,e)
 receipt=dict(mode=mode,planes=[])
 for name in sorted(attention):
    typ,shape,recipe,options,planes=layout[name]
    assert (typ,recipe,options)==(3,b'rtn',b'clamp=sym,codes=i8,group=128,rule=search,scale=bf16,transform=fwht128')
    c,s=[get(p,*k) for k in planes]
    if 'shexp' in name and mode=='shared':
        assert shape==(2048,512) and len(c)==2048*512 and len(s)==2048*8
        x=bf(read('pi','39.shared'));y=bf(read('base','39.shared'))
        d=[a-b for a,b in zip(x,y)]
        norm=math.sqrt(sum(a*a for a in d))
        u=[a/norm for a in d]
        scale=bf(s);codes=memoryview(c).cast('b')
        def column(j):
            return math.fsum(u[i]*codes[i*512+j]*scale[4*i+j//128] for i in range(2048))
        projection=[column(j) for j in range(512)]
        c2=array.array('b');s2=bytearray()
        for g in range(len(scale)):
            z=[v*scale[g]-u[g//4]*projection[g%4*128+k] for k,v in enumerate(codes[g*128:g*128+128])]
            h=encode([max(map(abs,z))/127]);v=bf(h)[0]
            assert v>0 and math.isfinite(v)
            s2+=h;c2.extend(max(-127,min(127,round(a/v))) for a in z)
        c,s=c2.tobytes(),bytes(s2)
        scale=bf(s);codes=memoryview(c).cast('b')
        receipt.update(residual=math.sqrt(sum(column(j)**2 for j in range(512))/sum(a*a for a in projection)))
    for (pos,n),data in zip(planes,[c,s]):
        assert n==len(data)
        w.seek(pos);assert w.write(data)==n
        assert get(w,pos,n)==data
        receipt['planes'].append(dict(name=name,offset=pos,before=H(get(p,pos,n)).hexdigest(),after=H(data).hexdigest()))
 w.flush();os.fsync(w.fileno());w.seek(0)
 receipt['sha256']=hashlib.file_digest(w,'sha256').hexdigest()
 assert (receipt['sha256']==expected)==(mode=='restore')
 print(json.dumps(receipt))
