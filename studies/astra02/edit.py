"""Transform only block 39 output projection. Inputs always read from original RADs."""
from patch import *
import array,hashlib
src=Path('experiments/astra/export.py').read_text()
exec(src[:src.index('def main(')])
name='blk.39.attn_output.weight'
attention={name}
assert sys.byteorder=='little'
def dot(x,y):return math.fsum(a*b for a,b in zip(x,y))
def act(t,heads):
 c=memoryview(read(t,'39.codes')).cast('b')
 s=memoryview(read(t,'39.scales')).cast('f')
 return [c[j]*s[j//128] for h in heads for j in range(h*256,h*256+256)]
def null(x,vectors):
 basis=[]
 for v in vectors+[x]:
    for u in basis:
        a=dot(u,v)
        v=[a1-a*b for a1,b in zip(v,u)]
    norm=math.sqrt(dot(v,v))
    assert norm>1e-7
    basis.append([a/norm for a in v])
 return [a/dot(x,basis[-1]) for a in basis[-1]]
def edit(mode):
 assert output.is_file() and not output.is_symlink() and output.stat().st_nlink==1
 with pi.open('rb') as p,base.open('rb') as b,output.open('r+b') as w:
    layout,e=directory(p)
    assert (layout,e)==directory(b)==directory(w)
    typ,shape,recipe,options,planes=layout[name]
    assert (typ,shape,recipe,options)==(3,(2048,4096),b'rtn',b'clamp=sym,codes=i8,group=128,rule=search,scale=bf16,transform=fwht128')
    assert [n for _,n in planes]==[8388608,131072]
    pc,ps=[get(p,*k) for k in planes]
    bc,bs=[get(b,*k) for k in planes]
    c,s=bytearray(pc),bytearray(ps)
    heads=[7,9] if mode=='neighbor' else [8,11]
    ix=[2*h+i for h in heads for i in range(2)]
    assert mode in ['restore','delta','neighbor','rank','protected','ablate']
    x=act('pi',heads)
    dx=[a-b for a,b in zip(act('base',heads),x)]
    preserve=[act(f'p{j}_{k}',heads) for j in [3,6,9] for k in [1,2]]
    u=null(x,preserve if mode=='protected' else [])
    target=[b-a for a,b in zip(bf(read('pi','39.mix')),bf(read('base','39.mix')))]
    if mode=='ablate':
        z=-dot(target,bf(read('pi','39.mix')))/dot(target,target)
        target=[v*z for v in target]
    sc=bf(ps)
    residual=[]
    delivered=[]
    cal=[[] for _ in preserve]
    for i in range(2048):
        groups=[32*i+h for h in ix]
        if mode in ['delta','neighbor']:
            for g in groups:
                c[128*g:128*g+128]=bc[128*g:128*g+128]
                s[2*g:2*g+2]=bs[2*g:2*g+2]
        elif mode!='restore':
            ws=[v*sc[g] for g in groups for v in memoryview(pc)[128*g:128*g+128].cast('b')]
            d=target[i] if mode=='ablate' else dot(ws,dx)
            delta=[]
            for j,g in enumerate(groups):
                z=[ws[k]+d*u[k] for k in range(j*128,j*128+128)]
                scale=bf(encode([max(map(abs,z))/127]))[0]
                assert math.isfinite(scale) and scale>0
                codes=[max(-127,min(127,round(v/scale))) for v in z]
                c[128*g:128*g+128]=array.array('b',codes).tobytes()
                s[2*g:2*g+2]=encode([scale])
                delta.extend(v*scale-ws[j*128+k] for k,v in enumerate(codes))
            delivered.append(d)
            residual.append(dot(delta,x)-d)
            for row,v in zip(cal,preserve):row.append(dot(delta,v))
    receipt=dict(mode=mode,heads=heads,planes=[])
    if delivered:
        norm=lambda a:math.sqrt(dot(a,a))
        receipt.update(relative_error=norm(residual)/norm(delivered),calibration_leak=[norm(a)/norm(delivered) for a in cal])
    for (pos,n),data,orig in zip(planes,[c,s],[pc,ps]):
        assert len(data)==n
        w.seek(pos);assert w.write(data)==n
        assert get(w,pos,n)==data
        receipt['planes'].append(dict(offset=pos,before=H(orig).hexdigest(),after=H(data).hexdigest()))
    w.flush();os.fsync(w.fileno());w.seek(0)
    receipt['sha256']=hashlib.file_digest(w,'sha256').hexdigest()
    assert (receipt['sha256']==expected)==(mode=='restore')
    print(json.dumps(receipt))
if __name__=='__main__':edit(sys.argv[1])
