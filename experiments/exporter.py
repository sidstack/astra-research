"""Run only inside the CPU editor container, stdlib only. No in-place source writes."""
from rad import Rad,sha
import sys,os,math,json,array,struct,stat,shutil,time
PI='29d86083e2f4a926e2e1cd17e76c97d3f7c8b7bbbf9d796b717af52d34cdd99f'
BASE='3e76979973a51a92bbe39a61369cee6d894073d73636d90eeea693e4591f70f5'
DST='/tmp/candidate.rad'
def filehash(f):
    import hashlib
    f.seek(0)
    return hashlib.file_digest(f,'sha256').hexdigest()
def decode(code):
    return struct.unpack('<f',struct.pack('<I',code<<16))[0]
lut=[decode(x) for x in range(65536)]
def encode(v):
    bits=struct.unpack('<I',struct.pack('<f',v))[0]
    assert bits&0x7f800000!=0x7f800000
    out=(bits+0x7fff+((bits>>16)&1))>>16
    assert out&0x7f80!=0x7f80
    return out
def bf(raw,shape,mode,delta):
    assert sys.byteorder=='little'
    src=array.array('H',raw)
    assert len(src)==math.prod(shape)
    res=src[:];energy=error=drift=0.;count=0
    if mode=='patch':n,stride=256,1
    if mode=='merge':n,stride=4,1152
    if mode=='pos':n,stride=2304,1152
    if mode=='gain':n,stride=2048,1
    if mode=='query':
        assert tuple(shape)==(256,)
        n,stride=256,1
    assert len(src)%(n*stride)==0
    for start in range(0,len(src),n*stride):
        for i in range(start,start+stride):
            group=range(i,i+n*stride,stride)
            values=[lut[src[j]] for j in group]
            mean=-1. if mode=='query' else 0 if mode=='gain' else sum(values)/n
            shift=0
            for j,value in zip(group,values):
                w=value+(value-mean)*delta if delta else value
                code=encode(w)
                res[j]=code
                e=lut[code]-value
                energy+=value*value;error+=e*e;shift+=e;count+=code!=src[j]
            drift=max(drift,abs(shift/n))
    return res.tobytes(),dict(relative_l2=math.sqrt(error/energy),changed=count,max_mean_shift=drift)
def specification(name):
    mode,sign=name.split('_')
    if mode=='query':
        return mode,{'low':-.25,'high':.25}[sign],['blk.31.attn_q_norm.weight']
    if mode=='swap':
        assert sign in ['early','late']
        return mode,0,[f'blk.{i}.attn_{j}.weight' for i in range(3 if sign=='early' else 23,20 if sign=='early' else 40,4) for j in ['k','qg','v','output']]
    mag,keys=dict(merge=(.25,['merger.fc1.weight']),patch=(.15,['patch.weight']),pos=(.15,['pos.weight']),gain=(.10,['merger.fc2.weight','merger.fc2.bias']))[mode]
    return mode,mag*{'low':-1,'high':1,'lowhalf':-.5,'highhalf':.5,'lowfar':-1.5,'highfar':1.5}[sign],['v.'+k for k in keys]
def export(name):
    t=time.monotonic()
    assert os.getcwd()=='/tmp' and not os.path.exists('engine.pid')
    p=Rad('pi')
    if not os.path.exists(DST):
        assert shutil.disk_usage('/tmp').free>p.size+(8<<30)
        with open(DST,'xb') as out:
            p.f.seek(0);shutil.copyfileobj(p.f,out,8<<20);out.flush();os.fsync(out.fileno())
        with open(DST,'rb') as f:assert filehash(f)==PI
        open('last.json','w').write('[]')
    st=os.lstat(DST)
    assert stat.S_ISREG(st.st_mode) and st.st_nlink==1 and st.st_size==p.size
    params={};program=None
    extra=os.path.exists('/tmp/programs/locked.json')
    if extra:
        import radplanes
        inventory=json.load(open('/tmp/programs/locked.json'))
        assert set(inventory)==set(radplanes.NAMES)
    if extra and name in radplanes.NAMES:
        params,program=radplanes.read_program(name)
        assert inventory[name]==program
        mode,delta,keys='program',0,radplanes.targets(name)
    elif name=='noop':
        mode,delta,keys='roundtrip',0,['v.merger.fc1.weight','v.patch.weight','v.pos.weight','v.merger.fc2.weight','v.merger.fc2.bias']
        if extra:keys+=list(radplanes.SHAPES)
    else:mode,delta,keys=specification(name)
    if mode=='swap':
        b=Rad('base');assert p.entries==b.entries and filehash(b.f)==BASE
    log=[]
    with open(DST,'r+b') as f:
        previous=json.load(open('last.json'))
        with open('last.tmp','w') as note:json.dump(sorted(set(previous+keys)),note)
        os.replace('last.tmp','last.json')
        for key in previous:
            off,n,*_=p.entries[key];f.seek(off);f.write(p.read(off,n))
        for k in keys:
            off,n,shape,enc,dtype=p.entries[k]
            raw=p.read(off,n)
            if extra and k in radplanes.SHAPES:
                assert enc==3 and dtype is None and (name=='noop' or mode=='program')
                new,stats=radplanes.apply(name,k,raw,shape,params)
            elif mode=='swap':
                new=b.read(off,n)
                assert raw!=new
                stats={'donor':'base'}
            else:
                assert dtype==3 and enc==1 and n==math.prod(shape)*2
                method={'blk.31.attn_q_norm.weight':'query','v.patch.weight':'patch','v.pos.weight':'pos','v.merger.fc1.weight':'merge','v.merger.fc2.weight':'gain','v.merger.fc2.bias':'gain'}[k]
                assert mode in (method,'roundtrip')
                new,stats=bf(raw,shape,method,delta)
                if method=='query':
                    def effective(raw):return [1+lut[x] for x in array.array('H',raw)]
                    before,after=effective(raw),effective(new)
                    norm=sum(x*x for x in before)
                    stats.update(effective_gain=sum(x*y for x,y in zip(before,after))/norm,
                                 effective_rounding=math.sqrt(sum((y-x*(1+delta))**2 for x,y in zip(before,after))/norm))
                assert (raw==new)==(name=='noop')
            assert len(new)==n
            f.seek(off);assert f.write(new)==n
            f.seek(off);assert f.read(n)==new
            log.append(dict(key=k,offset=off,bytes=n,source=sha(raw),result=sha(new),**stats))
        f.flush();os.fsync(f.fileno())
        assert os.fstat(f.fileno()).st_size==p.size
        with open('last.tmp','w') as note:json.dump(keys,note)
        os.replace('last.tmp','last.json')
    evidence=dict(name=name,parent=PI,delta=delta,edits=log,elapsed=time.monotonic()-t)
    if program is not None:evidence['program']=program
    print(json.dumps(evidence))
if __name__=='__main__':export(sys.argv[1])
