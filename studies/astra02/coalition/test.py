import os,sys,random
os.chdir('/tmp')
exec(open('digits/test.py').read().split("if __name__")[0])
m=sys.argv[1]
for key in jobs:
 if tokens(result('pi'+key))==tokens(result('base'+key)):continue
 p=position(key)
 if m!='swap':
    tag='ds'+m+key
    r=trial(tag,key,p)
    assert tokens(r)==tokens(result(m+key))
    assert read(tag,'40.logits')==read('c'+m+key,'40.logits')
 else:
    dst='dspi'+key;src='dsbase'+key
    x,y=read(dst,'40.streams'),read(src,'40.streams')
    assert len(x)==len(y)==16384
    for mask in [0,15]+list(range(1,15))+[16]:
        v=b''.join((y if mask>>k&1 else x)[k*4096:(k+1)*4096] for k in range(4))
        if mask==16:
            v=bytearray()
            for k in range(4):
                ids=list(range(2048));random.Random(key+str(k)).shuffle(ids)
                for h in ids:v+=y[4096*k+2*h:4096*k+2*h+2]
        name='dsx'+key+'_'+str(mask)
        r=trial(name,key,p,{'40.streams':v})
        assert tokens(r)[:p]==tokens(result(dst))[:p]==tokens(result(src))[:p]
        assert read(name,'40.streams')==x
        if mask in [0,15]:
            source=dst if not mask else src
            assert read(name,'40.logits')==read(source,'40.logits')
            assert tokens(r)[p]==tokens(result(source))[p]
 print(m,key,p,flush=True)
