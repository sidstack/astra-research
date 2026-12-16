from probe import *
import math,random
def read(tag,site):return (A/tag/site).read_bytes()
def bf(v):
 return [struct.unpack('<f',b'\0\0'+v[i:i+2])[0] for i in range(0,len(v),2)]
def encode(v):
 out=bytearray()
 for x in v:
    a,=struct.unpack('<I',struct.pack('<f',x))
    out+=struct.pack('<H',(a+32767+((a>>16)&1))>>16)
 return bytes(out)
def patch(target,source,layers,site='mix',head=None):
 assert read(target,'tokens')==read(source,'tokens')
 data={}
 for l in layers:
    if head is None:
        k=f'{l}.{site}'
        data[k]=read(source,k)
    else:
        for name in ['codes','scales']:
            k=f'{l}.{name}'
            x,y=read(target,k),read(source,k)
            assert len(x)==len(y)
            h=len(read(target,f'{l}.codes'))//256
            assert head<h and len(x)%h==0
            a=head*len(x)//h;b=(head+1)*len(x)//h
            data[k]=x[:a]+y[a:b]+x[b:]
 return data
def screen(target,other):
 for l in [*range(3,40,4),'all','early','late','id','wrong']:
    layers={'all':range(3,40,4),'early':range(3,20,4),'late':range(23,40,4),'id':[19],'wrong':[19]}.get(l,[l])
    donor=target if l=='id' else (other+'cf' if l=='wrong' else other)
    tag=target+'mix'+str(l)
    if not (A/tag).exists():trial(tag,changes=patch(target,donor,layers))
if __name__=='__main__':screen(*sys.argv[1:])
