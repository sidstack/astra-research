import os,sys,json,random,struct,hashlib,math,time
from pathlib import Path
os.chdir('/tmp')
sys.path.insert(0,'/tmp/experiments/astra')
import ground
from probe import request
ground.A=Path('/tmp')
A=Path('axis')
tasks=json.load(open('dev.json'))
def send(body,router):
 r=json.loads(request('/v1/chat/completions',body))
 return r
ground.send=send
def trial(i,label,mode):
 dest=A/('img'+str(i))
 path=dest/(label+'.json')
 if path.exists():return json.load(open(path))
 assert not (dest/'chunks').exists()
 request('/reset_prefix_cache',{})
 (A/'arm').write_text(dest.name+' '+str(mode))
 try:r=ground.predict(tasks[i],'off',False)
 finally:(A/'arm').unlink()
 assert r['point'] and not r['usage']['prompt_tokens_details']['cached_tokens'],r
 chunks=[list(map(int,s.split())) for s in (dest/'chunks').read_text().splitlines()]
 total=0
 for pos,n,flag in chunks:
    assert pos==total and mode==flag
    total+=n
 assert total==r['usage']['prompt_tokens']
 (dest/'chunks').rename(dest/(label+'.chunks'))
 path.write_text(json.dumps(r))
 return r
def load(i):
 d=A/('img'+str(i));d.mkdir(exist_ok=True)
 orig=trial(i,'clean',0)
 ids=[];ro=[];parts=[]
 for p in sorted(d.glob('*.raw'),key=lambda p:int(p.stem)):
    b=p.read_bytes();n=len(b)//4112
    assert len(b)==4112*n and int(p.stem)==len(ids)
    ids.extend(struct.unpack_from(f'<{n}i',b))
    r=memoryview(b)[n*4:n*16].cast('i')
    ro.extend(zip(*[r[j*n:j*n+n] for j in range(3)]))
    parts.append(b[n*16:])
 x=b''.join(parts)
 ix=[j for j,v in enumerate(ids) if v==248056]
 assert ix==list(range(ix[0],ix[-1]+1))
 w,h=tasks[i]['img_size']
 nx,ny=round(w/32),round(h/32)
 if nx*ny>4096:
    s=math.sqrt(w*h/4194304)
    nx,ny=int(w/s/32),int(h/s/32)
 print(i,len(ix),nx,ny,[ro[ix[q]] for q in [0,1,nx,-1]],flush=True)
 assert nx*ny==len(ix)
 first=ro[ix[0]]
 assert all(ro[k][1]-first[1]==j//nx and ro[k][2]-first[2]==j%nx for j,k in enumerate(ix))
 return orig,x,d,ix,nx,ny
def run(i):
 r,x,d,ix,nx,ny=load(i)
 f=d/'replace'
 modes=['identity','horizontal','vertical','permute']+(['small'] if i<12 else [])
 for m in modes:
    if (d/(m+'.json')).exists():continue
    sign=1 if i%2==0 else -1
    dx=sign*round(nx/(16 if m=='small' else 8)) if m in ['small','horizontal'] else 0
    dy=sign*round(ny/8) if m=='vertical' else 0
    source=[((k//nx-dy)%ny)*nx+((k%nx-dx)%nx) for k in range(nx*ny)]
    if m=='permute':random.Random(2073+i).shuffle(source)
    y=bytearray(x)
    for a,b in zip(ix,source):
        y[a*4096:(a+1)*4096]=x[ix[b]*4096:(ix[b]+1)*4096]
    f.write_bytes(y)
    z=trial(i,m,1)
    if m=='identity':assert r['point']==z['point']
    (d/(m+'.metadata')).write_text(json.dumps(dict(dx=dx,dy=dy,nx=nx,ny=ny,sha256=hashlib.sha256(y).hexdigest())))
 print('done',i,flush=True)
if __name__=='__main__':
 for i in range(int(sys.argv[1]),int(sys.argv[2])):run(i)
