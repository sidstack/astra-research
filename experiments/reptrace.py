"""Forward tracing of the same developmental requests as the independent replication evaluator."""
from .trace import *
def capture(pod,tag,mode='7',orders='both'):
    assert orders in ['normal','both']
    path=WORK/'replication/manifest.json'
    h=read(ROOT/'experiments/replication.json')
    assert sha(path.read_bytes())==h['screens']
    with contextlib.closing(Trace(pod,tag)) as t:
        assert t.identity[0]=='pi'
        for j,item in enumerate(read(path)):
            file=WORK/'scenes/status'/(item['sha']+'.png')
            im=file.read_bytes();assert sha(im)==item['sha']
            for order in ([0,1] if orders=='both' and len(set(item['request']))==2 else [0]):
                system=read(WORK/'repair/first.json')[0]
                text=item['request'][order]+'\nActions so far: none'
                block=[dict(type='text',text=text),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))]
                p=dict(model=t.model,stream=False,temperature=0,max_tokens=64,reasoning_effort='off',
                       messages=[dict(role='system',content=system),dict(role='user',content=block)])
                key=f'{j}-{order}'
                a,q=t.capture(key,['replicate',key],item['sha'],p,int(mode),-1,0,0,None)
                assert q[0] and not q[0][6] and q[0][2]==a['usage']['prompt_tokens'] and q[0][5]==81
                if j%10==0:print(j,order,flush=True)
if __name__=='__main__':capture(*sys.argv[1:])
