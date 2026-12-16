"""Small paired replay for live math checks. No scoring or activation substitutions."""
from .trace import *
from .interface import setup

def examples(arm):
    assert arm in ('amp','bound','sham','address','pi')
    sysmsg,tasks=read(WORK/'repair/first.json')
    if arm!='pi':
        for i in (0,2):
            for state in ('clean','pending','wrong'):
                code=f'{i}-{state}'
                p=WORK/'repair/resume-strict'/code
                data=dict(system=sysmsg,text=tasks[i]+'\nActions so far: none')
                setup(data,'strict')
                old=read(p/'actions.json')[0]
                yield code,['resume-strict',code],old,data,p/'0.png'
    path=WORK/'replication/manifest.json'
    assert sha(path.read_bytes())==read(ROOT/'experiments/replication.json')['screens']
    subset=[(j,x) for j,x in enumerate(read(path)) if x['layout'] in [0,1] and x['saved']==1]
    assert sorted((x['app'],x['wrong']) for j,x in subset)==[('stamp',0),('stamp',1),('studio',0),('studio',1)]
    for j,x in subset:
        r=read(WORK/'replication'/('supp-'+arm+'-replicate')/'results.json')[j]
        base=read(WORK/'trace/newroles'/f'{j}-0'/'answer.json')
        assert x['sha']==r['sha']==base['version'] and base['request']==r['request']
        data=dict(system=sysmsg,text=x['request'][0]+'\nActions so far: none')
        yield f'n-{j}',['replicate',f'{j}-0'],r,data,WORK/'scenes/status'/(x['sha']+'.png')
def payload(row,model):
    name,ref,old,data,path=row
    im=path.read_bytes();assert sha(im)==old['sha']
    text=[dict(type='text',text=data['text']),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))]
    p=dict(model=model,stream=False,temperature=0,max_tokens=64,reasoning_effort='off',
           messages=[dict(role='system',content=data['system']),dict(role='user',content=text)])
    assert sha(json.dumps(p).encode())==old['request']
    return p
def prepare(arm):
    rows=list(examples(arm))
    assert len(rows)==(4 if arm=='pi' else 10)
    return [(x,payload(x,ID)) for x in rows]

def capture(pod,arm):
    prepared=prepare(arm)
    mode=7 if arm=='address' else 19
    with contextlib.closing(Trace(pod,'obs-'+arm)) as t:
        assert t.identity[0]==arm and t.model==ID
        assert t.identity==(WORK/pod/('supp-'+arm)/'identity').read_text().splitlines()
        for (name,ref,old,_,_),p in prepared:
            a,q=t.capture(name,ref,old['sha'],p,mode,-1,0,0,None)
            assert q[0] and not q[0][6] and q[0][2]==a['usage']['prompt_tokens'] and q[0][5]==81 and q[0][7]==0
            assert a['request']==old['request']
            if ref[0]=='replicate':assert (a['answer'],a['finish'])==(old['answer'],old['finish'])
            print(arm,name,q[0][2],q[0][5],flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
