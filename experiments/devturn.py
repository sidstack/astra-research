"""Freeze exact replay of the first dev resume turn. No state, label or answer in transmitted text."""
import sys,json,base64,contextlib
from pathlib import Path
from .interface import setup
def prepare():
    from .referee import check,manifest,build,close,commitment,digest
    frozen=check('dev');tasks=[]
    import tempfile
    with tempfile.TemporaryDirectory(dir='work') as t:
        for row,sig in zip(manifest('dev'),frozen,strict=True):
            d,task,goal,keys=build(row,Path(t)/'state')
            assert commitment(row,d.capture(),task,goal)==sig
            tasks.append(task+' You are resuming work. Check the current state and finish if needed.')
            close(d)
    from .referee import system
    Path('work/repair/first.json').write_text(json.dumps([system,tasks]))
def replay(pod,name,variant='strict',mode='7',plan='none',count='24'):
    from .trace import Trace,sha,read,WORK
    source=WORK/'repair'/('resume-'+variant)
    system,tasks=read(WORK/'repair'/'first.json')
    rows=[dict(tag=f'{j}-{c}',case=j,condition=c,params=[int(mode),-1,0,0]) for j in range(int(count)) for c in ['clean','pending','wrong']]
    if plan!='none':rows=read(WORK/'plans'/plan/'plan.json')
    with contextlib.closing(Trace(pod,name)) as t:
        for no,item in enumerate(rows):
            i,c=item['case'],item['condition'];r=f'{i}-{c}';orig=source/r
            im=(orig/'0.png').read_bytes()
            old=read(orig/'actions.json')[0];assert sha(im)==old['sha']
            data=dict(system=system,text=tasks[i]+'\nActions so far: none')
            setup(data,variant)
            text=[dict(type='text',text=data['text']),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(im).decode()))]
            p=dict(model=t.model,stream=False,temperature=0,max_tokens=64,reasoning_effort='off',messages=[dict(role='system',content=data['system']),dict(role='user',content=text)])
            assert sha(json.dumps(p).encode())==old['request']
            donor=None
            if plan!='none':
                donor=(WORK/'plans'/plan/(item['tag']+'.bin')).read_bytes()
                assert sha(donor)==item['sha']
            a,h=t.capture(item['tag'],['resume-'+variant,r],old['sha'],p,*item['params'],donor)
            if no%10==0:print(no,r,h[0],flush=True)
            assert h[0] and not h[0][6] and h[0][2]==a['usage']['prompt_tokens'] and h[0][5]==81
            if plan=='none':
                assert a['request']==old['request'] and a['answer']==old['answer'] and a['finish']==old['finish'],r
            else:assert h[0][7]==1
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
