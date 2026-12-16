"""A five-call identity and prefix check, strictly on the old resume prompts, never scored."""
from .liveproof import *
CASES=['0-clean','0-pending','2-clean','2-wrong','0-clean']
def prepare_old():
    system,tasks=read(WORK/'repair/first.json')
    rows=[]
    for name in CASES:
        src=WORK/'repair/resume-strict'/name
        old=read(src/'actions.json')[0]
        data=dict(system=system,text=tasks[int(name.split('-')[0])]+'\nActions so far: none')
        setup(data,'strict')
        row=name,['resume-strict',name],old,data,src/'0.png'
        rows.append((row,payload(row,ID)))
    return rows

def capture(pod):
    sequence=prepare_old()
    with contextlib.closing(Trace(pod,'early-rows')) as t:
        assert t.identity[0]=='pi' and t.model==ID
        assert t.identity==(WORK/pod/'supp-pi'/'identity').read_text().splitlines()
        assert (WORK/pod/'obs-pi/plugins').read_text()==(WORK/'build/prefix/plugin.log').read_text()
        for i,((name,ref,old,_,_),p) in enumerate(sequence):
            a,q=t.capture(str(i),ref,old['sha'],p,20,-1,0,0,None)
            assert q[0] and not q[0][6] and q[0][2]==a['usage']['prompt_tokens'] and q[0][5]==81 and q[0][7]==0
            assert all(a[k]==old[k] for k in ('request','finish','answer'))
            print(name,q[0][8:],flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
