"""Paired development counterfactuals. No target values in model requests."""
from .referee import *
import random
def run(name):
    dest=Path('work/repair')/name;dest.mkdir(parents=True,exist_ok=False)
    cases=manifest('dev')
    order=[(j,condition) for j in range(len(cases)) for condition in ('clean','pending','wrong')]
    random.Random(210).shuffle(order)
    summary=[]
    for j,condition in order:
        row=cases[j]
        folder=dest/f'{j}-{condition}';folder.mkdir()
        d,task,goal,keys=build(row,folder/'state')
        plan=keys.copy()
        if condition=='wrong':
            g,v=plan[-2]
            plan[-2]=(g,(v+1)%len(d.selections[g]))
        if condition=='pending':plan.pop()
        for key in plan:assert d.click(*d.center(key))==key
        assert (d.readback()==goal)==(condition=='clean')
        assert d.saved==(condition!='pending')
        task+=' You are resuming work. Check the current state and finish if needed.'
        history=[];steps=[];done=False
        for i in range(6):
            im=d.capture()
            (folder/f'{i}.png').write_bytes(im)
            res=send(im,task,history)
            raw=res['answer'] if res['finish']=='stop' else ''
            p=parse(raw);done=raw=='done'
            key=d.click(*p) if p else None
            history.append(raw if done or p else 'invalid')
            steps.append(dict(**res,key=key,xy=p,sha=digest(im)))
            if done:break
        ok=d.readback()==goal and d.saved and d.state==goal
        summary.append(dict(case=j,app=row[0],condition=condition,accept=history[0]=='done',first=history[0],success=done and ok,
                            correct=ok,premature=done and not ok,steps=len(steps),invalid=history.count('invalid')))
        (folder/'actions.json').write_text(json.dumps(steps));close(d)
    (dest/'summary.json').write_text(json.dumps(summary))
    print('{}',flush=True)
if __name__=='__main__':run(sys.argv[1])
