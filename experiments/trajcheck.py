"""Check where strict policies fail on development. Never use relaxed readings to advance state or rescore."""
from .referee import manifest,check,build,commitment,parse,close,digest,tempfile,Path,sys,json,re
from .interface import normalize
from .metrics import episodes,WORK,read
from tools.studio import plt,publish
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from collections import Counter
cats=['Select','Save','Done','Other click','Repeat save','Alt. select','Alt. save','Alt. done','Alt. wrong','Other invalid','Premature']
palette=['#7dc6ef','#58c0b0','#b4e472','#ff9381','#f38c40','#536eb1','#147f70','#759f48','#d74662','#575263','#ff3d3d']
def annotate(tag):
    ep=episodes(tag+'-dev');frozen=check('dev')
    data=[]
    for j,(row,sig,t) in enumerate(zip(manifest('dev'),frozen,ep,strict=True)):
        with tempfile.TemporaryDirectory(dir=WORK/'desktop') as tmp:
            d,task,goal,keys=build(row,Path(tmp)/'state')
            assert commitment(row,d.capture(),task,goal)==sig
            requests=read(WORK/'desktop'/(tag+'-dev')/str(j)/'actions.json')
            trial=[]
            for step,b in enumerate(requests):
                assert b['image']==digest(d.capture())
                missing=[(key,val) for key,val in goal.items() if d.state.get(key)!=val]
                saved=d.saved and d.readback()==goal and d.state==goal
                expected=missing or (['done'] if saved else ['save'])
                raw=b['answer'].strip() if b['finish']=='stop' else ''
                strict=parse(raw)
                r=b.copy();normalize(r,'syntax')
                clean=r['answer'].strip() if b['finish']=='stop' else ''
                p=parse(clean);desired='done' if clean=='done' else None
                if p:desired=next((key for key,w in d.buttons.items() if d.childAt(*p)==w),None)
                ok=desired in expected
                actual=d.click(*strict) if strict else None
                assert json.loads(json.dumps(actual))==b['key']
                if strict or raw=='done':
                    assert p==strict
                    if ok:cat='Done' if raw=='done' else 'Save' if actual=='save' else 'Select'
                    else:cat='Premature' if raw=='done' else 'Repeat save' if saved and actual=='save' else 'Other click'
                else:
                    if p or desired=='done':
                        cat='Alt. '+('wrong' if not ok else desired if type(desired)==str else 'select')
                    else:cat='Other invalid'
                trial.append(dict(category=cat,stage='select' if missing else 'done' if saved else 'save',desired=desired,action=b['key'],
                      observed=raw=='done' or bool(strict),unambiguous=p is not None or clean=='done',aligned=ok,image=b['image']))
            assert t['saved']==(d.readback()==goal)
            close(d)
            data.append(dict(id=j,app=row[0],success=t['success'],saved=t['saved'],trial=trial))
    return data
def show(*tags):
    data={tag:annotate(tag) for tag in tags}
    f,ax=plt.subplots(1,len(tags),figsize=(max(6,3.4*len(tags)),8),squeeze=False,layout='constrained')
    summary={}
    for a,(tag,L) in zip(ax[0],data.items()):
        mat=-np.ones((24,6))
        turn=[t for v in L for t in v['trial']]
        first=[v['trial'][0] for v in L]
        order=sorted(range(24),key=lambda j:(L[j]['app'],j))
        for j,idx in enumerate(order):
            for step,k in enumerate(L[idx]['trial']):mat[j,step]=cats.index(k['category'])
        a.imshow(mat,cmap=ListedColormap(['#132537']+palette),interpolation='nearest',aspect='auto',vmin=-1,vmax=len(cats)-1)
        a.set(xticks=range(6),xticklabels=range(1,7),xlabel='Action opportunity',yticks=range(24),yticklabels=order if a is ax[0,0] else [],title=tag)
        a.axhline(11.5,lw=2,color='white')
        a.set_xticks(np.arange(.5,6,1),minor=True);a.set_yticks(np.arange(.5,24,1),minor=True);a.grid(which='minor',color='#132537',lw=1.8)
        a.grid(which='major',visible=False)
        if a is ax[0,0]:a.set_ylabel('Layout ID    ·    Shelf above line, Wires below')
        def info(seq):
            return dict(n=len(seq),events=Counter(t['category'] for t in seq),eligible=sum(t['unambiguous'] for t in seq),aligned=sum(t['aligned'] for t in seq))
        summary[tag]=dict(all=info(turn),first=info(first),**{k:info([t for t in turn if t['stage']==k]) for k in ['select','save','done']})
        print(tag,summary[tag]['all'],summary[tag]['first'])
    ax[0,len(tags)//2].legend(handles=[Patch(color=c,label=k) for c,k in zip(palette,cats)],ncols=min(len(tags)+1,6),
                loc='lower center',bbox_to_anchor=(.5,1.05),fontsize=8)
    publish('trajectory-stages',f,dict(categories=cats,summary=summary,data=data))
if __name__=='__main__':show(*sys.argv[1:])
