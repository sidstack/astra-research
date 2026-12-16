"""Reconstruct exact desktop states for descriptive comparison only, after the locked scores."""
from .trajcheck import *
from .supp_eval import NAMES,tag,OUT,sha
from .suppfig import COL,LABEL
from .replicate import build as replica_build,verify
def get(tag0):
    return [read(WORK/'desktop'/(tag0+'-dev')/str(i)/'actions.json') for i in range(24)]
def encode(x):
    p=x['answer'].strip() if x['finish']=='stop' else ''
    strict=parse(p)
    if p=='done':return 'done'
    if strict:return 'click'
    return 'invalid'
def status_description(a):
    # None of these readings changes the actual trajectory, including hypothetical clicks.
    raw=read(WORK/'replication'/((a if a!='stock' else 'supp-pi')+'-replicate')/'results.json')
    rows=[]
    for j,(x,y) in enumerate(zip(verify(),raw,strict=True)):
        with tempfile.TemporaryDirectory(dir=WORK/'replication') as tmp:
            desk,m=replica_build(x['layout'],x['wrong'],x['saved'],Path(tmp)/'state')
            assert x==m and x['sha']==y['sha']==digest(desk.capture())
            r=y.copy();normalize(r,'syntax')
            text=r['answer'].strip() if y['finish']=='stop' else '';p=parse(text)
            desired=(x['target'],x['goal'][x['target']]) if x['wrong'] else ('done' if x['saved'] else 'save')
            at='done' if text=='done' else None
            if p:at=next((key for key,button in desk.buttons.items() if desk.childAt(*p)==button),None)
            assert not y['hit'] or at==desired
            kind='exact' if y['hit'] else ('alternative' if at==desired else ('ambiguous' if not p and text!='done' else 'misdirected'))
            rows.append(dict(id=j,layout=m['layout'],stage='change' if m['wrong'] else desired,kind=kind,prediction=at,legal=not y['invalid'],form=encode(y)))
            close(desk)
    return rows
def measure():
    source=read(OUT/'preliminary.json')
    arms=['stock']+list(map(tag,NAMES))
    examples=[];counts=[];replication=[];paired=[]
    for ia,a in enumerate(arms):
        d=annotate(a)
        extra=status_description(a)
        trials=[q for t in d for q in t['trial']]
        stats=dict(total=len(trials),invalid=sum(not r['observed'] for r in trials),saved=sum(t['saved'] for t in d),success=sum(t['success'] for t in d))
        expected=source['arms'][NAMES[max(0,ia-1)]]['dev']['after' if ia else 'before']
        assert all(stats[k]==expected['steps' if k=='total' else k] for k in stats)
        stage=Counter((t['stage'],t['category']) for t in trials)
        tally=dict(overall=stats,stages={k:{c:stage[k,c] for c in cats} for k in ['select','save','done']},states=Counter(x['kind'] for x in extra))
        meta=get(a)
        if not examples:ctrl=meta
        changes=[]
        for i,(X,Y) in enumerate(zip(ctrl,meta,strict=True)):
            def firstdiff(transform):
                return next((j for j in range(max(len(X),len(Y))) if j>=min(len(X),len(Y)) or transform(X[j])!=transform(Y[j])),None)
            j=firstdiff(lambda r:(r['answer'],r['finish']))
            k=firstdiff(lambda r:(r['image'],r['key'],encode(r)=='done'))
            if j is not None and j<len(X) and j<len(Y):assert X[j]['image']==Y[j]['image'] and X[j]['request']==Y[j]['request']
            changes.append(dict(id=i,first=j,first_event=k,any_change=j is not None,event_change=k is not None))
        print(a,stats,tally['states'],'altered strings',sum(r['any_change'] for r in changes),'events',sum(r['event_change'] for r in changes))
        examples.append(d);counts.append(tally);replication.append(extra);paired.append(changes)
    doc=dict(arms=arms,traces=examples,counts=counts,replica=replication,differences=paired)
    (OUT/'annotations.json').write_text(json.dumps(doc))
    return doc
def draw():
    d=read(OUT/'annotations.json')
    f,axes=plt.subplots(1,5,figsize=(14,8.5))
    keep=sorted(range(24),key=lambda i:(d['traces'][0][i]['app'],i))
    for j,(t,ax) in enumerate(zip(d['traces'],axes)):
        events=np.full((24,6),-1)
        for i,idx in enumerate(keep):
            row=t[idx]
            assert row['id']==idx
            for k,e in enumerate(row['trial']):events[i,k]=cats.index(e['category'])
            if row['success']:ax.add_patch(plt.Rectangle((-.47,i-.45),5.94,.90,fill=False,color='white',lw=1.4,zorder=5))
        ax.imshow(events,cmap=ListedColormap(['#132537']+palette),interpolation='nearest',aspect='auto',vmin=-1,vmax=len(cats)-1)
        ax.axhline(11.5,color='white',lw=1.3)
        ax.set_xticks(np.arange(.5,6,1),minor=True);ax.set_yticks(np.arange(.5,24,1),minor=True)
        ax.grid(which='minor',color='#142234',lw=1.7)
        ax.set(yticks=range(24),yticklabels=keep if not j else [],xticks=range(6),xticklabels=range(1,7),xlabel='Action opportunity',title=LABEL[j])
        if not j:ax.set_ylabel('Shelf (above line)   /   Wires')
    f.subplots_adjust(top=.84,left=.06,right=.99,bottom=.075,wspace=.09)
    f.legend(handles=[Patch(color=c,label=l) for l,c in zip(cats,palette)],ncols=6,fontsize=9,loc='upper center',bbox_to_anchor=(.5,.945))
    f.suptitle('Actual development episodes    ·    white frames show exact completion, alternate forms were invalid')
    publish('supplemental-episodes',f,d)
    fig,ax=plt.subplots(1,3,figsize=(15,5.6),layout='constrained')
    for idx,c in enumerate(('change','save','done')):
        start=np.zeros(5)
        for key,color in [('exact','#71d4b6'),('alternative','#41799b'),('misdirected','#f2a76c'),('ambiguous','#56537c')]:
            count=np.array([sum(t['stage']==c and t['kind']==key for t in f) for f in d['replica']])
            u=ax[idx].barh(range(5),count,left=start,color=color,label='Other reply' if key=='ambiguous' else key)
            for j,n in enumerate(count):
                if n:ax[idx].text(start[j]+n*.5,j,str(n),va='center',ha='center',color='#132334' if key in ['exact','misdirected'] else 'white')
            start+=count
        assert (start==(24 if not idx else 12)).all()
        ax[idx].set(title=['Wrong selection','Correct but pending','Correct and saved'][idx],yticks=range(5),yticklabels=LABEL if idx==0 else [],xlabel='Screens')
        ax[idx].invert_yaxis()
    ax[1].legend(ncols=4,loc='lower center',bbox_to_anchor=(.5,1.1))
    fig.suptitle('First-action diagnostics in Stamp and Studio    /    only exact actions score')
    publish('action-readback',fig,dict(source=sha((OUT/'annotations.json').read_bytes()),stages=d['replica'],labels=LABEL))
if __name__=='__main__':
    for n in sys.argv[1:]:globals()[n]()
