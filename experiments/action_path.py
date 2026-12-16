"""Separate first-action evidence, lexical competition, syntax and click outcome on the pre-existing development grids."""
from .state import *
from .interaction import P
from .residual_axis import final_effect
from .gate_figures import palette
from functools import lru_cache
from collections import Counter
import re
OLD=S+['both'];ARMS=['strict','review','new']
COORDS=['Identity','Lowercase','Interaction','Action vs others','done − click','Done − Click']
@lru_cache(None)
def basis():
    words,D=actions();D=D.astype('f8')
    start=[words.index(w) for w in ['done','click','Done','Click']]
    other=sorted(set(range(12))-set(start))
    c=np.zeros((6,12))
    c[:,start]=np.array([[.5,-.5,.5,-.5],[.5,.5,-.5,-.5],[.5,-.5,-.5,.5],[.25]*4,[1,-1,0,0],[0,0,1,-1]])
    c[3,other]=-1/8
    assert np.allclose((c@c.T)[:4,:4],np.diag([1,1,1,.375]))
    return words,D,c,start,other
def contrasts(logits):
    _,_,c,start,_=basis()
    y=logits@c.T
    assert np.allclose(y[...,4],y[...,0]+y[...,2]) and np.allclose(y[...,5],y[...,0]-y[...,2])
    return y
def kind(w):return 'done' if w in ['done','Done'] else 'click' if w in ['click','Click'] else 'other'
def actual(a,k,expected=None,new=False):
    # Whole word at the start is a separate, strictly descriptive check.
    words=basis()[0]
    raw=a['answer']
    lead=next((w for w in words if raw.startswith(w)),None)
    word=next((w for w in words if re.match(re.escape(w)+r'\b',raw)),None)
    op='done' if k=='clean' else 'click'
    t=dict(lead=lead,word=word,leader_match=kind(word)==op,lower_start=word==op,operator=op,
      start=kind(word),stop=a['finish']=='stop',request=a['request'],verbatim=sha(raw.encode()))
    if expected is not None or new:
        done=raw=='done' and a['finish']=='stop'
        if new:
            ok=bool(a['hit']);valid=not a['invalid'];assert done==a['done']
        else:
            valid=done or a['xy'] is not None
            ok=done if k=='clean' else (valid and a['key']==expected)
        t.update(syntax=bool(valid),valid_op=bool(valid and ((k=='clean')==done)),hit=bool(ok),done=done)
    return t
def interpret(logits,k):
    y=contrasts(logits);L=logits[-1]
    words,D,c,start,other=basis()
    clean=k=='clean'
    wanted=int(not clean)
    m=L[start];irrelevant=L[other].max()
    exact=float(m[wanted]-np.delete(L,start[wanted]).max())
    lex=float(m[[wanted,wanted+2]].max()-max(m[1-wanted],m[3-wanted],irrelevant))
    return dict(lexical=L.tolist(),pred=words[L.argmax()],curve=y.tolist(),terminal=y[-1].tolist(),
        identity=bool((y[-1,0]>0)==clean),lower=bool((y[-1,4]>0)==clean),
        upper=bool((y[-1,5]>0)==clean),lexwin=lex>0,legalwin=exact>0,
        desired_lead=exact,desired_kind=lex,cap=float(m[wanted]-m[wanted+2]),other=float(m[wanted]-irrelevant))
def label(w,s):return ['pending','clean','both','wrong'][int(s)+int(w)*2]
def observed_acts():
    words,D,c,start,other=basis()
    boxes=read(P/'binding/allboxes.json');L=[]
    cube=np.load(WORK/'trace/binding/cube.npz')['X']
    rows=read(P/'binding/rows.json')
    preds=read(WORK/'trace/binding/predictions.json')
    assert len(preds)==len(rows)==192
    for v,r in zip(preds,rows):
        i,q,s,b=(r[k] for k in ['i','q','s','b'])
        k=label(q!=s,b);assert not r['prior'] or r['prior']==k
        y=cube[i,q,s,b]@D.T
        assert np.allclose(y[-1],v['logits'],atol=.0001)
        assert v['name']==r['name']
        L.append(dict(arm='crossed',layout=i,condition=k,app=r['app'],goal=q,saved=b,selected=s,
             **actual(v,k),**interpret(y,k)))
    for mode in ('strict','review','format'):
        for i in range(24):
            app=boxes[i]['app'];t=boxes[i]['targets'][0]
            for k in S:
                u=read(P/f'resume-{mode}/{i}-{k}/actions.json')[0]
                assert u['sha']==sha((P/f'resume-strict/{i}-{k}/0.png').read_bytes())
                target={'clean':'done','wrong':['collection' if app=='shelf' else 'out',t],'pending':'save'}[k]
                z=dict(arm=mode,layout=i,condition=k,app=app,**actual(u,k,target))
                if mode!='format':
                    a,x,d=load('desk'+('probe' if mode=='strict' else 'review'),f'{i}-{k}')
                    for key in ('answer','finish','request'):assert a[key]==u[key]
                    z.update(**interpret(x@D.T,k))
                    if mode=='strict':
                        same,=[v for v in L if v['arm']=='crossed' and v['layout']==i and v['goal']==0 and v['condition']==k]
                        assert same['request']==z['request'] and np.array_equal(z['terminal'],same['terminal'])
                L.append(z)
    new=read(WORK/'replication/manifest.json')
    out=read(WORK/'replication/supp-pi-replicate/results.json')
    assert len(new)==len(out)==48
    for i,(v,t) in enumerate(zip(out,new)):
        a,x,d=load('newroles',f'{i}-0')
        for key in ('answer','finish','request'):assert a[key]==v[key]
        assert t['sha']==v['sha']==a['version']
        k=label(t['wrong'],t['saved'])
        L.append(dict(arm='new',layout=t['layout'],condition=k,app=t['app'],**actual(v,k,new=True),**interpret(x@D.T,k)))
    (WORK/'actions.json').write_text(json.dumps(L))
def get(rows,arm,case=None):
    return [r for r in rows if (r['arm']==arm and (not case or case==r['condition']))]
def totals(R):
    def tally(k):
        return dict(Counter(str(r[k]) for r in R))
    def hits(keys):
        return {k:sum(v[k] for v in R) for k in keys}
    z=dict(n=len(R),initial=tally('lead'),words=tally('word'),**hits(['leader_match','lower_start']))
    if 'syntax' in R[0]:
        z.update(**hits(['syntax','valid_op','hit','done']),executable_lower=sum(t['lower_start'] and t['syntax'] for t in R))
    if 'terminal' in R[0]:
        z.update(**hits(['identity','lower','upper','lexwin','legalwin']),mean=np.mean([r['terminal'] for r in R],0).tolist(),
                 parity=sum(r['pred']==r['lead'] for r in R),boundary=sum(r['word']==r['pred'] for r in R),
                 rank=sum(r['desired_lead']>0 for r in R),
                 margins={k:np.mean([r[k] for r in R]) for k in ['desired_lead','desired_kind','cap','other']})
    return z
def layouts(R):
    L=[]
    for i in sorted(set(r['layout'] for r in R)):
        s=[t for t in R if t['layout']==i];clean=[t for t in s if t['condition']=='clean']
        other=[t for t in s if t['condition']!='clean']
        assert len(clean)>0 and len(other)>0
        low=np.min([r['terminal'] for r in clean],0);high=np.max([r['terminal'] for r in other],0)
        L.append(dict(app=s[0]['app'],layout=i,minimum=low.tolist(),maximum=high.tolist(),gap=(low-high).tolist(),sign=((low>0)&(high<0)).tolist()))
    return L
def stats():
    D=read(WORK/'actions.json');out=[]
    for arm in ['crossed','strict','format','review','new']:
        R=get(D,arm)
        for app in ['all']+sorted(set(t['app'] for t in R)):
            T=[r for r in R if app=='all' or r['app']==app]
            cond={'any':totals(T)}
            for k in OLD:
                s=get(T,arm,k)
                if not s:continue
                cond[k]=totals(s)
            entry=dict(arm=arm,app=app,conditions=cond)
            if arm!='format':
                l=layouts(T);entry.update(layouts=l,ordered=(np.array([v['gap'] for v in l])>0).sum(0).tolist(),
                    separated=np.array([v['sign'] for v in l]).sum(0).tolist())
            out.append(entry)
            if app=='all':
                print(arm,entry.get('ordered'),entry.get('separated'),cond['any'].get('parity'),cond['any'].get('boundary'))
                for k,t in cond.items():
                    if k=='any':continue
                    print(k,[t.get(m) for m in ('n','identity','lower','upper','lexwin','legalwin','leader_match','lower_start','syntax','valid_op','hit')],np.round(t.get('mean',[])[:4],2))
    (WORK/'action-stats.json').write_text(json.dumps(out))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
