"""Split a measured balanced quartet contrast into bias, task and stimulus, then project onto the required response."""
from .receiver_query import *
def split(x):
    assert x.ndim>=3 and x.shape[:2]==(14,4) and x.shape[-1]==4
    assert abs(x.sum(-1)).max()<1.e-5
    avg=x.mean(1,keepdims=True);gm=avg.mean(0,keepdims=True)
    K=(np.eye(4)-.25).reshape(1,4,*([1]*(x.ndim-3)),4)
    def prod(x,y):return (x*y).mean((0,1)).sum(-1)
    rx=x-avg
    t=prod(rx,K)*4/3
    target=K*np.expand_dims(t,-1)
    parts=[gm,avg-gm,target,rx-target]
    ss=np.stack([prod(a,a) for a in parts])
    total=prod(x,x)
    assert np.allclose(ss.sum(0),total)
    individual=np.sum(x*K,-1).mean(1)*4/3
    common=np.broadcast_to(gm,x.shape)
    assert np.allclose(prod(common,K),0)
    return dict(energy=ss.tolist(),power=total.tolist(),fraction=(ss/np.maximum(total,1.e-15)).tolist(),
        aligned=t.tolist(),per_task=individual.tolist(),grand=gm[0,0].tolist(),family=avg[:,0].tolist())
def series():
    r=read(WORK/'query-account.json');late=read(WORK/'receiver-query.json')
    output=[]
    for sender in (31,35,39):
        for stage in (['temp','cand'] if sender==31 else ['temp']):
            rows=[z for z in r if z['block']==sender and z['source'].startswith(stage) and z['gain']!=100]
            def gather(D,k):
                order=lambda s:(s['task'],s['label'],s['gain'])
                L=sorted(D,key=order)
                assert len(L)==112 and [v['label'] for v in L]==sum(([i]*2 for i in range(4)),[])*14
                v=np.stack([t[k] for t in L])
                x=v.reshape(14,4,2,*v.shape[1:])
                return (x[:,:,1]-x[:,:,0])*.5,(x[:,:,1]+x[:,:,0])*.5
            T,U=gather(rows,'transfer')
            X,Y=gather(rows,'move')
            assert np.allclose(T[:,:,-1],X)
            stats=dict(total=split(X),curve=split(T),asymmetry=split(U),direct=split(gather(rows,'static')[0]),
                       gain_up=split(X+Y),gain_down=split(Y-X))
            for B in [35,39]:
                if B<=sender:continue
                q=sample(late,sender,B,stage)
                stats[str(B)]=split(gather(q,'heads')[0].sum(-2))
            output.append(dict(sender=sender,stage=stage,tasks=sorted(set(z['task'] for z in rows)),**stats))
    (WORK/'broadcast.json').write_text(json.dumps(output))
    for r in output:
        print(r['sender'],r['stage'])
        for k in ('total','direct','35','39','gain_up','gain_down'):
            if k in r:print(k,np.round(r[k]['fraction'],3),round(r[k]['aligned'],4),round(r[k]['power']**.5,3))
        print('asymmetry',round((r['asymmetry']['power'][-1]/r['total']['power'])**.5,2))
def visual():
    D=read(WORK/'broadcast.json')
    f,A=plt.subplots(2,3,figsize=(15,8.0),layout='constrained',width_ratios=[1,1.18,1.13])
    modes=['Grand mean','Task within group','Required response','Other within layout']
    colors=[palette[4],palette[1],palette[0],palette[3]]
    labels=['31 a','31 b','35 a','39 a']
    for j,key in enumerate(['total','direct']):
        a=A[j,0]
        left=0
        for k,name in enumerate(modes):
            x=np.array([r[key]['fraction'][k] for r in D])
            a.barh(labels,x,left=left,color=colors[k],label=name,height=.58)
            left+=x
        a.set(xlim=(0,1),xlabel='Fraction of centered digit-vector energy',title=['Live response','Projection at sender only'][j],ylim=(4.8,-.6))
        if not j:a.legend(loc='lower center',fontsize=8,ncol=2)
        a=A[j,1];r=D[j];q=r['curve'];v=np.arange(63,81)
        a.stackplot(v,*np.array(q['fraction']),colors=colors)
        a.set(xlim=(63,80),ylim=(0,1),xticks=[63,67,71,75,79],xlabel='Measured HC read · final at 80',title=f"31 {['a','b'][j]}  /  unembedding at successive reads")
        a=A[j,2]
        for k,t in enumerate(['total','direct','35','39']):
            u=r[t]['grand']
            a.bar(np.arange(4)+.188*(k-1.5),u,width=.17,color=palette[k],label=['Live','31 direct','35 cond.','39 cond.'][k])
        a.axhline(0,c='white',alpha=.25)
        a.set(xticks=range(4),xlabel='Digit',ylabel='Signed logit change',title=f"31 {['a','b'][j]}  /  which label does the mean favor?",ylim=(-.15,.16))
        if j==0:a.legend(ncol=2,loc='upper right',fontsize=8)
    f.suptitle('Query sensitivity    /    half-difference between ×1.25 and ×0.75  ·  14 balanced quartets per group')
    publish('broadcast',f,dict(records=D,queries=sha((WORK/'query-account.json').read_bytes()),receiver=sha((WORK/'receiver-query.json').read_bytes())))
def relay():
    D=read(WORK/'receiver-summary.json')
    labels=['31 → 35 a','31 → 35 b','31 → 39 a','31 → 39 b','35 → 39 a']
    f,A=plt.subplots(2,2,figsize=(14,9.2),layout='constrained',height_ratios=[1,1.3])
    for j,(k,title) in enumerate([('tv','Mass moved by the recorded later query  ·  %'),('self_mass','Omitted last-token mass before intervention  ·  %')]):
        x=np.stack([r['all'][k] for r in D])*100
        a=A[0,j];im=a.imshow(x,cmap='magma',aspect='auto',interpolation='nearest')
        for (p,t),v in np.ndenumerate(x):
            a.text(t,p,f'{v:.0f}' if j else f'{v:.1f}',ha='center',va='center',fontsize=7.6,color='#111f2a' if v>x.max()*.7 else 'white')
        a.set(xticks=range(16),yticks=range(5),yticklabels=labels,title=title,xlabel='Receiving head')
    for i,r in enumerate(D[:2]):
        v=r['all'];z=A[1,0];m=100*np.array(v['choice_mass'])[5]
        z.barh(np.arange(6)+.33*(i-.5),m,height=.31,label=['First 56','Other 56'][i],color=palette[i])
    z.set(yticks=range(6),yticklabels=['Other prefix','Prefix digits','Label boxes','Control boxes','Other image','Suffix'],xlabel='Change  ·  percentage points',title='31 → 35 / 5  ·  toward non-digit prefix')
    z.axvline(0,c='white',alpha=.6);z.legend(loc='upper right',fontsize=8)
    z=A[1,1]
    for j,r in enumerate(D):
        a=r['all'];k=np.array([a['direct']['final']['cosine'],a['heads'][-1]['plus_sender']['cosine'],a['heads'][-1]['residual']['cosine']])
        z.barh(j+.236*np.arange(-1,2),k,height=.22,color=palette[:3])
    from matplotlib.patches import Patch
    z.legend(handles=[Patch(fc=c,label=m) for c,m in zip(palette,['Sender vs live','Sum vs live','Receiver vs live minus sender'])],loc='upper right',fontsize=8)
    z.axvline(0,c='white',alpha=.45)
    z.set(yticks=range(5),yticklabels=labels,ylim=(4.6,-.6),xlim=(-.24,1),xlabel='Pooled cosine on the four digits',title='Do later reads explain the missing change?')
    f.suptitle('Conditional attention    /    terminal Q and output gate from intervention, earlier K and V from original')
    publish('conditional-queries',f,dict(summary=D,raw=sha((WORK/'receiver-query.json').read_bytes())))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
