"""From encoded tensors through independently verified live outputs to sign and cancellation."""
from .weightpath import *
from .suppfig import COL,LABEL
from collections import Counter
from pathlib import Path
WRITERS=['amp','bound','sham']
def records(name):
    a=read(PROG/('obs-'+name+'.json'))
    assert a['artifact']==identity(name)['digest']
    return a['rows']
def labels(q):
    return [r['app'].title()+' '+r['state'] for r in q]
def gaps(q):
    y=[]
    for app in ('shelf','wires','stamp','studio'):
        z={r['state']:r for r in q if r['app']==app}
        for k in (['pending','wrong'] if len(z)==3 else ['wrong']):
            delta={s:z['clean'][s]-z[k][s] for s in ['progress','control','live']}
            y.append(dict(app=app,state=k,**delta))
    return y

def summarize(r):
    s=r['residual'];writes=s['writers'];e=s['increments']
    assert len(e)==81 and not any(e[:73])
    rows=[]
    for key in ('73','77'):
        a=writes[key]
        u=a['parts'];w=dict(ideal=u['ideal'],coding=u['coding'],prior=u['prior'],interaction=u['cross'],
              internal=u['injection']+u['injection_round']+u['projection_round'])
        assert np.isclose(sum(w.values()),e[int(key)],atol=1e-5)
        rows.append(w)
    totals={s:sum(x[s] for x in rows) for s in rows[0]}
    totals.update(others=sum(e[h] for h in [74,75,76,78]),attention=e[79],ffn=e[80],terminal=s['mix']+s['read_residual'])
    assert abs(r['progress']-sum(totals.values()))<.0002
    return totals

def writers():
    sets=[records(a) for a in WRITERS];order=labels(sets[0])
    f,axes=plt.subplots(3,2,figsize=(16,11),width_ratios=[1.1,1.4],layout='constrained')
    info=[]
    for j,(arm,items) in enumerate(zip(WRITERS,sets)):
        assert labels(items)==order
        terms=[summarize(x) for x in items]
        keys=list(terms[0]);m=np.array([list(v.values()) for v in terms])
        act=np.array([x['progress'] for x in items])
        err=max(q['err'] for x in items for q in x['residual']['writers'].values())
        bit=np.mean([q['exact'] for x in items for q in x['residual']['writers'].values()])
        gap=gaps(items)
        print(arm,'max error',err,'fraction exact',round(float(bit),5),'total shifts',np.round(act,3),'clean gains',np.round([t['progress'] for t in gap],3))
        print('scores',keys,np.round(m.mean(0),4),'same',sum(r['raw_same'] for r in items))
        p=axes[j,0]
        for k,(v,txt,c) in enumerate([(m[:,0],'Specified',COL[1]),(m[:,:2].sum(1),'Encoded direct',COL[4]),(act,'Live readout',COL[2])]):
            p.bar(np.arange(len(items))+(k-1)*.245,v,width=.235,label=txt,color=c)
        p.set(xticks=range(len(items)),xticklabels=order if j==2 else [],ylabel='Change in done − click logits',title=LABEL[j+1]+'    ·    final projection')
        p.axhline(0,lw=.7,color='white')
        p.tick_params(axis='x',labelsize=8,rotation=35)
        for k in [2.5,5.5,7.5]:p.axvline(k,color='white',lw=.5,alpha=.4)
        if j==0:p.legend(ncols=3,fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.09))
        p=axes[j,1];mat=np.column_stack([m,m.sum(1)]).T
        z=np.max(abs(mat))
        p.imshow(mat,cmap='BrBG',aspect='auto',vmin=-z,vmax=z)
        for a,b in np.ndindex(mat.shape):
            d=mat[a,b]
            if abs(d)>.005 or a==mat.shape[0]-1:p.text(b,a,f'{d:+.2f}',color='white' if abs(d)>.53*z else '#0c1521',ha='center',va='center',fontsize=7.5)
        p.set(xticks=range(10),xticklabels=order if j==2 else [],yticks=range(10),yticklabels=['Specified','Encoding','Input change','Product','Injection, rounding','Other writes','39 attention','39 FFN','Final mixing','Total'],
             title=f'Additive accounting    ·    maximum projection error {100*err:.3f}%')
        p.tick_params(axis='y',labelsize=8);p.tick_params(axis='x',labelsize=8,rotation=35)
        p.axhline(8.5,c='black')
        info.append(dict(arm=arm,scores=terms,max_error=err,exact=bit,paired=gap,source=sha((PROG/('obs-'+arm+'.json')).read_bytes())))
    f.suptitle('Live replays of the same ten requests    /    original and new applications, one layout each')
    publish('live-writes',f,dict(items=info,order=order))
def address():
    rows=records('address');order=labels(rows)
    a=[x['attention'] for x in rows]
    ix=[0,4]
    def score(m,k):
        return np.stack([q[m][k] for q in a])*100
    nets=[score(t,'net') for t in ['baseline','ideal','live']]
    change=nets[-1]-nets[0];pred=nets[1]-nets[0]
    assert np.max(abs(change[:,8:]))<1e-5
    shifts=change[:,ix].mean(1)
    expected=pred[:,ix].mean(1)
    terminal=np.array([t['progress'] for t in rows])
    fit=np.array([x['angle'] for x in a])
    errors=[x['edited']['changed_error'] for x in a]
    print('absolute pp',np.round(nets[0][:,ix].mean(1),3),'intended',np.round(expected,3),'actual',np.round(shifts,3))
    print('max error',max(errors),'mean key angle',fit.mean(),'direction',float((expected*shifts>0).mean()),'gaps',gaps(rows))
    print('attention movement vs ideal',[round(x['attention_direction'],2) for x in a])
    f,axes=plt.subplots(2,2,figsize=(15,8.5),layout='constrained')
    p=axes[0,0]
    for j,t in enumerate(nets):
        p.bar(np.arange(10)+(j-1)*.245,t[:,ix].mean(1),width=.24,color=[COL[0],COL[1],COL[2]][j],label=['Original','Ideal','Encoded live'][j])
    p.legend(ncols=3,fontsize=8);p.set(title='B23 / 0,4    ·    target minus mean foil',ylabel='Attention mass   ·   pp')
    m=change[:,:8].T;z=abs(m).max();p=axes[0,1];p.imshow(m,cmap='BrBG',vmin=-z,vmax=z,aspect='auto')
    for i,j in np.ndindex(m.shape):
        p.text(j,i,f'{m[i,j]:+.2f}',color='white' if abs(m[i,j])>z*.5 else '#0c1521',ha='center',va='center',fontsize=8)
    p.set(title='Mass shift by query head   ·   pp',ylabel='Head   ·   8–15 unchanged',yticks=range(8))
    p=axes[1,0]
    p.bar(np.arange(10)-.17,expected,width=.31,color=COL[1],label='Ideal without code rounding')
    p.bar(np.arange(10)+.17,shifts,width=.31,color=COL[2],label='Live keys')
    p.set(title='Mass change in the two selected heads',ylabel='Percentage points');p.legend(fontsize=8)
    p=axes[1,1];p.bar(range(10),terminal,color=COL[4]);p.set(title='Real downstream change',ylabel='Change in done − click logits')
    for i,p in enumerate(axes.flat):
        p.set(xticks=range(10),xticklabels=order if i>=2 else [])
        p.tick_params(axis='x',labelsize=8,rotation=32)
        if i!=1:p.axhline(0,lw=.7,color='white')
    f.suptitle('B23 key edit   ·   one layout per app, identical query, value and second key group')
    publish('live-address',f,dict(source=sha((PROG/'obs-address.json').read_bytes()),order=order,mass=change.tolist(),predicted=pred.tolist(),terminal=terminal.tolist(),key_cosine=fit.tolist(),errors=errors,gaps=gaps(rows)))
if __name__=='__main__':
    for n in sys.argv[1:]:globals()[n]()
