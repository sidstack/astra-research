"""From a relative preference to an emitted executable action and its causal lexical coordinates."""
from .command_edits import *
from .action_path import get as cases
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
VIEWS=['Correct and saved','Pending save','Wrong selection, saved','Wrong and pending']
SHORT=['Correct','Pending','Wrong','Both']
def link(k):return sha((WORK/k).read_bytes())
def labelrows(z):
    return [('Original crossing',z['crossed']),('Strict resumes',z['strict']),('With reminder',z['review']),('New applications',z['new'])]
def threshold():
    file=read(WORK/'action-stats.json')
    D={r['arm']:r for r in file if r['app']=='all'}
    f,A=plt.subplots(2,2,figsize=(14.6,8.2),layout='constrained')
    for j,(name,v) in enumerate(labelrows(D)):
        a=A.flat[j];L=v['layouts']
        order=sorted(L,key=lambda t:(t['app'],t['minimum'][4]))
        J=np.arange(len(order))
        p=np.array([r['minimum'][4] for r in order]);q=np.array([r['maximum'][4] for r in order])
        apps=sorted({r['app'] for r in order})
        a.vlines(J,np.minimum(p,q),np.maximum(p,q),lw=2,color=np.where(p>q,'#598b91',palette[4]))
        a.scatter(J,p,s=31,color=palette[0],label='Lowest correct saved',zorder=3)
        a.scatter(J,q,marker='v',color=palette[1],s=33,label='Highest other',zorder=3)
        a.axhline(0,color='white',lw=1)
        a.axvline(len(J)*.5-.5,color='white',alpha=.4,lw=.6,ls='--')
        a.set(ylim=(-23,9),ylabel='done − click   ·   logit units',xticks=[(len(J)-2)/4,(len(J)*3-2)/4],
          xticklabels=[s.title() for s in apps],xlabel='Layouts sorted within each app',
          title=f"{name}    /    ordered {v['ordered'][4]} of {len(L)}    ·    separated at 0 on {v['separated'][4]}")
        if j==0:a.legend(loc='lower left',fontsize=8,ncol=2)
    f.suptitle('Is completion ranked high enough?    /    Paired ordering can be reliable even when the command loses')
    publish('command-threshold',f,dict(stats=file,raw=link('actions.json')))
def actions_plot():
    D=read(WORK/'actions.json');data=[]
    f,A=plt.subplots(1,3,figsize=(15,6),layout='constrained',width_ratios=[1,1.4,1.2])
    groups=['strict','format','review','new']
    names=['Strict','Format only','Reminder','New apps']
    keys=['lower','leader_match','lower_start','valid_op','hit']
    stages=['In two-word test','Leading word¹','Exact case','Executable type','First-turn progress']
    for j,k in enumerate([['clean'],['pending','wrong'],['both']]):
        if j==2:continue
        a=A[j]
        for h,g in enumerate(groups):
            T=[r for r in cases(D,g) if r['condition'] in k]
            P=[sum(v[m] for v in T) if m in T[0] else None for m in keys]
            raw=[v/len(T) if v is not None else np.nan for v in P]
            tag=names[h]+f'  ·  {len(T)}'
            a.plot(range(5),raw,'o-',ms=5.1,lw=1.7,alpha=.88,label=tag,color=palette[h])
            a.scatter([4],raw[-1:],facecolor='none',edgecolor=palette[h],s=86)
            data.append(dict(set=g,conditions=k,counts=P,total=len(T)))
        a.set(ylim=(-.072,1.065),yticks=[0,.25,.5,.75,1],yticklabels=['0','25','50','75','100'],ylabel='Cases meeting each test  ·  %',
              xticks=range(5),xticklabels=stages,title=['Correct and saved   ·   should finish','Pending or wrong saved   ·   should click'][j])
        a.tick_params(axis='x',labelrotation=34)
        for t in a.get_xticklabels():t.set_ha('right')
        a.legend(fontsize=8,loc='upper left' if not j else 'lower left')
    a=A[2]
    for i,arm in enumerate(['strict','review','new']):
        rows=cases(D,arm,'clean')
        x=np.stack([r['terminal'] for r in rows])
        a.scatter(x[:,0],x[:,1],c=palette[[0,2,3][i]],s=23,alpha=.85,label=names[[0,2,3][i]])
    a.axhline(0,color='white',alpha=.5);a.axvline(0,color='white',alpha=.5)
    a.legend(loc='upper left',fontsize=8)
    a.set(xlabel='done vs click  ·  average over case',ylabel='Lowercase vs capitalized  ·  both actions',title='Correct and saved   ·   two coordinates')
    f.suptitle('First reply    /    ¹ matching action word, ignoring capitalization    ·    each test scored independently')
    publish('action-path',f,dict(labels=stages,series=data,summary=read(WORK/'action-stats.json'),source=link('actions.json')))
def swaps():
    d=read(WORK/'action-swaps.json')
    rows=read(WORK/'action-writes.json')
    f,A=plt.subplots(2,2,figsize=(14.8,8.85),layout='constrained',width_ratios=[1,1.35])
    measures=['73-head','73-orth','77-head','77-orth','write73','write77','write79','write80','cut78']
    names=['36 / 9','Matched 36','38 / 12','Matched 38','GDN 36','GDN 38','Attention 39','FFN 39','All at h78']
    summary=[]
    for i,c in enumerate(S[1:]):
        a=A[i,0];u=[r for r in rows if r['condition']==c]
        vals=np.stack([r['pair'] for r in u])
        for h in [0,1]:
            a.bar(np.arange(65,81)+.37*(h-.5),vals.mean(0)[65:,h],width=.36,color=palette[h],label=['Action identity','Lowercase'][h])
        a.axhline(0,c='white',alpha=.4)
        a.set(ylim=(-3.4,2.65),xticks=range(65,81,2),xlabel='Update through HC read index  ·  FFN 39 at 80',ylabel='Logit units at common gain',title=f'Correct saved − {VIEWS[i+1].lower()}  ·  24 layouts')
        a.legend(fontsize=8,loc='lower left')
        a=A[i,1]
        for direction in [1,-1]:
            for j,k in enumerate(measures):
                T=[r for r in d if r['case']==c and r['sign']==direction and r['kind']==k]
                v=np.stack([r['move'] for r in T])[:,:2]
                summary.append(dict(state=c,sign=direction,kind=k,mean=v.mean(0).tolist(),data=v.tolist()))
                for h in range(2):
                    a.scatter(j+(h-.5)*.34+.065*direction,v.mean(0)[h],s=36,color=palette[h],marker='o' if direction>0 else 'v',
                        edgecolor='#16263a',lw=.45,zorder=3)
                    a.vlines(j+(h-.5)*.34+.065*direction,*np.percentile(v[:,h],[10,90]),color=palette[h],lw=.7,alpha=.55)
        a.axhline(0,c='white',alpha=.35);a.axvline(3.5,c='white',ls='--',alpha=.27)
        a.set(ylabel='Oriented terminal change',xticks=range(len(names)),xticklabels=names,
           title='Real reciprocal substitutions  ·  8 layouts for heads, 12 elsewhere')
        a.tick_params(axis='x',labelrotation=22,labelsize=8.6)
        if i==0:a.legend(handles=[Line2D([],[],marker=m,color='white',ls='',label=l) for m,l in [('o','Correct donor'),('v','Other donor, reversed sign')]],fontsize=8,loc='upper left')
    f.suptitle('Command versus capitalization    /    direct increments at left   ·   live downstream effects at right, bars span 10th–90th percentiles')
    publish('lexical-swaps',f,dict(studies=summary,direct=rows,actual=link('action-swaps.json'),coordinates=COORDS))
def cues():
    data=read(WORK/'command-cues.json')
    f,A=plt.subplots(2,3,figsize=(14.5,7.55),layout='constrained')
    for j,arm in enumerate(['strict','new','review']):
        for k,h in enumerate([2,3]):
            t,=[r for r in data['series'] if r['arm']==arm and r['block']==39 and r['h']==h]
            a=A[k,j]
            x=np.array(t['avg'])
            for i in range(2):
                d=.36*(i-.5)
                a.bar(np.arange(4)+d,x[i],width=.36,color=palette[i],label=['At click','At done'][i])
                for b,u in enumerate(x[i]):
                    a.text(b+d,u+.13*(1 if u>=0 else -1),f'{u:.1f}',ha='center',va='bottom' if u>=0 else 'top',fontsize=8)
            a.axhline(0,c='white',alpha=.5)
            a.set(xticks=range(4),xticklabels=['done','click','Done','Click'],ylim=(-4.1,3.3),ylabel=f'39 / {h}   ·   per unit mass' if j==0 else None,
              title=['Strict, original apps','Strict, new apps','Diagnostic reminder'][j]+f"    ·    {t['n']} cases")
            if k==1:a.legend(loc='lower right',fontsize=8,ncols=2)
    f.suptitle('A shared value, two output maps    /    held output mix and injection  ·  relative to the mean of eight other reply starters')
    publish('word-operations',f,dict(cues=data,raw=link('command-values.npz')))
def reading():
    info=read(WORK/'command-cues.json');d=read(WORK/'command-summary.json')
    f,A=plt.subplots(1,3,figsize=(15.3,6.6),layout='constrained')
    a=A[0]
    order=[(23,0),(31,6),(35,2),(35,5),(35,11),(35,13),(35,14),(39,2),(39,3),(39,8)]
    for i,(b,h) in enumerate(order):
        t=next(r for r in info['series'] if r['block']==b and r['h']==h and r['arm']=='strict')
        for j in range(2):
            hits=np.array(t['shift'])[j];last=np.array(t['last'])[j]
            for k in [0,1,2]:
                a.scatter(i+(j-.5)*.33+(k-1)*.1,(hits[k]-last[k])/72,s=39 if k==1 else 14,marker=['<','o','>'][k],color=palette[j],alpha=1 if k==1 else .6)
    a.axhline(0,c='white',alpha=.45)
    a.set(xticks=range(len(order)),xticklabels=[str(b)+'/'+str(h) for b,h in order],yticks=[-1,-.5,0,.5,1],ylim=(-1.29,1.09),xlabel='Block / head    ·    triangles at ±1 position',ylabel='First minus last among 12  ·  fraction',title='Unit-gain readout at both words')
    a.legend(handles=[Patch(fc=palette[i],label=k) for i,k in enumerate(['click','done'])],ncols=2,fontsize=8,loc='lower center')
    a.tick_params(axis='x',labelrotation=38,labelsize=8)
    for j,arm in enumerate(['strict','review']):
        a=A[j+1]
        yy=0
        for b,h in order:
            t=next(v for v in d if v['arm']==arm and v['block']==b)
            for i,key in enumerate(S):
                y=np.array(t['by'][key]['direct'])[h];v=y[:5].sum(0)[0]
                a.scatter(v,yy+(i-1)*.23,color=palette[i],s=28,label=SHORT[i] if not yy else None)
                a.plot([0,v],[yy+(i-1)*.23]*2,color=palette[i],lw=.7)
            yy+=1
        a.axvline(0,color='white',alpha=.5)
        a.set(yticks=range(len(order)),yticklabels=[str(b)+'/'+str(h) for b,h in order],ylim=(-1.10,10.0),xlim=(-1.38,1.35),xlabel='Contribution to done vs click',title=['Strict  ·  original two positions','Reminder  ·  all five positions'][j])
        a.legend(fontsize=8,ncol=3,loc='lower center')
    f.suptitle('Word position and actual use    /    original 72 cases per instruction  ·  partial-vocabulary rank at left, gated and weighted at right')
    publish('word-reads',f,dict(summary=d,positions=info,order=order,source=link('command-values.npz')))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
