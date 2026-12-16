"""Visual checks on downstream signed accounting at measured intervention sites."""
from .downstream import *
from .opponents import group
from .transfer_angle import LABELS
from .digit_channel import TRIALS,EXTRA
from .query_account import r2
def early():
    D=read(WORK/'last-read.json')
    f,ax=plt.subplots(2,2,figsize=(15,9.0),layout='constrained')
    summaries=[]
    for j,c in enumerate(S[1:]):
        rr=[r for r in D if r['error']==c];n=len(rr)
        assert n==12
        heads=np.stack([r['per_head'] for r in rr])
        total=np.stack([r['total'] for r in rr])
        term=np.stack([r['moves'] for r in rr])
        p=ax[0,j]
        for k in [0,1]:
            x=np.arange(16)+.34*(k-.5);y=heads[:,k]
            p.bar(x,y.mean(0),width=.32,color=palette[k],label=['Earlier positions','Last position'][k])
            p.scatter(np.tile(x,n),y.ravel(),s=4,color='white',alpha=.39)
        p.axhline(0,lw=.5,color='white')
        p.set(xticks=range(16),xlabel='Head at block 39',ylabel='Signed direct write   ·   logits',
              title=['Saved versus pending','Match versus mismatch'][j]+f'    /    mean full movement {term[:,:2].sum(1).mean():.2f}')
        p.legend(fontsize=8,ncols=2)
        p=ax[1,j]
        values=[]
        for i,site in enumerate([8,3]):
            def extract(r):
                B=[np.array(t['tail'])[site] for t in r['paths']]
                S=[np.array(t['per_head'])[site] for t in r['paths']]
                val=[S[0][1],S[0][2]-B[0][2,4:6].sum(),B[0][2,4],B[0][2,5],S[1][0],S[1][1],S[1][2],S[1][4]]
                return val+[r['per_head'][0][site]+r['per_head'][1][site]-sum(val)]
            y=np.stack([extract(t) for t in rr])
            values.append(y.tolist())
            x=np.arange(y.shape[1])+.37*(i-.5)
            p.bar(x,y.mean(0),width=.35,label=f'B39/{site}',color=palette[i+2])
            p.scatter(np.tile(x,len(y)),y.ravel(),color='white',alpha=.37,s=6)
        p.axvline(3.5,lw=.65,ls=':',color='white');p.axhline(0,lw=.5,color='white')
        p.set(xticks=range(9),xticklabels=['Earlier K','Other V','Assistant V','Newline 2 V','Last Q','Last K','Last V','Sigmoid','Other'],
               ylabel='Contribution   ·   logits',title='Matched bank and query changes    /    both switch orders')
        p.tick_params(axis='x',rotation=26,labelsize=8)
        p.legend(fontsize=8,ncols=2)
        summaries.append(dict(condition=c,heads=heads.mean(0).tolist(),total=total.mean(0).tolist(),
                    end=term.mean(0).tolist(),components=values))
    f.suptitle('Where the last attention block gets its signal    /    reciprocal h78 swaps on 12 layouts')
    publish('sender-receiver',f,dict(data=D,summary=summaries,positions=SUFFIX,heads=[8,3]))
def late():
    D=read(WORK/'secondary-response.json')
    f,ax=plt.subplots(2,2,figsize=(15.9,9.7),layout='constrained')
    stats=[]
    for j,c in enumerate(S[1:]):
        rows=[splitcases(D,kind,c) for kind in ORDERS]
        p=ax[0,j]
        avg=np.array([[r['observed'].mean(),r['writes'][:,:7].sum(1).mean(),r['heads'][:,3].mean(),r['heads'][:,8].mean(),
                       r['writes'][:,7].mean(),r['writes'][:,8].mean(),r['mix'].mean()] for r in rows])
        data=avg[:,[0,1,4,5,6]]
        x=np.arange(len(rows));upper=np.zeros_like(x,float);lower=upper.copy()
        for k in range(1,5):
            v=data[:,k]
            pos=v>0
            p.bar(x,v,.60,bottom=np.where(pos,upper,lower),label=['Through h78','B39 attention','B39 FFN','Final mix + error'][k-1],color=palette[k-1])
            upper+=v*pos;lower+=v*(~pos)
        assert np.allclose(upper+lower,data[:,0])
        p.scatter(x,data[:,0],c='white',s=27,label='End',marker='D',zorder=5)
        p.axvline(5.5,color='white',ls=':',lw=.8)
        p.set(title=['Correct saved versus pending','Correct saved versus wrong saved'][j],
              xticks=x,xticklabels=ORDERS,ylabel='Mean movement toward donor  ·  logits')
        p.set_ylim(p.get_ylim()[0],p.get_ylim()[1]*1.27)
        p.tick_params(axis='x',rotation=48,labelsize=8)
        p.legend(fontsize=7,ncols=3,loc='upper right')
        p=ax[1,j]
        z=[]
        for k,site in enumerate(('73','77')):
            a,b=[splitcases(D,m+site,c) for m in ['head','orth']]
            y=a['heads']-b['heads'];z.append(y.tolist())
            x=np.arange(16)+.37*(k-.5)
            p.bar(x,y.mean(0),width=.35,color=palette[k],label=['B36/9','B38/12'][k])
            p.scatter(np.tile(x,len(y)),y.ravel(),color='white',alpha=.44,s=6)
        p.axhline(0,color='white',lw=.5)
        p.set(xticks=range(16),xlabel='Receiving head in B39',ylabel='Direct change   ·   logits',title='Real state swap minus matched random   /   eight layout means')
        p.legend(fontsize=8,ncols=2)
        stats.append(dict(condition=c,aggregate=avg.tolist(),secondary=z))
    f.suptitle('Earlier interventions and the final action preference    /    first six columns use 12 layouts, rest use eight others')
    publish('downstream-heads',f,dict(summary=stats,records=D,order=ORDERS,fields=['full','h78','head3','head8','B39','FFN39','remaining']))
def paired():
    t=read(WORK/'opposition.json');p=read(WORK/'position-permutations.json')
    f,ax=plt.subplots(2,2,figsize=(16,9),layout='constrained')
    block=t[2];assert block['block']==35
    for i,key in enumerate(['ideal','words']):
        r=block[key];y=np.array(r['cos'])[:8,:8]
        a=ax[0,i];pic=a.imshow(y,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
        for j,k in np.ndindex(y.shape):
            a.text(k,j,f'{y[j,k]:+.2f}',fontsize=8,color='white' if abs(y[j,k])>.53 else 'black',ha='center',va='center')
        f.colorbar(pic,ax=a,label='Cosine of centered maps')
        a.set(xticks=range(8),yticks=range(8),xlabel='Head in group 0',ylabel='Head in group 0',
              title=['Digits 0–3','Twelve action starts'][i]+f"   ·   first component {r['power'][0][0]*100:.1f}%")
    a=ax[1,0]
    u=group([z for z in p if z['task'] not in ('audit','verification')],35)
    x=np.arange(8);low=np.zeros(8)
    for j,label in enumerate(['Other prefix','Prefix digits','Labels','Control','Other image','Suffix']):
        v=u['mass'].mean(0)[:8,j]*100
        a.bar(x,v,.68,bottom=low,label=label,color=palette[j])
        low+=v
    a.set(xticks=x,title='Actual attention by head   /   96 four-label decisions',xlabel='Head',ylabel='Probability (%)',ylim=(0,126))
    a.legend(fontsize=8,ncols=3,loc='upper center')
    a=ax[1,1];x=np.arange(len(TRIALS+EXTRA))
    entries=[]
    for j,(k,h,label) in enumerate([('delta',5,'B35/5'),('control',5,'Matched area'),('delta',2,'B35/2')]):
        z=np.stack([group(p,35,n)[k][:,h].reshape(2,4).mean(1) for n in TRIALS+EXTRA])
        entries.append(z.tolist());a.bar(x+.26*(j-1),z.mean(1),width=.25,color=palette[j],label=label)
    a.axhline(0,color='white',lw=.6);a.axvline(7.5,color='white',ls=':',lw=.6)
    a.set(xticks=x,xticklabels=LABELS+['Three steps','Towers','Tracking','Verify','Pillars','Audit'],
          title='Cyclic label-value shift at fixed attention',ylabel='Change in target contrast')
    a.tick_params(axis='x',rotation=42,labelsize=8);a.legend(fontsize=8,ncols=3,loc='lower left')
    f.suptitle('Same values, opposite signed maps    /    B35    ·    geometric capacity and measured attention')
    publish('opposite-writes',f,dict(geometry=t,profile=u['mass'].mean(0).tolist(),layout=entries,
                                  tasks=TRIALS+EXTRA,permutations=sha((WORK/'position-permutations.json').read_bytes())))
def queries():
    path=WORK/'query-account.json'
    data=read(path)
    s=read(WORK/'query-account-summary.json')
    fig,ax=plt.subplots(2,2,figsize=(15.5,9.3),layout='constrained')
    labels=['B31  /  group 0','B31  /  group 1','B35  /  group 0','B39  /  group 0']
    D=[]
    for i,q in enumerate(ax.flat):
        r=s[2*i]
        samples=[t for t in data if t['source'].startswith(r['stage']) and t['block']==r['block'] and t['gain']!=100]
        vals=[]
        for j,g in enumerate([75,125]):
            w=[t for t in samples if t['gain']==g]
            assert len(w)==56
            y,u,h=[np.stack([t[k] for t in w]) for k in ['move','static','head']]
            major=[6,6,5,0][i]
            z=r2(y,u);zh=r2(y,h[:,major])
            vals.append(dict(panel=labels[i],gain=g,contribution=z,largest=major,head=zh))
            q.scatter(u.ravel(),y.ravel(),color=palette[j],s=9,alpha=.5,label=f"×{.01*g:.2f}    ·    cosine {z['cosine']:.2f}")
        for line in [q.axhline(0,color='#aec2cc',lw=.6),q.axvline(0,color='#aec2cc',lw=.6)]:line.set_zorder(-1)
        m=max(abs(k) for k in [*q.get_xlim(),*q.get_ylim()])
        q.plot([-m,m],[-m,m],ls=':',c='white',label='Identity')
        q.set(xlabel='Reconstructed direct change    ·    logit',ylabel='Measured final change    ·    logit',xlim=(-m,m),ylim=(-m,m),
             title=labels[i]+f"     ·     head {major} alone at {vals[0]['head']['cosine']:.2f} / {vals[1]['head']['cosine']:.2f}")
        q.legend(ncols=3,fontsize=7,loc='upper left')
        D.extend(vals)
    fig.suptitle('Re-executed last-query interventions    /    four centered digits per image, 56 images per panel')
    publish('query-account',fig,dict(table=D,summaries=s,source=sha(path.read_bytes())))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
