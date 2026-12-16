"""Counterfactual propagation from measured full-attention checkpoint differences."""
from .readtrace import *
from tools.studio import publish,plt
from .screen import pair
def attribution():
    f,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    evidence={}; colors=['#78d4bb','#f5b669']
    for j,(ds,s) in enumerate([('compass','c'),('bridge1','b')]):
        data=manifest(ds)[2]
        rows=[]
        for i,t in enumerate(data):
            a,x,u=load('flow-'+s,i);b,y,v=load('baseflow-'+s,i)
            assert np.array_equal(u[6,-1],v[6,-1])
            assert all(np.array_equal(u[k,-1],v[k,-1]) for k in [2,3,4,5])
            assert a['ref']==b['ref']==[ds,t['sha']]
            for ref,tag,h in [(a,'stock',x),(b,'refbase',y)]:
                r=read(WORK/'runs'/(tag+'-'+ds)/(t['sha']+'.json'))
                assert all(r[k]==ref[k] for k in ['request','pred','finish','answer'])
                assert h.shape==(81,2048) and int((h[-1]@head().T).argmax())==ref['pred']
            delta=y-x
            scale=np.linalg.norm(delta,axis=-1)/np.linalg.norm(x,axis=-1)
            diagonal=(delta@head().T)
            row=dict(i=i,group=t['group'],family=t['family'],sha=t['sha'],stock=a['pred'],base=b['pred'],correct=t['answer'],
                 scale=scale.tolist(),contrast=(diagonal[:,t['answer']]-diagonal.mean(-1)).tolist(),
                 first=int(np.nonzero(scale>0)[0][0]))
            assert row['first']==7
            rows.append(row)
        report=pair(ds,'stock','refbase')
        timings=[k for k in report['family']]
        evidence[ds]=dict(rows=rows,pair=report)
        x=np.arange(81)/2
        a=axes[0,0];b=axes[0,1];y=np.array([r['scale'] for r in rows])
        for ax in [a,b]:
            if not j:
                for pos in range(3,40,4):ax.axvline(pos+.5,ls=':',color='#6291a4',lw=.8)
        a.plot(x,np.median(y,axis=0),lw=2,color=colors[j],label=ds)
        a.fill_between(x,*np.percentile(y,[25,75],axis=0),color=colors[j],alpha=.12)
        z=np.array([r['contrast'] for r in rows])
        b.plot(x,np.sqrt(np.mean(z**2,axis=0)),lw=2,color=colors[j],label=ds)
        a.set(title='Base and Pi   ·   last-row distance divided by Pi norm',xlabel='Block   ·   dotted lines after full attention',ylabel='Median and interquartile range')
        b.set(title='Change in target score relative to four-choice mean',xlabel='Block   ·   intermediate values are proxies',ylabel='RMS logit difference')
        a.legend();b.legend()
        ax=axes[1,j];yy=np.arange(len(timings))
        ax.barh(yy,[report['family'][k]['fixed'] for k in timings],label='Base correct only',color='#66cdbc')
        ax.barh(yy,[-report['family'][k]['lost'] for k in timings],label='Pi correct only',color='#f49f7d')
        ax.axvline(0,color='w',alpha=.45,lw=1);ax.set(yticks=yy,yticklabels=timings,xlim=(-5,5),title=ds+f"    ·    {report['switch']} switches, net {report['net']:+d} for base",xlabel='Number of changed outcomes')
        ax.legend(ncols=2,fontsize=8,loc='upper right');ax.set_ylim(-.6,len(timings)+.65)
    print('Number aligned',sum(len(e['rows']) for e in evidence.values()))
    publish('checkpoint-flow',f,evidence)
if __name__=='__main__':attribution()
