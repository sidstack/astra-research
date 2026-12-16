"""Action readout lens and transfer between the development app layouts."""
from .state_effect import *
def transfer(arr,apps):
    # Each query uses the other application's mean signed difference.
    splits=np.array([a=='shelf' for a in apps])
    assert len(splits)==24 and splits.sum()==12
    def avg(mask):return arr[mask].mean(0)
    a,b=avg(splits),avg(~splits)
    norm=lambda x:np.sqrt((x*x).sum(-1))
    cos=(a*b).sum(-1)/np.maximum(norm(a)*norm(b),1.e-25)
    score=(arr*np.where(splits[:,None,None],b[None],a[None])).sum(-1)
    return dict(sign=(np.mean((score>0)+.5*(score==0),axis=0)).tolist(),cos=cos.tolist(),margin=score.tolist(),rms=np.sqrt((arr**2).mean((0,2))).tolist())
def readout():
    words,H=actions();m={}
    f,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    keyed={r['case']:r['app'] for r in read(WORK/'repair/resume-strict/summary.json')}
    apps=[keyed[i] for i in range(24)]
    for j,folder in enumerate(['deskprobe','deskreview']):
        X=[];notes=[]
        for i in range(24):
            cells=[]
            for c in S:
                a,x,d,y=first(folder,f'{i}-{c}')
                cells.append(x)
                logits=x[-1]@H.T
                best=words[int(logits.argmax())]
                assert a['answer'].startswith(best)
                notes.append(dict(i=i,c=c,app=apps[i],logits=logits.tolist(),finish=a['finish'],leader=best,exact_done=a['answer']=='done' and a['finish']=='stop',request=a['request']))
            X.append(cells)
        X=np.array(X);lens=X@contrast()
        diff=lens[:,0:1,-1]-lens[:,1:,-1]
        desc=['Unmodified instruction','Review reminder   ·   diagnostic'][j]
        print(desc,'rank',(diff>0).sum(0),'mean',lens[:,:,-1].mean(0),'pos',(lens[:,:,-1]>0).sum(0))
        cmp=[transfer(X[:,0]-X[:,k],apps) for k in [1,2]]
        m[folder]=dict(verbatim=notes,words=words,lens=lens.tolist(),apps=apps,read=cmp,clean_higher=(diff>0).sum(0).tolist())
        ax=axes[0,j]
        for i,r in enumerate(lens[:,:,-1]):
            ax.plot(range(3),r,color='#7496af',lw=.7,alpha=.6)
        ax.scatter(np.tile(np.arange(3),24),lens[:,:,-1].ravel(),c=['#79dfc7','#ffb866','#ca98ee']*24,s=17,zorder=3)
        ax.axhline(0,ls='--',color='white',alpha=.8);ax.set(xticks=[0,1,2],xticklabels=['Correct saved','Pending save','Wrong saved'],ylabel='logit(done) − logit(click)',title=desc,ylim=(-24,10))
        ax=axes[1,j]
        for c,k,color in [('Save status',0,'#ffb866'),('Selection correctness',1,'#ca98ee')]:
            ax.plot(np.arange(81)/2,cmp[k]['sign'],lw=1.9,label=c,color=color)
        ax.axhline(.5,ls=':',color='white',alpha=.7)
        ax.set(title='Can the other app’s hidden difference order this pair?',xlabel='Block   ·   last prompt row',ylabel='Fraction ordered   ·   ties ½',ylim=(0,1.06))
        ax.legend(loc='lower right',fontsize=9)
    publish('state-readout',f,m)
if __name__=='__main__':readout()
