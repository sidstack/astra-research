from .query import *
def run():
    rows=[]
    for folder,ds in [('att-compass','compass'),('att-bridge1','bridge1')]:
        for i in subset(ds):
            u=decode_att(folder,i);r=u['r'];a=u['maps'][:,:,r];c=u['rc']-u['rc'].min(1,keepdims=True)
            x=(c[1]+.5)*32;y=(c[0]+.5)*32
            ans=manifest(ds)[2][int(i)]
            fam=ans['family']
            roi=None
            if fam=='tracking':roi=(x<167,x>=800)
            if fam=='occlusion1':roi=(x<370,x>=590)
            if fam in ('perception','spatial','rotate1','texture1'):roi=(y<260,y>=300)
            if fam=='audit1' or fam=='verification':roi=(x<470,x>=490)
            if fam=='abstraction' or fam=='relation1':roi=(x<440,x>=540)
            if fam=='simulation' or fam=='route1':roi=(y<125,y>=125)
            m=a.sum(-1);q=a/np.maximum(m[:,:,None],1e-20)
            ent=-(q*np.log(np.maximum(q,1.e-20))).sum(-1)
            rows.append(dict(ds=ds,i=i,family=fam,err=u['error'].tolist(),cos=u['cos'].tolist(),raw_err=u['pre'].tolist(),
                mass=m.tolist(),entropy=ent.tolist(),pairs=None if roi is None else np.stack([a[:,:,p].sum(-1) for p in roi]).tolist()))
    def stack(k):return np.array([r[k] for r in rows])
    err=stack('err');mass=stack('mass');ent=stack('entropy');cos=stack('cos')
    labels=np.arange(3,40,4)
    f,axes=plt.subplots(2,2,figsize=(13,7),layout='constrained')
    for ax,data,title in zip(axes[0],[mass.mean(0),ent.mean(0)],['Mean mass on image','Spatial entropy given image   ·   nats']):
        pic=ax.imshow(data,aspect='auto',vmin=0);ax.set(yticks=range(10),yticklabels=labels,ylabel='Block',xlabel='Query head',title=title);f.colorbar(pic,ax=ax)
    stats={}
    for ax,fams,title in [(axes[1,0],['tracking','occlusion1'],'First and last frame'),(axes[1,1],['perception','spatial','rotate1','texture1'],'Reference and choices')]:
        pick=[r['pairs'] for r in rows if r['family'] in fams]
        means=np.mean(pick,axis=(0,3))
        stats[title]=means.tolist()
        ax.plot(labels,means[0],'o-',label='Start' if ax==axes[1,0] else 'Reference')
        ax.plot(labels,means[1],'o-',label='Finish' if ax==axes[1,0] else 'Choices')
        ax.set(xticks=labels,xlabel='Full attention block',ylabel='Total attention mass',title=f'{title}   ·   n={len(pick)}');ax.legend()
    print('N',len(rows),'median/p99/max error',np.percentile(err,[50,99,100]),'min cosine',cos.min(),'mass',mass.mean((0,2)))
    print({k:np.round(v,3).tolist() for k,v in stats.items()})
    publish('attention-summary',f,dict(rows=rows,stats=stats,median=float(np.median(err)),max=float(err.max()),min_cos=float(cos.min())))
if __name__=='__main__':run()
