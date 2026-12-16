"""Controlled examples with the changed evidence and downstream score path alongside it."""
from .board_writes import *
def pixel_control():
    out=[]
    for ds in ('bridge0','bridge1','compass','repeat'):
        for q in layout(ds):
            for t in q[:3]:
                A=img(ds,t);Z=coords(t['f'])
                y=np.stack([A[v-25:v+25,u-25:u+25].ravel() for u,v in Z.reshape(-1,2)]).reshape(*Z.shape[:-1],-1).astype('f8')
                j=t['label'];col=t['column']
                r=oddity(y,j,col)
                v=ranks(pairscore(A,Z),j,col)
                out.append(dict(ds=ds,case=t['key'],row=j,col=col,both=v,one=r))
    return out
def compare():
    R=read(WORK/'comparison-boards.json');Q=read(WORK/'board-contributions.json')
    scores=read(WORK/'board-answers.json');art=pixel_control()
    f,ax=plt.subplots(2,3,figsize=(17.5,8.4),layout='constrained')
    values=[]
    for j,ds in enumerate(['compass','bridge1']):
        rec=[r for r in R if r['ds']==ds];data=[r for r in Q if r['ds']==ds]
        r=rec[0];scene=layout(ds)[0][0]
        assert scene['key']==r['case']
        p=ax[j,0]
        im=img(ds,scene);p.imshow(im)
        x,y=r['cx'],r['cy']
        p.add_patch(plt.Rectangle((x-21,y-21),42,42,fill=False,edgecolor='#f6425f',lw=2.2))
        p.set(xticks=[],yticks=[],title=TITLES[j]+f"    /    {r['pixels']} changed pixels")
        p=ax[j,1]
        h=np.array(r['fields'][0]['diagnostic'])
        a=p.imshow(np.log10(h+1.e-7),vmin=-6,vmax=-.5,cmap='magma',interpolation='nearest')
        p.set(title='Merger   ·   compared with intact screen',xticks=[],yticks=[])
        f.colorbar(a,ax=p,shrink=.7,label='log₁₀ fraction of energy')
        p=ax[j,2]
        n=len(data)
        vals=np.array([[t['pixel']['global_rank'][1],q['oddity'][0]['nearest']['global_rank'][1],
                t['fields'][0]['ref']['global_rank'][1],t['fields'][0]['hit'][1],
                int(t['pi']['winner']==t['row'])] for t,q in zip(rec,data)])
        x=np.arange(5);b=p.bar(x,vals.mean(0),color=palette[:5],width=.62)
        p.bar_label(b,labels=[f'{v:g} / {n}' for v in vals.sum(0)],fontsize=9,padding=3)
        p.set(xticks=x,xticklabels=['RGB\npair','Right\nonly','Both\nsides','Intact\nreference','Pi\nrow'],
              title='All changed screens   ·   success fraction',ylim=(0,1.17))
        values.append(dict(ds=ds,case=r['case'],scores=vals.tolist()))
    f.suptitle('Verification    /    the disk can stand out on its own    ·    example frames are row 0 of the first layout')
    publish('verification-boards',f,dict(scores=scores,summaries=values,raw=art,boards=R,
           legend=['pixel argmax','right merger nearest oddity','paired merger argmax','paired difference vs blank within one cell','raw correct row']))
def trajectory():
    R=read(WORK/'comparison-boards.json');Q=read(WORK/'board-contributions.json')
    P=read(WORK/'comparison-transport.json')
    f,ax=plt.subplots(2,3,figsize=(17,9.8),layout='constrained')
    for j,ds in enumerate(['compass','bridge1']):
        rec=[r for r in R if r['ds']==ds];data=[r for r in Q if r['ds']==ds]
        name=TITLES[j];p=ax[j,0]
        for ix,tag in enumerate(['pi','base']):
            z=np.array([t[tag]['row'] for t in rec])
            p.plot(z.mean(0),color=palette[ix],label=['Pi','Base'][ix],lw=2)
            p.fill_between(np.arange(81),z.min(0),z.max(0),color=palette[ix],alpha=.10)
        p.axhline(0,lw=.6,color='white')
        p.set(title=name+'   ·   change in row vs 3',xlabel='Read number h    ·    intermediate proxy',ylabel='Logit contrast')
        p.legend(fontsize=8)
        p=ax[j,1];v=np.stack([r['writes'] for r in data])
        starts=[0,55,63,64,70,71,72,73,76,77,79,80,81,82,83]
        labels=['≤54','55–62','63','64–69','70','71','72','73–75','76','77–78','79','80','Mix','Error']
        for k in [0,1]:
            d=np.stack([v[:,k,a:b].sum(1) for a,b in zip(starts,starts[1:])],1)
            x=np.arange(len(labels))+.37*(k-.5)
            p.bar(x,d.mean(0),width=.36,label=['Any change','Which row'][k],color=palette[k])
            p.scatter(np.tile(x,len(v)),d.ravel(),c='white',s=4,alpha=.43)
        p.set(xticks=range(len(labels)),xticklabels=labels,title='Direct writes to each comparison',ylabel='Logit contribution',xlabel='Block update at h')
        p.tick_params(axis='x',rotation=40,labelsize=8);p.legend(fontsize=8,ncols=2)
        p.axhline(0,color='white',lw=.6)
        p=ax[j,2]
        groups=sorted(set(t['group'] for t in P if t['ds']==ds))
        for k,g in enumerate(groups):
            v=[next(t for t in P if t['group']==g and t['site']==u) for u in TREAT]
            p.plot(np.arange(6),[t['aligned'] for t in v[:6]],c=palette[k],lw=1.5,marker='o',ms=3,label=f"{v[0]['from_row']} → {v[0]['to_row']}")
            p.plot(np.arange(6,len(v)),[t['aligned'] for t in v[6:]],c=palette[k],lw=1.5,marker='o',ms=3)
        p.axhline(0,color='white',lw=.5);p.axhline(1,color='white',lw=.6,ls=':')
        p.set(xticks=np.arange(len(TREAT)),xticklabels=TREAT,title='Actual swaps    ·    relative to donor scores',
            xlabel='Merger patch   /   final prompt row',ylabel='Projection on donor’s digit change')
        p.tick_params(axis='x',rotation=57,labelsize=8);p.legend(fontsize=8,ncols=2)
    f.suptitle('From difference to decision   /   every altered row versus its own intact board    ·    intervention pairs at right')
    publish('verification-path',f,dict(contributions=Q,patches=P,areas=REGION,sources=sha((WORK/'comparison-boards.json').read_bytes())))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
