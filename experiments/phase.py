"""A controlled observer at the native vision patch spacing and after the 2x2 merger."""
from .change_boards import *
from .maps import scene
OPTIONS=['Patch','Pooled','Aligned','Stored']
FIELDS_PHASE=['mean_cos','mean_dist','patch_cos','patch_dist']
def region_weights(shape,offset=0):
    y,x=shape;ww=960/x;hh=600/y
    yy,xx=np.indices((y,x));xx=xx*ww+offset;yy=yy*hh
    p=coords('verification').reshape(-1,2)
    a,b=p.T[:,:,None,None]
    area=np.maximum(0.,np.minimum(xx+ww,a+25)-np.maximum(xx,a-25))*np.maximum(0.,np.minimum(yy+hh,b+25)-np.maximum(yy,b-25))
    assert np.allclose(area.sum((1,2)),2500.)
    return (area/2500).reshape(2,3,7,y*x)
def cosine_field(a,b):
    return 1-np.sum(a*b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1.e-15)
def compare_patches(X,row,col,mode):
    if mode in ('Pooled','Aligned'):
        Y=np.roll(X,-1,axis=1) if mode=='Aligned' else X
        left=X.reshape(19,2,30,2,-1).mean((1,3))
        right=Y.reshape(19,2,30,2,-1).mean((1,3))
    else:left=right=X
    offset=16 if mode=='Aligned' else 0
    l=region_weights(left.shape[:2])[0]
    r=region_weights(right.shape[:2],offset)[1]
    A=l@left.reshape(-1,left.shape[2]);B=r@right.reshape(-1,right.shape[2])
    # Width unit is 16 px or 32 px. At a half shift use two equal interpolation neighbors.
    shift=(432-offset)*left.shape[1]/960
    lo=int(shift);hi=int(np.ceil(shift));frac=shift-lo
    candidate=(1-frac)*np.roll(right,-lo,axis=1)+frac*np.roll(right,-hi,axis=1)
    assert not np.any(l.reshape(3,7,*left.shape[:2])[...,-hi:])
    m=cosine_field(A,B)
    z=[m,np.sum((A-B)**2,-1),l@cosine_field(left,candidate).ravel(),l@np.sum((left-candidate)**2,-1).ravel()]
    out={}
    for k,v in zip(FIELDS_PHASE,z):
        d=ranks(v,row,col)
        distract=np.delete(v.ravel(),row*7+col)
        d.update(unaffected=float(np.mean(distract)),margin=float(v[row,col]-np.max(distract)))
        out[k]=d
    return out
def compute():
    data=[];pictures=[];old=read(WORK/'comparison-boards.json')
    for i in (15,43):
        raw,vit,mix,corr,a=scene('maps-c',i)
        t=panels()['compass'][i]
        assert a['ref']==['compass',t['key']] and t['f']=='verification' and t['label'] in (0,2)
        assert min(corr)>.96
        p=raw.reshape(38,16,60,16,3).transpose(0,2,1,3,4).reshape(38,60,-1)
        for stage,x in [('RGB',p)]+[(f'V{h//2}',x) for h,x in sorted(vit.items())]+[('Merged' if h<0 else f'h{h}',x) for h,x in sorted(mix.items())]:
            d=dict(src='capture',key=t['key'],label=t['label'],stage=stage,case=i,column=t['column'])
            for opt in (OPTIONS[:3] if x.shape[0]==38 else OPTIONS[3:]):
                values=compare_patches(x.astype('f8'),t['label'],t['column'],opt)
                if stage=='Merged':
                    ref=next(r for r in old if r['case']==t['key'])['fields'][0]['ref']
                    assert np.allclose(ref['score'],values['mean_cos']['score'])
                data.append(dict(**d,mode=opt,**values))
    for ds in ('compass','repeat'):
        for q in layout(ds):
            for t in q[:3]:
                A=img(ds,t)
                raw=np.array(Image.fromarray(A).resize((960,608),Image.Resampling.BICUBIC)).astype('f8')/127.5-1
                z=raw.reshape(38,16,60,16,3).transpose(0,2,1,3,4).reshape(38,60,-1)
                for opt in OPTIONS[:3]:
                    values=compare_patches(z,t['label'],t['column'],opt)
                    pictures.append(dict(src=ds,key=t['key'],label=t['label'],mode=opt,**values))
    (WORK/'phase-control.json').write_text(json.dumps(dict(hidden=data,pixel=pictures)))
def report():
    t=read(WORK/'phase-control.json')
    v=t['hidden']
    for k in FIELDS_PHASE:
        print(k,'pixels top /24',[(mode,round(sum(r[k]['global_rank'][1] for r in t['pixel'] if r['mode']==mode),2)) for mode in OPTIONS[:3]])
        for mode in OPTIONS:
            print(mode,[[round(v1[k]['global_rank'][0],1) for v1 in v if v1['mode']==mode and v1['case']==j] for j in [15,43]])
    for i in [15,43]:
        z=[r for r in v if r['case']==i and r['stage'] in ['V27','Merged']]
        print(i,[(r['mode'],round(r['mean_cos']['unaffected'],4),round(r['mean_cos']['value'],4)) for r in z])
def draw():
    t=read(WORK/'phase-control.json')
    f,ax=plt.subplots(2,2,figsize=(15.4,8),layout='constrained')
    idx=[15,43];labels=['RGB','V0','V3','V7','V13','V20','V25','V27','M','h0','h8','h24','h40','h56','h72','h79']
    for j,k in enumerate(['mean_cos','patch_dist']):
        a=ax[0,j]
        for l,mode in enumerate(OPTIONS):
            rows=[r for r in t['hidden'] if r['mode']==mode]
            y=np.array([[r[k]['global_rank'][0] for r in rows if r['case']==i] for i in idx])
            X=np.arange(8)+(8 if mode=='Stored' else 0)
            for line in y:a.plot(X,line,c=palette[l],alpha=.28,lw=.75)
            a.plot(X,y.mean(0),marker='o',ms=4,color=palette[l],label=mode,lw=1.7)
        a.axvline(7.5,c='white',ls=':',lw=.7)
        a.axhline(11,c='#c1d1e3',ls=':',lw=.75)
        a.set(xticks=range(16),xticklabels=labels,ylim=(21.7,.2),yticks=[1,5,11,15,21],
                ylabel='Changed cell rank   ·   1 is best',title=['Angle between regional means','Mean squared difference by patch'][j])
        a.tick_params(axis='x',rotation=38,labelsize=8)
        a.legend(ncols=4,loc='lower left',fontsize=8)
    a=ax[1,0]
    for i,m in enumerate(OPTIONS[:3]):
        v=[t1 for t1 in t['pixel'] if t1['mode']==m]
        z=[sum(r[k]['global_rank'][1] for r in v) for k in FIELDS_PHASE]
        a.bar(np.arange(4)+.254*(i-1),z,.24,color=palette[i],label=m)
    a.set(xticks=range(4),xticklabels=['Mean angle','Mean L²','Patch angle','Patch L²'],title='Sampled RGB    ·    24 altered boards, eight layouts',ylim=(0,29),ylabel='Top among 21 comparisons')
    a.legend(fontsize=8,ncols=3,loc='upper center')
    a=ax[1,1]
    for j,k in enumerate(['value','unaffected']):
        v=np.array([[r['patch_dist'][k] for r in t['hidden'] if r['mode']=='Patch' and r['case']==i] for i in idx])
        for z in v:a.plot(z,c=palette[j],lw=.6,alpha=.6)
        a.plot(v.mean(0),c=palette[j],marker='o',ms=5,label=['Actual mismatch','Other pairs'][j])
    a.set(yscale='log',xticks=range(8),xticklabels=labels[:8],ylabel='Weighted squared distance',title='Captured vision features    ·    locations aligned at 16 pixels')
    a.legend(fontsize=8)
    f.suptitle('The comparison weakens before merging   /   two captured images in one layout    ·    V = vision block count, M = merger')
    publish('spatial-phase',f,t)
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
