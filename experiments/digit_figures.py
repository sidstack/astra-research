"""Separate identity read, candidate location and use in the executed attention calculation."""
from .digit_channel import *
from .transcription import summary as label_summary,PARTS,AREAS,subset
from .transfer_angle import LABELS
from .state import actions
from .recurrent import cosine
from .writers import rot
def transfer():
    rows,y,where,off=data()
    m=read(WORK/'digit-summary.json')
    valid=np.isfinite(y[:,0,0,0,0,:,0]);assert valid.sum()==432
    names=[f'{b}/{h}' for b,h in SELECT]
    f,axes=plt.subplots(2,2,figsize=(16.5,9),layout='constrained')
    notes=[]
    for j,(ix,title) in enumerate([(2,'Weight-only projection'),(0,'Screen-specific gates and gains')]):
        p=axes[0,j]
        d=y[:,:,ix,:,0].transpose(1,2,0,3,4)
        top=(((d.argmax(-1)==np.arange(4))&valid).sum((2,3)))
        bot=(((d.argmin(-1)==np.arange(4))&valid).sum((2,3)))
        val=top-bot
        im=p.imshow(val,vmin=-432,vmax=432,cmap='RdBu_r',aspect='auto',interpolation='nearest')
        p.set(title=title,xticks=range(16),yticks=range(4),yticklabels=BLOCKS,xlabel='Head',ylabel='Block')
        for i,a in np.ndindex(val.shape):
            if abs(val[i,a])>=300:p.text(a,i,str(val[i,a]),ha='center',va='center',color='white',fontsize=7)
        f.colorbar(im,ax=p,label='Top − bottom rank   ·   432 readings')
        notes.append(dict(variant=SETTINGS[ix],top=top.tolist(),bottom=bot.tolist()))
    def item(b,task,mode):return next(t for t in m if t['block']==b and t['task']==task and t['variant']==mode)
    p=axes[1,0];k=np.arange(4)
    for ix,(kind,mask,color) in enumerate([('adaptive',0,0),('arrow',0,1),('fixed',0,2),('fixed',1,3),('fixed',2,4)]):
        vals=[item(b,'extra',kind)['grouped'][h][mask] for b,h in SELECT]
        p.bar(k+(ix-2)*.17,vals,.156,color=palette[color],label=['Adaptive','Frozen','Unit','Unit left','Unit right'][ix])
    p.set(xticks=k,xticklabels=names,ylim=(0,70),ylabel='First among four digits   /   56',title='Six extra families    ·   mean at each printed location')
    p.axhline(14,color='white',ls=':',lw=.8);p.legend(fontsize=8,ncols=5)
    p=axes[1,1]
    for j,(b,h) in enumerate(SELECT):
        t=item(b,'extra','fixed')
        s=[t['individual'][h],t['located'][h]]
        p.bar(np.arange(2)+(j-1.5)*.18,s,.165,color=palette[j],label=f'{b} / {h}')
    p.set(xticks=range(2),xticklabels=['Read in known 50 px box','Global peak inside box'],ylabel='Correct per occurrence   /   176',
            ylim=(0,210),title='Position versus identity    ·    unit gain, six extra families')
    p.legend(ncols=4,fontsize=8)
    f.suptitle('A fixed path from values to digits    /    positive and negative mappings share the same value bank')
    publish('digit-channel',f,dict(data=m,counts=notes,source=sha((WORK/'digit-lens.npz').read_bytes()),sites=SELECT))
def balance():
    D=read(WORK/'transcription.json')
    f,axes=plt.subplots(2,2,figsize=(16,9),layout='constrained')
    rows=[]
    for j,(b,h) in enumerate([(31,6),(35,5)]):
        p=axes[0,j]
        t=[r for r in D if r['block']==b]
        v=np.array([a['terms'] for a in t])[:,0,:,h]
        g=np.array([a['group'].split('-')[0] for a in t])
        def by_family(x):return np.stack([x[g==z] for z in TRIALS])
        def display(p,V,names,ylabel,title,xlabels):
            x=np.arange(len(V))
            for k,label in enumerate(names):
                ys=V[:,:,k];u=x+(k-(len(names)-1)*.5)*.8/len(names)
                p.bar(u,ys.mean(1),.7/len(names),label=label,color=palette[k])
                p.scatter(np.repeat(u,2),ys.ravel(),s=10,color='white',edgecolor='black',lw=.4,zorder=3)
            p.axhline(0,color='white',lw=.5)
            p.set(xticks=x,xticklabels=xlabels,ylabel=ylabel,title=title)
            p.tick_params(axis='x',rotation=23,labelsize=8);p.legend(ncols=len(names),fontsize=8,loc='upper center')
            a,c=p.get_ylim();p.set_ylim((a,c+(c-a)*.2))
        v1=by_family(np.column_stack([v[:,0],v[:,1],v[:,2],v[:,3:].sum(1)]))
        display(p,v1,['Address','Value','Product','Other'],'Logit contribution',f'B{b} / {h}   ·   required digit versus the other three',LABELS)
        r=subset(D,'rotate',b)
        U=np.stack([np.array(t['parts'])[1:,:,h] for t in r])
        k=U.sum(-1).transpose(1,0,2)
        v2=np.stack([U[:,0,0],U[:,0,1],U[:,1,0],U[:,1,1]])
        z=np.stack([v2[:,:,3],v2[:,:,5],v2[:,:,1]+v2[:,:,2]+v2[:,:,4]+v2[:,:,6],v2[:,:,0]+v2[:,:,7]],axis=-1)
        assert np.allclose(z.sum(2),v2.sum(2))
        display(axes[1,j],z,['Labels','Bottom two rows','Other image','Text'],'Logit contribution',f'B{b} / {h}   ·   rotation, separated at common gates',
                     ['Axis · address','Axis · value','Sign · address','Sign · value'])
        rows.append(dict(block=b,head=h,by_family=v1.tolist(),angle=z.tolist(),terms=k.tolist()))
    f.suptitle('What is static and what changes?    /    means with two layout values    ·   product means simultaneous change')
    publish('digit-balance',f,dict(data=D,summary=rows,parts=PARTS,regions=AREAS,tasks=TRIALS))
def samples():
    rows=cohort()
    sites=[(31,6),(35,5),(35,3)]
    f,ax=plt.subplots(3,4,figsize=(16.3,8.7),layout='constrained')
    records=[]
    for i,task in enumerate(['rotate','depth3','verification']):
        t=next(v for v in rows if v['f']==task and v['group'].split('-')[1]=='0' and v['label']==0)
        im=Image.open(WORK/'scenes'/t['ds']/(t['key']+'.png'))
        x,d,t1,H=observed(str(t['i']),t['folder'])
        p=ax[i,0];p.imshow(im);p.axis('off');p.set_title(['Arrow','Depth','Verification'][i]+'   ·   digit 0')
        centers0,index,mask,xy,a=raster(t,d)
        x0,y0=centers0[0]
        for j,(b,h) in enumerate(sites):
            V=quant(d[31,b//4].reshape(-1,2,256)[index])[:,h//8].astype('f8')
            D=fixed(b)[1].reshape(4,16,256)[:,h]
            A=(V@D.T)
            z=(A[:,0]-A[:,1:].mean(1)).reshape(-1,30)
            peak=abs(z).max();m=np.abs(z)/peak
            p=ax[i,j+1];ext=(0,im.width,im.height,0);p.imshow(im,extent=ext,alpha=.85)
            p.imshow(z,cmap='RdBu_r',vmin=-peak,vmax=peak,interpolation='nearest',alpha=.93*m**.59,extent=ext)
            p.add_patch(plt.Rectangle((x0-25,y0-25),50,50,fill=False,edgecolor='#07bf9b',lw=1.6))
            loc=xy[np.argmax(z)];p.scatter(*loc,marker='x',s=45,linewidths=1.7,c='#cb7800')
            p.axis('off')
            p.set_title(f'B{b}/{h}    ·    box mean  {(mask[0,0]@z.ravel()):+.2f}')
            records.append(dict(task=task,group=t['group'],image=t['key'],block=b,head=h,scores=z.tolist(),bounds=peak,
                           pos=centers0[0].tolist(),peak=loc.tolist(),mean=mask[0,0]@z.ravel()))
    f.suptitle('Image responses for the same digit   /   red raises 0, blue lowers it    ·    cross marks largest    ·    separate scales')
    publish('digit-maps',f,dict(records=records))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
