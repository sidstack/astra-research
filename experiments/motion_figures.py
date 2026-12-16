"""Motion-specific projections of the red marker contrast, with physical instead of label alignment."""
from .moving_mark import *
def project(w,ang):
    # Screen positions. Rows are trials in initial physical order, columns correspond to the four original disk identities.
    theta=np.arange(4)*np.pi/2
    p=lambda x:np.stack([np.cos(x),np.sin(x)],-1)/np.sqrt(2)
    A=p(theta);B=p(theta+ang*np.pi/4)
    D=np.einsum('ia,ij...,jb->ab...',A,w,B)
    X=np.einsum('ia,ij...,jb->ab...',A,w,A)
    return dict(matrix=D.tolist(),physical=np.trace(D).tolist(),moving=np.trace(X).tolist(),
        horizontal=(D[0,0]).tolist(),vertical=(D[1,1]).tolist())
def metrics():
    rows=[]
    for r in read(WORK/'moving.json'):
        z=np.stack([r0['matrices'] for r0 in r['fields']],axis=-1)
        frames=[project(w,k) for w,k in zip(z,r['angles'])]
        # Both physical E and W have identical y in the covered-platform layout.
        for j in range(len(z)):
            if r['fixed'][j] is None:continue
            k=r['fixed'][j]
            east=(z[j,0,k]-z[j,0,(k+2)%4]);west=(z[j,2,(k+2)%4]-z[j,2,k])
            assert np.allclose((east+west)*.5,frames[j]['horizontal'])
            frames[j]['same_row']=[east.tolist(),west.tolist()]
        probs=np.array(r['probabilities']['margin'])
        extra=[]
        for j in range(len(z)):
            k=r['fixed'][j]
            a=r['angles'][j]*np.pi/4
            w=np.cos(a+np.arange(4)*np.pi/2)
            extra.append(dict(physical=np.einsum('i,it->t',w,probs[j]).tolist(),
                moving=(probs[j,0]-probs[j,2]).tolist()))
        rows.append(dict(group=r['group'],frames=frames,receiver=extra))
        k=NAMES.index('K31')
        print(r['group'],'K31 initial',frames[0]['physical'][k],'later',np.round([[u['physical'][k],u['moving'][k]] for u in frames[1:]],3).tolist())
        if r['f']=='occlusion':
            print('K15/23/31/35 EW',np.round(np.array(frames[-1]['same_row'])[:,[7,11,15,17]],3))
    (WORK/'motion-coordinates.json').write_text(json.dumps(rows))
def boards():
    f,A=plt.subplots(2,2,figsize=(14.4,8.1),layout='constrained')
    D=read(WORK/'moving.json')
    for a,t in zip(A.flat,D):
        ds='compass' if t['f']=='tracking' else 'bridge1'
        im=Image.open(WORK/'scenes'/ds/(t['cases'][0]['key']+'.png'))
        a.imshow(im)
        p=np.array(t['coords']);b=t['angles']
        a.plot(*p[:,0].T,lw=1.3,color='#c53e4e',linestyle=':',alpha=.9)
        a.scatter(*p[:,0].T,s=470 if len(p)==2 else 161,marker='s',facecolor='none',edgecolor='#dd4055',lw=1.5)
        for i in range(len(b)):
            if t['fixed'][i] is not None and i:
                a.scatter(*p[i,t['fixed'][i]],s=420 if len(p)==2 else 160,marker='o',facecolor='none',edgecolor='#119f81',lw=1.5)
        a.axis('off')
        a.set_title(f"{t['group']}    /    {'clockwise' if b[1]>0 else 'counterclockwise'}    ·    {t['pixels']} varying pixels")
    f.suptitle('The same starting marker    /    rose boxes = moving identity   ·   green circle = unchanged position, where it exists')
    publish('motion-boards',f,dict(frames=[{k:v for k,v in r.items() if k not in ['fields','probabilities']} for r in D]))
def motion():
    T=read(WORK/'moving.json');U=read(WORK/'motion-coordinates.json')
    f,A=plt.subplots(2,3,figsize=(15.4,8.5),layout='constrained',width_ratios=[1,1.05,1.08])
    for j,tt in enumerate([T[:2],T[2:]]):
        a,b,c=A[j]
        for h,v in enumerate(tt):
            t=np.stack([r['margin'] for r in v['fields']])
            d=np.stack([r['norm'] for r in v['fields']])
            scale=d[:,:1];ratio=d/scale
            ks=np.array([r['balanced'] for r in v['fields']])
            labs=['Start','End'] if not j else ['1','2','3','4\ncover','5','6']
            for i,idx in enumerate([11,15,17]):
                a.plot(np.arange(len(labs)),ratio[idx],color=palette[i],marker=['o','s'][h],ls=['-','--'][h],lw=1.15,label=NAMES[idx] if h==0 else None,ms=4)
            s=t[:,1:,0]/t[:,0,0:1]
            delta=t[:,-1]/t[:,0,:1]
            for i,col in enumerate(delta[1::2].T):
                b.plot(range(10),100*col,label=['Tracked','+1','+2','+3'][i] if h==0 else None,ls=['-','--'][h],color=palette[i],lw=1.7)
            p=next(u for u in U if u['group']==v['group'])['frames']
            ix=NAMES.index('K31')
            for i,key in enumerate(['physical','moving']):
                target=100*np.array([r[key][ix] for r in p])/p[0]['physical'][ix]
                c.bar(np.arange(len(target)-1)+.19*(h+2*i-1.5),target[1:],width=.18,color=palette[i],alpha=[.68,1][h],label=['Screen','Moving'][i] if h==0 else None)
        a.set(xticks=range(len(labs)),xticklabels=labs,title=['Covered quarter turn','Six-frame rotation'][j],ylabel='Centered feature norm / initial',xlabel='Frame',ylim=(-.02,1.07))
        a.legend(ncol=3,loc='upper right',fontsize=8)
        b.set(xticks=range(10),xticklabels=[str(i) for i in range(3,40,4)],xlabel='Block  ·  keys only',title='Final red contrast by identity shift',ylabel='% of red signal at start')
        b.axhline(0,c='white',alpha=.5)
        b.legend(ncol=2,loc='best',fontsize=8)
        c.set(xticks=range(len(labs)-1),xticklabels=labs[1:],xlabel='Later frame  ·  each pair shows two layouts',title='K31   ·   where is the original mark?',ylabel='% of start first harmonic')
        c.axhline(0,c='white',alpha=.65);c.legend(ncol=2,loc='best',fontsize=8)
    f.suptitle('Available change versus a transported marker    /    read direction from the other generator, same 50 px windows throughout')
    publish('moving-mark',f,dict(names=NAMES,observed=T,screen=U))
def position():
    T=read(WORK/'moving.json');U=read(WORK/'motion-coordinates.json')
    f,A=plt.subplots(2,4,figsize=(15.2,7.7),layout='constrained')
    for j,r in enumerate(T):
        k=NAMES.index('K31')
        c=np.array(r['fields'][k]['matrices'])[-1]
        end=np.array(r['angles'])[-1]
        order=np.argsort((np.arange(4)*2+end)%8)
        names=np.array(['E','SE','S','SW','W','NW','N','NE'])
        for row in (0,1):
            a=A[row,j]
            t=r['fields'][k]['matrices'][0] if row==0 else c[:,order]
            p=np.max(np.abs(t))
            a.imshow(t,cmap='RdBu_r',vmin=-p,vmax=p)
            for (u,v),q in np.ndenumerate(t):
                a.text(v,u,f'{q:.2f}',color='white' if abs(q)>p*.59 else '#15212a',fontsize=8.4,ha='center',va='center')
            if row:
                for i in range(4):
                    dest=np.flatnonzero(order==i)[0]
                    a.add_patch(plt.Rectangle((dest-.46,i-.46),.92,.92,fill=False,color='#10c6a0',lw=1.7))
            a.set(yticks=range(4),yticklabels=names[::2],xticks=range(4),xticklabels=(names[np.sort((np.arange(4)*2+end)%8)] if row else names[::2]),
                ylabel='Mark at start' if not j else None,xlabel=['Position at start','Position at finish'][row],
                title=r['group'] if not row else 'Green = required position')
    f.suptitle('Centered red readout at K31    /    positions in screen space, shared probe within each generator  ·  scales per panel')
    publish('mark-coordinate',f,dict(screens=U,fields=[v['fields'][15] for v in T]))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
