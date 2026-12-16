"""Resolve the distributed bank contribution to the actual last query at a set of observed heads."""
from .match_receiver import *
from .key_pressure import normalized
from .spatial_emergence import boxes,pixel_alts
from .raster_path import data as maps
LABEL=['Before','Buttons','Save','Status','Other image','After']
TRIAL=['Image direction','All direction','All dimensions']

def finite(r,t,ds,dv):
    # Projected value read t. Reference logits r and removal ds in score coordinates.
    x,p=normalized(r);y,q=normalized(r-ds)
    L=np.divide(p-q,x-y,out=(p+q)/2,where=abs(x-y)>1.e-7)
    val=t-dv/2
    v=(q+p)*.5*dv
    key=L*(val-(val*L).sum(-1,keepdims=True)/L.sum(-1,keepdims=True))*ds
    true=(p*t-q*(t-dv)).sum(-1)
    assert np.allclose((key+v).sum(-1),true,rtol=1.e-8,atol=1.e-10)
    return np.stack([key,v],-2),p

def pos(meta,u):
    old,i=meta['old'],meta['case']
    if old:bb=old_meta()[1][i]
    else:
        idx=ordered()[4*i];b,g,st=boxes(idx,True)
        save=[55,536,284,68] if i//2%2==0 else [654,536,247,68]
        bb=[b[g[0]],b[pixel_alts()[i]],st,save]
    ix,w=masks(u,bb);assert len(ix)==600
    field=np.zeros((u[2,-1].size,len(LABEL)))
    field[:ix[0],0]=1;field[ix,1]=w[:2].sum(0);field[ix,2]=w[3];field[ix,3]=w[2]
    field[ix,4]=1-w.sum(0);field[ix[-1]+1:,5]=1
    assert np.all(field>=0) and np.allclose(field.sum(1),1)
    return ix,field

def bank(ts,item,B,w):
    ix,R=pos(item,ts[0])
    assert len(ix)==600 and ix[-1]+9==len(R)
    e=np.array([1.,-1.,-1.,1.]) if item['old'] else np.array([1.,-1.])
    result=[];base=[]
    for block,H in SITES:
        j=(block-3)//4
        G=np.array(H)//8;assert np.all(G==G[0])
        Q=np.stack([t[32,j].reshape(16,-1)[H] for t in ts]).astype('f8')
        W=w[j,H]
        K,V=[quant(np.stack([t[o,j].reshape(-1,2,256) for t in ts])).astype('f8') for o in [30,31]]
        k,v=K[:,:,G[0]],V[:,:,G[0]]
        s=np.einsum('shd,snd->shn',Q,k)/16
        val=np.einsum('hd,snd->shn',W,v)
        full=np.stack([np.einsum('s,snhd->nhd',e,u)/len(e) for u in [K,V]])
        D=(full.reshape(2,-1,512)*B[:,j,None]).sum(-1)
        direction=(D[:,:,None]*B[:,j,None]).reshape(full.shape)
        sub=np.zeros_like(direction);sub[:,ix]=direction[:,ix]
        effects=[]
        for d in [sub,direction,full]:
            ds=np.einsum('shd,nd->shn',Q,d[0,:,G[0]])/16*e[:,None,None]
            dv=(W@d[1,:,G[0]].T)[None]*e[:,None,None]
            terms,p=finite(s,val,ds,dv)
            effects.append(2*np.einsum('s,shkt->kt',e,terms)/(len(H)*len(e)))
        base.append(p.mean((0,1)));result.append(np.stack(effects))
    a=np.stack(result) # sites, removal, k/v, tokens
    return (a@R,a[...,ix],a[...,-8:],np.stack(base)[:,ix],np.stack(base)@R)

def collect():
    source,s=slices()
    M=json.loads(str(s['meta']))
    r=read(P/'binding/rows.json')
    Z=contrasts(np.load(WORK/'trace/binding/cube.npz')['Z'])['Goal match']
    vals=[];ids=[]
    for j,item in enumerate(M):
        old,i,train=[item[k] for k in ['old','case','keep']]
        B=basis(*original()[train].mean(0))[2]
        w=unit(Z[train].astype('f8').mean(0))
        pair=[]
        for status in [0,1]:
            if old:
                rr=sorted([a for a in r if a['i']==i and a['b']==status],key=lambda a:(a['q'],a['s']))
                ts=[load(*origin(a))[2] for a in rr]
            else:
                ix=ordered()[4*i:4*i+4][status::2]
                ts=[load('newroles',f'{v}-0')[2] for v in ix]
            for u in ts:ids.append(u[2,-1].ravel()[-8:])
            pair.append(bank(ts,item,B,w))
        out=[np.mean(v,0) for v in zip(*pair)]
        # Independently recover the earlier image-wide erasure.
        observed=np.stack([source[0,j,6,(k-3)//4,H].mean() for k,H in SITES])
        assert np.allclose(observed,out[0][:,0].sum((-1,-2)),atol=1.e-7)
        vals.append(out)
        if (j+1)%6==0:print(j+1,flush=True)
    assert np.all(np.stack(ids)==ids[0])
    np.savez(DIR/'match-transport.npz',**{k:np.stack(v) for k,v in zip(['roi','image','suffix','attention','mass'],zip(*vals))},
             ids=ids[0],meta=json.dumps(M))
def brief():
    s=np.load(DIR/'match-transport.npz')
    print(s['ids'],LABEL)
    for g in [slice(0,18),slice(18,None)]:
        for j in [4,5,6,7]:
            a=s['roi'][g,j].sum(-2)
            im=s['image'][g,j,0].sum(-2).reshape(-1,20,30)
            ix=im.mean(0);peak=np.unravel_index(ix.argmax(),ix.shape)
            print(SITES[j],np.round(a.mean(0)[[0,2]],3).tolist(),'last2',round(float(ix[-2:].sum()),3),'peak',tuple(map(int,peak)),round(float(ix.max()),4))
            if j==4:print('image rows',np.round(ix.sum(1),3),'suffix',np.round(s['suffix'][g,j,2].sum(-2).mean(0),3))
SUFFIX=['Image end','Turn end','Newline 1','Turn start','Assistant','Newline 2','Open','Close']
def show():
    path=DIR/'match-transport.npz';s=np.load(path);meta=json.loads(str(s['meta']))
    assert s['ids'].tolist()==[248054,248046,198,248045,74455,198,248068,248069]
    f,ax=plt.subplots(3,2,figsize=(15.8,12.5),layout='constrained')
    vals=[]
    names=[str(l)+' / '+','.join(map(str,H)) for l,H in SITES]
    colors=['#d9b674','#6cc7ed','#de8a75','#8bddbf','#bfa4ee','#7597d9']
    for j,v in enumerate([slice(0,18),slice(18,None)]):
        y=s['roi'][v,:,2].sum(-2);h=y.mean(0)
        p=ax[0,j]
        for k,co in enumerate(colors):
            p.bar(np.arange(len(SITES))+(k-2.5)*.144,h[:,k],width=.139,label=LABEL[k],color=co)
        p.set(xticks=range(len(SITES)),xticklabels=names,title=('Old × 18' if j==0 else 'New × 12')+'    /    all comparison components in K and V',
            ylabel='Change in projected match read')
        p.tick_params(axis='x',labelsize=8,rotation=16)
        p.legend(ncols=3,fontsize=8)
        p=ax[1,j];g=s['image'][v,4,0].sum(-2).mean(0).reshape(20,30)
        im=p.imshow(g*1000,cmap='RdBu_r',vmin=-10,vmax=10,interpolation='nearest',aspect='auto')
        p.set(title='23 / 0,4    ·    independent match component across the image',xlabel='Image column',ylabel='Image row',yticks=[0,5,10,15,19])
        f.colorbar(im,ax=p,label='Read change × 1000')
        p=ax[2,j];m=s['suffix'][v,:,2].sum(-2)
        pos=m[:,[4,5,6],5]
        for k in (4,5,6,7):
            d=m[:,k].mean(0)
            p.bar(np.arange(8)+(k-5.5)*.21,d,width=.2,color=colors[k-3],label=names[k])
        p.set(xticks=range(8),xticklabels=SUFFIX,title='All comparison components    ·    token 198 occurs twice',
             ylabel='Contribution by suffix position')
        p.tick_params(axis='x',rotation=20,labelsize=9);p.legend(fontsize=8,ncols=2)
        print('new',j,'newline',pos.mean(0),np.sum(pos>0,0),'relative to 1',np.sum(pos>m[:,[4,5,6],2],0))
        vals.append(dict(meta=meta[v],location=s['roi'][v].tolist(),read_map=g.tolist(),suffix=s['suffix'][v].tolist(),attention=s['mass'][v].tolist()))
    f.suptitle('Which token positions supply the final query?    /    exact finite effects in replayed attention, no downstream claim')
    publish('match-transport',f,dict(cases=vals,areas=LABEL,positions=SUFFIX,treatments=TRIAL,sites=names,source=sha(path.read_bytes())))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
