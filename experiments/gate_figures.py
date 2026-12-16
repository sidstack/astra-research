"""Arithmetic checks, the signed head map and the path from attention to choices."""
from .signed_gate import *
from .angle_attention import STAGES,unpack as att
from .interaction import contrasts,P
palette=['#76dabc','#f8b369','#b09aef','#82b9f5','#ec8f96','#dcd4ad']
def validation():
    file=WORK/'gate-check.json'
    data=read(file)
    rows=[r for r in data if r['name']!='0-clean']
    sets=['desktop','att-bridge1','confirm-bridge1','att-compass','confirm-compass']
    names=['Desktop','Bridge 0','Bridge 1','Compass 0','Compass 1']
    f,axes=plt.subplots(1,3,figsize=(15,5.3),layout='constrained')
    summary=[]
    for l,key in enumerate(['query','increment','codes']):
        ax=axes[l]
        for i,s in enumerate(sets if l<2 else sets[:1]):
            u=[r for r in rows if r['set']==s]
            for j,k in enumerate([key] if l<2 else [key,'wrong_order']):
                y=np.array([r[k] for r in u])
                ix=np.argsort(y)
                r=u[ix[-1]]
                ax.step(np.arange(len(y))*100/(len(y)-1),np.maximum(y[ix],1.e-9),where='mid',lw=1.55,
                     label=(f'{names[i]}  ·  {len(y)}' if l<2 else ['Recorded order','Skip product rounding'][j]),color=palette[i+j])
                summary.append(dict(set=s,metric=k,n=len(y),median=np.median(y),mean=y.mean(),worst=r['name'],block=r['block'],max=y.max()))
        ax.set(yscale='log',ylim=(6.e-10,.04),yticks=[1.e-9,1.e-7,1.e-5,1.e-3,1.e-2],
               yticklabels=['≤10⁻⁹','10⁻⁷','10⁻⁵','10⁻³','10⁻²'],ylabel='Relative vector error',xlabel='Percentile within cohort',
               title=['Query outside RoPE','Four-stream increment','Coded writer input'][l])
        ax.legend(fontsize=8,loc='upper left')
    f.suptitle(f'Five-bit gate reconstruction    /    {len(rows)} checks at B23, 31, 35 and 39 outside one calibration screen')
    publish('gate-check',f,dict(source=sha(file.read_bytes()),weights=sha((WORK/'audit/gates.bin').read_bytes()),summary=summary,data=data))
def dot(a,b):return np.dot(a.ravel(),b.ravel())/(np.linalg.norm(a)*np.linalg.norm(b)+1.e-20)
def angles():
    data=read(WORK/'angle-attention.json')
    old=np.load(root('binding')/'cube.npz')['Z']
    desk=contrasts(old)['Goal match'].mean(0)
    dmean=old.mean((0,1,2,3))
    names=[];arr=[];out=[]
    for block,H in STAGES:
        names.append(f"{block*4+3}  /  "+','.join(map(str,H)))
        rows=[r for r in data if r['layer']==block and r['group'].startswith('rotate-')]
        sets=[]
        z=[]
        for r in rows:
            g=r['group'];c,m,power=att(r,H);other=att(r,H,'transfer')[0]
            from .angle_attention import stack
            y=stack(g,block)[3][:,H];response=np.einsum('i,ihd->hd',C[1],y)
            z.append(response)
            sets.append(dict(group=g,mass=m.tolist(),fraction=power.tolist(),components=c.tolist(),other=other.tolist(),
                        old_match=dot(response,desk[block,H]),old_base=dot(y.mean(0),dmean[block,H])))
        rat=dot(*z)
        for c in sets:c['between_arrows']=rat
        arr.append(sets)
    f,axes=plt.subplots(2,2,figsize=(15.5,8.6),layout='constrained')
    n=len(names)
    for i,group in enumerate(arr):
        for j,t in enumerate(group):
            c=np.array(t['components'])[0]
            t['qkv']=c.sum(1).tolist()
            t['area_kv']=c[1:].sum(0).tolist()
    for ax,field,labels,title,units in zip(axes.flat,['mass','qkv','area_kv','similarity'],
            [['Required','Next','Inverse','Previous'],['Query','Key','Value'],REGIONS,['Arrow axis ↔ desktop match','Between arrow axes','Mean states']],
            ['Mass by option angle','Source of the unsigned axis','Where the keys and values change','Similar inputs can carry different differences'],
            ['Attention on symbols (%)','Share of all directional energy','Share of all directional energy','Cosine']):
        x=np.arange(n)
        for i,label in enumerate(labels):
            o=(i-(len(labels)-1)*.5)*.8/len(labels)
            rows=np.array([[r[field][i] if field!='similarity' else r[['old_match','between_arrows','old_base'][i]] for r in a] for a in arr])
            ax.bar(x+o,rows.mean(1),.72/len(labels),color=palette[i],label=label)
            ax.scatter(np.repeat(x+o,2),rows.ravel(),c='white',s=8,alpha=.82,edgecolor='#202031',lw=.3,zorder=4)
        ax.axhline(0,color='white',lw=.5)
        ax.set(title=title,ylabel=units,xticks=x,xticklabels=names,xlabel='Block  /  heads')
        ax.tick_params(axis='x',labelsize=8);ax.legend(ncols=3,fontsize=8,loc='upper center')
        a,b=ax.get_ylim();ax.set_ylim(a-.02*(b-a),b+.23*(b-a))
    f.suptitle('Before the gate    /    all four source directions at two arrow layouts    ·    dots show layouts')
    publish('angle-attention',f,dict(data=data,groups=arr,heads=STAGES,regions=REGIONS))
    for n,L in zip(names,arr):print(n, np.round([[r[k] for k in ('old_match','old_base','between_arrows')] for r in L],3))
def signed():
    f,axes=plt.subplots(2,2,figsize=(15.9,8.2),layout='constrained')
    stats=[]
    for sub,name,mode,title in zip(axes.flat,['rotate','rotate','pending','wrong'],[0,1,0,0],
                ['Axis contrast   ·   arrows','Signed direction   ·   arrows','Stored − pending   ·   desktop','Matched − wrong   ·   desktop']):
        rows=[collect(name,b,mode) for b in BLOCKS]
        z=np.stack([r['per_head'].sum(-1).mean(0) for r in rows])
        vmax=abs(z).max()
        pic=sub.imshow(z,cmap='RdBu_r',aspect='auto',vmin=-vmax,vmax=vmax)
        for i,j in zip(*np.where(abs(z)>.095*vmax)):
            sub.text(j,i,f'{z[i,j]:+.2f}'.replace('0.','.'),color='white' if abs(z[i,j])>.55*vmax else '#0e1926',fontsize=8,ha='center',va='center')
        total=np.array([r['total'].mean(0) for r in rows])
        remainder=np.array([r['remainder'].mean(0).sum() for r in rows])
        sub.set(xticks=range(16),yticks=range(4),yticklabels=[f'B{b}   {u:+.3f}' for b,u in zip(BLOCKS,total)],
            title=title,xlabel='Head number',ylabel='Total direct write')
        f.colorbar(pic,ax=sub,label='Logit contribution',shrink=.9)
        stats.append(dict(name=name,mode=mode,table=z.tolist(),total=total.tolist(),outside_heads=remainder.tolist(),
               positive=[(r['per_head'].sum(2)>0).sum(0).tolist() for r in rows]))
    f.suptitle('Signed direct writes    /    mean final gain within two arrow layouts or 24 desktop pairs    ·   scale per panel')
    publish('signed-gate',f,dict(stats=stats,blocks=BLOCKS,head_terms=PARTS,other=REST,
               data={k:read(WORK/f'signed-{k}.json') for k in ['desktop','spatial']}))
def maps(g):
    H,x,order=gather(g);d=obs(g)
    A,raw,err=effects(H,x,order)
    M,m,ix=areas(g,d[0])
    z=[]
    for b,h in [(23,0),(31,6),(35,5),(39,8)]:
        samples=[one(x[i],d[i],H[i],b) for i in range(4)]
        for j,c in enumerate(C[1:]):
            L=(.5*c@A).reshape(4,2048)
            agg=pool([(s,compare(samples[v],samples[u],L,M,b,True)) for u,v,s in pairs(c)])
            tokens=agg['terms'][h]
            parts=agg['per_head'][h]
            z.append(dict(group=g,contrast=j,block=b,head=h,parts=parts.tolist(),
                       total=parts.sum(),image=tokens[:,ix].reshape(3,20,30).tolist(),terms=tokens.tolist()))
    return z
def locate():
    groups=['rotate-0-1','rotate-1-1']
    f,axes=plt.subplots(2,4,figsize=(17,8.5),layout='constrained')
    entries=[];numbers=[]
    for i,g in enumerate(groups):
        Z=maps(g);entries.extend(Z)
        for j,(b,h,u,c) in enumerate([(31,6,1,0),(35,5,1,0),(35,5,2,1),(39,8,2,0)]):
            rows=[r for r in Z if b==r['block'] and int(r['contrast']>0)==c]
            a=np.array([t['image'] for t in rows]).sum(0)[u];q=np.array([t['parts'] for t in rows]).sum(0)
            top=np.argsort(-abs(a.ravel()))[:8]
            numbers.append(dict(group=g,block=b,head=h,channel='QKV'[u],polarity=c,field=q[u],through_head=q.sum(),
                   image=a.sum(),peaks=[[int(k//30),int(k%30),float(a.ravel()[k])] for k in top]))
            t=bysrc(g)[0]
            im=Image.open(WORK/'scenes/bridge1'/(t['key']+'.png'))
            ax=axes[i,j];ext=(0,30,20,0)
            ax.imshow(im,extent=ext)
            peak=abs(a).max()
            art=ax.imshow(a,cmap='RdBu_r',alpha=.93*np.minimum(1,(abs(a)/peak*5)**.7),
                       interpolation='nearest',extent=ext,vmin=-peak,vmax=peak)
            ax.set(xticks=[],yticks=[],title=f"B{b}/{h}    {'QKV'[u]}    {'·  signed' if c else '·  axis'}\nImage  {a.sum():+.3f}    /    all positions  {q[u]:+.3f}")
            if j==0:ax.set_ylabel(f"Layout {i}    ·    east shown")
            # For each map the endpoints span this panel's largest patch.
            bar=f.colorbar(art,ax=ax,orientation='horizontal',shrink=.74,pad=.025,aspect=35)
            bar.set_ticks([-peak,0,peak],labels=[f'−{peak:.3f}','0',f'+{peak:.3f}'])
    for t in numbers:print(t['group'],t['block'],t['channel'],t['polarity'],round(float(t['image']),3),t['peaks'][:3])
    f.set_constrained_layout_pads(h_pad=.08,hspace=.065)
    f.suptitle('Image paths to the printed digit    /    all four inputs per contrast    ·    red helps, blue opposes    ·    individual scales')
    publish('arrow-sources',f,dict(top=numbers,entries=entries,parts=PARTS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
