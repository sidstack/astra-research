"""Symmetric signed accounting of recurrent address, value, normalization, z and injection effects."""
from .recurrent import *
from .addresses import maskof
from .interaction import P
PARTS=['Text before','Target','Alternative','Status','Save','Other pixels','After image','Last']
LAYERS=[73,75,77]

def segmentation(d,i):
    r=d[5,-1].ravel();n=d[2,-1].size
    masks=np.zeros((len(PARTS),n))
    masks[0,:r[0]]=1
    z=d[4,-1][1:,r];z=z-z.min(1,keepdims=True)
    x,y=(z[1]+.5)*32,(z[0]+.5)*32
    assert np.array_equal(z[0]*30+z[1],np.arange(600))
    for ix,k in enumerate(read(P/'binding/boxes.json')[i]):
        masks[ix+1,r]=maskof(k,x,y)
    masks[5,r]=1-masks[:,r].sum(0)
    masks[6,r[-1]+1:-1]=1;masks[7,-1]=1
    assert (masks>=0).all() and np.allclose(masks.sum(0),1)
    return masks

def factors(d,h,chunk,scheme,eps):
    rec,c,v,x,z,w,p=scan(d,h,chunk,scheme,eps)
    wave=sigmoid(z)
    inv=(np.mean(x*x,axis=1,keepdims=True)+eps)**-.5
    assert np.allclose(p,x*inv*w*wave,atol=1e-5)
    return dict(W=w,scale=inv,wave=wave,p=p,activation=get(d,h).reshape(32,128),weight=c,value=v,
                injected=gain(d,h).ravel(),y=d[42,h].ravel(),x=x,observed=(d[25,h]-d[25,h-1]).reshape(4,2048))

def pairwise(g,f,A,W,parts):
    # A is the mean final read coefficient per state. Quantized writes are not exact products.
    def mu(key):return (g[key]+f[key])*.5
    def diff(key):return g[key]-f[key]
    score=lambda x,y:float(np.sum(x.astype('f8')*y))
    assert np.array_equal(g['W'],f['W'])
    w=g['W']
    B=mu('injected')@A
    change=score(diff('observed'),A)
    injection=score(diff('injected')@A,mu('y'))
    projected=score(B,diff('y'))
    U=(B@W).reshape(32,128)
    head_score=(U*diff('activation')).sum(1)
    precode=rot(U)
    raw=score(diff('p'),precode)
    mod=(g['scale']*g['wave']+f['scale']*f['wave'])*.5
    signedX=precode*w*mod
    gated=score(precode*w*mu('x')*mu('scale'),diff('wave'))
    rms=score(precode*w*mu('x')*mu('wave'),diff('scale'))
    signal=score(diff('x'),signedX)
    assert abs(raw-signal-gated-rms)<.001
    addr=diff('weight')*np.einsum('thd,hd->th',mu('value'),signedX)
    val=mu('weight')*np.einsum('thd,hd->th',diff('value'),signedX)
    factor=np.stack([parts@addr,parts@val])
    scalars=dict(gate=gated,norm=rms,injection=injection,address=float(addr.sum()),value=float(val.sum()),
            scan=signal-factor.sum(),quant=float(head_score.sum())-raw,proj=projected-float(head_score.sum()),rounding=change-injection-projected)
    assert abs(change-sum(scalars.values()))<.001
    return dict(score=change,head=head_score.tolist(),factors=scalars,by_location=factor.tolist(),
                gate_heads=(precode*w*mu('x')*mu('scale')*diff('wave')).sum(1).tolist(),
                norm_heads=(precode*w*mu('x')*mu('wave')*diff('scale')).sum(1).tolist(),
                addressing=(parts@np.abs(addr)).tolist(),transport=(parts@np.abs(val)).tolist(),
                mass=(parts@np.abs(mu('weight'))).tolist(),absolute=(np.abs(addr)+np.abs(val)).sum(1).tolist(),
                curve=(addr+val).sum(1).tolist())

def run(folder='features',eps='1e-6'):
    meta=read(root(folder)/'recurrent.json')
    A=np.load(WORK/'trace/desk-writer/decomp.npz')['A'].reshape(24,3,4,2048)
    compare=read(WORK/'trace/desk-writer/write.json')['pairs']
    apps=read(WORK/'figures/state-readout.json')['metrics']['deskprobe']['apps']
    W=loadweights('recurrent')
    rows=[]
    for i in range(24):
        refs={}
        for j,c in enumerate(S):
            a,x,d=load(folder,f'{i}-{c}')
            parts=segmentation(d,i)
            if j==0:prev=parts
            else:assert np.array_equal(parts,prev)
            for h in LAYERS:
                state=factors(d,h,meta['chunk'],meta['scheme'],float(eps))
                if j==0:
                    refs[h]=state
                    continue
                w=W[f'blk.{(h-1)//2}.ssm_out.weight']
                z=pairwise(refs[h],state,(A[i,0]+A[i,j])/2,w,parts)
                assert abs(z['score']-compare[j-1]['direct'][i][h])<.001
                rows.append(dict(i=i,h=h,app=apps[i],case=c,image=d[5,-1].ravel()[[0,-1]].tolist(),**z))
        if not (i+1)%4:print('Checked layouts',i+1,flush=True)
    (root(folder)/'recparts.json').write_text(json.dumps(rows))
    plot(folder)
def plot(folder='features'):
    rows=read(root(folder)/'recparts.json')
    info=[]
    f,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    color=['#5cd4ba','#f5a779','#8ba0db','#c8aaf2','#c5d076']
    for j,condition in enumerate(S[1:]):
        t=[];loc=[];hmap=[];ax=axes[j,0];pos=np.arange(3)
        for k,h in enumerate(LAYERS):
            data=[r for r in rows if r['case']==condition and r['h']==h]
            assert len(data)==24
            def collect(a):return np.array([r[a] for r in data])
            def factors(z):return np.array([p['factors'][z] for p in data])
            q=np.stack([factors(x) for x in ('address','value','gate','norm','injection','scan','quant','proj','rounding')])
            Y=collect('by_location').sum((1,-1))
            heads=collect('head')
            app=np.asarray([r['app'] for r in data])
            def recap(index):return dict(per_factor=q[:,index].mean(1).tolist(),per_part=Y[index].mean(0).tolist(),
                by_head=heads[index].mean(0).tolist(),total=float(collect('score')[index].mean()),n=int(index.sum()))
            s={a:recap(app==a) for a in ['shelf','wires']}
            s['all']=recap(app!='na')
            info.append(dict(condition=condition,h=h,summary=s))
            H=s['all']
            print(condition,h,round(H['total'],3),np.round(H['per_factor'],3),np.round(H['per_part'],3))
            t.append(H['per_factor']);loc.append(H['per_part']);hmap.append(H['by_head'])
        for i,lab in enumerate(['Address','Value','Gate z','Norm','Injection']):
            ax.bar(pos+.17*(i-2),np.asarray(t)[:,i],width=.16,label=lab,color=color[i])
        ax.set(xticks=pos,xticklabels=['36','37','38'],xlabel='Recurrent block',ylabel='Signed contribution (logits)',title=condition.title()+' → clean   ·   write factors')
        ax.axhline(0,color='white',alpha=.55,lw=.9)
        if not j:ax.legend(fontsize=8,ncols=3,loc='lower left',bbox_to_anchor=(0,1.07))
        for a,m,title in [(axes[j,1],np.asarray(loc),'Recurrent read by token location'),(axes[j,2],np.asarray(hmap),'Projected contribution by head')]:
            v=np.max(abs(m));g=a.imshow(m,cmap='BrBG',vmin=-v,vmax=v,aspect='auto')
            a.set(yticks=pos,yticklabels=['36','37','38'],ylabel='Block',title=title)
            f.colorbar(g,ax=a,shrink=.77,label='Logits')
            if m.shape[1]==len(PARTS):
                a.set(xticks=range(len(PARTS)),xticklabels=PARTS)
                a.tick_params(axis='x',rotation=50,labelsize=9)
                for b,k in np.ndindex(m.shape):
                    a.text(k,b,format(m[b,k],'.2f').lstrip('0'),fontsize=8,ha='center',va='center',color='white' if abs(m[b,k])>.62*v else '#172536')
            else:a.set(xticks=np.arange(0,32,4),xlabel='Head in weight order')
    publish('recurrent-parts',f,dict(parts=PARTS,summary=info,rows=rows))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
