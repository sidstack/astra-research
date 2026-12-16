"""Calibrate write estimates by reconstructing each operand of the last-position exchange."""
import sys,json
import numpy as np
from itertools import permutations,product
from .late_attention import bank,projected,delta,TERMS,COORDS,original_site,WORK,C,plt,publish,read
from .recurrent import relative

FACTORS=['Query and gate','Last key','Last value']
def share(y):
    # y[bits,head,coordinate]. Bit 0 selects donor query and gate, 1 last key, 2 last value.
    assert y.shape[0]==8
    z=np.zeros((3,)+y.shape[1:])
    for order in permutations(range(3)):
        k=0
        for j in order:
            l=k+2**j
            z[j]+=(y[l]-y[k])/6.
            k=l
    assert np.allclose(z.sum(0),y[-1]-y[0],atol=1e-9)
    return z
def one(i,c,j,b):
    # Both orientations keep the actual recipient prefix and mixer.
    (_,_,_,_,_,f,_,z0,_,_,_,R),(_,_,_,_,_,g,_,z1,_,_,_,_)=map(lambda r:original_site(i,r,b),[c,j])
    q,k,v,_=bank(i,c)[b]
    Q,K,V,_=bank(i,j)[b]
    step=1 if j=='clean' else -1
    def replace(key,last):return np.concatenate([key[:,:-1],last[:,-1:]],1)
    index=np.arange(16)//8
    B=[k,replace(k,K)];L=[a[index] for a in (v,replace(v,V))]
    basis=np.zeros((8,16,6))
    for r in range(8):
        a,t,u=(r>>m&1 for m in range(3))
        y,z=(q,f) if not a else (Q,g)
        p,_,code=projected(y,B[t],L[u],z)
        if not r:
            ref=code
            mass=[p[:,-1].tolist()]
        if r==7:mass.append(p[:,-1].tolist())
        basis[r]=step*delta(R,code,ref)
    full=projected(Q,K,V[index],g)[2]
    check=[relative(ref,z0),relative(full,z1)]
    observed=step*delta(R,z1,z0)
    case=share(basis)
    return dict(layout=i,sign=step,condition=j if c=='clean' else c,
           block=b,held=basis[1].tolist(),end=basis[7].tolist(),prefix=(step*delta(R,full,code)).tolist(),
           total=observed.tolist(),mass=mass,shares=case.tolist(),check=check,cube=basis.tolist())
def collect():
    records=[]
    for r in read(WORK/'late-attention.json'):
        if r['arm']!='cut78':continue
        c,j=r['condition'],'clean'
        if r['sign']==-1:c,j=j,c
        for b in (35,39):
            z=one(r['layout'],c,j,b)
            if b==39:
                z['actual']=r['39']['actual']
                assert np.array_equal(z['held'],r['39']['changes'][0])
            z['app']=r['app'];records.append(z)
    assert len(records)==96 and max(max(r['check']) for r in records)<.01
    (WORK/'last-self.json').write_text(json.dumps(records,allow_nan=False))
def data():
    return read(WORK/'last-self.json')
def rows(b,s=None):
    D=[r for r in data() if r['block']==b and (s is None or r['condition']==s)]
    return {k:np.stack([r[k] for r in D]) for k in D[0]}
def report():
    for b in [35,39]:
        v=rows(b)
        S=v['shares'][:,:,:,4];M=v['mass'].mean((0,1))
        print('B',b,'max',v['check'].max(0))
        for name in ['pending','wrong',None]:
            d=rows(b,name)
            A=d['shares'][:,:,:,4]
            print(name,'mean sum ',A.sum(2).mean(0).round(4),'3',A[:,:,3].mean(0).round(4),
              'full',d['total'][:,:,4].sum(1).mean().round(3),'prefix after',d['prefix'][:,:,4].sum(1).mean().round(3))
        print('mean per head')
        for i,parts in enumerate(S.mean(0).T):print(i,'self %.4f'%M[i],parts.round(4))
        if b==39:
            for h in [3,'all']:
                f=lambda z:z[:,h,4] if h==3 else z[:,:,4].sum(1)
                y=f(v['actual'])
                for op in ['held','end']:
                    x=f(v[op])
                    print(h,op,'pred %.5f live %.5f RMS %.5f bias %.5f abs %.5f'%(x.mean(),y.mean(),np.sqrt(((x-y)**2).mean()),(x-y).mean(),abs(x-y).mean()))
            err=v['end'][:,:,4]-v['actual'][:,:,4]
            print('rms per head',np.sqrt((err**2).mean(0)).round(4))
            for h in np.argsort(-abs(S.mean(0)[2]))[:4]:
                print('v',h,'values',(S[:,2,h].reshape(12,4).mean(1)).round(3))
def draw():
    f,ax=plt.subplots(2,3,figsize=(16,8.25),layout='constrained',width_ratios=[1.23,1,.93])
    for j,b in enumerate((35,39)):
        a=ax[j,0];v=rows(b)
        x=np.arange(16)
        for k,l in enumerate(FACTORS):
            a.bar(x+(k-1)*.28,v['shares'][:,k,:,4].mean(0),color=C[k],width=.27,label=l)
        a.axhline(0,c='white',lw=.7)
        a.set(xticks=x,xlabel='Head',ylabel='Logits',title=f'B{b}   /   terminal row, all orderings')
        a.legend(fontsize=8,ncols=1,loc='upper right')
        a=ax[j,1]
        for k,c in enumerate(['pending','wrong']):
            z=rows(b,c)
            a.bar(np.arange(16)+.39*(k-.5),z['mass'].mean((0,1)),width=.378,color=C[k],label=['Pending','Wrong saved'][k])
        a.set(title=f'B{b}   /   attention to the last position',xticks=x,xlabel='Head',ylim=(0,1.02),ylabel='Mean probability')
        a.legend(fontsize=8,loc='upper left')
    u=rows(39)
    a=ax[0,2]
    x=u['actual'][:,:,4].sum(1)
    for k,h in enumerate(['held','end']):
        y=u[h][:,:,4].sum(1)
        a.scatter(x,y,color=C[1-k],label=['Q and gate','Also last K,V'][k],s=19,alpha=.72)
    a.plot([0,2.9],[0,2.9],ls='--',c='white',alpha=.5)
    a.set(xlabel='Recorded change   ·   logits',ylabel='Reconstructed',title='B39   /   h78 swaps, coded columns')
    a.legend(fontsize=8)
    a=ax[1,2]
    for k,h in enumerate([8,11,15]):
        y=u['shares'][:,2,h,4].reshape(12,4).mean(1)
        a.scatter(np.arange(12),y,color=C[k],s=27,label=str(h))
    a.axhline(0,c='white',lw=.7,alpha=.7)
    a.set(xticks=range(12),xticklabels=[str(i) for i in u['layout'][::4]],xlabel='Layout ID',ylabel='Mean logit contribution',title='B39   /   same V, different heads')
    a.legend(ncols=3,fontsize=8)
    f.suptitle('An overlooked input to the last read   /   changing the terminal value, alongside its address and its query',fontsize=15)
    f.text(.5,-.02,'Done − click with original injection and final mixing. Both directions, 12 layouts. Live h78 changes available for B39 only. B35 shows a conditional calculation.',ha='center',fontsize=9.7)
    publish('last-self',f,dict(rows=data(),measures=COORDS,factors=FACTORS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
