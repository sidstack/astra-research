"""Exchange measured query / bank pairs in matched status contrasts, aligning phase to the bank."""
from .status_path import *
from .command_route import rotation,apply
from .command_linear import codes
from .attention_gate import BLOCKS,w,roundbf,normalize
from .signed_attention import unpack
from .recurrent import relative
PANEL=[(23,8),(23,14),(31,5),(31,6),(35,3),(39,3)]
def order():
    D=read(WORK/'wording-rows.json')
    cells={(t['group'],t['layout'],t['cond']):t for t in D if t['group']!='review' and t['goal']==0}
    idx=[[cells['crossed' if i<24 else 'new',i if i<24 else i-24,k] for k in K] for i in range(36)]
    return idx
def prepared():
    D,X=data()
    table={r['request']:x for r,x in zip(D,X)}
    R=order()
    B=np.stack([[table[r['request']] for r in rs] for rs in R])
    result=[]
    for b in BLOCKS:
        z=B[:,:,2*b].reshape(-1,2048)
        # Apply the exact quantization routine independently on 128-channel groups.
        t=np.stack([codes(x.reshape(16,128)) for x in z])
        assert t.shape==z.shape
        q=roundbf(t@w(b,'qg').T).reshape(-1,16,2,256)[:,:,0]
        q=roundbf(normalize(q)*(w(b,'q_norm')+1))
        result.append(q.reshape(36,4,16,256))
    return np.stack(result,2)
def capture_grid():
    Q=prepared()
    data=np.empty_like(Q,dtype='f8')
    y=np.empty_like(data)
    phase=np.empty(Q.shape[:-2]+(2,32),'c16')
    errors=[]
    for i,u in enumerate(order()):
        obs=[]
        for k,r in enumerate(u):
            a,x,d=load(*r['location']);assert a['request']==r['request']
            obs.append(tuple(d[4,-1][:,-1]))
            for j,b in enumerate(BLOCKS):
                q=Q[i,k,j]
                data[i,k,j]=d[32,b//4].reshape(16,256)
                y[i,k,j]=d[33,b//4].reshape(16,256)
                for group in range(2):
                    phase[i,k,j,group]=rotation(q,data[i,k,j],np.arange(8)+(1-group)*8)
        assert len(set(obs))==1
    P=np.repeat(phase,8,axis=3)
    aligned=rotary(Q,P)
    alternate=rotary(Q,P[:,[1,0,3,2]])
    for j,b in enumerate(BLOCKS):
        v=data[:,:,j]
        for tag,p in [('measured',aligned[:,:,j]),('other',alternate[:,:,j])]:
            assert relative(p,v)<.003
            err=norm(p-v,axis=-1)/np.maximum(norm(v,axis=-1),1.e-16)
            errors.append(dict(block=b,phase=tag,rel=relative(p,v),maximum=float(err.max())))
    print('phase errors',[(r['block'],r['phase'],round(r['rel'],6),round(r['maximum'],6)) for r in errors])
    np.savez(WORK/'status-query.npz',q=Q,actual=data,y=y,phase=phase)
    (WORK/'status-phase.json').write_text(json.dumps(errors))
def rotary(q,r):
    y=(q[...,:32].astype('f8')+1j*q[...,32:64])*r
    return np.concatenate((y.real,y.imag,q[...,64:]),-1)
def response_grid(q,k,v,axes):
    # q [sender,head,d]. K,V each [two groups, time,d]. Axes [source,head,d].
    n=q.shape[0];scores=[];result=[];check=[]
    for g in range(2):
        ids=slice(g*8,(g+1)*8)
        s=(q[:,ids].reshape(n*8,256)@k[g].T).reshape(n,8,-1)/16
        z=np.exp(s-s.max(-1,keepdims=True))
        p=z/z.sum(-1,keepdims=True)
        values=(axes[:,ids].reshape(-1,256)@v[g].T).reshape(len(axes),8,-1)
        full=np.einsum('qat,rat->qra',p,values)
        pre=z[...,:-1]
        pre=pre/pre.sum(-1,keepdims=True)
        short=np.einsum('qat,rat->qra',pre,values[...,:-1])
        assert np.allclose(full,short*(1-p[:,None,:,-1])+p[:,None,:,-1]*values[None,:,:,-1],atol=1.e-10)
        scores.append(np.stack([full,short],-1))
        check.append(p[-1]@v[g])
    return np.concatenate(scores,axis=2),np.concatenate(check)
def evaluate():
    Z=dict(np.load(WORK/'status-query.npz'))
    R=order()
    Q,Y,phase=Z['q'],Z['y'],Z['phase'];I=index()
    V=np.stack([(Y[I==train,0]-Y[I==train,1]).mean(0) for train in APPINDEX[:2]])
    L=V/norm(V,axis=-1,keepdims=True)
    # Bank, bank cell, block, query layout, origin, head, all/pre.
    G=np.empty((36,4,4,36,2,16,2),'f8');check=[]
    for i,u in enumerate(R):
        for k,r in enumerate(u):
            a,x,d=load(*r['location'])
            assert a['request']==r['request']
            for j,b in enumerate(BLOCKS):
                q,K0,V0,y=unpack(d,b//4)
                assert np.array_equal(y,Y[i,k,j]) and np.array_equal(q,Z['actual'][i,k,j])
                p=phase[i,k,j].repeat(8,0)
                alt=phase[i,k^1,j].repeat(8,0)
                send=rotary(Q[:,k,j],p)
                other=rotary(Q[i,k,j],alt)
                qstar=np.concatenate([send,other[None],q[None]])
                z,pred=response_grid(qstar,K0,V0,L[:,j])
                G[i,k,j]=z[:-2]
                assert relative(pred,y)<.009
                check.append([relative(pred,y),norm(z[-1]-z[-2]),norm(z[-1]-z[i]),norm(z[-1])])
        if i%6==5:print('complete',i+1,flush=True)
    print('validation aggregate',np.max(check,axis=0),norm(np.array(check),axis=0))
    np.savez(WORK/'status-exchange.npz',table=G,L=L,check=np.array(check),norm=norm(V,axis=-1),
             measured=np.einsum('icbhd,rbhd->icbrh',Y,L))
def partition(z,A,B):
    # [bank, query, ...] grid. Compare new minus held-old using the same calibrated axis.
    i,j=np.meshgrid(A,B,indexing='ij');i=i.ravel();j=j.ravel()
    both=z[j,j];old=z[i,i]
    qry=z[i,j];bank=z[j,i]
    q,b,interaction=parts(old,qry,bank,both)
    return np.stack([old,both,q,b,interaction,qry,bank],1).reshape(len(A),len(B),7,*z.shape[2:])
def analyze():
    D=dict(np.load(WORK/'status-exchange.npz'));Z=D['table'];L=D['L'];I=index()
    diag=Z[np.arange(36),:,:,np.arange(36),:,:,0]
    assert diag.shape==D['measured'].shape
    err=diag-D['measured']
    print('projected absolute reconstruction error mean/max',abs(err).mean(),abs(err).max())
    scales=D['norm']
    out=[]
    for g,origin in enumerate(APPINDEX[:2]):
        J=np.flatnonzero(I==APPINDEX[1-g]);test=np.arange(24,36)
        for p in range(2):
            # [bank,block,sender,head,mode] to [bank,sender,block,head,mode]
            z=(Z[:,2*p,:,:,g]-Z[:,2*p+1,:,:,g]).transpose(0,2,1,3,4)/scales[g,:,:,None]
            exact=(D['measured'][:,2*p,:,g]-D['measured'][:,2*p+1,:,g])/scales[g]
            N=partition(z,J,test)
            M=N.mean((0,1))
            assert np.allclose(M[2]+M[3],M[1]-M[0])
            # Within-population query exchanges, all distinct pairs only.
            def swap(indices):
                grid=z[indices[:,None],indices]
                return (grid[~np.eye(len(indices),dtype=bool)].mean(0)-z[indices,indices].mean(0))
            u,v=swap(J),swap(test)
            for j,b in enumerate(BLOCKS):
                for h in range(16):
                    y=exact[:,j,h];direct=z[np.arange(len(z)),np.arange(len(z)),j,h,0]
                    r=norm(y-direct)/max(norm(y),1.e-20)
                    row=dict(origin=origin,target=APPINDEX[1-g],block=b,head=h,condition=p,
                        reference_size=float(scales[g,j,h]),relative=r,observed=[float(y[J].mean()),float(y[test].mean())],
                        old_old=u[j,h].tolist(),new_new=v[j,h].tolist(),
                        means=M[:,j,h].T.tolist(),by_new=N.mean(0)[:,:,j,h].transpose(0,2,1).tolist(),
                        by_old=N.mean(1)[:,:,j,h].transpose(0,2,1).tolist())
                    out.append(row)
                    if (b,h) in PANEL and not p:
                        print(origin,b,h,'error %.4f'%r,'old new q k int',M[:5,j,h,0].round(3),'pre',M[:5,j,h,1].round(3),'within',np.round([u[j,h,0],v[j,h,0]],3))
    (WORK/'status-exchange.json').write_text(json.dumps(out,allow_nan=False))
def picture():
    R=read(WORK/'status-exchange.json');f,A=plt.subplots(2,3,figsize=(15.5,8.4),layout='constrained')
    labels=[f'{b} / {h}' for b,h in PANEL]
    for p in range(2):
        rows=[[r for r in R if (r['block'],r['head'])==site and r['condition']==p] for site in PANEL]
        Z=np.array([[r['means'] for r in t] for t in rows])
        X=np.arange(len(rows))
        a=A[p,0]
        n=['Matched selection','Wrong selection'][p]
        for j,ix in enumerate([0,1]):
            y=X+.35*(j-.5)
            v=Z[:,:,0,ix]
            a.bar(y,v.mean(1),width=.34,color=C[j],label=['Other old app','New apps'][j])
            a.scatter(np.repeat(y,2),v.ravel(),color='white',s=8,zorder=3)
        a.axhline(0,c='white',alpha=.4)
        a.set(title=n+'  ·  saved minus pending',ylabel='Projection in source-app units',xticks=X,xticklabels=labels)
        a.legend(fontsize=8,loc='upper right')
        a=A[p,1]
        for j,ix in enumerate([2,3]):
            y=X+.35*(j-.5)
            v=Z[:,:,0,ix]
            a.bar(y,v.mean(1),width=.34,color=C[j+2],label=['Query','Keys + values'][j])
            a.scatter(y,Z[:,:,1,ix].mean(1),color='white',marker='_',s=42,zorder=3)
        a.axhline(0,c='white',alpha=.4)
        a.set(title='New minus old  ·  mean of both paths',ylabel='Component of the change',xticks=X,xticklabels=labels)
        a.legend(loc='lower right',fontsize=8)
        a=A[p,2]
        scores=np.array([[[r['means'][0][3]-r['means'][0][2] for r in R if r['block']==b and r['condition']==p and r['head']==h] for h in range(16)] for b in BLOCKS]).mean(2)
        im=a.imshow(scores,aspect='auto',cmap='BrBG',vmin=-.68,vmax=.68)
        for b,h in PANEL:
            a.add_patch(plt.Rectangle((h-.47,BLOCKS.index(b)-.47),.94,.94,fill=False,lw=1.6,color='#224f9e'))
        a.set(yticks=range(4),yticklabels=BLOCKS,xticks=range(16),title='Bank term minus query term',xlabel='Head  ·  blue outlines mark the six examined')
        f.colorbar(im,ax=a,shrink=.86)
    f.suptitle('Where the status response weakens    /    reciprocal query and bank exchanges · 12 × 12 layout pairs in each of two folds',fontsize=15)
    f.text(.5,-.014,'Left dots mark each source direction. Middle ticks exclude the final token. Negative values on the right indicate a larger loss from the keys and values. Head outputs before the gate.',ha='center',fontsize=9.5)
    publish('status-exchange',f,dict(rows=R,measures=['old','new','Q','KV','interaction','query exchanged','bank exchanged'],domain=['all','preceding only'],phase=read(WORK/'status-phase.json')))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
