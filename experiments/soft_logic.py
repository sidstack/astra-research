"""Discrete expansion of the interaction in attention when key and value inputs are additive."""
from .factor_attention import *
from .signed_attention import support,REGIONS
M=2*SELECTION
T=2*SAVED
PANEL=SELECT[4:]
TERMS3=['Softmax','Match K × saved V','Saved K × match V']
ABLATE=['All terms','Erase K match','Erase K saved','Erase V match','Erase V saved']
def probabilities(q,k):
    # Average the four reads with a constant query across each bank contrast.
    # Softmax must be applied separately for each input bank.
    r=np.einsum('id,jtd->ijt',q,k)*q.shape[-1]**-.5
    a=np.exp(r-r.max(-1,keepdims=True))
    return (a/a.sum(-1,keepdims=True)).mean(0)
def erase(x,f):
    return x-f.reshape((4,)+(1,)*(x.ndim-1))*np.tensordot(f/4,x,axes=1)
def factorize(q,k,v):
    K=without(k);V=without(v)
    p=probabilities(q,K)
    total=lambda a,b:np.einsum('j,jt,jt',C,a,b)
    ans=total(p,V)
    y0=(p*V).sum(-1).mean()
    by_token=np.stack([(C@p)*(V.mean(0)-y0), (M@p)*(T@V)*.25,(T@p)*(M@V)*.25])
    er=np.array([ans,total(probabilities(q,erase(K,M)),V),total(probabilities(q,erase(K,T)),V),total(p,erase(V,M)),total(p,erase(V,T))])
    assert abs(by_token.sum()-ans)<1.e-9
    # Removing a key feature changes even the other feature's mean slope through softmax.
    for j,(axis,other) in enumerate(((M,T),(T,M))):
        z=probabilities(q,erase(K,axis))
        assert np.allclose(axis@z,0,atol=1e-10)
        assert np.isclose(er[j+1],.25*(other@z)@(axis@V),rtol=1.e-7,atol=1.e-9)
    assert np.allclose(er[3:],ans-by_token.sum(1)[[2,1]],rtol=1.e-7,atol=1.e-9)
    return by_token,er
def run():
    eig=axes()[2];allrows=[];meta=archived();old=np.load(FOLDER/'factor.npz')['scores']
    for i,ts in enumerate(cache_rows()):
        geometry=support(meta[ordered()[4*i]],ts[0])
        for k,heads in PANEL:
            l=(k-3)//4
            for h in heads:
                g=h//8
                Q=np.stack([t[32,l].reshape(16,256)[h] for t in ts]).astype('f8')
                K=quant(np.stack([t[30,l].reshape(-1,2,256)[:,g] for t in ts])).astype('f8')
                Y=quant(np.stack([t[31,l].reshape(-1,2,256)[:,g] for t in ts])).astype('f8')
                v=Y@eig[l,h]
                token,er=factorize(Q,K,v)
                assert np.allclose(er[0],old[i,l,h,3],rtol=1e-7,atol=1e-9)
                terms=token@geometry.T
                allrows.append(dict(block=k,head=h,layout=i,app=meta[ordered()[4*i]]['app'],terms=terms.tolist(),ablations=er.tolist(),
                       tokenabs=(abs(token)@geometry.T).tolist(),observed=float(old[i,l,h].sum()),query_digest=sha(Q.tobytes())))
    assert len(allrows)==84
    (FOLDER/'logic.json').write_text(json.dumps(allrows));draw()
def draw():
    rows=read(FOLDER/'logic.json')
    f,ax=plt.subplots(2,2,figsize=(15.5,9),layout='constrained')
    summary=[];labels=[]
    for j,(k,heads) in enumerate(PANEL):
        name=str(k)+' / '+','.join(map(str,heads));labels.append(name)
        vals=[s for s in rows if s['block']==k and s['head'] in heads]
        assert all(s['layout']==t//len(heads) for t,s in enumerate(vals))
        D=np.stack([s['terms'] for s in vals]).reshape(12,len(heads),3,5).mean(1)
        E=np.array([s['ablations'] for s in vals]).reshape(12,len(heads),5).mean(1)
        S=D.sum(2)
        v=S.mean(0)
        print(name,'mean',np.round(v,4),'by-app',np.round(S.reshape(6,2,3).mean(0),3).tolist(),
             'positive',list(map(int,(S>0).sum(0))),'ablate',np.round(E.mean(0),3))
        print('by region',np.round(D.mean(0),3).tolist())
        rec=dict(name=name,region=D.tolist(),by_term=S.tolist(),erase=E.tolist(),means=v.tolist(),signs=(S>0).sum(0).tolist())
        summary.append(rec)
        for r,c in enumerate(['#af9aed','#71d9c1','#ffae6a']):
            a=ax[0,0];a.bar(j+(r-1)*.23,v[r],width=.21,color=c,label=TERMS3[r] if j==0 else None)
        a=ax[0,1];a.plot(range(5),E.mean(0),marker='o',label=name,lw=1.8,color=['#81c8e4','#db98e8','#76e2b0','#eeaf71'][j])
    for a in ax[0]:a.axhline(0,color='white',lw=.7,alpha=.7)
    a=ax[0,0];a.set(xticks=range(4),xticklabels=labels,title='Interaction created from additive inputs',ylabel='Contribution to output projection')
    a.legend(ncols=3,fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.08))
    a=ax[0,1];a.set(xticks=range(5),xticklabels=ABLATE,title='Hold query fixed and remove one feature',ylabel='Mean interaction');a.legend(ncols=4,fontsize=9,loc='lower center',bbox_to_anchor=(.5,1.08))
    for j,ix in enumerate([0,2]):
        r=summary[ix];d=np.array(r['region']);means=d.mean(0)
        p=ax[1,j];z=np.max(abs(means));p.imshow(means,aspect='auto',vmin=-z,vmax=z,cmap='BrBG')
        for a,b in np.ndindex(means.shape):
            val=means[a,b]
            p.text(b,a,f'{val:+.3f}',ha='center',va='center',color='white' if abs(val)>.55*z else '#0c1521',fontsize=9)
        p.set(xticks=range(5),xticklabels=REGIONS,yticks=range(3),yticklabels=TERMS3,
              title=r['name']+'   ·   positional contributions')
    publish('softmax-logic',f,dict(summary=summary,samples=rows,terms=TERMS3,regions=REGIONS,erase=ABLATE))
if __name__=='__main__':run()
