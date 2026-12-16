"""Evaluate paired contrasts and literal midpoints from other development applications."""
from .ffn_content import *
from .action_path import actual
from .livefig import records
import collections
APPS=['shelf','wires','stamp','studio']
PANELS=['shelf','wires','review shelf','review wires','all states','other goal','stamp','studio','reversed']
LABELS=['State','Wording','Strict only','Done − click','Action ID','Case']
def cache():
    meta=read(WORK/'command-linear.json')
    X=[]
    for r in meta:
        a,x,d=load(*r['location'])
        assert a['request']==r['request']
        X.append(x)
        r['lead']=actual(a,r['cond'])['word']
    assert len(meta)==336
    (WORK/'wording-rows.json').write_text(json.dumps(meta))
    np.savez(WORK/'wording.npz',X=np.stack(X))
def data():
    return read(WORK/'wording-rows.json'),np.load(WORK/'wording.npz')['X']
def dual(U,tol=1.e-9):
    # U = [h,2,d]. Each dual column gives zero on the other factor and one on its own.
    n=np.linalg.norm(U,axis=-1)
    V=U/np.maximum(n[...,None],1.e-20)
    c=(V[:,0]*V[:,1]).sum(-1)
    ok=(np.min(n,axis=1)>tol)&(abs(c)<1.-tol)
    Q=np.full_like(U,np.nan,dtype='f8')
    T=np.swapaxes(U[ok],1,2)
    Q[ok]=np.linalg.solve(U[ok]@T,U[ok])
    assert np.max(abs(Q[ok]@T-np.eye(2)))<1.e-5
    return Q,n,c,ok
def fit(D,X,sources):
    subset={t['layout']:t['app'] for t in D if t['group']=='review' and t['app'] in sources}
    cells={(t['layout'],t['group'],t['cond']):i for i,t in enumerate(D) if t['primary'] and t['group']!='new'}
    ix=np.array([[[cells[i,arm,k] for k in S] for arm in ['crossed','review']] for i in sorted(subset)])
    assert len(ix)==12*len(sources)
    Y=X[ix].mean(0,dtype='f8')
    clean=Y[:,0];error=Y[:,1:].mean(1)
    U=np.stack([(clean-error).mean(0),(Y[1]-Y[0]).mean(0)],1)
    Q,n,c,ok=dual(U)
    mid=np.stack([((clean+error)*.5).mean(0),Y.mean((0,1))],1)
    base=clean[0]-error[0]
    b=norm(base,axis=-1)
    z=base/np.maximum(b[:,None]**2,1.e-24)
    z[b<1.e-9]=np.nan
    P=np.concatenate([Q,z[:,None,:]],axis=1)
    centers=np.concatenate([mid,((clean+error)*.5)[0,:,None]],1)
    offset=(centers*P).sum(-1)
    return dict(P=P,U=U,n=n,cos=c,ok=ok,offset=offset)
def fits(D,X):
    shelf=fit(D,X,['shelf']);wires=fit(D,X,['wires']);both=fit(D,X,APPS[:2])
    return {'shelf':wires,'wires':shelf,'stamp':both,'studio':both}
def project(Y,F):
    return np.einsum('nhd,hkd->nhk',Y,F['P'])-F['offset']
def trials(D,Y):
    Z=Y.copy()
    results={}
    for name in PANELS:
        def accept(r):
            if name.startswith('review'):return r['group']=='review' and name.endswith(r['app'])
            if name in ['shelf','wires']:return r['group']=='crossed' and r['primary'] and r['app']==name
            if name in ['all states','other goal']:return r['group']=='crossed' and r['goal']==int(name=='other goal')
            if name=='reversed':return r['group']=='new' and r['goal']==1
            return r['group']=='new' and r['app']==name and r['goal']==0
        subset=[i for i,t in enumerate(D) if accept(t)]
        layout=sorted(set(D[i]['layout'] for i in subset))
        index={(D[i]['layout'],D[i]['cond']):i for i in subset}
        terms=S if len(index)==3*len(layout) else S+['both']
        idx=np.array([[index[j,k] for k in terms] for j in layout])
        assert idx.size==len(subset)
        W=Z[idx]
        gap=W[:,0]-W[:,1:].max(1)
        rank=gap>0
        zero=(W[:,0]>0)&(W[:,1:].max(1)<0)
        ok=np.isfinite(W).all(axis=(0,1))
        nt=lambda a:np.where(ok,a.sum(0),-1).tolist()
        results[name]=dict(layout=layout,idx=idx.tolist(),states=terms,rank=nt(rank),zero=nt(zero),valid=ok.tolist(),
            values=W[:,:,-1].tolist(),tone=nt((W>0).all(1) if 'review' in name else (W<0).all(1)))
    return results
def serialize(m):return [[None if not np.isfinite(x) else float(x) for x in r] for r in m]
def experiment():
    D,X=data()
    F=fits(D,X)
    Y=np.empty((*X.shape[:2],6),'f8')
    for app,b in F.items():
        ix=[i for i,r in enumerate(D) if r['app']==app]
        Y[ix,:,:3]=project(X[ix],b)
        Y[ix,:,3:]=X[ix].astype('f8')@rows()[[4,0,1]].T
        print(app,'first independent h',np.flatnonzero(b['ok'])[:1],'last norms',b['n'][-1],'cos',b['cos'][-1])
    t=trials(D,Y)
    for k,g in t.items():print(k,len(g['layout']),'rank',g['rank'][-1],'zero',g['zero'][-1],'tone',g['tone'][-1][1])
    factors={}
    for k,b in F.items():
        factors[k]=dict(norm=b['n'].tolist(),cos=b['cos'].tolist(),ok=b['ok'].tolist())
    (WORK/'wording-states.json').write_text(json.dumps(dict(panels=t,factors=factors),allow_nan=False))
    np.savez(WORK/'wording-coords.npz',Y=Y)
def response(V,F):
    # Each measured change in final HC can be expanded in the two estimates and its orthogonal residual.
    co=V@F['P'][-1,:2].T
    component=co[...,None]*F['U'][-1]
    rem=V-component.sum(-2)
    assert np.max(abs(rem@F['P'][-1,:2].T))<1.e-7
    pieces=np.concatenate((component,rem[...,None,:]),axis=-2)@rows().T
    assert np.allclose(pieces.sum(-2),V@rows().T,atol=1.e-6)
    return co,pieces
def samples():
    D,X=data();F=fits(D,X)
    out=[]
    def add(app,kind,V,**metadata):
        config=F[app];v=V.astype('f8')
        z,t=response(v,config)
        out.append(dict(app=app,kind=kind,**metadata,score=z.tolist(),parts=t.tolist(),total=t.sum(0).tolist(),
            rem_norm=float(norm(v-z@config['U'][-1])/max(norm(v),1.e-6))))
    lookup={(t['layout'],t['group'],t['cond']):j for j,t in enumerate(D) if t['primary'] and t['group']!='new'}
    for r in episodes('stock-dev'):
        i=r['id'];app=r['app']
        V=np.stack([[X[lookup[i,g,c],-1] for c in S] for g in ['crossed','review']]).astype('f8')
        move=V[:,0]-V[:,1:].mean(1)
        change=V[1]-V[0]
        for name,v in [('strict',move[0]),('reminder',move[1]),('state',move.mean(0)),('wording',change.mean(0)),
                       ('interaction',move[1]-move[0]),('word_clean',change[0]),('word_pending',change[1]),('word_wrong',change[2])]:
            add(app,name,v,layout=i)
    for arm in ['amp','bound','sham','address']:
        for r in records(arm):
            key=r['name']
            a,x,src=load('obs-pi' if r['new'] else 'features',key)
            b,y,dst=load('obs-'+arm,key)
            assert a['request']==b['request']==r['request']
            add(r['app'],arm,y[-1].astype('f8')-x[-1],layout=r['layout'],state=r['state'],key=key)
    axes=app_axes()
    A,B,desc=gather()
    for i,t in enumerate(desc):
        kind=t['kind'];app=t['app'];s=t['sign']
        args=dict(layout=t['layout'],sign=s,error=t['error'])
        add(app,kind,s*(B['v'][i].astype('f8')-A['v'][i]),**args)
        if kind in ('write79','write80','cut78','state77'):
            v=axes['shelf' if app=='wires' else 'wires'][0]
            a=A['y'][i].astype('f8')
            dy=B['y'][i]-a
            w=projection(dy,v)
            Z=np.stack([a,a+w,a+dy-w,a+dy])
            post=inject(B['h'][i],B['g'][i],Z)
            O=final(W(),post.reshape(-1,8192))[0].astype('f8')
            p,q,_=parts(*O)
            add(app,kind+'-ffn',s*(O[-1]-O[0]),**args)
            add(app,kind+'-axis',s*p,**args)
    (WORK/'wording-response.json').write_text(json.dumps(out,allow_nan=False))
def compact(R):
    r={'n':len(R),'layouts':len({(q['layout'],q['app']) for q in R})}
    for field in ['score','parts','total','rem_norm']:
        a=np.array([t[field] for t in R])
        r[field]=a.mean(0).tolist()
        r[field+'_pos']=(a>0).sum(0).tolist()
    return r
def summarize():
    R=read(WORK/'wording-response.json');out={}
    for kind in dict.fromkeys(t['kind'] for t in R):
        q=[t for t in R if t['kind']==kind]
        arms=['amp','bound','sham','address']
        if kind in arms:
            for c in S:out[kind+'-'+c]=compact([t for t in q if t['state']==c])
            t=out[kind+'-clean']
        else:
            for app in ['shelf','wires']:out[kind+'-'+app]=compact([t for t in q if t['app']==app])
            t=compact(q)
        out[kind]=compact(q)
        if kind in ['cut72','cut76','write75','word_clean','word_pending','word_wrong','gate73','gate77','state73','orth73','orth77']:continue
        print(kind+(' clean' if kind in arms else ''),np.round(t['score'],3).tolist(),t['score_pos'],'parts',np.round(np.array(t['parts'])[:,:2],2).tolist(),'rem norm',round(t['rem_norm'],3))
    (WORK/'wording-summary.json').write_text(json.dumps(out,allow_nan=False))
C=['#6de4c8','#ffba73','#cb98ff','#ff8196','#74c0ff']
def picture():
    d=read(WORK/'wording-states.json');T=d['panels']
    f,A=plt.subplots(2,3,figsize=(15.7,8.8),layout='constrained')
    sets=[['shelf','wires'],['review shelf','review wires'],['stamp','studio']]
    for a,items,title in zip(A[0],sets,['Original instructions','Wording control','New apps  ·  original instructions']):
        for i,key in enumerate(items):
            t=T[key];z=np.array(t['values'])
            for j,name in enumerate(t['states']):
                a.scatter(*z[:,j,:2].T,color=C[j],marker=['o','^'][i],s=36,alpha=.84,label=['Saved, matched','Pending','Wrong, saved','Wrong, pending'][j] if i==0 else None)
        a.axvline(0,c='white',alpha=.54);a.axhline(0,c='white',alpha=.54)
        a.grid(alpha=.1)
        a.set(title=title,xlim=(-1.2,1.2),ylim=(-1.,1.1),xlabel='State   ·   clean →',ylabel='Wording   ·   reminder →')
        a.text(.03,.96 if a is not A[0,1] else .10,'●  '+items[0].replace('review ','').title()+'      ▲  '+items[1].replace('review ','').title(),va='top',transform=a.transAxes,fontsize=9)
        if a is A[0,2]:a.legend(fontsize=8.7,ncol=2,loc='upper center',bbox_to_anchor=(.5,.87))
    for a,field,title in zip(A[1,:2],['rank','zero'],['Does clean rank first?','Does the fixed midpoint separate all?']):
        for i,items in enumerate(sets):
            N=sum(len(T[t]['layout']) for t in items)
            v=sum(np.array(T[t][field])[:,0] for t in items)
            a.plot(np.arange(1,81),100*v[1:]/N,color=C[i],lw=1.6,label=['Old strict','Reminder','New strict'][i]+f'   {v[-1]}/{N}')
        for x in [31,47,63,79]:a.axvline(x,c='white',alpha=.18)
        a.set(title=title,xlabel='Read after update   ·   h',ylabel='Layouts (%)',xlim=(0,81),ylim=(-3,105))
        a.legend(loc='lower right',fontsize=8.3)
    a=A[1,2];labels=['Old strict','Reminder','Other goal','New strict','Reversed']
    for j,channel in enumerate([0,2,3]):
        counts=[]
        for items in [*sets[:2],['other goal'],sets[2],['reversed']]:
            v=sum(T[t]['zero'][-1][channel] for t in items);n=sum(len(T[t]['layout']) for t in items)
            counts.append(100*v/n)
        y=np.arange(len(labels))+.25*(j-1)
        a.barh(y,counts,color=C[j],height=.23,label=['State','Strict-only','done − click'][j])
    a.set(yticks=range(5),yticklabels=labels,xlabel='Layouts (%)  ·  final read',title='Separation at zero',xlim=(0,108),ylim=(4.5,-.5))
    a.legend(fontsize=8,loc='lower right')
    f.suptitle('Saved decision and wording   /   paired mean differences in the final read · axes learned in the other app',fontsize=15)
    f.text(.5,-.013,'Midpoints fixed on source layouts. New and reversed use both original apps. A point at +1 is one training contrast right of the origin. Old strict and reminder have three states, others four.',ha='center',fontsize=9)
    publish('wording-plane',f,dict(**d,channels=LABELS))
def moves():
    t=read(WORK/'wording-summary.json')
    keys=['strict','reminder','wording','interaction','cut78','write73','write77','write79','write80','write79-ffn','write79-axis','write80-axis','state77','gate77','head73','orth73','head77','orth77','amp-clean','bound-clean','sham-clean','address-clean']
    labels=['State, strict','State, reminder','Wording','Interaction','Whole h78','GDN 36','GDN 38','Attention 39','FFN 39','FFN after attn','Its mean axis','FFN mean axis','State 38','Gate 38','36 / 9','Random 36','38 / 12','Random 38','Amp','Bound','Sham','Address']
    f,A=plt.subplots(1,3,figsize=(15.2,9.6),layout='constrained')
    y=np.arange(len(keys))
    for i,a in enumerate(A):
        for k in (3.5,8.5,11.5,17.5):a.axhline(k,c='white',alpha=.3,ls='--',lw=.7)
        a.axvline(0,color='white',alpha=.52)
        a.set(yticks=y,yticklabels=labels if i==0 else [],ylim=(len(keys)-.5,-.6))
        if i==0:
            for j in range(2):
                z=[t[k]['score'][j] for k in keys]
                a.barh(y+.29*(j-.5),z,color=C[j],height=.28,label=['State','Wording'][j])
            a.legend(loc='lower right');a.set(title='Observed final-read shift',xlabel='In other-app contrast units')
        else:
            z=np.stack([t[k]['parts'] for k in keys])[:,:,i-1]
            neg=np.zeros(len(y));pos=neg.copy()
            for j,val in enumerate(z.T):
                a.barh(y,val,left=np.where(val>=0,pos,neg),color=C[j],height=.57,label=['State','Wording','Remainder'][j])
                neg+=np.minimum(0,val);pos+=np.maximum(0,val)
            a.scatter(z.sum(1),y,marker='|',s=103,color='white',label='Total',zorder=3)
            a.set(title=['Action identity','Lowercase'][i-1],xlabel='Signed change  ·  logits')
            a.legend(loc='lower right',fontsize=8.5)
    f.suptitle('What reaches the output   /   24 natural layouts · reciprocal swaps on 12 or 8 · 4 clean inputs per edit',fontsize=15)
    f.text(.5,-.013,'State is matched saved minus mean error. Wording is reminder minus strict. Reciprocal changes oriented toward matched saved. Last four rows are observed edit minus Pi.',ha='center',fontsize=9.7)
    publish('wording-response',f,dict(summary=t,rows=read(WORK/'wording-response.json'),keys=keys,labels=labels,logits=COORDS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
