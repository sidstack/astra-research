"""Response of fixed and per-case weight functionals under actual last-state exchanges."""
from .command_linear import *
from .command_end_figures import NAMES
from .command_figures import ROUTES,TAGS
def changes(record,x,y):
    # Scalar decomposition on head 39/3 with the original keys held fixed.
    P=record['L'];z=record['A'][3]
    T=frozen()
    A=T['A'][3];M=T['L'][3]
    q=np.stack([codes(k.reshape(-1,128)) for k in (x,y)])
    p=q@query_W()[3].T;B=roundbf(p).astype('f8')
    v=1./np.sqrt(np.mean(B*B,1)+1.e-6)
    t=np.stack([x,y]).astype('f8')
    pre=t@P;Z=B@z
    step=lambda k:float(k[1]-k[0])
    direct=step(pre)*v.mean()
    scale=pre.mean()*step(v)
    enc=step((p@z-pre)*v)
    bf=step(((B-p)@z)*v)
    c=step(Z*v)
    assert abs(direct+scale+enc+bf-c)<.0001
    acts=[c,direct,scale,enc,bf,step(t@M)*v.mean(),step((B@A)*v),step((t@M)*v)]
    return np.array(acts)
@lru_cache(None)
def frozen():
    return dict(np.load(WORK/'command-fixed.npz'))
def compute_effects():
    D,T=dataset()
    ix={(r['layout'],r['cond']):i for i,r in enumerate(D) if r['group']=='crossed' and r['primary']}
    data=read(WORK/'command-route.json')
    out=[]
    records={(folder,r['case'],r['condition'],r['donor'],r.get('kind','') if folder=='late-evidence' else
              ('control' if r['condition']==r['donor'] else (r.get('kind',r.get('factor'))+str(r['params'][1])))):r
             for folder in ('late-evidence','valpair','memoryswap') for r in read(WORK/'plans'/folder/'plan.json')}
    for r in data:
        study=r['study'];k=r['kind'];i=r['layout'];c=r['source']
        if k in ('control','self'):continue
        row=ix[i,c];p=records[study,i,c,r['donor'],k]
        a,x,d=load(study,p['tag'])
        assert a['request']==D[row]['request'] and p['sha']==a['donor']
        answer=r['sign']*changes({k:T[k][row] for k in ['L','A']},T['x'][row],x[78])
        out.append(dict(layout=i,c=c,k=k,arm=study,direction=r['sign'],actual=r['query'][3],effect=r['actual'][3][0],score=answer.tolist()))
    assert len(out)==544
    (WORK/'command-response.json').write_text(json.dumps(out))
def report():
    raw=read(WORK/'command-response.json')
    for k in ROUTES:
        x=[r for r in raw if r['k']==k];Y=np.stack([r['score'] for r in x])
        u=np.array([r['actual'] for r in x])
        print(k,round(u.mean(),3),np.round(Y.mean(0)[:7],3),'cos',round(cosine(u,Y[:,6]),4),'max e',round(abs(u-Y[:,0]).max(),4))
def draw():
    rows=read(WORK/'command-response.json')
    f,A=plt.subplots(1,3,figsize=(15,6),layout='constrained',width_ratios=[1,1,1.18])
    for j,k in enumerate(['state77','head77','cut78','head73','orth77']):
        t=[r for r in rows if r['k']==k]
        for a,ix in zip(A[:2],[6,1]):
            a.scatter([r['actual'] for r in t],[r['score'][ix] for r in t],s=16,alpha=.8,color=palette[j],label=TAGS[ROUTES.index(k)])
    for a,title in zip(A[:2],['Fixed Shelf key contrast','Unnormalized input change only']):
        l=min(a.get_xlim()[0],a.get_ylim()[0]);u=max(a.get_xlim()[1],a.get_ylim()[1])
        a.plot([l,u],[l,u],'--',c='white',alpha=.5)
        a.set(ylim=(l,u),xlim=(l,u),xlabel='Conditional change in log ratio',ylabel='Weight projection',title=title)
    A[0].legend(loc='lower right',fontsize=8)
    a=A[2];M=[]
    for k in ROUTES:
        a0=[r for r in rows if r['k']==k];z=np.array([r['score'] for r in a0]);y=np.array([r['actual'] for r in a0])
        M.append([abs(z[:,2]).mean(),abs(z[:,3]).mean(),abs(z[:,4]).mean(),abs(y-z[:,0]).mean()])
    m=np.array(M)
    fig=a.imshow(m,aspect='auto',vmin=0,cmap='magma')
    for (i,j),x in np.ndenumerate(m):
        a.text(j,i,f'{x:.3f}',color='white' if x<.68*m.max() else '#102235',ha='center',va='center',fontsize=8)
    a.set(xticks=range(4),xticklabels=['RMS','INT8','BF16','Residual'],yticks=range(len(TAGS)),yticklabels=TAGS,title='Mean absolute contributions')
    f.suptitle('The late query    /    functional response to recorded swaps  ·  fixed prior keys, 544 directional comparisons')
    publish('command-response',f,dict(rows=rows,magnitude=M,order=TAGS))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
