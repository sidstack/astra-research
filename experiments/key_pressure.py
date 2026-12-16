"""Finite effects of the measured addressing direction before and after normalization."""
from .weightpath import *
from .interaction import origin
from tools.studio import publish,plt
from collections import Counter
KEYS=['Projected','RMS','Cache']
REG=['Target','Foil','Other image','Prefix','Suffix']
def families():
    boxes=read(P/'binding/boxes.json')
    for r in read(P/'binding/rows.json'):
        yield dict(key=origin(r),boxes=boxes[r['i']][:2],target=r['q'],layout=r['i'],app=r['app'],order=0,
             goal=r['q'],wrong=int(r['q']!=r['s']),saved=r['b'])
    for i,r in enumerate(read(WORK/'replication/manifest.json')):
        field=r['target']
        for j in range(len(set(r['request']))):
            yield dict(key=['newroles',f'{i}-{j}'],boxes=r['geometry'][field],target=r['goal'][field],layout=r['layout'],app=r['app'],
                 order=j,goal=None,wrong=r['wrong'],saved=r['saved'])

def normalized(logits):
    s=logits-logits.max(-1,keepdims=True)
    z=s-np.log(np.exp(s).sum(-1,keepdims=True))
    return z,np.exp(z)

def divide(s,changes,a):
    """Exact split by raw logit increment, using the logarithmic mean of endpoint probabilities."""
    x,p=normalized(s);z,r=normalized(s+changes.sum(0))
    L=np.divide(r-p,z-x,out=(p+r)*.5,where=abs(z-x)>1.e-7)
    terms=L*(a-(L@a/L.sum(-1))[:,None])*changes
    assert np.allclose(terms.sum((0,2)),(r-p)@a,atol=1.e-10)
    return p,r,terms

def one(key,boxes,target,**rest):
    a,x,t=load(*key)
    q=t[32,5].reshape(16,256)[:8].astype('f8')
    kk=t[30,5].reshape(-1,2,256);k=kk[:,0].astype('f8')
    _,_,g,u=keyweights();g=g.astype('f8')
    im,m=masks(t,boxes);m=m.astype('f8')
    raw=k[:,64:]/g[64:]
    coeff=raw@u
    reader=q[:,64:]@(u*g[64:])/16
    s0=q@k.T/16
    projection=reader[:,None]*coeff[None,:]
    factor=(1+3*coeff**2/256)**-.5
    denom=(s0+projection)*(factor[None,:]-1)
    s=q@quant(kk)[:,0].astype('f8').T/16
    end=q@quant(ideal_keys(kk))[:,0].astype('f8').T/16
    residue=end-s-projection-denom
    goal=m[target];foils=(m.sum(0)-goal)/(len(m)-1)
    atext=np.zeros(len(k));atext[im]=goal-foils
    # Fractional boundary cells belong to the three disjoint-by-area image region aggregates.
    regions=np.zeros((len(k),5));regions[im,0]=goal;regions[im,1]=m.sum(0)-goal
    regions[im,2]=1-m.sum(0);regions[:im[0],3]=1;regions[im[-1]+1:,4]=1
    assert np.allclose(regions.sum(1),1) and regions.min()>-1.e-6
    comps=np.stack([projection,denom,residue])
    p,r,terms=divide(s,comps,atext)
    net=(p@atext)*100;change=(r-p)@atext*100
    signal=float(coeff[im]@(goal/goal.sum()-foils/foils.sum()))
    reduction=terms@regions*100
    assert np.allclose(change,reduction.sum((0,2)))
    return dict(**rest,key=key,request=a['request'],diff=signal,q=reader.tolist(),direct_score=(signal*reader).tolist(),
          mass=net.tolist(),change=change.tolist(),terms=reduction.tolist(),
          alignment=(reader/np.linalg.norm(q[:,64:]*g[64:],axis=1)*16).tolist())

def run():
    rows=[one(**v) for v in families()]
    assert len(rows)==len(set(r['request'] for r in rows))==264
    M=read(PROG/'obs-address.json')['rows']
    for t in M:
        q,=[r for r in rows if r['request']==t['request']]
        ref=t['attention']
        assert np.allclose(q['change'],(np.array(ref['ideal']['net'])-ref['baseline']['net'])[:8]*100,atol=2.e-5)
    (PROG/'pressure.json').write_text(json.dumps(rows))


def view():
    path=PROG/'pressure.json';rows=read(path);names=['shelf','wires','stamp','studio','reverse']
    labels=['Shelf','Wires','Stamp','Studio','Studio\nreversed']
    f,axes=plt.subplots(2,2,figsize=(15.6,9),layout='constrained')
    palette=['#ebb374','#71e3c1','#9e9df6','#f88083','#75bcec']
    H=[0,4];stats=[]
    for j,app in enumerate(names):
        r=[v for v in rows if (app==v['app'] and not v['order']) or (app=='reverse' and v['order'])]
        ids=sorted(set(v['layout'] for v in r))
        def avg(k):return np.array([np.array([v[k] for v in r if v['layout']==i]).mean(0) for i in ids])
        a=avg('diff');q=avg('q');mass=avg('mass');change=avg('change');parts=avg('terms')
        assert np.allclose(parts.sum((1,3)),change)
        x=parts[:,:,H].mean(2)
        signal=x.sum(2);place=x.sum(1);delta=signal.sum(1)
        print(app,len(ids),'positive t',int((a>0).sum()),'negative align',np.sum(q[:,H]<0,0),'negative impact',int(sum(delta<0)),
              'mean',np.round(signal.mean(0),4),'total',round(float(delta.mean()),4))
        detail=dict(name=app,layouts=ids,feature=a.tolist(),query=q.tolist(),mass=mass.tolist(),
           change=change.tolist(),selected=signal.tolist(),region=place.tolist(),
           cases=len(r),positive_in_cases=sum(v['diff']>0 for v in r),
           negative_in_cases=int(sum(np.mean(np.array(v['change'])[H])<0 for v in r)))
        stats.append(detail)
        p=axes[0,0];p.scatter(a,delta,s=49,label=labels[j].replace('\n',' '),facecolor=palette[j],alpha=.84)
        p=axes[0,1]
        for k,y in enumerate(q[:,H].T):
            x=j+(k-.5)*.35
            p.scatter(x+np.linspace(-.085,.085,len(y)),y,s=18,color=palette[k],alpha=.65)
            p.plot([x-.12,x+.12],[y.mean()]*2,c=palette[k],lw=3,label=f'Head {H[k]}' if j==0 else None)
        for k,v in enumerate(signal.mean(0)):
            axes[1,0].bar(j+(k-1)*.225,v,.21,color=palette[k],label=KEYS[k] if j==0 else None)
        axes[1,0].scatter(j,delta.mean(),s=43,color='white',marker='D',label='Net' if j==0 else None,zorder=4)
        for k,v in enumerate(place.mean(0)):
            axes[1,1].bar(j+(k-2)*.16,v,.155,color=palette[k],label=REG[k] if j==0 else None)
    for j,p in enumerate(axes.flat):
        p.axhline(0,c='#d7e0e8',alpha=.7,lw=.65)
        if j:p.set(xticks=range(5),xticklabels=labels)
        p.legend(fontsize=8,ncols=[3,2,4,3][j],loc='best')
    axes[0,0].set(xlabel='Key feature   ·   target − alternatives, area means',ylabel='Ideal Δ target preference   ·   pp',
       title='One point per layout  /  reversed order shares layouts')
    axes[0,1].set(ylabel='Score per feature unit',title='Read coefficient depends on the consuming query')
    axes[1,0].set(ylabel='Mean effect on preference   ·   pp',title='Normalization redirects the predicted gain')
    axes[1,1].set(ylabel='Mean effect on preference   ·   pp',title='Target loss exceeds compensating shifts')
    f.suptitle('B23   /   fixed key edit simulated at the original queries of heads 0 and 4')
    publish('key-pressure',f,dict(source=sha(path.read_bytes()),arms=stats,components=KEYS,regions=REG))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
