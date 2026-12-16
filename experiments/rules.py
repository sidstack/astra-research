"""What would also solve each development scene? Compare observed decisions, exposures and geometry."""
from .frames import panels,predictions,load_run,head,load,WORK,read,sha
from .axis import ARMS
from .gate_figures import plt,publish,palette
from .digit_channel import centers
from .transfer_angle import directions,compass_masks,masks
from .attention import quant
from collections import Counter
from functools import lru_cache
import numpy as np,json,sys

def rule(r):
    f=r['f'];ans=r['label'];z=dict(correct=[ans])
    if f=='depth3':
        for name in ['near','far','lowtop','hightop','tall','short']:
            if name in ('tall','short') and len(set(r['height']))<4:continue
            z[name]=[r[name]]
        z['left']=[r['labels'][0]];z['right']=[r['labels'][3]]
        assert r['labels'][r['distance'].index(3)]==ans
    if f=='depth':
        z['highest']=[r['hightop']];z['lowest_base']=[r['lowbase']]
        assert r['height'].index(4)==ans
    if f in ['simulation','route']:
        last=r['seq'][-1] if f=='simulation' else r['slot']
        pos=centers(r)
        vectors=np.array([[1,0],[0,1],[-1,0],[0,-1]])
        d=pos-pos.mean(0)
        choice=int((d@vectors[last]).argmax())
        assert choice==ans and np.allclose(d[choice],vectors[last]*r.get('step',98))
        z['last_command']=[choice]
        if f=='simulation':
            z['first']=[r['labels'][r['seq'][0]]];z['second']=[r['labels'][r['seq'][1]]]
        else:
            start=r['start_cmd']
            z['first']=[r['labels'][start]];z['penultimate']=[r['labels'][(start-1)%4]]
            assert np.array_equal(vectors.sum(0),[0,0])
        z['opposite']=[r['labels'][(last+2)%4]]
    if f in ['occlusion','rotate']:
        z.update(turned=[r['alternatives'][0]],copy=[r['alternatives'][1]],inverse=[r['alternatives'][2]],half=[r['alternatives'][3]])
    if f in ['spatial','abstraction']:
        z.update(copy=[r['start_option']],inverse=[r['inverse']])
    if f=='tracking':
        dist=np.array([min((t-r['source'])%8,(r['source']-t)%8) for t in r['final']])
        assert np.array_equal(np.sort(dist),[1,1,3,3])
        z['nearest']=[l for l,d in zip(r['labels'],dist) if d==1];z['reverse']=[r['reverse']]
        assert set(z['nearest']).isdisjoint([r['reverse'],ans])
    if f=='relation':
        z['missing']=[r['missing']]
        for k,j in enumerate(r['examples']):z['row'+str(k)]=[j]
        z['shown']=r['examples']
        assert sorted([r['missing']]+r['examples'])==list(range(4))
    if f=='texture':
        z['turned0']=[int(r['labels'][0])]
    return z
def tags(ds):
    if ds=='repeat':return ['stock-repeat','refbase-repeat']+['top-'+a+'-repeat' for a in ['patch_high','gain_low','swap_early']]+['check-address-repeat']
    if ds=='bridge0':return ['pi-bridge0']
    return ['stock-'+ds,'refbase-'+ds]+(['pi-bridge-deep'] if ds=='bridge1' else ['pi-high','pi-extended'])+['scr-'+a+'-'+ds for a in ARMS]
def summary(outcomes):
    groups=sorted(set(r['group'] for r in outcomes))
    same=[];correct=[]
    for g in groups:
        m=[r for r in outcomes if r['group']==g]
        assert sorted(r['label'] for r in m)==list(range(4))
        same.append(len(set(a['pred'] for a in m)))
        correct.append(sum(t['pred']==t['label'] for t in m))
    labels=sorted(set(k for r in outcomes for k in r['rules']))
    hits={}
    for tag in labels:
        rows=[r for r in outcomes if tag in r['rules']]
        subset=[r for r in rows if r['label'] not in r['rules'][tag]]
        def scores(R):return [sum(t['pred'] in t['rules'][tag] for t in R),sum(t['pred']==t['label'] for t in R),len(R)]
        hits[tag]=dict(matches=scores(rows),disagreement=scores(subset))
    return dict(n=len(outcomes),distinct=same,hits=hits,success=correct,tot=sum(correct),constant=same.count(1),
        valid=sum(r['pred'] is not None for r in outcomes),choices=[sum(r['pred']==j for r in outcomes) for j in range(4)])
def run():
    results=[]
    for ds,cases in panels().items():
        for name in tags(ds):
            pred=predictions(name)
            for f in sorted(set(r['f'] for r in cases)):
                out=[]
                for r in cases:
                    if r['f']!=f:continue
                    label=pred[r['key']]
                    z=dict(group=r['group'],key=r['key'],label=r['label'],pred=label,rules=rule(r))
                    if f in ('tracking','occlusion','rotate'):z.update(source=r['source'],destination=r['destination'],sign=r['sign'])
                    if f=='tracking' and label in r['labels']:
                        theta=r['final'][r['labels'].index(label)]
                        z.update(bearing=theta,deviation=((theta-r['source'])*r['sign'])%8)
                    out.append(z)
                result=summary(out)
                if f in ('tracking','occlusion','rotate'):
                    result['sign']={str(k):summary([x for x in out if x['sign']==k]) for k in set(x['sign'] for x in out)}
                results.append(dict(ds=ds,run=name,task=f,data=out,**result))
    (WORK/'shortcut.json').write_text(json.dumps(results))
@lru_cache(None)
def shortcuts():return read(WORK/'shortcut.json')
def find(tag,f):
    t,=[r for r in shortcuts() if r['task']==f and r['run']==tag]
    return t
def report():
    for f,ds in [('depth3','bridge1'),('depth','repeat'),('occlusion','bridge1'),('tracking','repeat'),('relation','bridge1'),('simulation','repeat'),('route','bridge1'),('spatial','repeat'),('abstraction','repeat')]:
        t=find(tags(ds)[0],f)
        print(f,t['tot'],t['choices'],t['constant'],{k:(v['matches'][0],v['disagreement']) for k,v in t['hits'].items() if k!='correct'})
    for f in ['occlusion','tracking','rotate']:
        for ds in (['compass','repeat'] if f=='tracking' else ['bridge1','bridge0']):
            t=find(tags(ds)[0],f)
            print(f,ds,[(k,u['tot'],u['n']) for k,u in t['sign'].items()])
def field(r,w):
    folder=['att-','confirm-'][int(r['group'].split('-')[1])]+('compass' if r['f']=='depth' else 'bridge1')
    a,x,d=load(folder,r['i'])
    assert a['ref'][1]==r['key']
    pos=centers(r);boxes=[[x-25,y-25,50,50] for x,y in pos]
    im,M=(compass_masks if r['f']=='depth' else masks)(d,boxes)
    u=M/M.sum(1,keepdims=True)
    return np.stack([u@(quant(d[30,k][im].reshape(-1,2,256)).reshape(-1,512)@w[k]) for k in range(10)])
def regress(t,pred):
    # scores [quartet,read,digit], two literal world coordinates
    rows=[]
    for r in t:
        u=[r['labels'].index(j) for j in range(4)] if r['f']=='depth3' else list(range(4))
        X=np.array([r[k] for k in (['distance','height','top'] if r['f']=='depth3' else ['bases','height','top'])],float).T[u]
        rows.append(X)
    X=np.stack(rows)
    def center(z):return z-z.mean(0,keepdims=True)-z.mean(1,keepdims=True)+z.mean((0,1),keepdims=True)
    Y=pred.transpose(0,2,1);V=center(Y)
    target=np.eye(4)
    assert [r['label'] for r in t]==list(range(4))
    group={}
    for k in ('raw','balanced'):
        feature=(X-X.mean(1,keepdims=True)) if k=='raw' else center(X)
        U=(Y-Y.mean(1,keepdims=True)) if k=='raw' else V
        A=feature.reshape(16,3);B=U.reshape(16,-1)
        ns=np.linalg.norm(A,axis=0)
        Z=A/np.maximum(ns,1.e-9)[None]
        Bn=B/np.maximum(np.linalg.norm(B,axis=0),1.e-9)
        beta=np.linalg.lstsq(Z[:,:2],Bn,rcond=None)[0]
        corr=Z.T@Bn
        score=U.transpose(0,2,1);idx=score.argmax(2)
        count=np.sum(idx==np.arange(4)[:,None],0)
        margin=np.einsum('ij,ihj->h',target-.25,score)/3
        group[k]=dict(coefficient=beta.tolist(),cosine=corr.tolist(),r2=np.sum((Z[:,:2]@beta)**2,0).tolist(),
                     rank=int(np.linalg.matrix_rank(Z[:,:2])),hits=count.tolist(),labels=idx[:,-1].tolist(),gap=margin.tolist())
    return dict(coords=X.tolist(),**group)
def geometry():
    results=[];w=directions()
    for ds,f,s in [('compass','depth','c'),('bridge1','depth3','b')]:
        t=[r for r in panels()[ds] if r['f']==f]
        for j,g in enumerate(sorted(set(r['group'] for r in t))):
            cases=sorted([r for r in t if r['group']==g],key=lambda t:t['label'])
            for tag in ('flow-','baseflow-','desktop'):
                if tag=='desktop':
                    if j>1:continue
                    P=np.stack([field(r,w) for r in cases])
                else:
                    p=[]
                    for r in cases:
                        a,x,d=load(tag+s,r['i'])
                        z=x.astype('f8')@head().T
                        assert a['ref']==[ds,r['key']] and a['pred']==int(z[-1].argmax())
                        p.append(z)
                    P=np.stack(p)
                results.append(dict(group=g,task=f,signal=tag,**regress(cases,P)))
    (WORK/'depth-roles.json').write_text(json.dumps(results))
    for r in results:
        a=r['raw'];z=r['balanced']
        print(r['group'],r['signal'],a['hits'][-1],z['hits'][-1],np.round(np.array(z['coefficient'])[:,-1],2),np.round(np.array(z['cosine'])[:,-1],2))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
