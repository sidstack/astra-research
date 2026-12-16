"""Observe a local mismatch and a reference-free paired comparison in the same representations."""
import json,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image
from .frames import panels,predictions,head,load,WORK,read,sha
from .attention import quant
from .weightpath import masks
from .transfer_angle import compass_masks
from .intervene import mask
from .axis import ARMS
from .recurrent import relative,cosine
from .gate_figures import palette
from tools.studio import publish,plt
NAMES=['verification','audit']
TITLES=['Dense 3 × 3 glyphs','Disk grids']
FIELDS=['Merger']+[f'{s}{b}' for b in range(3,40,4) for s in 'KV']
TREAT=['self','exact','local','outside','far','whole']+['h'+str(x) for x in [0,8,16,24,32,40,48,56,64,72,78]]
def layout(ds):
    f=NAMES[int(ds.startswith('bridge'))]
    R=sorted([t for t in panels()[ds] if t['f']==f],key=lambda t:(t['group'],t['label']))
    assert len(R)%4==0 and [t['label'] for t in R]==list(range(4))*(len(R)//4)
    return [R[i:i+4] for i in range(0,len(R),4)]
def img(ds,r):
    p=WORK/'scenes'/ds/(r['key']+'.png')
    assert sha(p.read_bytes())==r['key']
    return np.array(Image.open(p).convert('RGB'))
def coords(f):
    if f=='verification':return np.array([[[[91+58*j+432*s,166+146*i] for j in range(7)] for i in range(3)] for s in (0,1)])
    assert f=='audit'
    return np.array([[[[99+63*j+449*s,204+145*i] for j in range(6)] for i in range(3)] for s in (0,1)])
def distance(x):
    a,b=x
    assert x.ndim==4 and len(x)==2
    return 1-np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
def ranks(score,row,col):
    def stats(v,y):
        return [float((v>y).sum()+.5*((v==y).sum()+1)),float(y==v.max())/(v==y).sum()]
    y=score[row,col]
    return dict(global_rank=stats(score,y),column_rank=stats(score[:,col],y),row_rank=stats(score.max(1),score[row].max()),score=score.tolist(),
         value=y,scaled=(y-score.mean())/max(np.std(score),1.e-15))
def pairscore(A,centers):
    V=np.stack([A[y-25:y+25,x-25:x+25].ravel() for x,y in centers.reshape(-1,2)]).reshape(*centers.shape[:-1],-1).astype('f8')
    return distance(V)
def group(ds,R):
    s='b' if ds=='bridge1' else 'c'
    full=int(R[0]['group'].split('-')[1])<2
    images=[];mat=[];X=[];B=[]
    fields=FIELDS if full else FIELDS[:1]
    for r in R:
        images.append(img(ds,r));i=r['i']
        a,x,d=load('flow-'+s,i)
        assert a['ref']==[ds,r['key']]
        X.append(x);D=[d[6,-1]]
        a,b,m=load('baseflow-'+s,i)
        assert a['ref']==[ds,r['key']] and np.array_equal(d[6,-1],m[6,-1])
        B.append(b)
        if full:
            folder=['att-','confirm-'][int(R[0]['group'].split('-')[1])]+ds
            t,u,h=load(folder,i)
            assert np.array_equal(x,u) and t['request']==r_request(ds,r)
            im=h[5,-1].ravel()
            for l in range(10):
                for k in [30,31]:
                    y=h[k,l][im].reshape(-1,2,256)
                    D.append(quant(y).reshape(-1,512))
        mat.append(D)
    out=[];centers=coords(r['f']);col=r['column']
    boxes=[[x-25,y-25,50,50] for x,y in centers.reshape(-1,2)]
    im,M=(masks if s=='b' else compass_masks)(d,boxes)
    M=M/M.sum(1,keepdims=True)
    grid=(len(im)//30,30)
    for j in range(3):
        a=images[j];b=images[3]
        exact,near,far=mask(ds,R[j]['i'],R[3]['i'],'flow-'+s)
        assert exact.shape==grid
        rr,cc=np.where((a!=b).any(-1));cx,cy=centers[1,j,col]
        assert max(abs(cc-cx).max(),abs(rr-cy).max())<25
        pixel=ranks(pairscore(a,centers),j,col)
        assert pixel['global_rank']==[1,1] and pairscore(b,centers).max()<1.e-10
        effects=[]
        for idx,name in enumerate(fields):
            H=mat[j][idx].astype('f8');U=mat[3][idx].astype('f8')
            e=np.sum((H-U)**2,axis=-1).reshape(grid)
            p=e/e.sum();peak=np.argmax(e)
            same=distance((M@H).reshape(*centers.shape[:-1],-1))
            baseline=distance((M@U).reshape(*centers.shape[:-1],-1))
            point=lambda y: float((M@y.ravel()).reshape(centers.shape[:-1])[1,j,col])
            row=p.sum(1)
            lm=lambda a:int(p.ravel()[a])
            effects.append(dict(field=name,share=[float(p[m].sum()) for m in [exact,near,far]],
                    peak=int(peak),hit=[int(m.ravel()[peak]) for m in [exact,near,far]],rel=relative(H,U),
                    ref=ranks(same,j,col),difference=ranks(same-baseline,j,col),strength=point(e),max=float(e.max()),
                    row=row.tolist(),base=baseline.tolist(),diagnostic=p.tolist() if idx==0 else None))
        out.append(dict(case=R[j]['key'],control=R[3]['key'],ds=ds,group=r['group'],row=j,column=col,locations=centers.tolist(),bit=r.get('bit'),
                    pixels=len(rr),cx=int(cx),cy=int(cy),diff_bounds=[int(t) for t in (cc.min(),cc.max(),rr.min(),rr.max())],
                    fields=effects,pixel=pixel,roi=[int(k.sum()) for k in [exact,near,far]],shape=grid,
                    pi=gap(X[j],X[3],j),base=gap(B[j],B[3],j)))
    return out
def r_request(ds,r):return read(WORK/'trace'/('flow-'+('b' if ds=='bridge1' else 'c'))/str(r['i'])/'answer.json')['request']
def gap(a,b,j):
    M=head().astype('f8')
    A=a@M.T;B=b@M.T;D=A-B
    y=D[:,j]-D[:,3]
    x=D[:,j]-np.delete(D[:,:3],j,1).mean(-1)
    return dict(raw=A[-1].tolist(),blank=B[-1].tolist(),rms=np.linalg.norm(a-b,axis=-1).tolist(),row=y.tolist(),other=x.tolist(),
                row_final=float(A[-1,j]-A[-1,3]),winner=int(A[-1].argmax()),unchanged=int(B[-1].argmax()),
                blank_comparison=(A[:,j]-A[:,3]).tolist(),centered=int(D[-1].argmax()))
def runs():
    out=[]
    for ds in ['compass','bridge1']:
        for rows in layout(ds):out.extend(group(ds,rows))
    (WORK/'comparison-boards.json').write_text(json.dumps(out))
def betas():
    results=[]
    for s,ds in zip(['c','b'],['compass','bridge1']):
        for folder in ['transfer-'+s,'swap-'+s]:
            for r in read(WORK/'trace'/folder/'scores.json'):
                if r['group'].split('-')[0] not in NAMES:continue
                if r['kind']=='self' and folder.startswith('swap'):continue
                i,j=r['i'],r['j'];a,b=[panels()[ds][idx] for idx in (i,j)]
                assert a['group']==b['group']==r['group'] and a['label']!=b['label']
                _,x,_=load('flow-'+s,i);_,y,_=load('flow-'+s,j)
                t,z,d=load(folder,r['tag'])
                assert t['ref']==[ds,a['key']] and t['donor']==r['sha']
                if r['kind']=='whole':assert np.array_equal(y,z)
                if r['kind']=='self':assert np.array_equal(x,z)
                V=head().astype('f8').T
                def calc(w):
                    c=(w-x[-1])@V
                    return c[b['label']]-c[a['label']]
                truth=calc(y[-1]);change=calc(z[-1])
                results.append(dict(group=r['group'],site=r['kind'],from_row=a['label'],to_row=b['label'],ds=ds,
                    before=r['src'],after=r['out'],donor=r['donor'],eligible=r['src']!=r['donor'],
                    flip=r['src']!=r['out'],match=r['donor']==r['out'],margin=truth,effect=change,aligned=r['aligned']))
    assert len(results)==len(TREAT)*6
    (WORK/'comparison-transport.json').write_text(json.dumps(results))
def answers():
    out=[]
    for ds,runs in [('compass',['stock-compass','refbase-compass','pi-high','pi-extended']+['scr-'+t+'-compass' for t in ARMS]),
                    ('repeat',['stock-repeat','refbase-repeat']+['top-'+t+'-repeat' for t in ['patch_high','gain_low','swap_early']]+['check-address-repeat']),
                    ('bridge1',['stock-bridge1','refbase-bridge1','pi-bridge-deep']+['scr-'+t+'-bridge1' for t in ARMS]),
                    ('bridge0',['pi-bridge0'])]:
        for name in runs:
            p=predictions(name);z=[[p[t['key']] for t in R] for R in layout(ds)]
            confusion=np.array([[sum(x[j]==k for x in z) for k in range(4)] for j in range(4)])
            out.append(dict(ds=ds,run=name,pred=z,total=len(z)*4,correct=int(np.trace(confusion)),
                stable=sum(len(set(r))==1 for r in z),valid=int(confusion.sum()),confusion=confusion.tolist()))
    (WORK/'board-answers.json').write_text(json.dumps(out))
def report():
    rows=read(WORK/'comparison-boards.json')
    patches=read(WORK/'comparison-transport.json')
    for s in ['compass','bridge1']:
        D=[t for t in rows if t['ds']==s]
        print(s,len(D),[r['pixels'] for r in D])
        for k in [0,1,7,11,13,15,16,17,18,19,20]:
            z=[r['fields'][k] for r in D if len(r['fields'])>k]
            print(z[0]['field'],np.round(np.mean([t['share'] for t in z],0),3),np.sum([t['hit'] for t in z],0),
                'paired',np.round([sum(v['ref'][field][1] for v in z) for field in ['global_rank','column_rank','row_rank']],1))
        for name in ['pi','base']:
            e=[t[name] for t in D]
            print(name,[(k,round(np.mean([a[k][-1] for a in e]),3),sum(a[k][-1]>0 for a in e)) for k in ['row','other']],
                 'centered',sum(t[name]['centered']==t['row'] for t in D))
        for r in ['local','outside','far','whole','h48','h64','h78']:
            z=[t for t in patches if t['ds']==s and t['site']==r]
            print(r,[(t['from_row'],t['to_row'],t['before'],t['donor'],t['after'],round(t['aligned'],2),round(t['effect'],2)) for t in z])
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
