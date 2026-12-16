"""Is transcription an intrinsic linear operation? No labels in the reader, no edited weights."""
from .transcription import basis as map_read,context,roster,project,head,BLOCKS,Wout,final_effect,observed
from .attention import quant
from .angle_attention import masks
from .transfer_angle import compass_masks
from .frames import panels
from .gate_figures import palette
from .attention_gate import gates,w
from .residual_axis import W
from tools.studio import publish,plt,Image
from tools.runner import WORK,read,sha
from functools import lru_cache
import numpy as np,sys,json,math,random
TRIALS=['rotate','occlusion','route','texture','relation','perception','spatial','abstraction']
EXTRA=['simulation','depth','tracking','verification','depth3','audit']
SETTINGS=['adaptive','arrow','fixed']
SELECT=[(23,0),(31,6),(35,5),(39,8)]
def centers(r):
    f=r['f'];labels=r.get('labels',list(range(4)))
    if f in ['texture','rotate']:pos=[(141+226*j,534) for j in range(4)]
    elif f in ['perception','spatial']:pos=[(150+220*j,462) for j in range(4)]
    elif f=='abstraction':pos=[(650+180*(j%2),245+244*(j//2)) for j in range(4)]
    elif f=='relation':pos=[(600+205*(j%2),242+270*(j//2)) for j in range(4)]
    elif f in ['route','occlusion','simulation']:
        jumps=[(1,0),(0,1),(-1,0),(0,-1)]
        if f=='route':x,y,d=480,356,98
        if f=='occlusion':x,y,d=767,326,110
        if f=='simulation':
            d=r['step'];dx,dy=np.add(*[jumps[j] for j in r['seq'][:2]])
            x,y=480+d*int(dx),330+d*int(dy)
        pos=[(x+dx*d,y+dy*d) for dx,dy in jumps]
    elif f=='depth':pos=[(146+224*j,y+60) for j,y in enumerate(r['bases'])]
    elif f=='depth3':pos=[(int(round(480+(j-1.5)*215)),y) for j,y in enumerate(r['top'])]
    elif f=='tracking':
        rng=random.Random(str(r['seed'])+'/'+f)
        rng.sample(range(4),4);assert rng.choice([-1,1])==r['sign']
        start=rng.choice([0,1]);assert rng.sample(range(4),4)==labels
        d=rng.randint(43,55)
        pos=[(870+math.cos(v*math.pi/4)*d,300+math.sin(v*math.pi/4)*d) for v in r['final']]
    elif f=='verification':labels=[0,1,2];pos=[(45,166+146*j) for j in range(3)]
    elif f=='audit':labels=[0,1,2];pos=[(46,204+145*j) for j in range(3)]
    else:raise ValueError(f)
    assert sorted(labels)==list(range(len(labels)))
    return np.array([pos[labels.index(j)] for j in range(len(labels))],float)
def cohort():
    rows=[]
    data=panels()
    for ds in ['bridge1','compass']:
        for r in data[ds]:
            j=int(r['group'].split('-')[1])
            if j<2:rows.append(dict(**r,ds=ds,folder=['att-','confirm-'][j]+ds))
    assert len(rows)==112
    return rows
def active(b,mix,f,inj):
    A=head().astype('f8')[:,None]*mix
    return map_read(b,A,inj,f)[1].reshape(4,2,8,256)
def weight_only(b):
    mix=(1+W()['output_hc_norm.weight']).reshape(4,2048)*.25
    return active(b,mix,np.ones((16,256)),np.ones(4))
@lru_cache(None)
def fixed(b):
    Hb,x,A,order=context('rotate-0-1')
    h=2*b+1
    f,inj=[np.stack([gates(b,x[i,h-1],Hb[i,h-1])[k] for i in range(4)]).mean(0,dtype='f8') for k in (1,2)]
    return np.stack([active(b,final_effect(Hb[:,-1])[0].mean(0),f,inj),weight_only(b)])
def raster(r,d):
    pos=centers(r)
    boxes=[[x-25+dx,y-25,50,50] for dx in (0,-64,64) for x,y in pos]
    im,M=(masks(d,boxes) if r['ds']=='bridge1' else compass_masks(d,boxes))
    M=M.reshape(3,len(pos),len(im))
    area=M.sum(2,keepdims=True)
    M=np.divide(M,area,out=np.zeros_like(M),where=area>1.e-12)
    z=d[4,-1][1:,im];z-=z.min(1,keepdims=True)
    h=640 if len(im)==600 else 600
    xy=np.column_stack([(z[1]+.5)*32,(z[0]+.5)*h/(len(im)//30)])
    return pos,im,M,xy,area.squeeze(-1)
def make(r):
    x,d,t,H=observed(str(r['i']),r['folder'])
    a=read(WORK/'trace'/r['folder']/str(r['i'])/'answer.json')
    assert a['ref']==[r['ds'],r['key']]
    pos,im,M,xy,area=raster(r,d)
    mix=final_effect(H[-1:])[0][0]
    data=[]
    for b in BLOCKS:
        h=b*2+1
        q,f,inj=gates(b,x[h-1],H[h-1])
        B=np.concatenate([active(b,mix,f,inj)[None],fixed(b)])
        V=quant(d[31,b//4].reshape(-1,2,256)[im]).astype('f8')
        Y=np.einsum('tmd,ajmhd->a m h t j',V,B).reshape(3,16,len(im),4)
        # Maximal contrast for each channel anywhere in the image, with no box supplied.
        z=Y-Y.mean(-1,keepdims=True)
        loc=z.argmax(-2)
        score=np.einsum('olt,ahtj->aholj',M,Y)
        offsets=xy[loc[...,:len(pos)]]-pos
        assert np.array_equal(xy[loc[0,5,:len(pos)]]-pos,offsets[0,5])
        data.append(dict(block=b,loc=loc,score=score,offsets=offsets))
    return dict(task=r['f'],set=r['ds'],idx=r['i'],group=r['group'],key=r['key'],
         label=r['label'],centers=pos.tolist(),crosscheck=int(a['pred']),support=area.tolist()),data
def compute():
    rows=[];scores=[];loc=[];off=[]
    for j,r in enumerate(cohort()):
        m,d=make(r)
        rows.append(m)
        n=len(m['centers']);pad=4-n
        u=np.stack([t['score'] for t in d]);v=np.stack([t['offsets'] for t in d])
        scores.append(np.pad(u,[(0,0)]*4+[(0,pad),(0,0)],constant_values=np.nan))
        off.append(np.pad(v,[(0,0)]*3+[(0,pad),(0,0)],constant_values=np.nan))
        loc.append(np.stack([t['loc'] for t in d]))
        if j%28==27:print(j+1,flush=True)
    np.savez(WORK/'digit-lens.npz',scores=scores,peaks=loc,offsets=off,
             blocks=BLOCKS,variants=SETTINGS,rows=json.dumps(rows))
def data():
    p=np.load(WORK/'digit-lens.npz')
    return json.loads(str(p['rows'])),p['scores'],p['peaks'],p['offsets']
def grouped(rows,scores,off):
    # Repeated label positions within a layout are one observation per digit.
    keys={};index={}
    for i,r in enumerate(rows):
        for k,(x,y) in enumerate(r['centers']):
            group=(r['group'],k,x,y)
            keys.setdefault(group,[]).append(i)
    points=[]
    for (g,k,x,y),ids in keys.items():
        z=scores[ids,...,k,:].mean(0)
        loc=off[ids,...,k,:]
        points.append((g,k,ids,z,loc))
    return points
def table():
    rows,y,peaks,off=data();details=[];P=grouped(rows,y,off)
    for f in [*TRIALS,*EXTRA,'discovery','extra','total']:
        def include(t):
            return t==f or (f=='discovery' and t in TRIALS) or (f=='extra' and t in EXTRA) or f=='total'
        U=[(g,k,ids,z,u) for g,k,ids,z,u in P if include(g.split('-')[0])]
        cnt=sum(len(ids) for g,k,ids,z,u in U)
        common=dict(task=f,unique=len(U),occurrences=cnt)
        pred=[];actual=[];locs=[];margin=[];valid=[];fixed=[]
        for g,k,ids,z,u in U:
            correct=(z.argmax(-1)==k)
            mask=np.array(rows[ids[0]]['support'])[:,k]>1.e-8
            valid.append(mask)
            pred.append(correct & mask[None,None,None])
            values=y[ids,...,0,k,:]
            diffs=values[...,k]-np.max(np.delete(values,k,axis=-1),-1)
            actual.append((values.argmax(-1)==k))
            locs.append((abs(u)<=25).all(-1))
            margin.append(diffs)
        p=np.stack(pred).sum(0);a=np.concatenate(actual).sum(0);loc=np.concatenate(locs).sum(0);m=np.concatenate(margin)
        for j,b in enumerate(BLOCKS):
            for ix,mode in enumerate(SETTINGS):
                details.append(dict(**common,block=b,variant=mode,areas=np.stack(valid).sum(0).tolist(),grouped=p[j,ix].tolist(),
                    individual=a[j,ix].tolist(),located=loc[j,ix].tolist(),mean=m[:,j,ix].mean(0).tolist(),
                    worst=m[:,j,ix].min(0).tolist()))
    (WORK/'digit-summary.json').write_text(json.dumps(details))
def report():
    D=read(WORK/'digit-summary.json')
    for mode in SETTINGS:
        for b,h in SELECT:
            d,= [r for r in D if (r['variant'],r['block'],r['task'])==(mode,b,'extra')]
            print(mode,b,h,'grouped',d['grouped'][h],d['areas'],'screens',d['individual'][h],d['occurrences'],'peak',d['located'][h],'margin %.2f'%d['mean'][h])
    for f in TRIALS+EXTRA:
        z=[r for r in D if r['task']==f and r['variant']=='fixed']
        print(f,z[0]['unique'],[t['grouped'][h][0] for t,(_,h) in zip(z,SELECT)],[t['located'][h] for t,(_,h) in zip(z,SELECT)])
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
