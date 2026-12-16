"""Four-direction harmonics and the transition from a spatial code to a digit."""
from .frames import *
from .screen import ARMS
from .recurrent import relative
TOOLS=['Pi','Base']
SOURCE=['flow-b','baseflow-b']
MODES=['Pixel','Merger','First HC','Last HC','Logit']
C=np.array([[1,1,1,1],[1,-1,1,-1],[2**.5,0,-2**.5,0],[0,2**.5,0,-2**.5]],float)*.5
def decomposition(X):
    assert X.shape[0]==4
    m=np.einsum('kg,g...d->k...d',C[1:],X)
    ss=(m*m).sum(-1)
    return m,ss/np.maximum(ss.sum(0),1.e-12)
def energy(X):return decomposition(X)[1][0]
def bysrc(group):return sorted(members(group),key=lambda r:r['source'])
def pixel(group):
    return np.stack([np.array(Image.open(WORK/'scenes/bridge1'/(t['key']+'.png')).convert('RGB')).ravel() for t in bysrc(group)])
def assert_match(a,B):
    if not np.allclose(a,B,atol=1.e-5,rtol=1.e-5):raise AssertionError(np.max(abs(a-B)))
def through(group,source):
    r=bysrc(group)
    order=np.array([t['label'] for t in r]);f=r[0]['f']
    x,m=X(group,source)
    x=x[order].astype('f8')
    patch=m[order].reshape(4,-1)
    if source==SOURCE[1]:assert np.array_equal(m,X(group,SOURCE[0])[1])
    y=(x@head().astype('f8').T)[:,:,order] # targets in input direction order
    # Average of correct+inverse vs the other two, and correct vs inverse.
    ident=np.arange(4);target=y[ident,:,ident];opposite=y[ident,:,(ident+2)%4]
    off=y[ident,:,(ident+1)%4]+y[ident,:,(ident-1)%4]
    axis=(target+opposite-off)*.5
    sign=target-opposite
    chosen=np.argmax(y[:,-1],axis=1)
    priors=y[:,-1].mean(0)
    centered=y[:,-1]-priors
    adjusted=np.argmax(centered,axis=1)
    a=C[1:]@np.moveaxis(y,1,0)@C[1:].T
    assert_match(a[:,0,0],axis.mean(0)*2)
    assert_match(a[:,1,1]+a[:,2,2],sign.mean(0)*2)
    n=(energy(pixel(group)) if source==SOURCE[0] else None)
    return dict(case=group,family=f,checkpoint=source,turn=r[0]['sign'],labels=order.tolist(),chosen=chosen.tolist(),
        axis=(chosen%2==ident%2).tolist(),correct=(chosen==ident).tolist(),adjusted=(adjusted==ident).tolist(),
        offsets=((chosen-ident)%4).tolist(),raw=y[:,-1].tolist(),centered=centered.tolist(),
        pixel=n,merged=energy(patch),hidden=energy(x).tolist(),digit=energy(y).tolist(),
        margins=axis.tolist(),polarity=sign.tolist(),decomp=a.tolist())
def runs():
    records=[through(g,s) for s in SOURCE for g in groups()]
    (WORK/'axis.json').write_text(json.dumps(records))
def result():
    rows=read(WORK/'axis.json')
    for tag,f in product(SOURCE,FAMILY):
        x=[t for t in rows if t['checkpoint']==tag and t['family']==f]
        print(tag,f,'axis, ok, adjusted',np.array([[sum(t[k]) for k in ['axis','correct','adjusted']] for t in x]).tolist())
        if tag==SOURCE[0]:print('input',np.round([[t['pixel'],t['merged']] for t in x],3))
        print('h',np.round(np.array([r['hidden'] for r in x]).mean(0)[[0,8,16,24,32,40,48,56,64,72,78,80]],3))
        print('last',np.round([[r['digit'][-1],np.mean(r['margins'],0)[-1],np.mean(r['polarity'],0)[-1]] for r in x],3).tolist())
def adjusted_values(tag,name):
    vals=predictions(tag);rows=[]
    for g in groups():
        f=g.split('-')[0]
        if name!=f:continue
        x=bysrc(g);truth=[t['label'] for t in x]
        chosen=[truth.index(vals[t['key']]) if vals[t['key']] is not None else -1 for t in x]
        q=np.array(chosen);target=np.arange(4)
        rows.append(dict(case=g,prediction=chosen,valid=int(sum(q>=0)),axis=int(sum((q>=0)&(q%2==target%2))),
            correct=int(sum(q==target)),same=int(sum((q[:2]>=0)&(q[:2]==q[2:]))),constant=bool(len(set(chosen))==1)))
    return rows
def outcomes():
    tags=['stock-bridge1','refbase-bridge1','pi-bridge-deep']+['scr-'+t+'-bridge1' for t in ARMS]
    v={tag:{f:adjusted_values(tag,f) for f in FAMILY} for tag in tags}
    for tag,s in v.items():
        print(tag,[[sum(r[y] for r in s[f]) for y in ('axis','correct','same')] for f in FAMILY])
    (WORK/'axis-outcomes.json').write_text(json.dumps(v))

def draw():
    records=read(WORK/'axis.json')
    ab=read(WORK/'axis-outcomes.json')
    f,axes=plt.subplots(2,3,figsize=(16,8.4),layout='constrained')
    c=['#74dabe','#feac66','#8bbef1','#be9cfc']
    stats=[]
    for j,name in enumerate(FAMILY):
        p=axes[0,j];g=axes[1,j];xs=np.arange(1,81)
        for k,tag in enumerate(SOURCE):
            rows=[r for r in records if r['family']==name and r['checkpoint']==tag];assert len(rows)==4
            hidden=np.array([t['hidden'] for t in rows])[:,1:]
            y=np.array([t['digit'] for t in rows])[:,-1]
            z=[np.array([r[key] for r in rows]).mean((0,1)) for key in ('margins','polarity')]
            p.plot(xs,hidden.mean(0),lw=1.8,c=c[k],label=TOOLS[k]+'   hidden')
            p.scatter([86]*4,y,color=c[k],edgecolor='#0c1521',s=37,zorder=5)
            if not k:
                p.scatter([-11]*4,[t['pixel'] for t in rows],c=c[2],s=24)
                p.scatter([-5]*4,[t['merged'] for t in rows],c=c[2],s=24)
            for o in range(2):
                g.plot(xs,z[o][1:],color=c[k],lw=1.8,ls=['-','--'][o],label=TOOLS[k]+['   axis','   sign'][o])
            stats.append(dict(family=name,checkpoint=tag,hidden=hidden.mean(0).tolist(),logit=y.tolist(),axis=z[0].tolist(),sign=z[1].tolist()))
        p.axhline(1/3,color='white',alpha=.4,lw=.9,ls=':')
        p.set(xticks=[-11,-5,8,24,40,56,72,86],xticklabels=['RGB','MM','8','24','40','56','72','Digits'],
              ylim=(-.02,1.04),title=['Quarter-turn arrow','Occluded disk','Five-move route'][j],ylabel='Unsigned axis share of variation' if j==0 else '')
        p.tick_params(axis='x',rotation=30)
        g.set(xlabel='Last-position read h',ylabel='Target-aligned projection   ·   digit logits' if j==0 else '')
        g.axhline(0,color='white',alpha=.5,lw=.8)
    axes[0,0].legend(loc='upper left',fontsize=8)
    axes[1,0].legend(ncols=2,fontsize=8)
    f.suptitle('Four directions    /    strength of axis coding above, signed alignment below    ·    four layouts each, intermediate logits uncalibrated')
    publish('direction-axes',f,dict(records=records,summary=stats,observed=ab))
def angles():
    P=read(WORK/'angle.json')
    f,ax=plt.subplots(2,3,figsize=(16.5,8.3),layout='constrained')
    output=[]
    for j,source in enumerate(SOURCE):
        for k,(a,b) in enumerate([('rotate','rotate'),('occlusion','occlusion'),('rotate','occlusion')]):
            selected=[s for s in P if s['source']==source and s['af']==a and s['bf']==b and s['prod']==-1]
            assert len(selected)==(3 if a==b else 10)
            p=ax[j,k];xx=np.r_[-5,0:81]
            t=np.stack([r['start'] for r in selected])
            for u in t:p.plot(xx,u,lw=.65,color='#7696bb',alpha=.7)
            p.plot(xx,t.mean(0),lw=2.4,color='#78ddc1')
            p.plot(xx,np.array([r['digit'] for r in selected]).mean(0),color='#f2af69',label='Same printed digit',lw=1.6)
            p.axhline(0,color='white',alpha=.6,ls=':',lw=.9)
            p.set(xticks=[-5,8,16,24,32,40,48,56,64,72,80],xticklabels=['MM',*map(str,range(8,81,8))],
                title=TOOLS[j]+'    /    '+['Arrows','Disks','Arrows × disks'][k]+f'    ·    {len(t)} pairs',
                xlabel='Last-position read h',ylabel='Axis-averaged cosine' if k==0 else '',ylim=(-.46,1.0))
            output.append(dict(source=source,first=a,second=b,mean=t.mean(0).tolist(),individual=t.tolist()))
        ax[j,2].legend(loc='upper right',fontsize=9)
        for y,txt in [(.86,'Input alignment (+)'),(-.38,'Turned alignment (−)')]:
            ax[j,2].text(-3,y,txt,fontsize=9)
    f.suptitle('Opposite quarter turns    /    the same source implies opposite destinations    ·    green is the mean, blue individual pairs')
    publish('angle-transfer',f,dict(output=output,all_pairs=P,source=sha((WORK/'angle.json').read_bytes())))
def arrow():
    rows=read(WORK/'axis.json')[:4]
    easy=predictions('pi-bridge0')
    # Match by image hash, not by procedural seed alone.
    simple={t['key']:t for t in panels()['bridge0'] if t['f']=='rotate'}
    hard=predictions('stock-bridge1');deep=predictions('pi-bridge-deep')
    f,ax=plt.subplots(4,4,figsize=(15.2,12.2),width_ratios=[1.2,1,1,1],layout='constrained')
    output=[]
    for i,s in enumerate(rows):
        x=bysrc(s['case']);assert s['family']=='rotate'
        role=[t['label'] for t in x]
        for r in x:
            p=simple[r['key']]
            assert p['source']==r['source']==p['destination'] and r['label']!=p['label'] and p['label']==r['alternatives'][1]
        image=Image.open(WORK/'scenes/bridge1'/(x[0]['key']+'.png'))
        a=ax[i,0];a.imshow(image);a.axis('off')
        a.set_title(f"Layout {i+1}    ·    "+('Clockwise' if x[0]['sign']==1 else 'Counterclockwise'),fontsize=10)
        values=[]
        for j,mode in enumerate([easy,hard,deep]):
            a=ax[i,j+1]
            # All rows indexed by input direction, columns by predicted physical output angle.
            pred=[v['directions'][v['labels'].index(mode[v['key']])] for v in x]
            ref=[v['source' if not j else 'destination'] for v in x]
            M=np.zeros((4,4))
            for k,(u,v) in enumerate(zip(pred,ref)):
                M[k,u]=1 if u==v else 2;M[k,v]=1 if u==v else 3
            from matplotlib.colors import ListedColormap
            a.imshow(M,cmap=ListedColormap(['#182d43','#70d6bb','#eb865e','#3a6a65']),vmin=0,vmax=3,aspect='auto')
            for k in range(4):
                a.text(pred[k],k,str(mode[x[k]['key']]),ha='center',va='center',weight='bold',color='#142333',fontsize=12)
                if pred[k]!=ref[k]:a.text(ref[k],k,'○',ha='center',va='center',color='white',fontsize=12)
            a.set(xticks=range(4),xticklabels=['E','S','W','N'],yticks=range(4),yticklabels=['E','S','W','N'] if j==0 else [],
                    ylabel='Input direction' if j==0 else '',xlabel='Selected direction' if i==3 else '')
            if not i:a.set_title(['Match    ·    off','Rotate    ·    off','Rotate    ·    high'][j])
            values.append(dict(predicted=pred,truth=ref,digit=[mode[v['key']] for v in x]))
        output.append(dict(cases=x,comparisons=values))
    f.suptitle('Exactly the same 16 images    /    emitted digit in selected direction, orange = error, circle = required direction')
    publish('turn-table',f,dict(layouts=output))
if __name__=='__main__':
    for a in sys.argv[1:]:globals()[a]()
