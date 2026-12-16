"""Test the frozen target map and verification signals on new developmental layouts."""
from .scales import pool
from .addresses import maskof,quant,load,WORK,Path,sha,plt,publish,read,np,Image,actions,json
from .readtrace import sys
from .interaction import P

def basis():
    data=np.load(P/'binding/boxfeatures.npy',mmap_mode='r')
    keep=np.unique(np.load(P/'binding/keymap.npz')['case'])
    boxes=read(P/'binding/allboxes.json');assert len(keep)==18
    def vector(k):
        u,v=boxes[k]['targets']
        d=(data[k,0,:,:,0,3]-data[k,1,:,:,0,3]).mean((0,1))
        return .5*(d[u]-d[v])
    w=np.stack([vector(i) for i in keep]).mean(0)
    assert w.shape==(512,) and np.linalg.norm(w)>0
    return w/np.linalg.norm(w)

def record(folder,index,t,order,direction):
    a,x,d=load(folder,f'{index}-{order}')
    assert a['version']==t['sha']
    im=d[5,-1].ravel()
    z=d[4,-1][1:,im];z-=z.min(1,keepdims=True)
    assert np.array_equal(z[0]*30+z[1],np.arange(600))
    k=quant(d[30,3].reshape(-1,2,256))[im].reshape(600,512)
    m=(k@direction).reshape(20,30)
    v=pool(m,3)
    X,Y=(z[1]+.5)*32,(z[0]+.5)*32
    def winner(mm):
        i=mm.argmax();l=int(X[i]);u=int(Y[i])
        found=[]
        for key,value in t['goal'].items():
            s,y,w,h=t['geometry'][key][value]
            if 0<=l-s<w and 0<=u-y<h:found.append(key)
        assert len(found)<=1
        return dict(x=l,y=u,role=found[0] if found else None)
    value={}
    for key,idx in t['goal'].items():
        masks=np.stack([maskof(b,X,Y) for b in t['geometry'][key]])
        scores=masks@m.ravel()/masks.sum(-1)
        first=np.flatnonzero(scores==max(scores))
        value[key]=dict(mean=scores.tolist(),top=float((idx in first)/len(first)),area=float(masks[idx].sum()/600),options=len(scores))
    words,H=actions();q=x[-1]@H.T
    def contrast(left,right):return float(q[words.index(left)]-q[words.index(right)])
    return dict(index=index,file=t['sha'],app=t['app'],layout=t['layout'],order=order,wrong=t['wrong'],saved=t['saved'],
                field=t['target'],requested=list(t['goal']),first='stamp' if t['app']=='stamp' else ['Voice','Track'][order],
                peak=winner(m),smoothed=winner(v),controls=value,tokens=q.tolist(),vocabulary=words,request=a['request'],
                start=words[q.argmax()],parity=a['answer'].startswith(words[q.argmax()]),done_click=contrast('done','click'),capital=contrast('Done','Click')),m,v

def summary(rows):
    r={}
    for app in ('stamp','studio'):
        L=[x for x in rows if x['app']==app]
        t=[x for x in L if not x['order']]
        result={}
        for cond,sub in [('primary',t),('both',L),('wrong',[x for x in L if x['wrong']])]:
            x=dict(n=len(sub))
            for k in ['peak','smoothed']:
                s=[r[k]['role'] for r in sub]
                x[k]=dict(target=sum(r[k]['role']==r['field'] for r in sub),first=sum(r[k]['role']==r['first'] for r in sub),
                    either=sum(v is not None for v in s),fields={str(v):s.count(v) for v in set(s)})
            x['by_field']={key:sum(r['controls'][key]['top'] for r in sub) for key in sub[0]['requested']}
            x['chance_area']=sum(r['controls'][r['field']]['area'] for r in sub)/len(sub)
            result[cond]=x
        for key in ['done_click','capital']:
            gaps=[]
            for i in sorted(set(r['layout'] for r in t)):
                def g(w,s):return next(r[key] for r in t if (r['layout'],r['wrong'],r['saved'])==(i,w,s))
                gaps.append([g(0,1)-g(0,0),g(0,1)-g(1,1),g(0,1)-g(0,0)-g(1,1)+g(1,0)])
            q=np.array(gaps)
            result[key]=dict(means=q.mean(0).tolist(),positive=(q>0).sum(0).tolist(),by_case=gaps)
        if app=='studio':
            def v(r):return next(x['smoothed']['role'] for x in L if x['index']==r['index'] and x['order'])
            moves=[(r['smoothed']['role'],v(r)) for r in t]
            result['pairs']=dict(total=len(t),fixed=sum(a==b for a,b in moves),forward=moves.count(('Voice','Track')),reverse=moves.count(('Track','Voice')))
        r[app]=result
    return r

def measure(folder):
    path=WORK/'replication/manifest.json'
    assert sha(path.read_bytes())==read(Path('experiments/replication.json'))['screens']
    w=basis();rows=[];maps={}
    for i,t in enumerate(read(path)):
        for order in range(len(set(t['request']))):
            a,m,v=record(folder,i,t,order,w);rows.append(a);maps[i,order]=v
    assert len(rows)==72
    stats=summary(rows);print(stats)
    f,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    for j,app in enumerate(['stamp','studio']):
        L=[r for r in rows if r['app']==app];ax=axes[j,0]
        for i in sorted(set(t['layout'] for t in L)):
            q=[next(t['done_click'] for t in L if (t['layout'],t['wrong'],t['saved'],t['order'])==(i,w,s,0)) for w,s in [(1,0),(1,1),(0,0),(0,1)]]
            ax.plot(range(4),q,'o-',alpha=.8,ms=4)
        ax.axhline(0,color='white',alpha=.5,lw=.8)
        ax.set(xticks=range(4),xticklabels=['Wrong\npending','Wrong\nsaved','Right\npending','Right\nsaved'],title=app.title()+'   ·   six layouts',ylabel='logit(done) − logit(click)')
        for k in [0,1]:
            order=k if j else 0
            r=next(t for t in L if (t['layout'],t['wrong'],t['saved'],t['order'])==(j,1 if j else k,1,order))
            ax=axes[j,k+1]
            mm=maps[r['index'],order];box=(0,960,640,0)
            img=Image.open(WORK/'scenes/status'/(r['file']+'.png'))
            ax.imshow(img,extent=box);ax.imshow(mm,cmap='inferno',alpha=.64,interpolation='bilinear',extent=box)
            p=r['smoothed'];ax.scatter(p['x'],p['y'],marker='+',s=180,lw=2,color='cyan')
            word=read(path)[r['index']]['request'][order].split(' You are')[0]
            ax.set_title(word,fontsize=10);ax.axis('off')
    publish('replication-map',f,dict(summary=stats,raw=rows,basis=sha(w.tobytes()),parity=sum(r['parity'] for r in rows)))
if __name__=='__main__':measure(*sys.argv[1:])
