"""Can one read out the goal among all on-screen controls? Single screen vs reciprocal name change."""
from .keymap import *
def boxes():
    import tempfile
    from .referee import check,manifest,build,close,commitment
    sig=check('dev');raw=[]
    for i,row in enumerate(manifest('dev')):
        with tempfile.TemporaryDirectory(dir='work') as td:
            d,task,goal,keys=build(row,Path(td)/'state')
            assert commitment(row,d.capture(),task,goal)==sig[i]
            g,v=keys[-2];n=len(d.selections[g]);assert n in (5,12)
            geometry=[list(d.selections[g][j].geometry().getRect()) for j in range(n)]
            names=[d.selections[g][j].text() for j in range(n)]
            raw.append(dict(app=row[0],rect=geometry,name=names,targets=[v,(v+1)%n]));close(d)
    (P/'binding/allboxes.json').write_text(json.dumps(raw))
def gather():
    meta=read(P/'binding/allboxes.json')
    rows=read(P/'binding/rows.json')
    X=np.zeros((24,2,2,2,2,10,12,512),dtype='f4')
    for t in rows:
        i=t['i'];loc=meta[i]
        a=readkeys(t);r=a[3];rc=a[4][1:,r];rc=rc-rc.min(1,keepdims=True)
        x,y=(rc[1]+.5)*32,(rc[0]+.5)*32
        masks=np.stack([maskof(k,x,y) for k in loc['rect']]).astype('f4')
        masks/=masks.sum(1,keepdims=True)
        for b in range(2):
            u=a[b+1][:,r].reshape(10,600,512)
            X[i,t['q'],t['s'],t['b'],b,:,:len(masks)]=masks@u
    np.save(P/'binding/boxfeatures.npy',X)
def decodegoals():
    meta=read(P/'binding/allboxes.json')
    X=np.load(P/'binding/boxfeatures.npy',mmap_mode='r')
    eligible=list(np.load(P/'binding/keymap.npz')['case'][::4])
    f,ax=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    info={}
    for channel,word in enumerate(['Keys','Values']):
        cells=X[:,:,:,:,channel] # i, goal, selected, status, layer, control, 512
        D=np.zeros((24,10,512),dtype='f4')
        for i,t in enumerate(meta):
            u,v=t['targets'];z=(cells[i,0]-cells[i,1]).mean((0,1))
            D[i]=(z[:,u]-z[:,v])*.5
        def names(t):return {t['name'][i] for i in t['targets']}
        records=[]
        for i,t in enumerate(meta):
            eligible_train=[j for j in eligible if meta[j]['app']!=t['app'] and not names(t)&names(meta[j])]
            assert len(eligible_train)>=2
            v=D[eligible_train].mean(0)
            n=len(t['rect']);X0=cells[i,:,:,:,:,:n,:]
            scores=np.einsum('qsblnd,ld->qsbln',X0,v)
            d=scores[0]-scores[1];u,w=t['targets']
            def rate(s,m):
                z=s-s[...,m,None];return np.all(z<=0,axis=-1)/np.sum(z==0,axis=-1)
            single=np.stack([rate(scores[0],u),rate(scores[1],w)])
            pair=np.stack([rate(d,u),rate(-d,w)])
            both=(pair[0]*pair[1])
            mean=(d.mean((0,1))[:,u]-d.mean((0,1))[:,w])
            records.append(dict(i=i,app=t['app'],n=n,train=list(map(int,eligible_train)),equal=bool(i in eligible),single=single.tolist(),pair=pair.tolist(),
                    both=both.tolist(),ordered=(mean>0).tolist(),scores=scores.tolist()))
        info[word]=records
        for j,app in enumerate(['shelf','wires']):
            rr=[t for t in records if t['app']==app];e=[t for t in rr if t['equal']]
            targets=np.arange(3,40,4)
            one=np.array([t['single'] for t in rr]).mean((0,1,2,3))
            pair=np.array([t['pair'] for t in e]).mean((0,1,2,3))
            both=np.array([t['both'] for t in e]).mean((0,1,2))
            signed=np.array([t['ordered'] for t in e]).mean(0)
            a=ax[channel,j]
            for y,c,tag in [(one,'#ffb476','Single request'),(pair,'#7adac7','Difference of two goals'),(both,'#a8a7fe','Both goals ranked first')]:
                a.plot(targets,y,'o-',color=c,ms=4,label=tag)
            a.axhline(1/rr[0]['n'],color='white',alpha=.55,ls=':',label='Single-goal chance')
            a.set(xticks=targets,ylim=(-.04,1.06),xlabel='Full attention block',ylabel='Top-1 fraction',title=f"{word}    ·    {app}    ·    {rr[0]['n']} controls")
            if j==channel==0:a.legend(fontsize=8,ncols=2,loc='upper left',bbox_to_anchor=(0,1.35))
            print(word,app,'single',np.round(one,2),'pair',np.round(pair,2),'both',np.round(both,2),'sign',np.round(signed,2))
    publish('ground-decoding',f,info)
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
