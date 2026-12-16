"""Old-app and new-app status difference geometry, restricted to one goal per layout."""
from .status_geometry import *
from .spatial_emergence import REGIONS,old_meta
from PIL import Image
from pathlib import Path
PAIRS=['Matching','Wrong','Selected after save','Selected when pending']
APPINDEX=['shelf','wires','stamp','studio']
FIELDS=['cosine','magnitude','gain','size']
def index():
    old=old_meta()[0]
    A=[r['app'] for r in old]+['stamp','studio']*6
    return np.array(A)
def differences(Y):
    # rows of each array are clean, pending, wrong, both
    return np.stack([Y[:,0]-Y[:,1],Y[:,2]-Y[:,3],Y[:,0]-Y[:,2],Y[:,1]-Y[:,3]],1)
def pixels():
    old=old_meta()[1]
    new=read(WORK/'replication/manifest.json')
    lookup={(t['layout'],t['wrong'],t['saved']):t['sha'] for t in new}
    result=[]
    for i,app in enumerate(index()):
        j=i if i<24 else i-24
        def view(w,b):
            src=WORK/f'repair/binding/{j}-{w}{b}.png' if i<24 else WORK/'scenes/status'/(lookup[j,w,b]+'.png')
            return np.asarray(Image.open(src).convert('RGB'),'f4')
        x,y,w,h=old[j][2] if i<24 else ([467,545,433,54] if (j//2)%2==0 else [65,545,468,54])
        X=np.stack([view(*q) for q in [(0,1),(0,0),(1,1),(1,0)]])
        changes=differences(X[None])[0]
        assert np.array_equal(changes[0],changes[1]) and np.array_equal(changes[2],changes[3])
        active=np.any(changes!=0,axis=-1)
        assert active[0].sum()==active[0,y:y+h,x:x+w].sum() and not active[2,y:y+h,x:x+w].any()
        result.append(dict(app=str(app),layout=j,pixels=active.sum((1,2)).tolist(),size=norm(changes.reshape(4,-1),axis=-1).tolist()))
    return result
def signals():
    r=np.load(WORK/'trace/newroles/position.npz')
    old=r['old'][:,0]
    new=r['new']
    Z=np.concatenate([old,new],axis=0)
    Y=Z[:,[0,0,1,1],[1,0,1,0]].astype('f8')
    assert Y.shape==(36,4,2,10,len(REGIONS),512)
    yield 'kv',differences(Y)
    D,X=data()
    cells={(t['group'],t['layout'],t['cond']):i for i,t in enumerate(D) if t['group']!='review' and t['goal']==0}
    order=[[cells['crossed' if i<24 else 'new',i if i<24 else i-24,k] for k in K] for i in range(36)]
    yield 'read',differences(X[order].astype('f8'))
def comparison(X,V):
    a=norm(X,axis=-1);b=norm(V,axis=-1)
    cos=(X*V).sum(-1)/np.maximum(a*b,1.e-18)
    mag=a/np.maximum(b,1.e-12)
    projected=(X*V).sum(-1)/np.maximum(b*b,1.e-24)
    assert np.allclose(cos*mag,projected,atol=1.e-6)
    return np.stack((cos,mag,projected,a),-1)
def alignment(U,V):
    return (U*V).sum(-1)/np.maximum(norm(U,axis=-1)*norm(V,axis=-1),1.e-18)
def cross(A):
    # New app pairs. 3 caption variants x 2 screen sides, once per app.
    B=A[24:]
    vals={}
    for same in [True,False]:
        for side in [True,False]:
            pairs=[(x,y) for x in range(0,12,2) for y in range(1,12,2) if ((x//2)%3==(y//2)%3)==same and ((x//2)%2==(y//2)%2)==side]
            assert len(pairs)==(6 if same else 12)
            c=np.stack([alignment(B[i],B[j]) for i,j in pairs])
            vals[('same' if same else 'other')+('-side' if side else '-across')]=c
    return vals
def run():
    P=pixels()
    (WORK/'status-pixels.json').write_text(json.dumps(P))
    I=index();out={}
    for app in APPINDEX:
        r=[t for t in P if t['app']==app]
        print(app,'pixels',np.mean([t['pixels'] for t in r],0).round(),'L2',np.mean([t['size'] for t in r],0).round())
    for key,Z in signals():
        for i,app in enumerate(APPINDEX[:2]):
            u=Z[I==app].mean(0)
            tab=comparison(Z,u)
            out[key+'-'+app]=tab
        for k,v in cross(Z).items():out[key+'-'+k]=v
    np.savez(WORK/'status-path.npz',**out)
def summarize_path():
    B=np.load(WORK/'status-path.npz');I=index()
    m={}
    for field in ['read','kv']:
        # For old, only opposite-app. For each new example, use each old reference then average.
        a,b=B[field+'-shelf'],B[field+'-wires']
        X=np.stack([b[j] if k=='shelf' else a[j] if k=='wires' else .5*(a[j]+b[j]) for j,k in enumerate(I)])
        for name,ids in [('old',np.arange(24)),('new',np.arange(24,36))]+[(app,np.flatnonzero(I==app)) for app in APPINDEX]:
            m[field+'-'+name]=X[ids].mean(0)
        for t in ['same-side','same-across','other-side','other-across']:
            m[field+'-'+t]=B[field+'-'+t].mean(0)
    return m
def report():
    m=summarize_path()
    for k in ['old','new','stamp','studio']:
        r=m['read-'+k]
        print(k,'h80',r[:,:,-4:][:,-1,:].round(3).tolist())
        if k in ['old','new']:
            for ix in [5,7,8]:
                b=m['kv-'+k][0,:,[0,5,7,9],ix]
                print(REGIONS[ix],np.round(b.mean(1),3).tolist())
    for k in ['same-side','other-side','same-across','other-across']:
        print(k,'K,V status',m['kv-'+k][0,:,:,5].mean(0)[[0,3,5,7,9]].round(3),'suffix',m['kv-'+k][0,:,:,7].mean(0)[[0,3,5,7,9]].round(3),
               'h',m['read-'+k][0,[5,27,49,79,80]].round(3))
    (WORK/'status-path.json').write_text(json.dumps({k:v.tolist() for k,v in m.items()},allow_nan=False))
def figure():
    m=summarize_path()
    f,A=plt.subplots(2,3,figsize=(15,8.2),layout='constrained')
    stage=np.arange(3,40,4)
    for a,ix,label in zip(A[0],[5,7,8],['Status rectangle','Suffix before last token','Last token']):
        for g,k in enumerate(['old','new']):
            for j,role in enumerate(['K','V']):
                z=m['kv-'+k][0,j,:,ix,0]
                a.plot(stage,z,color=C[g],ls='--' if j else '-',marker='o' if not j else 'v',ms=3.5,label=k.title()+' '+role)
        a.set(title=label,xticks=stage,xlabel='Attention block',ylabel='Status change · cosine',ylim=(-.12,1.06))
        a.axhline(0,c='white',alpha=.35)
    A[0,0].legend(fontsize=8,loc='lower center',ncol=2)
    for a,ix,name in zip(A[1,:2],[0,1],['Alignment to old reference','Size relative to old mean vector']):
        for j,t in enumerate(['Matching','Wrong']):
            for g,key in enumerate(['old','new']):
                a.plot(np.arange(1,81),m['read-'+key][j,1:,ix],color=C[g],ls=['-','--'][j],lw=1.7,label=key.title()+'  ·  '+t)
        a.set(title=name,xlabel='Last position read  ·  h',ylabel=['Cosine','Norm ratio'][ix],xlim=(1,81))
        a.axhline(ix,c='white',alpha=.35)
    A[1,0].legend(fontsize=8,loc='upper right')
    a=A[1,2]
    for j,tag in enumerate(['same-side','same-across','other-side','other-across']):
        a.plot(np.arange(1,81),m['read-'+tag][0,1:],color=C[j],lw=1.7,label=['Same words, same side','Same words, opposite side','Other words, same side','Other words, opposite side'][j])
    a.set(title='Stamp vs Studio at matching choice',xlabel='Last position read  ·  h',ylabel='Cosine between save differences',xlim=(1,81))
    a.axhline(0,c='white',alpha=.35)
    a.legend(fontsize=8,loc='upper right')
    f.suptitle('How far the save indicator travels   /   primary goal  ·  changed only the saved status on each layout',fontsize=15)
    f.text(.5,-.012,'Reference is mean save response in the other original app. New cases use both references separately. Above, selection matches. Status text, color, position and application covary.',ha='center',fontsize=9.7)
    publish('status-path',f,dict(regions=REGIONS,pairs=PAIRS,fields=FIELDS,summary={k:v.tolist() for k,v in m.items()},pixels=read(WORK/'status-pixels.json')))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
