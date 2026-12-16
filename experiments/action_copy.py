"""Do the printed-digit reader and opponents also read command words? Fixed maps, then observed gates."""
from .action_path import *
from .opponents import output,unpack,softmax,rot,relative
from .attention_gate import BLOCKS,gates
from .signed_gate import Wout
from .features import gain
from .recurrent import cosine
CONTEXT=[31,64,102,116,127]
WORDS=['click','done','done','click','done']
REGIONS=['Click','Done','Added done','Example click','Example done','Other instruction','Added text','User','Image','End']
@lru_cache(None)
def fixed(b):
    words,D,c,start,other=basis()
    return output(b,D)
def masks(t,review):
    u=t[2,-1].ravel();n=len(u)
    im=t[5,-1].ravel()
    j=np.flatnonzero(np.isin(u,[4066,2725]))
    assert j.tolist()==CONTEXT[:5 if review else 2]
    assert u[j].tolist()==[4066 if w=='click' else 2725 for w in WORDS[:len(j)]]
    assert not np.any(np.isin(u,[10128,3552]))
    # Common through the no-explanations period, before the newline added by the diagnostic.
    stop=129 if review else 82
    assert u[stop]==248046
    regs=np.zeros((n,len(REGIONS)))
    regs[j,np.arange(len(j))]=1
    regs[:82,5]=1-regs[:82].sum(1)
    regs[82:stop,6]=1-regs[82:stop].sum(1)
    regs[stop:im[0],7]=1
    regs[im,8]=1
    regs[im[-1]+1:,9]=1
    assert np.allclose(regs.sum(1),1.)
    return regs,j
def origins():
    I=[];G=[];allobs={}
    for i in range(24):
        for k in S:
            a,x,d=load('features',f'{i}-{k}')
            H=np.stack([d[25,h].ravel() for h in range(81)])
            g=final_effect(H[-1:])[0][0]
            it=np.stack([gain(d,b*2+1).reshape(4) for b in BLOCKS])
            I.append(it);G.append(g);allobs[i,k]=(it,g,H)
    return np.mean(I,0),np.mean(G,0),allobs
def projection(b,i,g):
    _,D,c,_,_=basis()
    return rot(((D*(i@g))@Wout(b)).reshape(12,16,256))
def score(V,L,j,indices):
    # V are the two shared V banks, L is vocabulary by head by channel.
    at=j[:,None]+np.arange(-1,2)
    S=np.einsum('jhkd,ahd->jhka',V[:,at].transpose(1,0,2,3),L,optimize=True)
    wanted=np.take_along_axis(S,indices[:,None,None,None],axis=-1)
    rank=(S>wanted).sum(-1)+1
    last=(S<wanted).sum(-1)==0
    return rank,last,S
def contribution(q,k,v,y,A,gate,regions):
    W=softmax(q,k.transpose(1,0,2));R=np.einsum('ht,ti,htd->hid',W,regions,v,optimize=True)
    assert relative(R.sum(1),y)<.01
    C=np.einsum('jhD,hiD->hij',A*gate,R)
    t=np.einsum('jhD,hD->hj',A*gate,y)
    R0=np.einsum('jhD,hiD->hij',A,R)
    return W,t,C,R0
def measurement():
    runs={('strict',i,k):('deskprobe',f'{i}-{k}') for i in range(24) for k in S}
    runs.update({('review',i,k):('deskreview',f'{i}-{k}') for i in range(24) for k in S})
    for i,z in enumerate(read(WORK/'replication/manifest.json')):
        runs['new',z['layout'],label(z['wrong'],z['saved'])]='newroles',f'{i}-0'
    db={(t['arm'],t['layout'],t['condition']):t for t in read(WORK/'actions.json') if t['arm'] in ARMS}
    assert len(runs)==len(db)==192
    I,G,H=origins()
    words,D,c,start,other=basis()
    refs=[projection(b,i,G) for b,i in zip(BLOCKS,I)]
    data=[];pairs=[]
    for j,((arm,l,k),(folder,name)) in enumerate(runs.items()):
        record=db[arm,l,k]
        a,x,t=load(folder,name)
        assert a['request']==record['request']
        regions,ids=masks(t,arm=='review')
        wanted=np.array([words.index(w) for w in WORDS[:len(ids)]])
        for m,b in enumerate(BLOCKS):
            h=2*b+1
            q,K,v,y=unpack(t,b//4);V=v[np.arange(16)//8]
            rank,last,U=score(V,fixed(b),ids,wanted)
            orig=H[l,k][2] if arm!='new' else H[0,'clean'][2]
            q0,F,i=gates(b,x[h-1],orig[h-1])
            assert relative(q0[:,64:],q[:,64:])<.02
            W,T,C,R=contribution(q,K,V,y,refs[m],F,regions)
            if arm=='strict':
                inj,g,hs=H[l,k];assert np.allclose(i,inj[m])
                A=projection(b,i,g)
                _,T1,C1,R1=contribution(q,K,V,y,A,F,regions)
                exact=(hs[h]-hs[h-1]).reshape(4,2048)
                observed=(g*exact).sum(0)@D.T
                gap=contrasts(observed-T1.sum(0))
                act=dict(error=gap.tolist(),signal=contrasts(T1).tolist(),cues=contrasts(C1[:,:2]).tolist())
            else:act=None
            raw=contrasts(U)
            identified=np.arange(len(ids))
            vword=np.einsum('jhd,khd->khj',refs[m]*F,V[:,ids].transpose(1,0,2))
            selected=contrasts(vword)
            assert np.allclose(contrasts(C)[:,:len(ids)],selected.transpose(1,0,2)*(W[:,ids,None]))
            data.append(dict(group=arm,layout=l,app=record['app'],condition=k,block=b,request=a['request'],actual=act))
            def padded(a):return np.pad(a,((0,5-len(a)),)+((0,0),)*(a.ndim-1))
            pairs.append(dict(rank=padded(rank),last=padded(last),unit=padded(raw),value=padded(selected),mass=W@regions,
                    direct=contrasts(C),ungated=contrasts(R),kernel=contrasts(T-C.sum(1))))
        if (j+1)%48==0:print(j+1,flush=True)
    np.savez_compressed(WORK/'command-values.npz',**{k:np.stack([t[k] for t in pairs]) for k in pairs[0]})
    (WORK/'command-values.json').write_text(json.dumps(data))
def arrays():
    d=read(WORK/'command-values.json');z=np.load(WORK/'command-values.npz')
    return d,{k:z[k] for k in z.files}
def mask(d,b,arm,k=None):
    return np.array([r['block']==b and r['group']==arm and (not k or r['condition']==k) for r in d])
def summary():
    d,Z=arrays();out=[]
    for arm in ARMS:
        n=5 if arm=='review' else 2
        for b,head in zip(BLOCKS,[0,6,5,8]):
            take=mask(d,b,arm)
            V={k:u[take] for k,u in Z.items()}
            sign=np.array([-1,1,1,-1,1])[:n,None]
            rank=V['rank'][:,:n]
            first=(rank==1).sum(0);last=V['last'][:,:n].sum(0)
            a=V['direct'].mean(0)
            r=V['unit'][:,:n,:,:,4].mean(0)*sign[...,None]
            valid=V['value'][:,:n]
            print(arm,b,'n',len(rank),'first',first[:,head,1].tolist(),'last',last[:,head,1].tolist(),'sign',np.round(r[:,head,1],2))
            outcome=dict(arm=arm,n=len(rank),block=b,first=first.tolist(),last=last.tolist(),
                agreement=(sign*V['unit'][:,:n,:,1,4]>0).sum(0).tolist(),signed=r.tolist(),
                direct=a.tolist(),active=valid.mean(0).tolist(),mass=V['mass'].mean(0).tolist(),by={})
            for k in (S if arm!='new' else OLD):
                pick=mask(d,b,arm,k)
                outcome['by'][k]=dict(n=int(pick.sum()),direct=Z['direct'][pick].mean(0).tolist(),mass=Z['mass'][pick].mean(0).tolist(),
                         value=Z['value'][pick].mean(0).tolist())
            out.append(outcome)
            if b in [31,35,39]:
                print('  all,identity,lower,lex',np.round(a.sum((0,1))[[0,1,3]],2),'head',np.round(a[head].sum(0)[[0,1,3]],2),
                  'words',np.round(a[head,:n,0],3),'mass',np.round(outcome['mass'][head][:n],3))
    (WORK/'command-summary.json').write_text(json.dumps(out))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
