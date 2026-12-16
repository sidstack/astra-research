"""Account for the preference for 1 and test associations with absolute prompt positions."""
from .digit_channel import *
from .opponents import unpack,softmax,rot
from .state import S
from .recurrent import relative
from .attention_gate import project
TASKS=['tracking','verification']
SOURCE=['Prompt 1','Other digits','Other text','Frame 1','Frames 2–6','Start','Label 1','Other choices','Rest of image','End']
def regions(r,t):
    f=r['f']
    P=centers(r)
    B=[[x-25,y-25,50,50] for x,y in P]
    if f=='tracking':
        B+=[[90+156*i-25,135,50,50] for i in range(6)]+[[17,227,146,146]]
    im,a=compass_masks(t,B)
    u=t[2,-1].ravel();M=np.zeros((len(u),len(SOURCE)))
    M[:im[0],0]=u[:im[0]]==16
    M[:im[0],1]=np.isin(u[:im[0]],[15,17,18])
    M[:im[0],2]=1-M[:im[0]].sum(-1)
    if f=='tracking':
        M[im,3]=a[4];M[im,4]=a[5:10].sum(0);M[im,5]=a[10]
    marks=a[:len(P)];marks=marks/np.maximum(marks.sum(0),1)
    M[im,6]=marks[1];M[im,7]=marks.sum(0)-marks[1]
    M[im,8]=1-M[im].sum(1);M[im[-1]+1:,9]=1
    assert M.min()>-1.e-9 and np.allclose(M.sum(1),1.)
    return M
def att(r,x,t,H,b,U):
    q,k,v,y=unpack(t,b//4)
    h=b*2+1;M=regions(r,t)
    p=softmax(q,k.transpose(1,0,2));V=v[np.arange(16)//8]
    Y=np.einsum('ht,htd->hd',p,V)
    assert relative(Y,y)<.01
    _,f,i,z,proj,out=project(b,x[h-1],H[h-1],y.astype('f4'))
    A=(i@U@Wout(b)).reshape(16,256);B=rot(A)*f
    energy=np.einsum('htd,hd->ht',V,B)
    scores=(p*energy)@M
    mass=p@M
    actual=(A*z.reshape(16,256)).sum(1)
    pred=(y*B).sum(1)
    assert np.allclose((B*Y).sum(1),scores.sum(1))
    top=(p*energy).argmax(1);worst=(p*energy).argmin(1)
    return dict(block=b,mass=mass.tolist(),regional=scores.tolist(),coded=actual.tolist(),
         kernel=(pred-scores.sum(1)).tolist(),enc=(actual-pred).tolist(),largest=top.tolist(),lowest=worst.tolist())
def compute(r):
    x,t,_,H=observed(str(r['i']),r['folder'])
    H=H.astype('f8');d=head().astype('f8')
    orient=(d[1]-d.mean(0))*4/3
    gain,y=final_effect(H[-1:].astype('f4'))
    U=gain[0]*orient
    W=np.diff(H,axis=0,prepend=np.zeros_like(H[:1]))@U.ravel()
    err=float(x[-1]@orient-W.sum())
    assert abs(W.sum()-y[0]@orient)<1.e-4
    z=[att(r,x,t,H.astype('f4'),b,U) for b in BLOCKS]
    for j,b in enumerate(BLOCKS):
        z[j]['remainder']=float(W[2*b+1]-sum(z[j]['coded']))
    logits=x@d.T
    return dict(task=r['f'],group=r['group'],case=r['i'],key=r['key'],label=r['label'],pred=int(logits[-1].argmax()),
                logits=logits.tolist(),weight=W.tolist(),other=err,total=float(x[-1]@orient),attention=z)
def run():
    records=[compute(r) for r in cohort() if r['f'] in TASKS]
    (WORK/'constant.json').write_text(json.dumps(records))
def report():
    D=read(WORK/'constant.json')
    for task in TASKS:
        t=[r for r in D if r['task']==task]
        a=np.mean([r['weight'] for r in t],0)
        print(task,np.round([r['total'] for r in t],3),np.round([r['other'] for r in t],3))
        print('largest',[(int(q),round(float(a[q]),3)) for q in np.argsort(-abs(a))[:10]])
        for j,b in enumerate(BLOCKS):
            d=np.mean([r['attention'][j]['regional'] for r in t],0)
            i=abs(d.sum(1)).argmax()
            print(b,i,np.round(d[i],3),'all',np.round(d.sum(0),3))
if __name__=='__main__':
    for op in sys.argv[1:]:globals()[op]()
