"""Differentiate requested name, order and the field needing repair, at constant configuration."""
from .transfer_read import *
from .weightpath import masks,ideal_keys
from .reproles import basis
from .attention import quant,weights
import itertools
from pathlib import Path

PAIRS=[(5,[0,4]),(5,[8,14]),(7,[5,6]),(8,[3]),(9,[8,11])]
TITLES=['B15 key map','23 / 0,4','23 / 8,14','31 / 5,6','35 / 3','39 / 8,11']
def field_masks(t,r):
    scores=[];rois=[]
    for key in ('Voice','Track'):
        im,m=masks(t,r['geometry'][key])
        z=r['goal'][key]
        assert np.allclose(m.sum(1),m.sum(1)[0])
        target=m[z];others=(m.sum(0)-target)/3
        scores.append((target-others)/target.sum())
        rois.append(target)
    return np.stack(scores),np.stack(rois),im
def collect():
    v=basis()
    assert sha(v.tobytes())==read(WORK/'figures/replication-map.json')['metrics']['basis']
    doc=archived();rows=[]
    for j,r in enumerate(doc):
        if r['app']!='studio':continue
        for order in (0,1):
            a,x,t=load('newroles',f'{j}-{order}')
            assert a['version']==r['sha']
            norm,roi,im=field_masks(t,r)
            keys=quant(t[30,3].reshape(-1,2,256))[im].reshape(600,512)
            z=keys@v
            fields=[(z@norm.T).tolist()]
            A=[];Foil=[]
            for h,hh in PAIRS:
                att=weights(t[32,h].reshape(16,256),quant(t[30,h].reshape(-1,2,256)))
                avg=att[hh].mean(0)[im]
                A.append(avg.tolist())
                fields.append((100*avg@roi.T).tolist())
                Foil.append((100*avg@norm.T*roi.sum(1)).tolist())
            rows.append(dict(layout=r['layout'],order=order,wrong=r['wrong'],saved=r['saved'],target=r['target'],j=j,
                 request=a['request'],image=a['version'],scores=fields,contrast=Foil,heads=A,key=z.tolist(),
                 projection=float(x[-1]@contrast())))
    assert len(rows)==48
    z=sorted(rows,key=lambda t:tuple(t[k] for k in ('layout','wrong','saved','order')))
    for a,b in zip(z[::2],z[1::2]):assert a['image']==b['image'] and a['request']!=b['request']
    (WORK/'trace/newroles/field.json').write_text(json.dumps(z))
    return z
def summarize(z,k):
    vals=np.array([t[k] for t in z]).reshape(6,2,2,2,-1,2)
    targeted=np.array([1 if r['target']=='Voice' else -1 for r in z[::8]])
    d=vals[...,0]-vals[...,1]
    # Voice - Track. First name gets half the paired change. Marked field is one of the two.
    effects=np.stack([-d.mean((1,2,3)),.5*(d[:,:,:,0]-d[:,:,:,1]).mean((1,2)),
                   (d[:,1]-d[:,0]).mean((1,2))*targeted[:,None],d[:,1].mean((1,2))*targeted[:,None]],axis=1)
    order_error=(d[:,1].mean(1)-d[:,0].mean(1))*targeted[:,None,None]
    return dict(per_order_error=order_error.tolist(),per_order_positive=(order_error>0).sum(0).tolist(),mean=effects.mean(0).tolist(),positive=(effects>0).sum(0).tolist(),by_layout=effects.tolist(),
         target=['Voice' if x==1 else 'Track' for x in targeted],fields=vals.tolist())
def run():
    z=collect();M=summarize(z,'scores');U=summarize(z,'contrast')
    names=['Track − Voice','First-name effect','Change with error','Target advantage\nwhen wrong']
    f,axs=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    d=np.array(M['by_layout'])
    for j,ax in enumerate(axs.ravel()):
        for a in range(4):
            y=d[:,a,j]
            for ii,clr in enumerate(['#6edbc1','#f2ab66']):
                ax.scatter(a+np.linspace(-.135,.135,6)[ii::2],y[ii::2],s=28,alpha=.91,color=clr,
                           label=['Voice varies','Track varies'][ii] if a==0 else None)
            ax.scatter(a,y.mean(),color='white',marker='_',lw=2,s=240)
        ax.set(title=TITLES[j],xticks=range(4),xticklabels=names,ylabel='Key score difference' if not j else 'Mass difference    ·    pp')
        ax.tick_params(axis='x',labelsize=8,rotation=16);ax.axhline(0,color='white',lw=.7,ls=':')
        if j==1:ax.legend(ncols=2,loc='lower center',bbox_to_anchor=(.5,1.08),fontsize=9)
        print(TITLES[j],np.round(d[:,:,j].mean(0),4),(d[:,:,j]>0).sum(0))
    f.suptitle('Studio    ·    6 layouts × 4 states × 2 orders     /     shape and manipulated field are confounded')
    publish('field-roles',f,dict(measures=names,labels=TITLES,absolute=M,foil_adjusted=U,source=sha((WORK/'trace/newroles/field.json').read_bytes())))
if __name__=='__main__':run()
