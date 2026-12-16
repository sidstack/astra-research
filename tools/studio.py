"""Generate local development fixtures, inspect evidence and publish self-contained figures."""
import argparse,base64,html,io,json,os,re,tempfile,unittest,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from . import runner as R
from .tasks import generate,NAMES
plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor':'#0c1521','axes.facecolor':'#122333','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'image.cmap':'viridis'})
def publish(name,fig,metrics):
    """Add an arbitrary Matplotlib figure with machine-readable evidence."""
    R.label(name);dest=R.WORK/'figures';dest.mkdir(exist_ok=True,parents=True)
    buf=io.BytesIO();fig.savefig(buf,dpi=132,bbox_inches='tight');plt.close(fig)
    png=buf.getvalue()
    evidence=json.dumps(dict(sha256=R.sha(png),metrics=metrics),allow_nan=False,indent=2)
    body='<!doctype html><meta charset=utf-8><meta http-equiv="refresh" content="6"><title>'+html.escape(name)+'</title><style>body{font:16px system-ui;background:#0c1521;color:#ace8da;max-width:1200px;margin:2rem auto}img{width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h2>'+html.escape(name)+'</h2><img alt="figure" src="data:image/png;base64,'+base64.b64encode(png).decode()+'"><details><summary>Measurements</summary><pre>'+html.escape(evidence)+'</pre></details>'
    for suffix,data in (('png',png),('json',evidence.encode()),('html',body.encode())):
        with tempfile.NamedTemporaryFile(dir=dest,delete=False) as f:f.write(data)
        os.replace(f.name,dest/(name+'.'+suffix))
    print('work/figures/'+name+'.html')
def array(data,dimensions):
    a=np.asarray(data,dtype=np.float64)
    if a.ndim!=dimensions or not np.isfinite(a).all() or not a.size:raise ValueError('invalid array')
    return a
def visualize(name,path):
    """NPZ inputs are numeric, finite, identity aligned by the caller. No pickle deserialization."""
    with np.load(path,allow_pickle=False) as z:
        keys=set(z.files)
        evidence=dict(input=Path(path).name)
        if keys=={'image','attention'}:
            img=array(z['image'],3);a=array(z['attention'],3)
            if img.shape[2]!=3 or len(a)>16 or a.min()<0 or img.min()<0 or img.max()>255:raise ValueError('expected RGB and 1..16 nonnegative grids')
            fig,axes=plt.subplots((len(a)+2)//3,3,squeeze=False,figsize=(14,3.6*((len(a)+2)//3)))
            for ax in axes.flat:ax.axis('off')
            for j,(ax,m) in enumerate(zip(axes.flat,a)):
                h,w=img.shape[:2];ax.imshow(img.astype('uint8'),extent=(0,w,h,0))
                ax.imshow(m,extent=(0,w,h,0),alpha=.7,cmap='magma',vmin=0,vmax=a.max() or 1)
                ax.set_title(f'Grid {j}  ·  sum {m.sum():.5g}')
            evidence.update(shape=list(a.shape),maximum=float(a.max()),mass=a.sum((1,2)).tolist(),peak_yx=[list(map(int,np.unravel_index(x.argmax(),x.shape))) for x in a])
        elif keys=={'before','after'}:
            a=array(z['before'],2);b=array(z['after'],2)
            if a.shape!=b.shape:raise ValueError('unaligned')
            scale=max(abs(a).max(),abs(b).max(),1e-12)
            fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
            for ax,x,title in zip(axes,(a,b,b-a),('Before','After','Difference')):
                m=scale if title!='Difference' else max(abs(x).max(),1e-12)
                im=ax.imshow(x,aspect='auto',cmap='RdBu_r',vmin=-m,vmax=m,interpolation='nearest');ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.6)
            evidence.update(shape=list(a.shape),changed=int(np.count_nonzero(a!=b)),norms=[float(np.linalg.norm(x)) for x in (a,b,b-a)])
        elif keys=={'activation','group'}:
            a=array(z['activation'],2);g=array(z['group'],1)
            if len(g)!=len(a) or min(a.shape)<2:raise ValueError('expected aligned rows')
            u,s,_=np.linalg.svd(a-a.mean(0),full_matrices=False)
            var=s*s/max(float(s@s),1e-30);p=u[:,:2]*s[:2]
            fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
            for k in np.unique(g):axes[0].scatter(*p[g==k].T,label=str(k))
            axes[0].legend();axes[0].set_title('Pooled projection · PC1 / PC2')
            axes[1].plot(np.cumsum(var),color='#66ecc5');axes[1].set_title('Cumulative variance')
            evidence.update(variance=var.tolist(),coordinates=p.tolist(),group=g.tolist())
        elif keys=={'strength','score'}:
            a=array(z['strength'],1);b=array(z['score'],2)
            if len(a)!=len(b):raise ValueError('one row per intervention required')
            fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
            axes[0].plot(a,b,'.',alpha=.28);axes[0].plot(a,b.mean(1),'o',color='#66ecc5');axes[0].set_title('Measured settings · item scores and mean')
            im=axes[1].imshow(b,aspect='auto');axes[1].set_title('Setting by paired item');fig.colorbar(im,ax=axes[1])
            evidence.update(strength=a.tolist(),mean=b.mean(1).tolist(),count=b.shape[1])
        else:raise ValueError('See docs/TOOLS.md for supported NPZ keys')
    with open(path,'rb') as f:evidence['source_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    publish(name,fig,evidence)
def draw(name,second=None):
    first,rows=R.load_run(name)
    score=R.grade(name)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    y=np.arange(7)
    sets=[(name,score)]
    m=dict(config=first,score=score)
    if second:
        m['paired']=R.compare(name,second);m['second']=R.grade(second);sets.append((second,m['second']))
    for j,(tag,v) in enumerate(sets):
        x=[v[f]['correct']/v[f]['n'] for f in NAMES]
        good=[v[f]['complete']/v[f]['groups'] for f in NAMES]
        for ax,vv,t in zip(axes,(x,good),('Decision accuracy','Complete matched groups')):
            ax.barh(y+j*.36,vv,height=.34,label=tag,color=['#67d6c9','#f2ae69'][j])
            ax.set(xlim=(0,1.02),yticks=y,yticklabels=NAMES,title=t);ax.legend()
    publish(name+('-vs-'+second if second else '-score'),fig,m)
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('generate');q.add_argument('dataset',type=R.label);q.add_argument('--seed',type=int,required=True);q.add_argument('--groups',type=int,choices=range(1,33),default=2)
    q=s.add_parser('draw');q.add_argument('name');q.add_argument('second',nargs='?')
    q=s.add_parser('viz');q.add_argument('name');q.add_argument('file')
    s.add_parser('test');a=p.parse_args()
    if a.cmd=='generate':print(generate(R.WORK/'scenes'/a.dataset,a.seed,a.groups))
    if a.cmd=='draw':draw(a.name,a.second)
    if a.cmd=='viz':visualize(a.name,a.file)
    if a.cmd=='test':
        suite=unittest.defaultTestLoader.discover('tests')
        if not suite.countTestCases() or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
if __name__=='__main__':main()
