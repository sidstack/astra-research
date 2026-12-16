"""Visualize the masking of one goal by another, from already measured internal maps."""
from .scales import *
def make():
    cases=read(P/'binding/rows.json');boxes=read(P/'binding/allboxes.json')
    a=np.load(P/'binding/dense.npy')
    permitted=set(np.load(P/'binding/keymap.npz')['case'])
    z=pool(a[:,0,3],3)
    fig,axes=plt.subplots(2,3,figsize=(15,6.8),layout='constrained')
    plot=[]
    for row,app in enumerate(['shelf','wires']):
        i=next(t['i'] for t in cases if t['app']==app and t['i'] in permitted)
        pick=[j for j,t in enumerate(cases) if t['i']==i and t['s']==t['b']==0]
        assert len(pick)==2 and cases[pick[0]]['sha']==cases[pick[1]]['sha']
        names=[boxes[i]['name'][j] for j in boxes[i]['targets']]
        im=Image.open(cases[pick[0]]['im'])
        u,v=z[pick]
        lim=max(np.abs(u).max(),np.abs(v).max())
        for k,(mat,title) in enumerate([(u,names[0]),(v,names[1]),(v-u,'Change in goal')]):
            ax=axes[row,k]
            ax.imshow(im,extent=(0,960,640,0))
            top=lim if k<2 else np.abs(mat).max()
            pic=ax.imshow(mat,extent=(0,960,640,0),interpolation='bilinear',vmin=-top if k==2 else np.min(z[pick]),vmax=top,alpha=.67,cmap='RdBu_r' if k==2 else 'inferno')
            y,x=np.unravel_index(np.argmax(mat),mat.shape)
            ax.plot(x*32+16,y*32+16,marker='+',color='white',ms=18,markeredgewidth=2)
            if k==2:
                r,c=np.unravel_index(np.argmin(mat),mat.shape)
                ax.plot(c*32+16,r*32+16,marker='o',markerfacecolor='none',ms=14,markeredgewidth=2,color='white')
            ax.set_title(f'{app.title()}   ·   '+('destination '+title if k<2 else title+'   ·   red gains, blue losses'))
            ax.axis('off')
            plot.append(dict(layout=i,app=app,names=names,source=cases[pick[0]]['sha'],title=title,matrix=mat.tolist()))
    publish('role-maps',fig,dict(maps=plot,block=15,width=3))
if __name__=='__main__':make()
