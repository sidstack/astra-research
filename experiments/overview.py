from tools.studio import publish,plt,np,R,Image,NAMES
import json
p=R.WORK/'audit'
with (p/'tensors.jsonl').open() as f:
 summaries=json.loads(next(f))
 rows=list(map(json.loads,f))
assert len(rows)==22149
changed=[r[0] for r in rows if r[-1]!=r[-2]]
s=np.fromfile(p/'samples.bin','<u2').astype('uint32')
x,y,z=np.split((s<<16).view('<f4'),[512*4608,512*4608+288*1536])
x=x.reshape(512,4,1152);y=y.reshape(288,3,2,16,16);z=z.reshape(48,48,128)
assert all(np.isfinite(a).all() for a in [x,y,z])
basis=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
q=(basis@x)**2
energy=q.sum((0,2))/q.sum()
ratio=q.sum(2)/q.sum((1,2))[:,None]
f,ax=plt.subplots(2,3,figsize=(13,6.8),layout='constrained')
mask=np.array([[f'blk.{i}.attn_{k}.weight' in changed for i in range(40)] for k in ['k','qg','v','output']])
ax[0,0].imshow(mask,aspect='auto',cmap='cividis');ax[0,0].set(yticks=range(4),yticklabels=['K','QG','V','O'],title='Base → Pi   ·   changed payloads',xlabel='Decoder block')
ax[0,1].imshow(np.sqrt((y.sum(2)**2).mean((0,1))),cmap='magma');ax[0,1].set_title('Static patch kernel RMS   ·   288 filters')
z0=z-z.mean((0,1));v=(z0**2).mean(2)**.5
ax[0,2].imshow(v);ax[0,2].set_title('Position RMS after centering   ·   128 ch')
c=np.corrcoef(x.transpose(1,0,2).reshape(4,-1))
ax[1,0].imshow(c,vmin=-1,vmax=1,cmap='RdBu_r')
for i,j in np.ndindex(4,4):ax[1,0].text(i,j,f'{c[i,j]:.2f}',ha='center',va='center',color='white' if i==j else 'black')
ax[1,0].set(title='Merger FC1   ·   slot correlation',xticks=range(4),yticks=range(4))
ax[1,1].bar(['DC','Δ1','Δ2','Δ12'],energy,color=['#66dcc8']+['#f3b56f']*3)
ax[1,1].axhline(.25,color='white',ls=':');ax[1,1].set(title='Energy fraction by slot contrast')
ax[1,2].hist(ratio[:,0],bins=np.linspace(0,1,26),color='#66dcc8');ax[1,2].set(title='DC fraction per sampled unit',xlabel='Fraction',ylabel='Unit count')
publish('anatomy',f,dict(summaries=summaries,entries=len(rows),changed=changed,vision=sum(r[0].startswith('v.') for r in rows),correlation=c.tolist(),energy=energy.tolist(),medianDC=float(np.median(ratio[:,0])),p10p90=np.percentile(ratio[:,0],[10,90]).tolist(),pos=[float(v.min()),float(v.max())],samples=R.sha((p/'samples.bin').read_bytes())))
f,axes=plt.subplots(4,2,figsize=(12,14),layout='constrained')
cfg,cases=R.load_run('pi-first')
for ax,k in zip(axes.flat,NAMES):
 r=next(r for r in cases if r['family']==k)
 im=Image.open(R.WORK/'scenes'/'compass'/(r['sha']+'.png'))
 ax.imshow(im);ax.axis('off');ax.set_title(f"{k}  ·  expected {r['answer']}  /  Pi {r['pred']}")
axes[-1,-1].axis('off')
publish('contact',f,dict(config=cfg,items=cases))
