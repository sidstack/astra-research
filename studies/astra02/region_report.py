from causal import *
def summarize():
 results=[]
 for t in ['base','pi']:
    for j in [0,9,15,18]:
        for k in [1,2]:
            key=f'vis{t}_{j}_{k}'
            if not (A/key/'output.json').exists():continue
            pairs=[]
            if t=='pi':
                other=f'vis{t}_{j}_{3-k}'
                assert read(key+'all','40.logits')==read(other,'40.logits')
                assert read(key+'second','40.logits')==read(key,'40.logits')
                pairs+=['all','left','right','bg','second','id','shuf','pose']
            pairs+=[str(l)+r for l in [3,19,35] for r in ['first','second','both']]
            for p in pairs:
                new=key+p
                if not (A/new/'output.json').exists():continue
                assert data(new)['usage']['prompt_tokens_details']['cached_tokens']==0
                results.append(dict(t=t,j=j,k=k,patch=p,baseline=ans(key),new=ans(new),delta=(1 if k==1 else -1)*(margin(new)-margin(key))))
 Path('run/regions.json').write_text(json.dumps(results,indent=2))
 for t in ['pi','base']:
    for key in sorted({a['patch'] for a in results if a['t']==t}):
        rows=[a for a in results if a['patch']==key and a['t']==t]
        print(t,key,len(rows),round(np.mean([a['delta'] for a in rows]),2),[(a['j'],a['k'],a['new']) for a in rows if a['baseline']!=a['new']])
if __name__=='__main__':summarize()
