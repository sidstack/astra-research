"""Test frame localization on identical token grids before generation."""
from patch import *
def run(tag,i,j,changes=None):
 if (A/tag/'output.json').exists():return
 trial(tag,i,j,changes)
def patch_region(src,dst,site,indices):
 width=16384 if site=='-1.image' else 4096
 assert read(src,'tokens')==read(dst,'tokens')
 x=bytearray(read(dst,site))
 donor=read(src,site)
 assert len(x)==len(donor)==602*width
 for i in indices:
    assert 0<=i<602 and i not in [300,301]
    x[i*width:(i+1)*width]=donor[i*width:(i+1)*width]
 return {site:x}
def main(t,d):
 for j in [18,0,9,15]:
    for k in [1,2]:
        key=f'vis{t}_{j}_{k}'
        run(key,j+k,j)
        orig=(t if k==1 else t+'cf') if j==18 else t[0]+str(j)+'_'+str(k)
        if (A/orig/'40.logits').exists():assert read(key,'40.logits')==read(orig,'40.logits')
    for k in [1,2]:
        x=f'vis{t}_{j}_{k}';other=f'vis{t}_{j}_{3-k}'
        # 15x20 grid from 640x480 and spatial merge 2. Swap entire rows or halves.
        top=range(0,80);band=range(80,240);bottom=range(240,300)
        left=[i for i in band if i%20<10]
        right=[i for i in band if i%20>=10]
        if t=='pi':
            for name,ix in [('all',range(300)),('second',range(302,602)),('left',left),('right',right),('bg',list(top)+list(bottom))]:
                tag=x+name
                run(tag,j+k,j,patch_region(other,x,'-1.image',ix))
                if name=='all':assert read(tag,'40.logits')==read(other,'40.logits')
                if name=='second':assert read(tag,'40.logits')==read(x,'40.logits')
        donor=f'vis{d}_{j}_{k}'
        if not (A/donor/'output.json').exists():continue
        for l in (3,19,35):
            for name,ix in [('first',range(300)),('second',range(302,602)),('both',list(range(300))+list(range(302,602)))]:
                run(x+str(l)+name,j+k,j,patch_region(donor,x,f'{l}.region',ix))
if __name__=='__main__':main(*sys.argv[1:])
