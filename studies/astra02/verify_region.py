from regions import *
# Identity, opposite-mover donor, permuted token control and donor from other pose.
for j in (18,0,9,15):
 for k in (1,2):
    t=f'vispi_{j}_{k}'
    wrong=f'vispi_{j}_{3-k}'
    ix=list(range(80))+list(range(240,300))
    s='-1.image'
    for tag,donor in [('id',t),('shuf',wrong),('pose',f'vispi_{(j+9)%24}_{k}')]:
        # only use poses with existing clean captures
        if tag=='pose':donor=f'vispi_{ {18:15,15:18,0:9,9:0}[j]}_{k}'
        data=patch_region(donor,t,s,ix)
        if tag=='shuf':
            orig=data[s][:]
            perm=ix[:]
            random.Random(43).shuffle(perm)
            for i,h in zip(ix,perm):data[s][i*16384:(i+1)*16384]=orig[h*16384:(h+1)*16384]
        new=t+tag
        run(new,j+k,j,data)
        if tag=='id':assert read(new,'40.logits')==read(t,'40.logits')
