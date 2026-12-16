from patch import *
def direction(tag,other,site,control=False):
 x,y=[bf(read(a,site)) for a in [tag,other]]
 d=[b-a for a,b in zip(x,y)]
 if control:random.Random(2718).shuffle(d)
 dot=sum(a*b for a,b in zip(x,d))/sum(a*a for a in d)
 return {site:encode([a-dot*b for a,b in zip(x,d)])}
def tests(t,d):
 for site in ['39.mix','39.shared','39.ffn']:
    for mode in ['wrong','remove','random','id','opp']:
        if mode=='wrong':data={site:read(d+'cf',site)}
        elif mode=='opp':data={site:read(t+'cf',site)}
        elif mode=='id':data={site:read(t,site)}
        else:data=direction(t,d,site,mode=='random')
        trial(t+site.replace('.','')+mode,changes=data)
 for h in [8,11]:
    for suffix,donor in [('wrong',d+'cf'),('id',t),('cf',t+'cf')]:
        trial(t+'head'+str(h)+suffix,changes=patch(t,donor,[39],head=h))
 trial(t+'jointshared',changes=patch(t,d,[39],head=8)|patch(t,d,[39],site='shared'))
 # Route weight crossover, preserving matched IDs, equal reserve mass for unpaired slots.
 ids=lambda tag:struct.unpack('8i',read(tag,'39.ids'))
 weights=lambda tag:bf(read(tag,'39.weights'))
 tw,dw=weights(t),weights(d)
 common=set(ids(t))&set(ids(d))
 new=[dw[ids(d).index(i)] if i in common else w for i,w in zip(ids(t),tw)]
 trial(t+'reweight',changes={'39.weights':encode([w/sum(new) for w in new])})
 combo={f'39.expert{a}':read(d,'39.expert'+str(ids(d).index(i))) for a,i in enumerate(ids(t)) if i in common}
 trial(t+'commonexpert',changes=combo)
 for j in [3,6,9,12,15,21]:
    for k in [1,2]:
        u=t[0]+str(j)+'_'+str(k);v=d[0]+str(j)+'_'+str(k)
        for site in ['mix','shared','h8']:
            trial(u+site,j+k,j,patch(u,v,[39],head=8) if site=='h8' else patch(u,v,[39],site=site))
if __name__=='__main__':tests(*sys.argv[1:])
