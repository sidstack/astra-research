from patch import *
t,d=sys.argv[1:]
def multi(hs):
 out={}
 for k in ['39.codes','39.scales']:
    v,w=read(t,k),read(d,k)
    n=len(v)//16
    out[k]=b''.join((w if j in hs else v)[j*n:(j+1)*n] for j in range(16))
 return out
for hs in [(8,11),(7,9),(8,15),(8,5)]:
 trial(t+'group'+'_'.join(map(str,hs)),changes=multi(hs))
for site in ['39.mix','39.shared','39.ffn']:
 x,y=[bf(read(a,site)) for a in [t,d]]
 delta=[b-a for a,b in zip(x,y)]
 import random
 random.Random(2718).shuffle(delta)
 trial(t+site.replace('.','')+'matched',changes={site:encode([a+b for a,b in zip(x,delta)])})
