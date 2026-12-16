from test import *
import random
def combo(m,other,k,sites,label,kind):
 dst,src=['c'+a+k for a in [m,other]]
 p=position(k)
 changes={}
 for site in sites:
    x,y=bf(read(dst,site)),bf(read(src,site))
    delta=[b-a for a,b in zip(x,y)]
    if kind=='shuffle':random.Random(810).shuffle(delta)
    if kind=='remove':
        norm=sum(a*a for a in delta)
        scale=-sum(a*b for a,b in zip(x,delta))/norm if norm else 0
        delta=[scale*a for a in delta]
    if kind=='amplify':delta=[2*a for a in delta]
    changes[site]=encode([a+b for a,b in zip(x,delta)])
 tag='x'+m+k+'_'+label+kind
 r=trial(tag,k,p,changes)
 assert tokens(r)[:p]==tokens(result(dst))[:p]==tokens(result(src))[:p]
 print(tag,text(r)[:32],flush=True)
if __name__=='__main__':
 t,d=sys.argv[1:]
 for k in ['d7','d24','d26','d28','d29','g0','g7','g31','g49']:
    for site in ['39.ffn','3.mix','19.ffn']:
        for kind in ['remove','shuffle','amplify']:
            combo(t,d,k,[site],site.replace('.',''),kind)
    for layers,name in [([3,7],'early'),([23,27,31,35],'midlate'),(list(range(3,40,4)),'all')]:
        for kind in ['pair','shuffle']:
            combo(t,d,k,[f'{i}.mix' for i in layers],name,kind)
