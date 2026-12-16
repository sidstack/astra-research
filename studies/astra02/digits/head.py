from test import *
m,d=sys.argv[1:]
for key in ['d7','d28','g0','g7']:
 dst,src=['c'+a+key for a in [m,d]]
 p=position(key)
 for h in range(16):
    changes={}
    for site in ['39.codes','39.scales']:
        v,w=read(dst,site),read(src,site)
        assert len(v)==len(w) and len(v)%16==0
        n=len(v)//16
        changes[site]=v[:h*n]+w[h*n:(h+1)*n]+v[(h+1)*n:]
    tag='x'+m+key+'_head'+str(h)
    r=trial(tag,key,p,changes)
    assert tokens(r)[:p]==tokens(result(dst))[:p]==tokens(result(src))[:p]
    print(tag,text(r)[:32],flush=True)
