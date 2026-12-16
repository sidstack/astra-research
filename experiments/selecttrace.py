from .trace import *
def select(pod,name,dataset,mode,*ids):
    with contextlib.closing(Trace(pod,name)) as t:
        rows=manifest(dataset)[2]
        for i in ids:
            r=rows[int(i)]
            a,h=t.trial(i,(dataset,r['sha']),int(mode))
            b=read(WORK/'runs'/('stock-'+dataset)/(r['sha']+'.json'))
            print(i,a['pred'],h,flush=True)
            assert a['request']==b['request'] and a['pred']==b['pred'] and a['finish']==b['finish']
            assert h[0] and not h[0][6] and h[0][2]==a['usage']['prompt_tokens'] and h[0][5]>0
            if int(mode)==2:assert h[1] and h[1][4]>0 and not h[1][6]
if __name__=='__main__':select(*sys.argv[1:])
