"""Paired causal localization of desktop state. Work only on dev first turns."""
from .intervene import load,decode,read,WORK,sha,tobf,bf,Image,np,sys,json
from .attention import decode_att
from tools.studio import publish,plt
S=['clean','pending','wrong']
def actions():
    with (WORK/'audit/actions.bin').open('rb') as f:
        words=list(json.loads(f.readline()))
        head=[]
        for key in words:
            code=np.frombuffer(f.read(2048),'i1').reshape(16,128)
            head.append((code*bf(f.read(32))[:,None]).ravel())
        assert not f.read()
    return words,np.stack(head)
def plan(dest,stage='vision'):
    out=WORK/'plans'/dest
    out.mkdir(exist_ok=False,parents=True)
    plans=[]
    for i in range(24):
        folder='deskmm' if stage=='vision' else 'deskres'
        ac,xc,dc=load(folder,f'{i}-clean')
        for c in S[1:]:
            a,x,d=load(folder,f'{i}-{c}')
            for k in range(2,6):assert np.array_equal(dc[k,-1],d[k,-1])
            def add(kind,params,array):
                tag=f'{i}-{c}-{kind}';blob=tobf(array)
                (out/(tag+'.bin')).write_bytes(blob)
                plans.append(dict(tag=tag,kind=kind,case=i,condition=c,params=params,sha=sha(blob),folder=folder))
            if stage=='vision':
                def raster(k):return np.array(Image.open(WORK/'repair'/'resume-strict'/f'{i}-{k}'/'0.png').convert('RGB'))
                mask=(raster(c)!=raster('clean')).any(-1)
                assert mask.shape==(640,960) and mask.any()
                rc=d[4,-1][1:,d[5,-1][0]];rc-=rc.min(1,keepdims=True)
                assert np.array_equal(rc[0]*30+rc[1],np.arange(600))
                exact=mask.reshape(20,32,30,32).any((1,3))
                near=np.lib.stride_tricks.sliding_window_view(np.pad(exact,1),(3,3)).any((-2,-1))
                far=np.zeros(600,bool)
                yy,xx=np.where(exact)
                dist=((rc[0,:,None]-yy)**2+(rc[1,:,None]-xx)**2).min(-1)
                far[np.argsort(-dist,kind='stable')[:near.sum()]]=True
                assert not (far&near.ravel()).any()
                for tag,region in [('local',near),('outside',~near),('far',far),('whole',np.ones(600,bool)),('self',np.zeros(600,bool))]:
                    add(tag,[4,-1,0,600],np.where(region.reshape(-1,1),dc[6,-1],d[6,-1]))
                    plans[-1].update(tokens=int(region.sum()),pixels=int(mask.sum()))
            else:
                assert stage=='residual'
                for h in [0,32,48,56,64,72,78]:
                    add('h'+str(h),[6,h,-1,1],dc[23,h])
                add('self',[6,56,-1,1],d[23,56])
    (out/'plan.json').write_text(json.dumps(plans))
    print('Patches',len(plans))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
