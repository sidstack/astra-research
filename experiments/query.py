from .attention import *
def subset(dataset,sets='0'):
    return [str(i) for i,a in enumerate(manifest(dataset)[2]) if a['group'].split('-')[1] in sets]
def prepare(folder,dataset,dest,sets='0',blocks='3,27,31,35,39',values='75,125'):
    ids=subset(dataset,sets)
    out=WORK/'plans'/dest;out.mkdir(exist_ok=False,parents=True)
    plan=[]
    for i in ids:
        ans,x,d=load(folder,i)
        for block in list(map(int,blocks.split(','))):
            ix=block//4;assert ix*4+3==block
            q=d[32,ix]
            for gain in ([100] if block==int(blocks.split(',')[0]) else [])+list(map(int,values.split(','))):
                z=(q*np.float32(gain*.01)).view('<u4')
                code=((z+32767+((z>>16)&1))>>16).astype('<u2')
                b=code.tobytes()
                if gain==100:assert np.array_equal(bf(b).reshape(q.shape),q)
                tag=f'i{i}-b{block}-g{gain}'
                (out/(tag+'.bin')).write_bytes(b)
                plan.append(dict(tag=tag,kind=f'b{block}-g{gain}',folder=folder,i=i,block=block,gain=gain,ref=ans['ref'],params=[8,ix,-1,1],sha=sha(b)))
    (out/'plan.json').write_text(json.dumps(plan))
    print(len(plan))
def assess(name):
    out=WORK/'trace'/name;plan=read(WORK/'plans'/name/'plan.json')
    records=[]
    for t in plan:
        p=out/t['tag'];hd,_=decode(p/'d.trace')
        assert hd['swap']==1
        ans,x,d=load(name,t['tag'])
        src,y,e=load(t['folder'],t['i'])
        assert src['request']==ans['request']
        v=d[32,t['block']//4]
        assert sha((v.view('<u4')>>16).astype('<u2').tobytes())==t['sha']
        r=manifest(ans['ref'][0])[2][int(t['i'])]
        assert r['sha']==ans['ref'][1]
        a,b=y[-1]@head().T,x[-1]@head().T
        delta=b-a;delta-=delta.mean()
        if t['gain']==100:assert np.array_equal(a,b) and src['pred']==ans['pred']
        records.append(dict(**t,group=r['group'],family=r['family'],label=r['answer'],before=src['pred'],after=ans['pred'],diff=delta.tolist(),
            effect=float(delta[r['answer']]),net=int(ans['pred']==r['answer'])-int(src['pred']==r['answer'])))
    (out/'scores.json').write_text(json.dumps(records))
    for kind in dict.fromkeys(t['kind'] for t in records):
        rr=[t for t in records if t['kind']==kind]
        print(kind,len(rr),sum(t['net'] for t in rr),sum(t['before']!=t['after'] for t in rr),round(float(np.mean([t['effect'] for t in rr])),3))
if __name__=='__main__':
    if sys.argv[1]=='subset':print(*subset(*sys.argv[2:]))
    else:globals()[sys.argv[1]](*sys.argv[2:])
