import json,math,statistics,itertools
from pathlib import Path
D=json.load(open('run/analysis.json'))
def report():
 out={}
 for arm in D:
    groups={}
    for r,z in zip(D['ctrl']['motion'],D[arm]['motion'],strict=True):
        assert (r['i'],r['h'])==(z['i'],z['h'])
        j=min(r['i'],r['h'])//3
        if None in [r['margin'],z['margin']]:continue
        groups.setdefault(j,{'red':[],'blue':[]})[r['label']].append(z['margin']-r['margin'])
    complete=[g for g in groups if len(groups[g]['red'])==2 and len(groups[g]['blue'])==2]
    assert complete
    u=[statistics.mean(groups[g]['red']) for g in complete]
    v=[statistics.mean(groups[g]['blue']) for g in complete]
    def test(x):
        obs=sum(x)
        return sum(abs(sum(y))>=abs(obs)-1e-8 for y in itertools.product(*[(i,-i) for i in x]))/2**len(x)
    bias=[(a+b)/2 for a,b in zip(u,v)]
    discrimin=[(a-b)/2 for a,b in zip(u,v)]
    mean=statistics.mean
    out[arm]=dict(camera=complete,red=mean(u),blue=mean(v),bias=mean(bias),separation_change=2*mean(discrimin),bias_by_camera=bias,half_separation_by_camera=discrimin,signflip_bias=test(bias),signflip_discrimination=test(discrimin))
    print(arm,len(complete),*[round(v,3) for v in (mean(u),mean(v),mean(bias),2*mean(discrimin),test(bias),test(discrimin))])
 Path('run/bias.json').write_text(json.dumps(out,indent=2))
report()
