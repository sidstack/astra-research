"""Check early trajectory and comparisons on pre-image rows separate from final token reads."""
from .readtrace import *
from .earlyprobe import CASES
from .recurrent import relative,unpack
from tools.studio import publish,plt
from pathlib import Path
folder='early-rows'
path=WORK/'trace'/folder
def collect():
    rows=[]
    for j,case in enumerate(CASES):
        a,x,t=load(folder,j);b,y,u=load('deskprobe',case)
        assert all(a[k]==b[k] for k in ('request','answer','finish','version'))
        assert np.array_equal(x,y) and t[5,-1].min()>=96
        assert all(np.array_equal(t[k,-1],u[k,-1]) for k in (2,3,4,5))
        assert [v for v in range(17) if (65,v) in t]==list(range(17))
        rows.append(t)
    return rows
def describe(a,b):
    v=(a!=b)
    return dict(relative=relative(a.astype('f8'),b.astype('f8')),elements=int(v.sum()),rows=int(v.any(1).sum()),max=float(np.max(abs(a.astype('f8')-b))),
                 first=int(np.flatnonzero(v.any(1)).min(initial=len(a))))
def initial():
    rows=collect()
    print('dims',[(k,x.shape,str(x.dtype)) for k,x in rows[0].items() if k[0] not in (2,3,4,5,21,65,66)])
    entries=[]
    for i,j in [(0,4),(0,1),(2,3)]:
        a,b=rows[i],rows[j]
        assert a.keys()==b.keys()
        assert all(np.array_equal(a[k,-1],b[k,-1]) for k in (2,3,4,5))
        stats={name:{h:describe(x,b[k,h]) for (k,h),x in a.items() if k==obj} for name,obj in [('read',65),('branch',66)]}
        e=dict(cases=[CASES[i],CASES[j]],summary=stats)
        if i==0 and j==4:assert all(np.array_equal(x,b[k]) for k,x in a.items())
        for name,t in stats.items():
            print(i,j,name,list(t),[(h,v['first'],v['elements'],round(v['relative'],6)) for h,v in t.items()][:10])
        entries.append(e)
    (path/'summary.json').write_text(json.dumps(entries))
if __name__=='__main__':
    for task in sys.argv[1:]:globals()[task]()
