"""Offline verification of the four existing locks. No search, generation or file export."""
import gzip,json
import numpy as np
from . import construct as c
from .study_audit import digest,E,OUT,read,write
from .recurrent import relative

def constrained(data):
    # The same constrained optimum must solve the indefinite multiplier system.
    A=data['A'];d=data['d'];C=data['C'];r=data['r']
    assert A.shape==(52,128) and C.shape==(128,128) and np.linalg.matrix_rank(A)==52
    np.testing.assert_allclose(C,C.T,atol=1.e-12)
    np.linalg.cholesky(C)
    G=np.vstack([A,d])
    matrix=np.block([[C,G.T],[G,np.zeros((len(G),len(G)))]])
    b=np.zeros(len(matrix));b[-1]=1.
    answer=np.linalg.solve(matrix,b)
    diff=relative(answer[:128],r)
    assert diff<1.e-8 and np.max(abs(G@r-b[128:]))<1.e-8
    v=data['v'];s=data['sham']
    assert abs(v@s)<1.e-10 and abs(v@v-s@s)<1.e-10
    assert np.array_equal(data['W']@d,v)
    return dict(constraints=len(G),relative_difference=diff,largest_anchor_response=float(np.max(abs(A@r))),
          unit_response=float(d@r),control_dot=float(v@s),equal_energy_error=float(abs(v@v-s@s)))
def address(data):
    A=data['A'];d=data['d'];u=data['v'];W=data['W']
    assert A.shape==(44,192) and np.linalg.matrix_rank(A)==44
    # Compute the constrained direction by subtracting the least-squares reconstruction.
    p=d-A.T@np.linalg.lstsq(A.T,d,rcond=None)[0]
    diff=relative(p/np.linalg.norm(p),u)
    assert diff<1.e-8 and np.max(abs(A@u))<1.e-8
    assert np.array_equal(data['r'],W.T@u)
    return dict(constraints=len(A),relative_difference=diff,largest_anchor_response=float(np.max(abs(A@u))))
def stats_equal(a,b):
    assert set(a)==set(b)
    for k in a:
        if isinstance(a[k],(str,int)) or isinstance(b[k],(str,int)):assert a[k]==b[k],k
        else:np.testing.assert_allclose(a[k],b[k],rtol=1.e-12,atol=1.e-14,err_msg=k)
def run():
    assert __debug__
    agreed=read(E/'program-lock.json')
    initial=read(c.PROG/'math.json')
    assert initial['code']==digest(E/'construct.py') and initial['protocol']==digest(E/'supplement.md')
    assert agreed==initial['lock']==read(c.PROG/'locked.json')
    decoded={key:c.build_writer(h) for h,key in c.SIDES.items()}
    decoded[c.K23]=c.build_address()
    checks={};tensors={};rerr={}
    with np.load(c.PROG/'fits.npz',allow_pickle=False) as z:
        expected=set()
        for key,(data,fit) in decoded.items():
            stats_equal(fit,initial['fit'][key])
            for label,val in data.items():
                if label=='W':continue
                n=key+'-'+label
                if label=='r' and key!=c.K23:
                    rerr[key]=relative(val,z[n])
                    assert rerr[key]<1.e-12
                else:assert np.array_equal(val,z[n]),n
                expected.add(n)
            checks[key]=(address if key==c.K23 else constrained)(data)
        assert expected==set(z.files)
    for arm in c.NAMES:
        table={};buf=[]
        for key in c.targets(arm):
            meta,payload,stats=c.change(arm,key,decoded[key][0])
            stats_equal(stats,initial['details'][arm][key])
            table[key]=meta;buf.append(payload)
        raw=json.dumps(dict(arm=arm,version=1,tensors=table)).encode()+b'\n'+b''.join(buf)
        compressed=gzip.compress(raw,compresslevel=8,mtime=0)
        path=c.PROG/(arm+'.gz')
        assert compressed==path.read_bytes() and c.sha(compressed)==agreed[arm]
        tensors[arm]={k:s['result'] for k,s in table.items()}
    out=dict(programs=agreed,fit_arrays=len(expected),exact_fit_arrays=len(expected)-len(rerr),
             writer_relative_error=rerr,checks=checks,results=tensors)
    evidence=OUT/'programs.json'
    if evidence.is_file():
        # Preserve the first verification record. Alternative BLAS accumulation may differ.
        prior=read(evidence)
        for k in ('programs','results','fit_arrays','exact_fit_arrays'):assert out[k]==prior[k]
        assert prior['writer_relative_error'].keys()==rerr.keys()
        assert max(prior['writer_relative_error'].values())<1.e-12
        assert prior['checks'].keys()==checks.keys()
        for k in checks:
            assert checks[k]['constraints']==prior['checks'][k]['constraints']
            assert prior['checks'][k]['relative_difference']<1.e-8
    else:write(evidence,out)
    print('Fit arrays',len(expected),'relative discrepancies on writer coefficients',rerr)
    print('Exact match on all program bytes',list(tensors))
    print('Largest relative solution discrepancy',max(v['relative_difference'] for v in checks.values()))
if __name__=='__main__':run()
