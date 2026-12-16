"""Collect and compare the locked development-only treatments. No input from the blind evaluator."""
from .screen import *
from .radplanes import NAMES,targets,SHAPES
from tools.studio import publish,plt
OUT=WORK/'programs'
REPL=WORK/'replication'
LOCK=Path('experiments/program-lock.json')
tag=lambda arm:'supp-'+arm
def identity(arm):
    t=tag(arm);r=artifact(t)
    assert r['arm']==arm and r['peak'] is not None
    assert r['source']==artifact('stock')['source']
    if arm not in ['pi','noop']:
        assert r['config']==artifact('roundtrip')['config']
        info=read(OUT/'math.json')
        assert r['export']['program']==read(LOCK)[arm]==info['lock'][arm]
        for e in r['export']['edits']:
            b=info['details'][arm][e['key']]
            assert all(e[k]==b[k] for k in ('changed','source','result'))
        assert [e['key'] for e in r['export']['edits']]==targets(arm)
    elif arm=='noop':
        assert {e['key'] for e in r['export']['edits'] if 'rebuilt' in e}==set(SHAPES)
    elif arm=='pi':assert r['config']==artifact('stock')['config']
    return r
def replay(arm):
    from .readtrace import load
    r=identity(arm);t=tag(arm)
    m=read(REPL/'manifest.json');assert len(m)==48
    assert read(Path('experiments/replication.json'))['screens']==sha((REPL/'manifest.json').read_bytes())
    c=read(WORK/'relay'/(t+'-replicate')/'config.json')
    assert c['model']==ID and c['artifact']==r['digest'] and c['interface']=='strict'
    cfg,Z=load_run(t+'-status')
    assert cfg['model']==ID and cfg['artifact']==r['digest'] and cfg['effort']=='off'
    assert cfg['sha']==read(Path('experiments/replication.json'))['status']
    V=read(REPL/(t+'-replicate')/'results.json')
    out=[]
    for i,(x,y,z) in enumerate(zip(m,V,Z,strict=True)):
        assert x['sha']==y['sha']==z['sha'] and z['answer']==x['answer']
        assert y['finish']!='transport' and z['finish']!='transport'
        assert x['app']==z['family']
        if arm=='pi':
            a,_,_=load('newroles',f'{i}-0')
            assert all(y[k]==a[k] for k in ('request','finish','answer'))
        dec=x['decode'][z['pred']] if z['pred'] is not None else -1
        ok=dec>=0
        item=dict(layout=x['layout'],app=x['app'],condition=x['wrong']*2+x['saved'],requests=[y['request'],z['request']],
               observation=y['sha'],status=z['hit'],status_selected=ok and dec//2==x['wrong'],
               status_saved=ok and dec%2==x['saved'],dec=dec,
               next=y['hit'],first_done=y['done'],false=y['premature'],invalid=y['invalid'],click=y['xy'],key=y['clicked'],
               finish=y['finish'],answer_sha=sha(y['answer'].encode()),action_ms=y['ms'],choice_ms=z['ms'])
        out.append(item)
    assert sorted((x['layout'],x['condition']) for x in out)==[(i,c) for i in range(12) for c in range(4)]
    return out
ENDPOINTS=('next','false','invalid','first_done','status','status_selected','status_saved')
def totals(rows):
    q={k:sum(r[k] for r in rows) for k in ENDPOINTS}
    q.update(n=len(rows),perfect=sum(sum(r['status'] for r in rows if r['layout']==i)==4 for i in range(12)))
    return q
def controls():
    a,b=replay('pi'),replay('noop')
    for t,u in zip(a,b):
        assert all(t[k]==u[k] for k in t.keys()-{'action_ms','choice_ms'}),(t,u)
    eq=equivalence(tag('pi')+'-status',tag('noop')+'-status')
    assert not eq['changes']
    ref=dict(pi=identity('pi'),noop=identity('noop'),stock=a,copy=b,summary=totals(a),same=eq)
    print('Replication control equality',ref['summary'])
    return ref
def replcompare(A,B):
    assert all(a['requests']==b['requests'] for a,b in zip(A,B,strict=True))
    result={}
    for k in ENDPOINTS:
        d=[int(b[k])-int(a[k]) for a,b in zip(A,B)]
        by_layout=[sum(t for t,x in zip(d,A) if x['layout']==i) for i in range(12)]
        by_app={app:sum(t for t,x in zip(d,A) if x['app']==app) for app in ['stamp','studio']}
        rng=np.random.default_rng(5382)
        interval=np.percentile(rng.choice(by_layout,(10000,12)).sum(1),[2.5,97.5])
        result[k]=dict(gain=d.count(1),loss=d.count(-1),net=sum(d),by_layout=by_layout,by_app=by_app,ci=interval.tolist())
    return result
def candidate(arm,ref):
    r=identity(arm);t=tag(arm)
    for ds in ('dev','preserve','codecheck'):
        c=read(WORK/'relay'/(t+'-'+ds)/'config.json')
        assert c['interface']=='strict' and c['model']==ID and c['artifact']==r['digest']
    dev=paired('stock-dev',t+'-dev');noop=paired('roundtrip-dev',t+'-dev')
    x=dev['after'];y=dev['before']
    guard=paired_guard('stock',t)
    replayed=replay(arm);extra=totals(replayed)
    changes=replcompare(ref['stock'],replayed)
    flags=dict(dev=x['success']>=y['success']+2,noop=x['success']>noop['before']['success'],false_done=x['premature']<=y['premature'],
          median=x['median']<=1.1*y['median'],p95=x['p95']<=1.2*y['p95'],tools=not guard['tools']['losses'],
          action=changes['next']['net']>=2,classified=changes['status']['net']>=2,
          action_apps=min(changes['next']['by_app'].values())>=-1,class_apps=min(changes['status']['by_app'].values())>=-1,
          accepted=changes['false']['net']<=0,factor_saved=changes['status_saved']['net']>=0,factor_selection=changes['status_selected']['net']>=0,
          **{'preserve_'+k:v['after']>=v['before'] for k,v in guard.items()})
    return dict(**r,dev=dev,noop=noop,guard=guard,replication=replayed,summary=extra,changes=changes,flags=flags)
def gate():
    ref=controls();out={a:candidate(a,ref) for a in NAMES}
    s=out['sham'];u=out['bound']
    s['flags']['intervention']=False
    u['flags'].update(above_sham=u['summary']['next']>s['summary']['next'] and u['summary']['status']>s['summary']['status']
        and u['dev']['after']['success']>=s['dev']['after']['success'])
    passed=[k for k,r in out.items() if all(r['flags'].values())]
    def rank_key(k):
        r=out[k]['dev']['after']
        return (-r['success'],r['premature'],r['p95'])
    selection=min(passed,key=rank_key) if passed else 'address'
    assert len({r['digest'] for r in out.values()})==4
    for arm,v in out.items():print(arm,v['dev']['after'],v['summary'],[k for k,t in v['flags'].items() if not t])
    doc=dict(ref=ref,arms=out,passed=passed,repeat=selection)
    p=OUT/'preliminary.json'
    if p.exists():assert read(p)==doc
    else:p.write_text(json.dumps(doc,indent=2))
    print('Development',passed,'Repeat',selection)
    return doc
def choice():print(read(OUT/'preliminary.json')['repeat'])
def finish():
    d=gate();arm=d['repeat'];t='check-'+arm
    identity2=artifact(t)
    assert identity2['digest']==d['arms'][arm]['digest'] and identity2['config']==d['arms'][arm]['config']
    result=pair('repeat','stock',t)
    eligible=(arm in d['passed'] and result['net']/168>=-.02)
    ref={}
    idx=np.arange(4096)[:,None]
    flip=1-2*((idx>>np.arange(12))&1)
    for k in ('status','next'):
        D=np.array([d['arms'][a]['changes'][k]['by_layout'] for a in NAMES])
        diffs=D.sum(1);null=flip@D.T
        ref[k]=dict(order=list(NAMES),net=diffs.tolist(),raw=(abs(null)>=abs(diffs)).mean(0).tolist(),
            maximum=(abs(null).max(1)[:,None]>=abs(diffs)).mean(0).tolist())
    doc=dict(**d,secondary=dict(artifact=identity2,repeat=result,signs=ref),screen_pass=eligible,
            deployment=False,validation=False,final=False)
    p=OUT/'development.json'
    if p.exists():assert read(p)==doc
    else:p.write_text(json.dumps(doc,indent=2))
    print('Diagnostic',arm,'repeat',result['correct'],'preliminary gates and repeat pass',eligible)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
