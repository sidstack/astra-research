"""Record the finite source set, study results, environment and the private evidence commitment."""
from pathlib import Path
from importlib import metadata
import base64,hashlib,json,platform,re,sys
from .study_audit import E,WORK,OUT,digest,read,write
ROOT=WORK.parent
SELF=E/'manifest.json'
def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()
def canonical(entries):
    return hash_text(json.dumps(entries,sort_keys=True,separators=(',',':')))
def code():
    paths=[Path(k) for k in ['.gitignore','AGENTS.md','PROMPT.md','README.md','REPORT.md','REPRODUCE.md','requirements.lock']]
    for folder in ['bin','docs','tools','tests','experiments']:
        for q in Path(folder).rglob('*'):
            assert not q.is_symlink()
            if q.is_file() and '__pycache__' not in q.parts and q!=SELF:paths.append(q)
    assert len(set(paths))==len(paths)
    return {str(q):dict(sha256=digest(q),executable=bool(q.stat().st_mode&0o111)) for q in sorted(paths)}
def tracked():
    # On Paseo use git ls-files -z | bin/atlas python -m experiments.inventory tracked
    files={s.decode() for s in sys.stdin.buffer.read().split(b'\0') if s}
    sources=set(code())|{str(SELF)}
    assert files==sources,(files-sources,sources-files)
    print('Tracked source list agrees with inventory including itself',len(files))
def packages():
    versions={}
    for line in Path('requirements.lock').read_text().splitlines():
        name,expected=line.split('==')
        versions[name]=metadata.version(name)
        assert versions[name]==expected
    qt=WORK/'qt';libs=WORK/'qtlib'
    deps={};qtfiles={}
    for d in metadata.distributions(path=[str(qt)]):
        assert d.name in ('PySide6_Essentials','shiboken6') and d.version=='6.12.1'
        for q in d.files:
            assert '..' not in q.parts and not q.is_absolute()
            p=qt/q
            assert not p.is_symlink()
            h=digest(p)
            if q.hash:
                assert q.hash.mode=='sha256'
                assert base64.urlsafe_b64encode(bytes.fromhex(h)).decode().rstrip('=')==q.hash.value
                assert p.stat().st_size==q.size
            else:assert q.name=='RECORD'
            qtfiles[str(q)]=h
        deps[d.name]=dict(version=d.version,entries=len(d.files))
    assert len(deps)==2
    debs={}
    for line in (libs/'sums').read_text().splitlines():
        h,name=line.split('  ')
        assert Path(name).name==name and name.endswith('.deb')
        assert digest(libs/name)==h
        debs[name]=h
    assert len(debs)==11
    installed={}
    for p in sorted((libs/'usr').rglob('*')):
        if p.is_symlink():
            target=p.readlink();assert not target.is_absolute()
            installed[str(p.relative_to(libs))]='link '+str(target)
        elif p.is_file():installed[str(p.relative_to(libs))]=digest(p)
    assert (libs/'fonts.conf').read_text().strip()==f'<fontconfig><dir>{libs}/usr/share/fonts</dir><cachedir>{libs}/fonts</cachedir></fontconfig>'
    return dict(python=platform.python_version(),implementation=platform.python_implementation(),
        system=platform.system(),architecture=platform.machine(),requirements=versions,qt=deps,
        record_tree_sha256=canonical(qtfiles),native_packages=debs,installed_usr_sha256=canonical(installed))
def tests():
    sets={}
    for name in ['tools','research']:
        lines=(WORK/('test-'+name+'.log')).read_text().strip().splitlines()
        assert lines[-1]=='OK'
        labels=[q.split(' ... ')[0] for q in lines if q.endswith(' ... ok')]
        assert len(labels)==len(set(labels)) and len(labels)>0
        assert any(q.startswith('Ran '+str(len(labels))+' tests in ') for q in lines)
        sets[name]=dict(count=len(labels),names=sorted(labels))
    assert sets['tools']['count']==5 and sets['research']['count']==46
    write(OUT/'tests.json',sets)
    print('Verified recorded unittest success for',sum(r['count'] for r in sets.values()),'tests')
def links(require=True):
    counts={}
    for doc in ['REPORT.md','REPRODUCE.md','experiments/METHODS.md']:
        links=re.findall(r'\[[^\]]*\]\(([^)]+)\)',Path(doc).read_text())
        assert links
        for ref in links:
            assert not Path(ref).is_absolute()
            p=Path('REPORT.md') if doc=='experiments/METHODS.md' and ref=='../REPORT.md' else Path(doc).parent/ref
            assert '..' not in p.parts and 'referee' not in p.parts
            if not require and p in (SELF,Path('work/evidence/evidence.sha256')):continue
            assert p.is_file() and not p.is_symlink(),(doc,ref)
        counts[doc]=len(links)
    gallery=WORK/'figures/index.html'
    body=gallery.read_text()
    paths=re.findall('(?:href|src)="([^"]+)"',body)
    for ref in paths:
        if ref.startswith('#'):
            assert 'id="'+ref[1:]+'"' in body
            continue
        assert not Path(ref).is_absolute() and ':' not in ref
        if ref.startswith('../../'):
            assert ref in ['../../REPORT.md','../../REPRODUCE.md','../../experiments/METHODS.md']
        elif '..' in Path(ref).parts:assert ref=='../evidence/panels.json'
        assert (gallery.parent/ref).is_file()
    counts['work/figures/index.html']=len(paths)
    assert body.count('<article>')==len(read(OUT/'figures.json'))
    return counts
def private():
    path=OUT/'evidence.sha256'
    rows=path.read_text().splitlines()
    names={}
    for r in rows:
        h,p=r.split('  ',1)
        name=Path(p)
        assert re.fullmatch('[a-f0-9]{64}',h) and name.is_relative_to('work') and '..' not in name.parts
        assert 'referee' not in name.parts and p not in names
        names[p]=h
    size=sum(Path(p).stat().st_size for p in names)
    return dict(path=str(path.relative_to(ROOT)),sha256=digest(path),files=len(names),bytes=size)
def tables(R,P):
    # Match the report to the independent replay and recompute both kinds of gain from task IDs.
    printed=[[cell.strip() for cell in line.strip('|').split('|')] for line in Path('REPORT.md').read_text().splitlines()
             if line.startswith('|') and not line.startswith('|---')]
    names=['Pi','Byte-identical Pi','Base reference','Patch contrast ×1.15','Output gain ×0.90','Early swap',
           'Pi and no-op','Amp','Bound','Sham','Address']
    data=[line for line in printed if line[0] in names]
    assert [r[0] for r in data]==names
    arms={r['name']:r for r in R['arms']}
    ids={r['name']:set(r['success_ids']) for r in P['artifacts'] if 'success_ids' in r}
    old=ids['pi']
    tags='pi noop base patch_high gain_low swap_early pi amp bound sham address'.split()
    for i,(cells,k) in enumerate(zip(data,tags,strict=True)):
        t=arms[k];d=t['desktop'];now=ids[k]
        assert not d['premature'] and d['n']==24
        assert d['success']==len(now)==int(cells[1]) and d['saved']==int(cells[2])
        comparison=f'{len(now-old)} / {len(old-now)}'
        assert cells[3]==('—' if i in (0,6) else comparison)
        if i<6:
            assert cells[4]==str(d['invalid'])+' / '+str(d['steps'])
            assert cells[5]==str(t['repeat']['correct'])
        else:
            x=t.get('replication',R['replication_control'])
            assert [x['next'],x['status']]==[int(h) for h in cells[4:6]]
        if i!=6:
            ms=[int(d[x]+.5) for x in ('median','p95')]
            assert cells[6]==' / '.join(map(str,ms)),(cells[0],ms)
    assert ids['bound']==ids['sham']
    return len(data)
def results():
    R=read(OUT/'decision.json');P=read(E/'provenance.json')
    A=read(OUT/'requests.json');Z=read(OUT/'rebuild.json')
    D=read(OUT/'panels.json');T=read(OUT/'tests.json');F=read(OUT/'figures.json')
    assert P['decision_sha256']==digest(OUT/'decision.json') and P['locks']==R['locks']
    assert all(digest(Path(p))==h for p,h in P['locks'].items())
    assert P['selected'] is None and not any(R[k] for k in ('original','supplemental','validation','final'))
    assert R['resources']['calls']==A['calls']==A['synthetic']+sum(A['by_kind'].values())
    assert Z['withheld_files']==len(Z['exact_sha256']) and Z['figures']>0
    for p,h in Z['exact_sha256'].items():
        assert Path(p).is_relative_to('work') or p=='experiments/provenance.json'
        assert '..' not in Path(p).parts and 'referee' not in Path(p).parts
        assert digest(Path(p))==h,p
    assert sum(1 for t in F if not t['metrics'])==1
    fits=read(OUT/'programs.json')
    assert fits['programs']==read(E/'program-lock.json')
    for v in P['artifacts']:
        if v['phase']=='supplemental':
            assert fits['results'][v['name']]=={m['key']:m['to'] for m in v['tensors']}
    return dict(table_rows=tables(R,P),programs_reproduced=len(fits['programs']),decision=R['decision'],validation=False,final=False,
        edits=dict(original=P['original_count'],supplemental=P['supplemental_count']),
        resources=R['resources'],requests_verified=A['calls'],capture_pairs=A['by_kind']['trace'],donors=A['donors'],
        replayed=D['replayed'],test_counts={k:v['count'] for k,v in T.items()},
        rebuild=dict(exact_files=Z['withheld_files'],exact_figure_sets=Z['figures']),
        paired_figures=sum(r['metrics'] for r in F),stimulus_sheets=1)
def inventory(check):
    assert Path.cwd()==ROOT
    obj=dict(version=1,source_scope='Tracked study files except this manifest',hash='SHA-256',source=code(),
             private=private(),environment=packages(),linked_files=links(require=check),verified=results())
    if check:
        old=read(SELF)
        assert obj==old,[k for k in obj if obj[k]!=old.get(k)]
    else:
        if SELF.exists():raise FileExistsError('Inventory already recorded. Use verify.')
        # This one-time source commitment is outside the sealed private evidence.
        payload=json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        with SELF.open('x',encoding='utf-8') as handle:
            handle.write(payload)
    print('Verified' if check else 'Recorded',len(obj['source']),'source files and',obj['private']['files'],'private files')
def record():inventory(False)
def verify():inventory(True)
def inspect():
    print('Source',len(code()),'tests',read(OUT/'tests.json')['research']['count'])
    print('Qt',packages()['qt'])
    print('Summary',results())
    print('Links',links(False))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    for op in sys.argv[1:]:
        assert op in ('tests','inspect','record','verify','tracked')
        globals()[op]()
