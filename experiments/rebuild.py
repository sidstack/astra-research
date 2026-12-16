"""Re-run the listed offline analyses in a private temporary Atlas copy without their outputs."""
from pathlib import Path
from .study_audit import WORK,OUT,digest,sources,write
import os,shutil,sys,subprocess,tempfile,json

TOP="""phase-odds command-route command-route-summary command-cues command-controls command-closure command-edits
command-linear command-linear-summary command-trajectory command-response command-ffn command-ffn-edits ffn-content
ffn-summary wording-rows wording-states wording-response wording-summary factor-order factor-summary status-pixels
status-path status-phase status-exchange status-sources status-contour status-live status-live-summary match-heads
match-keys match-downstream match-causal direct-transport late-attention last-self shared-terms suffix-availability
value-split value-receivers"""
NPZ="""command-linear command-fixed wording wording-coords factor-grid status-path status-query status-exchange
status-sources shared-value suffix-value suffix-availability"""
FIG="""screen dev-gates command-response command-linear command-trajectory command-ffn ffn-content wording-plane
wording-response factor-transfer status-path status-exchange status-sources status-use match-causal direct-transport
late-attention last-self shared-value value-origin value-split value-receivers study-decision"""
STEPS="""metrics stock-dev roundtrip-dev refbase-dev
screen decision
realize verify
supp_eval finish
evidence screens decision_plot
command_route check measure report
command_stats description test closure
command_edits run report
command_linear compute summarize curve
command_response compute_effects report draw
command_last experiment report
command_end_figures linear controls ffn
ffn_content run report figure
wording cache experiment samples summarize picture moves
status_geometry execute report plot
status_path run report figure
status_exchange capture_grid evaluate analyze picture
status_sources extract summary graph
status_use boundary causal report figures
match_causal pair keys downstream summarize_all plot
residual_transport run report view
late_attention collect summary draw
self_attention collect report draw
shared_value gather compute report draw
value_origin collect compute report draw
value_split compute report draw
value_receivers compute report recap draw"""
STAGES=STEPS.splitlines()+['study_audit decision','results provenance panels figure']
ROOT=WORK.parent
def requested():
    targets=[WORK/(n+'.json') for n in TOP.split()]+[WORK/(n+'.npz') for n in NPZ.split()]
    targets.extend(WORK/'figures'/(n+'.'+s) for n in FIG.split() for s in ('html','png','json'))
    targets.extend([OUT/'decision.json',OUT/'panels.json',ROOT/'experiments/provenance.json'])
    assert all(p.is_file() for p in targets) and len(targets)==len(set(targets))
    return {p.relative_to(ROOT) for p in targets}
def copy_inputs(stage,targets):
    paths=[]
    for folder in ['experiments','tools']:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.extend(p for p in sources() if p!=OUT/'rebuild.json' and p.parent!=WORK/'figures')
    paths.extend(p for p in (WORK/'figures').glob('*.json') if p not in paths)
    count=0
    for p in paths:
        assert p.is_file() and not p.is_symlink() and p.is_relative_to(ROOT)
        name=p.relative_to(ROOT)
        assert 'referee' not in name.parts
        if name in targets:continue
        out=stage/name
        assert not out.exists()
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,out)
        count+=1
    assert not any((stage/n).exists() for n in targets)
    assert not (stage/'work/referee').exists()
    print('Private copy ready',count,'inputs, withheld',len(targets),'outputs',flush=True)
def rebuild(create=False):
    assert __debug__ and Path.cwd()==ROOT
    targets=requested()
    names=['bin/atlas python -m experiments.'+s for s in STEPS.splitlines()]
    assert '\n'.join(names) in (ROOT/'REPRODUCE.md').read_text()
    expected={str(n):digest(ROOT/n) for n in sorted(targets)}
    with tempfile.TemporaryDirectory(dir=OUT,prefix='rebuild-') as tmp:
        p=Path(tmp)
        copy_inputs(p,targets)
        env=os.environ.copy();env.pop('PYTHONPATH',None)
        env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
        for s in STAGES:
            print('Stage',s,flush=True)
            mod,*args=s.split()
            with (p/'last.log').open('w') as log:
                r=subprocess.run([sys.executable,'-m','experiments.'+mod,*args],cwd=p,env=env,stdout=log,stderr=subprocess.STDOUT)
            if r.returncode:
                print((p/'last.log').read_text()[-1600:],flush=True)
                raise RuntimeError(s)
        diff=[]
        for n,h in expected.items():
            if not (p/n).is_file():diff.append(['missing',n])
            elif digest(p/n)!=h:diff.append(['different',n])
        if diff:
            print('Differences',diff,flush=True)
            raise AssertionError('Offline results do not match')
    meta=dict(operations=STAGES,figures=len(FIG.split()),withheld_files=len(targets),exact_sha256=expected)
    if create:
        assert not (OUT/'rebuild.json').exists()
        write(OUT/'rebuild.json',meta)
    else:assert json.loads((OUT/'rebuild.json').read_text())==meta
    print('Verified byte equality and removed private copy',len(targets),'checked outputs',flush=True)
if __name__=='__main__':
    if sys.argv[1:] not in [['verify'],['record']]:raise ValueError('verify or record')
    rebuild(sys.argv[1]=='record')
