"""Offline end-to-end audit. Never walk the referee tree or execute a generation."""
import json, hashlib, sys, re, html, base64
from pathlib import Path
from . import screen, supp_eval, realize, metrics
from .checks import paired_guard
from .metrics import WORK, read

E=Path('experiments')
OUT=WORK/'evidence'
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if p.is_file() and p.read_text()==data:return
    if (OUT/'evidence.sha256').exists():raise ValueError(f'Changed sealed evidence {p.name}')
    tmp=p.with_suffix('.tmp')
    tmp.write_text(data)
    tmp.replace(p)
def fixed():
    frozen=read(E/'frozen.json')
    for name in ['desktops','splits','referee']:
        assert frozen[name]==digest(E/(name+'.py'))
    other=read(E/'replication.json')
    for k,p in dict(code=E/'replicate.py',screens=WORK/'replication/manifest.json',status=WORK/'scenes/status/manifest.json').items():
        assert other[k]==digest(p)
    design=read(E/'splits.json')
    assert not (E/'lock.json').exists()
    for name in ('compass','repeat'):
        assert design[name]==digest(WORK/'scenes'/name/'manifest.json')
    bridge={'bridge0':'2bb93655613d2de0177b83bdeb5f3108742151707c66196f7b7c7a8b0c65b649',
            'bridge1':'4990fb7a21cf34b7f840197ad1e0600836c051254daf1fe6b5e40d883eba63c1'}
    for name,h in bridge.items():
        assert h==digest(WORK/'scenes'/name/'manifest.json')
    datasets={k:design[k] for k in ['compass','repeat']}|bridge|{'status':other['status']}
    for p in (WORK/'runs').glob('*/config.json'):
        c=read(p)
        assert datasets[c['dataset']]==c['sha']
    desktop={}
    for p in (WORK/'relay').glob('*/config.json'):
        c=read(p)
        if c.get('job')=='referee':
            assert c['args'][0]=='dev'
            desktop[p.parent.name]=c
    assert set(desktop)=={p.name for p in (WORK/'desktop').iterdir()}
    return dict(evaluator=frozen,splits=design,development=datasets,replication=other,
        primary_runs=len(desktop),scored_splits=['dev'],blind_data_read=False)
def desktop(tag):
    name=tag+'-dev'
    root=WORK/'desktop'/name
    relay=WORK/'relay'/name
    config=read(relay/'config.json')
    assert config['interface']=='strict' and config['args'][0]=='dev'
    assert config['artifact']==screen.artifact(tag)['digest']
    wire=iter(map(json.loads,(relay/'http.jsonl').read_text().splitlines()))
    out=metrics.episodes(name)
    for i,t in enumerate(out):
        p=root/str(i)
        assert read(p/'result.json')==t
        steps=read(p/'actions.json')
        assert len(steps)==t['steps']<=6 and len(steps)>0
        assert [s['ms'] for s in steps]==t['times']
        for j,s in enumerate(steps):
            q=next(wire)
            assert q['limit']==64 and all(s[k]==q[k] for k in ('request','finish','usage','ms'))
            assert s['image']==digest(p/f'{j}.png')
        trajectory=json.dumps([(s['image'],s['answer']) for s in steps],sort_keys=True).encode()
        assert t['trajectory']==hashlib.sha256(trajectory).hexdigest()
        assert t['done']==(steps[-1]['finish']=='stop' and steps[-1]['answer'].strip()=='done')
        assert t['success']==(t['done'] and not t['premature'])
        assert not t['success'] or t['saved']
        assert t['invalid']==sum(s['xy'] is None for s in steps)-int(t['done'])
    assert next(wire,None) is None and len({t['trajectory'] for t in out})==24
    return metrics.summary(out)
def controls():
    windows=[]
    for d in sorted(WORK.glob('lab-*'),key=lambda r:int((r/'began').read_text())):
        begin=int((d/'began').read_text())
        end=int((d/'handed-back').read_text())
        assert 0<end-begin<=90*60
        assert read(d/'handback-status')==[[screen.ID,'ready']]
        name=f'handback{len(windows)+1}'
        q=read(WORK/'smoke'/name/'responses.json')
        assert [(s['answer'],s['finish']) for s in q]==[('fern','stop'),('pine','stop')]
        assert read(WORK/'relay'/name/'config.json')['model']==screen.ID
        windows.append(dict(start=begin,end=end,seconds=end-begin,live_checks=len(q)))
    assert len(windows)==3
    total=sum(t['seconds'] for t in windows)
    assert total<=240*60
    resources=metrics.budget()
    assert resources['calls']<=14000 and resources['max_tokens']<=1250000
    assert not resources['transport'] and resources['http_minutes']<=325
    return dict(**resources,windows=windows,exclusive_seconds=total)
def decision():
    skeleton=fixed()
    consumed=controls()
    paths=[WORK/'screen.json',WORK/'original-decision.json',WORK/'programs/preliminary.json',WORK/'programs/development.json']
    before={str(p.relative_to(WORK.parent)):digest(p) for p in paths}
    screen.decision()
    realize.verify()
    supp_eval.finish()
    assert before=={str(p.relative_to(WORK.parent)):digest(p) for p in paths}
    screen_data,orig,_,supp=map(read,paths)
    assert orig['selected'] is None and not any(t['eligible'] for t in orig['arms'])
    assert not supp['passed'] and not any(supp[k] for k in ('screen_pass','deployment','validation','final'))
    arms=[]
    def add(q,stage,detail=None):
        a=q['arm']
        t=dict(stage=stage,name=a,artifact=q['digest'],peak_bytes=q['peak'],engine=q['exe'],
            config=q['config'],source=q['source'])
        if q['export']:
            t['edits']=[{k:m[k] for k in ('key','source','result')} for m in q['export']['edits']]
        if 'net' in q:
            t['screen']={k:q[k] for k in ('n','correct','net','fixed','lost','ci')}
        if detail:
            t['desktop']=desktop(detail['tag'])
            pair=detail.get('dev',detail.get('paired'))
            if pair:
                assert t['desktop']==pair['after']
                t['paired']={k:v for k,v in pair.items() if k not in ('before','after')}
                t['failed']=[k for k,v in detail['flags'].items() if not v]
            t['guard']=paired_guard('stock',detail['tag'])
            if stage=='control':
                rep=screen.pair('repeat','stock',detail['tag'])
            else:
                rep=detail.get('repeat')
            if stage=='supplemental':
                t['replication']=detail['summary']
                t['replication_net']={k:v['net'] for k,v in detail['changes'].items()}
                if supp['repeat']==a:rep=supp['secondary']['repeat']
            if rep:t['repeat']={k:rep[k] for k in ('correct','net','fixed','lost')}
        arms.append(t)
    for c in screen_data['controls']:add(c,'control',c)
    promoted={t['arm']:t for t in orig['arms']}
    assert list(promoted)==screen_data['promote']
    for q in screen_data['rows']:add(q,'original',promoted.get(q['arm']))
    for q in supp['arms'].values():add(q,'supplemental',q)
    assert len(arms)==3+12+4 and len({r['artifact'] for r in arms})==18
    out=dict(decision='retain unchanged Pi',original=orig['selected'],supplemental=supp['passed'],
        validation=False,final=False,resources=consumed,freeze=skeleton,locks=before,
        replication_control=supp['ref']['summary'],arms=arms)
    write(OUT/'decision.json',out)
    print('Confirmed decisions,',len(arms),'records,',sum(t['desktop']['steps'] for t in arms if 'desktop' in t),'strict desktop turns')
def section(name):
    for title,prefixes in [
        ('01   Decisions and controls','screen dev-gates supplemental weight-realization collateral live- interfaces state-errors reasoning-budget checkpoint-composition trajectory action-readback anatomy boundary study pi-first-score'),
        ('02   Control identity and persistence','binding target- state- replication ground- role- field- key- local- match- factor- spatial-emergence raster- comparator softmax routing status- value- shared-value'),
        ('03   Causal routes','memory recurrent single- late- head- sender- opposite- downstream- query-account write- prefix- query- direct- causal last-self'),
        ('04   Choice of action and spelling','action- word- lexical- command- expert- ffn- wording-'),
        ('05   Direction and motion','angle- arrow- direction- axis- cross- mark motion moving- spatial-erasure signed- turn-table'),
        ('06   Printed answers and spatial rules','digit- choice- depth- rule- spatial-phase vision-scale verification verify- broadcast conditional-'),
        ('07   Visual and layer controls','')]:
        if not prefixes or any(name.startswith(t) for t in prefixes.split()):return title
def figures():
    root=WORK/'figures'
    keys={p.stem for p in root.glob('*.png')}
    paired={p.stem for p in root.glob('*.json')}
    assert paired=={p.stem for p in root.glob('*.html') if p.name!='index.html'} and keys-paired=={'bridge-contact'} and paired<=keys
    items=[]
    for name in sorted(keys,key=lambda n:(section(n),n)):
        assert re.fullmatch('[a-z0-9-]+',name)
        stem=root/name
        png=stem.with_suffix('.png')
        key=digest(png)
        if name in paired:
            p=stem.with_suffix('.json')
            assert read(p)['sha256']==key and 'metrics' in read(p)
            body=stem.with_suffix('.html').read_bytes()
            assert base64.b64encode(png.read_bytes()) in body and html.escape(p.read_text()).encode() in body
        items.append(dict(name=name,section=section(name),sha256=key,metrics=name in paired))
    index=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Astra · Development evidence</title>
<style>
body{margin:3vw auto;width:94vw;max-width:1450px;background:#0c1521;color:#ecf5ff;font:16px/1.55 system-ui}
main{display:grid;gap:18px;grid-template-columns:repeat(auto-fit,minmax(min(350px,100%),1fr))}
h1{margin:0}h2{font-size:1.2rem;color:#77e1cd;margin:2.5em 0 1em}h3{margin:.7em 0 .25em;font-size:1rem}
article{background:#122333;border:1px solid #203a51;border-radius:12px;padding:14px}
input{display:block;width:min(30em,95%);padding:.65em;border:1px solid #52738f;border-radius:.4em;background:#152a40;color:inherit;font:inherit;margin:1em 0}
[hidden]{display:none}output{color:#b4c9db}
img{width:100%;aspect-ratio:1.6;object-fit:contain}a{color:#86cfff;margin-right:1em;text-decoration:none}
a:hover{text-decoration:underline}p{color:#acc2d6;max-width:80ch}nav{line-height:2.2}small{color:#bbd5e4}
</style><header><small>ASTRA LAB &nbsp; / &nbsp; QWEN4 PI &nbsp; / &nbsp; 16 DEC 2026</small>
<h1>Development evidence</h1>
<p>Retain Pi. No weight program passed the development gates. Validation and final evaluation remain sealed.
Open a panel for its full resolution image or use the measurements link to inspect its numerical evidence. The bridge contact sheet displays stimuli only.</p>
<nav><a href="../../REPORT.md">Study report</a><a href="../../REPRODUCE.md">Verification</a>
<a href="../../experiments/METHODS.md">Methods</a><a href="../evidence/panels.json">Decision data</a></nav>
<label>Find a plot by name or topic<input id="find" type="search" placeholder="Try status, command or motion"></label>
<output id="count" aria-live="polite"></output></header>''']
    sections=sorted(set(t['section'] for t in items))
    index.append('<nav>'+''.join(f'<a href="#s{i}">{s}</a> ' for i,s in enumerate(sections))+'</nav>')
    for i,s in enumerate(sections):
        index.append(f'<h2 id="s{i}">{s}</h2><main>')
        for t in (u for u in items if u['section']==s):
            n=t['name']
            link=f'<a href="{n}.json">Measurements</a> <a href="{n}.html">Paired view</a>' if t['metrics'] else 'Stimuli only'
            index.append(f'<article><a href="{n}.png"><img loading="lazy" alt="{n}" src="{n}.png"></a><h3>{n}</h3>{link}</article>')
        index.append('</main>')
    index.append("""<script>
const field=document.querySelector('#find'), rows=Array.from(document.querySelectorAll('article'))
function filter(){
 const words=field.value.toLowerCase().split(/[\\s-]+/).filter(Boolean)
 let count=0
 for(const item of rows){
  const heading=item.parentElement.previousElementSibling
  const text=(heading.textContent+' '+item.querySelector('h3').textContent).toLowerCase()
  item.hidden=!words.every(word=>text.includes(word))
  if(!item.hidden)count++
 }
 document.querySelectorAll('main').forEach(main=>{
  main.previousElementSibling.hidden=main.hidden=!main.querySelector('article:not([hidden])')
 })
 document.querySelector('#count').textContent=count+' of '+rows.length+' images'
}
field.addEventListener('input',filter)
filter()
</script></html>""")
    write(OUT/'figures.json',items)
    p=WORK/'figures/index.html'
    data='\n'.join(index)
    if not p.is_file() or p.read_text()!=data:
        if (OUT/'evidence.sha256').exists():raise ValueError('Changed sealed gallery')
        p.write_text(data)
    print('Verified',len(paired),'PNG, JSON and HTML sets, plus one standalone stimulus sheet')
def sources():
    # Explicit inclusion. Never traverse work/referee, environment files, credentials or unrelated directories.
    trees=['audit','sdk','bridge-incomplete','runs','smoke','guard','trace','scenes','relay','plans','programs','desktop','repair','replication','figures']
    for base in [WORK/d for d in trees]+sorted(WORK.glob('lab-*')):
        assert base.is_dir() and not base.is_symlink()
        for p in sorted(base.rglob('*')):
            assert not p.is_symlink()
            if p.is_file():yield p
    for ext in ('.json','.npz','.hash'):
        yield from sorted(WORK.glob('*'+ext))
    for name in ['precision_alts.py','explore_precision.py','qtlib/sums']:
        yield WORK/name
    for name in ['study.tar','first-study.tar','keypatch.tar','programs.tar','prefix/study.tar']:
        yield WORK/'build'/name
    for p in ['decision.json','figures.json','panels.json','replay.json','requests.json','programs.json','tests.json','rebuild.json']:
        yield OUT/p
def manifest(check=False):
    rows=[];size=0
    for path in sources():
        assert not path.is_symlink() and path.is_relative_to(WORK) and 'referee' not in path.parts
        rows.append(digest(path)+'  '+str(path.relative_to(WORK.parent))+'\n')
        size+=path.stat().st_size
    dst=OUT/'evidence.sha256'
    assert rows and len(rows)==len(set(rows))
    if check:
        assert dst.read_text()==''.join(rows),'Mismatch in private evidence manifest'
    else:
        if dst.exists():raise FileExistsError('Existing manifest. Use check to verify.')
        dst.write_text(''.join(rows))
    print('verified' if check else 'sealed',len(rows),'files',size,'bytes',digest(dst))
def check():manifest(True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Audit requires assertions enabled')
    for operation in sys.argv[1:]:globals()[operation]()
