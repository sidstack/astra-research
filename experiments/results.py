"""Build decision provenance and compact plots from independently rechecked development records."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from .screen import PI,BASE,ID,ARMS,artifact
from .radplanes import NAMES
from .metrics import WORK,episodes,read
from .study_audit import OUT,E,digest,write
from tools.studio import publish,plt

MODE={
    'merge':'Scale deviations from four-slot mean in merger FC1',
    'patch':'Scale deviations from 16×16 spatial mean per channel plane',
    'pos':'Scale deviations from per-channel spatial mean across 2304 positions',
    'gain':'Scale merger FC2 weight and bias',
    'query':'Scale 1 + Q normalization gain in block 31',
    'swap':'Exact base K, QG, V and O payloads in five full-attention blocks',
    'amp':'Double BF16 column-group scales at 36/9 and 38/12',
    'bound':'Preservation-constrained state difference along existing output at 36/9 and 38/12',
    'sham':'Same incoming coefficients, orthogonal output with equal ideal norm',
    'address':'Double projection on a fixed Shelf direction before B23 K norm in group 0 rows 64–255'}
def tag(t):
    if t['stage']=='control':return {'pi':'stock','noop':'roundtrip','base':'refbase'}[t['name']]
    return ('scr-' if t['stage']=='original' else 'supp-')+t['name']
def provenance():
    r=read(OUT/'decision.json')
    frozen=read(E/'program-lock.json')
    allrows=r['arms'];arms=[];checks=read(OUT/'replay.json')
    assert len(checks)==12
    assert [v['name'] for v in allrows if v['stage']=='original']==ARMS
    for t in allrows:
        n=t['name'];q=artifact(tag(t));info=q['export']
        assert t['artifact']==q['digest']
        report=dict(phase=t['stage'],name=n,checkpoint_sha256=q['digest'],format='RAD v2',served_id=q['model'],
                    engine_sha256=q['exe'],source_config_sha256=q['source'],scratch_config_sha256=q['config'])
        if info:
            report['parent_sha256']=info['parent']
            report['export_record_sha256']=digest(WORK/q['pod']/q['tag']/'export.json')
            if n=='noop':
                report['change']='Byte-identical Pi'
            else:
                mode=n.split('_')[0];report['change']=MODE[mode]
                if n in NAMES:report['program_sha256']=frozen[n]
                elif mode=='swap':
                    report['donor_sha256']=BASE
                    report['blocks']=list(range(3,20,4) if n=='swap_early' else range(23,40,4))
                else:report['multiplier']=1+info['delta']
            report['tensors']=[{'key':e['key'],'from':e['source'],'to':e['result']} for e in info['edits']]
        if 'desktop' in t:
            a=tag(t) if t['stage']!='original' else 'top-'+n
            rr=checks[a]
            assert rr['guards']==96 and all(rr['desktop'][j]==t['desktop'][j] for j in ['saved','success','invalid','first','done'])
            assert artifact(a)['digest']==t['artifact']
            report['success_ids']=[u['id'] for u in episodes(a+'-dev') if u['success']]
        if 'screen' in t:report['screen_correct']=t['screen']['correct']
        if 'failed' in t:report['failed_gates']=t['failed']
        arms.append(report)
    assert not r['original'] and not r['supplemental']
    assert {n['program_sha256'] for n in arms if 'program_sha256' in n}==set(frozen.values())
    ext=artifact('supp-noop');assert ext['digest']==PI
    doc=dict(version=1,assay='development only',original_count=len(ARMS),supplemental_count=len(NAMES),
             selected=None,decision_sha256=digest(OUT/'decision.json'),locks=r['locks'],
             expanded_noop_sha256=ext['digest'],expanded_fields=[t['key'] for t in ext['export']['edits']],artifacts=arms)
    write(E/'provenance.json',doc)
def panels():
    r=read(OUT/'decision.json')
    a=r['arms']
    dev=[v for v in a if 'desktop' in v and v['name']!='noop']
    guards=['coding','generation','reasoning','language','grounding','tools']
    Z=read(OUT/'replay.json')
    c=read(WORK/'status-live-summary.json')
    y=np.array(c['scores'])
    x=read(WORK/'wording-states.json')['panels']
    paired=y[6,1].mean(1)[:,8];all31=y[7,1].mean(1)[:,8]
    assert np.all(paired>all31) and np.all(paired>0)
    d=dict(controls=r['replication_control'],tags=[v['name'] for v in dev],
        complete=[v['desktop']['success'] for v in dev],persisted=[v['desktop']['saved'] for v in dev],
        invalid=[v['desktop']['invalid'] for v in dev],turns=[v['desktop']['steps'] for v in dev],
        guards=guards,counts=[[v['guard'][k]['after'] for k in guards] for v in dev],
        desktop=[dict(name=v['name'],**v['desktop'],repeat=v.get('repeat',{}).get('correct'),
                      failures=v.get('failed',[]),new=v.get('replication',{})) for v in dev],
        queries=r['resources'],replayed=dict(episodes=sum(b.get('desktop',{}).get('layouts',0) for b in Z.values()),
            turns=sum(b.get('desktop',{}).get('turns',0) for b in Z.values()),guards=sum(b.get('guards',0) for b in Z.values()),
            new=sum(b.get('replication',{}).get('rows',0) for b in Z.values())),
        state=[dict(app=k,layouts=len(x[k]['layout']),rank=x[k]['rank'][-1][0],midpoint=x[k]['zero'][-1][0],
                    output=x[k]['zero'][-1][3]) for k in ['shelf','wires','stamp','studio']],
        swap=dict(labels=['31 / 5,6','All at 31'],wrong=y[6:8,1,:,:,8].mean((1,2)).tolist(),
            pending=y[6:8,0,:,:,8].mean((1,2)).tolist(),layouts=c['cases'],pair=paired.tolist(),whole=all31.tolist(),
            wins=int((paired>all31).sum()),n=len(paired)),
        screen=[dict(name=t['name'],**t['screen']) for t in a if t['stage']=='original'])
    write(OUT/'panels.json',d)
    print('verified',d['replayed'])
def figure():
    d=read(OUT/'panels.json');names=d['tags'];m=d['desktop'];n=len(names)
    cyan='#72e7cd';purple='#c598ef';orange='#ffbd7b';red='#ff8f95'
    f,ax=plt.subplots(1,3,figsize=(15.5,6.5),layout='constrained',width_ratios=[1.04,1.22,1.28])
    y=np.arange(n)
    for a in ax:
        a.set(ylim=(n-.45,-.65),yticks=y,yticklabels=[])
        for j in [1.5,4.5]:a.axhline(j,c='white',ls='--',alpha=.26)
    a=ax[0];a.set_yticks(y,names)
    for vals,c,label in [(d['persisted'],'#375a74','Goal on disk'),(d['complete'],cyan,'Plus exact completion')]:
        a.barh(y,vals,color=c,label=label,height=.59)
        for j,v in enumerate(vals):a.text(v+.33,j,str(v),va='center',c='white',fontsize=9)
    a.axvline(4,ls=':',color=orange,alpha=.8)
    a.set(xlim=(0,25),xticks=[0,4,8,12,16,20,24],title='Strict desktop  ·  24 episodes',xlabel='Orange line is the four-success floor')
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.225),fontsize=8,ncol=2)
    a=ax[1]
    for j,r in enumerate(m):
        if j==0:v=d['controls']
        elif r['new']:v=r['new']
        else:
            a.text(0,j,'Unmeasured',color='#a4b9cc',va='center',fontsize=9)
            continue
        for k,(val,col) in enumerate([(v['next'],cyan),(v['status'],purple)]):
            z=j+.27*(k-.5)
            a.barh(z,val,height=.235,color=col,label=['Strict progress','State classification'][k] if j==0 else None)
            a.text(val+.55,z,str(val),va='center',c='white',fontsize=9)
    a.set(xlim=(0,48),title='New apps  ·  48 states',xlabel='Correct at first decision',xticks=np.arange(0,49,8))
    a.legend(loc='lower center',bbox_to_anchor=(.5,-.225),fontsize=8,ncol=2)
    a=ax[2];v=np.array(d['counts'])
    for i,j in np.ndindex(v.shape):
        c=red if v[i,j]<v[0,j] else cyan if v[i,j]>v[0,j] else '#263e55'
        a.add_patch(plt.Rectangle((j-.47,i-.39),.94,.78,fc=c))
        a.text(j,i,str(v[i,j]),va='center',ha='center',c='#122333' if v[i,j]!=v[0,j] else 'white',fontsize=10)
    a.set(xlim=(-.5,5.5),xticks=range(6),xticklabels=['Code','Write','Reason','Lang.','Ground','Tool'],
          title='Preservation checks  ·  16 each',xlabel='Code = predict output    Write = expression')
    a.tick_params(axis='x',labelsize=9)
    f.suptitle('Retain Pi    /    reference, three original promotions and four separate development trials',fontsize=15)
    f.text(.5,-.018,'No premature completions. The byte-identical control matched Pi. Bound and sham completed exactly the same three tasks. Validation and final sets remain sealed.',ha='center',fontsize=10)
    publish('study-decision',f,d)
if __name__=='__main__':
    for name in sys.argv[1:]:globals()[name]()
