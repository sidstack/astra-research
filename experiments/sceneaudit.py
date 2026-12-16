"""Visual checks and frozen case hashes for supplemental development. No access to validation or final."""
from .replicate import *
from PIL import Image
from tools.studio import publish,plt
def main():
    f,axes=plt.subplots(4,3,figsize=(17,15),layout='constrained')
    data=verify()
    rows=[]
    for i,a in enumerate(axes.flat):
        m=next(t for t in data if t['layout']==i and t['wrong']==(i//2)%2 and t['saved']==(i//4)%2)
        im=Image.open(scene/(m['sha']+'.png'))
        a.imshow(im);a.axis('off')
        words=', '.join(k+' '+m['labels'][k][v] for k,v in m['goal'].items())
        a.set_title(f"{i+1}. {words}   ·   "+('pending','saved')[m['saved']]+', '+('correct','wrong')[m['wrong']],fontsize=12)
    for m in data:
        r=dict(sha=m['sha'],condition=code(m['layout'],m['wrong'],m['saved']),app=m['app'])
        with tempfile.TemporaryDirectory(dir=root) as td:
            d,t=build(m['layout'],m['wrong'],m['saved'],Path(td)/'saved')
            assert t==m
            for k,b in d.buttons.items():
                assert d.childAt(b.geometry().center())==b and d.rect().contains(b.geometry())
                assert b.fontMetrics().horizontalAdvance(b.text())<b.width()-15
            assert d.status.fontMetrics().horizontalAdvance(d.status.text())<d.status.width()
            if not t['wrong'] and t['saved']:raw='done'
            else:
                key=(t['target'],t['goal'][t['target']]) if t['wrong'] else 'save'
                x,y=d.center(key);raw=f'click({round(x*1000/W)},{round(y*1000/H)})'
            for bad in ('done','BAD'):
                q=score(d,t,dict(answer=bad,finish='stop'))
                assert q['hit']==(bad=='done' and raw=='done')
            test=score(d,t,dict(answer=raw,finish='stop'))
            assert test['hit'] and not test['premature']
            close(d);r['oracle']=True
        rows.append(r)
    assert len(rows)==48
    print('independent replay, geometry, null and event paths',len(rows))
    publish('replication-design',f,dict(items=rows,lock=json.loads(lock.read_text())))
if __name__=='__main__':main()
