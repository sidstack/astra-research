import contextlib,io,json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from tools import tasks,runner as r,studio

class TestLab(unittest.TestCase):
    def setUp(self):
        self.s=tempfile.TemporaryDirectory()
        self.addCleanup(self.s.cleanup)
        root=patch.object(r,'WORK',Path(self.s.name));root.start();self.addCleanup(root.stop)
    def test_balanced(self):
        stamp=tasks.generate(r.WORK/'scenes/a',82,2)
        self.assertEqual(stamp,tasks.generate(r.WORK/'scenes/b',82,2))
        root,h,rows=r.manifest('a')
        self.assertEqual(len(rows),56)
        self.assertEqual(len({x['sha'] for x in rows}),56)
        self.assertEqual(stamp,h)
        for row in rows:self.assertEqual(r.sha((root/(row['sha']+'.png')).read_bytes()),row['sha'])
        for g in {x['group'] for x in rows}:
            group=[x for x in rows if x['group']==g]
            self.assertEqual(sorted(x['answer'] for x in group),list(range(4)))
            self.assertEqual(len({x['question'] for x in group}),1)
    def test_controller(self):
        tasks.generate(r.WORK/'scenes/unit',541,1)
        def mock(path,data,isolated):
            x=json.loads(data)
            self.assertEqual(set(x['messages'][1]['content'][0]),{'type','text'})
            self.assertEqual(len(x['messages']),2)
            return dict(model=r.ID,choices=[dict(message={'content':'3'},finish_reason='stop')])
        with patch.object(r,'api',mock),patch.object(r,'status',lambda:[(r.ID,'ready')]),contextlib.redirect_stdout(io.StringIO()):
            for key in ['first','second','first']:
                r.run(SimpleNamespace(dataset='unit',model=r.ID,artifact=None,name=key,endpoint='resident',effort='off'))
            score=r.grade('first')
            self.assertEqual(score['overall']['constant'],7)
            self.assertEqual(score['overall']['correct'],7)
            self.assertEqual(score['verification']['false_accepts'],3)
            self.assertEqual(score['overall']['complete'],0)
            self.assertEqual(r.compare('first','second')['overall']['fixed'],0)
            studio.draw('first','second')
            c=r.WORK/'runs/second/config.json'
            obj=r.read(c);obj['effort']='high';c.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):r.compare('first','second')
    def test_figures(self):
        a=np.arange(12).reshape(4,3)
        for name,obj in [('a',dict(image=np.zeros((12,12,3)),attention=a[None])),
          ('b',dict(activation=a,group=np.arange(4)%2)),('c',dict(before=a,after=a+1)),
          ('d',dict(strength=np.arange(4),score=a))]:
            p=r.WORK/'data.npz';np.savez(p,**obj)
            with contextlib.redirect_stdout(io.StringIO()):studio.visualize(name,p)
            b=r.WORK/'figures'/name
            self.assertEqual(r.read(b.with_suffix('.json'))['sha256'],r.sha(b.with_suffix('.png').read_bytes()))
    def test_names(self):
        for x in ['../lab','/dev/null','','.git','a/b']:
            with self.assertRaises(ValueError):r.label(x)
