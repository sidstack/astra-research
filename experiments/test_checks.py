import unittest,array,sys
from . import rad
sys.modules['rad']=rad
from .exporter import *
from .codecheck import assess
from .interface import normalize
from .paired import render
from .preserve import cases
class Checks(unittest.TestCase):
 def test_roundtrip(self):
    for k in range(65536):
        if k&0x7f80!=0x7f80:self.assertEqual(k,encode(decode(k)))
 def test_opposites(self):
    for method,shape in [('merge',(1,4608)),('patch',(3,256)),('gain',(2048,))]:
        source=array.array('H',[encode(float((j//1152+j)%7+1)) for j in range(math.prod(shape))])
        x=source.tobytes()
        self.assertEqual(bf(x,shape,method,0)[0],x)
        pos,neg=[array.array('H',bf(x,shape,method,d)[0]) for d in (.25,-.25)]
        self.assertNotEqual(pos,neg)
        self.assertLess(max(abs(lut[p]+lut[q]-2*lut[o]) for p,q,o in zip(pos,neg,source)),.05)
 def test_interface(self):
    for raw,mode,answer in [('Done.','syntax','done'),('click(x,y,5,7)','syntax',''),('[2,4]','compact','click(2,4)'),('[true,2]','compact',''),('[2]','compact','')]:
        r=dict(answer=raw,finish='stop');normalize(r,mode);self.assertEqual(r['answer'],answer)
 def test_code(self):
    self.assertEqual(assess('x + y',lambda x,y:x+y),'pass')
    self.assertEqual(assess('x.__class__',lambda x,y:1),'unsupported')
    self.assertEqual(assess('x - y',lambda x,y:x+y),'incorrect')
 def test_suite(self):
    self.assertEqual(sha(json.dumps(cases()).encode()),'fe417449c70b229be1b91257b21ef681cefafc9d50d816bdfbdd35665bb23434')
if __name__=='__main__':unittest.main()
