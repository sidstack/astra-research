"""Offline fixtures, no model/file/cache dependencies except standard scientific packages."""
from . import rad
import sys,unittest,itertools
sys.modules['rad']=rad
from .exporter import bf as exportbf, specification, encode
from .writers import roundbf,had,rot,fp8lut
from .optics import transformed
from .intervene import tobf
from .interaction import contrasts
from .screen import rank
from .scales import pool
from .addresses import phi
from .attention import weights
import numpy as np
class Numerical(unittest.TestCase):
    def test_bf16(self):
        x=np.random.default_rng(7).normal(size=5120).astype('f4')
        expected=np.array([encode(float(a)) for a in x],'<u2').tobytes()
        self.assertEqual(tobf(roundbf(x)),expected)
        t=np.array([0x3f808000,0x3f818000,0xbf808000,0xbf818000],'<u4')
        self.assertEqual((roundbf(t.view('<f4')).view('<u4')>>16).tolist(),[0x3f80,0x3f82,0xbf80,0xbf82])
    def test_q_norm(self):
        key='blk.31.attn_q_norm.weight'
        w=np.linspace(-1,2,256,dtype='f4')
        w=roundbf(w)
        for arm,gain in [('low',.75),('high',1.25)]:
            mode,delta,keys=specification('query_'+arm)
            self.assertEqual(keys,[key])
            a=exportbf(tobf(w),w.shape,mode,delta)[0]
            b=transformed(key,w,delta)[1]
            self.assertEqual(a,tobf(b))
            self.assertEqual(b[0],-1.)
            self.assertLess(np.max(abs((1+b)-(1+w)*gain)),.008)
    def test_transforms(self):
        rng=np.random.default_rng(100)
        for key,mode,shape in [('v.merger.fc1.weight','merge',(4,4608)),('v.patch.weight','patch',(3,2,16,16))]:
            x=roundbf(rng.normal(size=shape))
            self.assertEqual(exportbf(tobf(x),shape,mode,.25)[0],tobf(transformed(key,x,.25)[1]))
        w=roundbf(rng.normal(size=256))
        np.testing.assert_allclose(rot(rot(w))/128,w,atol=1.e-6)
        self.assertEqual(fp8lut()[126],448)
        self.assertEqual(fp8lut()[184],-1.)
    def test_swap(self):
        a,b=[set(specification('swap_'+name)[2]) for name in ['early','late']]
        self.assertEqual(len(a),20);self.assertFalse(a&b)
        self.assertEqual(len(a|b),40)
        self.assertTrue(all((int(k.split('.')[1])%4)==3 for k in a|b))
    def test_quartet(self):
        z=np.zeros((12,2,2,2,3))
        for i,j,b in itertools.product(range(2),repeat=3):z[:,i,j,b]=(i==j)*b
        r=contrasts(z)
        self.assertTrue((r['Saved']==.5).all())
        self.assertTrue((r['Goal match']==.5).all())
        self.assertTrue((r['Interaction']==1).all())
        self.assertTrue((r['Save when mismatched']==0).all())
    def test_softmax(self):
        x=weights(np.ones((16,256)),np.zeros((19,2,256)))
        np.testing.assert_allclose(x,np.full((16,19),1/19))
    def test_split(self):
        data={k:np.array([k&1,2*((k>>1)&1),3*(k==7)],float) for k in range(8)}
        np.testing.assert_allclose(phi(data),[[1,0,1],[0,2,1],[0,0,1]])
    def test_pool(self):
        x=np.zeros((2,7,7));x[:,3,3]=1
        self.assertTrue(np.allclose(pool(x,3)[:,2:5,2:5],1/9-1/49))
        self.assertTrue(np.allclose(pool(x,3)[:,1,1],-1/49))
    def test_ranking(self):
        x=[dict(arm=k,net=v,bridge1=dict(net=z)) for k,v,z in [('b',1,2),('d',2,1),('c',1,8),('a',1,2),('e',-1,10)]]
        self.assertEqual(rank(x),['d','c','a'])
        self.assertEqual(rank([x[-1]]),[])
if __name__=='__main__':unittest.main()
