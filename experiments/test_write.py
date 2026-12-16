"""Numerical oracles for the supplemental update, independent of model tensors."""
import unittest
import numpy as np
from .construct import precondition,randomized,encode,change
from .onehead import matched
class Precision(unittest.TestCase):
    def test_optimum(self):
        rng=np.random.default_rng(1027)
        A=rng.normal(size=(6,24));X=rng.normal(size=(32,24));d=rng.normal(size=24)
        C=X.T@X+np.eye(24)
        r,check=precondition(d,A,C)
        rows=np.vstack((A,d));D=np.block([[C,rows.T],[rows,np.zeros((7,7))]])
        expected=np.linalg.solve(D,np.eye(31)[-1])[:24]
        np.testing.assert_allclose(expected,r,atol=1e-11)
        self.assertEqual(check['null_dim'],18)
        np.testing.assert_allclose(A@r,0,atol=1e-12)
        self.assertAlmostEqual(r@d,1.)
    def test_degeneracy(self):
        with self.assertRaises(AssertionError):precondition(np.ones(4),np.eye(4),np.eye(4))
    def test_control(self):
        v=np.linspace(-1,1,2048)
        t=randomized(v,81)
        self.assertAlmostEqual(v@t,0.)
        self.assertAlmostEqual(t@t,v@v)
        self.assertTrue(np.array_equal(np.sort(abs(t)),np.sort(abs(v))))
    def test_quantization(self):
        q=np.zeros((1,128),'i1');s=np.ones((1,1))*.25
        q[0,:4]=[127,2,-127,-4]
        dy=np.zeros_like(q,dtype='f8');dy[0,:6]=[2.,.125,-.75,-.125,.375,-.375]
        alt,sat=encode(q,s,dy)
        self.assertEqual(sat,2)
        self.assertEqual(list(alt[0,:6]),[127,2,-127,-4,2,-2])
    def test_geometry(self):
        rng=np.random.default_rng(1721)
        a,b=rng.normal(size=(2,128))
        x=matched(a,b,22)
        self.assertLess(abs(np.linalg.norm(x)-np.linalg.norm(b))/.5/np.linalg.norm(b),.005)
        self.assertLess(abs(np.linalg.norm(x-a)/np.linalg.norm(b-a)-1),.005)
if __name__=='__main__':unittest.main()
