"""Numerical controls for the exploratory flow analysis with unconstrained synthetic inputs."""
import unittest
import numpy as np
from .signed_attention import split
from .factor_attention import grid,without,increment,C,SELECTION,SAVED
from .soft_logic import factorize,erase,M,T
from .transfer_read import maxflip
from .suppfig import state_response

class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(9188)
    def test_separate_parts(self):
        q,k,v,w=[self.r.normal(size=s) for s in [(2,3,8),(2,3,31,8),(2,3,31,8),(3,8)]]
        def ref(y,z,t):
            score=np.sum(y[:,None,:]*z,axis=-1)/np.sqrt(8.)
            a=np.exp(score)
            return (np.sum(t*a[...,None],axis=1)*w).sum(1)/a.sum(1)
        for xy in (0.,1e-12,1.,32.):
            a,b=q*xy
            c,d=k
            for e,f in [(a,a),(a,b)]:
                out,delta=split(e,f,c,d,*v,w)
                np.testing.assert_allclose(delta,ref(f,d,v[1])-ref(e,c,v[0]),atol=1e-10)
                np.testing.assert_allclose(out.sum((1,2)),delta,atol=1e-10)
        for j in range(3):
            z=np.array([0,0,0]);z[j]=1
            x,_=split(q[0],q[z[0]],k[0],k[z[1]],v[0],v[z[2]],w)
            self.assertEqual(np.max(abs(np.delete(x,j,axis=1))),0)
    def test_mobius(self):
        values=self.r.normal(size=(4,3,9))
        stripped=without(values)
        for a in [M,T,np.ones(4)]:
            np.testing.assert_allclose(np.tensordot(a,values,1),np.tensordot(a,stripped,1),atol=1e-13)
        np.testing.assert_allclose(np.tensordot(C,stripped,1),0,atol=1e-13)
        np.testing.assert_allclose(erase(values,C),stripped,atol=1e-13)
    def test_softmax_components(self):
        k=self.r.normal(size=(4,17,8));q=self.r.normal(size=(4,5,8));v=self.r.normal(size=(4,17,5))
        z=grid(q,k,v)
        y=np.diagonal(z,axis1=1,axis2=2).T
        u,*_=increment(q,k,v,y)
        np.testing.assert_allclose(u.sum(1),C@y,atol=1e-12)
        for j in range(5):
            a,b=factorize(q[:,j],k,v[:,:,j])
            self.assertAlmostEqual(a.sum(),u[j,3],places=11)
            self.assertAlmostEqual(b[0],u[j,3],places=11)
        z=np.ones_like(k)
        a,_=factorize(q[:,0],z,v[:,:,0])
        np.testing.assert_allclose(a,0,atol=1e-12)
    def test_walsh_circuit(self):
        from .comparator import select,G,U,E
        # A single product arises only through query vs value selection.
        q=G[:,None,None];k=np.tile([[[1.],[-1.]]],(4,1,1))
        v=k*U[:,None,None]
        p,r=select(q,k,v,E[:,None]*np.tanh(1),np.ones((1,2)))
        expected=np.zeros((1,9));expected[0,6]=2*np.tanh(1)
        np.testing.assert_allclose(p,expected,atol=1.e-12)
        # A same-token K by V comparison also generates the product.
        p,_=select(np.ones_like(q),k*G[:,None,None],v,E[:,None]*np.tanh(1),np.ones((1,2)))
        expected[0,4]=expected[0,6];expected[0,6]=0
        np.testing.assert_allclose(p,expected,atol=1.e-12)
    def test_exact_reference(self):
        self.assertAlmostEqual(maxflip(np.ones((2,3,12)))[0,0],2/4096)
        self.assertTrue(np.all(maxflip(np.zeros((1,12)))==1))
        m=self.r.normal(size=(4,12))
        joint=maxflip(m)
        self.assertTrue(all(joint[i]>=maxflip(m[i:i+1])[0] for i in range(4)))
    def test_balanced_state(self):
        def cases(pred):
            return [dict(condition=i,layout=l,app='test',dec=pred(i)) for l in range(12) for i in range(4)]
        d=state_response(cases(lambda i:i))
        self.assertEqual(d['selection']['forward'],24)
        self.assertEqual(d['saved']['forward'],24)
        u=state_response(cases(lambda i:i^1))
        self.assertEqual(u['saved']['backward'],24)
        u=state_response(cases(lambda i:0))
        self.assertEqual(u['constant'],12)
        self.assertEqual(u['selection']['fixed'],24)
        v=state_response(cases(lambda i:-1))
        self.assertEqual(v['selection']['missing'],24)
if __name__=='__main__':unittest.main()
