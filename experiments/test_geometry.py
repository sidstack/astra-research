"""Analytic, independent numerical controls. Does not read model or evaluation data."""
import unittest
from unittest.mock import patch
import numpy as np
from .attention_gate import unpack5
from .command_route import phi,rotation,apply,split
from .command_stats import restore
from .status_exchange import rotary,partition
from .status_geometry import H,measure
from .status_sources import moments
from .status_use import family
from .wording import dual
from .broadcast import split as broadcast
from .axis import decomposition
from .motion_figures import project

class Geometry(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(70133)
    def test_packed_stream(self):
        x=self.r.integers(0,32,size=(7,1024))
        encoded=np.array([list(sum(int(v)<<(5*i) for i,v in enumerate(row)).to_bytes(640,'little')) for row in x],dtype='u1')
        np.testing.assert_array_equal(unpack5(encoded),x)
    def test_conditional(self):
        Q=self.r.normal(size=(16,256))
        K=self.r.normal(size=(2,91,256))
        scores=np.stack([(K[j//8]@q)/16 for j,q in enumerate(Q)])
        p=np.exp(scores);p=p/p.sum(-1,keepdims=True)
        expected=np.log(p[:,64]/p[:,31])
        np.testing.assert_allclose(phi(Q,K),expected,atol=1.e-12)
        K[:,40]+=100
        np.testing.assert_allclose(phi(Q,K),expected,atol=1.e-12)
        np.testing.assert_allclose(phi(-Q,K),-expected,atol=1.e-12)
    def test_rotary(self):
        x=self.r.normal(size=(16,256));angle=self.r.uniform(-3.,3.,32)
        before=x.copy();y=x.copy()
        y[:,:32]=x[:,:32]*np.cos(angle)-x[:,32:64]*np.sin(angle)
        y[:,32:64]=x[:,:32]*np.sin(angle)+x[:,32:64]*np.cos(angle)
        z=rotation(x,y,np.arange(8,16))
        for predict in [apply(x,z),rotary(x,z)]:
            np.testing.assert_allclose(predict,y,atol=1.e-12)
        np.testing.assert_array_equal(before,x)
    def test_transition(self):
        p=self.r.uniform(.001,1,(2,3,77));p/=p.sum(-1,keepdims=True)
        V=self.r.normal(size=(3,77,9));A,B=self.r.normal(size=(2,4,3,9))
        e,*_=split(*p,V,A,B)
        ref=np.einsum('ht,htd,jhd->hj',p[1],V,B)-np.einsum('ht,htd,jhd->hj',p[0],V,A)
        np.testing.assert_allclose(e.sum(0),ref,atol=1.e-13)
        swapped,*_=split(*p[::-1],V,B,A)
        np.testing.assert_allclose(e,-swapped,atol=1.e-13)
    def test_word_coordinates(self):
        L=self.r.normal(size=(24,4))
        a,b,c,d=L.T
        z=np.stack([.5*(a+c-b-d),.5*(a+b-c-d),.5*(a-b-c+d),(a+b+c+d)/4],1)
        np.testing.assert_allclose(restore(z),L,atol=1.e-13)
    def test_orthogonal_spatial_axes(self):
        a=np.array([[3,0],[0,1],[3,0],[0,1]],float)
        np.testing.assert_allclose(decomposition(a)[1],[1,0,0],atol=1.e-13)
        b=np.stack([np.cos(np.arange(4)*np.pi/2),np.sin(np.arange(4)*np.pi/2)],1)
        self.assertLess(decomposition(b)[1][0],1.e-13)
        self.assertAlmostEqual(project(np.eye(4),2)['moving'],2.)
        self.assertAlmostEqual(project(np.eye(4),2)['physical'],0.)
        self.assertAlmostEqual(project(np.roll(np.eye(4),-1,axis=1),2)['physical'],2.)
    def test_common_shift(self):
        Y=self.r.normal(size=(14,1,4))
        Y-=Y.mean(-1,keepdims=True)
        X=np.broadcast_to(Y,(14,4,4))+.6*(np.eye(4)-.25)
        q=broadcast(X)
        self.assertAlmostEqual(q['aligned'],.6)
        self.assertAlmostEqual(q['energy'][-1],0)
        self.assertAlmostEqual(sum(q['energy']),q['power'])
    def test_dual(self):
        U=self.r.normal(size=(11,2,30));U[3,0]=U[3,1];U[0]=0
        b,n,c,ok=dual(U)
        self.assertEqual(np.where(~ok)[0].tolist(),[0,3])
        for i in np.flatnonzero(ok):
            np.testing.assert_allclose(b[i],np.linalg.pinv(U[i]).T,atol=1.e-12)
            np.testing.assert_allclose(U[i]@b[i].T,np.eye(2),atol=1.e-12)
    def test_factor_grid(self):
        g=self.r.normal(size=(4,10,26));g[:,0]=0
        T=np.stack([g,g.copy()]);T[1,2]+=g[3]*.5
        B=dict(P=self.r.normal(size=(10,3,26)),ok=np.arange(10)>0,offset=np.zeros((10,3)))
        with patch('experiments.status_geometry.rows',return_value=self.r.normal(size=(6,26))):
            A=measure(T,g,B)
        np.testing.assert_allclose(A['coords'][1,2,1:],np.tile([0,1,.5],(9,1)),atol=1.e-12)
        np.testing.assert_allclose(A['decay'][0],0,atol=1.e-12)
        np.testing.assert_allclose(H.T@H,np.eye(4)*4)
        np.testing.assert_allclose(A['projection'].sum(-2),A['decay'],atol=1.e-12)
    def test_partition(self):
        a=self.r.normal(size=(9,1));b=self.r.normal(size=(1,9))
        T=a+b
        U=partition(T,np.arange(4),np.arange(4,9))
        np.testing.assert_allclose(U[:,:,2],b[:,4:]-b[:,:4].T,atol=1.e-12)
        np.testing.assert_allclose(U[:,:,3],a[4:].T-a[:4],atol=1.e-12)
        np.testing.assert_allclose(U[:,:,4],0,atol=1.e-12)
        W=partition(a*b,np.arange(4),np.arange(4,9))
        np.testing.assert_allclose(W[:,:,4],U[:,:,2]*U[:,:,3],atol=1.e-12)
    def test_centering(self):
        q=self.r.normal(size=(2,6,13));k=self.r.normal(size=(2,23,13));v=self.r.normal(size=(2,4,23))
        t=moments(q,k,v)
        def apply_one(q,k,v):
            a=np.exp((q@k.T)/(13**.5));a/=a.sum(1,keepdims=True)
            return a@v.T
        ref=apply_one(q[0],k[0],v[0])-apply_one(q[1],k[1],v[1])
        for j in [0,1]:
            np.testing.assert_allclose(t[:,:,j].sum((-1,-2)),ref,atol=1.e-12)
        np.testing.assert_allclose(moments(q[::-1],k[::-1],v[::-1]),-t,atol=1.e-12)
        np.testing.assert_allclose(moments(q,k,v+3)[:,:,0],t[:,:,0],atol=1.e-12)
    def test_randomization(self):
        d=np.array([[1,1,1,1],[1,-1,1,-1],[0,0,0,0]])
        p,q=family(d)
        np.testing.assert_allclose(p,[.125,1,1])
        np.testing.assert_allclose(q,[.25,1,1])
if __name__=='__main__':unittest.main()
