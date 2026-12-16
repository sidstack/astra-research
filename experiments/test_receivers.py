"""Numerical controls for measured-component decompositions. Only synthetic arrays are used."""
import unittest
import numpy as np
from .self_attention import share
from .shared_value import pieces
from .value_origin import compare
from .value_split import frame,unit,readout
from .value_receivers import parts
from .writers import roundbf
from .residual_transport import with_frozen_updates

class Receivers(unittest.TestCase):
    def setUp(self):self.r=np.random.default_rng(45203)
    def test_order_average(self):
        # Three binary changes with all two-way terms plus one three-way term.
        u,v,w,t,a,b,c,m=self.r.normal(size=(8,4,2))
        table=[]
        for j in range(8):
            x,y,z=j&1,j>>1&1,j>>2&1
            table.append(m+x*u+y*v+z*w+t*x*y*z+a*x*y+b*x*z+c*y*z)
        target=np.stack([u+(a+b)/2,v+(a+c)/2,w+(b+c)/2])+t/3
        np.testing.assert_allclose(share(np.stack(table)),target,atol=1e-14)
        np.testing.assert_allclose(share(np.stack(table[::-1])),-target,atol=1e-14)
    def test_shared_group(self):
        L=self.r.normal(size=(8,6,23));f=self.r.random((8,23))
        def row():
            s=self.r.normal(size=(2,23));g=self.r.random((8,23))
            p=self.r.random((8,2))*.4
            unit=np.asarray([[(w@(v*q)) for v in s] for w,q in zip(L,g)])
            return dict(value=s,gate=g,mass=p,unit=unit,suffix=unit*p[...,None],full=self.r.normal(size=(8,6)))
        a,b=row(),row()
        raw,y=pieces(L,f,a,b)
        rev,z=pieces(L,f,b,a)
        np.testing.assert_allclose(-raw,rev,atol=1e-13)
        np.testing.assert_allclose(y,-z,atol=1e-13)
        np.testing.assert_allclose(raw[:,3:6].sum(1),raw[:,6],atol=1e-13)
        np.testing.assert_allclose(raw[:,6:9].sum(1),a['full']-b['full'],atol=1e-13)
        np.testing.assert_allclose(raw[:,1],np.asarray([w@(g@(np.diag(a['value'][0]-b['value'][0]))) for w,g in zip(L,f)]),atol=1e-13)
    def test_separate_operands(self):
        L=self.r.normal(size=(8,6,13))
        base=dict(value=self.r.normal(size=(2,13)),gate=self.r.random((8,13)),mass=.36*self.r.random((8,2)))
        def row(z):
            y=np.array([[w@(v*q) for v in z['value']] for w,q in zip(L,z['gate'])])
            s=y*z['mass'][...,None]
            return dict(**z,unit=y,suffix=s,full=s.sum(1))
        for i,k in enumerate(base):
            a=row(base);b=row(dict(base,**{k:base[k]*.83}))
            X,Y=pieces(L,a['gate'],a,b)
            np.testing.assert_allclose(X[:,3+i],X[:,6],atol=1e-14)
            np.testing.assert_allclose(Y[:,3+i],Y[:,6],atol=1e-14)
    def test_angle_and_scale(self):
        # A common orientation and aligned opposite component in orthogonal axes.
        t=self.r.normal(size=(3,17));q=unit(t)
        c=self.r.normal(size=t.shape)
        u=unit(c-q*(q*c).sum(-1,keepdims=True))
        A=q+u*.24;B=q-u*.24
        F=frame(np.stack([A*2,B*5]))
        np.testing.assert_allclose(F[2],u,atol=1e-13)
        np.testing.assert_allclose(F[3],q,atol=1e-13)
        np.testing.assert_allclose(readout([A,B],F)[4:8],1,atol=1e-13)
        np.testing.assert_allclose(readout([B,A],F)[5:7],-1,atol=1e-13)
        for i in range(3):
            np.testing.assert_allclose(np.linalg.svd(np.stack([unit(A[i]),unit(B[i])]),compute_uv=False),F[5][:,i])
    def test_reference_axes(self):
        a=self.r.normal(size=(2,2,4,3,11));x=self.r.normal(size=(4,3,11))
        r=compare(a,x)
        for i,j,k,l in np.ndindex(a.shape[:-1]):
            u=a[i,j,k,l];v=x[k,l]
            m=np.linalg.norm(v)
            np.testing.assert_allclose(r[:,i,j,k,l],[np.dot(u,v)/np.linalg.norm(u)/m,np.linalg.lstsq(u[:,None],v,rcond=None)[0][0],m],atol=1.e-13)
    def test_actual_position_edits(self):
        # Decompose two kernels whose separate residuals are deliberately non-zero.
        rows=37;heads=8;d=9
        def make():
            p=self.r.random((heads,rows));p/=p.sum(-1,keepdims=True)
            v=self.r.normal(size=(rows,d));e=.005*self.r.normal(size=(heads,d))
            return (p,v,p@v+e),e
        a,t=make();b,u=make()
        L=self.r.normal(size=(heads,d))
        F=frame(self.r.normal(size=(2,8,d)))
        R=np.stack([F[3],F[2]])
        g=parts(a,b,R,L,check=True)
        np.testing.assert_allclose(g[:,8],((t-u)*L).sum(1),atol=1.e-12)
        np.testing.assert_allclose(g[:,-1],g[:,:-1].sum(1),atol=1.e-12)
        np.testing.assert_allclose(parts(b,a,R,L,check=True),-g,atol=1.e-12)
        for col,(h,k) in enumerate([(-4,0),(-4,1),(-1,0),(-1,1)]):
            dx=(a[1][h]-b[1][h])@R[k,h]
            dv=dx*R[k,h]
            z=b[1].copy();z[h]+=dv
            G=((a[0]+b[0])*.5@(z-b[1])*L).sum(-1)
            np.testing.assert_allclose(G,g[:,[0,1,3,4][col]],atol=1.e-13)
    def test_residual_trajectory(self):
        H=roundbf(self.r.normal(size=(23,4,55)))
        zero=np.zeros_like(H[0])
        np.testing.assert_array_equal(with_frozen_updates(H,zero),H[-1])
        x=np.full((6,1,1),1.0,dtype='f4')
        x[1:]=2.0
        # 2 + 1/128 is a nearest-even tie.
        np.testing.assert_array_equal(with_frozen_updates(x,np.array([[1/128]],'f4')),[[2.]])
if __name__=='__main__':unittest.main()
