import unittest
import numpy as np
from .recurrent import routing,slow
class Recurrence(unittest.TestCase):
    def test_effective_coefficients(self):
        rng=np.random.default_rng(21)
        for n,h,d,v in [(1,1,16,8),(37,3,17,6),(41,7,4,9)]:
            q=rng.standard_normal((h,d))
            k=rng.standard_normal((n,h,d))/np.sqrt(d)
            x=rng.standard_normal((n,h,v))
            b=rng.uniform(0,1,(n,h))
            for decay in [np.ones((n,h)),rng.uniform(0,1,(n,h)),np.zeros((n,h))]:
                coeff=routing(q,k,b,decay)
                estimate=np.einsum('nh,nhv->hv',coeff,x)
                np.testing.assert_allclose(estimate,slow(q,k,x,b,decay),rtol=2e-12,atol=2e-12)
    def test_last_overwrite(self):
        # Repeated writes on a single unit key with beta=1 erase all their predecessors.
        n,h,d=10,4,8;k=np.zeros((n,h,d));k[:,:,2]=1
        a=routing(k[0],k,np.ones((n,h)),np.ones((n,h)))
        np.testing.assert_allclose(a[:-1],0)
        np.testing.assert_allclose(a[-1],d**-.5)
if __name__=='__main__':unittest.main()
