import unittest
from tools.pod import spec
class TestScratch(unittest.TestCase):
    def test_manifest(self):
        d={'spec':{'template':{'spec':{'containers':[dict(image='unused',securityContext={'runAsNonRoot':True})]}}}}
        for eng in (None,d):
            p=spec('lab-ab123456',900,d,eng)['spec']
            self.assertFalse(p['automountServiceAccountToken'])
            self.assertEqual(len(p['containers']),1+(eng is not None))
            self.assertTrue(p['volumes'][0]['persistentVolumeClaim']['readOnly'])
            for c in p['containers']:
                self.assertTrue(all(m['readOnly'] for m in c['volumeMounts'] if m['name']=='assets'))
                self.assertNotIn('env',c)
        with self.assertRaises(ValueError):spec('bad',900,d)
        with self.assertRaises(ValueError):spec('lab-ab123456',25000,d)
