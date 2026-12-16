"""Offline checks of score direction, aspect-ratio grading and manifest isolation."""
import unittest, math, hashlib,json
from geometry import score
from ground import E,A
from report import pair
class Checks(unittest.TestCase):
    def test_square(self):
        q=[(100,100),(500,100),(500,500),(100,500),(100,100)]
        self.assertTrue(score(q,1200,720,'square',4,1)[0])
        self.assertFalse(score([(2*x,y) for x,y in q],1200,720,'square',4,1)[0])
        self.assertFalse(score(q[:-1],1200,720,'square',4,1)[0])
        self.assertTrue(score([(2*x,y) for x,y in q],1200,720,'wide',4,2)[0])
    def test_regular(self):
        for n,kind,ratio in [(6,'hex',2/3**.5),(8,'oct',1)]:
            a=math.pi*(.5-1/n)
            q=[(350+180*math.cos(a+2*math.pi*i/n),320+180*math.sin(a+2*math.pi*i/n)) for i in range(n+1)]
            self.assertEqual(score(q,800,720,kind,n,ratio),(True,'pass'))
    def test_pairing(self):
        make=lambda hit:dict(id=10,hit=hit,error=0,ms=1,prep_ms=0,point=[1,1],kind='text')
        self.assertEqual(pair([make(True)],[make(False)])['lost'],1)
        self.assertEqual(pair([make(False)],[make(True)])['gained'],1)
    def test_split(self):
        splits=json.loads((E/'splits.json').read_text());seen=set()
        for key,r in splits.items():
            self.assertFalse(seen.intersection(r['images']))
            seen.update(r['images'])
            self.assertEqual(hashlib.sha256((A/(key+'.json')).read_bytes()).hexdigest(),r['sha256'])
if __name__=='__main__':unittest.main()
