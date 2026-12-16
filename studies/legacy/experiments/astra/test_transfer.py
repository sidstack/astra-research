import unittest
from PIL import Image, ImageDraw
from transfer import grade,cases
from finish import p_value
from transfer_report import group

class TestTransfer(unittest.TestCase):
    def draw(self,kind,dx=180,dy=180,x=71,y=109):
        im=Image.new('RGB',(900,800),'white')
        ImageDraw.Draw(im).line([(x+a*dx,y+b*dy) for a,b in cases[kind][1]],fill='#155cb9',width=4)
        return im

    def test_all_shapes(self):
        for k in cases:
            self.assertTrue(grade(self.draw(k),k)['hit'],k)

    def test_wrong_shape(self):
        im=self.draw('triangle')
        self.assertFalse(grade(im,'angle')['hit'])
        self.assertFalse(grade(im,'house')['hit'])
        self.assertFalse(grade(self.draw('peak',300,180),'peak')['hit'])
        self.assertFalse(grade(self.draw('angle',30,30),'angle')['hit'])
        self.assertFalse(grade(Image.new('RGB',(600,600),'white'),'angle')['hit'])

    def test_extra_ink_and_gaps(self):
        im=self.draw('house')
        ImageDraw.Draw(im).line([(71,109),(431,649)],fill='#155cb9',width=4)
        self.assertFalse(grade(im,'house')['hit'])
        im=self.draw('cross')
        ImageDraw.Draw(im).rectangle((0,0,310,330),fill='white')
        self.assertFalse(grade(im,'cross')['hit'])

    def test_grouping(self):
        rows=[dict(normalized={'hit':a},pixels={'hit':b}) for a,b in [(False,True),(True,True),(False,False)]]
        self.assertEqual(group(rows),dict(pairs=3,normalized=1,pixels=2,wins=1,losses=0,ties=2))
        self.assertEqual(p_value(5,0),.0625)
        self.assertEqual(p_value(0,0),1)
if __name__=='__main__':unittest.main()
