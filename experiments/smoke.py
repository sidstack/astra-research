"""Small new visual sanity check plus fixed matched warm-up."""
from tools.runner import WORK,sha
from PIL import Image,ImageDraw,ImageFont
import json,io,base64,sys
def run(name):
    folder=WORK/'smoke'/name;folder.mkdir(exist_ok=False,parents=True)
    answers=[]
    for word in ('FERN','PINE'):
        im=Image.new('RGB',(480,320),'white')
        d=ImageDraw.Draw(im);d.text((240,160),word,font=ImageFont.load_default(68),anchor='mm',fill='#195185')
        b=io.BytesIO();im.save(b,format='PNG')
        (folder/(word+'.png')).write_bytes(b.getvalue())
        print(json.dumps(dict(system='Read the image. Reply with the word alone.',text='What word is shown?',png=base64.b64encode(b.getvalue()).decode(),limit=16)),flush=True)
        r=json.loads(input());answers.append(r)
        (folder/'responses.json').write_text(json.dumps(answers))
        assert r['answer'].upper()==word and r['finish']=='stop'
    print('{}',flush=True)
if __name__=='__main__':run(sys.argv[1])
