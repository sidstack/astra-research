"""Separate no-weight pilot of coordinate units. No answer templates reach the actor."""
import io,math,random
from PIL import Image,ImageDraw
from ground import *
# This diagnostic uses an isolated single stroke, no OpenDive retry or rendering
# assistance. The screenshot dimensions are provided to both arms.
targets=[
 ('square','an axis-aligned square',4,1),
 ('diamond','a square resting on one corner, its diagonals horizontal and vertical',4,1),
 ('wide','an axis-aligned rectangle exactly twice as wide as it is tall',4,2),
 ('tall','an axis-aligned rectangle exactly twice as tall as it is wide',4,.5),
 ('hex','a regular hexagon with a flat top and bottom',6,2/math.sqrt(3)),
 ('oct','a regular octagon with horizontal top and bottom edges',8,1)]
layouts=[(1200,720),(720,1200),(1280,800),(800,1280)]
def score(path,w,h,kind,n,ratio):
    # Check the artifact in pixels, allowing any size and position.
    if not path or len(path)!=n+1:return False,'vertices'
    if math.dist(path[0],path[-1])>4:return False,'closure'
    vertices=path[:-1];x,y=zip(*vertices);dx=max(x)-min(x);dy=max(y)-min(y)
    if min(dx,dy)<.17*min(w,h) or min(x+y)<3 or max(x)>=w-3 or max(y)>=h-3:return False,'size'
    if abs(dx/dy/ratio-1)>.1:return False,'proportion'
    edges=[(b[0]-a[0],b[1]-a[1]) for a,b in zip(vertices,vertices[1:]+vertices[:1])]
    if not all(math.hypot(*v)>0 for v in edges):return False,'edge'
    turns=[math.degrees(math.atan2(a*d-b*c,a*c+b*d)) for (a,b),(c,d) in zip(edges,edges[1:]+edges[:1])]
    if not all(abs(t-math.copysign(360/n,turns[0]))<=7 for t in turns):return False,'angle'
    if kind not in ('wide','tall'):
        lengths=[math.hypot(*v) for v in edges]
        if max(lengths)>1.14*min(lengths):return False,'regularity'
    angle=min(abs(math.degrees(math.atan2(y,abs(x)))) for x,y in edges)
    if abs(angle-(45 if kind=='diamond' else 0))>5:return False,'orientation'
    return True,'pass'
def trials(arm):
    tasks=[(t,s) for t in targets for s in layouts]
    rng=random.Random(5441);rng.shuffle(tasks)
    dest=E/'geometry'/arm;dest.mkdir(parents=True,exist_ok=False)
    with (dest/'raw.jsonl').open('x') as out:
        for (kind,text,n,ratio),(w,h) in tasks:
            sheet=Image.new('RGB',(w,h),'white');buf=io.BytesIO();sheet.save(buf,format='PNG')
            image='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
            for pixels in rng.sample([False,True],2):
                unit='pixels' if pixels else 'normalized'
                desc=f'Use physical pixel coordinates from [0,0] to [{w-1},{h-1}].' if pixels else 'Use coordinates normalized independently to 0..1000 on each axis from [0,0] to [1000,1000].'
                ask=f'Draw {text} as a large closed outline on this {w} by {h} pixel board. Use one straight segment per side, starting and ending at the same point. Return only the stroke as an array of integer [x,y] vertices. Origin at top left. '+desc
                content=[dict(type='text',text=ask),dict(type='image_url',image_url=dict(url=image))]
                schema=dict(type='array',items=dict(type='array',items=dict(type='integer'),minItems=2,maxItems=2),minItems=2,maxItems=32)
                body=dict(model=model,temperature=0,reasoning_effort='off',max_tokens=220,messages=[dict(role='user',content=content)],response_format=dict(type='json_schema',json_schema=dict(name='stroke',schema=schema)))
                t=time.monotonic();r=send(body,router=arm=='router');c=r['choices'][0];raw=c['message'].get('content')
                elapsed=round((time.monotonic()-t)*1000)
                try:
                    coords=json.loads(raw) if c['finish_reason']=='stop' else []
                    path=[(x,y) if pixels else (round(x*(w-1)/1000),round(y*(h-1)/1000)) for x,y in coords]
                    if any(type(x)!=int or type(y)!=int or not (0<=x<w and 0<=y<h) for x,y in path):path=[]
                except (TypeError,ValueError,OverflowError):path=[]
                ok,why=score(path,w,h,kind,n,ratio)
                if path:
                    result=sheet.copy();ImageDraw.Draw(result).line(path,fill='#123c66',width=4)
                    result.save(dest/f'{kind}-{w}-{unit}.png')
                print(json.dumps(dict(kind=kind,unit=unit,w=w,h=h,hit=ok,reason=why,ms=elapsed,content=raw,usage=r['usage'])),file=out,flush=True)
if __name__=='__main__':trials(sys.argv[1])
