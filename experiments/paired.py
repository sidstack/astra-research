"""Development only. Separate extraction from computation using paired scene changes."""
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import math,random,json,hashlib,io
from tools.tasks import INK,ACCENT,RED,LINE,BG
from tools.runner import WORK,sha
families=['texture','rotate','route','depth3','occlusion','relation','audit']
def render(family,seed,k,hard):
 r=random.Random(f'{family}/bridge/{seed}')
 im=Image.new('RGB',(960,640),BG);d=ImageDraw.Draw(im)
 def text(x,y,s,size=28,c=INK):
    d.text((x,y),str(s),anchor='mm',fill=c,font=ImageFont.load_default(size))
 def dot(x,y,rad,c=INK):d.ellipse((x-rad,y-rad,x+rad,y+rad),fill=c)
 def box(x,y,w,h):d.rounded_rectangle((x-w,y-h,x+w,y+h),12,fill='white',outline=LINE,width=2)
 def arrow(x,y,t,l):
    # east south west north
    s=math.sin(t*math.pi/2);c=math.cos(t*math.pi/2)
    pts=[(x+round((a*c-b*s)*l),y+round((b*c+a*s)*l)) for a,b in [(-1,-.21),(.16,-.21),(.16,-.57),(1,0),(.16,.57),(.16,.21),(-1,.21)]]
    d.polygon(pts,fill=ACCENT)
 def grid(x,y,b,step):
    for i in range(9):dot(x+(i%3-1)*step,y+(i//3-1)*step,round(step*.36),INK if b>>i&1 else '#d3e0ea')
 labels=r.sample(range(4),4)
 a=r.sample(range(4),4)[k];slot=labels.index(a)
 if family=='texture':
    q='Which numbered card exactly matches the reference above?'
    mask=r.randrange(1,511);flips=r.sample(range(9),4)
    pats=[mask^(1<<j) for j in flips];step=18 if hard else 46
    box(480,147,116,116);grid(480,147,pats[slot],step)
    for j in range(4):
        x=141+226*j;box(x,438,98,134);grid(x,412,pats[j],step);text(x,534,labels[j],34)
 elif family=='rotate':
    q='Choose the numbered arrow that points in the same direction as the top arrow.'
    turn=r.choice([1,-1])
    if hard:q='Turn the top arrow 90 degrees '+('clockwise' if turn==1 else 'counterclockwise')+'. Which numbered arrow points in that new direction?'
    dirs=r.sample(range(4),4)
    arrow(480,141,dirs[slot]-turn*hard,88)
    for j in range(4):
        x=141+226*j;box(x,438,98,134);arrow(x,412,dirs[j],66);text(x,534,labels[j],34)
 elif family=='route':
    q='Begin at the blue center. Apply the command strip from left to right, one square per step. Which number is the destination?'
    dirs=['right','down','left','up'];sx=r.randrange(4)
    moves=([sx,(sx+1)%4,(sx+2)%4,(sx+3)%4] if hard else [])+[slot]
    text(480,60,'   /   '.join(dirs[j] for j in moves),33)
    for i in range(5):
        for j in range(5):
            x=480+(i-2)*98;y=356+(j-2)*98
            d.rectangle((x-49,y-49,x+49,y+49),fill='white',outline=LINE,width=3)
    dot(480,356,26,'#1672d9')
    for j,(x,y) in enumerate([(1,0),(0,1),(-1,0),(0,-1)]):text(480+98*x,356+98*y,labels[j],40)
 elif family=='depth3':
    # Orthographic, z vertical, view down at 30 degrees. Controls use same world axes.
    q='All four pillars stand on one level floor. Which numbered pillar has its BASE closest to the viewer along the viewing direction? Ignore height. The viewer is on the near side.'
    others=r.sample([0,1,2],3);others.insert(slot,3)
    heights=r.sample([1,2,3,4],4)
    col=r.sample(['#3785ae','#bd7046','#8353ad','#289981'],4)
    def project(x,y,z):return round(480+x),round(370+y*.5-z*math.sqrt(.75))
    d.polygon([project(x,y,0) for x,y in [(-450,-300),(450,-300),(450,300),(-450,300)]],fill='#e2eaf3')
    for y in range(-300,301,100):d.line([project(-450,y,0),project(450,y,0)],fill='#b6c8d9',width=2)
    for x in range(-450,451,100):d.line([project(x,-300,0),project(x,300,0)],fill='#b6c8d9',width=2)
    text(480,595,'NEAR SIDE    /    VIEWER',25)
    for j in range(4):
        x=(j-1.5)*215;y=(others[j]-1.5)*140;h=52*(heights[j] if hard else 2)
        loop=[(0,64),(64,0),(0,-64),(-64,0)]
        bottom=[project(x+u,y+v,0) for u,v in loop]
        top=[project(x+u,y+v,h) for u,v in loop]
        for m in [-1,1]:d.polygon([bottom[0],bottom[m],top[m],top[0]],fill=col[j],outline=INK,width=2)
        d.polygon(top,fill='white',outline=INK,width=2)
        text(*project(x,y,h),labels[j],28)
 elif family=='occlusion':
    q='Track the red ball from Start. The platform turns a quarter turn in the indicated direction under the cover. Which number at Finish occupies its new position?'
    sign=r.choice([-1,1])
    for step,x in enumerate([193,767]):
        text(x,91,['Start','Finish'][step],32);dot(x,326,167,'#dfe8ef');dot(x,326,10,'#8396ad')
        for j,(u,v) in enumerate([(1,0),(0,1),(-1,0),(0,-1)]):
            marked=j==(slot if step else (slot-sign)%4)
            dot(x+u*110,326+v*110,38,RED if marked and (step==0 or not hard) else INK)
            if step:text(x+u*110,326+v*110,labels[j],36,'white')
    d.rounded_rectangle((384,172,576,480),10,fill='#d3deea')
    text(480,324,'?',75)
    text(480,567,'90°  '+('clockwise' if sign==1 else 'counterclockwise'),31)
 elif family=='relation':
    q='The first three rows show one rule. Apply that rule to the last row. Which numbered card completes it?'
    mapping=r.sample(range(4),4)
    icons=['circle','square','triangle','diamond']
    def icon(x,y,j):
        if j==0:dot(x,y,29,ACCENT)
        if j==1:d.rectangle((x-26,y-26,x+26,y+26),fill=ACCENT)
        if j==2:d.polygon([(x,y-32),(x+32,y+27),(x-32,y+27)],fill=ACCENT)
        if j==3:d.polygon([(x,y-36),(x+36,y),(x,y+36),(x-36,y)],fill=ACCENT)
    sample=r.randrange(4);old=mapping.index(slot);mapping[sample],mapping[old]=slot,mapping[sample]
    # In hard trials infer the unused output under a hidden bijection.
    order=r.sample([j for j in range(4) if j!=sample],3)
    if hard:q+=' Each shape maps to a different letter.'
    else:order[1]=sample
    for j,i in enumerate(order+[sample]):
        y=94+145*j;icon(104,y,i);arrow(226,y,0,32);text(349,y,'ABCD'[mapping[i]] if j<3 else '?',50)
    d.line((448,45,448,595),fill=LINE,width=2)
    for j in range(4):
        x=600+205*(j%2);y=180+270*(j//2);box(x,y,82,98);text(x,y-24,'ABCD'[j],54);text(x,y+62,labels[j],26,ACCENT)
 elif family=='audit':
    q='Compare the target to the saved state. Report the changed row 0, 1 or 2. Report 3 if identical.'
    text(253,82,'Target');text(704,82,'Saved')
    pos=r.randrange(6)
    for j in range(3):
        y=204+145*j;text(46,y,j,34)
        for col in range(6):
            state=r.randrange(2)
            for side in range(2):
                x=99+63*col+449*side
                flip=side and j==a and col==pos
                dot(x,y,23,INK if state else '#c2d3df')
                if flip:dot(x,y,8 if hard else 23,'#c2d3df' if state else INK)
 else:raise ValueError
 buf=io.BytesIO();im.save(buf,'PNG')
 return buf.getvalue(),q,a
def make(name,n,start):
 paths=[WORK/"scenes"/(name+str(h)) for h in range(2)]
 for path in paths:path.mkdir(exist_ok=False)
 rows=[];seen=set()
 for family in families:
    for j in range(n):
        seed=start+j
        for attempt in range(100):
            data=[render(family,seed,k,h) for h in range(2) for k in range(4)]
            hashes={(i//4,sha(b)) for i,(b,q,a) in enumerate(data)}
            if len(hashes)==8 and not hashes&seen:break
            seed+=100
        else:raise ValueError(family)
        seen.update(hashes)
        for i,(b,q,a) in enumerate(data):
            path=paths[i//4]
            key=sha(b);(path/(key+'.png')).write_bytes(b)
            rows.append(dict(family=family+str(i//4),group=f'{family}-{j}-{i//4}',seed=seed,sha=key,question=q,answer=a))
 for h,path in enumerate(paths):
    subset=[r for r in rows if r['family'].endswith(str(h))]
    random.Random(start).shuffle(subset)
    payload=json.dumps(dict(version=1,cases=subset),sort_keys=True).encode()
    (path/'manifest.json').write_bytes(payload);print(path.name,sha(payload))
if __name__=='__main__':make('bridge',4,18121)
