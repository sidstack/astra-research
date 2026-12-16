"""Synthetic development instruments. Four-way matched groups, no external data."""
import hashlib, random, math, json, io
from itertools import product
from PIL import Image, ImageDraw, ImageFont
NAMES=['perception','spatial','simulation','depth','tracking','abstraction','verification']
INK='#132942'; ACCENT='#137b70'; LINE='#b8c6d2'; BG='#f7f9fb'; RED='#be3e28'
def render(family, seed, variant):
    assert family in NAMES and variant in range(4)
    rng=random.Random(str(seed)+'/'+family)
    im=Image.new('RGB',(960,600),BG)
    d=ImageDraw.Draw(im)
    def text(x,y,msg,size=26,c=INK):
        d.text((x,y),str(msg),fill=c,font=ImageFont.load_default(size),anchor='mm')
    def dot(x,y,r=7,c=INK):
        d.ellipse((x-r,y-r,x+r,y+r),fill=c)
    def glyph(x,y,bits,size=24,c=INK):
        for n in range(9):
            xx=x+(n%3-1)*size; yy=y+(n//3-1)*size
            dot(xx,yy,size*.37,c if (bits>>n)&1 else '#dee6ec')
    def rotation(bits):
        return sum(1<<((i%3)*3+2-i//3) for i in range(9) if bits>>i&1)
    def quarter():
        while True:
            a=rng.randint(1,510);b=rotation(a);c=rotation(b);e=rotation(c)
            if len({a,b,c,e})==4:return [a,b,c,e]
    order=rng.sample(range(4),4)
    answer=order[variant]
    if family in ('perception','spatial'):
        for j in range(4):
            x=150+220*j
            d.rounded_rectangle((x-85,300,x+85,500),14,outline=LINE,width=2)
            text(x,462,j)
        if family=='perception':
            prompt='Which numbered symbol exactly matches the upper sample? Ignore size and color.'
            proto=rng.randint(1,510)
            patterns=[proto^(1<<i) for i in rng.sample(range(9),4)]
            glyph(480,142,patterns[answer],42,ACCENT)
        else:
            prompt='Which numbered pattern is the top pattern rotated a quarter turn clockwise, without reflection?'
            patterns=quarter()
            glyph(480,142,patterns[(answer-1)%4],42,ACCENT)
        for j,a in enumerate(patterns):glyph(150+220*j,380,a,rng.choice([16,22,27]))
    elif family=='simulation':
        prompt='Start at the blue disk. Follow the moves at the top one cell at a time. Which numbered cell do you reach?'
        moves=[(1,0,'east'),(0,1,'south'),(-1,0,'west'),(0,-1,'north')]
        a,b=rng.sample(range(4),2)
        if (a-b)%2==0:b=(a+1)%4
        step=rng.randrange(54,69)
        cx,cy=3+moves[a][0]+moves[b][0],3+moves[a][1]+moves[b][1]
        for x,y in product(range(7),repeat=2):
            u,v=480+step*(x-3),330+step*(y-3)
            d.rectangle((u-step//2,v-step//2,u+step//2,v+step//2),outline=LINE,width=2)
        dot(480,330,19,'#135dcc')
        labels=rng.sample(range(4),4)
        for j,(dx,dy,_) in enumerate(moves):text(480+step*(cx+dx-3),330+step*(cy+dy-3),labels[j],29)
        text(480,54,'  /  '.join(moves[t][2] for t in (a,b,labels.index(answer))),30)
    elif family=='depth':
        prompt='Each tower consists of identical cubes viewed from above at an angle. Which numbered tower contains the most cubes?'
        # Orthographic isometric view. Different base elevations on screen, identical world floor.
        colors=['#e8b05c','#518cae','#b46784','#58a98e'];rng.shuffle(colors)
        def drawcube(x,y,col):
            a,b,h=63,30,66
            d.polygon([(x-a,y),(x,y+b),(x,y+b-h),(x-a,y-h)],fill=col,outline=INK,width=2)
            d.polygon([(x+a,y),(x,y+b),(x,y+b-h),(x+a,y-h)],fill=col,outline=INK,width=2)
            d.polygon([(x-a,y-h),(x,y-h-b),(x+a,y-h),(x,y-h+b)],fill='white',outline=INK,width=2)
        bases=rng.sample([375,428,480,500],4)
        heights=rng.sample([1,2,3],3); heights.insert(answer,4)
        for j,height in enumerate(heights):
            x=146+224*j;y=bases[j]
            for k in range(height):drawcube(x,y-66*k,colors[j])
            text(x,y+60,j,27)
    elif family=='tracking':
        prompt='Frames progress left to right. Four identical disks rotate together around the center by a constant 45 degrees each frame. Frame 4 is obscured. Which final number belongs to the disk marked red at the start?'
        sign=rng.choice([-1,1]); start=rng.choice([0,1]);labels=rng.sample(range(4),4)
        # Six frames force direction to matter. Each maps disk j to slot (j + direction*2) with an extra 45 degree offset.
        radius=rng.randint(43,55)
        for frame in range(6):
            x=90+156*frame;y=300
            text(x,160,frame+1,22)
            d.ellipse((x-72,y-72,x+72,y+72),outline=LINE,width=2)
            for j in range(4):
                phi=math.pi*(2*j+start+sign*frame)/4
                u=x+radius*math.cos(phi);v=y+radius*math.sin(phi)
                dot(u,v,15,RED if frame==0 and labels[j]==answer else INK)
                if frame==5:text(u,v,labels[j],20,'white')
            if frame==3:
                d.rectangle((x-73,y-75,x+73,y+75),fill='#99a7bb');text(x,y,'?',38,'white')
        # Identical symmetric disks produce an ambiguous direction. Add a neutral orientation cue on the rotating platform.
        for frame in [0,1,2,4,5]:
            phi=math.pi*(start+sign*frame)/4+.27
            x=90+156*frame
            d.line((x+26*math.cos(phi),300+26*math.sin(phi),x+38*math.cos(phi),300+38*math.sin(phi)),width=5,fill=ACCENT)
        prompt+=' The short green spoke turns with the platform.'
    elif family=='abstraction':
        prompt='The top three pairs demonstrate the same transformation. Which numbered option completes the fourth pair?'
        r=rng.choice([1,2,3])
        patterns=[quarter() for _ in range(4)]
        for j,p in enumerate(patterns):
            y=92+137*j
            glyph(175,y,p[0],24)
            d.line((260,y,338,y),fill=LINE,width=4);d.polygon([(338,y-9),(357,y),(338,y+9)],fill=INK)
            if j<3:glyph(430,y,p[r],24,ACCENT)
            else:text(430,y,'?',38,ACCENT)
        d.line((535,35,535,565),fill=LINE,width=2)
        options=patterns[3]
        for j in range(4):
            x=650+180*(j%2);y=170+244*(j//2)
            glyph(x,y,options[(r+j-answer)%4],26,ACCENT);text(x,y+75,j)
    else:
        prompt='Compare the intended pattern (left) with the result (right). Which row changed? Answer 0, 1 or 2 for that row, or 3 if the two boards are identical.'
        text(266,58,'Intended');text(698,58,'Result')
        offset=rng.randrange(7);bit=rng.randrange(9)
        for row in range(3):
            y=166+146*row
            text(45,y,row)
            for col in range(7):
                pattern=rng.randrange(1,511)
                for side in range(2):
                    x=91+col*58+side*432
                    mismatch=side==1 and row==answer and col==offset
                    glyph(x,y,pattern^((1<<bit) if mismatch else 0),15)
    data=io.BytesIO();im.save(data,format='PNG')
    return data.getvalue(),prompt,answer

def generate(folder,seed,count):
    folder.mkdir(parents=True,exist_ok=False)
    rows=[];seen=set()
    for family in NAMES:
        next_seed=seed
        for j in range(count):
            # A group shares its instruction, layout and nuisance variables.
            for attempt in range(100):
                groupseed=next_seed;next_seed+=1
                cases=[render(family,groupseed,k) for k in range(4)]
                keys={hashlib.sha256(b).hexdigest() for b,_,_ in cases}
                if len(keys)==4 and not keys.intersection(seen):break
            else:raise ValueError('exhausted unique scenes')
            for blob,q,y in cases:
                digest=hashlib.sha256(blob).hexdigest()
                seen.add(digest)
                (folder/(digest+'.png')).write_bytes(blob)
                rows.append(dict(seed=groupseed,sha=digest,question=q,answer=y,group=f'{family}-{j}',family=family))
    random.Random(seed).shuffle(rows)
    man=json.dumps(dict(version=1,seed=seed,groups=count,cases=rows),sort_keys=True).encode()
    (folder/'manifest.json').write_bytes(man)
    return hashlib.sha256(man).hexdigest()
