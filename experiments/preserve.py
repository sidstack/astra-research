"""Fixed independent smoke suite. No execution of generated code or tools."""
from tools.runner import WORK,sha
import json,random,re,io,sys,base64
from PIL import Image,ImageFont,ImageDraw
def cases():
 rng=random.Random(187134)
 data=[]
 def add(fam,q,y,**kw):
    data.append((fam,dict(text=q,system='Follow the request precisely. Give the answer only, with no markdown or explanation.',limit=64,**kw),y))
 for i in range(16):
    a,b,c,d=rng.sample(range(2,18),4)
    if i%4==0:
        q=f'x = [{a},{b},{c},{d}]\nprint(sum(x[1::2]))';answer=b+d
    elif i%4==1:
        q=f's = "{a}-{b}-{c}"\nprint(s.split("-")[-2][::-1])';answer=str(b)[::-1]
    elif i%4==2:
        q=f'v = {a}\nfor n in ({b}, {c}, {d}):\n    v = (v + n) % 11\nprint(v)';answer=(a+b+c+d)%11
    else:
        q=f'm = {{i: i*i for i in [{a},{b},{c},{d}]}}\nprint(m[min(m)])';answer=min(a,b,c,d)**2
    add('coding','What exactly does this Python 3 program print?\n'+q,str(answer))
    if i%2:
        items=rng.sample(['Al','Bo','Cy','Di','El','Fu'],4)
        facts=[f'{x} finished before {z}.' for x,z in zip(items,items[1:])]
        rng.shuffle(facts);k=rng.randrange(4)
        add('reasoning',' '.join(facts)+' No ties or other runners. Give the two-letter name of the person in position '+str(k+1)+' from the front.',items[k])
    else:
        add('reasoning',f'Each of {a} trays contains {b} pears and {c} plums. I add {d} pears to one tray. How many pears total? Reply with digits.',str(a*b+d))
    code=f'T{rng.randrange(100,999)}';k=rng.choice(['day','week','month'])
    params=dict(type='object',properties=dict(period=dict(type='string',enum=['day','week','month']),label=dict(type='string')),required=['label','period'],additionalProperties=False)
    actions=[dict(type='function',function=dict(name=j,description=desc,parameters=params)) for j,desc in [('list_events','List scheduled events by label and period.'),('count_notes','Count notebook entries by label and period.')]]
    choice=rng.randrange(2);rng.shuffle(actions)
    add('tools',f"Use the appropriate tool once to {['list events','count notes'][choice]} for label {code} for the current {k}.",
        [ ['list_events','count_notes'][choice],dict(label=code,period=k)],tools=actions)
    vals=rng.sample(['Amber','Moss','Sage','Cloud','Rock','Reed','Orchid','Petal','Raven','Cloudy','Bee','Rain','Bloom','Glass','Snow','Leaf'],12)
    im=Image.new('RGB',(960,640),'#fcfaf3');draw=ImageDraw.Draw(im)
    target=rng.randrange(12)
    for j,v in enumerate(vals):
        x=120+240*(j%4)+rng.randint(-14,14);y=108+210*(j//4)+rng.randint(-40,40)
        w=60 if i<8 else 49;h=33 if i<8 else 17
        draw.rounded_rectangle((x-w,y-h,x+w,y+h),10,fill='#13505c')
        draw.text((x,y),v,font=ImageFont.load_default(21 if i<8 else 16),anchor='mm',fill='white')
        if j==target:rect=(x-w,y-h,x+w,y+h)
    buf=io.BytesIO();im.save(buf,format='PNG')
    add('grounding',f'Locate the {vals[target]} button. Return only the center as [x,y] using 0 to 1000 normalized coordinates, origin top left.',rect,png=base64.b64encode(buf.getvalue()).decode())
 for i,(q,a) in enumerate([
   ('Change the verb in brackets to the simple past. She [teach] biology. Return only the verb.','taught'),
   ('Complete using fewer or less. This needs ___ water.','less'),
   ('What is the plural of child in English?','children'),
   ('Give the adjective in this sentence. The old ship vanished.','old'),
   ('Translate into Spanish using one word in lowercase. Monday','lunes'),
   ('Translate the French noun maison into English. Give one word.','house'),
   ('Write the French word for Wednesday in lowercase.','mercredi'),
   ('Give the opposite of narrow in English. One word.','wide'),
   ('Which word is the subject in “The dog chased cats”? Return the noun.','dog'),
   ('Complete with their, there or they’re. They packed ___ bags.','their'),
   ('En español, escribe el plural de luz.','luces'),
   ('Réponds en français. Quel mois vient juste après mars ?','avril'),
   ('Wähle das richtige Wort. Ich (bin, ist, sind) hier.','bin'),
   ('Give the missing article. She ate ___ apple.','an'),
   ('Return the past participle of write in English.','written'),
   ('Which one is a conjunction? Quickly, but, pillow.','but')]):add('language',q,a)
 rng.shuffle(data)
 return data
def grade(fam,res,y):
    s=res['answer'].strip()
    if fam=='tools':
        try:
            c,=res['calls'];func=c['function']
            return res['finish'] in ('stop','tool_calls') and func['name']==y[0] and json.loads(func['arguments'])==y[1]
        except (TypeError,KeyError,ValueError):return False
    if res['finish']!='stop':return False
    if fam=='grounding':
        try:
            ll=json.loads(s)
            if not isinstance(ll,list) or len(ll)!=2 or any(type(x) not in (int,float) for x in ll):return False
            x,z=ll
            return y[0]<=x*.96<=y[2] and y[1]<=z*.64<=y[3]
        except ValueError:return False
    if fam=='language':return s.lower().rstrip('.')==y
    return s==y
def run(name):
    folder=WORK/'guard'/name;folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    data=cases()
    for fam,req,y in data:
        print(json.dumps(req),flush=True)
        res=json.loads(input())
        rows.append(dict(family=fam,hit=grade(fam,res,y),result=res,request=sha(json.dumps(req).encode())))
        (folder/'results.json').write_text(json.dumps(rows))
        if res['finish']=='transport':raise RuntimeError
    print('{}',flush=True)
if __name__=='__main__':run(sys.argv[1])
