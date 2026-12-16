"""Private Qt micro-applications. Event handlers have no access to target states."""
import random,json,math
from pathlib import Path
from PySide6.QtWidgets import QApplication,QWidget,QLabel,QPushButton
from PySide6.QtCore import Qt,QSize,QPoint,QBuffer,QIODevice
from PySide6.QtGui import QPixmap,QColor,QPainter,QPen,QPolygon,QFont,QIcon
from PySide6.QtTest import QTest
app=QApplication([])
app.setStyle("Fusion")
W,H=960,640
ink='#192f49'
blue='#235fbb'
green='#007260'
gray='#53677d'
paper='#f4f6fa'
colors=dict(coral='#df5142',gold='#e8ab24',violet='#764dc0',blue='#287bd4',green='#24916c',black='#263346')
names='Atlas Brook Cedar Dove Elm Flint Grove Harbor Iris Jade Koi Lake Maple Noon Oak Pond Quartz Reed Snow Tide Vale West Yew Zinc'.split()
def asbytes(pm):
    b=QBuffer()
    b.open(QIODevice.WriteOnly)
    assert pm.save(b,'PNG')
    return bytes(b.data())
class Canvas:
    def __init__(self,w,h):
        self.pm=QPixmap(w,h);self.pm.fill(QColor('transparent'))
        self.p=QPainter(self.pm); self.p.setRenderHint(QPainter.Antialiasing)
    def dot(self,x,y,r,c):
        self.p.setPen(Qt.NoPen);self.p.setBrush(QColor(c));self.p.drawEllipse(QPoint(x,y),r,r)
    def line(self,x,y,u,v,c=ink,w=4):
        self.p.setPen(QPen(QColor(c),w));self.p.drawLine(x,y,u,v)
    def poly(self,points,c):
        self.p.setPen(QPen(QColor(ink),2));self.p.setBrush(QColor(c));self.p.drawPolygon(QPolygon([QPoint(*p) for p in points]))
    def finish(self):
        self.p.end();return self.pm
def tiles(bits,scale=20):
    c=Canvas(scale*3,scale*3)
    for i in range(9):
        c.dot((i%3)*scale+scale//2,(i//3)*scale+scale//2,scale*3//8,ink if bits>>i&1 else '#c9d4e4')
    return c.finish()
class Desktop(QWidget):
 def __init__(self,path,title,code,theme=ink):
    super().__init__();self.setFixedSize(W,H);self.setStyleSheet('background:'+paper)
    self.path=path;self.buttons={};self.state={};self.selections={};self.saved=False;self.theme=theme
    self.label(0,0,W,70,'',bg=theme)
    self.label(18,8,500,54,title,27,'white',align='left')
    self.label(702,10,230,50,code,17,'white',align='right')
    self.status=self.label(28,565,510,49,'No changes saved',18,gray,align='left')
 def label(self,x,y,w,h,text,size=21,color=ink,bg='transparent',align='center'):
    l=QLabel(self);l.setGeometry(x,y,w,h)
    if type(text)==QPixmap:l.setPixmap(text)
    else:l.setText(text)
    l.setStyleSheet(f'background:{bg};color:{color};font:{size}px "DejaVu Sans";padding:0px;')
    l.setAlignment(Qt.AlignVCenter|dict(left=Qt.AlignLeft,right=Qt.AlignRight,center=Qt.AlignHCenter)[align]);return l
 def button(self,key,x,y,w,h,text,handler,primary=False,sz=19):
    b=QPushButton(self);b.setGeometry(x,y,w,h)
    if type(text)==QPixmap:b.setIcon(QIcon(text));b.setIconSize(text.size())
    else:b.setText(text)
    bg=self.theme if primary else 'white';fg='white' if primary else ink
    b.setStyleSheet(f'QPushButton{{background:{bg};color:{fg};border:2px solid #bdcbdc;border-radius:7px;font:600 {sz}px "DejaVu Sans"}} QPushButton:checked{{background:#b2ead4;color:#0a4338;border:4px solid #007260}} QPushButton:disabled{{background:#dbe3ec;color:#60738b}}')
    b.clicked.connect(lambda checked=False:handler())
    assert key not in self.buttons
    self.buttons[key]=b;return b
 def dirty(self):
    self.saved=False;self.status.setText('Unsaved changes');self.status.setStyleSheet('font:18px "DejaVu Sans";color:#ac4c19')
 def choice(self,group,val,x,y,w,h,text,sz=19):
    def choose():
        self.state[group]=val;self.dirty()
        for k,b in self.selections[group].items():b.setChecked(k==val)
    b=self.button((group,val),x,y,w,h,text,choose,sz=sz)
    b.setCheckable(True);self.selections.setdefault(group,{})[val]=b
    return b
 def commit(self,title,x=716,y=558,w=212,h=58,required=()):
    def save():
        if any(k not in self.state for k in required):
            self.status.setText('Finish your selection first');return
        tmp=self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.state,sort_keys=True));tmp.replace(self.path)
        self.saved=True;self.status.setText('Saved successfully');self.status.setStyleSheet('font: bold 19px "DejaVu Sans";color:'+green)
    self.button('save',x,y,w,h,title,save,True)
 def capture(self):
    app.processEvents()
    return asbytes(self.grab())
 def click(self,x,y):
    b=self.childAt(x,y)
    if b is not None:
        QTest.mouseClick(b,Qt.LeftButton,Qt.NoModifier,b.mapFrom(self,QPoint(x,y)))
    app.processEvents()
    return next((key for key,v in self.buttons.items() if b==v),None)
 def center(self,key):
    b=self.buttons[key];assert b.isVisible() and b.isEnabled()
    c=b.geometry().center();return c.x(),c.y()
 def readback(self):
    return json.loads(self.path.read_text()) if self.path.exists() else None

def build(row,path):
 name,idx,seed=row
 r=random.Random(seed);code=f'#{seed%100000000:08d}'
 ns=r.sample(names,16);cs=r.sample(list(colors),6)
 u=r.randrange(4);v=r.randrange(3)
 def window(title,theme=ink):return Desktop(path,title,code,theme)
 if name=='shelf':
    d=window('Shelf    /    Assign a collection')
    a=r.randrange(12)
    d.label(40,90,880,48,'Select the destination collection',24,align='left')
    for j in range(12):
        d.choice('collection',j,40+(j%4)*222,161+(j//4)*115,200,91,ns[j])
    d.commit('Save selection',required=['collection'])
    goal={'collection':a};task=f'Assign this item to the {ns[a]} collection and save.'
 elif name=='wires':
    d=window('Patch panel    /    Connect a pair','#304373')
    a=r.randrange(5);b=r.randrange(5)
    d.label(50,86,300,44,'Source');d.label(600,86,300,44,'Destination')
    for j in range(5):
        d.choice('in',j,60,145+j*78,275,61,ns[j])
        d.choice('out',j,625,145+j*78,275,61,ns[5+j])
    d.label(360,267,240,100,'→',56,gray)
    d.commit('Connect',required=['in','out'])
    goal={'in':a,'out':b};task=f'Connect source {ns[a]} to destination {ns[5+b]} and save using Connect.'
 elif name=='agenda':
    d=window('Agenda   /   Book studio time','#285457')
    days=['Mon','Tue','Wed','Thu','Fri'];hours=['09:30','11:00','13:30','15:00']
    a=r.randrange(5)
    for j,t in enumerate(days):d.label(170+j*149,97,134,46,t)
    for k,t in enumerate(hours):
        d.label(18,155+k*96,140,76,t)
        for j in range(5):d.choice('slot',5*k+j,170+j*149,155+k*96,134,76,'Open',16)
    d.commit('Book time',required=['slot']);goal={'slot':5*u+a}
    task=f'Book the open slot for {days[a]} at {hours[u]} using Book time.'
 elif name=='mixer':
    d=window('Mixdesk    /    Solo tracks','#343449')
    a,b=sorted(r.sample(range(6),2))
    d.state['solo']=[]
    d.label(40,88,880,52,'Choose the channels to solo',22)
    def toggle(j):
        d.state['solo']=sorted(set(d.state['solo'])^{j});d.dirty()
    for j in range(6):
        x=36+150*j;h=r.randrange(52,200)
        d.label(x,156,132,48,ns[j],20)
        d.label(x+48,225,36,200,'',bg='#d1dae6')
        d.label(x+48,425-h,36,h,'',bg=green)
        d.button(j,x,452,132,62,'Solo',lambda j=j:toggle(j)).setCheckable(True)
    d.commit('Store mix')
    goal={'solo':[a,b]};task=f'Solo only {ns[a]} and {ns[b]}, then store the mix.'
 elif name=='parcel':
    d=window('Dispatch   /   Parcel sorting','#80430e')
    labels=r.sample(range(110,980,5),4)
    d.label(34,100,302,70,'Parcel mass',20,gray)
    d.label(34,180,302,114,str(labels[u])+' g',41,ink,'white')
    d.label(388,86,500,50,'Select a chute')
    for j,n in enumerate(sorted(labels)):
        d.choice('chute',j,405,145+j*98,460,76,f'{n-1} – {n+1} grams')
    d.commit('Dispatch',required=['chute']);goal={'chute':sorted(labels).index(labels[u])}
    task='Select the chute whose interval includes this parcel’s mass and dispatch it.'
 elif name=='turntable':
    d=window('Turntable    /    Rotate sample','#563361')
    a=r.randrange(1,4);s=r.randrange(4)
    dirs=['north','east','south','west']
    d.state['angle']=s
    pic=d.label(140,140,310,310,'',bg='white')
    def render():
        c=Canvas(310,310);theta=d.state['angle']*math.pi/2
        c.poly([(round(155+x*math.cos(theta)-y*math.sin(theta)),round(155+y*math.cos(theta)+x*math.sin(theta))) for x,y in [(0,-122),(65,-40),(23,-40),(23,94),(-23,94),(-23,-40),(-65,-40)]],blue)
        pic.setPixmap(c.finish())
    def move():
        d.state['angle']=(d.state['angle']+1)%4;render();d.dirty()
    render();d.button('cw',535,245,340,97,'Clockwise 90°',move)
    d.commit('Apply');goal={'angle':(s+a)%4}
    task=f'Point the blue arrow {dirs[(s+a)%4]} (north is up), then apply.'
 elif name=='rail':
    d=window('Line planner    /    Local stops','#30596b')
    a=r.randrange(2,7);step=r.choice([-2,-1,1,2])
    c=Canvas(890,90);c.line(45,45,845,45,blue,8)
    for j in range(9):c.dot(45+100*j,45,14,ink)
    d.label(35,250,890,90,c.finish())
    for j in range(9):d.choice('stop',j,30+100*j,157 if j%2==0 else 345,98,74,ns[j],16)
    d.commit('Set stop',required=['stop']);goal={'stop':a+step}
    task=f"Set the stop {abs(step)} station(s) to the {'right' if step>0 else 'left'} of {ns[a]} along the line."
 elif name=='inbox':
    d=window('Postroom    /    File a message','#433c68')
    a=r.randrange(5)
    d.label(33,83,470,45,'Sender   /   Subject',19,gray,align='left')
    folders=['Invoices','Travel','Personal','Research']
    for j in range(5):d.choice('mail',j,30,136+j*78,482,66,ns[j]+'    /    '+ns[j+5]+' update')
    d.label(550,83,369,45,'Move to',19,gray)
    for j,t in enumerate(folders):d.choice('folder',j,560+(j%2)*186,205+(j//2)*109,171,91,t)
    d.commit('File message',required=['mail','folder']);goal={'mail':a,'folder':u}
    task=f'File the message about {ns[a+5]} update in {folders[u]}.'
 elif name=='camera':
    d=window('Studio    /    Camera settings','#3c505c')
    settings=[('ISO',['100','200','400','800']),('Timer',['Off','2 s','10 s']),('Mode',['Sport','Portrait','Night'])]
    wanted=[u,v,r.randrange(3)]
    for j,(t,opts) in enumerate(settings):
        d.label(29,140+127*j,149,71,t,23)
        for k,txt in enumerate(opts):d.choice(t,k,195+184*k,140+127*j,167,71,txt)
    d.commit('Use preset',required=[p[0] for p in settings]);goal={t:k for (t,_),k in zip(settings,wanted)}
    task=f'Configure {settings[2][1][wanted[2]]} mode at ISO {settings[0][1][u]} and Timer {settings[1][1][v]}, then use preset.'
 elif name=='weave':
    d=window('Swatchbook    /    Complete the sequence','#713043')
    a,b=r.sample(range(4),2);seq=[a,b,b,a,b,b,a,b]
    d.label(60,101,840,40,'Repeat the three-swatch motif')
    for j,k in enumerate(seq):d.label(53+96*j,172,84,104,'',bg=colors[cs[k]])
    d.label(821,172,84,104,'?',38,ink,'white')
    for j in range(4):
        c=Canvas(130,76);c.dot(65,38,33,colors[cs[j]])
        d.choice('swatch',j,93+199*j,355,172,112,c.finish())
    d.commit('Finish row',required=['swatch']);goal={'swatch':b}
    task='Choose the colored circle for the missing swatch in the repeating sequence and finish the row.'
 elif name=='ledger':
    d=window('Ledger    /    Reconciliation','#244936')
    a=r.randrange(6);nums=r.sample(range(1000,9999),6)
    for j,t in enumerate(['Ref','Expected','Received','Exception']):d.label(68+212*j,86,186,41,t,19,gray)
    for j,n in enumerate(nums):
        for k,t in enumerate([ns[j],str(n),str(n+(10 if j==a else 0))]):
            d.label(68+212*k,137+66*j,186,55,t,21,ink,'white')
        d.choice('flag',j,707,137+66*j,180,55,'Flag')
    d.commit('Submit audit',required=['flag']);goal={'flag':a}
    task='Flag the only row whose received value differs from expected and submit the audit.'
 elif name=='map':
    d=window('Trail survey    /    Mark a waypoint','#345647')
    a=r.randrange(6);pos=[(150,218),(393,147),(716,184),(233,445),(545,379),(821,467)]
    c=Canvas(960,468)
    for i,j in [(0,1),(1,2),(0,3),(3,4),(4,5),(2,4)]:
        x,y=pos[i];z,t=pos[j];c.line(x,y-72,z,t-72,'#abc8b5',10)
    d.label(0,72,960,468,c.finish())
    for j,(x,y) in enumerate(pos):
        d.label(x-24,y-24,48,48,'',bg=colors[cs[j]])
        d.choice('marker',j,x-70,y+29,140,48,ns[j],17)
    d.commit('Pin waypoint',required=['marker']);goal={'marker':a}
    task=f'Pin the waypoint with the {cs[a]} square using the name below it.'
 elif name=='cabinet':
    d=window('Parts    /    Cabinet lookup','#614734')
    a=r.randrange(3);b=r.randrange(4)
    d.label(22,83,904,42,'Choose a drawer to show its bins')
    def drawer(j):
        d.state.clear();d.state['drawer']=j;d.dirty()
        for k in range(3):d.buttons['D',k].setChecked(k==j)
        for k in range(4):
            button=d.buttons['bin',k];button.setText(ns[4*j+k]);button.setEnabled(True);button.setChecked(False)
    for j in range(3):d.button(('D',j),65,148+123*j,258,103,f'Drawer {j+1}',lambda j=j:drawer(j)).setCheckable(True)
    for j in range(4):d.choice('bin',j,402+(j%2)*238,192+(j//2)*135,216,111,'—').setEnabled(False)
    d.commit('Reserve bin',required=['drawer','bin']);goal={'drawer':a,'bin':b}
    task=f'Reserve the {ns[a*4+b]} bin inside Drawer {a+1}.'
 elif name=='loom':
    d=window('Tile press    /    Stamp a pair','#424778')
    a,b=sorted(r.sample(range(16),2));d.state['tiles']=[]
    def toggle_tile(j):
        d.state['tiles']=sorted(set(d.state['tiles'])^{j});d.dirty()
    d.label(37,130,282,51,'Reference')
    for j in range(16):
        d.label(62+(j%4)*60,194+(j//4)*60,55,55,'',bg=blue if j in [a,b] else '#d6dfec')
        d.button(j,421+(j%4)*113,93+(j//4)*113,104,104,'',lambda j=j:toggle_tile(j)).setCheckable(True)
    d.commit('Stamp');goal={'tiles':[a,b]}
    task='Select the two squares on the right corresponding to the blue cells in the reference, then stamp.'
 else:raise ValueError(name)
 keys=list(goal.items())
 if name=='turntable':keys=['cw']*a
 if name in ('mixer','loom'):keys=[a,b]
 if name=='cabinet':keys=[('D',a),('bin',b)]
 d.show();app.processEvents()
 return d,task,goal,keys+['save']
