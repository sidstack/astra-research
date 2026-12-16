"""Isolated native GUI smoke. Only X11 pixels, task and ordinary OpenDive history reach Pi."""
import json,os,subprocess,sys,threading,time,math,re,hashlib,urllib.request
from pathlib import Path
from http.server import HTTPServer,BaseHTTPRequestHandler
from PIL import ImageGrab
import tkinter as tk
from ground import A,E
ROOT=Path.cwd()
name,task=sys.argv[1:]
assert os.environ.get('ASTRA_XVFB')=='1' and not os.environ.get('WAYLAND_DISPLAY')
out=E/'desktop'/name/task
out.mkdir(parents=True,exist_ok=False)
run=A/'native'/name/task;run.mkdir(parents=True,exist_ok=False)
requests=[]
class Pass(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        assert self.path=='/v1/chat/completions'
        b=self.rfile.read(int(self.headers['Content-Length']))
        t=time.monotonic()
        with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:28105'+self.path,b,{'Content-Type':'application/json'}),timeout=60) as r:raw=r.read()
        elapsed=time.monotonic()-t
        ans=json.loads(raw)
        requests.append(dict(start=t-start,ms=round(elapsed*1000,1),usage=ans['usage'],output=ans['choices'][0]['message']['content']))
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(raw)
srv=HTTPServer(('127.0.0.1',0),Pass)
threading.Thread(target=srv.serve_forever,daemon=True).start()
profile=(ROOT/'opendive.toml').read_text().replace('8098',str(srv.server_port)).replace('max_steps = 20','max_steps = 12')
profile=profile.replace('"instructions.md"','"'+str(ROOT/'instructions.md')+'"').replace('"skills/editing.md"','"'+str(ROOT/'skills/editing.md')+'"')
(run/'actor.toml').write_text('\n'.join(l for l in profile.splitlines() if not l.startswith('key_file')))
win=tk.Tk();win.geometry('1280x800+0+0');win.configure(bg='#e4eaee');win.title('Notebook')
win.option_add('*Font','Sans 15')
saved=[];events=[];paths=[]
def header(text):
    tk.Label(win,text=text,bg='#162c45',fg='white',padx=20,pady=18,anchor='w').pack(fill='x')
def panel():
    p=tk.Frame(win,padx=28,pady=26);p.place(x=284,y=165,width=710,height=445)
    return p
def form(fail):
    header('Workspace settings')
    p=panel()
    tk.Label(p,text='Release notification',font='Sans 22 bold').pack(anchor='w')
    title=tk.StringVar(value='Mercury')
    field=tk.Entry(p,textvariable=title,width=28)
    tk.Label(p,text='Project').pack(anchor='w',pady=(18,2));field.pack(anchor='w')
    quiet=tk.BooleanVar(value=False)
    tk.Checkbutton(p,text='Quiet mode',variable=quiet).pack(anchor='w',pady=14)
    msg=tk.Label(p,text='Unsaved changes');msg.pack(anchor='w')
    def save():
        events.append([title.get(),quiet.get()])
        if fail and len(events)==1:msg.config(text='Save failed. No changes applied. Try again.',fg='#b13200')
        else:
            state=[title.get(),quiet.get()]
            (run/'saved.json').write_text(json.dumps(state))
            saved.append(state);msg.config(text='Saved '+state[0]+(' · Quiet' if state[1] else ' · Normal'),fg='#007248')
    tk.Button(p,text='Save settings',command=save).pack(side='right')
    return 'Set the project to Juniper, enable Quiet mode and save the settings. Verify that the save succeeded.'
def canvas():
    header('Ink   /   Freehand pen active')
    board=tk.Canvas(win,bg='white',highlightthickness=0);board.pack(fill='both',expand=True)
    def move(e):
        if paths:
            board.create_line(*paths[-1][-1],e.x,e.y,width=5,fill='#124880')
            paths[-1].append([e.x,e.y])
    board.bind('<ButtonPress-1>',lambda e:paths.append([[e.x,e.y]]))
    board.bind('<B1-Motion>',move)
    return 'Draw a large upright equilateral triangle with one horizontal bottom edge on the whiteboard. Use only three straight sides, joined at the corners.'
def triangle():
    # Evaluate the actual ink against a fitted upright triangle, not the proposed coordinates.
    points=sum(paths,[])
    if len(points)<10:return False
    x,y=zip(*points);w=max(x)-min(x);h=max(y)-min(y)
    if w<150 or not .74*w<h<.99*w:return False
    vertices=[(min(x),max(y)),((min(x)+max(x))/2,min(y)),(max(x),max(y))]
    ideal=[(a+(c-a)*i/80,b+(d-b)*i/80) for (a,b),(c,d) in zip(vertices,vertices[1:]+vertices[:1]) for i in range(80)]
    def cover(a,b):return max(min(math.dist(i,j) for j in b) for i in a)
    length=sum(math.dist(a,b) for p in paths for a,b in zip(p,p[1:]))
    return 2.7*w<length<3.35*w and max(cover(points,ideal),cover(ideal,points))<.055*w
if task=='draw':prompt=canvas();grade=triangle
elif task=='retry':
    prompt=form(True)
    grade=lambda:(run/'saved.json').exists() and json.loads((run/'saved.json').read_text())==['Juniper',True]
elif task=='editor':
    header('Local config editor    ·    Ctrl+S saves')
    editor=tk.Text(win,font='Monospace 19',padx=25,pady=24);editor.pack(fill='both',expand=True)
    body='[east]\nretries = 2\nenabled = true\n\n[west]\nretries = 2\nenabled = false\n'
    editor.insert('1.0',body);editor.mark_set('insert','1.0')
    def persist(e):
        content=editor.get('1.0','end-1c');saved.append(content);(run/'local.ini').write_text(content)
        win.winfo_children()[0].config(text='Local config editor    ·    Saved')
        return 'break'
    win.bind('<Control-s>',persist)
    prompt='Set retries to 6 only in the west section and save. Preserve all other text.'
    grade=lambda:(run/'local.ini').exists() and (run/'local.ini').read_text()==body.replace('[west]\nretries = 2','[west]\nretries = 6')
else:raise ValueError(task)
win.update();win.focus_force()
if task=='editor':editor.focus_force()
win.update()
ImageGrab.grab().save(out/'initial.png')
start=time.monotonic()
proc=subprocess.Popen([ROOT/'target/release/opendive','--config',run/'actor.toml','run','--no-orb','--delay','0','--task',prompt],env=dict(os.environ,OPENDIVE_TRACE='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
try:
    while proc.poll() is None and time.monotonic()-start<90:win.update();time.sleep(.004)
    if proc.poll() is None:proc.kill()
    log=proc.communicate()[0];win.update()
    elapsed=time.monotonic()-start
    ImageGrab.grab().save(out/'final.png')
    (out/'agent.log').write_text(log)
    actions=[json.loads(l.split(' proposed ',1)[1]) for l in log.splitlines() if l.startswith('Step ') and ' proposed {' in l]
    ok=grade()
    result=dict(task=task,success=ok,exit=proc.returncode,seconds=round(elapsed,3),actions=log.count('Executed '),proposals=len(actions),repeats=sum(a==b and a['action']!='type' for a,b in zip(actions,actions[1:])),inference_ms=round(sum(z['ms'] for z in requests)),claims_success=proc.returncode==0 and 'Unable to' not in log,save_attempts=len(events),requests=requests)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(name,task,ok,result['actions'],result['exit'],len(requests))
finally:
    if proc.poll() is None:proc.kill();proc.wait()
    win.destroy();srv.shutdown()
