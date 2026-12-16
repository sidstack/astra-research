"""Second, harness-only drawing study. One unmodified routed Pi, two stroke unit contracts."""
import tkinter as tk
from PIL import ImageGrab
import subprocess,time,os,sys,random,json,hashlib,math,threading,urllib.request
from http.server import BaseHTTPRequestHandler,HTTPServer
from geometry import targets,score
from ground import A,E
def corners(points):
    # Douglas-Peucker on executed event samples. Preserve the actor's endpoints.
    if len(points)<3:return points
    x,y=points[0];u,v=points[-1];length=math.hypot(u-x,v-y)
    def distance(p):
        a,b=p
        if length<1:return math.dist(p,(x,y))
        return abs((a-x)*(v-y)-(b-y)*(u-x))/length
    ix=max(range(1,len(points)-1),key=lambda i:distance(points[i]))
    if distance(points[ix])<=5:return [points[0],points[-1]]
    return corners(points[:ix+1])[:-1]+corners(points[ix:])
def batch():
    seed=random.Random(1473)
    pairs=[(t[0],dim) for dim in ('1440x900','900x1440') for t in targets]
    seed.shuffle(pairs)
    env=os.environ.copy()
    for k in ('WAYLAND_DISPLAY','WAYLAND_SOCKET','DISPLAY'):env.pop(k,None)
    env['ASTRA_XVFB']='1'
    n=0;tokens=0
    for i,(kind,dim) in enumerate(pairs):
        order=['pixels','normalized'] if i%2 else ['normalized','pixels']
        for unit in order:
            assert n<=240 and tokens<38000
            subprocess.run(['xvfb-run','-a','-s',f'-screen 0 {dim}x24',sys.executable,__file__,dim,kind,unit],env=env,check=True)
            info=json.loads((E/'pen'/f'{kind}-{dim}-{unit}'/'result.json').read_text())
            n+=len(info['usage']);tokens+=sum(z['completion_tokens'] for z in info['usage'])
def test(dim,kind,unit):
    assert os.environ.get('ASTRA_XVFB')=='1'
    w,h=map(int,dim.split('x'))
    _,description,n,ratio=next(t for t in targets if t[0]==kind)
    dest=E/'pen'/f'{kind}-{dim}-{unit}'
    dest.mkdir(parents=True,exist_ok=False)
    usage=[]
    class Transport(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            assert self.path=='/v1/chat/completions'
            raw=self.rfile.read(int(self.headers['Content-Length']))
            key=(__import__('pathlib').Path.home()/'.config/opencode/dev-gpu-key').read_text().strip()
            req=urllib.request.Request('http://127.0.0.1:8098'+self.path,raw,{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=60) as r:ans=r.read()
            usage.append(json.loads(ans)['usage'])
            self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(ans)
    server=HTTPServer(('127.0.0.1',0),Transport)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    import re
    cfg=(A/'native/ctrlFixed/retry/actor.toml').read_text().replace('max_steps = 12','max_steps = 5')
    cfg=re.sub(r'127\.0\.0\.1:\d+',f'127.0.0.1:{server.server_port}',cfg)
    cfg=cfg.replace('[agent]',f'[agent]\nstroke_pixels = {str(unit=="pixels").lower()}')
    (A/'pen.toml').write_text(cfg)
    win=tk.Tk();win.title('Board');win.geometry(dim+'+0+0')
    board=tk.Canvas(win,bg='white',highlightthickness=0);board.pack(fill='both',expand=True)
    board.create_text(16,18,text='Freehand pen active',anchor='w',font='Sans 13',fill='#405269')
    paths=[]
    def move(e):
        if paths:
            board.create_line(*paths[-1][-1],e.x,e.y,width=4,fill='#124880')
            paths[-1].append((e.x,e.y))
    board.bind('<ButtonPress-1>',lambda e:paths.append([(e.x,e.y)]));board.bind('<B1-Motion>',move)
    win.update();win.focus_force();win.update()
    im=ImageGrab.grab();assert im.size==(w,h)
    start=hashlib.sha256(im.tobytes()).hexdigest()
    ask=f'Draw {description} as a large closed outline in one continuous freehand stroke. Use one straight segment per side. Check its proportions.'
    t=time.monotonic()
    proc=subprocess.Popen([A/'spatial/target/release/opendive','--config',A/'pen.toml','run','--no-orb','--delay','0','--task',ask],env=dict(os.environ,OPENDIVE_TRACE='1'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    try:
        while proc.poll() is None and time.monotonic()-t<60:win.update();time.sleep(.004)
        if proc.poll() is None:proc.kill()
        log=proc.communicate()[0];win.update()
        elapsed=round(time.monotonic()-t,3)
        ImageGrab.grab().save(dest/'final.png');(dest/'agent.log').write_text(log)
        points=corners(paths[0]) if len(paths)==1 else []
        ok,why=score(points,w,h,kind,n,ratio)
        doc=dict(dim=dim,kind=kind,unit=unit,initial=start,hit=ok,reason=why,seconds=elapsed,actions=log.count('Executed '),exit=proc.returncode,strokes=len(paths),vertices=points,usage=usage)
        (dest/'result.json').write_text(json.dumps(doc,indent=2))
        print(kind,dim,unit,why,len(usage),flush=True)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        win.destroy();server.shutdown()
if __name__=='__main__':
    if len(sys.argv)>1:test(*sys.argv[1:])
    else:batch()
