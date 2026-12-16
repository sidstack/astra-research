"""Paired X11 Chrome trials. Only the scorer reads target paths."""
import hashlib, json, os, random, re, signal, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image, ImageChops, ImageDraw, ImageGrab
from ground import A,E,D,model,send

# Unit grid references are evaluator-only. Orientation matches upright screen space.
cases = {
    'angle': ('a right angle like a capital L, with equally long arms', [(0,0),(0,1),(1,1)]),
    'peak': ('an inverted V with two equal slopes of 45 degrees',[(0,1),(1,0),(2,1)]),
    'arrow': ('a right-pointing chevron with two equal diagonal segments at 45 degrees',[(0,0),(1,1),(0,2)]),
    'stairs': ('three equal square stair steps ascending to the right, starting with a rise and ending with a horizontal tread',[(0,3),(0,2),(1,2),(1,1),(2,1),(2,0),(3,0)]),
    'wave': ('a capital W made of four equal diagonal segments at 45 degrees, with both valleys at the same height',[(0,0),(1,1),(2,0),(3,1),(4,0)]),
    'triangle': ('a right isosceles triangle with a horizontal base and the right angle at bottom left',[(0,0),(0,1),(1,1),(0,0)]),
    'trapezoid': ('an isosceles trapezoid with horizontal bases, the bottom base three times the top base, height equal to the top base',[(1,0),(2,0),(3,1),(0,1),(1,0)]),
    'cross': ('the outline of a symmetric plus sign made of five equal squares',[(1,0),(2,0),(2,1),(3,1),(3,2),(2,2),(2,3),(1,3),(1,2),(0,2),(0,1),(1,1),(1,0)]),
    'house': ('a house silhouette consisting of a square with a peaked roof on top, roof slopes at 45 degrees, no interior lines',[(0,1),(1,0),(2,1),(2,3),(0,3),(0,1)]),
    'notch': ('the outline of a square with the upper right quarter cut out, like a thick L',[(0,0),(1,0),(1,1),(2,1),(2,2),(0,2),(0,0)])
}
dims = ['1366x768','840x1260']
page = b"""<!doctype html><style>body{margin:0;background:#fefefe;overflow:hidden}
header{height:44px;background:#263448;color:white;font:18px/44px sans-serif;padding-left:22px}
canvas{touch-action:none}</style><header>Sketchbook &nbsp; | &nbsp; Pen selected</header><canvas></canvas>
<script>
const c=document.querySelector('canvas');c.width=innerWidth;c.height=innerHeight-44;
const a=c.getContext('2d');a.lineWidth=4;a.strokeStyle='#155cb9';a.lineCap='round';
c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);a.beginPath();a.moveTo(e.offsetX,e.offsetY)};
c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId)){a.lineTo(e.offsetX,e.offsetY);a.stroke()}};
c.onpointerup=e=>c.releasePointerCapture(e.pointerId);
</script>"""
def grade(im, kind):
    # Match the visible brush color, ignore antialiasing and browser furniture.
    ink=ImageChops.difference(im.convert('RGB'),Image.new('RGB', im.size, '#155cb9'))
    mask=ImageChops.lighter(ImageChops.lighter(ink.getchannel(0),ink.getchannel(1)),ink.getchannel(2)).point(lambda x:255 if x<=10 else 0)
    box=mask.getbbox()
    if not box:return dict(hit=False,reason='empty')
    x,y,u,v=box
    if min(u-x,v-y)<.2*min(im.size):return dict(hit=False,reason='small',box=box)
    size=max(u-x,v-y)
    ref=cases[kind][1]
    scale=(size-4)/max(max(pt) for pt in ref)
    coords=[(round((a-0.5*max(p[0] for p in ref))*scale+size*.5)+2,
             round((b-0.5*max(p[1] for p in ref))*scale+size*.5)+2) for a,b in ref]
    # Pad both to square. Neither independent axis scaling nor clipping.
    buf=Image.new('L',(size+4,size+4))
    buf.paste(mask.crop(box),((size-u+x)//2+2,(size-v+y)//2+2))
    refmask=Image.new('L',buf.size)
    ImageDraw.Draw(refmask).line(coords,fill=255,width=4)
    # PIL's Euclidean distance transform is unavailable here. Test membership
    # against the union of disks around mask points using scanline dilation.
    def match(src,dst):
        import math
        r=max(5,round(.04*size))
        # Build a disk via horizontal runs, no wrap at the mask boundary.
        runs={}
        for j in range(-r,r+1):
            half=math.isqrt(r*r-j*j)
            if half not in runs:
                # Each row as one bitset, least significant bit on the right.
                runs[half]=[]
                k=half*2+1
                for row in dst:
                    bits=row
                    span=1
                    while span<k:
                        bits |= bits << min(span,k-span)
                        span*=2
                    runs[half].append(bits>>half)
        masks=[0]*len(dst)
        for j in range(-r,r+1):
            rows=runs[math.isqrt(r*r-j*j)]
            for i in range(max(0,-j),min(len(rows),len(rows)-j)):
                masks[i+j]|=rows[i]
        return sum((a&b).bit_count() for a,b in zip(src,masks))/sum(a.bit_count() for a in src)
    def bits(m):
        raw=m.convert('1').tobytes()
        n=(m.width+7)//8
        return [int.from_bytes(raw[i:i+n],'big') for i in range(0,len(raw),n)]
    left,right=bits(buf),bits(refmask)
    a=match(left,right);b=match(right,left)
    return dict(hit=min(a,b)>=.95,box=box,precision=a,recall=b)
def trial(kind,dim,unit):
    assert os.environ.get('ASTRA_XVFB')=='1'
    out=E/'transfer'/f'{kind}-{dim}-{unit}'
    out.mkdir(parents=True,exist_ok=False)
    tmp=A/'transfer'/out.name
    tmp.mkdir(parents=True,exist_ok=False)
    w,h=map(int,dim.split('x'))
    calls=[];failed=[]
    class Page(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers();self.wfile.write(page)
        def do_POST(self):
            try:
                assert self.path=='/v1/chat/completions'
                req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert req['model']==model and req['max_tokens']<=256 and len(calls)<4
                t=time.monotonic()
                res=send(req,router=True)
                calls.append(dict(seconds=time.monotonic()-t,usage=res['usage'],finish=res['choices'][0]['finish_reason']))
                raw=json.dumps(res).encode()
                self.send_response(200);self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            except Exception as e:
                failed.append(type(e).__name__);self.send_error(502)
    srv=ThreadingHTTPServer(('127.0.0.1',0),Page)
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    addr=f'127.0.0.1:{srv.server_port}'
    cfg=(A/'native/ctrlFixed/retry/actor.toml').read_text()
    cfg=re.sub(r'127\.0\.0\.1:\d+',addr,cfg).replace('max_steps = 12','max_steps = 2')
    cfg=cfg.replace('[agent]',f'[agent]\nstroke_pixels = {str(unit=="pixels").lower()}').replace('[inference]','[inference]\nmax_tokens = 256')
    (tmp/'actor.toml').write_text(cfg)
    app=subprocess.Popen(['google-chrome','--user-data-dir='+str(tmp/'profile'),'--disable-background-networking','--disable-component-update','--disable-sync','--disable-default-apps','--disable-gpu','--disable-features=Translate','--no-first-run','--no-default-browser-check','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1','--window-position=0,0',f'--window-size={w},{h}','--app=http://'+addr+'/'],stdout=subprocess.DEVNULL,stderr=(tmp/'chrome.log').open('w'),start_new_session=True)
    try:
        time.sleep(2)
        assert app.poll() is None
        im=ImageGrab.grab()
        assert im.size==(w,h)
        assert im.convert('RGB').getpixel((w//2,h//2))==(254,254,254)
        assert grade(im,kind)['reason']=='empty'
        start=hashlib.sha256(im.tobytes()).hexdigest()
        im.save(out/'initial.png')
        task='With the active pen, draw '+cases[kind][0]+'. Make it large and neat, using one continuous stroke. Check the result.'
        t=time.monotonic()
        try:
            r=subprocess.run([A/'spatial/target/release/opendive','--config',tmp/'actor.toml','run','--no-orb','--delay','0','--task',task],env=dict(os.environ,OPENDIVE_TRACE='1'),capture_output=True,text=True,timeout=45)
            log=r.stdout+r.stderr;exitcode=r.returncode
        except subprocess.TimeoutExpired as e:
            log=((e.stdout or b'')+(e.stderr or b'')).decode(errors='replace');exitcode=124
        elapsed=time.monotonic()-t
        (out/'agent.log').write_text(log)
        time.sleep(.3)
        im=ImageGrab.grab();im.save(out/'final.png')
        assert not failed and calls,failed
        z=dict(kind=kind,dim=dim,unit=unit,initial=start,exit=exitcode,seconds=elapsed,actions=log.count('Executed '),calls=calls,**grade(im,kind))
        (out/'result.json').write_text(json.dumps(z,indent=2))
        print(out.name,len(calls),flush=True)
    finally:
        if app.poll() is None:os.killpg(app.pid,signal.SIGTERM);app.wait(timeout=10)
        srv.shutdown()
def batch():
    pairs=[(kind,d) for d in dims for kind in cases]
    random.Random(63235).shuffle(pairs)
    env=dict(os.environ,ASTRA_XVFB='1')
    for k in ('WAYLAND_DISPLAY','WAYLAND_SOCKET','DISPLAY'):env.pop(k,None)
    for i,(kind,dim) in enumerate(pairs):
        hashes=set()
        for u in (['normalized','pixels'] if i%2 else ['pixels','normalized']):
            subprocess.run(['xvfb-run','-a','-s',f'-screen 0 {dim}x24',sys.executable,__file__,kind,dim,u],env=env,check=True)
            hashes.add(json.loads((E/'transfer'/f'{kind}-{dim}-{u}'/'result.json').read_text())['initial'])
        assert len(hashes)==1
if __name__=='__main__':
    if len(sys.argv)>1:trial(*sys.argv[1:])
    else:batch()
