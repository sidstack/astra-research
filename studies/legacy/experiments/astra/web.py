"""End-to-end Chrome fixture. The grader observes submitted form data only."""
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import threading,json,os,time,signal,subprocess,sys,urllib.parse
from PIL import ImageGrab
from ground import E,A
assert os.environ['ASTRA_XVFB']=='1'
name=sys.argv[1]
out=E/'desktop'/name/'chrome'
out.mkdir(parents=True,exist_ok=False)
run=A/'native'/name/'chrome'
run.mkdir(parents=True,exist_ok=False)
saved=[]
class Page(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def page(self,content):
        self.send_response(200);self.send_header('Content-Type','text/html');self.end_headers()
        self.wfile.write(('<title>Build queue</title><style>body{font:22px sans-serif;margin:70px;color:#224466}button{padding:10px;font:inherit}input{width:18px;height:18px}p{padding:18px;background:#edf3f9}</style>'+content).encode())
    def do_GET(self):
        self.page('<h1>Nightly builds</h1><form method=post>'+''.join(f'<p>{i+1:02} &nbsp; <label><input type=checkbox name=target value={x}> {x}</label></p>' for i,x in enumerate('Acorn Lotus Maple Pine Apple Orchid Cedar Spruce Olive Birch'.split()))+'<button>Apply selection</button></form>')
    def do_POST(self):
        selected=urllib.parse.parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode()).get('target',[])
        saved.append(selected);self.page('<h1>Selection saved</h1><p>'+', '.join(selected)+'</p>')
srv=ThreadingHTTPServer(('127.0.0.1',0),Page)
threading.Thread(target=srv.serve_forever,daemon=True).start()
app=subprocess.Popen(['google-chrome','--user-data-dir='+str(run/'profile'),'--disable-background-networking','--disable-component-update','--disable-sync','--disable-default-apps','--disable-gpu','--disable-features=Translate','--no-first-run','--no-default-browser-check','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1','--window-position=0,0','--window-size=1270,780','--app=http://127.0.0.1:'+str(srv.server_port)+'/'],stdout=subprocess.DEVNULL,stderr=(run/'chrome.log').open('w'),start_new_session=True)
try:
    time.sleep(3)
    assert app.poll() is None
    ImageGrab.grab().save(out/'initial.png')
    cfg=(A/'native'/name/'retry'/'actor.toml').read_text()
    import re
    (run/'actor.toml').write_text(re.sub('127.0.0.1:[0-9]+','127.0.0.1:28105',cfg))
    t=time.monotonic()
    result=subprocess.run(['target/release/opendive','--config',run/'actor.toml','run','--no-orb','--delay','0','--task','In Nightly builds select only Maple and Olive, apply the selection and check the saved list.'],env=dict(os.environ,OPENDIVE_TRACE='1'),timeout=90,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    elapsed=time.monotonic()-t
    (out/'agent.log').write_text(result.stdout)
    ImageGrab.grab().save(out/'final.png')
    row=dict(task='chrome',success=saved==[['Maple','Olive']],exit=result.returncode,seconds=round(elapsed,3),actions=result.stdout.count('Executed '),claims_success=result.returncode==0 and 'Unable to' not in result.stdout,submitted=saved)
    (out/'result.json').write_text(json.dumps(row,indent=2));print(name,row)
finally:
    if app.poll() is None:os.killpg(app.pid,signal.SIGTERM);app.wait(timeout=10)
    srv.shutdown()
