"""Materialise splits without printing held-out examples. Run at repo root."""
import hashlib as h, io,json,sys,zipfile,random,concurrent.futures as cf
from pathlib import Path
from PIL import Image
sys.path.insert(0,'scripts')
from screenspot import samples,fetch,CACHE
D=Path(__file__).resolve().parent
A=Path('/srv/media0/migration/astra')
E=D/'evidence'
def digest(b):return h.sha256(b).hexdigest()
def build():
    seen,words=[],set()
    manifests={}
    def save(name,rows):
        b=json.dumps(rows,sort_keys=True,ensure_ascii=False,indent=1).encode()
        path=A/(name+'.json')
        if path.exists():assert path.read_bytes()==b
        else:path.write_bytes(b)
        manifests[name]=dict(count=len(rows),sha256=digest(b),images=[r['sha256'] for r in rows])
        print(name,len(rows),digest(b),flush=True)
    def add(r,data,split):
        with Image.open(io.BytesIO(data)) as im:
            w,h=im.size
            gray=list(im.convert('L').resize((17,16)).getdata())
            ph=sum((gray[j]>gray[j+1])<<j for j in range(272) if j%17<16)
        prompt=''.join(r['instruction'].lower().split())
        if split!='dev' and (prompt in words or any((ph^p).bit_count()<=22 for p in seen)): return
        x,y,b,c=r['bbox']
        if split=='final': b+=x;c+=y
        if not (0<=x<b<=w and 0<=y<c<=h):return
        words.add(prompt);seen.append(ph)
        sha=digest(data)
        path=A/'inputs'/sha
        if not path.exists():path.write_bytes(data)
        return dict(id=r.get('id',sha[:16]),application=r.get('application','web'),sha256=sha,
                    instruction=r['instruction'],img_size=[w,h],bbox=[x,y,b,c],kind=r.get('ui_type',r.get('data_type')))
    (A/'inputs').mkdir(exist_ok=True)
    pool=samples()
    old=[json.loads(s) for s in Path('artifacts/screenspot/dev-pi-1824.jsonl').read_text().splitlines()]
    assert [x['id'] for x in pool[:52]]==[x['id'] for x in old]
    dev=[add(r,(CACHE/'images'/r['img_filename']).read_bytes(),'dev') for r in old]
    assert all(dev)
    save('dev',dev)
    for r in list(map(json.loads,Path('artifacts/screenspot/strelka-93968cc2/r9700/balanced.jsonl').read_text().splitlines())):
        words.add(''.join(r['instruction'].lower().split()))
    rng=random.Random(161226)
    def pro(r):
        try:return fetch('images/'+r['img_filename']).read_bytes()
        except Exception:return None
    val=[]
    remaining=pool[52:];rng.shuffle(remaining)
    with cf.ThreadPoolExecutor(4) as ex:
        for i in range(0,160,8):
            block=remaining[i:i+8]
            for r,data in zip(block,ex.map(pro,block)):
                if data and (z:=add(r,data,'val')):val.append(z)
                if len(val)==36:break
            if len(val)==36:break
    assert len(val)==36
    save('val',val)
    web=json.loads((A/'web.json').read_text());rng.shuffle(web)
    with (A/'web.zip').open('rb') as f: assert h.file_digest(f,'sha256').hexdigest()=='750555b8b06e3898634c610cd904600feb7ec7ca530e625a00c1416a73d829ee'
    with zipfile.ZipFile(A/'web.zip') as f:
        urls={Path(s).name:s for s in f.namelist() if '__MACOSX' not in s}
        final=[]
        for r in web:
            if r['img_filename'] in urls and (z:=add(r,f.read(urls[r['img_filename']]),'final')):final.append(z)
            if len(final)==48:break
        assert len(final)==48
    save('final',final)
    (E/'splits.json').write_text(json.dumps(manifests,indent=2))
if __name__=='__main__':build()
