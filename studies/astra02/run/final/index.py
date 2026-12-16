from pathlib import Path
import hashlib
roots=['axis','tower','focus','transfer','digits','streams','coalition','gains','direct','nulls','repeat','experiments','radiance','traces','run','astra02-factor','inputs','home','v2','spatial']
files=[p for r in roots for p in Path(r).rglob('*') if p.is_file() and not p.is_symlink()]+[p for p in Path('.').glob('*') if p.is_file()]
skip={'run/STATUS.md','run/final/evidence.sha256','run/final/manifest.log','run/final/checked.log','run/final/digest.txt','run/final/MANIFEST.md','REPORT.md'}
with open('run/final/evidence.sha256','x') as f:
 n=size=0
 for p in sorted(files):
    if str(p) in skip:continue
    with p.open('rb') as h:sha=hashlib.file_digest(h,'sha256').hexdigest()
    print(sha,'',p,file=f)
    n+=1
    size+=p.stat().st_size
 print(n,size)
