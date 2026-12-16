"""Scratch editor helper. Only activation outputs, single controller and request in flight."""
import os,struct,sys,json,shutil
from pathlib import Path
assert os.getcwd()=='/tmp'
d=Path('d.trace');v=Path('v.trace');tap=Path('tap');donor=Path('donor')
inp=sys.stdin.buffer;out=sys.stdout.buffer
try:
 for line in inp:
    cmd=json.loads(line)
    if cmd[0]=='begin':
        _,settings,length=cmd
        assert 0<=length<=24*1024*1024
        for p in [d,v,donor,tap]:p.unlink(missing_ok=True)
        if length:
            data=inp.read(length);assert len(data)==length
            donor.write_bytes(data)
        assert len(settings)==4 and all(type(x)==int for x in settings)
        tap.write_text(' '.join(map(str,settings)))
        print('OK',flush=True)
    elif cmd[0]=='result':
        tap.unlink(missing_ok=True)
        for p in [d,v]:
            if not p.exists():print('0',flush=True);continue
            n=p.stat().st_size
            assert n<220*1024*1024
            print(n,flush=True)
            with p.open('rb') as f:shutil.copyfileobj(f,out)
            out.flush()
    else:raise RuntimeError
finally:tap.unlink(missing_ok=True)
