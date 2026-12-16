from pathlib import Path
import math,struct,random
def read(t):
 b=Path('traces/astra02',t,'39.shared').read_bytes()
 return [struct.unpack('<f',b'\0\0'+b[i:i+2])[0] for i in range(0,len(b),2)]
d=[x-y for x,y in zip(read('pi'),read('base'))]
n=math.sqrt(sum(x*x for x in d))
u=[x/n for x in d]
v=u.copy()
random.Random(74791).shuffle(v)
Path('direct/direction').write_bytes(struct.pack('<4096f',*u,*v))
