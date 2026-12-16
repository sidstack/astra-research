from pathlib import Path
import sys
src=Path('probe.py').read_text().split("if __name__")[0]
exec(src.replace('factor.json','repeat/experiments/astra02/run/counter.json').replace('astra02-factor/','repeat/astra02-scenes/'))
for j in range(0,36,3):
 for k in (1,2):
    for i,h in [(j,j+k),(j+k,j)]:trial('counter'+sys.argv[1]+'_'+str(i)+'_'+str(h),i,h,tap=False)
