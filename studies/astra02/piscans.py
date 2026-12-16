from heads import *
screen('pi','base')
scan('pi','base',[3,39])
for i in range(8):trial('pizero'+str(i),changes={'39.expert'+str(i):bytes(4096)})
for j in [0,3,6,9,12,15,21]:
 for k in [1,2]:trial(f'p{j}_{k}',j+k,j)
