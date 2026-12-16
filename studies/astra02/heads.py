from patch import *
def scan(t,d,layers):
 for l in layers:
    for h in range(16):
        tag=f'{t}h{l}_{h}'
        if not (A/tag).exists():trial(tag,changes=patch(t,d,[l],head=h))
    for name in ['ffn','shared','gate','weights']:
        tag=f'{t}{name}{l}'
        if not (A/tag).exists():trial(tag,changes=patch(t,d,[l],site=name))
if __name__=='__main__':scan(sys.argv[1],sys.argv[2],map(int,sys.argv[3:]))
