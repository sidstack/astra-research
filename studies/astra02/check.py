from patch import *
def check(tag,stock):
 ref=Path(stock)
 d=A/tag
 print('files',len(list(d.iterdir())))
 z=[p for p in ref.glob('*.bin') if 'logits' in p.name]
 print([p.name for p in z[:4]])
 for p in z:
    if p.read_bytes()==read(tag,'40.logits'):
        print('identical',p)
        break
 else:raise AssertionError('stock logits')
 for l in range(40):
    ids=struct.unpack('<8i',read(tag,f'{l}.ids'))
    w=bf(read(tag,f'{l}.weights'))
    scores=bf(read(tag,f'{l}.router'))
    assert len(set(ids))==8 and min(ids)>=0 and max(ids)<256
    assert abs(sum(w)-1)<.03,(l,w)
    if not all(scores[i]>=sorted(scores)[-8] for i in ids):print('router mismatch',l)
 print('heads',len(read(tag,'3.codes'))//256)
if __name__=='__main__':check(*sys.argv[1:])
