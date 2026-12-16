from patch import *
t,d=sys.argv[1:]
assert read(t+'route','40.logits')==read(t,'40.logits')
for l in [3,19,35,39]:
 assert read(t+'route',f'{l}.prescores')==read(t,f'{l}.router')
 for donor in [t,d,d+'cf']:
    tag=f'{t}route{l}{donor}'
    trial(tag,changes={f'{l}.prescores':read(donor,f'{l}.router')})
    assert read(tag,f'{l}.ids')==read(donor,f'{l}.ids')
    assert read(tag,f'{l}.weights')==read(donor,f'{l}.weights')
