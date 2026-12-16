from pathlib import Path
s=Path('routebuild.py').read_text()
s=s.replace('astra::tap(c,-1,"wide",m.b_h,2*g.n_embd*m.hccfg.hc,T/2);','''astra::tap(c,-1,"wide",m.b_h,2*g.n_embd*m.hccfg.hc,T/2);
      if(T==647)astra::tap(c,-1,"image",m.b_h,2*g.n_embd*m.hccfg.hc,37,602);''')
s=s.replace('astra::tap(c,li,"mix",m.a_x.x,2*g.n_embd);','''astra::tap(c,li,"mix",m.a_x.x,2*g.n_embd); if(T==647 && (li==3 || li==19 || li==35))astra::tap(c,li,"region",m.a_x.x,2*g.n_embd,37,602);''')
exec(s)
