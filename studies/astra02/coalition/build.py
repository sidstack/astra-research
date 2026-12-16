from pathlib import Path
s=Path('routebuild.py').read_text()
s=s[:s.index("inject(p,'    const bool wfuse")]+'''inject(p,'    const bool wfuse = !m.calib.on && !m.moecfg.calib && !dbg_resid_on();','    astra::start(c,batch,T);')
inject(p,'    else                 step_serial(c, batch, m, pcu);','    if(astra::rows)astra::tap(c,40,"streams",m.b_h,2*g.n_embd*m.hccfg.hc);')
inject(p,'                    brows(m.b_logits, batch->n_out));','    astra::tap(c,40,"logits",m.b_logits,4*g.n_vocab,batch->n_out-1); astra::rows=0;')
p.write_text(p.read_text().replace("return qwen4exp_fp8::pass_key(c, batch, used_max_h);","return 0;"))
'''+s[s.index('subprocess.run('):]
s=s.replace("Path('tap.h')","Path('digits/digit.h')")
exec(s)
