from pathlib import Path
s=Path('routebuild.py').read_text()
s=s.replace("Path('tap.h')","Path('gains/hook.h')")
s=s[:s.index("inject(p,'    const bool wfuse")]+'''inject(p,'        rd(l.hc_mix);','        gains::step(c,li,m.b_inj,0,T);')
inject(p,'        rd(l.hc_ffn);','        gains::step(c,li,m.b_inj2,1,T);')
p.write_text(p.read_text().replace("return qwen4exp_fp8::pass_key(c, batch, used_max_h);","return 0;"))
'''+s[s.index('subprocess.run('):]
exec(s)
