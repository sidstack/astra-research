from pathlib import Path
s=Path('digits/build.py').read_text().split('hdr=')[0]
exec(s)
s=s.replace("Path('tap.h')","Path('tap.h')")
s=s.replace("Path('tap.h').read_text()","Path('axis/axis.h').read_text()")
s=s[:s.index("inject(p,'    const bool wfuse")]+'''inject(p,"    m.mrows.step(c, batch, m.a_x.x, T);\\n    /* Unconditional, unlike qwen35_fp8's: the first block has no norm to fold it into, only a\\n     * gated-residual read. */","    axis::step(c,batch,m.a_x.x,T,g.n_embd);")
p.write_text(p.read_text().replace("return qwen4exp_fp8::pass_key(c, batch, used_max_h);","return 0;"))
'''+s[s.index('subprocess.run('):]
exec(s)
