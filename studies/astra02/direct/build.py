from pathlib import Path
s=Path('routebuild.py').read_text()
s=s.replace("Path('tap.h')","Path('direct/step.h')")
s=s[:s.index("inject(p,'    const bool wfuse")]+'''q=out/'arch/rad_block_moe_q.h'
a=q.read_text()
i=a.index('    /* The gather last,')
q.write_text(a[:i]+"    direct::step(c_,layer,w.sout,r0,rows,g.n_embd);\\n"+a[i:])
p.write_text(p.read_text().replace("return qwen4exp_fp8::pass_key(c, batch, used_max_h);","return 0;"))
'''+s[s.index('subprocess.run('):]
exec(s)
