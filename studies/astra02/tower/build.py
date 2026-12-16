from pathlib import Path
s=Path('axis/build.py').read_text()
s=s[:s.index('exec(s)')+7]
exec(s)
s=s.replace("Path('tap.h').read_text()","Path('tower/tower.h').read_text()")
s=s[:s.index("inject(p,'    const bool wfuse")]+'''q=out/'arch/rad_block_vit.h'
inject(q,'    RAD_ISSUE_N(c, op_patch, Pn, pix, RAD_W(w_patch), RAD_W(b_patch), RAD_NONE, brows(b_x, Pn));','    tower::step(c,batch,b_x,Pn,width,-1);')
inject(q,'    RAD_ISSUE_N(c, op_pos, Pn, brows(b_x, Pn), RAD_W(w_pos), crd);','    tower::step(c,batch,b_x,Pn,width,0);')
inject(q,'                    brows(b_x, Pn), brows(b_x, Pn));\\n        for (int t = 0; t < n_ds; ++t) {','            if(false){}')
q.write_text(q.read_text().replace('        for (int t = 0; t < n_ds; ++t) {\\n            if(false){}','        if((li+1)%9==0)tower::step(c,batch,b_x,Pn,width,li+1);\\n        for (int t = 0; t < n_ds; ++t) {'))
p.write_text(p.read_text().replace("return qwen4exp_fp8::pass_key(c, batch, used_max_h);","return 0;"))
'''+s[s.index('subprocess.run('):]
exec(s)
