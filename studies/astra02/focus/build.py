from pathlib import Path
s=Path('axis/build.py').read_text()
exec(s[:s.index('exec(s)')+7])
s=s.replace("Path('tap.h').read_text()","Path('focus/focus.h').read_text()")
s=s[:s.index("inject(p,'    const bool wfuse")]+'''inject(p,"    const bool wfuse = !m.calib.on && !m.moecfg.calib && !dbg_resid_on();","    focus::start(c,batch,T);")
q=out/'arch/rad_block_attn_gated_q.h'
inject(q,'    if (!fused_kv && !folded_stream) store_cache(c, kvb, slot, T);','    focus::qk(c,layer,w.q,w.k,T,g.n_head,g.n_head_kv,g.head_dim);')
inject(q,'    if (side && !gated && !dense_gated) side->at(2);','    focus::scale(c,layer,w.attn.cs(),T,w.attn.cg());')
p.write_text(p.read_text().replace("return qwen4exp_fp8::pass_key(c, batch, used_max_h);","return 0;"))
'''+s[s.index('subprocess.run('):]
exec(s)
