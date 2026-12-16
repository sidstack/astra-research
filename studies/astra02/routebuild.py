import shutil,subprocess
from pathlib import Path
src=Path('/home/siddu/astra02/radiance')
out=Path('/home/siddu/astra02/tools')
shutil.copytree(src/'arch/common',out/'arch',dirs_exist_ok=True)
def inject(p,marker,code):
 s=p.read_text()
 assert s.count(marker)==1,marker
 p.write_text(s.replace(marker,marker+'\n'+code))
p=out/'q.cpp'
shutil.copy(src/'arch/qwen4exp_fp8/qwen4exp_fp8.cpp',p)
inject(p,'#include <arch/rad_arch.h>',Path('tap.h').read_text())
inject(p,'    const bool wfuse = !m.calib.on && !m.moecfg.calib && !dbg_resid_on();','''
    if(astra::rows){

      astra::tap(c,-1,"wide",m.b_h,2*g.n_embd*m.hccfg.hc,T/2);
    }'''.replace('astra::tap(c,-1,"tokens",batch->token_ids,4,0,T);',''))
inject(p,"    m.mrows.step(c, batch, m.a_x.x, T);\n    /* Unconditional, unlike qwen35_fp8's: the first block has no norm to fold it into, only a\n     * gated-residual read. */","    astra::start(c,batch,T); if(astra::rows)astra::tap(c,-1,\"visual\",m.a_x.x,2*g.n_embd,T/2);")
inject(p,'        rd(l.hc_mix);','astra::tap(c,li,"read",m.a_x.x,2*g.n_embd);')
inject(p,'        else        l.gdn.step(c, batch);','astra::tap(c,li,"mix",m.a_x.x,2*g.n_embd);')
inject(p,'        l.mlp.step(c, batch);','astra::tap(c,li,"ffn",m.a_x.x,2*g.n_embd);')
inject(p,'                    brows(m.b_logits, batch->n_out));','astra::tap(c,40,"logits",m.b_logits,4*g.n_vocab,batch->n_out-1); astra::rows=0;')
inject(out/'arch/rad_block_attn_gated_q.h','    if (side && !gated && !dense_gated) side->at(2);','''
 if(astra::rows && T==astra::rows){
  astra::tap(c,layer,"codes",w.attn.cq(),g.q_dim());
  astra::tap(c,layer,"scales",w.attn.cs(),4*g.q_dim()/w.attn.cg());
 }''')
inject(out/'arch/rad_block_moe_q.h','    /* The rotated quantisation of the input, when the experts are rotated and the caller did not\n     * write it. Unrotated, the GEMM reads `h`\'s pair. */','''
 if(astra::rows==r0+rows){
  astra::tap(c_,layer,"router",w.logits,2*ne_all);
  astra::tap(c_,layer,"ids",w.ids,4*k);
  astra::tap(c_,layer,"weights",w.ew,2*k);
 }''')
p=out/'arch/rad_block_moe_q.h'
s=p.read_text()
i=s.index("    /* topk + scatter fused, or the pair.")
s=s[:i]+"""
 if(astra::rows==r0+rows && !rfused && !sfused && !c.ext_router)
  astra::tap(c_,layer,"prescores",w.logits,2*ne_all);
"""+s[i:]
i=s.index('    /* The gather last,')
p.write_text(s[:i]+'''
 if(astra::rows==r0+rows && (op_combine || !gather_taken(g,T,gather_out_rows,gather_out_rows6))){
  astra::tap(c_,layer,"shared",w.sout,2*g.n_embd);
  astra::tap(c_,layer,"gate",w.sgate,2);
  astra::slots(c_,layer,gather_inv?w.inv:w.sorted,w.edn,rows,k,g.n_embd,gather_inv);
 }
'''+s[i:])
subprocess.run(['./ziglang/zig','c++','-std=c++20','-O2','-target','x86_64-linux-gnu.2.31','-shared','-fPIC','-I.',f'-I{src}/abi','q.cpp','-o','qwen4exp_fp8.so'],cwd=out,check=True)
