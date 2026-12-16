from pathlib import Path
s=Path('routebuild.py').read_text()
hdr=Path('tap.h').read_text()
hdr=hdr.replace('static thread_local int rows;', 'static thread_local int rows,decode;')
hdr=hdr.replace('// Single request, cold prefill. Never read generated positions.', '// Cold single sequence, non-speculative. Record only the input to the next decision.')
hdr=hdr.replace(' if(b->phase!=RAD_PHASE_PREFILL || !b->n_out || t<2)return;', ''' if(b->phase==RAD_PHASE_PREFILL){decode=0; return;}
 if(b->phase!=RAD_PHASE_DECODE||t!=1||b->n_out!=1)return;
 ++decode;''')
hdr=hdr.replace('int ok=fscanf(f,"%80[a-zA-Z0-9_-]",name);','int pos=-1; int ok=fscanf(f,"%80[a-zA-Z0-9_-] %d",name,&pos);').replace('if(ok!=1)return;','if(ok!=2 || decode!=pos)return;')
Path('digits/digit.h').write_text(hdr)
s=s.replace("Path('tap.h')","Path('digits/digit.h')")
s=s.replace('shutil.copy(src/\'arch/qwen4exp_fp8/qwen4exp_fp8.cpp\',p)',"""shutil.copy(src/'arch/qwen4exp_fp8/qwen4exp_fp8.cpp',p)
p.write_text(p.read_text().replace('return qwen4exp_fp8::pass_key(c, batch, used_max_h);','return 0;'))""")
exec(s)
