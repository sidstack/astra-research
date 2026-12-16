"""Build the early prefix observation variant without changing the scored or original diagnostic programs."""
from pathlib import Path
import subprocess,os,hashlib
d=Path('work/build').resolve()
root=Path('experiments/native')
tmp=d/'prefix'
tmp.mkdir(exist_ok=True)
base=(root/'trace.c').read_text()
ad=(root/'adapter.c').read_text()
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
assert sha(base)=='f514e02ea5593f2688a059dfbd9418b3bd3b0f4f691feb252caaecab1c95684c'
assert sha(ad)=='77dfdc64326b868dc0afc7606b5e13f91324f3747acaba726b9f65fe74c6d6ef'
pre=r'''
    int prefix = t.mode==20 && !t.encoder && t.n>=96;
    int early = prefix && (h<=16 || (h%8)==0);
    int first_ffn = prefix && h==2;
    int sort = first_ffn&&(!strcmp(op,"moe_scatter")||!strcmp(op,"moe_scatter_inv"));
    int mix = first_ffn&&(!strcmp(op,"moe_gather")||!strcmp(op,"moe_gather_inv"));
    if(first_ffn)geometry(op,a,h);
    if(sort&&a->n_t>=4) {
        const RadTensor *id=a->t;
        int64_t n=rad_tensor_numel(id);
        if(id->data&&id->dtype==RAD_I32&&rad_tensor_is_contiguous(id)&&n%t.n==0&&n<=t.n*32)
            take(0,2,0,t.n,n/t.n,4,id->data,s);
    }
    if(mix&&a->n_t>=6) {
        const RadTensor *map=a->t+2;
        int64_t n=rad_tensor_numel(map);
        if(map->data&&map->dtype==RAD_I32&&rad_tensor_is_contiguous(map)&&n%t.n==0&&n<=t.n*32)
            take(0,5,0,t.n,n/t.n,4,map->data,s);
        feature(50,2,a->t+1,t.n,1,32,0,s);
        feature(51,2,a->t,t.n,2048,2048*16,0,s);
        feature(52,2,a->t+3,t.n,2048,2048,0,s);
        feature(53,2,a->t+4,t.n,1,1,0,s);
    }
    if(early&&h>0){
        if(!strcmp(op,"hc_write_read")&&a->n_t>=6&&fits(a->t+5,t.n,2048))
            take(66,h,0,96,2048,2,a->t[5].data,s);
        if(!strcmp(op,"hc_write")&&a->n_t>=3&&fits(a->t,t.n,2048))
            take(66,h,0,96,2048,2,a->t[0].data,s);
    }
'''
post=r'''
    if(early&&read&&a->n_t>=6&&fits(a->t+5,t.n,2048))
        take(65,h,0,96,2048,2,a->t[5].data,s);
    if(sort&&a->n_t>=4){
        for(int i=1;i<=2;i++){
            const RadTensor *z=a->t+i;
            int64_t n=rad_tensor_numel(z);
            if(z->data&&z->dtype==RAD_I32&&rad_tensor_is_contiguous(z)&&n>0&&n<=t.n*32)
                take(0,i+2,0,1,n,4,z->data,s);
        }
    }
    if(mix&&a->n_t>=6)feature(54,2,a->t+5,t.n,2048,2048,0,s);
'''
needle='    int result=fn(a,s);'
assert base.count(needle)==1
new=base.replace(needle,pre+needle+post)
new=new.replace('if(mode==14&&!b->enc){','if((mode==14||mode==20)&&!b->enc){')
ad=ad.replace('if(strncmp(k->op,"gdn_",4)', 'if(strncmp(k->op,"moe_",4)&&strncmp(k->op,"router_",7)&&strncmp(k->op,"gdn_",4)')
(tmp/'trace.c').write_text(new);(tmp/'adapter.c').write_text(ad)
recipe=(root/'build').read_text().replace('d=$PWD/work/build','d=$PWD/work/build/prefix').replace('$d/usr/','$d/../usr/').replace('experiments/native/','work/build/prefix/')
result=subprocess.run(['bash','-ec',recipe],capture_output=True,check=False,text=True)
print(result.stderr,end='');result.check_returncode()
(tmp/'plugin.log').write_text(result.stdout)
print(result.stdout,end='')
