/* Serial one-model, one-rank development passes. Never loaded during scoring. */
#include <rad_runtime.h>
#include <rad_device.h>
#include <rad_abi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#define CAP (192UL<<20)
#define DONOR (24UL<<20)
#define MAXREC 1024
typedef struct {int kind,layer,r,n,d,off,bytes,status;} Entry;
static _Thread_local struct {
    unsigned char *mem;
    size_t used;
    int mode,encoder,n,mm,nrec,vi,hi,att,kv,bad;
    int patch_layer,patch_row,patch_count,patched;
    char geometry[16384]; int gn;
    int n_qg; double wadd[10],eps[10]; long long rot[10];
    Entry e[MAXREC];
} t;
/* All GPU copies use the selected stream. Inside a launch there is no sync or allocation. */
static void take(int k,int l,int r,int n,int d,int w,const void*ptr,RadStream stream){
    if(!ptr||n<=0||d<=0||r<0||t.nrec>=MAXREC){t.bad++;return;}
    size_t bytes=(size_t)n*d*w;
    if(t.used+bytes>CAP){t.bad++;return;}
    int rc=rad_memcpy_async(t.mem+t.used,(const unsigned char*)ptr+(size_t)r*d*w,bytes,stream);
    t.e[t.nrec++]=(Entry){k,l,r,n,d,t.used,bytes,rc};
    if(rc<0)t.bad++;
    t.used+=bytes;
}
static int fits(const RadTensor *x,int r,int width){
    return x->dtype==RAD_BF16&&x->data&&rad_tensor_is_contiguous(x)&&rad_tensor_numel(x)==(int64_t)r*width;
}
static void substitute(void *x,int rows,int width,RadStream stream){
    int r=t.patch_row<0?rows+t.patch_row:t.patch_row;
    size_t bytes=(size_t)t.patch_count*width*2;
    if(!x||r<0||t.patch_count<=0||r>rows-t.patch_count||bytes>DONOR||t.patched){t.bad++;return;}
    int rc=rad_memcpy_async((unsigned char*)x+(size_t)r*width*2,t.mem+CAP,bytes,stream);
    if(rc<0)t.bad++;else t.patched=1;
}
/* Record shapes for a bounded development prefill. No string formatting on device. */
#define NOTE(...) do { if(t.gn>=0 && t.gn<(int)sizeof(t.geometry)-1){ \
    int written=snprintf(t.geometry+t.gn,sizeof(t.geometry)-t.gn,__VA_ARGS__); \
    if(written>0)t.gn+=written;} }while(0)
static void geometry(const char *op,const RadArgs *a,int h){
    NOTE("%d %s",h,op);
    for(int j=0;j<a->n_p;j++){
        const RadParam *p=a->p+j;
        if(p->kind==RAD_P_INT)NOTE(" %s=%lld",p->key,p->ival);
        if(p->kind==RAD_P_F64)NOTE(" %s=%.10g",p->key,p->dval);
        if(p->kind==RAD_P_STR&&p->sval)NOTE(" %s=%s",p->key,p->sval);
    }
    NOTE("\n");
    for(int j=0;j<a->n_t;j++){
        const RadTensor *x=a->t+j;
        if(!x->data){NOTE(" %d absent\n",j);continue;}
        NOTE(" %d dt=%d contiguous=%d",j,x->dtype,rad_tensor_is_contiguous(x));
        for(int k=0;k<x->rank;k++)NOTE(" %lld/%lld",(long long)x->shape[k],(long long)x->stride[k]);
        NOTE("\n");
    }
}
static void feature(int kind,int h,const RadTensor *x,int n,int minwidth,int maxwidth,int tail,RadStream s){
    if(!x->data||!rad_tensor_is_contiguous(x)||n<=0)return;
    int64_t count=rad_tensor_numel(x);
    if(count%n||count<minwidth*n||count>maxwidth*n)return;
    int w=x->dtype==RAD_F32?4:x->dtype==RAD_BF16||x->dtype==RAD_F16?2:x->dtype==RAD_I8?1:0;
    if(w)take(kind+(int)x->dtype*100,h,tail?n-1:0,tail?1:n,count/n,w,x->data,s);
}
int observe(const char *op,RadLaunchFn fn,const RadArgs *a,RadStream s){
    if(!t.mode)return fn(a,s);
    int vision=t.encoder&&!strcmp(op,"layernorm");
    int read=!t.encoder&&(!strcmp(op,"hc_read")||!strcmp(op,"hc_write_read"));
    int h=t.hi,v=t.vi;
    int audit=!t.encoder&&(t.mode==12||t.mode==13||t.mode==6||t.mode==14||t.mode==17||t.mode==18||t.mode==19);
    int detailed=!t.encoder && t.mode==14 && h>=73 && h<=77 && (h%2==1);
    int gate=(detailed||((t.mode==17||t.mode==18)&&!t.encoder&&h==t.patch_layer))&&(!strcmp(op,"gdn_gated_norm_had_quant_i8")||!strcmp(op,"gdn_gated_rmsnorm"));
    if(detailed&&h==73&&(!strncmp(op,"gdn_",4)||!strcmp(op,"gemm_nt_q")||!strcmp(op,"hc_write")))
        geometry(op,a,h);
    if(detailed&&!strcmp(op,"gdn_chunk_scan")&&a->n_t>=9){
        feature(50,h,a->t+0,t.n,2048,4096,1,s);
        feature(51,h,a->t+1,t.n,2048,4096,0,s);
        feature(52,h,a->t+2,t.n,4096,4096,0,s);
        feature(53,h,a->t+4,t.n,32,32,0,s);
        feature(54,h,a->t+5,t.n,32,32,0,s);
    }
    if(gate&&a->n_t>=4){
        const RadTensor *z=a->t+1;
        int tail=(z->data&&z->dtype==RAD_BF16&&z->rank==2&&z->shape[0]==t.n&&z->shape[1]==4096&&
                  z->stride[0]==12288&&z->stride[1]==1);
        void *row=tail?(void*)((unsigned char*)z->data+(size_t)(t.n-1)*12288*2):NULL;
        if(t.mode==17&&fits(a->t,t.n,4096))substitute(a->t[0].data,t.n,4096,s);
        if(t.mode==18&&tail)substitute(row,1,4096,s);
        feature(55,h,a->t,t.n,4096,4096,1,s);
        if(tail)take(356,h,0,1,4096,2,row,s);
        else feature(56,h,z,t.n,4096,4096,1,s);
        feature(57,h,a->t+2,1,128,4096,1,s);
    }
    if(audit&&!strcmp(op,"hc_write")&&a->n_t>=3&&fits(a->t,t.n,2048)){
        if(t.mode==13&&t.patch_layer==h)substitute(a->t[0].data,t.n,2048,s);
        take(26,h,t.n-1,1,2048,2,a->t[0].data,s);
        if(fits(a->t+1,t.n,4))take(27,h,t.n-1,1,4,2,a->t[1].data,s);
        if(a->t[1].dtype==RAD_F32 && rad_tensor_is_contiguous(a->t+1)&&rad_tensor_numel(a->t+1)==4*t.n)
            take(43,h,t.n-1,1,4,4,a->t[1].data,s);
    }
    int outproj=audit&&!strcmp(op,"gemm_nt_q")&&a->n_t>=5&&h>=45&&(h%2==1)&&
        fits(a->t+4,t.n,2048)&&rad_tensor_numel(a->t)==t.n*4096&&
        a->t[0].dtype==RAD_I8&&a->t[1].dtype==RAD_F32&&rad_tensor_numel(a->t+1)==t.n*32&&
        rad_tensor_is_contiguous(a->t)&&rad_tensor_is_contiguous(a->t+1);
    if(outproj){
        take(40,h,t.n-1,1,4096,1,a->t[0].data,s);
        take(41,h,t.n-1,1,32,4,a->t[1].data,s);
        if((t.mode==14||t.mode==19)&&(h==73||h==77)){
            take(60,h,0,t.n,4096,1,a->t[0].data,s);
            take(61,h,0,t.n,32,4,a->t[1].data,s);
        }
    }
    if(vision){
        t.vi++;
        if(!fits(a->t,t.n,1152))t.bad++;
        else{
            if(t.mode==5&&t.patch_layer==v)substitute(a->t[0].data,t.n,1152,s);
            if(t.mode==2&&(v==0||v==6||v==14||v==26||v==40||v==50||v==54))
                take(10,v,0,t.n,1152,2,a->t[0].data,s);
        }
    }
    if(read){
        t.hi++;
        if((audit||t.mode==9||t.mode==11)&&h>0&&!strcmp(op,"hc_write_read")){
            if(t.mode==13&&t.patch_layer==h&&fits(a->t+5,t.n,2048))substitute(a->t[5].data,t.n,2048,s);
            if(fits(a->t+5,t.n,2048))take(26,h,t.n-1,1,2048,2,a->t[5].data,s);
            if(a->n_t>=12&&fits(a->t+11,t.n,4))take(27,h,t.n-1,1,4,2,a->t[11].data,s);
        }
        if(t.mode==3&&fits(a->t,t.n,8192))take(23,h,t.n-1,1,8192,2,a->t[0].data,s);
        /* Only overwrite internal residual activations, never a weight. */
        if(t.mode==6&&t.patch_layer==h){
            if(fits(a->t,t.n,8192))substitute(a->t[0].data,t.n,8192,s);
            else t.bad++;
        }
    }
    int att=!t.encoder&&(!strcmp(op,"attn_paged")||!strcmp(op,"attn_paged_gate_had_quant"));
    int ki=t.kv,ai=t.att;
    long long width=0;
    int separate=!t.encoder&&t.mode==9&&!strcmp(op,"rmsnorm")&&
        rad_args_geti(a,"n",&width)&&width==256&&a->n_t>=3&&fits(a->t+2,t.n,4096);
    if(separate||(!t.encoder&&t.mode==9&&!strcmp(op,"qk_norm_rope_gate"))){
        int j=t.n_qg++;
        int strided=separate&&a->n_t>=3&&a->t[0].rank>=2&&a->t[0].dtype==RAD_BF16&&
              a->t[0].stride[a->t[0].rank-2]==512&&a->t[0].shape[a->t[0].rank-1]==256&&
              rad_tensor_numel(a->t)==4096*t.n&&fits(a->t+2,t.n,4096);
        if(j>=10||!(strided||fits(a->t,t.n,8192)))t.bad++;
        else{
            if(strided){
                for(int head=0;head<16;head++)
                    take(100+head,j,((t.n-1)*16+head)*2,1,256,2,a->t[0].data,s);
            }else take(34,j,t.n-1,1,8192,2,a->t[0].data,s);
            t.wadd[j]=t.eps[j]=-111.;t.rot[j]=separate?0:-1;
            for(int u=0;u<a->n_p;u++){
                const RadParam *p=a->p+u;
                if(!strcmp(p->key,"wadd")&&p->kind==RAD_P_F64)t.wadd[j]=p->dval;
                if(!strcmp(p->key,"eps")&&p->kind==RAD_P_F64)t.eps[j]=p->dval;
                if(!strcmp(p->key,"rot")&&p->kind==RAD_P_INT)t.rot[j]=p->ival;
            }
        }
    }
    if(!t.encoder&&!strcmp(op,"kv_store")&&(t.mode==7||t.mode==16)){
        if(a->n_t>=2&&fits(a->t,t.n,512)&&fits(a->t+1,t.n,512)){
            if(t.mode==16&&ki==t.patch_layer)substitute(a->t[0].data,t.n,512,s);
            if(t.mode==7||ki==t.patch_layer)take(30,ki,0,t.n,512,2,a->t[0].data,s);
            if(t.mode==7||ki==t.patch_layer)take(31,ki,0,t.n,512,2,a->t[1].data,s);
            t.kv++;
        }
    }
    if(att&&(t.mode==7||t.mode==8||t.mode==9||t.mode==10||t.mode==11||t.mode==16)){
        if(!fits(a->t,t.n,4096))t.bad++;
        else{
            if(t.mode==8&&t.patch_layer==ai)substitute(a->t[0].data,t.n,4096,s);
            take(32,ai,t.n-1,1,4096,2,a->t[0].data,s);
        }
        t.att++;
    }
    int result=fn(a,s);
    if(gate&&a->n_t>=4){
        feature(58,h,a->t+3,t.n,4096,4096,1,s);
        if(a->n_t>=5)feature(59,h,a->t+4,t.n,32,32,1,s);
    }
    if(outproj)take(42,h,t.n-1,1,2048,2,a->t[4].data,s);
    if(separate&&fits(a->t+2,t.n,4096))take(35,t.n_qg-1,t.n-1,1,4096,2,a->t[2].data,s);
    if(att&&(t.mode==7||t.mode==9||t.mode==11||t.mode==16)&&a->n_t>=8&&fits(a->t+7,t.n,4096)){
        take(33,ai,t.n-1,1,4096,2,a->t[7].data,s);
    }
    
    if(att&&t.mode==10&&t.patch_layer==ai){
        if(strcmp(op,"attn_paged")||a->n_t<8||!fits(a->t+7,t.n,4096))t.bad++;
        else{
            substitute(a->t[7].data,t.n,4096,s);
            take(33,ai,t.n-1,1,4096,2,a->t[7].data,s);
        }
    }
    if(read&&a->n_t>=6){
        if(fits(a->t+5,t.n,2048)){
            take(21,h,t.n-1,1,2048,2,a->t[5].data,s);
            if(t.mode==2&&(h==0||h==8||h==24||h==40||h==56||h==72||h==79))
                take(22,h,0,t.n,2048,2,a->t[5].data,s);
        }else t.bad++;
        if(fits(a->t,t.n,8192)){
            if(audit||t.mode==9||t.mode==11)take(25,h,t.n-1,1,8192,2,a->t[0].data,s);
            if(t.mode==2&&h==t.patch_layer)take(24,h,0,t.n,8192,2,a->t[0].data,s);
        }else t.bad++;
    }
    return result;
}
static int donor(int d){
    if(t.patch_count<=0||t.patch_count>4096)return 0;
    size_t n=(size_t)t.patch_count*d*2;
    if(n>DONOR)return 0;
    FILE *p=fopen("/tmp/donor","rb");if(!p)return 0;
    int ok=fread(t.mem+CAP,1,n,p)==n&&fgetc(p)==EOF;fclose(p);return ok;
}
void capture_step(RadCtx*c,const RadBatch*b,void(*fn)(RadCtx*,const RadBatch*)){
    if(b->draft_pass||(!b->enc&&(b->n_tok<12||b->n_seq!=1))||b->n_tok>2048||b->enc_n_patch>4096){fn(c,b);return;}
    FILE *settings=fopen("/tmp/tap","r");
    int mode=0,l=0,r=0,n=0;
    if(settings){if(fscanf(settings,"%d %d %d %d",&mode,&l,&r,&n)!=4)mode=0;fclose(settings);}
    if(!mode){fn(c,b);return;}
    if(!t.mem)t.mem=rad_dev_alloc(CAP+DONOR,RAD_MEM_HOST_PINNED);
    if(!t.mem){fprintf(stderr,"study: no staging\n");fn(c,b);return;}
    t.mode=mode;t.encoder=!!b->enc;t.n=b->enc?b->enc_n_patch:b->n_tok;t.mm=b->n_mm_rows;
    t.gn=0;t.geometry[0]=0;
    t.n_qg=t.nrec=t.used=t.bad=t.vi=t.hi=t.att=t.kv=t.patched=0;
    t.patch_layer=l;t.patch_row=r;t.patch_count=n;
    RadStream s=rad_stream(c);
    if((mode==4&&!b->enc)||(mode==5&&b->enc)||((mode==6||mode==8||mode==10||mode==13||mode==16||mode==17||mode==18)&&!b->enc)){
        if(!donor(mode==16?512:(mode==4||mode==13)?2048:mode==5?1152:(mode==8||mode==10||mode==17||mode==18)?4096:8192)){t.bad++;t.mode=1;}
    }
    if(b->enc){take(1,-1,0,4,t.n,4,b->enc_coord,s);
        if(mode==2)take(9,-1,0,t.n,1536,2,b->enc_pixels,s);
    }
    else{
        take(2,-1,0,1,t.n,4,b->token_ids,s);
        take(3,-1,0,1,t.n,4,b->positions,s);
        if(b->rope_pos)take(4,-1,0,3,t.n,4,b->rope_pos,s);
        if(t.mm){
            take(5,-1,0,1,t.mm,4,b->mm_rows,s);
            if(t.mode==4)substitute((void*)b->mm_embd,t.mm,2048,s);
            if((mode!=3&&mode<=4)||mode==9)take(6,-1,0,t.mm,2048,2,b->mm_embd,s);
        }
    }
    fn(c,b);
    if(rad_stream_sync(s)<0)t.bad++;
    if(mode==14&&!b->enc){
        FILE *f=fopen("/tmp/gdn-geometry","w");
        if(f){fputs(t.geometry,f);fclose(f);}
    }
    if(mode==9&&!b->enc){
        FILE *f=fopen("/tmp/geometry","w");
        if(f){
            for(int i=0;i<t.n_qg&&i<10;i++)fprintf(f,"%d %.17g %.17g %lld\n",i,t.wadd[i],t.eps[i],t.rot[i]);
            fclose(f);
        }else t.bad++;
    }
    t.mode=0;
    FILE *out=fopen(b->enc?"/tmp/v.trace":"/tmp/d.trace","wb");
    if(!out)return;
    int head[]={48,mode,t.n,t.mm,t.vi,t.hi,t.bad,t.patched,t.nrec,t.used};
    fwrite(head,sizeof(head),1,out);fwrite(t.e,sizeof(Entry),t.nrec,out);fwrite(t.mem,1,t.used,out);fclose(out);
}
