/* Diagnostic Radiance ABI plugins, for the scratch copy only.
   The stock library supplies every method other than those explicitly implemented. */
#include <rad_abi_layout.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
RAD_PLUGIN_ABI_LAYOUT_EXPORT
uint32_t rad_plugin_abi_version(void){return RAD_ABI_VERSION;}
static void *stock(const char *key){
    void *h=dlopen(STOCK,RTLD_NOW|RTLD_LOCAL);
    void *f=h?dlsym(h,key):NULL;
    if(!f){fprintf(stderr,"study: missing %s from %s\n",key,STOCK);abort();}
    return f;
}
#ifdef ARCH
extern void capture_step(RadCtx*, const RadBatch*,void(*)(RadCtx*,const RadBatch*));
void rad_arch_step(RadCtx *c,const RadBatch *b){
    static void (*step)(RadCtx*,const RadBatch*);
    if(!step)step=stock("rad_arch_step");
    capture_step(c,b,step);
}
/* Unrecorded passes keep sampling and intervention local to this pass. */
uint64_t rad_arch_pass_key(RadCtx *c,const RadBatch *b,const int32_t *kv){return 0;}
#else
extern int observe(const char*,RadLaunchFn,const RadArgs*,RadStream);
static RadLaunchFn native[640];
static RadKernelInfo info[640];
#define ENTRY(i) static int invoke_##i(const RadArgs*a,RadStream s){return observe(info[i].op,native[i],a,s);}
#include "indices.h"
#undef ENTRY
#define ENTRY(i) invoke_##i,
static RadLaunchFn fn[]={
#include "indices.h"
};
const RadKernelInfo* rad_kernel_at(int i){
    static const RadKernelInfo* (*get)(int);
    if(!get)get=stock("rad_kernel_at");
    const RadKernelInfo* k=get(i);
    if(i<0||i>=640||!k||!k->op||k->domain!=RAD_DOMAIN_DEVICE||!k->launch)return k;
    if(strncmp(k->op,"gdn_",4)&&strcmp(k->op,"gemm_nt_q")&&strcmp(k->op,"rmsnorm")&&strcmp(k->op,"qk_norm_rope_gate")&&strcmp(k->op,"attn_paged")&&strcmp(k->op,"attn_paged_gate_had_quant")&&strcmp(k->op,"kv_store")&&strcmp(k->op,"layernorm")&&strcmp(k->op,"hc_read")&&strcmp(k->op,"hc_write_read")&&
       strcmp(k->op,"hc_enter")&&strcmp(k->op,"hc_write"))return k;
    if(!native[i]){
        info[i]=*k;native[i]=k->launch;info[i].launch=fn[i];
        fprintf(stderr,"study: %s %d %s %s\n",STOCK,i,k->name,k->op);
    }
    return &info[i];
}
int rad_kernel_concurrent(int i){return 0;}
int rad_kernel_chain(int i){return 0;}
#endif
