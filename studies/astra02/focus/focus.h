namespace focus {
static thread_local int position=-1,rows=0,which,head,mult;
static thread_local std::string path;
static void dump(RadCtx*c,void*ptr,size_t n,std::string name){
 std::vector<char> v(n);
 auto stream=rad_stream(c);
 if(rad_memcpy_async(v.data(),ptr,n,stream)<0||rad_stream_sync(stream)<0)abort();
 FILE*f=fopen((path+name).c_str(),"wbx");
 if(!f||fwrite(v.data(),1,n,f)!=n||fclose(f))abort();
}
static void start(RadCtx*c,const RadBatch*b,int T){
 rows=0;
 if(b->n_seq!=1||(b->phase!=RAD_PHASE_PREFILL&&b->phase!=RAD_PHASE_DECODE))return;
 FILE*f=fopen("/tmp/focus/arm","r");if(!f)return;
 char d[80]={};
 int ok=fscanf(f,"%79[a-z0-9_] %d %d %d",d,&which,&head,&mult);fclose(f);
 if(ok!=4||head<0||head>=16)abort();
 auto stream=rad_stream(c);
 if(rad_memcpy_async(&position,b->positions,4,stream)<0||rad_stream_sync(stream)<0||position<0)abort();
 path=std::string("/tmp/focus/")+d+"/"+std::to_string(position)+".";
 rows=T;
 dump(c,(void*)b->token_ids,4*T,"ids");
}
static void qk(RadCtx*c,int l,rad_buf q,rad_buf k,int t,int nq,int nk,int dim){
 if(!rows||which!=-1)return;
 if(t!=rows||nq!=16||dim!=256||nk<1||16%nk)abort();
 dump(c,(char*)rad_buf_ptr(c,q)+8192*(t-1),8192,std::to_string(l)+".q");
 if(t>1)dump(c,rad_buf_ptr(c,k),2L*t*nk*dim,std::to_string(l)+".k");
}
static void scale(RadCtx*c,int l,rad_buf scales,int t,int group){
 if(!rows||which!=l)return;
 if(t!=rows||group<1||256%group)abort();
 auto stream=rad_stream(c);
 std::vector<float> v(t*4096/group);
 void*ptr=rad_buf_ptr(c,scales);
 if(rad_memcpy_async(v.data(),ptr,4*v.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 float factor=mult/2.f;
 double sum=0;
 for(int i=0;i<t;i++)for(int j=0;j<256/group;j++){
    float&x=v[(4096*i+head*256)/group+j];
    sum+=x*x;x*=factor;
 }
 if(!(sum>0&&sum<1e15))abort();
 if(rad_memcpy_async(ptr,v.data(),4*v.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 FILE*f=fopen((path+"receipt").c_str(),"wbx");if(!f)abort();
 fprintf(f,"%d %d %d %d %d %.12g",l,head,mult,group,t,sum);fclose(f);
}
}
