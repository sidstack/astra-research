namespace astra {
static thread_local int rows,decode;
static thread_local std::string dir;
// Cold single sequence, non-speculative. Record only the input to the next decision.
static void start(RadCtx*c,const RadBatch* b,int t){
 rows=0;
 if(b->phase==RAD_PHASE_PREFILL){decode=0; return;}
 if(b->phase!=RAD_PHASE_DECODE||t!=1||b->n_out!=1)return;
 ++decode;
 FILE* f=fopen("/tmp/astra02/arm","r"); if(!f)return;
 char name[81]={};
 int pos=-1; int ok=fscanf(f,"%80[a-zA-Z0-9_-] %d",name,&pos); fclose(f);
 if(ok!=2 || decode!=pos)return;
 dir=std::string("/tmp/astra02/")+name+"/";
 if(t>8192||b->n_out!=1)return;
 std::vector<int32_t> tokens(t);
 auto stream=rad_stream(c);
 int32_t out=-1;
 if(rad_memcpy_async(tokens.data(),b->token_ids,t*4,stream)<0||
    rad_memcpy_async(&out,b->out_ids,4,stream)<0||
    rad_stream_sync(stream)<0||out!=t-1)abort();
 FILE*fp=fopen((dir+"tokens").c_str(),"wbx");
 if(!fp||fwrite(tokens.data(),4,t,fp)!=(size_t)t||fclose(fp))abort();
 rows=t;
}
static void slots(RadCtx*c,int layer,rad_buf index,rad_buf down,int n,int k,int d,bool inv);
static void tap(RadCtx*c,int layer,const char*site,rad_buf b,long width,long row=-1,long count=1){
 if(!rows||!b)return;
 if(row<0)row=rows-1;
 auto p=(char*)rad_buf_ptr(c,b)+row*width;
 std::vector<char> v(width*count);
 auto path=dir+std::to_string(layer)+"."+site;
 auto stream=rad_stream(c);
 if(rad_memcpy_async(v.data(),p,v.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 FILE*f=fopen(path.c_str(),"wbx");
 if(!f||fwrite(v.data(),1,v.size(),f)!=v.size()||fclose(f))abort();
 f=fopen((path+".in").c_str(),"rb");
 if(f){
  if(fread(v.data(),1,v.size(),f)!=v.size()||fgetc(f)!=EOF||fclose(f))abort();
  if(rad_memcpy_async(p,v.data(),v.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 }
}

static void slots(RadCtx*c,int layer,rad_buf index,rad_buf down,int n,int k,int d,bool inv){
 std::vector<int32_t> ix(n*k);
 auto stream=rad_stream(c);
 if(rad_memcpy_async(ix.data(),rad_buf_ptr(c,index),n*k*4,stream)<0||rad_stream_sync(stream)<0)abort();
 for(int j=0;j<k;j++){
  int slot=(n-1)*k+j;
  int y=inv?ix[slot]:std::find(ix.begin(),ix.end(),slot)-ix.begin();
  if(y<0||y>=n*k)abort();
  tap(c,layer,("expert"+std::to_string(j)).c_str(),down,2*d,y);
 }
}
}
