namespace axis {
static void step(RadCtx*c,const RadBatch*b,rad_buf handle,int n,int width){
 if(b->phase!=RAD_PHASE_PREFILL || b->n_seq!=1 || !b->rope_pos || width!=2048)return;
 FILE*f=fopen("/tmp/axis/arm","r");if(!f)return;
 char name[64]={}; int mode=0;
 int ok=fscanf(f,"%63[a-z0-9_] %d",name,&mode);fclose(f);
 if(ok!=2)return;
 auto stream=rad_stream(c);
 int pos=-1;
 std::vector<int> ids(n),rope(3*n);
 if(rad_memcpy_async(&pos,b->positions,4,stream)<0 ||
    rad_memcpy_async(ids.data(),b->token_ids,4*n,stream)<0||
    rad_memcpy_async(rope.data(),b->rope_pos,12*n,stream)<0||
    rad_stream_sync(stream)<0 || pos<0)abort();
 std::string dir=std::string("/tmp/axis/")+name+"/";
 auto path=dir+std::to_string(pos);
 std::vector<char>x(n*4096);
 void* ptr=rad_buf_ptr(c,handle);
 if(!mode){
    if(rad_memcpy_async(x.data(),ptr,x.size(),stream)<0||rad_stream_sync(stream)<0)abort();
    f=fopen((path+".raw").c_str(),"wbx");if(!f)abort();
    if(fwrite(ids.data(),4,n,f)!=(size_t)n||fwrite(rope.data(),4,n*3,f)!=(size_t)n*3||fwrite(x.data(),1,x.size(),f)!=x.size()||fclose(f))abort();
 }else{
    f=fopen((dir+"replace").c_str(),"rb");if(!f)abort();
    if(fseek(f,(long)pos*4096,SEEK_SET)||fread(x.data(),1,x.size(),f)!=x.size()||fclose(f))abort();
    if(rad_memcpy_async(ptr,x.data(),x.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 }
 f=fopen((dir+"chunks").c_str(),"a");if(!f)abort();
 fprintf(f,"%d %d %d\n",pos,n,mode);fclose(f);
}
}
