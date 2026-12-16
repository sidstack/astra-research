namespace tower {
static void step(RadCtx*c,const RadBatch*b,rad_buf handle,int n,int width,int layer){
 FILE*f=fopen("/tmp/tower/arm","r");if(!f)return;
 int at=0,dx=0,dy=0,w=0,h=0;
 int ok=fscanf(f,"%d %d %d %d %d",&at,&dx,&dy,&w,&h);fclose(f);
 if(ok!=5||layer!=at)return;
 if(w*h*4!=n||width!=1152||b->enc_n_seg!=1)abort();
 auto stream=rad_stream(c);
 std::vector<int>rc(2*n);
 int bytes=width*8;
 std::vector<char>x(w*h*bytes),y(w*h*bytes);
 void* ptr=rad_buf_ptr(c,handle);
 if(rad_memcpy_async(rc.data(),b->enc_coord,8*n,stream)<0||
    rad_memcpy_async(x.data(),ptr,x.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 for(int i=0;i<n;i++){
    if(rc[i]/2!=i/4/w || rc[n+i]/2!=(i/4)%w)abort();
 }
 for(int i=0;i<h;i++)for(int j=0;j<w;j++){
    int dst=((i+dy+h)%h)*w+(j+dx+w)%w;
    memcpy(y.data()+dst*bytes,x.data()+(i*w+j)*bytes,bytes);
 }
 if(rad_memcpy_async(ptr,y.data(),y.size(),stream)<0||rad_stream_sync(stream)<0)abort();
 f=fopen("/tmp/tower/receipt","wbx");if(!f)abort();
 fprintf(f,"%d %d %d %d %d",at,dx,dy,w,h);fclose(f);
}
}
