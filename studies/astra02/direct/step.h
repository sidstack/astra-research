namespace direct {
static void step(RadCtx*c,int l,rad_buf handle,int r0,int n,int d){
 if(l!=39)return;
 FILE*f=fopen("/tmp/direct/arm","r");if(!f)return;
 int mode=-1;
 if(fscanf(f,"%d",&mode)!=1||mode<0||mode>2||d!=2048)abort();
 fclose(f);
 std::vector<float> u(2*d);
 f=fopen("/tmp/direct/direction","rb");
 if(!f||fread(u.data(),4,2*d,f)!=(size_t)(2*d)||fclose(f))abort();
 std::vector<unsigned short>x(n*d);
 void*ptr=(char*)rad_buf_ptr(c,handle)+r0*2*d;
 auto s=rad_stream(c);
 if(rad_memcpy_async(x.data(),ptr,n*d*2,s)<0||rad_stream_sync(s)<0)abort();
 double norm=0;
 for(int i=0;i<n;i++){
    double dot=0;
    for(int j=0;j<d;j++){
        unsigned a=(unsigned)x[i*d+j]<<16; float v;memcpy(&v,&a,4);
        dot+=double(v)*u[j];
    }
    norm+=dot*dot;
    if(mode)for(int j=0;j<d;j++){
        unsigned a=(unsigned)x[i*d+j]<<16; float v;memcpy(&v,&a,4);
        v=float(v-dot*u[(mode-1)*d+j]);memcpy(&a,&v,4);
        x[i*d+j]=(unsigned short)((a+0x7fff+((a>>16)&1))>>16);
    }
 }
 if(rad_memcpy_async(ptr,x.data(),n*d*2,s)<0||rad_stream_sync(s)<0)abort();
 f=fopen("/tmp/direct/receipt","a");if(!f)abort();
 fprintf(f,"%d %d %d %.12g\n",mode,r0,n,norm);fclose(f);
}
}
