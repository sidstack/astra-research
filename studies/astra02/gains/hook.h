namespace gains {
static void step(RadCtx*c,int li,rad_buf which,int site,int t){
 if(li!=39)return;
 FILE*f=fopen("/tmp/gains/arm","r");if(!f)return;
 int at,k,m;
 int ok=fscanf(f,"%d %d %d",&at,&k,&m);fclose(f);
 if(ok!=3||k<0||k>3||m<0||m>2)abort();
 if(at!=site)return;
 void*ptr=rad_buf_ptr(c,which);
 auto stream=rad_stream(c);
 std::vector<unsigned short>x(4*t);
 if(rad_memcpy_async(x.data(),ptr,8*t,stream)<0||rad_stream_sync(stream)<0)abort();
 f=fopen("/tmp/gains/receipt","ab");if(!f)abort();
 if(fwrite(x.data(),8,t,f)!=(size_t)t||fclose(f))abort();
 if(m<2)for(int j=0;j<t;j++)x[j*4+k]=m?0x3f80:0;
 if(rad_memcpy_async(ptr,x.data(),8*t,stream)<0||rad_stream_sync(stream)<0)abort();
}
}
