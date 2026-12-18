constexpr int L=64;
struct Largest{
    float a[L]={};
    void add(float x){
        if(x<=a[0])return;
        int i=0;
        while(2*i+1<L){
            int c=2*i+1;
            if(c+1<L && a[c+1]<a[c])c++;
            if(a[c]>=x)break;
            a[i]=a[c];i=c;
        }
        a[i]=x;
    }
    void write(double* d,int offset){
        std::sort(a,a+L,std::greater<float>());
        double sum=0;
        int j=0;
        for(int i=0;i<L;i++){
            sum+=a[i];
            if(i+1==(4<<j)){d[j*2+offset]=sum;j++;}
        }
    }
};
extern "C" void bounds(const float *r,int v,int d,int start,int count,double *out){
    constexpr int M=1024,N=16384;
    auto base=std::chrono::steady_clock::now();
    vector<float> dots((size_t)M*N);
    vector<Largest> hi(M),lo(M);
    for(int row=start;row<start+count;row+=M){
        int nr=min(M,start+count-row);
        std::fill(hi.begin(),hi.end(),Largest{});
        std::fill(lo.begin(),lo.end(),Largest{});
        for(int col=0;col<v;col+=N){
            int nc=min(v-col,N);
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nr,nc,d,1.f,r+size_t(row)*d,d,r+size_t(col)*d,d,0.f,dots.data(),nc);
            jobs(32,[&](int part){
                for(int i=part*nr/32;i<(part+1)*nr/32;i++){
                    float *p=dots.data()+(size_t)i*nc;
                    if(col<=row+i&&row+i<col+nc)p[row+i-col]=0;
                    Largest& u=hi[i];Largest& l=lo[i];
                    for(int j=0;j<nc;j+=16){
                        float32x4_t a=vld1q_f32(p+j),b=vld1q_f32(p+j+4),c=vld1q_f32(p+j+8),d0=vld1q_f32(p+j+12);
                        float maxv=vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d0)));
                        float minv=vminvq_f32(vminq_f32(vminq_f32(a,b),vminq_f32(c,d0)));
                        if(maxv>u.a[0])for(int k=0;k<16;k++)u.add(p[j+k]);
                        if(minv<-l.a[0])for(int k=0;k<16;k++)l.add(-p[j+k]);
                    }
                }
            });
        }
        for(int i=0;i<nr;i++){
            double *p=out+size_t(row+i-start)*11;
            hi[i].write(p,0);lo[i].write(p,1);
            double sum=0;
            for(int j=0;j<d;j++){double x=r[(size_t)(row+i)*d+j];sum+=x*x;}
            p[10]=sum;
        }
        if((row-start)%(M*16)==0 || row+nr==start+count)
            fprintf(stderr,"%d/%d %.3f s\n",row+nr-start,count,std::chrono::duration<double>(std::chrono::steady_clock::now()-base).count());
    }
}
