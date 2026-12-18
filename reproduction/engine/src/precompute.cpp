// Offline preprocessing. Only the codes, query transform and per-row constants are retained.
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
using namespace std;
template<class F> static void jobs(int n,F fn){
    dispatch_apply_f(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&fn,
        [](void*ctx,size_t i){(*static_cast<F*>(ctx))(int(i));});
}
#include "gram.inc"
template<int D> static void prepare_rows(const uint16_t*w,int type,int n,const double*mu,const double*A,
            uint8_t*codes,double*meta,float*residual){
    constexpr int BLOCK=4096;
    vector<double> a(BLOCK*D),b(BLOCK*D);
    for(int base=0;base<n;base+=BLOCK){
        int rows=min(n-base,BLOCK);
        jobs(32,[&](int part){
            for(int i=part*rows/32;i<(part+1)*rows/32;i++){
                double n2=0;
                for(int j=0;j<D;j++){
                    size_t idx=(size_t)(base+i)*D+j;
                    float x;
                    if(type==8){
                        const int8_t*p=(const int8_t*)w+(idx/32)*34;
                        __fp16 scale;
                        memcpy(&scale,p,2);
                        x=float(scale)*p[2+idx%32];
                    }else{
                        uint32_t v=uint32_t(w[idx])<<16;
                        memcpy(&x,&v,4);
                    }
                    n2+=double(x)*x;a[i*D+j]=x-mu[j];
                }
                meta[(base+i)*4+3]=sqrt(n2);
            }
        });
        cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,rows,D,D,1.,a.data(),D,A,D,0.,b.data(),D);
        jobs(32,[&](int part){
            for(int i=part*rows/32;i<(part+1)*rows/32;i++){
                int id=i+base;
                const double*z=b.data()+i*D;
                double n2=0;
                for(int j=0;j<D;j++)n2+=z[j]*z[j];
                double s=n2>0?2.69*sqrt(n2/D)/7.5:1.,q[D];
                for(int it=0;it<4;it++){
                    double d=0,f=0;
                    for(int j=0;j<D;j++){
                        q[j]=clamp(floor(z[j]/s),-8.,7.)+.5;
                        d+=q[j]*q[j];f+=q[j]*z[j];
                    }
                    s=f>0?f/d:1.;
                }
                double sc=float(s),err=0,h2=0;
                uint8_t*p=codes+(size_t)id*D/2;
                for(int j=0;j<D;j+=32)for(int k=0;k<16;k++)
                    p[j/2+k]=int(q[j+k]+7.5)|(int(q[j+k+16]+7.5)<<4);
                for(int j=0;j<D;j++){
                    double h=q[j]*sc,r=z[j]-h;
                    if(residual)residual[(size_t)id*D+j]=float(r);
                    err+=r*r;h2+=h*h;
                }
                meta[id*4]=sc;meta[id*4+1]=sqrt(err);meta[id*4+2]=sqrt(h2);
            }
        });
    }
}
extern "C" void yds_encode(int d,const uint16_t*w,int type,int n,const double*mu,const double*A,
                        uint8_t *codes,double *meta,float *residual){
    if(d==640)prepare_rows<640>(w,type,n,mu,A,codes,meta,residual);
    else if(d==1024)prepare_rows<1024>(w,type,n,mu,A,codes,meta,residual);
}
