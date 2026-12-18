// Offline coordinate descent on the squared row radius. The runtime layout is unchanged.
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <vector>

template<int d> static void refine(int n, int k, int passes, const float* error,
                            const float* gram, uint8_t* code, double* meta) {
    constexpr int tile=4096, slices=32;
    std::vector<float> storage(tile*d);
    float *grad=storage.data();
    for (int start=0; start<n; start+=tile) {
        const int size=std::min(n-start,tile);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,size,d,d,1.f,
                    error+start*d,d,gram,d,0.f,grad,d);
        dispatch_apply(slices,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t s){
            for (int ii=s*size/slices; ii<int((s+1)*size/slices); ++ii) {
                int i=start+ii;
                uint8_t *packed=code+i*(d/2);
                double *m=meta+4*i;
                float a=float(m[0]);
                float *g=grad+ii*d;
                int z[d];
                for(int t=0;t<d;t+=32) for(int j=0;j<16;++j) {
                    int c=packed[t/2+j];
                    z[t+j]=c&15;
                    z[t+j+16]=c>>4;
                }
                for(int pass=0;pass<passes;++pass) {
                    int moves=0;
                    for(int t=0;t<d;t++) {
                        int j=pass%2 ? d-1-t : t;
                        const float *p=gram+j*d;
                        float value=g[j]/(a*p[j]);
                        if(std::abs(value)<=.5f)continue;
                        int step=std::clamp(int(std::nearbyint(value)),-z[j],15-z[j]);
                        if(!step)continue;
                        z[j]+=step;
                        moves++;
                        int left=j<k ? 0 : k, right=j<k ? k : d;
                        float delta=a*step;
                        for(int l=left;l<right;++l) g[l]-=delta*p[l];
                    }
                    if(!moves)break;
                }
                double ss=0.;
                for(int t=0;t<d;t+=32)for(int j=0;j<16;++j) {
                    packed[t/2+j]=uint8_t(z[t+j]|(z[t+j+16]<<4));
                    double p=z[t+j]-7.5,q=z[t+j+16]-7.5;
                    ss+=p*p+q*q;
                }
                m[2]=m[0]*std::sqrt(ss);
            }
        });
    }
}

extern "C" int refine_rows(int d, int n, int k, int passes, const float* error,
                           const float* gram, uint8_t* code, double* meta) {
    if (n<=0 || k<0 || k>d || passes<0) return -1;
    if (d==640) refine<640>(n,k,passes,error,gram,code,meta);
    else if (d==1024) refine<1024>(n,k,passes,error,gram,code,meta);
    else return -1;
    return 0;
}
