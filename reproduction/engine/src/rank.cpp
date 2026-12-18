#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
extern "C" int rank_draws(const uint32_t *f,const double *u,int n,int *out){
    for(int i=0;i<n;i++,f+=128){
        float v[50];memcpy(v,f+50,sizeof(v));
        double a[50];a[0]=1.0;
        for(int k=1;k<50;k++)a[k]=a[k-1]+std::exp(double(v[k])-double(v[0]));
        if(!std::isfinite(a[49]))return 1;
        const double target=a[49]*u[i];
        int k=std::min(49,int(std::upper_bound(a,a+50,target)-a));
        if(std::abs(target-a[k])<=1.e-12*a[49]||(k&&std::abs(target-a[k-1])<=1.e-12*a[49]))return 1;
        out[i]=f[k];
    }
    return 0;
}


#include <algorithm>
#include <vector>
#include <dispatch/dispatch.h>
#include <stdint.h>
extern "C" void winners(int n, int cnt, int width, const float *a,int *y,float *z) {
  dispatch_apply(n,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t t){
    const float *x=a+t*width;
    int *p=y+t*cnt;
    auto cmp=[x](int u,int v){return x[u]>x[v]||(x[u]==x[v]&&u<v);};
    for(int j=0;j<cnt;j++)p[j]=j;
    std::make_heap(p,p+cnt,cmp);
    float floor=x[p[0]];
    for(int j=cnt;j<width;j++){
        if(x[j]<=floor)continue;
        std::pop_heap(p,p+cnt,cmp);p[cnt-1]=j;
        std::push_heap(p,p+cnt,cmp);floor=x[p[0]];
    }
    std::sort_heap(p,p+cnt,cmp);
    for(int j=0;j<cnt;j++)z[t*cnt+j]=x[p[j]];
  });
}
