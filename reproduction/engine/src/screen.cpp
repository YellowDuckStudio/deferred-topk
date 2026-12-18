// CPU exact top-k verification for BF16 matrices on ARM64. C++20, no fast math.
// The quantized projection is used only to decide which original rows to score.
#include <arm_neon.h>
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <atomic>
#include <optional>
#include <time.h>
static uint64_t yds_phase[8]={};
struct Phases{
    uint64_t now;
    int i=0;
    Phases():now(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)){}
    void hit(){auto t=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);yds_phase[i++]+=t-now;now=t;}
};
extern "C" void yds_cost(uint64_t* out){memcpy(out,yds_phase,sizeof(yds_phase));memset(yds_phase,0,sizeof(yds_phase));}
#include <random>
#include <stdexcept>
#include <vector>
// Use the pinned native activation quantizer for Q8_0 output tensors.
extern "C" void quantize_row_q8_0(const float*,void*,int64_t);
using std::min;
using std::max;
using std::sqrt;
using std::abs;
using std::vector;
constexpr int MAX_K=128, MAX_PART=192, TILE=128;
template<class F> static void jobs(int count,F fn){
    if(count==1){fn(0);return;}
    dispatch_apply_f(count,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),&fn,
        [](void *arg,size_t i){(*static_cast<F*>(arg))(int(i));});
}
static inline float widen(uint16_t a){uint32_t v=uint32_t(a)<<16;float x;memcpy(&x,&v,4);return x;}
static inline float32x4_t widen(uint16x4_t a){return vreinterpretq_f32_u32(vshll_n_u16(a,16));}
struct Hit{float score;int id;};
struct Better{bool operator()(const Hit& p,const Hit& q)const{
    return p.score>q.score || (p.score==q.score && p.id<q.id);
}};
struct alignas(128) Top {
    Hit v[MAX_K]; int k,n,seen;
    void clear(int size){k=size;n=seen=0;}
    inline void add(float val,int i){
        if(n==k && val<v[0].score) return;
        Hit h{val,i};
        if(n==k){
            if(!Better{}(h,v[0])) return;
            std::pop_heap(v,v+n,Better{});n--;
        }
        v[n++]=h;std::push_heap(v,v+n,Better{});
    }
    void output(int*ids,float*scores){
        std::sort_heap(v,v+n,Better{});
        for(int j=0;j<n;j++){ids[j]=v[j].id;scores[j]=v[j].score;}
    }
};
struct Meta {float scale,residual,qn,wn;};
struct Row {Meta row;float candidate,anchor;};
static_assert(sizeof(Row)==6*sizeof(float));
static inline float high(double v){return std::nextafter(float(v*(1.+1.e-9)+1.e-12),INFINITY);}
template<int D> struct Axes {
    // Two independently permuted/signed Walsh passes mix the full width via 128-wide groups.
    // Each stage has gain sqrt(128), so the combined divisor is 128.
    const double* T=nullptr;
    int perm[2][D],sgn[2][D];
    double mean[D]={},scale[D]={};
    Axes(){
        std::mt19937 rng(8551);
        for(int a=0;a<2;a++){
            std::iota(perm[a],perm[a]+D,0);
            for(int j=D-1;j>0;j--)std::swap(perm[a][j],perm[a][rng()%(j+1)]);
            for(int j=0;j<D;j++)sgn[a][j]=rng()&1?1:-1;
        }
    }
    void rotate(double *a)const{
        alignas(64) double t[D];
        for(int stage=0;stage<2;stage++){
            for(int j=0;j<D;j++)t[j]=a[perm[stage][j]]*sgn[stage][j];
            for(int k=1;k<128;k*=2)for(int j=0;j<D;j+=2*k)for(int l=0;l<k;l++){
                double x=t[j+l],y=t[j+l+k];t[j+l]=x+y;t[j+l+k]=x-y;
            }
            for(int j=0;j<D;j++)a[j]=t[j]*(stage?1./128:1.);
        }
    }
};
template<int D> struct Query {
    alignas(64) int8_t hi[D],lo[D];double norm,err,scale,offset=0,bias=0,pad;
    Query(const Axes<D>& axes, const float*x,int bits,bool dual,const double* transformed=nullptr){
        double a[D],ma=0,x2=0;
        for(int j=0;j<D;j++){
            double v=x[j];
            x2+=v*v;
            bias+=v*axes.mean[j];
            a[j]=v/axes.scale[j];
        }
        if(transformed)memcpy(a,transformed,sizeof(a));
        else if(axes.T){
            alignas(64) double tmp[D];
            cblas_dgemv(CblasRowMajor,CblasNoTrans,D,D,1.,axes.T,D,a,1,0.,tmp,1);
            memcpy(a,tmp,sizeof(tmp));
        }else if(bits<0)axes.rotate(a);
        for(int j=0;j<D;j++)ma=max(ma,abs(a[j]));
        scale=ma==0?1.:ma/(dual?32512.:127.);
        double e=0,n=0;
        int total=0;
        for(int j=0;j<D;j++){
            int q=int(std::nearbyint(a[j]/scale));
            if(dual){hi[j]=(q+128)>>8;lo[j]=q-256*hi[j];}
            else hi[j]=q;
            total+=q;
            double r=a[j]-scale*q;
            e+=r*r;n+=a[j]*a[j];
        }
        if(abs(bits)==4)offset=7.5*total;
        norm=sqrt(n);err=sqrt(e);
        // 64 FMAs at most per lane plus 4 reductions. Extra slack for the double transform.
        pad=8.e-6*sqrt(x2)+1.e-9;
    }
};
struct ScreenBase {
    virtual ~ScreenBase()=default;
    bool q80=false;
    int path=0,ns_extra=-1;
    int *ids_out=nullptr;
    float *values_out=nullptr;
    virtual void worker(const float*,float*,int,int,int,bool,void*,void(*)(void*),int*)=0;
    virtual int pick(const float*,int,int,int,int*,float*,int*,float*)=0;
    virtual size_t bytes()const=0;
};
template<int D> struct Screen final: ScreenBase {
    int v,bits;
    const uint16_t* original;
    Axes<D> axes;
    vector<Meta> meta;
    vector<int8_t> bank;
    vector<float> upper; float* audit_lower=nullptr;
    vector<Hit> seeds;
    const int8_t *codes=nullptr;
    const Row *coeff=nullptr;
    int lag=0,route=0;
    vector<float> group_hi;
    int partials[MAX_PART];
    Top local[MAX_PART];
    Screen(const uint16_t*w,int rows,const int8_t*b,const Row*r,const double*t,const double*mean,int l,int policy):
        v(rows),bits(-4),original(w),codes(b),coeff(r),lag(l),route(policy){
        std::fill_n(axes.scale,D,1.);
        std::copy_n(mean,D,axes.mean);
        axes.T=t;
        upper.resize(v);group_hi.resize(v);
    }
    Screen(const uint16_t* w,int rows,int code,const double*energy):v(rows),bits(code),original(w){
        std::fill_n(axes.scale,D,1.);
        if(!bits)return;
        bank.resize(size_t(v)*D*abs(bits)/8);
        codes=bank.data();meta.resize(v);upper.resize(v);seeds.resize((v+TILE-1)/TILE);
        constexpr int parts=64;
        if(bits<0){
            vector<double> s(size_t(parts)*2*D);
            jobs(parts,[&](int a){
                double* t=s.data()+a*2*D;
                for(int i=v*a/parts;i<v*(a+1)/parts;i++)for(int j=0;j<D;j++){
                    double y=widen(w[(size_t)i*D+j]);t[j]+=y;t[D+j]+=y*y;
                }
            });
            for(int j=0;j<D;j++){
                double sum=0,n=0;
                for(int a=0;a<parts;a++){sum+=s[a*2*D+j];n+=s[a*2*D+D+j];}
                double mu=sum/v, ws=sqrt(max(0.,n/v-mu*mu));
                axes.mean[j]=mu;
                axes.scale[j]=energy?std::clamp(sqrt(energy[j]/max(ws,1e-12)),1./64,64.):1.;
            }
        }
        jobs(parts,[&](int a){
            for(int i=v*a/parts;i<v*(a+1)/parts;i++)encode(i);
        });
    }
    size_t bytes()const override{
        return sizeof(*this)+(coeff ? size_t(v)*(D/2+sizeof(Row)+sizeof(float))+sizeof(double)*D*(D+1):0)+bank.size()+meta.size()*sizeof(Meta)+upper.size()*4+seeds.size()*sizeof(Hit);
    }
    void encode(int i){
        alignas(64) double z[D],q[D];double w2=0,m=0,h2=0;
        for(int j=0;j<D;j++){
            double a=widen(original[(size_t)i*D+j]);
            w2+=a*a;z[j]=(a-axes.mean[j])*axes.scale[j];
        }
        if(bits<0)axes.rotate(z);
        for(int j=0;j<D;j++){m=max(m,abs(z[j]));h2+=z[j]*z[j];}
        float sc=1.f;
        if(abs(bits)==4){
            double s=h2>0?2.7*sqrt(h2/D)/7.5:1.;
            for(int step=0;step<2;step++){
                double n=0,d=0;
                for(int j=0;j<D;j++){
                    q[j]=std::clamp(std::floor(z[j]/s),-8.,7.)+.5;
                    n+=z[j]*q[j];d+=q[j]*q[j];
                }
                s=n>0?n/d:1.;
            }
            sc=float(s);
            auto* b=bank.data()+(size_t)i*D/2;
            for(int j=0;j<D;j+=32)for(int k=0;k<16;k++)
                b[j/2+k]=int(q[j+k]+7.5)|(int(q[j+16+k]+7.5)<<4);
        }else{
            sc=m>0?float(m/127.):1.f;
            auto* b=bank.data()+(size_t)i*D;
            for(int j=0;j<D;j++){q[j]=std::nearbyint(z[j]/sc);b[j]=(int8_t)q[j];}
        }
        double r2=0,q2=0;
        for(int j=0;j<D;j++){
            double h=sc*q[j],r=h-z[j];
            r2+=r*r;q2+=h*h;
        }
        meta[i]={sc,high(sqrt(r2)),high(sqrt(q2)),high(sqrt(w2))};
    }
    alignas(64) uint8_t act[D/32*34];
    alignas(64) float decoded[D];
    const float* activation(const float*x){
        if(!q80)return x;
        quantize_row_q8_0(x,act,D);
        for(int j=0;j<D;j+=32){
            auto*p=(const int8_t*)act+34*(j/32);
            __fp16 scale;
            memcpy(&scale,p,2);
            for(int t=0;t<32;t++)decoded[j+t]=float(scale)*p[t+2];
        }
        return decoded;
    }
    inline float exact(const float*x,int i)const{
        if(q80){
            // Match the repacked 4x4 q8_0 GEMV: one exact int32 sum then one FP32 FMA per 32 coordinates.
            const auto* row=(const int8_t*)original+size_t(i)*(D/32*34);
            const auto* a=(const int8_t*)act;
            float s=0;
            for(int j=0;j<34*(D/32);j+=34){
                __fp16 sw,sx;
                memcpy(&sw,row+j,2);memcpy(&sx,a+j,2);
                auto z=vdotq_s32(vdupq_n_s32(0),vld1q_s8(row+j+2),vld1q_s8(a+j+2));
                z=vdotq_s32(z,vld1q_s8(row+j+18),vld1q_s8(a+j+18));
                s=std::fma(float(vaddvq_s32(z)),float(sw)*float(sx),s);
            }
            return s;
        }
        const uint16_t*w=original+(size_t)i*D;
        float32x4_t a={},b={},c={},d={};
        for(int j=0;j<D;j+=16){
            auto p=vld1q_u16(w+j),q=vld1q_u16(w+j+8);
            a=vfmaq_f32(a,widen(vget_low_u16(p)),vld1q_f32(x+j));
            b=vfmaq_f32(b,widen(vget_high_u16(p)),vld1q_f32(x+j+4));
            c=vfmaq_f32(c,widen(vget_low_u16(q)),vld1q_f32(x+j+8));
            d=vfmaq_f32(d,widen(vget_high_u16(q)),vld1q_f32(x+j+12));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a,c),vaddq_f32(b,d)));
    }
    template<int B,bool dual> inline int64_t dot(const Query<D>& x,int i)const{
        const int8_t* p=codes+size_t(i)*(D*B/8);
        int32x4_t a={},b={},c={},d={};
        for(int j=0;j<D;j+=32){
            int8x16_t u,l;
            if constexpr(B==4){
                auto v=vld1q_s8(p+j/2);
                u=vandq_s8(v,vdupq_n_s8(15));
                l=vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(v),4));
            }else{
                u=vld1q_s8(p+j);l=vld1q_s8(p+j+16);
            }
            a=vdotq_s32(a,u,vld1q_s8(x.hi+j));
            b=vdotq_s32(b,l,vld1q_s8(x.hi+j+16));
            if constexpr(dual){
                c=vdotq_s32(c,u,vld1q_s8(x.lo+j));
                d=vdotq_s32(d,l,vld1q_s8(x.lo+j+16));
            }
        }
        int main=vaddvq_s32(vaddq_s32(a,b));
        if constexpr(dual) return int64_t(256)*main+vaddvq_s32(vaddq_s32(c,d));
        return main;
    }
    template<int B,bool dual> void scan(const Query<D>& q,int parts){
        int nt=int(seeds.size());
        jobs(parts,[&](int job){
            for(int j=nt*job/parts;j<nt*(job+1)/parts;j++){
                Hit best={-INFINITY,0};
                for(int i=TILE*j;i<min(v,TILE*(j+1));i++){
                    int64_t s=dot<B,dual>(q,i);
                    auto m=meta[i];
                    double c=(s-q.offset)*q.scale*m.scale+q.bias;
                    double radius=q.norm*m.residual+q.err*m.qn+q.pad*(1.+m.wn);
                    double u=c+radius;
                    if(audit_lower)audit_lower[i]=float(c-radius);
                    upper[i]=float(u);
                    if(c>best.score)best={float(c),i};
                }
                seeds[j]=best;
            }
        });
    }
    #include "group.inc"
    #include "inline.inc"
    #include "sparse.inc"
    int pick(const float* x,int k,int parts,int dual,int*ids,float*out,int*counts,float*ub)override{
        if(k<1 || k>MAX_K || parts<1 || parts>MAX_PART) return -1;
        for(int j=0;j<D;j++)if(!(abs(x[j])<=262144.f))return -2;
        if(q80)activation(x);
        if(coeff) return dual?grouped<true>(x,k,parts,ids,out,counts,ub):grouped<false>(x,k,parts,ids,out,counts,ub);
        float cutoff=-INFINITY;
        int nseed=0;
        if(bits){
            audit_lower=ub?ub+v:nullptr;
            Query<D> q(axes,x,bits,dual!=0);
            if(abs(bits)==4){
                if(dual)scan<4,true>(q,parts);else scan<4,false>(q,parts);
            }else{
                if(dual)scan<8,true>(q,parts);else scan<8,false>(q,parts);
            }
            nseed=min(int(seeds.size()),2*k);
            std::nth_element(seeds.begin(),seeds.begin()+nseed,seeds.end(),Better{});
            Top seed;seed.clear(k);
            for(int j=0;j<nseed;j++){
                int i=seeds[j].id;seed.add(exact(x,i),i);
            }
            cutoff=seed.v[0].score;
            if(ub)memcpy(ub,upper.data(),v*sizeof(float));
        }
        jobs(parts,[&](int j){
            Top& t=local[j];t.clear(k);
            int from=v*j/parts,to=v*(j+1)/parts;
            if(bits){
                for(int i=from;i<to;i++)if(upper[i]>=cutoff){
                    t.add(exact(x,i),i);t.seen++;
                }
            }else{
                for(int i=from;i<to;i++)t.add(exact(x,i),i);
                t.seen=to-from;
            }
        });
        Top all;all.clear(k);int seen=0;
        for(int j=0;j<parts;j++){
            Top& t=local[j];seen+=t.seen;
            for(int b=0;b<t.n;b++)all.add(t.v[b].score,t.v[b].id);
        }
        if(all.n!=k)return -3;
        counts[0]=nseed;counts[1]=seen;counts[2]=v;
        all.output(ids,out);
        return 0;
    }
};
extern "C" ScreenBase* yds_create(const uint16_t*w,int d,int n,int bits,const double*energy){
    if(!w || (bits!=0 && abs(bits)!=4 && abs(bits)!=8))return nullptr;
    if(d==640 && n==262144)return new Screen<640>(w,n,bits,energy);
    return nullptr;
}
extern "C" void yds_free(ScreenBase*p){delete p;}
extern "C" size_t yds_bytes(ScreenBase*p){return p->bytes();}
extern "C" int yds_pick(ScreenBase*p,const float*x,int k,int parts,int dual,int*ids,float*scores,int*counts,float*upper){
    if(!p||!x||!ids||!scores||!counts)return -100;
    return p->pick(x,k,parts,dual,ids,scores,counts,upper);
}
// Extract top-k from a dense vector. Earlier IDs win ties. No writes to the logits.
extern "C" int yds_top(const float* x,int n,int k,int* ids,float* scores){
    if(!x||!ids||!scores||k<1||k>MAX_K||n<k)return -1;
    Top best;best.clear(k);
    int i=0;
    for(;i+16<=n;i+=16){
        auto m0=vmaxq_f32(vld1q_f32(x+i),vld1q_f32(x+i+4));
        auto m1=vmaxq_f32(vld1q_f32(x+i+8),vld1q_f32(x+i+12));
        if(best.n==k && vmaxvq_f32(vmaxq_f32(m0,m1))<=best.v[0].score)continue;
        for(int j=i;j<i+16;j++)best.add(x[j],j);
    }
    for(;i<n;i++)best.add(x[i],i);
    best.output(ids,scores);
    return 0;
}

extern "C" ScreenBase* yds_ready(const uint16_t*w,int d,int n,const int8_t*b,const Row*coeff,const double*T,const double*mu,int l,int policy){
    if(!w||!b||!coeff||!T||!mu||l<1||l>64||policy<1||policy>3)return nullptr;
    if(d==640 && n==262144)return new Screen<640>(w,n,b,coeff,T,mu,l,policy);
    return nullptr;
}
extern "C" void yds_worker(void* p,const float* x,float*y,int ith,int nth,int k,int dual,void*team,void(*sync)(void*),int*counts){
    static_cast<ScreenBase*>(p)->worker(x,y,ith,nth,k,dual!=0,team,sync,counts);
}

extern "C" void yds_set_q80(ScreenBase* p){p->q80=true;}

extern "C" void yds_sparse(ScreenBase* s,int path,int extra,int*ids,float*values){
    s->path=path;s->ns_extra=extra;s->ids_out=ids;s->values_out=values;
}

// Copy the identical fitted index into a device-compatible bank at setup.
extern "C" int yds_export_index(ScreenBase *base,int bits,int8_t *codes,float *meta,float *matrix,float *mean){
    auto *p=dynamic_cast<Screen<640>*>(base);
    if(!p||p->q80||!codes||!meta||!matrix||!mean||p->v!=262144)return -1;
    if(bits==4){
        if(p->bits!=-4 || !p->axes.T ||!p->coeff)return -2;
        for(int i=0;i<640*640;i++)matrix[i]=float(p->axes.T[i]);
        for(int i=0;i<640;i++)mean[i]=float(p->axes.mean[i]);
        for(int i=0;i<p->v;i++)memcpy(meta+4*i,&p->coeff[i].row,16);
    }else if(bits==8){
        if(p->bits!=8 || p->meta.size()!=262144)return -3;
        memcpy(meta,p->meta.data(),262144*16);
        std::fill_n(mean,640,0.f);
    }else return -4;
    memcpy(codes,p->codes,size_t(262144)*640*bits/8);
    return 0;
}
extern "C" int yds_compact_top(const uint32_t *idx,const float *scores,int n,int k,int *ids,float *out){
    if(n<k||n>262144||k!=50)return -1;
    Top top;top.clear(k);
    for(int j=0;j<n;j++){
        if(idx[j]>=262144||!std::isfinite(scores[j]))return -2;
        top.add(scores[j],idx[j]);
    }
    top.output(ids,out);
    return 0;
}

// Independent all-row NEON check of the Metal rejection bounds.
extern "C" int yds_dense_audit(ScreenBase* p,const float *x,float *out){
    auto *s=dynamic_cast<Screen<640>*>(p);
    if(!s||s->q80||s->v!=262144)return -1;
    jobs(32,[&](int g){
        for(int i=8192*g;i<8192*(g+1);i++)out[i]=s->exact(x,i);
    });
    return 0;
}
