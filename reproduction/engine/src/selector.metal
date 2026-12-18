
// The output layer is always the original 262144 by 640 embedding table.
// Only rejection uses codes. A retained score uses the same FMA reduction
// as every row of the dense control, followed by the same CPU tie rule.
#define VOC 262144
#define SEEDS 1024
struct Query {
    float y[640],rounding[640];
    float4 q[160];
    float bias,scale,err,norm,pad;
    int twice_bias;
    float guarded[640];
};
struct Picks {
    atomic_uint count;
    float cut;
    uint ids[VOC];
    float scores[VOC];
};
#define QUERY device Query &u[[buffer(11)]]
#define PICKS device Picks &p[[buffer(12)]]
#define SCAN device float *center[[buffer(10)]],device float *upper[[buffer(13)]]
#define PROJ device const ushort *emb[[buffer(9)]]
kernel void transform(BASE,QUERY,device const float *matrix[[buffer(16)]],uint i[[thread_position_in_grid]]){
    uint r=i/32,lane=i%32;
    float v=0.f,b=0.f;
    #pragma unroll
    for(uint j=lane;j<640;j+=32){
        float a=matrix[r*640+j],x=s.x[j];
        v=fma(a,x,v);
        b=fma(abs(a),abs(x),b);
    }
    for(uint k=16;k>0;k/=2){
        v+=simd_shuffle_xor(v,k);
        b+=simd_shuffle_xor(b,k);
    }
    if(!lane){
        float err=2.5e-6f*b+1e-15f;
        if(r<640){u.y[r]=v;u.rounding[r]=err;}
        else u.guarded[r-640]=abs(v)+err;
    }
}
template<bool four,bool guarded=false>
inline void setup_query(device State &s,device Query &u,device Picks &p,device const float *mean,threadgroup float4 *part,uint t){
    float y[5],ma=0.f;
    for(uint k=0;k<5;k++){
        uint j=t+128*k;
        y[k]=four?u.y[j]:s.x[j];
        ma=max(ma,abs(y[k]));
    }
    ma=simd_max(ma);
    if(t%32==0)part[t/32].x=ma;
    SYNC;
    ma=max(max(part[0].x,part[1].x),max(part[2].x,part[3].x));
    SYNC;
    // Each lane sums 160 nibble or 40 int8 products. Every partial
    // is below 2^24 in absolute value, hence float4 dot is an integer dot.
    const float cap=four?6400.f:3200.f;
    float scale=ma>0?ma/cap:1.f;
    float4 sum=0.f;
    float2 bias=0.f;
    int total=0;
    for(uint k=0;k<5;k++){
        uint j=t+128*k;
        float x=s.x[j],r=clamp(rint(y[k]/scale),-cap,cap);
        ((device float*)u.q)[j]=r;
        total+=int(r);
        float e=abs(fma(-r,scale,y[k]))+(four?u.rounding[j]:0.f);
        float g=guarded?u.guarded[j]:y[k];
        sum+=float4(g*g,e*e,x*x,0.f);
        if(guarded&&!isfinite(g))atomic_fetch_or_explicit(&s.issue,2u,memory_order_relaxed);
        if(four)bias+=float2(x*mean[j],abs(x*mean[j]));
        if(!isfinite(x)||abs(x)>262144.f||!isfinite(y[k]))atomic_fetch_or_explicit(&s.issue,2u,memory_order_relaxed);
    }
    sum=simd_sum(sum); total=simd_sum(total);bias=simd_sum(bias);
    if(t%32==0){
        part[t/32]=sum;
        part[4+t/32]=float4(bias,float(total),0);
    }
    SYNC;
    if(!t){
        float4 a=(part[0]+part[1])+(part[2]+part[3]);
        float4 b=(part[4]+part[5])+(part[6]+part[7]);
        u.twice_bias=four?15*int(b.z):0;
        u.bias=b.x;
        u.scale=scale*.5f;
        u.err=1.00002f*sqrt(a.y)+1.e-8f;
        u.norm=1.00002f*sqrt(a.x)+u.err;
        u.pad=9.0e-6f*sqrt(a.z)+5.0e-6f*b.y+1.e-6f;
        atomic_store_explicit(&p.count,SEEDS,memory_order_relaxed);
    }
}
#define SETUP(name,four) kernel void name(BASE,QUERY,PICKS,device const float *mean[[buffer(17)]],COORD){threadgroup float4 tmp[8];setup_query<four>(s,u,p,mean,tmp,t);}
kernel void guarded_setup(BASE,QUERY,PICKS,device const float *mean[[buffer(17)]],COORD){
    threadgroup float4 tmp[8];
    setup_query<true,true>(s,u,p,mean,tmp,t);
}
SETUP(setup4,true)
SETUP(setup8,false)
// A row of 640 codes is split over 4 SIMD lanes for the nibble bank
// or 16 for int8. The row addresses below match the CPU index exactly.
template<bool four>
inline void bounds(device const uint2 *codes,device const float4 *meta,constant Query &u,
                   device float *center,device float *upper,uint i){
    constexpr uint lanes=four?4:16, words=four?40:80;
    uint r=i/lanes,lane=i%lanes;
    float a=0.f,b=0.f;
    for(uint j=lane;j<words;j+=lanes){
        uint2 pair=codes[r*words+j];
        for(uint h=0;h<2;h++){
            uint p=j*2+h;
            if(four){
                uint k=(p&~3)*2+(p&3);
                float4 y=float4(as_type<uchar4>(pair[h]));
                float4 high=floor(y*.0625f);
                a+=dot(y-high*16.f,u.q[k]);
                b+=dot(high,u.q[k+4]);
            }else{
                a+=dot(float4(as_type<char4>(pair[h])),u.q[p]);
            }
        }
    }
    int acc=int(a+b);
    for(ushort k=lanes/2;k>0;k/=2)acc+=simd_shuffle_xor(acc,k);
    if(!lane){
        float4 m=meta[r];
        float value=float(2*acc-u.twice_bias)*u.scale*m.x;
        float c=value+u.bias;
        float radius=u.norm*m.y+u.err*m.z+u.pad*(1.f+m.w);
        center[r]=c;
        upper[r]=c+radius*1.00002f+2.e-6f*(abs(value)+abs(u.bias)+1.f);
    }
}
#define BOUNDS(name,four) kernel void name(constant Query &u[[buffer(11)]],SCAN,device const uint2 *codes[[buffer(14)]],device const float4 *meta[[buffer(15)]],uint i[[thread_position_in_grid]]){bounds<four>(codes,meta,u,center,upper,i);}
BOUNDS(scan4,true)
BOUNDS(scan8,false)

inline float exact_score(device const ushort *emb,device const float *x,uint r,uint lane){
    float val=0.f;
    for(uint j=lane;j<640;j+=16)val=fma(expand(emb[r*640+j]),x[j],val);
    val+=simd_shuffle_xor(val,8);
    val+=simd_shuffle_xor(val,4);
    val+=simd_shuffle_xor(val,1);
    val+=simd_shuffle_xor(val,2);
    return val;
}
// The winning centers of 1,024 disjoint stripes supply a *lower* cutoff.
// Missing one of the best approximate centers only increases verification.
kernel void nominate(PICKS,SCAN,COORD,uint g[[threadgroup_position_in_grid]]){
    threadgroup uint ids[8];threadgroup float val[8];
    uint i=g+t*SEEDS;
    float v=center[i];
    float m=simd_max(v);
    uint winner=simd_min(v==m?i:0xffffffffu);
    if(!(t&31)){ids[t/32]=winner;val[t/32]=m;}
    SYNC;
    if(t<32){
        float y=t<8?val[t]:-INFINITY;
        float best=simd_max(y);
        uint w=simd_min(t<8&&y==best?ids[t]:0xffffffffu);
        if(!t){p.ids[g]=w;upper[w]=-INFINITY;}
    }
}
kernel void seed_score(BASE,PROJ,PICKS,uint i[[thread_position_in_grid]]){
    uint r=i/16;
    float v=exact_score(emb,s.x,p.ids[r],i%16);
    if(!(i&15))p.scores[r]=v;
}
// Bisection retains a lower bound on the 50th seed. No heuristic cut.
kernel void threshold(PICKS,uint t[[thread_position_in_threadgroup]]){
    float x[SEEDS/32];
    float lo=INFINITY,hi=-INFINITY;
    for(uint j=0;j<SEEDS/32;j++){
        x[j]=p.scores[t+j*32];
        lo=min(lo,x[j]);hi=max(hi,x[j]);
    }
    lo=simd_min(lo);hi=simd_max(hi);
    for(uint step=0;step<13;step++){
        float mid=(lo+hi)*.5f;
        uint n=0;
        for(uint j=0;j<SEEDS/32;j++)n+=uint(x[j]>=mid);
        if(simd_sum(n)>=50)lo=mid;else hi=mid;
    }
    if(!t)p.cut=lo;
}
kernel void compact(PICKS,SCAN,uint i[[thread_position_in_grid]]){
    uint keep=uint(upper[i]>=p.cut);
    uint n=simd_sum(keep);
    if(n){
        uint start=0;
        if(!(i&31))start=atomic_fetch_add_explicit(&p.count,n,memory_order_relaxed);
        uint off=simd_broadcast_first(start)+simd_prefix_exclusive_sum(keep);
        if(keep)p.ids[off]=i;
    }
}
kernel void verify(BASE,PROJ,PICKS,uint i[[thread_position_in_grid]],uint width[[threads_per_grid]]){
    uint n=atomic_load_explicit(&p.count,memory_order_relaxed);
    for(uint r=SEEDS+i/16;r<n;r+=width/16){
        float v=exact_score(emb,s.x,p.ids[r],i%16);
        if(!(i&15))p.scores[r]=v;
    }
}

// Within a command, each new token still depends on the previous one.
// The FP32 draw below is only a proposal. The original CPU float64 sampler
// checks every step before committing it, discarding any divergent suffix.
struct Frame {
    uint proposal,issue,count,finalists;
    float draw;
    uint reserved[23];
    uint ids[50];
    float scores[50];
};
kernel void join_frame(BASE,PICKS,device Frame &frame[[buffer(19)]],uint t[[thread_index_in_threadgroup]]){
    threadgroup atomic_uint counter;
    threadgroup uint code[256],ordered[50];
    threadgroup float candidate[256],sorted[50],mass[50];
    if(!t)atomic_store_explicit(&counter,0,memory_order_relaxed);
    SYNC;
    uint n=atomic_load_explicit(&p.count,memory_order_relaxed);
    for(uint i=t;i<n;i+=256){
        float val=p.scores[i];
        if(val>=p.cut){
            uint j=atomic_fetch_add_explicit(&counter,1,memory_order_relaxed);
            if(j<256){code[j]=p.ids[i];candidate[j]=val;}
        }
    }
    SYNC;
    uint m=atomic_load_explicit(&counter,memory_order_relaxed);
    if(m<50||m>256){
        if(!t){
            frame.issue=4;frame.proposal=2;frame.count=n;frame.finalists=m;
            s.tok=2;s.pos+=1;
        }
        return;
    }
    if(t<m){
        uint idx=code[t],rank=0;float val=candidate[t];
        for(uint j=0;j<m;j++)rank+=uint(candidate[j]>val||(candidate[j]==val&&code[j]<idx));
        if(rank<50){ordered[rank]=idx;sorted[rank]=val;}
    }
    SYNC;
    if(t<50){
        frame.ids[t]=ordered[t];frame.scores[t]=sorted[t];
        mass[t]=fast::exp(sorted[t]-sorted[0]);
    }
    SYNC;
    if(t==0){
        float total=0.f;
        for(uint i=0;i<50;i++)total+=mass[i];
        float cutoff=frame.draw*total,c=0.f;
        uint result=ordered[49];
        for(uint i=0;i<50;i++){
            c+=mass[i];
            if(c>cutoff){result=ordered[i];break;}
        }
        frame.issue=atomic_load_explicit(&s.issue,memory_order_relaxed);
        frame.proposal=result;
        frame.count=n;
        frame.finalists=m;
        s.tok=result;
        s.pos+=1;
    }
}
// Full-matrix comparison path. It computes every BF16/FP32 score even
// inside the chained execution and shares the same ranking machinery.
kernel void dense_seed(PICKS,SCAN,uint i[[thread_position_in_grid]]){
    p.scores[i]=center[p.ids[i]];
}
kernel void dense_reset(PICKS,uint i[[thread_position_in_grid]]){
    if(!i)atomic_store_explicit(&p.count,0u,memory_order_relaxed);
}
kernel void dense_compact(PICKS,SCAN,uint i[[thread_position_in_grid]]){
    float val=center[i];
    if(val>=p.cut){
        uint slot=atomic_fetch_add_explicit(&p.count,1u,memory_order_relaxed);
        p.ids[slot]=i;p.scores[slot]=val;
    }
}
