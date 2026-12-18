#include <metal_stdlib>
using namespace metal;
// Gemma 3 270M, one token in a batch, positions 0..255.
struct State {
    float x[640], r[640], qkv[1536], a[1024], v[640], ff[4096];
    float q[1024];
    float middle[2048];
    uint pos, tok;
    atomic_uint issue;
    uint width, reserved[60];
};
#define BASE device State &s [[buffer(0)]], constant uint &l [[buffer(1)]], device float *audit [[buffer(2)]]
#define MULTI constant uint2 &control[[buffer(28)]],device State *st[[buffer(0)]],constant uint &l[[buffer(1)]],device float *audit[[buffer(2)]],uint2 groupIdx[[threadgroup_position_in_grid]]
#define BEGIN device State &s=st[groupIdx.y]; uint g=groupIdx.x;
#define COORD uint t[[thread_index_in_threadgroup]]
#if AUDIT
#define RECORD(node,j,x) audit[(node)*2048+(j)]=(x)
#else
#define RECORD(node,j,x)
#endif
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
inline float expand(ushort b) { return as_type<float>(uint(b)<<16); }
inline float inv(float x) {
    float y=fast::divide(1.f,x);
    y=fma(fma(-x,y,1.f),y,y);
    return fma(fma(-x,y,1.f),y,y);
}
inline float root(float x) {
    float z=fast::rsqrt(x);float y=x*z;
    y=fma(fma(-y,y,x),.5f*z,y);
    return fma(fma(-y,y,x),.5f*z,y);
}
inline float2 pair_add(float2 a,float2 b){
    float z=a.x+b.x, q=z-a.x;
    float err=((a.x-(z-q))+(b.x-q))+(a.y+b.y);
    float hi=z+err;
    return float2(hi,(z-hi)+err);
}
inline float2 reduce_pair(float2 a) {
    for(ushort i=16;i>0;i>>=1) a=pair_add(a,simd_shuffle_xor(a,i));
    return a;
}

// Simulate the sequential FP64 sum only when the interval touches a
// rounding midpoint. All summands are nonnegative, rounded FP32 squares.
// acc * 2^(E-127-52) is the exact binary64 accumulator after each step.
struct NormScratch { float2 part[40]; uint square[640]; };
__attribute__((noinline)) float slow_mean(threadgroup uint *q,uint N){
    ulong acc=0;
    uint E=0;
    for(uint i=0;i<N;i++){
        uint w=q[i];
        if(!w)continue;
        uint e=w>>23;
        ulong a=ulong(w&0x7fffffu);
        if(e==0){
            if(!a)continue;
            uint shift=clz(uint(a))-8u;
            a<<=shift;
            e=1u;
            // A larger exponent bias represents FP32 subnormal squares.
            e+=24u-shift;
        }else{
            a|=0x800000ul;
            e+=24;
        }
        a<<=29;
        if(e>E){
            uint h=E;E=e;e=h;
            ulong old=acc;acc=a;a=old;
        }
        uint k=E-e;
        if(k>53)continue;
        ulong low=a&((1ul<<k)-1ul);
        acc+=a>>k;
        if(acc>=1ul<<53){
            bool up=(acc&1ul)&&((acc&2ul)||low);
            acc=(acc>>1)+ulong(up);++E;
        }else if(k){
            ulong half_ulp=1ul<<(k-1);
            if(low>half_ulp||(low==half_ulp&&(acc&1ul)))++acc;
        }
        if(acc==1ul<<53){acc>>=1;++E;}
    }
    if(acc==0)return 0.f;
    if(N==256)E-=8;
    else{
        bool high=acc>=(5ul<<50);
        acc=((acc<<(high?2:3))+2ul)/5ul;
        E-=high?9:10;
    }
    if(E<=24)return 0.f; // negligible after adding the FP32 epsilon
    ulong m=(acc+((1ul<<28)-1ul)+((acc>>29)&1ul))>>29;
    return as_type<float>(((E-25)<<23)+uint(m));
}

// Each participant has 2 or 5 FP32 squares. Keep the low component of
// every pairwise addition to match GGML's FP64 mean rounded back to FP32.
template<int M> inline float rms(thread const float *x,threadgroup NormScratch &pool, uint t,device State &s){
    threadgroup float2 *part=pool.part;
    float2 z=float2(0,0);
    for(int i=0;i<M;i++)z=pair_add(z,float2(x[i]*x[i],0));
    z=reduce_pair(z);
    if(!(t&31))part[t/32]=z;
    SYNC;
    float2 p=pair_add(pair_add(part[0],part[1]),pair_add(part[2],part[3]));
    SYNC;
    constexpr float n=float(M*128);
    float m=p.x*(1.f/n);
    float r=fma(-m,n,p.x)+p.y;
    float mean=m+r*(1.f/n);
    float err=fma(-mean,n,p.x)+p.y;
    float ulp=abs(as_type<float>(as_type<uint>(mean)+(err>0.f?1u:0xffffffffu))-mean);
    if(.5f*n*ulp-abs(err) <= 3.e-13f*p.x){
        for(uint j=0;j<M;j++)pool.square[t+j*128]=as_type<uint>(x[j]*x[j]);
        SYNC;
        if(!t)part[0].x=slow_mean(pool.square,M*128);
        SYNC;
        mean=part[0].x;
        SYNC;
    }
    if(!t && (!(mean>=0.f)||!isfinite(mean)))
        atomic_fetch_or_explicit(&s.issue,1u,memory_order_relaxed);
    return inv(root(mean+1e-6f));
}

// Sum high parts on a shared binary grid and carry the residual low
// parts separately. Near a rounding boundary, use the serial fallback.
template<uint N> inline float rmsAll(float x, threadgroup NormScratch &pool, uint t,device State &s){
    float sq=x*x;
    float2 z=float2(sq,0.f);
    ushort lane=t&31;
    #pragma unroll
    for(ushort band=0;band<2;band++){
        if(band){
            if(!lane)pool.part[t/32]=z;
            SYNC;
            z=lane<(N/32)?pool.part[lane]:float2(0.f);
        }

        float bound=simd_sum(z.x);
        uint exp=clamp(as_type<uint>(bound)>>23,20u,251u);
        float h=as_type<float>((exp+1)<<23);
        float big=(h+z.x)-h,small=(z.x-big)+z.y;

        z=simd_sum(float2(big,small));
        float f=z.x+z.y;z=float2(f,(z.x-f)+z.y);

    }
    SYNC;
    float2 p=z;
    constexpr float n=float(N);
    float m=p.x*(1.f/n);
    float r=fma(-m,n,p.x)+p.y;
    float mean=m+r*(1.f/n);
    float err=fma(-mean,n,p.x)+p.y;
    float ulp=abs(as_type<float>(as_type<uint>(mean)+(err>0.f?1u:0xffffffffu))-mean);
    if(.5f*n*ulp-abs(err) <= 2.e-12f*p.x){
        pool.square[t]=as_type<uint>(sq);
        SYNC;
        if(!t)pool.part[0].x=slow_mean(pool.square,N);
        SYNC;
        mean=pool.part[0].x;
        SYNC;
    }
    if(!t && (!(mean>=0.f)||!isfinite(mean)))
        atomic_fetch_or_explicit(&s.issue,1u,memory_order_relaxed);
    return inv(root(mean+1e-6f));
}
inline uint order8(uint j);
kernel void embed(MULTI,device const float *nm[[buffer(4)]], device const ushort *emb[[buffer(9)]],COORD){
    if(((groupIdx.y>=control.y)&&st[0].width==1))return; BEGIN 
    threadgroup NormScratch pool;
    float b[5];
    for(uint i=0;i<5;i++){
        uint j=t+128*i;
        float x=expand(emb[s.tok*640+j]);
        RECORD(0,j,x);
        b[i]=x*25.298221588134765625f;
        s.x[j]=b[i];
        RECORD(4,j,b[i]);
    }
    float sc=rms<5>(b,pool,t,s);
    for(uint i=0;i<5;i++){
        uint j=t+128*i;
        s.r[s.width>=4?j:order8(j)]=b[i]*sc*nm[j];
        RECORD(6,j,s.r[s.width>=4?j:order8(j)]);
    }
}

// Transpose one 16 by 8 microtile of each matrix during setup. Each lane
// reads a uint4 aligned at 16 bytes. The eight FMA updates stay in order.
inline uint order8(uint j) { return (j&~127u)+(j%16)*8+((j/16)&7); }
template<int K> inline float mul16(device const ushort *w, constant float *x,uint i){
    float a=0;
    #pragma unroll 4
    for(uint b=0;b<K/128;b++){
        uint slot=b*16+i;
        uint4 y=((device const uint4*)w)[slot];
        float4 u=as_type<float4>(y<<16),v=as_type<float4>(y&0xffff0000u);
        for(uint h=0;h<4;h++)a=fma(u[h],x[slot*8+h],a);
        for(uint h=0;h<4;h++)a=fma(v[h],x[slot*8+h+4],a);
    }
    a+=simd_shuffle_xor(a,8);
    a+=simd_shuffle_xor(a,4);
    a+=simd_shuffle_xor(a,1);
    a+=simd_shuffle_xor(a,2);
    return a;
}
#define WEIGHTS constant State *ss[[buffer(20)]],device const ushort *w[[buffer(3)]],uint2 gridIdx[[thread_position_in_grid]]
kernel void qkv(MULTI,WEIGHTS){
    if(((groupIdx.y>=control.y)&&st[0].width==1))return; BEGIN uint id=gridIdx.x;
    uint i=id/16;
    float v=mul16<640>(w+l*5570560+i*640,ss[groupIdx.y].r,id%16);
    if(!(id&15)){
        s.qkv[i]=v;
        if(i<1024){RECORD(40*l+7,i,v);}
        else if(i<1280){RECORD(40*l+13,i-1024,v);}
        else {RECORD(40*l+18,i-1280,v);}
    }
}
kernel void output_proj(MULTI,WEIGHTS){
    if(((groupIdx.y>=control.y)&&st[0].width==1))return; BEGIN uint id=gridIdx.x;
    uint i=id/16;
    float v=mul16<1024>(w+l*5570560+983040+i*1024,ss[groupIdx.y].a,id%16);
    if(!(id&15)){
        s.v[i]=v;
        RECORD(40*l+32,i,v);
    }
}
kernel void gate_up(MULTI,WEIGHTS,device const half *table [[buffer(8)]]){
    BEGIN uint id=gridIdx.x;
    uint row=id/32, halfpair=(id/16)%2;
    uint i=row+2048*halfpair;
    float v=mul16<640>(w+l*5570560+1638400+i*640,ss[groupIdx.y].r,id%16);
    float up=simd_shuffle_xor(v,16);
    if(!(id&31)){
        float val=v<=-10.f?0.f:(v>=10.f?v:float(table[as_type<ushort>(half(v))]))*up;
        s.middle[order8(row)]=val;
        RECORD(40*l+38+uint(l==17)*2,row,v);
        RECORD(40*l+39+uint(l==17)*2,row,up);
        RECORD(40*l+40+uint(l==17)*2,row,val);
    }
}
kernel void down_proj(MULTI,WEIGHTS){
    if(((groupIdx.y>=control.y)&&st[0].width==1))return; BEGIN uint id=gridIdx.x;
    uint i=id/16;
    float v=mul16<2048>(w+l*5570560+4259840+i*2048,ss[groupIdx.y].middle,id%16);
    if(!(id&15)){
        s.v[i]=v;
        RECORD(40*l+41+uint(l==17)*2,i,v);
    }
}
kernel void dense(BASE,device const ushort *emb[[buffer(9)]],device float *out[[buffer(10)]],uint id[[thread_position_in_grid]]){
    uint i=id/16;
    float v=0.f;
    for(uint j=id%16;j<640;j+=16)v=fma(expand(emb[i*640+j]),s.x[j],v);
    v+=simd_shuffle_xor(v,8);v+=simd_shuffle_xor(v,4);
    v+=simd_shuffle_xor(v,1);v+=simd_shuffle_xor(v,2);
    if(!(id&15))out[i]=v;
}
kernel void activate_ff(MULTI,device const half *table [[buffer(8)]],uint2 ij [[thread_position_in_grid]]){ BEGIN uint i=ij.x;
    float x=s.ff[i],y=s.ff[i+2048];
    float u=x<=-10.f?0.f:(x>=10.f?x:float(table[as_type<ushort>(half(x))]))*y;
    s.middle[(l==17||s.width<4)?order8(i):i]=u;
    RECORD(40*l+40+uint(l==17)*2,i,u);
}
template<bool ff> inline void postnorm(device State &s,uint l,device float *audit,device const float *nm,threadgroup NormScratch &pool,uint t){
    float b[1];
    for(uint i=0;i<1;i++)b[i]=s.v[t+640*i];
    float sc=rmsAll<640>(b[0],pool,t,s);
    uint base=l*3072+(ff?1920:640);
    uint n=40*l+(ff?43:34)+(l==17?(ff?2:1):0);
    for(uint i=0;i<1;i++){
        uint j=t+640*i;
        float p=b[i]*sc*nm[base+j];
        if(!ff&&l==17){RECORD(713,j,s.v[j]);RECORD(716,j,s.x[j]);}
        RECORD(n,j,p);
        b[i]=p+((s.width==1&&ff)?s.ff[j]:s.x[j]);
        s.x[j]=b[i];
        RECORD(n+1+uint(!ff&&l==17),j,b[i]);
    }
    sc=rmsAll<640>(b[0],pool,t,s);
    for(uint i=0;i<1;i++){
        uint j=t+640*i;
        s.r[(l==17||s.width<4)?order8(j):j]=b[i]*sc*nm[base+(ff?1152:640)+j];
        RECORD(n+3+uint(!ff&&l==17),j,s.r[(l==17||s.width<4)?order8(j):j]);
        if(ff&&l==17)s.x[j]=s.r[(l==17||s.width<4)?order8(j):j];
    }
}
#define NORM(k,ff) kernel void k(MULTI, device const float *nm[[buffer(4)]],COORD){ if(groupIdx.y>=control.y)return; BEGIN threadgroup NormScratch pool;postnorm<ff>(s,l,audit,nm,pool,t);}
NORM(post_attn,false)
NORM(post_ff,true)
inline uint temporal(uint i,uint t){return (i/4)*1024+t*4+i%4;}
inline uint quad_slot(uint i){return (i&~255u)+((i&63)*4)+((i>>6)&3);}
kernel void rotate_qk(MULTI,device const float *nm[[buffer(4)]],device half *kv[[buffer(5)]],device const float2 *rot[[buffer(6)]],COORD){ BEGIN 
    threadgroup NormScratch pool;
    uint i=g*256+t;
    float sc=rmsAll<256>(s.qkv[i],pool,t,s);
    if(t>=128)return;
    float b[2]={s.qkv[i],s.qkv[i+128]};
    uint r=l*3072+2560+uint(g==4)*256+t;
    float a=b[0]*sc*nm[r],d=b[1]*sc*nm[r+128];
    float2 cs=rot[(uint(l%6==5)*256+s.pos)*128+t];
    float x=fma(a,cs.x,-d*cs.y),y=fma(a,cs.y,d*cs.x);
    uint node=l*40+(g==4?16:10), p=g==4?t:i;
    RECORD(node,p,a);RECORD(node,p+128,d);
    RECORD(node+1,p,x);RECORD(node+1,p+128,y);
    if(g==4){
        uint h=l*131072+s.pos*256+t;
        kv[quad_slot(h)]=half(x); kv[quad_slot(h+128)]=half(y);
        kv[l*131072+65536+temporal(s.pos,t)]=half(s.qkv[1280+t]);
        kv[l*131072+65536+temporal(s.pos,t+128)]=half(s.qkv[1280+t+128]);
    }else{
        s.q[quad_slot(i)]=x*.0625f;s.q[quad_slot(i+128)]=y*.0625f;
        RECORD(node+2,p,x*.0625f); RECORD(node+2,p+128,y*.0625f);
    }
}
// Positive x maps to the exact host result expf(-x). A mask and rank
// calculation select the appropriate two-bit exception, if any.
inline float exponential(float x,device const float *lut){
    if(x>=104.f)return 0.f;
    if(x<0x1p-26f)return 1.f;
    constexpr uint start=0x32800000u,stop=0x42800000u;
    uint u=as_type<uint>(x);
    if(u>=stop)return lut[4*((stop-start)>>10)+u-stop];
    uint b=(u-start)>>10;
    uint4 r=((device const uint4*)lut)[b];
    float d=as_type<float>(u&~1023u)-x;
    float p=fma(d,1.f/120.f,1.f/24.f);
    p=fma(d,p,1.f/6.f);
    p=fma(d,p,.5f);
    p=fma(d,p,1.f);
    float hi=as_type<float>(r.x);
    float pred=hi+fma(d*p,hi,as_type<float>(r.y));
    uint flag=1u<<((u>>5)&31u);
    if(!(r.z&flag))return pred;
    uint off=r.w+2u*popcount(r.z&(flag-1u))+((u>>4)&1u);
    uint word=((device const uint*)lut)[off];
    uint diff=(word>>(2*(u&15u)))&3u;
    return as_type<float>(as_type<uint>(pred)+(diff==3u?0xffffffffu:diff));
}
kernel void attention(MULTI,device const half *kv[[buffer(5)]],device const float *lut[[buffer(7)]],COORD){ BEGIN 
    threadgroup float z[256];
    threadgroup float2 ab[256];
    uint n=s.pos+1,lane=t&31;
    kv+=131072*l;
    uint col=t%16;
    float4 q[4];
    for(uint k=0;k<4;k++){
            q[k]=((device const float4*)s.q)[g*64+col+k*16];
    }
    for(uint i=t/16;i<n;i+=16){
        float4 a=0.f;
        for(uint k=0;k<4;k++){
                float4 w=float4(((device const half4*)kv)[i*64+col+k*16]);
            a=fma(q[k],w,a);
        }
        a+=simd_shuffle_xor(a,8);a+=simd_shuffle_xor(a,4);
        a+=simd_shuffle_xor(a,1);a+=simd_shuffle_xor(a,2);
        float2 sum=pair_add(pair_add(float2(a.x,0),float2(a.y,0)),pair_add(float2(a.z,0),float2(a.w,0)));
        float v=sum.x;
        if(!col){z[i]=v;ab[i]=float2(v,0);RECORD(40*l+25,g*256+i,v);}
    }
    SYNC;
    float v=t<n?z[t]:-INFINITY;
    for(ushort d=1;d<32;d*=2){
        float r=simd_shuffle_up(v,d);
        if(lane>=d)v=max(v,r);
    }
    SYNC;
    if(lane==31)z[t/32]=v;
    SYNC;
    float prefix=-INFINITY;
    for(uint j=0;j<8;j++)if(t/32>j)prefix=max(prefix,z[j]);
    float previous=simd_shuffle_up(v,1);
    previous=lane?max(previous,prefix):prefix;
    if(t<n){
        float raw=ab[t].x;
        float e=exponential(abs(raw-previous),lut);
        RECORD(40*l+26,g*256+t,previous);RECORD(40*l+27,g*256+t,e);ab[t]=raw>previous?float2(e,1.f):float2(1.f,e);
    }
    SYNC;
    float out=0.f,den=0.f;
    #pragma unroll 8
    for(uint i=0;i<n;i++){
        float2 w=ab[i];
        out=fma(float(kv[65536+temporal(i,t)]),w.y,out*w.x);
        den=fma(den,w.x,w.y);
    }
    if(t==0){RECORD(40*l+28,g,den);}float value=out*inv(den);
    s.a[s.width>=4?g*256+t:order8(g*256+t)]=value;
    RECORD(40*l+30,g*256+t,value);
}


template<int K,int R,int OP,bool serial,int N>
inline void prompt_matrix(device State *st,device const uint4 *m,uint row,uint pos,uint width){
    device const float4 *x[N];
    float4 v[N];
    for(uint i=0;i<N;i++){
        device State &s=st[min(pos+i,width-1)];
        x[i]=(device const float4*)(OP==1?s.a:(OP==3?s.middle:s.r));
        v[i]=float4(0);
    }
    m+=(row/64)*(K/8)*64+row%64;
    #pragma unroll 4
    for(uint k=0;k<K/8;k++){
        uint4 code=m[k*64];
        float4 a=as_type<float4>(code<<16),b=as_type<float4>(code&0xffff0000u);
        for(uint i=0;i<N;i++){
            float4 u=x[i][2*k],y=x[i][2*k+1];
            if(serial){
                for(uint j=0;j<4;j++)v[i].x=fma(a[j],u[j],v[i].x);
                for(uint j=0;j<4;j++)v[i].x=fma(b[j],y[j],v[i].x);
            }else{
                v[i]=fma(a,u,v[i]);
                v[i]=fma(b,y,v[i]);
            }
        }
    }
    for(uint i=0;i<N;i++)if(pos+i<width){
        device State &s=st[pos+i];
        float y=serial?v[i].x:(v[i].x+v[i].y)+(v[i].z+v[i].w);
        if(OP==0)s.qkv[row]=y;
        if(OP==1||OP==3)s.v[row]=y;
        if(OP==2)s.ff[row]=y;
    }
}
#define PROMPT(name,K,R,OP,offset,serial,N) kernel void name(MULTI,device const uint4 *pw[[buffer(18)]],uint2 xy[[thread_position_in_grid]]){ \
    prompt_matrix<K,R,OP,serial,N>(st,pw+(l*5570560+offset)/8,xy.x,xy.y*N,st[0].width); }
PROMPT(pq4,640,1536,0,0,false,2)
PROMPT(po4,1024,640,1,983040,false,2)
PROMPT(pu4,640,4096,2,1638400,false,2)
PROMPT(pd4,2048,640,3,4259840,false,2)
PROMPT(pq1,640,1536,0,0,true,2)
PROMPT(po1,1024,640,1,983040,true,2)
PROMPT(pu1,640,4096,2,1638400,true,3)
PROMPT(pd1,2048,640,3,4259840,true,2)

// Equivalent of the NEON ggml_v_expf on nonpositive softmax differences.
// The constants and operation ordering follow ggml-cpu/vec.h (MIT).
inline float tile_exp(float x){
    if(x<=-104.f)return 0.f;
    float z=fma(x,0x1.715476p+0f,0x1.8p23f);
    float n=z-0x1.8p23f;
    float b=fma(-n,0x1.7f7d1cp-20f,fma(-n,0x1.62e4p-1f,x));
    float u=b*b;
    float h1=fma(0x1.555e66p-3f,b,0x1.fffdb6p-2f);
    float h2=fma(0x1.0e4020p-7f,b,0x1.573e2ep-5f);
    float j=fma(fma(h2,u,h1),u,0x1.ffffecp-1f*b);
    uint e=as_type<uint>(z)<<23;
    float k=as_type<float>(e+0x3f800000u);
    if(n>=-126.f)return fma(j,k,k);
    float s=as_type<float>(e-0x82000000u);
    return fma(s,j,s)*as_type<float>(0x01000000u);
}
kernel void tile_attention(MULTI,device const half *kv[[buffer(5)]],device const float *lut[[buffer(7)]],COORD){
    BEGIN
    threadgroup float val[128],hi[4],means[32];
    threadgroup float2 params[2];
    uint n=s.pos+1,lane=t%32;
    kv+=131072*l;
    float dotp=0.f;
    if(t<n){
        #pragma unroll 8
        for(uint j=0;j<256;j++)dotp=fma(float(kv[quad_slot(t*256+j)]),s.q[g*256+quad_slot(j)],dotp);
    }else dotp=-INFINITY;
    float m=simd_max(dotp);
    if(t<128&&!lane)hi[t/32]=m;
    SYNC;
    float first=max(hi[0],hi[1]),second=max(first,max(hi[2],hi[3]));
    float e=tile_exp(dotp-(t<64?first:second));
    if(t<128)val[t]=e;
    e+=simd_shuffle_xor(e,1);e+=simd_shuffle_xor(e,2);
    if(t<128&&!(t%4))means[t/4]=e;
    SYNC;
    if(t<32){
        float2 a=float2(means[t],0);
        for(ushort d=1;d<16;d*=2)a=pair_add(a,simd_shuffle_xor(a,d));
        if(!(t%16))params[t/16]=a;
    }
    SYNC;
    float den=params[0].x;
    float out=0.f;
    #pragma unroll 8
    for(uint i=0;i<64;i++)out=fma(float(kv[65536+temporal(i,t)]),val[i],out);
    if(n>64){
        float scale=exponential(second-first,lut);
        out*=scale;
        den=pair_add(float2(den*scale,0.f),params[1]).x;
        #pragma unroll 8
        for(uint i=64;i<128;i++)out=fma(float(kv[65536+temporal(i,t)]),val[i],out);
    }
    s.a[g*256+t]=out*inv(den);
}
template<int K> inline float shared16(device const ushort *w, threadgroup const float *x,uint i){
    float a=0;
    #pragma unroll
    for(uint b=0;b<K/128;b++){
        uint slot=b*16+i;
        uint4 y=((device const uint4*)w)[slot];
        float4 u=as_type<float4>(y<<16),v=as_type<float4>(y&0xffff0000u);
        for(uint h=0;h<4;h++)a=fma(u[h],x[slot*8+h],a);
        for(uint h=0;h<4;h++)a=fma(v[h],x[slot*8+h+4],a);
    }
    a+=simd_shuffle_xor(a,8);
    a+=simd_shuffle_xor(a,4);
    a+=simd_shuffle_xor(a,1);
    a+=simd_shuffle_xor(a,2);
    return a;
}

// Every workgroup needs the same normalized state. Recompute it locally
// before a projection. Group zero alone writes the residual. Read and
// write separate arrays so no other workgroup can see a half-written state.
template<uint offset> inline float rmsWide(float x, threadgroup NormScratch &pool, uint t,device State &s){
    constexpr uint N=640;
    float sq=x*x;
    float2 z=float2(sq,0.f);
    ushort lane=t&31;
    #pragma unroll
    for(ushort band=0;band<2;band++){
        if(band){
            if(!lane)pool.part[t/32+offset]=z;
            SYNC;
            z=lane<(N/32)?pool.part[lane+offset]:float2(0.f);
        }

        float bound=simd_sum(z.x);
        uint exp=clamp(as_type<uint>(bound)>>23,20u,251u);
        float h=as_type<float>((exp+1)<<23);
        float big=(h+z.x)-h,small=(z.x-big)+z.y;

        z=simd_sum(float2(big,small));
        float f=z.x+z.y;z=float2(f,(z.x-f)+z.y);

    }
    float2 p=z;
    constexpr float n=float(N);
    float m=p.x*(1.f/n);
    float r=fma(-m,n,p.x)+p.y;
    float mean=m+r*(1.f/n);
    float err=fma(-mean,n,p.x)+p.y;
    float ulp=abs(as_type<float>(as_type<uint>(mean)+(err>0.f?1u:0xffffffffu))-mean);
    if(.5f*n*ulp-abs(err) <= 2.e-12f*p.x){
        pool.square[t]=as_type<uint>(sq);
        SYNC;
        if(!t)pool.part[0].x=slow_mean(pool.square,N);
        SYNC;
        mean=pool.part[0].x;
        SYNC;
    }
    if(!t && (!(mean>=0.f)||!isfinite(mean)))
        atomic_fetch_or_explicit(&s.issue,1u,memory_order_relaxed);
    return inv(root(mean+1e-6f));
}
template<bool ff> inline void prepare_hidden(device State &s,uint l,threadgroup float *hidden,device const float *nm,uint t,uint group,threadgroup NormScratch &pool){
    uint base=l*3072+(ff?1920:640);
    float saved=ff?s.ff[t]:s.x[t];
    float b=s.v[t];
    float scale=nm[base+t];
    float scaleNext=nm[base+(ff?1152:640)+t];
    float sc=rmsWide<0>(b,pool,t,s);
    float product=(b*sc)*scale;
    b=product+saved;
    if(group==0){if(ff)s.x[t]=b;else s.ff[t]=b;}
    float m=rmsWide<20>(b,pool,t,s);
    hidden[order8(t)]=(b*m)*scaleNext;
    SYNC;
}
kernel void joinedQ(MULTI,WEIGHTS,device const float *nm[[buffer(4)]],COORD){
    if((groupIdx.y>=control.y))return;
    BEGIN uint id=gridIdx.x;
    threadgroup float hidden[640];
    threadgroup NormScratch pool;

    uint i=id/16;
    uint lane=id%16;
    device const uint4 *tile=(device const uint4*)(w+l*5570560+0+min(i,1535u)*640);
    uint4 pack[5];
    #pragma unroll
    for(uint b=0;b<1;b++)pack[b]=tile[b*16+lane];
    prepare_hidden<true>(s,l-1,hidden,nm,t,g,pool);
    if(id>=24576)return;
    float v=0.f;
    #pragma unroll
    for(uint b=0;b<5;b++){
        uint slot=b*16+lane;
        uint4 y=b<1?pack[b]:tile[slot];
        float4 u=as_type<float4>(y<<16),r=as_type<float4>(y&0xffff0000u);
        for(uint h=0;h<4;h++)v=fma(u[h],hidden[slot*8+h],v);
        for(uint h=0;h<4;h++)v=fma(r[h],hidden[slot*8+h+4],v);
    }
    v+=simd_shuffle_xor(v,8);
    v+=simd_shuffle_xor(v,4);
    v+=simd_shuffle_xor(v,1);
    v+=simd_shuffle_xor(v,2);
    if(!(id&15))s.qkv[i]=v;
}
kernel void joinedUp(MULTI,WEIGHTS,device const half *table[[buffer(8)]],device const float *nm[[buffer(4)]],COORD){
    if((groupIdx.y>=control.y))return;
    BEGIN uint id=gridIdx.x;
    threadgroup float hidden[640];
    threadgroup NormScratch pool;

    uint row=id/32, halfpair=(id/16)%2; uint i=row+2048*halfpair;
    uint lane=id%16;
    device const uint4 *tile=(device const uint4*)(w+l*5570560+1638400+min(i,4095u)*640);
    uint4 pack[5];
    #pragma unroll
    for(uint b=0;b<1;b++)pack[b]=tile[b*16+lane];
    prepare_hidden<false>(s,l,hidden,nm,t,g,pool);
    if(id>=65536)return;
    float v=0.f;
    #pragma unroll
    for(uint b=0;b<5;b++){
        uint slot=b*16+lane;
        uint4 y=b<1?pack[b]:tile[slot];
        float4 u=as_type<float4>(y<<16),r=as_type<float4>(y&0xffff0000u);
        for(uint h=0;h<4;h++)v=fma(u[h],hidden[slot*8+h],v);
        for(uint h=0;h<4;h++)v=fma(r[h],hidden[slot*8+h+4],v);
    }
    v+=simd_shuffle_xor(v,8);
    v+=simd_shuffle_xor(v,4);
    v+=simd_shuffle_xor(v,1);
    v+=simd_shuffle_xor(v,2);
    float up=simd_shuffle_xor(v,16);
    if(!(id&31)){
        float val=v<=-10.f?0.f:(v>=10.f?v:float(table[as_type<ushort>(half(v))]))*up;
        s.middle[order8(row)]=val;
    }
}

// The four attention groups see the current key and value directly.
// Only group zero appends them to the cache. Older entries are read-only.
kernel void joinedAtt(MULTI,device const ushort *weight[[buffer(3)]],device uint*outW[[buffer(10)]],device const float *nm[[buffer(4)]],device half *kv[[buffer(5)]],
                     device const float2 *rot[[buffer(6)]],device const float *lut[[buffer(7)]],uint local[[thread_index_in_threadgroup]]){
    if(!control.y)return;
    if(groupIdx.x>=8){
        uint slot=(groupIdx.x-8)*768+local;
        uint v=0;
        weight+=l*5570560+983040;
        #pragma unroll
        for(uint j=slot;j<3276800/32;j+=52*768){
            v^=weight[j*32];
        }
        uint y=simd_xor(v);if(!(slot%32))outW[slot/32]=y;
        return;
    }

    if(groupIdx.x>=4){
        if(control.y<2)return;

    constexpr uint yid=1;
    uint t=local%256;
    device State &s=st[1];uint g=groupIdx.x-4;
    threadgroup float4 queries[64];
    threadgroup half4 keys[64];
    threadgroup half4 key_before[64];
    threadgroup float2 scratch0[24];
    threadgroup uint sqbits[768];
    uint role=local/256;
    uint index=role>0?1024:g*256;
    uint row=role==2?0:yid;
    device State &in=st[row];
    uint rlane=t%128,rr=l*3072+2560+256*uint(role>0)+rlane;
    float2 cs=rot[(uint(l%6==5)*256+in.pos)*128+rlane];
    float qa=in.qkv[index+rlane],qd=in.qkv[index+rlane+128];
    float na=nm[rr],nd=nm[rr+128];
    half value_current=half(s.qkv[1280+t]);
    if(local<256&&!g)kv[l*131072+65536+temporal(s.pos,t)]=value_current;
    float comp=in.qkv[index+t];
    float square=comp*comp;
    float2 acc=float2(square,0.f);
    #pragma unroll
    for(ushort band=0;band<2;band++){
        if(band){
            if(!(t&31)){scratch0[local/32]=acc;}
            SYNC;
            acc=(t&31)<8?scratch0[role*8+(t&31)]:float2(0.f);
        }
        float bound=simd_sum(acc.x);
        uint exp=clamp(as_type<uint>(bound)>>23,20u,251u);
        float h=as_type<float>((exp+1)<<23);
        float big=(h+acc.x)-h,small=(acc.x-big)+acc.y;
        acc=simd_sum(float2(big,small));
        float f=acc.x+acc.y;acc=float2(f,(acc.x-f)+acc.y);
    }
    float mean=acc.x*(1.f/256.f);
    float delta=abs(as_type<float>(as_type<uint>(acc.x)+(acc.y>0.f?1u:0xffffffffu))-acc.x);
    if(!(t&31))sqbits[local/32]=uint(.5f*delta-abs(acc.y)<=2.e-12f*acc.x);
    SYNC;
    uint sl=sqbits[0]|sqbits[8]|sqbits[16];
    if(sl){
        SYNC;
        sqbits[local]=as_type<uint>(square);
        SYNC;
        if(!t)scratch0[role].x=slow_mean(sqbits+role*256,256);
        SYNC;
        mean=scratch0[role].x;
        SYNC;
    }
    if(!t&&(!isfinite(mean)||mean<0.f))atomic_fetch_or_explicit(&s.issue,1u,memory_order_relaxed);
    uint h=l*131072+s.pos*256;
    if(t<128){
        float scale=inv(root(mean+1.e-6f));
        float a=qa*scale*na,d=qd*scale*nd;
        float x=fma(a,cs.x,-d*cs.y),y=fma(a,cs.y,d*cs.x);
        uint i=quad_slot(rlane);
        if(role==1){
            ((threadgroup half*)keys)[i]=half(x);
            ((threadgroup half*)keys)[i+2]=half(y);
            if(!g){kv[h+i]=half(x);kv[h+i+2]=half(y);}
        }else if(role==2){
            ((threadgroup half*)key_before)[i]=half(x);
            ((threadgroup half*)key_before)[i+2]=half(y);
        }else{
            ((threadgroup float*)queries)[i]=x*.0625f;
            ((threadgroup float*)queries)[i+2]=y*.0625f;
        }
    }

    SYNC;
    threadgroup float z[256];
    threadgroup float2 ab[256];
    uint n=s.pos+1,lane=t&31;
    kv+=131072*l;
    uint col=t%16;
    float4 q[4];
    for(uint k=0;k<4;k++){
            q[k]=queries[col+k*16];
    }
    for(uint i=local/16;i<n;i+=48){
        float4 a=0.f;
        for(uint k=0;k<4;k++){
                float4 w=i==s.pos?float4(keys[col+k*16]):yid&&i+1==s.pos?float4(key_before[col+k*16]):float4(((device const half4*)kv)[i*64+col+k*16]);
            a=fma(q[k],w,a);
        }
        a+=simd_shuffle_xor(a,8);a+=simd_shuffle_xor(a,4);
        a+=simd_shuffle_xor(a,1);a+=simd_shuffle_xor(a,2);
        float2 sum=pair_add(pair_add(float2(a.x,0),float2(a.y,0)),pair_add(float2(a.z,0),float2(a.w,0)));
        float v=sum.x;
        if(!col){z[i]=v;ab[i]=float2(v,0);RECORD(40*l+25,g*256+i,v);}
    }
    SYNC;
    float v=local<n?ab[t].x:-INFINITY;
    float top=simd_max(v);
    if(local<256&&!lane)z[t/32]=top;
    #pragma unroll
    for(ushort d=1;d<32;d*=2){
        float r=simd_shuffle_up(v,d);
        if(lane>=d)v=max(v,r);
    }
    float previous=simd_shuffle_up(v,1);
    if(!lane)previous=-INFINITY;
    SYNC;
    #pragma unroll
    for(uint j=0;j<7;j++)if(t/32>j)previous=max(previous,z[j]);
    if(local<n){
        float raw=ab[t].x;
        float e=exponential(abs(raw-previous),lut);
        RECORD(40*l+26,g*256+t,previous);RECORD(40*l+27,g*256+t,e);ab[t]=raw>previous?float2(e,1.f):float2(1.f,e);
    }
    SYNC;
    if(local>=256)return;
    float out=0.f,den=0.f;
    #pragma unroll 3
    for(uint r=0;r<(s.pos-yid)/4;r++){
        half4 v0=((device const half4*)(kv+65536))[(r*256+t)*1+0];
        float2 w0=ab[r*4+0];out=fma(float(v0[0]),w0.y,out*w0.x);den=fma(den,w0.x,w0.y);
        float2 w1=ab[r*4+1];out=fma(float(v0[1]),w1.y,out*w1.x);den=fma(den,w1.x,w1.y);
        float2 w2=ab[r*4+2];out=fma(float(v0[2]),w2.y,out*w2.x);den=fma(den,w2.x,w2.y);
        float2 w3=ab[r*4+3];out=fma(float(v0[3]),w3.y,out*w3.x);den=fma(den,w3.x,w3.y);
    }
    for(uint i=(s.pos-yid)/4*4;i<s.pos-yid;i++){
        float2 w=ab[i];
        out=fma(float(kv[65536+temporal(i,t)]),w.y,out*w.x);
        den=fma(den,w.x,w.y);
    }
    if(yid){
        float2 w=ab[s.pos-1];
        out=fma(float(half(st[0].qkv[1280+t])),w.y,out*w.x);
        den=fma(den,w.x,w.y);
    }
    float2 last=ab[s.pos];
    out=fma(float(value_current),last.y,out*last.x);
    den=fma(den,last.x,last.y);
    if(t==0){RECORD(40*l+28,g,den);}float value=out*inv(den);
    s.a[s.width>=4?g*256+t:order8(g*256+t)]=value;
    RECORD(40*l+30,g*256+t,value);
        return;
    }

    uint t=local%256;
    BEGIN
    threadgroup float4 queries[64];
    threadgroup half4 keys[64];
    threadgroup float4 scratch[8];
    threadgroup uint sqbits[512];
    uint rlane=t%128,rr=l*3072+2560+t,ii=(t<128?g*256:1024)+rlane;
    if(t>=128)rr+=128;
    float2 cs=rot[(uint(l%6==5)*256+s.pos)*128+rlane];
    float qa=s.qkv[ii],qd=s.qkv[ii+128];
    float na=nm[rr],nd=nm[rr+128];
    half value_current=half(s.qkv[1280+t]);
    if(local<256&&!g)kv[l*131072+65536+temporal(s.pos,t)]=value_current;
    float2 comps=float2(s.qkv[g*256+t],s.qkv[1024+t]);
    float2 square=comps*comps;
    float4 z0=float4(square,0.f,0.f);
    #pragma unroll
    for(ushort band=0;band<2;band++){
        if(band){
            if(local<256&&!(t&31))scratch[t/32]=z0;
            SYNC;
            z0=(t&31)<8?scratch[t&31]:float4(0.f);
        }
        float2 bound=simd_sum(z0.xy);
        uint2 exp=clamp(as_type<uint2>(bound)>>23,20u,251u);
        float2 h=as_type<float2>((exp+1)<<23);
        float2 big=(h+z0.xy)-h,small=(z0.xy-big)+z0.zw;
        z0=simd_sum(float4(big,small));
        float2 f=z0.xy+z0.zw;z0=float4(f,(z0.xy-f)+z0.zw);
    }
    float2 mean=z0.xy*(1.f/256.f);
    float2 delta=abs(as_type<float2>(as_type<uint2>(z0.xy)+select(uint2(0xffffffffu),uint2(1u),z0.zw>0.f))-z0.xy);
    if(any(.5f*delta-abs(z0.zw)<=2.e-12f*z0.xy)){
        if(local<256){sqbits[t]=as_type<uint>(square.x);sqbits[256+t]=as_type<uint>(square.y);}
        SYNC;
        if(local==0)scratch[0].xy=float2(slow_mean(sqbits,256),slow_mean(sqbits+256,256));
        SYNC;
        mean=scratch[0].xy;
        SYNC;
    }
    if(!t&&(!all(isfinite(mean))||any(mean<0.f)))atomic_fetch_or_explicit(&s.issue,1u,memory_order_relaxed);
    float sq=inv(root(mean.x+1.e-6f)),sk=inv(root(mean.y+1.e-6f));
    uint h=l*131072+s.pos*256;

    if(local<256){
        float scale=t<128?sq:sk;
        float a=qa*scale*na,d=qd*scale*nd;
        float x=fma(a,cs.x,-d*cs.y),y=fma(a,cs.y,d*cs.x);
        uint i=quad_slot(rlane);
        if(t>=128){
            ((threadgroup half*)keys)[i]=half(x);
            ((threadgroup half*)keys)[i+2]=half(y);
            if(!g){kv[h+i]=half(x);kv[h+i+2]=half(y);}
        }else{
            ((threadgroup float*)queries)[i]=x*.0625f;
            ((threadgroup float*)queries)[i+2]=y*.0625f;
        }
    }
    SYNC;
    threadgroup float z[256];
    threadgroup float2 ab[256];
    uint n=s.pos+1,lane=t&31;
    kv+=131072*l;
    uint col=t%16;
    float4 q[4];
    for(uint k=0;k<4;k++){
            q[k]=queries[col+k*16];
    }
    for(uint i=local/16;i<n;i+=48){
        float4 a=0.f;
        for(uint k=0;k<4;k++){
                float4 w=i==s.pos?float4(keys[col+k*16]):float4(((device const half4*)kv)[i*64+col+k*16]);
            a=fma(q[k],w,a);
        }
        a+=simd_shuffle_xor(a,8);a+=simd_shuffle_xor(a,4);
        a+=simd_shuffle_xor(a,1);a+=simd_shuffle_xor(a,2);
        float2 sum=pair_add(pair_add(float2(a.x,0),float2(a.y,0)),pair_add(float2(a.z,0),float2(a.w,0)));
        float v=sum.x;
        if(!col){z[i]=v;ab[i]=float2(v,0);RECORD(40*l+25,g*256+i,v);}
    }
    SYNC;
    float v=local<n?ab[t].x:-INFINITY;
    float top=simd_max(v);
    if(local<256&&!lane)z[t/32]=top;
    #pragma unroll
    for(ushort d=1;d<32;d*=2){
        float r=simd_shuffle_up(v,d);
        if(lane>=d)v=max(v,r);
    }
    float previous=simd_shuffle_up(v,1);
    if(!lane)previous=-INFINITY;
    SYNC;
    #pragma unroll
    for(uint j=0;j<7;j++)if(t/32>j)previous=max(previous,z[j]);
    if(local<n){
        float raw=ab[t].x;
        float e=exponential(abs(raw-previous),lut);
        RECORD(40*l+26,g*256+t,previous);RECORD(40*l+27,g*256+t,e);ab[t]=raw>previous?float2(e,1.f):float2(1.f,e);
    }
    SYNC;
    if(local>=256)return;
    float out=0.f,den=0.f;
    #pragma unroll 3
    for(uint r=0;r<(s.pos)/4;r++){
        half4 v0=((device const half4*)(kv+65536))[(r*256+t)*1+0];
        float2 w0=ab[r*4+0];out=fma(float(v0[0]),w0.y,out*w0.x);den=fma(den,w0.x,w0.y);
        float2 w1=ab[r*4+1];out=fma(float(v0[1]),w1.y,out*w1.x);den=fma(den,w1.x,w1.y);
        float2 w2=ab[r*4+2];out=fma(float(v0[2]),w2.y,out*w2.x);den=fma(den,w2.x,w2.y);
        float2 w3=ab[r*4+3];out=fma(float(v0[3]),w3.y,out*w3.x);den=fma(den,w3.x,w3.y);
    }
    for(uint i=(s.pos)/4*4;i<s.pos;i++){
        float2 w=ab[i];
        out=fma(float(kv[65536+temporal(i,t)]),w.y,out*w.x);
        den=fma(den,w.x,w.y);
    }
    float2 last=ab[s.pos];
    out=fma(float(value_current),last.y,out*last.x);
    den=fma(den,last.x,last.y);
    if(t==0){RECORD(40*l+28,g,den);}float value=out*inv(den);
    s.a[s.width>=4?g*256+t:order8(g*256+t)]=value;
    RECORD(40*l+30,g*256+t,value);
}
// Scores use the original embedding table.
// Only rejection uses codes. A retained score uses the same FMA reduction
// as every row of the dense control, followed by the same CPU tie rule.
#define VOC 262144
#define DIM 640
#define CAP4 6400.f
#define LEADING 448
#if STAGED
#define HEAD LEADING
#else
#define HEAD DIM
#endif
#define SEEDS 512
struct Frame {
    uint proposal,issue,count,finalists;
    float draw;
    uint slot0,slot1,spare[21];
    uint ids[50];
    float scores[50];
};

#define FORECAST 0.42f
struct Plan {
    uint cursor,active,end,limit,prompt,span,armed,pad;
    uint history[256];
};
kernel void handoff(device Plan &p[[buffer(28)]],uint t[[thread_position_in_grid]]){
    if(!t){
        p.active=1;p.end=min(p.end+p.span,p.limit);p.armed=0;
    }
}
kernel void advance(device State* st[[buffer(0)]],device Frame* frames[[buffer(19)]],
                device Plan &p[[buffer(28)]],device const float*prior[[buffer(29)]],uint t[[thread_position_in_grid]]){
    if(p.active==0u)return;
    uint begin=p.cursor;
    uint first=frames[begin].proposal;
    uint armed=p.armed;
    uint accept=armed&&first==st[1].tok;
    uint idx=begin+accept;
    uint tok=frames[idx].proposal;
    uint h=p.prompt+idx;
    uint next=idx+1;
    uint cap=p.end;
    if(!t){
        frames[begin].spare[0]=armed+accept;
        if(accept)frames[idx].spare[0]=3u;
        p.history[p.prompt+begin]=first;
        if(accept)p.history[h]=tok;
        st[0].tok=tok;
        st[0].pos=h;
        st[0].width=1;
        p.cursor=next;
    }
    if(next+1>=cap){
        if(!t){p.armed=0;p.active=uint(next<cap);}
        return;
    }
    // The printed token is at h. Earlier tokens are available up through h-1.
    threadgroup_barrier(mem_flags::mem_device);
    uint key=0;
    for(uint j=t;j<h;j+=32){
        if(p.history[j]==tok){
            uint len=1;
            while(len<10u&&len<=j&&p.history[j-len]==p.history[h-len])len++;
            key=max(key,len*512+j+1);
        }
    }
    key=simd_max(key);
    if(!t){
        uint length=key/512;
        uint from=key%512;
        uint copy=p.history[from];
        float u=frames[next].draw;
        uint bin=min(7u,uint(u*8.f));
        const device float* a=prior+(tok*8+bin)*3;
        uint big=uint(a[0]);
        float p1=as_type<float>(frames[idx].spare[1]);
        float c=.20f+.108f*min(5.f,float(length))+.07f*(1.f-2.f*u)+.17f*(p1-.5f)-.10f*float(frames[idx].spare[2]>=2u)+.085f*float(copy==big);
        if(from>=p.prompt&&length){
            uint q=from-p.prompt;
            c+=.22f*(as_type<float>(frames[q].spare[1])-.55f)-.08f*float(frames[q].spare[2]>0u);
        }
        if(!length)c=0.f;
        float priorConf=a[1]*.85f+.10f*float(u<.25f)+.03f*float(p1>.7f);
        uint guess=priorConf>c?big:copy;
        bool use=max(c,priorConf)>=FORECAST;
        p.armed=uint(use);p.active=1u+uint(use);
        st[1].pos=h+1;
        st[1].tok=guess;
        st[1].width=1;
    }
}


struct Query {
    float y[DIM],rounding[DIM];
    float4 q[DIM/4];
    float bias,scale,err,norm,pad;
    int twice_bias;
    float guarded[DIM];
    float early;
    int tail;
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
#define PROJ device const ushort *emb[[buffer(27)]]
kernel void transform(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],device State *batchS[[buffer(0)]],device Query *batchU[[buffer(11)]],constant State *batchX[[buffer(20)]],device const float *matrix[[buffer(16)]],uint2 gi[[thread_position_in_grid]]){
    uint y=gp.y;if(y>=plan.active)return;device State &s=batchS[y];device Query &u=batchU[y];constant State &sx=batchX[y];uint i=gi.x;
    uint r=i/32,lane=i%32;
    float v=0.f,b=0.f;
    #pragma unroll
    for(uint j=lane;j<DIM;j+=32){
        float a=matrix[r*DIM+j],x=sx.x[j];
        v=fma(a,x,v);
        b=fma(abs(a),abs(x),b);
    }
    for(uint k=16;k>0;k/=2){
        v+=simd_shuffle_xor(v,k);
        b+=simd_shuffle_xor(b,k);
    }
    if(!lane){
        float err=2.5e-6f*b+1e-15f;
        if(r<DIM){u.y[r]=v;u.rounding[r]=err;}
        else u.guarded[r-DIM]=abs(v)+err;
    }
}
template<bool four,bool guarded=false>
inline void setup_query(device State &s,device Query &u,device Picks &p,device const float *mean,threadgroup float4 *part,uint t){
    float y[DIM/128],ma=0.f;
    for(uint k=0;k<DIM/128;k++){
        uint j=t+128*k;
        y[k]=four?u.y[j]:s.x[j];
        ma=max(ma,abs(y[k]));
    }
    ma=simd_max(ma);
    if(t%32==0)part[t/32].x=ma;
    SYNC;
    ma=max(max(part[0].x,part[1].x),max(part[2].x,part[3].x));
    SYNC;
    // Each absolute nibble sum is at most (DIM/4)*15*CAP4 < 2^24.
    // The 640-wide int8 path is bounded by 40*128*3200 < 2^24.
    const float cap=four?CAP4:3200.f;
    float scale=ma>0?max(ma/cap,1.e-25f):1.f;
    float4 sum=0.f;
    float2 bias=0.f;
    int total=0,part2=0;
    for(uint k=0;k<DIM/128;k++){
        uint j=t+128*k;
        float x=s.x[j],r=clamp(rint(y[k]/scale),-cap,cap);
        ((device float*)u.q)[j]=r;
        if(j<HEAD)total+=int(r);else part2+=int(r);
        float e=abs(fma(-r,scale,y[k]))+(four?u.rounding[j]:0.f);
        float g=guarded?u.guarded[j]:y[k];
        // Two positive-definite error metrics share one projection.
        float weight=STAGED ? mean[DIM+j] : 1.f;
        sum+=float4(g*g,e*e,x*x,weight*g*g);
        if(guarded&&!isfinite(g))atomic_fetch_or_explicit(&s.issue,2u,memory_order_relaxed);
        if(four)bias+=float2(x*mean[j],abs(x*mean[j]));
        if(!isfinite(x)||abs(x)>262144.f||!isfinite(y[k]))atomic_fetch_or_explicit(&s.issue,2u,memory_order_relaxed);
    }
    sum=simd_sum(sum); total=simd_sum(total);part2=simd_sum(part2);bias=simd_sum(bias);
    if(t%32==0){
        part[t/32]=sum;
        part[4+t/32]=float4(bias,float(total),float(part2));
    }
    SYNC;
    if(!t){
        float4 a=(part[0]+part[1])+(part[2]+part[3]);
        float4 b=(part[4]+part[5])+(part[6]+part[7]);
        u.tail=15*int(b.w);
        u.twice_bias=four?15*int(b.z):0;
        u.bias=b.x;
        u.scale=scale*.5f;
        u.err=1.00002f*sqrt(a.y)+1.e-8f;
        u.early=1.00002f*sqrt(a.w)+(guarded?1.e-8f:3.f*u.err);
        u.norm=1.00002f*sqrt(a.x)+(guarded?1.e-8f:u.err);
        u.pad=9.0e-6f*sqrt(a.z)+5.0e-6f*b.y+1.e-6f;
        atomic_store_explicit(&p.count,SEEDS,memory_order_relaxed);
    }
}
#define SETUP(name,four) kernel void name(BASE,QUERY,PICKS,device const float *mean[[buffer(17)]],COORD){threadgroup float4 tmp[8];setup_query<four>(s,u,p,mean,tmp,t);}
kernel void guarded_setup(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],device State *batchS[[buffer(0)]],device Query *batchU[[buffer(11)]],device Picks *batchP[[buffer(12)]],device const float *mean[[buffer(17)]],COORD){
    uint y=gp.y;if(y>=plan.active)return;device State &s=batchS[y];device Query &u=batchU[y];device Picks &p=batchP[y];
    threadgroup float4 tmp[8];
    setup_query<true,true>(s,u,p,mean,tmp,t);
}
SETUP(setup4,true)
SETUP(setup8,false)
// The code for each row is split over 4 SIMD lanes for the nibble bank
// or 16 for int8. The row addresses below match the CPU index exactly.
template<bool four>
inline void bounds(device const uint2 *codes,device const float4 *meta,constant Query &u,
                   device float *center,device float *upper,uint i){
    constexpr uint lanes=four?4:16, words=four?HEAD/16:80;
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
        float radius=(STAGED?u.early:u.norm)*m.y+u.err*m.z+u.pad*(1.f+m.w);
        center[r]=c;
        upper[r]=c+radius*1.00002f+2.e-6f*(abs(value)+abs(u.bias)+1.f);
    }
}
#define BOUNDS(name,four) kernel void name(constant Query &u[[buffer(11)]],SCAN,device const uint2 *codes[[buffer(14)]],device const float4 *meta[[buffer(15)]],uint i[[thread_position_in_grid]]){bounds<four>(codes,meta,u,center,upper,i);}
kernel void scan4(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],constant Query *batchU[[buffer(11)]],SCAN,device const uint2 *codes[[buffer(14)]],device const float4 *meta[[buffer(15)]],uint2 gi[[thread_position_in_grid]]){
    uint y=gp.y;if(y>=plan.active)return;center+=VOC*y;upper+=VOC*y;constant Query &u=batchU[y];uint i=gi.x;
    bounds<true>(codes,meta,u,center,upper,i);
}
BOUNDS(scan8,false)

inline float exact_score(device const ushort *w,device const float *x,uint r,uint l){
    float a=0.f;
    #pragma unroll
    for(uint k=0;k<5;k++){
        uint j=k*128+l;
        uint4 u=((device const uint4*)w)[r*80+k*16+l];
        float4 m=as_type<float4>(u<<16),n=as_type<float4>(u&0xffff0000u);
        for(uint i=0;i<4;i++)a=fma(m[i],x[j+i*16],a);
        for(uint i=0;i<4;i++)a=fma(n[i],x[j+i*16+64],a);
    }
    a+=simd_shuffle_xor(a,8);a+=simd_shuffle_xor(a,4);
    a+=simd_shuffle_xor(a,1);a+=simd_shuffle_xor(a,2);return a;
}
// 512 disjoint groups, four consecutive IDs at each stride of 2048.
// Keep the winning row in each group as a lower-cutoff witness.
// Missing one of the best approximate centers only increases verification.
kernel void nominate(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],device State *batchS[[buffer(0)]],PROJ,device Picks *batchP[[buffer(12)]],SCAN,uint2 gi[[thread_position_in_grid]]){
    uint y=gp.y;if(y>=plan.active)return;device State &s=batchS[y];device Picks &p=batchP[y];center+=VOC*y;upper+=VOC*y;uint gid=gi.x;
    constexpr uint tile=4,ns=4,N=4;
    uint lane=gid%32,r=gid/32;
    float best=-INFINITY;
    uint id=0xffffffffu;
    #pragma unroll
    for(uint b=0;b<N;b++){
        uint col=(b*32+lane)*ns;
        uint j=r*tile+(col%tile)+(col/tile)*(tile*SEEDS);
        if(j>=VOC)continue;
        float4 values=((device float4*)center)[j/ns];
        #pragma unroll
        for(uint t=0;t<ns;t++){
            float x=values[t];
            if(x>best){best=x;id=j+t;}
        }
    }
    float m=simd_max(best);
    uint row=simd_min(best==m?id:0xffffffffu);
#if DENSE_ONLY
    if(!lane){p.ids[r]=row;p.scores[r]=m;}
#else
    if(!lane){upper[row]=-INFINITY;p.ids[r]=row;}
    if(lane<16){
        float exact=exact_score(emb,s.x,row,lane);
        if(!lane)p.scores[r]=exact;
    }
#endif
}
// Bisection retains a lower bound on the 50th seed. No heuristic cut.
kernel void threshold(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],device Picks *batchP[[buffer(12)]],uint t[[thread_index_in_threadgroup]]){
    uint y=gp.y;if(y>=plan.active)return;device Picks &p=batchP[y];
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
#if STAGED
// Each SIMD group makes a bit mask for 32 rows. Four lanes cooperate
// on one tail, up to eight rows at once. Only exact rescoring candidates
// increment the counter. A negative infinite cut requests a full audit.
kernel void refine(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],constant Query *batchU[[buffer(11)]],device Picks *batchP[[buffer(12)]],SCAN,device const uint2 *codes[[buffer(14)]],device const float4 *meta[[buffer(15)]],uint2 gi[[thread_position_in_grid]],uint2 fullSize[[threads_per_grid]]){
    uint y=gp.y;if(y>=plan.active)return;device Picks &p=batchP[y];center+=VOC*y;upper+=VOC*y;constant Query &u=batchU[y];uint i=gi.x;uint width=fullSize.x;
    constexpr uint words=(DIM-HEAD)/16;
    uint lane=i%4,slot=(i%32)/4;
    uint off=i&~31u;
    bool yes=upper[i]>=p.cut;
    uint mask=simd_sum(uint(yes)<<(i&31));
    while(mask){
        uint h=mask;
        #pragma unroll
        for(uint j=0;j<7;j++)if(slot>j)h&=h-1u;
        uint r=off+ctz(h|0x80000000u);
        #pragma unroll
        for(uint j=0;j<8;j++)mask&=mask-1u;
        if(h){
        float a=0.f,b=0.f;
        for(uint j=lane;j<words;j+=4){
            uint2 pair=codes[VOC*(HEAD/16)+r*words+j];
            for(uint h=0;h<2;h++){
                uint o=j*2+h;
                uint k=HEAD/4+(o&~3)*2+(o&3);
                float4 y=float4(as_type<uchar4>(pair[h]));
                float4 high=floor(y*.0625f);
                a+=dot(y-high*16.f,u.q[k]);
                b+=dot(high,u.q[k+4]);
            }
        }
        int acc=int(a+b);
        for(ushort j=2;j>0;j>>=1)acc+=simd_shuffle_xor(acc,j);
        if(!lane){
            float4 m=meta[r];
            float value=float(2*acc-u.tail)*u.scale*m.x;
            float c=center[r];
            float radius=u.norm*((device const float*)meta)[4*VOC+r]+u.err*m.z+u.pad*(1.f+m.w);
            float hi=(c+value)+radius*1.00002f+4.e-6f*(abs(c)+abs(value)+abs(u.bias)+1.f);
            if(p.cut==-INFINITY){upper[r]=min(hi,upper[r]);}
            else if(hi>=p.cut){
                uint start=atomic_fetch_add_explicit(&p.count,1u,memory_order_relaxed);
                p.ids[start]=r;
            }
        }
    }
    }
}
#else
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
#endif
kernel void verify(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],device State *batchS[[buffer(0)]],PROJ,device Picks *batchP[[buffer(12)]],uint2 gi[[thread_position_in_grid]],uint2 fullSize[[threads_per_grid]]){
    uint y=gp.y;if(y>=plan.active)return;device State &s=batchS[y];device Picks &p=batchP[y];uint i=gi.x;uint width=fullSize.x;
    uint n=atomic_load_explicit(&p.count,memory_order_relaxed);
    for(uint r=SEEDS+i/16;r<n;r+=width/16){
        float v=exact_score(emb,s.x,p.ids[r],i%16);
        if(!(i&15))p.scores[r]=v;
    }
}

// Within a command, each new token still depends on the previous one.
// The FP32 draw below is only a proposal. The original CPU float64 sampler
// checks every step before committing it, discarding any divergent suffix.
kernel void join_frame(constant Plan &plan[[buffer(28)]],uint2 gp[[threadgroup_position_in_grid]],device State *batchS[[buffer(0)]],device Picks *batchP[[buffer(12)]],device Frame *frames[[buffer(19)]],uint t[[thread_index_in_threadgroup]]){
    uint y=gp.y;if(y>=plan.active)return;device State &s=batchS[y];device Picks &p=batchP[y];device Frame &frame=frames[plan.cursor+y];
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
            if(!plan.limit){s.tok=2;s.pos+=1;s.width=1;}
        }
        return;
    }
    if(m<=64){
        uint j=t&31,j2=min(j+32,m-1);
        uint c0=code[j],c1=code[j2];
        float v0=candidate[j],v1=candidate[j2];
        #pragma unroll
        for(uint k=0;k<8;k++){
            uint i=t/32+8*k;
            uint idx=code[min(i,m-1)];float val=candidate[min(i,m-1)];
            uint test=uint(v0>val||(v0==val&&c0<idx))+uint(j+32<m&&(v1>val||(v1==val&&c1<idx)));
            uint pos=simd_sum(test);
            if(!j&&i<m&&pos<50){ordered[pos]=idx;sorted[pos]=val;}
        }
    }else if(t<m){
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
    if(t<32){
        float a=mass[t],b=t<18?mass[t+32]:0.f;
        float first=simd_sum(a),total=first+simd_sum(b);
        float threshold=frame.draw*total;
        float left=simd_prefix_inclusive_sum(a),right=first+simd_prefix_inclusive_sum(b);
        uint next=simd_min(left>threshold?t:(t<18&&right>threshold?t+32:49));
        if(t)return;
        uint result=ordered[next];
        frame.issue=atomic_load_explicit(&s.issue,memory_order_relaxed);
        frame.proposal=result;frame.spare[1]=as_type<uint>(1.f/total);frame.spare[2]=next;
        frame.count=n;
        frame.finalists=m;
        if(!plan.limit){s.tok=result;s.pos+=1;s.width=1;}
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

