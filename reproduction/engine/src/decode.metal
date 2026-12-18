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
#define MULTI device State *st[[buffer(0)]],constant uint &l[[buffer(1)]],device float *audit[[buffer(2)]],uint2 groupIdx[[threadgroup_position_in_grid]]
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
struct NormScratch { float2 part[4]; uint square[640]; };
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
inline uint order8(uint j);
kernel void embed(MULTI,device const float *nm[[buffer(4)]], device const ushort *emb[[buffer(9)]],COORD){ BEGIN 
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
template<int K> inline float mul16(device const ushort *w, device const float *x,uint i){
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
#define WEIGHTS device const ushort *w[[buffer(3)]],uint2 gridIdx[[thread_position_in_grid]]
kernel void qkv(MULTI,WEIGHTS){ BEGIN uint id=gridIdx.x;
    uint i=id/16;
    float v=mul16<640>(w+l*5570560+i*640,s.r,id%16);
    if(!(id&15)){
        s.qkv[i]=v;
        if(i<1024){RECORD(40*l+7,i,v);}
        else if(i<1280){RECORD(40*l+13,i-1024,v);}
        else {RECORD(40*l+18,i-1280,v);}
    }
}
kernel void output_proj(MULTI,WEIGHTS){ BEGIN uint id=gridIdx.x;
    uint i=id/16;
    float v=mul16<1024>(w+l*5570560+983040+i*1024,s.a,id%16);
    if(!(id&15)){
        s.v[i]=v;
        RECORD(40*l+32,i,v);
    }
}
kernel void gate_up(MULTI,WEIGHTS,device const half *table [[buffer(8)]]){
    BEGIN uint id=gridIdx.x;
    uint row=id/32, halfpair=(id/16)%2;
    uint i=row+2048*halfpair;
    float v=mul16<640>(w+l*5570560+1638400+i*640,s.r,id%16);
    float up=simd_shuffle_xor(v,16);
    if(!(id&31)){
        float val=v<=-10.f?0.f:(v>=10.f?v:float(table[as_type<ushort>(half(v))]))*up;
        s.middle[order8(row)]=val;
        RECORD(40*l+38+uint(l==17)*2,row,v);
        RECORD(40*l+39+uint(l==17)*2,row,up);
        RECORD(40*l+40+uint(l==17)*2,row,val);
    }
}
kernel void down_proj(MULTI,WEIGHTS){ BEGIN uint id=gridIdx.x;
    uint i=id/16;
    float v=mul16<2048>(w+l*5570560+4259840+i*2048,s.middle,id%16);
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
    float b[5];
    for(uint i=0;i<5;i++)b[i]=s.v[t+128*i];
    float sc=rms<5>(b,pool,t,s);
    uint base=l*3072+(ff?1920:640);
    uint n=40*l+(ff?43:34)+(l==17?(ff?2:1):0);
    for(uint i=0;i<5;i++){
        uint j=t+128*i;
        float p=b[i]*sc*nm[base+j];
        if(!ff&&l==17){RECORD(713,j,s.v[j]);RECORD(716,j,s.x[j]);}
        RECORD(n,j,p);
        b[i]=p+s.x[j];
        s.x[j]=b[i];
        RECORD(n+1+uint(!ff&&l==17),j,b[i]);
    }
    sc=rms<5>(b,pool,t,s);
    for(uint i=0;i<5;i++){
        uint j=t+128*i;
        s.r[(l==17||s.width<4)?order8(j):j]=b[i]*sc*nm[base+(ff?1152:640)+j];
        RECORD(n+3+uint(!ff&&l==17),j,s.r[(l==17||s.width<4)?order8(j):j]);
        if(ff&&l==17)s.x[j]=s.r[(l==17||s.width<4)?order8(j):j];
    }
}
#define NORM(k,ff) kernel void k(MULTI, device const float *nm[[buffer(4)]],COORD){ BEGIN threadgroup NormScratch pool;postnorm<ff>(s,l,audit,nm,pool,t);}
NORM(post_attn,false)
NORM(post_ff,true)
kernel void rotate_qk(MULTI,device const float *nm[[buffer(4)]],device half *kv[[buffer(5)]],device const float2 *rot[[buffer(6)]],COORD){ BEGIN 
    threadgroup NormScratch pool;
    uint i=g*256+t;
    float b[2]={s.qkv[i],s.qkv[i+128]};
    float sc=rms<2>(b,pool,t,s);
    uint r=l*3072+2560+uint(g==4)*256+t;
    float a=b[0]*sc*nm[r],d=b[1]*sc*nm[r+128];
    float2 cs=rot[(uint(l%6==5)*256+s.pos)*128+t];
    float x=fma(a,cs.x,-d*cs.y),y=fma(a,cs.y,d*cs.x);
    uint node=l*40+(g==4?16:10), p=g==4?t:i;
    RECORD(node,p,a);RECORD(node,p+128,d);
    RECORD(node+1,p,x);RECORD(node+1,p+128,y);
    if(g==4){
        uint h=l*131072+s.pos*256+t;
        kv[h]=half(x); kv[h+128]=half(y);
        kv[h+65536]=half(s.qkv[1280+t]);
        kv[h+65536+128]=half(s.qkv[1280+t+128]);
    }else{
        s.q[i]=x*.0625f;s.q[i+128]=y*.0625f;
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
        uint u=g*256+col+k*16;
        q[k]=float4(s.q[u],s.q[u+64],s.q[u+128],s.q[u+192]);
    }
    for(uint i=t/16;i<n;i+=16){
        float4 a=0.f;
        for(uint k=0;k<4;k++){
            uint u=i*256+col+k*16;
            float4 w=float4(kv[u],kv[u+64],kv[u+128],kv[u+192]);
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
        out=fma(float(kv[65536+256*i+t]),w.y,out*w.x);
        den=fma(den,w.x,w.y);
    }
    if(t==0){RECORD(40*l+28,g,den);}float value=out*inv(den);
    s.a[s.width>=4?g*256+t:order8(g*256+t)]=value;
    RECORD(40*l+30,g*256+t,value);
}
