#define D1 80
#define D2 384
#define FIRST 4
#define SECOND 4
#define BLOCK 512
#define TG 1024
#include <metal_stdlib>
using namespace metal;
#define BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
#define VOCAB 262144
#define NUMC (VOCAB / BLOCK * SECOND)
struct Record {
    uint proposal,issue,count,finalists;
    float draw,cut;
    uint slot,spare[21],ids[50];
    float scores[50];
};
struct Sketch { float4 y[(D1+D2)/4]; };
struct Choice {uint row; float score;};
struct State {
    float x[640], r[640], qkv[1536], a[1024], v[640], ff[4096];
    float q[1024],middle[2048];
    uint pos,tok;
    atomic_uint issue;
    uint width,reserved[60];
};
#define SYNC BARRIER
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
kernel void mapping(device const float *nm[[buffer(4)]],uint t[[thread_index_in_threadgroup]],device float4 *saved[[buffer(21)]],device State &s[[buffer(0)]],device Sketch &q[[buffer(11)]],
                device const float4 *m[[buffer(14)]],device Record &rec[[buffer(19)]],uint i[[thread_position_in_grid]]){

    uint row=i/32,lane=i%32;
    threadgroup float hidden[640];
    threadgroup NormScratch pool;
    uint k=t;
    float value=0;
    uint base=17*3072+1920;
    float4 packs[160/32];
    #pragma unroll
    for(uint j=0;j<2;j++)packs[j]=m[min(row,uint(D1+D2-1))*160+j*32+lane];
    if(s.width==1){
        float res=s.ff[k],x=s.v[k];
        float p0=nm[base+k],p1=nm[base+1152+k];
        float u=rmsWide<0>(x,pool,t,s);
        float b=fma(0.f,0.f,(x*u)*p0)+res;
        float v=rmsWide<20>(b,pool,t,s);
        value=(b*v)*p1;
        if(i<640)s.x[k]=value;
    }else value=s.x[k];
    if(i<640)((device float*)saved)[k]=value;
    hidden[t]=value;
    SYNC;
    if(row>=D1+D2)return;
    float sum=0.f;
    #pragma unroll
    for(uint k=lane;k<160;k+=32)sum+=dot(k/32<2?packs[k/32]:m[row*160+k],((threadgroup const float4*)hidden)[k]);
    sum=simd_sum(sum);
    if(!lane)((device float*)q.y)[row]=sum;
}
template<uint K,uint off,uint lanes>
inline float part(device const uint* w, constant Sketch &q,uint r,uint l){
    float a=0.f,b=0.f;
    #pragma unroll
    for(uint j=l;j<K/8;j+=lanes){
        uint x=w[r*(K/8)+j];
        float4 y=float4(as_type<uchar4>(x));
        float4 hi=floor(y*.0625f);
        a+=dot(y-hi*16.f-7.5f,q.y[off/4+2*j]);
        b+=dot(hi-7.5f,q.y[off/4+2*j+1]);
    }
    float sum=a+b;
    for(ushort k=lanes/2;k>0;k/=2)sum+=simd_shuffle_xor(sum,k);
    return sum;
}
kernel void early(device Choice *out[[buffer(10)]],constant Sketch &q[[buffer(11)]],
                  device const uint *first[[buffer(15)]],device const uint *second[[buffer(16)]],
                  uint i[[thread_position_in_grid]]){
    uint t=i%32,base=i-t;
    const uint lanes=32/FIRST;
    uint4 block[3];
    #pragma unroll
    for(uint j=0;j<3;j++)block[j]=((device const uint4*)first)[i/128*3*128+j*128+i%128];
    float4 meta=float4(as_type<half4>(block[2].zw));
    float lo=0.f,hi=0.f;
    #pragma unroll
    for(uint j=0;j<10;j++){
        uint x=block[j/4][j%4];
        float4 y=float4(as_type<uchar4>(x));
        float4 h=floor(y*.0625f);
        lo+=dot(y-127.5f,q.y[2*j]);
        hi+=dot(h-7.5f,q.y[2*j+1]-16.f*q.y[2*j]);
    }
    float val1=(lo+hi)*meta.x;
    float s=val1+meta.z;
    uint slot=t/lanes,sel=0;
    uint key=as_type<uint>(s);
    key=((key ^ (0x80000000u|uint(int(key)>>31)))&~31u)|t;
    #pragma unroll
    for(uint k=0;k<FIRST;k++){
        uint top=simd_max(key);
        if(slot==k)sel=base+(top&31u);
        key*=uint((top&31u)!=t);
    }
    float best=simd_shuffle(val1+meta.w,sel%32);
    float val=part<D2,D1,lanes>(second,q,sel,t%lanes)*simd_shuffle(meta.y,sel%32);
    if(t%lanes==0)out[i/lanes]={sel,best+val};
}
inline float original(device const ushort *w,constant float *x,uint r,uint l){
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
kernel void late(constant float *x[[buffer(0)]],device const ushort*w[[buffer(27)]],
        device const Choice*in[[buffer(10)]],device Choice*dst[[buffer(12)]],
        device const uint*rows[[buffer(13)]],device Record &rec[[buffer(19)]],uint i[[thread_position_in_grid]]){
    constexpr uint count=BLOCK/32*FIRST,runs=(count+31)/32;
    uint g=i/32,l=i%32;

    uint a[runs];
    #pragma unroll
    for(uint b=0;b<runs;b++){
        uint z=l+b*32;
        Choice c=in[g*count+min(z,count-1)];
        uint key=as_type<uint>(c.score);
        a[b]=z<count?(((key^(0x80000000u|uint(int(key)>>31)))&~(BLOCK-1))|(c.row%BLOCK)):0;
    }
    uint next[(SECOND+1)/2];
    #pragma unroll
    for(uint k=0;k<SECOND;k++){
        uint v=a[0];
        #pragma unroll
        for(uint j=1;j<runs;j++)v=max(a[j],v);
        uint top=simd_max(v);
        #pragma unroll
        for(uint b=0;b<runs;b++)if(a[b]==top)a[b]=0;
        if((k%2)==(l/16))next[k/2]=g*BLOCK+top%BLOCK;
    }
    uint rp[SECOND/2];
    #pragma unroll
    for(uint b=0;b<SECOND/2;b++)rp[b]=rows[next[b]];
    #pragma unroll
    for(uint k=0;k<SECOND/2;k++){
        uint r=rp[k];
        float val=original(w,x,r,l%16);
        if(l%16==0)dst[g*SECOND+k*2+l/16]={r,val};
    }
}

kernel void proposal(device State &s[[buffer(0)]],device const Choice *results[[buffer(12)]],device Record&rec[[buffer(19)]],
    uint t[[thread_position_in_grid]],uint size[[threads_per_threadgroup]]){
    threadgroup atomic_uint histogram[256],counter;
    threadgroup uint code[256],ordered[50],maxbin;
    threadgroup float candidate[256],sorted[50];
    if(t<256)atomic_store_explicit(histogram+t,0u,memory_order_relaxed);
    if(t==0){atomic_store_explicit(&counter,0u,memory_order_relaxed);maxbin=0;}
    BARRIER;
    for(uint jj=t;jj<NUMC/SECOND;jj+=size){
        uint j=jj*SECOND;
        uint bin=uint(clamp(int(floor(results[j].score*4.f))+64,0,255));
        atomic_fetch_add_explicit(histogram+bin,1u,memory_order_relaxed);
    }
    BARRIER;
    threadgroup uint bins[8];
    uint v=t<256?atomic_load_explicit(histogram+255-t,memory_order_relaxed):0;
    uint sum=simd_sum(v),prev=simd_prefix_exclusive_sum(v);
    if(t<256&&!(t%32))bins[t/32]=sum;
    BARRIER;
    if(t<256){
        #pragma unroll
        for(uint i=0;i<7;i++)if(t/32>i)prev+=bins[i];
        if(prev<50&&prev+v>=50)maxbin=255-t;
    }
    BARRIER;
    float tau=maxbin?(float(maxbin)-64.f)*(1.f/4.f):-INFINITY;
    #pragma unroll
    for(uint j=t;j<NUMC;j+=TG){
        Choice r=results[j];
        if(r.score>=tau){
            uint k=atomic_fetch_add_explicit(&counter,1,memory_order_relaxed);
            if(k<256){code[k]=r.row;candidate[k]=r.score;}
        }
    }
    BARRIER;
    uint m=atomic_load_explicit(&counter,memory_order_relaxed);
    if(m<50||m>256){
        // The bin is only an accelerator. Rank all short-listed scores on overflow.
        for(uint i=t;i<NUMC;i+=size){
            Choice item=results[i];uint rank=0;
            for(uint j=0;j<NUMC&&rank<50;j++){
                Choice r=results[j];
                rank+=uint(r.score>item.score||(r.score==item.score&&r.row<item.row));
            }
            if(rank<50){ordered[rank]=item.row;sorted[rank]=item.score;}
        }
    }else if(m<=128){
        uint c[4];float v[4];
        #pragma unroll
        for(uint z=0;z<4;z++){
            uint key=min(z*32+(t%32),m-1);
            c[z]=code[key];v[z]=(z*32+t%32<m)?candidate[key]:-INFINITY;
        }
        for(uint k=t/32;k<m;k+=TG/32){
            uint idx=code[k];float val=candidate[k];
            uint test=0;
            #pragma unroll
            for(uint z=0;z<4;z++)test+=uint(v[z]>val||(v[z]==val&&c[z]<idx));
            uint pos=simd_sum(test);
            if(t%32==0&&pos<50){ordered[pos]=idx;sorted[pos]=val;}
        }
    }else if(t<m){
        uint idx=code[t],rank=0;float val=candidate[t];
        for(uint j=0;j<m;j++)rank+=uint(candidate[j]>val||(candidate[j]==val&&code[j]<idx));
        if(rank<50){ordered[rank]=idx;sorted[rank]=val;}
    }
    BARRIER;
    if(t<32){
        float top=sorted[0];
        float a=fast::exp(sorted[t]-top),b=t<18?fast::exp(sorted[t+32]-top):0.f;
        float first=simd_sum(a),total=first+simd_sum(b);
        float threshold=rec.draw*total;
        float left=simd_prefix_inclusive_sum(a),right=first+simd_prefix_inclusive_sum(b);
        uint next=simd_min(left>threshold?t:(t<18&&right>threshold?t+32:49));
        if(t)return;
        uint result=ordered[next];
        rec.issue=0;
        s.tok=result;s.pos++;s.width=1;rec.proposal=result;
        rec.count=NUMC;
        rec.finalists=m;
        rec.cut=sorted[49];
    }
}

