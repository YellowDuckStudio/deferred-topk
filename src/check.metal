#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define VOCAB 262144
#define CAP 512
#define BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
struct Record {
    uint proposal,issue,count,finalists;
    float draw,cut;
    uint slot,spare[21],ids[50];
    float scores[50];
};
struct Frontier {
    atomic_uint count;
    float threshold;
    uint padding[30];
    uint ids[CAP];
};
// Pack full queries for a row block. Each group owns a different query.
kernel void vstage(device const float *x[[buffer(21)]],device half* packed[[buffer(22)]],
                   device Frontier *lists[[buffer(23)]],device const Record *frames[[buffer(19)]],
                   constant uint &valid[[buffer(26)]],uint row[[threadgroup_position_in_grid]],uint n[[threadgroups_per_grid]],uint t[[thread_index_in_threadgroup]]){
    if(row>=valid){if(!t)lists[row].threshold=INFINITY;for(uint k=t;k<640;k+=128)packed[(k/8)*(n*8)+(row/8)*64+(k%8)*8+row%8]=half(0);return;}
    float norm=0.f;
    for(uint k=t;k<640;k+=128){
        float a=x[row*640+k];
        norm=fma(a,a,norm);
        packed[(k/8)*(n*8)+(row/8)*64+(k%8)*8+row%8]=half(a);
    }
    threadgroup float part[4];
    norm=simd_sum(norm);
    if(!(t%32))part[t/32]=norm;
    BARRIER;
    if(!t){
        float r=sqrt((part[0]+part[1])+(part[2]+part[3]));
        float lo=frames[row].cut;
        lists[row].threshold=(lo-(.0008f*r+.003f))*2048.f;
        atomic_store_explicit(&lists[row].count,((r<=32768.f)&&isfinite(lo))?0:CAP+1,memory_order_relaxed);
    }
}
inline float recompute(device const ushort*w,device const float *x,uint r,uint l){
    float a=0.f;
    #pragma unroll 8
    for(uint j=l;j<640;j+=16)a=fma(as_type<float>(uint(w[r*640+j])<<16),x[j],a);
    a+=simd_shuffle_xor(a,8);a+=simd_shuffle_xor(a,4);
    a+=simd_shuffle_xor(a,1);a+=simd_shuffle_xor(a,2);
    return a;
}
kernel void vfinal(device const ushort*w[[buffer(9)]],device const float*x[[buffer(21)]],
          device Frontier* lists[[buffer(23)]],device Record* frames[[buffer(19)]],
          uint row[[threadgroup_position_in_grid]],uint t[[thread_index_in_threadgroup]],uint size[[threads_per_threadgroup]]){
    device Frontier&p=lists[row];device Record& rec=frames[row];
    uint n=atomic_load_explicit(&p.count,memory_order_relaxed);
    if(n>CAP||n<50){if(t==0)rec.issue|=16;return;}
    threadgroup float vals[CAP];
    threadgroup uint ids[CAP];
    for(uint j=t/16;j<n;j+=size/16){
        uint id=p.ids[j];
        float a=recompute(w,x+row*640,id,t%16);
        if(!(t%16)){ids[j]=id;vals[j]=a;}
    }
    BARRIER;
    if(t==0)rec.finalists=n;
    if(n<=64){
        uint j=t&31,j2=min(j+32,n-1);
        uint c0=ids[j],c1=ids[j2];
        float v0=vals[j],v1=vals[j2];
        for(uint i=t/32;i<n;i+=size/32){
            float a=vals[i];uint id=ids[i];
            uint test=uint(v0>a||(v0==a&&c0<id))+uint(j+32<n&&(v1>a||(v1==a&&c1<id)));
            uint pos=simd_sum(test);
            if(!j&&pos<50){rec.ids[pos]=id;rec.scores[pos]=a;}
        }
    }else{
        for(uint i=t;i<n;i+=size){
            float a=vals[i];uint id=ids[i],rank=0;
            for(uint j=0;j<n;j++)rank+=uint(vals[j]>a||(vals[j]==a&&ids[j]<id));
            if(rank<50){rec.ids[rank]=id;rec.scores[rank]=a;}
        }
    }
}

#define M 4
#define N 1
kernel void vmat1(device const half *a[[buffer(24)]],device const half*b[[buffer(22)]],
                 device Frontier *lists[[buffer(23)]],uint tid[[thread_position_in_grid]]){
    constexpr uint K=640;
    uint base=(tid/32)*8*M;
    simdgroup_float8x8 c[M][N];
    for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)c[i][j]=make_filled_simdgroup_matrix<float,8>(0);
    #pragma unroll 4
    for(uint k=0;k<K/8;k++){
        simdgroup_half8x8 l[M],r[N];
        for(uint i=0;i<M;i++)simdgroup_load(l[i],a+(base+i*8)*K+k*64,8);
        for(uint j=0;j<N;j++)simdgroup_load(r[j],b+k*N*64+j*64,8);
        for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)simdgroup_multiply_accumulate(c[i][j],l[i],r[j],c[i][j]);
    }
    uint col=2*(tid&1u)+4*((tid/8)%2),row=base+((tid/2)%4)+4*((tid/16)%2);
    #pragma unroll
    for(uint j=0;j<N;j++){
        device Frontier* p=lists+8*j+col;
        float2 thresh=float2(p->threshold,p[1].threshold);
        float2 high=float2(-INFINITY);
        #pragma unroll
        for(uint i=0;i<M;i++){
            float2 a=float2(c[i][j].thread_elements()[0],c[i][j].thread_elements()[1]);
            high=max(high,a);
        }
        if(any(high>=thresh)){
            #pragma unroll
            for(uint i=0;i<M;i++){
                #pragma unroll
                for(uint h=0;h<2;h++){
                    float v=c[i][j].thread_elements()[h];
                    if(v>=thresh[h]){
                        uint slot=atomic_fetch_add_explicit(&p[h].count,1u,memory_order_relaxed);
                        if(slot<CAP)p[h].ids[slot]=row+i*8;
                    }
                }
            }
        }
    }
}

#undef M
#undef N

#define M 4
#define N 2
kernel void vmat2(device const half *a[[buffer(24)]],device const half*b[[buffer(22)]],
                 device Frontier *lists[[buffer(23)]],uint tid[[thread_position_in_grid]]){
    constexpr uint K=640;
    uint base=(tid/32)*8*M;
    simdgroup_float8x8 c[M][N];
    for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)c[i][j]=make_filled_simdgroup_matrix<float,8>(0);
    #pragma unroll 4
    for(uint k=0;k<K/8;k++){
        simdgroup_half8x8 l[M],r[N];
        for(uint i=0;i<M;i++)simdgroup_load(l[i],a+(base+i*8)*K+k*64,8);
        for(uint j=0;j<N;j++)simdgroup_load(r[j],b+k*N*64+j*64,8);
        for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)simdgroup_multiply_accumulate(c[i][j],l[i],r[j],c[i][j]);
    }
    uint col=2*(tid&1u)+4*((tid/8)%2),row=base+((tid/2)%4)+4*((tid/16)%2);
    #pragma unroll
    for(uint j=0;j<N;j++){
        device Frontier* p=lists+8*j+col;
        float2 thresh=float2(p->threshold,p[1].threshold);
        float2 high=float2(-INFINITY);
        #pragma unroll
        for(uint i=0;i<M;i++){
            float2 a=float2(c[i][j].thread_elements()[0],c[i][j].thread_elements()[1]);
            high=max(high,a);
        }
        if(any(high>=thresh)){
            #pragma unroll
            for(uint i=0;i<M;i++){
                #pragma unroll
                for(uint h=0;h<2;h++){
                    float v=c[i][j].thread_elements()[h];
                    if(v>=thresh[h]){
                        uint slot=atomic_fetch_add_explicit(&p[h].count,1u,memory_order_relaxed);
                        if(slot<CAP)p[h].ids[slot]=row+i*8;
                    }
                }
            }
        }
    }
}

#undef M
#undef N

#define M 4
#define N 3
kernel void vmat3(device const half *a[[buffer(24)]],device const half*b[[buffer(22)]],
                 device Frontier *lists[[buffer(23)]],uint tid[[thread_position_in_grid]]){
    constexpr uint K=640;
    uint base=(tid/32)*8*M;
    simdgroup_float8x8 c[M][N];
    for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)c[i][j]=make_filled_simdgroup_matrix<float,8>(0);
    #pragma unroll 4
    for(uint k=0;k<K/8;k++){
        simdgroup_half8x8 l[M],r[N];
        for(uint i=0;i<M;i++)simdgroup_load(l[i],a+(base+i*8)*K+k*64,8);
        for(uint j=0;j<N;j++)simdgroup_load(r[j],b+k*N*64+j*64,8);
        for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)simdgroup_multiply_accumulate(c[i][j],l[i],r[j],c[i][j]);
    }
    uint col=2*(tid&1u)+4*((tid/8)%2),row=base+((tid/2)%4)+4*((tid/16)%2);
    #pragma unroll
    for(uint j=0;j<N;j++){
        device Frontier* p=lists+8*j+col;
        float2 thresh=float2(p->threshold,p[1].threshold);
        float2 high=float2(-INFINITY);
        #pragma unroll
        for(uint i=0;i<M;i++){
            float2 a=float2(c[i][j].thread_elements()[0],c[i][j].thread_elements()[1]);
            high=max(high,a);
        }
        if(any(high>=thresh)){
            #pragma unroll
            for(uint i=0;i<M;i++){
                #pragma unroll
                for(uint h=0;h<2;h++){
                    float v=c[i][j].thread_elements()[h];
                    if(v>=thresh[h]){
                        uint slot=atomic_fetch_add_explicit(&p[h].count,1u,memory_order_relaxed);
                        if(slot<CAP)p[h].ids[slot]=row+i*8;
                    }
                }
            }
        }
    }
}

#undef M
#undef N

#define M 4
#define N 4
kernel void vmat4(device const half *a[[buffer(24)]],device const half*b[[buffer(22)]],
                 device Frontier *lists[[buffer(23)]],uint tid[[thread_position_in_grid]]){
    constexpr uint K=640;
    uint base=(tid/32)*8*M;
    simdgroup_float8x8 c[M][N];
    for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)c[i][j]=make_filled_simdgroup_matrix<float,8>(0);
    #pragma unroll 4
    for(uint k=0;k<K/8;k++){
        simdgroup_half8x8 l[M],r[N];
        for(uint i=0;i<M;i++)simdgroup_load(l[i],a+(base+i*8)*K+k*64,8);
        for(uint j=0;j<N;j++)simdgroup_load(r[j],b+k*N*64+j*64,8);
        for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)simdgroup_multiply_accumulate(c[i][j],l[i],r[j],c[i][j]);
    }
    uint col=2*(tid&1u)+4*((tid/8)%2),row=base+((tid/2)%4)+4*((tid/16)%2);
    #pragma unroll
    for(uint j=0;j<N;j++){
        device Frontier* p=lists+8*j+col;
        float2 thresh=float2(p->threshold,p[1].threshold);
        float2 high=float2(-INFINITY);
        #pragma unroll
        for(uint i=0;i<M;i++){
            float2 a=float2(c[i][j].thread_elements()[0],c[i][j].thread_elements()[1]);
            high=max(high,a);
        }
        if(any(high>=thresh)){
            #pragma unroll
            for(uint i=0;i<M;i++){
                #pragma unroll
                for(uint h=0;h<2;h++){
                    float v=c[i][j].thread_elements()[h];
                    if(v>=thresh[h]){
                        uint slot=atomic_fetch_add_explicit(&p[h].count,1u,memory_order_relaxed);
                        if(slot<CAP)p[h].ids[slot]=row+i*8;
                    }
                }
            }
        }
    }
}

#undef M
#undef N

#define M 2
#define N 8
kernel void vmat8(device const half *a[[buffer(24)]],device const half*b[[buffer(22)]],
                 device Frontier *lists[[buffer(23)]],uint tid[[thread_position_in_grid]]){
    constexpr uint K=640;
    uint base=(tid/32)*8*M;
    simdgroup_float8x8 c[M][N];
    for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)c[i][j]=make_filled_simdgroup_matrix<float,8>(0);
    #pragma unroll 4
    for(uint k=0;k<K/8;k++){
        simdgroup_half8x8 l[M],r[N];
        for(uint i=0;i<M;i++)simdgroup_load(l[i],a+(base+i*8)*K+k*64,8);
        for(uint j=0;j<N;j++)simdgroup_load(r[j],b+k*N*64+j*64,8);
        for(uint i=0;i<M;i++)for(uint j=0;j<N;j++)simdgroup_multiply_accumulate(c[i][j],l[i],r[j],c[i][j]);
    }
    uint col=2*(tid&1u)+4*((tid/8)%2),row=base+((tid/2)%4)+4*((tid/16)%2);
    #pragma unroll
    for(uint j=0;j<N;j++){
        device Frontier* p=lists+8*j+col;
        float2 thresh=float2(p->threshold,p[1].threshold);
        float2 high=float2(-INFINITY);
        #pragma unroll
        for(uint i=0;i<M;i++){
            float2 a=float2(c[i][j].thread_elements()[0],c[i][j].thread_elements()[1]);
            high=max(high,a);
        }
        if(any(high>=thresh)){
            #pragma unroll
            for(uint i=0;i<M;i++){
                #pragma unroll
                for(uint h=0;h<2;h++){
                    float v=c[i][j].thread_elements()[h];
                    if(v>=thresh[h]){
                        uint slot=atomic_fetch_add_explicit(&p[h].count,1u,memory_order_relaxed);
                        if(slot<CAP)p[h].ids[slot]=row+i*8;
                    }
                }
            }
        }
    }
}

#undef M
#undef N

// Check the register ordering used by the fused tile test before any requests.
kernel void layout_probe(device const float *src[[buffer(0)]], device float2 *dst[[buffer(1)]],
                         uint t[[thread_position_in_grid]]) {
    simdgroup_float8x8 g;
    simdgroup_load(g,src,8);
    dst[t]=float2(g.thread_elements()[0],g.thread_elements()[1]);
}
