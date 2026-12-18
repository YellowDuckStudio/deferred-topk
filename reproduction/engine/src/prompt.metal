
// The GGML reference has three different prompt reductions. Inputs of 1..3
// positions use the decode kernels. 4..31 use four independent accumulators.
// 32..128 use the sequential SGEMM order. Position selection before the last
// feed-forward projection switches that projection back to the decode order.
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
PROMPT(pq1,640,1536,0,0,true,4)
PROMPT(po1,1024,640,1,983040,true,4)
PROMPT(pu1,640,4096,2,1638400,true,4)
PROMPT(pd1,2048,640,3,4259840,true,4)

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
        for(uint j=0;j<256;j++)dotp=fma(float(kv[t*256+j]),s.q[g*256+j],dotp);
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
    for(uint i=0;i<64;i++)out=fma(float(kv[65536+256*i+t]),val[i],out);
    if(n>64){
        float scale=exponential(second-first,lut);
        out*=scale;
        den=pair_add(float2(den*scale,0.f),params[1]).x;
        #pragma unroll 8
        for(uint i=64;i<128;i++)out=fma(float(kv[65536+256*i+t]),val[i],out);
    }
    s.a[g*256+t]=out*inv(den);
}
