#include <unistd.h>
#include <pthread.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <stdint.h>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>
#include <stdexcept>
#include <string>

struct GemmaState {
    float x[640], r[640],qkv[1536],a[1024],v[640],ff[4096];
    float q[1024],middle[2048];
    uint32_t pos,tok,issue,width,reserved[60];
};
using Pipe=id<MTLComputePipelineState>;
using Buf=id<MTLBuffer>;
using Encoder=id<MTLComputeCommandEncoder>;
static constexpr unsigned WEIGHT_COUNT=5570560*18, NORM_COUNT=3072*18+640, KV_COUNT=18*2*256*256;
static uint32_t as_uint(float x){uint32_t n;memcpy(&n,&x,4);return n;}
static float as_float(uint32_t x){float n;memcpy(&n,&x,4);return n;}
struct Picks {
    uint32_t count;
    float cut;
    uint32_t ids[262144];
    float scores[262144];
};
#include "exp.inc"

struct Wave {
    Pipe early,late,projection,propose,vstage,vfinal,vmat[9];
    Buf factors,first,second,rows,hidden,pack,candidate,halfW;
    unsigned d1,d2,choices,keep,group,num,pw,ew,lw,jw;
};

struct GemmaGpu {
    Wave wave{};
    Buf previous, gate, rep;
    Pipe advanceToken, handoffToken;
    Buf query,picks,upper,codes,meta,matrix,mean;
    Pipe transform,setup4,setup8,scan4,scan8,nominate,seedScore,threshold,compact,verify;
    int bits=0;
    id<MTLCommandBuffer> ready=nil;
    unsigned recorded=0,planned=0;
    Pipe baseQ,baseO,baseU,baseD;
    // One allocation serves sequential runs of either implementation.
    bool fast=false, staged=false;
    bool guard=false;
    bool streamed=false;
    Pipe setupG,refine,joinedQ,joinedUp,joinedAtt;
    Buf pw,frames;
    Pipe finish,denseSeed,denseReset,denseCompact;
    Pipe shortP[4],longP[4],tileAttn;
    int last=0;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Buf state,audit,weights,norms,kv,rot,lut,gelu,emb,logits;
    Pipe first,qkv,output,up,down,postA,postF,geglu,rope,attn,dense;
    GemmaState *s;
    double gpu_s=0.,submit_s=0.;
    Buf alloc(size_t size){
        auto b=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if(!b)throw std::runtime_error("Failed to allocate Metal buffer");
        return b;
    }
    GemmaGpu(const char *filename,bool trace=false){
        device=MTLCreateSystemDefaultDevice();
        if(!device)throw std::runtime_error("Metal device unavailable");
        NSError *err=nil;
        auto src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:filename] encoding:NSUTF8StringEncoding error:&err];
        if(!src)throw std::runtime_error(err.localizedDescription.UTF8String);
        NSString *second=[NSString stringWithContentsOfFile:[[[NSString stringWithUTF8String:filename] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"selector.metal"] encoding:NSUTF8StringEncoding error:&err];
        if(!second)throw std::runtime_error(err.localizedDescription.UTF8String);
        src=[src stringByAppendingFormat:@"\n%@",second];
        NSString *promptSrc=[NSString stringWithContentsOfFile:[[[NSString stringWithUTF8String:filename] stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"prompt.metal"] encoding:NSUTF8StringEncoding error:&err];
        if(!promptSrc)throw std::runtime_error(err.localizedDescription.UTF8String);
        src=[src stringByAppendingFormat:@"\n%@",promptSrc];
        auto opt=[MTLCompileOptions new];
        {
            opt.mathMode=MTLMathModeSafe; opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        }
        opt.preprocessorMacros=@{@"AUDIT":@(int(trace))};
        auto lib=[device newLibraryWithSource:src options:opt error:&err];
        if(!lib)throw std::runtime_error(err.localizedDescription.UTF8String);
        auto pipe=[&](NSString *name)->Pipe{
            id<MTLFunction> f=[lib newFunctionWithName:name];
            if(!f)throw std::runtime_error(name.UTF8String);
            NSError *e=nil;
            auto pl=[device newComputePipelineStateWithFunction:f error:&e];
            if(!pl)throw std::runtime_error(e.localizedDescription.UTF8String);
            if(pl.threadExecutionWidth!=32)throw std::runtime_error("Requires a 32-lane SIMD group");
            return pl;
        };
        setupG=pipe(@"guarded_setup");
        queue=[device newCommandQueue];
        first=pipe(@"embed");qkv=pipe(@"qkv");output=pipe(@"output_proj");up=pipe(@"gate_up");
        down=pipe(@"down_proj");postA=pipe(@"post_attn");postF=pipe(@"post_ff");
        geglu=pipe(@"activate_ff");rope=pipe(@"rotate_qk");attn=pipe(@"attention");dense=pipe(@"dense");
        transform=pipe(@"transform");setup4=pipe(@"setup4");setup8=pipe(@"setup8");scan4=pipe(@"scan4");scan8=pipe(@"scan8");
        nominate=pipe(@"nominate");seedScore=pipe(@"seed_score");threshold=pipe(@"threshold");compact=pipe(@"compact");verify=pipe(@"verify");
        shortP[0]=pipe(@"pq4"); shortP[1]=pipe(@"po4");shortP[2]=pipe(@"pu4");shortP[3]=pipe(@"pd4");
        longP[0]=pipe(@"pq1"); longP[1]=pipe(@"po1");longP[2]=pipe(@"pu1");longP[3]=pipe(@"pd1");
        tileAttn=pipe(@"tile_attention");
        baseQ=qkv;baseO=output;baseU=up;baseD=down;
        state=alloc(sizeof(GemmaState)*132);
        pw=alloc(WEIGHT_COUNT*2);
        frames=alloc(128*512);
        picks=alloc(sizeof(Picks));upper=alloc(262144*4);
        finish=pipe(@"join_frame");denseSeed=pipe(@"dense_seed");denseReset=pipe(@"dense_reset");denseCompact=pipe(@"dense_compact");
        s=(GemmaState*)state.contents;
        audit=alloc(trace?740*2048*4:16);
        weights=alloc(WEIGHT_COUNT*2);
        norms=alloc(NORM_COUNT*4);
        kv=alloc(KV_COUNT*2);
        rot=alloc(2*256*128*8);
        gelu=alloc(65536*2);
        emb=alloc(262144*640*2);
        logits=alloc(262144*4);
        float *r=(float*)rot.contents;
        for(float base: {10000.f,1000000.f}){
            float factor=powf(base,-2.f/256);
            for(int p=0;p<256;p++){
                float theta=p;
                for(int i=0;i<128;i++){
                    *r++=cosf(theta);*r++=sinf(theta);
                    theta*=factor;
                }
            }
        }
        lut=yds_build_exp(device);
    }
    using Export=int(*)(void*,int,void*,void*,void*,void*);
    void index(int b,void *screen,Export copy){
        if(b!=4&&b!=8)throw std::runtime_error("invalid screening mode");
        bits=b;
        query=alloc(12288);
        codes=alloc(262144*640*b/8);meta=alloc(262144*16);
        matrix=alloc(640*640*4);mean=alloc(640*4);
        if(copy(screen,b,codes.contents,meta.contents,matrix.contents,mean.contents))
             throw std::runtime_error("unexpected screen configuration");
    }
    static void pack(const uint16_t *src,uint16_t *dst,size_t count){
        if(count%128)throw std::runtime_error("bad matrix shape");
        dispatch_apply((count+16383)/16384,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t tile){
            for(size_t u=tile*16384;u<std::min(count,(tile+1)*16384);u+=128){
                uint16_t temp[128];
                for(unsigned j=0;j<16;j++)for(unsigned k=0;k<4;k++){
                    temp[j*8+2*k]=src[u+j+16*k];
                    temp[j*8+2*k+1]=src[u+j+16*k+64];
                }
                memcpy(dst+u,temp,sizeof(temp));
            }
        });
    }
    void pack_prompt(int block,const uint16_t *src){
        static const unsigned offsets[]={0,0,0,983040,1638400,1638400,4259840};
        static const unsigned rows[]={1024,256,256,640,2048,2048,640};
        static const unsigned start[]={0,1024,1280,0,0,2048,0};
        static const unsigned cols[]={640,640,640,1024,640,640,2048};
        unsigned b=block%7;
        uint16_t *dst=(uint16_t*)pw.contents+5570560*(block/7)+offsets[b];
        unsigned k=cols[b],base=start[b];
        dispatch_apply(rows[b]/64,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t tile){
            for(unsigned j=0;j<k;j+=8)for(unsigned i=0;i<64;i++){
                auto in=src+(tile*64+i)*k+j;
                auto out=dst+(base+tile*64)*k+j*64+i*8;
                for(int h=0;h<4;h++){out[h*2]=in[h];out[h*2+1]=in[h+4];}
            }
        });
    }
    // Only the graph is prepared ahead of time. Query, position and draw
    // are read when the previous chain has been checked and this one submitted.
    id<MTLCommandBuffer> record(int mode,unsigned length,unsigned steps,unsigned begin=0,bool defer=false,unsigned shift=0,bool check=false){
            auto cb=[queue commandBuffer];
            auto ce=[cb computeCommandEncoder];
            [ce setBuffer:state offset:0 atIndex:0];
            [ce setBuffer:audit offset:0 atIndex:2];
            [ce setBuffer:weights offset:0 atIndex:3];
            [ce setBuffer:norms offset:0 atIndex:4];
            [ce setBuffer:kv offset:0 atIndex:5];
            [ce setBuffer:rot offset:0 atIndex:6];
            [ce setBuffer:lut offset:0 atIndex:7];
            [ce setBuffer:gelu offset:0 atIndex:8];
            [ce setBuffer:emb offset:0 atIndex:9];
            [ce setBuffer:logits offset:0 atIndex:10];
            [ce setBuffer:picks offset:0 atIndex:12];
            [ce setBuffer:upper offset:0 atIndex:13];
            if(bits){
                [ce setBuffer:query offset:0 atIndex:11];

                [ce setBuffer:codes offset:0 atIndex:14];
                [ce setBuffer:meta offset:0 atIndex:15];
                [ce setBuffer:matrix offset:0 atIndex:16];
                [ce setBuffer:mean offset:0 atIndex:17];
            }
            [ce setBuffer:pw offset:0 atIndex:18];
            if(rep)[ce setBuffer:rep offset:0 atIndex:27];
            if(defer&&!advanceToken){
                [ce setBuffer:wave.factors offset:0 atIndex:14];
                [ce setBuffer:wave.first offset:0 atIndex:15];
                [ce setBuffer:wave.second offset:0 atIndex:16];
                [ce setBuffer:wave.rows offset:0 atIndex:13];
            }

            if(advanceToken&&defer){
                [ce setBuffer:gate offset:0 atIndex:28];
                [ce setBuffer:previous offset:0 atIndex:29];
            }else if(advanceToken){
                unsigned fixed[264]={0,length,0,0};
                [ce setBytes:fixed length:sizeof(fixed) atIndex:28];
            }
            unsigned height=length;
            const unsigned nt=128,pt=fast?640:128,rt=fast?256:128;
            if(fast)[ce setBuffer:state offset:0 atIndex:20];
            if(begin){
                [ce setBufferOffset:last*sizeof(GemmaState) atIndex:0];
                [ce setBufferOffset:last*sizeof(GemmaState) atIndex:20];
            }
            bool regularPair=advanceToken&&length==1&&defer;
            auto dispatch=[&](Pipe p,unsigned n,unsigned group=64,unsigned tile=1){
                [ce setComputePipelineState:p];
                [ce dispatchThreadgroups:MTLSizeMake(n/group,(height+tile-1)/tile,1)
                   threadsPerThreadgroup:MTLSizeMake(group,1,1)];
            };
            auto mat=[&](Pipe p,int op,unsigned rows){
                if(height<4){
                    if(fast&&!regularPair&&height>1)p=op==0?baseQ:op==1?baseO:op==2?baseU:baseD;
                    dispatch(p,rows*16,streamed&&length==1&&(op==1||op==3)?160:(fast?256:64));
                }
                else if(height<32)dispatch(shortP[op],rows,streamed?32:64,2);
                else dispatch(longP[op],rows,streamed?32:64,streamed?(op==2?3:2):4);
            };
            // In a cached step, QKV consumes the preceding FF normalization.
            // Gate/up consumes the attention normalization of the same layer.
            const bool fused=length==1&&fast;
            for(unsigned slot=0;slot<std::max(steps,1u);slot++){
            for(unsigned l=0;l<18;l++){
                [ce setBytes:&l length:4 atIndex:1];
                if(regularPair)height=2;
                if(!l)dispatch(first,nt,nt);
                if(fused&&l)dispatch(joinedQ,640*39,640);else mat(qkv,0,1536);
                if(fused){
                    height=1;
                    unsigned group=streamed?768:256;
                    unsigned groups=streamed?(advanceToken?60:56):4;
                    dispatch(joinedAtt,groups*group,group);
                    height=regularPair?2:1;
                }else{
                    dispatch(rope,5*rt,rt);
                    dispatch(height>=64?tileAttn:attn,4*256,256);
                }
                mat(output,1,640);
                if(!regularPair&&l==17&&height>1){
                    [ce setBufferOffset:last*sizeof(GemmaState) atIndex:0];
                    if(fast)[ce setBufferOffset:last*sizeof(GemmaState) atIndex:20];
                    height=1;
                }
                if(!fused)dispatch(postA,pt,pt);
                if(fused)dispatch(joinedUp,640*103,640);else mat(up,2,4096);
                if(height>=4)dispatch(geglu,2048);
                mat(down,3,640);
                // A draft reads the two residuals in the cached projection itself.
                if(!fused||(l==17&&(!defer||advanceToken)))dispatch(postF,pt,pt);
            }
            height=1;
            if(defer&&advanceToken){
                [ce setBuffer:frames offset:0 atIndex:19];
                height=fused?2:1;
                dispatch(transform,1280*32,128);
                dispatch(setupG,128,128);
                dispatch(scan4,262144*4,256);
                dispatch(nominate,512*32,128);
                dispatch(threshold,32,32);
                dispatch(refine,262144,256);
                dispatch(verify,2048*16,128);
                dispatch(finish,256,256);
                height=1;
                dispatch(advanceToken,32,32);
                continue;
            }
            if(defer){
                [ce setBuffer:frames offset:(begin+slot)*512 atIndex:19];
                [ce setBuffer:wave.hidden offset:(shift+slot)*640*4 atIndex:21];
                dispatch(wave.projection,((wave.d1+wave.d2+19)/20)*640,wave.pw);
                dispatch(wave.early,wave.num,wave.ew);
                dispatch(wave.late,(wave.num/wave.group)*32,wave.lw);
                dispatch(wave.propose,wave.jw,wave.jw);
                continue;
            }

            if(mode==16)dispatch(dense,262144*16,fast?256:64);
            if(bits&&mode==bits){
                if(bits==4)dispatch(transform,(guard?1280:640)*32,128);
                dispatch(guard?setupG:(bits==4?setup4:setup8),128,128);
                dispatch(bits==4?scan4:scan8,262144*(bits==4?4:16),256);
                if(fast)dispatch(nominate,512*32,128);
                else {dispatch(nominate,262144,256);dispatch(seedScore,1024*16,128);}
                dispatch(threshold,32,32);
                if(!staged)dispatch(compact,262144,256);
                if(staged)dispatch(refine,262144,256);
                dispatch(verify,(bits==4?(fast?2048:8192):512)*16,128);
            }
            if(steps){
                if(mode==16){
                    if(fast)dispatch(nominate,512*32,128);
                    else {dispatch(nominate,262144,256);dispatch(denseSeed,1024);}
                    dispatch(threshold,32,32);
                    dispatch(denseReset,32,32);
                    dispatch(denseCompact,262144,256);
                }
                [ce setBuffer:frames offset:(begin+slot)*512 atIndex:19];
                dispatch(finish,256,256);
            }
            }
            if(check&&advanceToken)dispatch(handoffToken,32,32);
            if(check&&!advanceToken){
                const unsigned n=shift+steps;
                unsigned tiles=(n+7)/8;
                if(tiles>4)tiles=8;
                const unsigned mult=tiles>4?2:4;
                if(!tiles||n>64||!wave.vmat[tiles])throw std::runtime_error("invalid block");
                [ce setBuffer:frames offset:(begin-shift)*512 atIndex:19];
                [ce setBuffer:wave.hidden offset:0 atIndex:21];
                [ce setBuffer:wave.pack offset:0 atIndex:22];
                [ce setBuffer:wave.candidate offset:0 atIndex:23];
                [ce setBuffer:wave.halfW offset:0 atIndex:24];
                [ce setBytes:&n length:sizeof(n) atIndex:26];
                height=1;
                dispatch(wave.vstage,tiles*8*128,128);
                dispatch(wave.vmat[tiles],262144*4/mult,128);
                dispatch(wave.vfinal,n*512,512);
            }

            [ce endEncoding];
            return cb;
    }
    void run(int token,int pos,int mode,const int *prompt=nullptr,unsigned length=1,unsigned steps=0){
        @autoreleasepool {
            if(token<0||token>=262144||pos<0||pos>=256)throw std::runtime_error("Invalid cached input");
            if(length<1||length>128||pos+length>256||(!prompt&&length>1))throw std::runtime_error("bad prompt size");
            last=length-1;
            for(unsigned i=0;i<length;i++){
                int id=prompt?prompt[i]:token;
                if(id<0||id>=262144)throw std::runtime_error("invalid token id");
                s[i].tok=id;s[i].pos=pos+i;s[i].issue=0;s[i].width=length;
            }
            if(steps>128||pos+steps>256||(length!=1&&steps))throw std::runtime_error("invalid chain");
            auto cb=(steps&&ready&&recorded==steps)?ready:record(mode,length,steps);
            ready=nil;recorded=0;
            [cb commit];
            if(planned){
                ready=record(mode,1,planned);
                recorded=planned;planned=0;
            }
            [cb waitUntilCompleted];
            if(cb.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error(cb.error.localizedDescription.UTF8String);
            gpu_s=cb.GPUEndTime-cb.GPUStartTime;
            for(unsigned j=1;j<length;j++)s[0].issue|=s[j].issue;
        }
    }
};

#include <memory>
using CompactTop=int(*)(const uint32_t*,const float*,int,int,int*,float*);
extern "C" GemmaGpu *yds_gpu_open(const char *filename,int mode,const uint16_t **weights,const float **norms,const uint16_t *emb,const uint16_t *gelu,void *screen,GemmaGpu::Export copy,int trace){
    @autoreleasepool {
        try{
            std::unique_ptr<GemmaGpu> obj(new GemmaGpu(filename,trace));
            unsigned sizes[]={640*1024,640*256,640*256,1024*640,640*2048,640*2048,2048*640};
            size_t offset=0;
            for(int j=0;j<18*7;j++){
                unsigned size=sizes[j%7];
                obj->pack_prompt(j,weights[j]);
                GemmaGpu::pack(weights[j],(uint16_t*)obj->weights.contents+offset,size);
                offset+=size;
            }
            if(offset!=WEIGHT_COUNT)throw std::runtime_error("internal weight size");
            offset=0;
            for(int j=0;j<=18*6;j++){
                unsigned n=(j%6<4?640:256);
                memcpy((float*)obj->norms.contents+offset,norms[j],4*n);offset+=n;
            }
            if(offset!=NORM_COUNT)throw std::runtime_error("internal norm size");
            memcpy(obj->emb.contents,emb,262144*640*2);
            memcpy(obj->gelu.contents,gelu,65536*2);
            if(mode==4||mode==8)obj->index(mode,screen,copy);
            else if(mode!=16)throw std::runtime_error("unknown decoder");
            return obj.release();
        }catch(const std::exception &e){fprintf(stderr,"Gemma GPU setup failed: %s\n",e.what());return nullptr;}
    }
}
extern "C" void yds_gpu_free(GemmaGpu *obj){@autoreleasepool{ delete obj; }}
extern "C" void *yds_gpu_buffer(GemmaGpu *obj,int i){
    if(i==0)return obj->kv.contents;
    if(i==1)return obj->s[obj->last].x;
    if(i==2)return obj->audit.contents;
    if(i==3)return obj->logits.contents;
    if(i==4)return obj->upper.contents;
    if(i==5)return obj->picks.contents;
    if(i==6)return obj->frames.contents;
    return nullptr;
}
extern "C" int yds_gpu_step(GemmaGpu *obj,const int *x,int n,int pos,int *counts,int *idx,float *val,CompactTop pick,uint64_t *device_ns){
    try{
        obj->run(x[0],pos,obj->bits?obj->bits:16,n==1?nullptr:x,n);
        *device_ns+=uint64_t(obj->gpu_s*1.e9);
        if(obj->s->issue)return int(obj->s->issue);
        if(obj->bits){
            auto p=(Picks*)obj->picks.contents;
            int nseed=obj->fast?512:1024;
            if(p->count<nseed||p->count>262144||!std::isfinite(p->cut))return -2;
            if(int rc=pick(p->ids,p->scores,p->count,50,idx,val))return rc-10;
            counts[0]=nseed;counts[1]=p->count-nseed;counts[2]=262144;counts[3]=1;
        }
        return 0;
    }catch(const std::exception &e){fprintf(stderr,"Gemma GPU step failed: %s\n",e.what());return -1;}
}

extern "C" int yds_gpu_chain(GemmaGpu *obj,int token,int pos,int steps,uint64_t *ns){
    if(steps<1||steps>128)return -1;
    try{
        obj->run(token,pos,obj->bits?obj->bits:16,nullptr,1,steps);
        *ns+=uint64_t(obj->gpu_s*1.e9);
        return 0;
    }catch(const std::exception &e){fprintf(stderr,"Gemma GPU chain failed: %s\n",e.what());return -1;}
}
#include "measure.inc"

// Install another 4-bit index without changing the model, queue, decoder or exact weights.
extern "C" GemmaGpu* fork_index(GemmaGpu *g, const void *code, const void *meta,
                                const void *transform, const void *mean, const void *guard, const void *extra, const void *coefficients){
    @autoreleasepool{
        if(!g||g->bits!=4||(extra&&!coefficients))return nullptr;
        std::unique_ptr<GemmaGpu> x(new GemmaGpu(*g));
        x->guard=guard!=nullptr;
        x->staged=extra!=nullptr;
        x->codes=g->alloc(262144*320);x->meta=g->alloc(262144*(extra?20:16));
        x->matrix=g->alloc(640*640*(x->guard?8:4));x->mean=g->alloc(640*(extra?8:4));
        memcpy(x->codes.contents,code,262144*320);memcpy(x->meta.contents,meta,262144*16);
        memcpy(x->matrix.contents,transform,640*640*4);memcpy(x->mean.contents,mean,640*4);
        if(extra){
            memcpy((char*)x->meta.contents+262144*16,extra,262144*4);
            memcpy((float*)x->mean.contents+640,coefficients,640*4);
        }
        if(guard)memcpy((float*)x->matrix.contents+640*640,guard,640*640*4);
        return x.release();
    }
}

extern "C" int yds_upgrade(GemmaGpu *g,const char *code){
    if(!g||g->fast||g->ready)return -3;
    @autoreleasepool{
        auto opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
        opt.preprocessorMacros=@{@"AUDIT":@(0), @"STAGED":@(g->staged?1:0), @"DENSE_ONLY":@(g->bits?0:1)};
        NSError*err=nil;
        auto lib=[g->device newLibraryWithSource:[NSString stringWithUTF8String:code] options:opt error:&err];
        if(!lib){fprintf(stderr,"Compile: %s\n",err.localizedDescription.UTF8String);return -1;}
        auto bind=[&](Pipe __strong&dest, NSString *name){
            id<MTLFunction> fn=[lib newFunctionWithName:name];
            if(!fn)throw std::runtime_error(name.UTF8String);
            auto pl=[g->device newComputePipelineStateWithFunction:fn error:&err];
            if(!pl)throw std::runtime_error(err.localizedDescription.UTF8String);
            if(pl.threadExecutionWidth!=32)throw std::runtime_error("Requires a 32-lane SIMD group");
            dest=pl;
        };
        try {
            bind(g->first,@"embed");bind(g->qkv,@"qkv");bind(g->output,@"output_proj");bind(g->up,@"gate_up");
            bind(g->down,@"down_proj");bind(g->postA,@"post_attn");bind(g->postF,@"post_ff");bind(g->geglu,@"activate_ff");
            bind(g->rope,@"rotate_qk");bind(g->attn,@"attention");bind(g->dense,@"dense");
            bind(g->transform,@"transform");bind(g->setup4,@"setup4");bind(g->setupG,@"guarded_setup");
            bind(g->setup8,@"setup8");bind(g->scan8,@"scan8");
            bind(g->scan4,@"scan4");bind(g->nominate,@"nominate");
            if (!g->bits) {
                bind(g->denseReset,@"dense_reset");
                bind(g->denseCompact,@"dense_compact");
            }
            bind(g->threshold,@"threshold");bind(g->verify,@"verify");bind(g->finish,@"join_frame");
            bind(g->shortP[0],@"pq4");bind(g->shortP[1],@"po4");bind(g->shortP[2],@"pu4");bind(g->shortP[3],@"pd4");
            bind(g->longP[0],@"pq1");bind(g->longP[1],@"po1");bind(g->longP[2],@"pu1");bind(g->longP[3],@"pd1");
            bind(g->tileAttn,@"tile_attention");
            if(g->staged)bind(g->refine,@"refine");
            else bind(g->compact,@"compact");
            bind(g->joinedQ,@"joinedQ");
            bind(g->joinedUp,@"joinedUp");
            bind(g->joinedAtt,@"joinedAtt");
            if([lib newFunctionWithName:@"advance"]){
                bind(g->advanceToken,@"advance");bind(g->handoffToken,@"handoff");
                g->gate=g->alloc(4096);
                g->query=g->alloc(32768);g->logits=g->alloc(262144*8);g->upper=g->alloc(262144*8);
                g->picks=g->alloc(2*sizeof(Picks));
            }
            g->fast=true;
        }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return -2;}
        return 0;
    }
}
// A separate graph shares the same queue, weights, cache and scratch buffers.
// Zero screening bits select the exhaustive vocabulary projection.
extern "C" GemmaGpu* yds_full_copy(GemmaGpu* g){
    if(!g || g->fast || g->ready)return nullptr;
    auto *copy = new GemmaGpu(*g);
    copy->bits=0;
    return copy;
}

extern "C" GemmaGpu* yds_copy(GemmaGpu* g){return new GemmaGpu(*g);}


extern "C" int yds_prepare_next(GemmaGpu* g,int steps){
    if(!g||steps<0||steps>128)return -1;
    g->planned=steps;
    return 0;
}
extern "C" void yds_cancel_pending(GemmaGpu* g){
    @autoreleasepool{g->ready=nil;g->planned=0;g->recorded=0;}
}
extern "C" int yds_fix_key_layout(GemmaGpu* g,int n){
    if(!g||n<1||n>256)return -1;
    auto p=(uint16_t*)g->kv.contents;
    for(int l=0;l<18;l++)for(int i=0;i<n;i++){
        auto r=p+131072*l+256*i;
        uint16_t t[256];
        for(unsigned j=0;j<256;j++)t[(j%64)*4+j/64]=r[j];
        memcpy(r,t,sizeof(t));
    }
    return 0;
}

// Start in the final prompt slot. The queue preserves dependencies between
// the first token and subsequent groups without a host read in the middle.
extern "C" int yds_series(GemmaGpu *g,const int *input,int length,int count,int span,uint64_t *times){
    if(!g||!g->streamed||!g->fast||!input||!times||g->ready||g->planned||
       length<1||length>128||count<1||count>128||span<1||span>128||length+count>256)return -1;
    @autoreleasepool {
        try{
            g->last=length-1;
            if(g->advanceToken){
                auto &u=g->s[g->last+1];u.pos=length-1;u.tok=2;u.width=1;u.issue=0;
            }

            for(int i=0;i<length;i++){
                if(input[i]<0||input[i]>=262144)return -2;
                auto &u=g->s[i];
                u.tok=input[i];u.pos=i;u.width=length;u.issue=0;
            }
            id<MTLCommandBuffer> cmds[128];
            unsigned k=0;
            cmds[k]=g->record(g->bits ? g->bits : 16,length,1);
            [cmds[k] commit];k++;
            for(int start=1; start<count; start+=span){
                cmds[k]=g->record(g->bits ? g->bits : 16,1,std::min(span,count-start),start);
                [cmds[k] commit];k++;
            }
            {
                auto c=cmds[k-1];
                auto end=std::chrono::steady_clock::now()+std::chrono::milliseconds(400);
                while(c.status<MTLCommandBufferStatusCompleted && std::chrono::steady_clock::now()<end){
                    for(unsigned j=0;j<48;j++)asm volatile("yield");
                }
            }
            [cmds[k-1] waitUntilCompleted];
            times[0]=times[1]=0;
            for(unsigned i=0;i<k;i++){
                [cmds[i] waitUntilCompleted];
                if(cmds[i].status!=MTLCommandBufferStatusCompleted)return -3;
                times[i?1:0]+=uint64_t((cmds[i].GPUEndTime-cmds[i].GPUStartTime)*1.e9);
            }
            for(int i=0;i<length;i++)if(g->s[i].issue)return 1;
            return 0;
        }catch(const std::exception &e){fprintf(stderr,"GPU series failure: %s\n",e.what());return -4;}
    }
}

// This entry point pairs the specialized Metal kernels with their launch sizes.
extern "C" int yds_stream_upgrade(GemmaGpu* g,const char* code){
    if(!g||!code||(!g->bits&&!g->rep))return -5;
    int rc=yds_upgrade(g,code);
    if(rc)return rc;
    if(g->joinedAtt.maxTotalThreadsPerThreadgroup<768||
       g->joinedQ.maxTotalThreadsPerThreadgroup<640||
       g->joinedUp.maxTotalThreadsPerThreadgroup<640||
       g->output.maxTotalThreadsPerThreadgroup<160||
       g->down.maxTotalThreadsPerThreadgroup<160)return -6;
    g->streamed=true;
    return 0;
}

static id<MTLLibrary> wave_library(GemmaGpu *g, const char *src){
    auto opt=[MTLCompileOptions new];opt.mathMode=MTLMathModeSafe;
    opt.mathFloatingPointFunctions=MTLMathFloatingPointFunctionsPrecise;
    NSError *err=nil;
    auto lib=[g->device newLibraryWithSource:[NSString stringWithUTF8String:src] options:opt error:&err];
    if(!lib)throw std::runtime_error(err.localizedDescription.UTF8String);
    return lib;
}
static Pipe wave_pipe(GemmaGpu*g,id<MTLLibrary> lib, NSString*name, unsigned need){
    NSError *err=nil;auto f=[lib newFunctionWithName:name];if(!f)throw std::runtime_error(name.UTF8String);
    auto p=[g->device newComputePipelineStateWithFunction:f error:&err];
    if(!p)throw std::runtime_error(err.localizedDescription.UTF8String);
    if(p.maxTotalThreadsPerThreadgroup<need||p.threadExecutionWidth!=32)throw std::runtime_error("unsupported wave size");
    return p;
}
extern "C" int load_wave(GemmaGpu *g,const char *program,const char *check,void **data,const int *cfg){
    if(!g||!g->streamed||g->bits!=4||!program||!check||!cfg||!data)return -1;
    @autoreleasepool{
        try{
            auto &w=g->wave;
            w.d1=cfg[0];w.d2=cfg[1];w.choices=cfg[2];w.keep=cfg[3];w.group=cfg[4];w.num=cfg[5];w.pw=cfg[6];w.ew=cfg[7];w.lw=cfg[8];w.jw=cfg[9];
            if(w.d1!=80 || w.d2!=384 || w.num!=262144 || w.choices!=4 || w.keep!=4 ||
               w.group!=512 || w.pw!=640 || w.ew!=256 || w.lw!=256 || w.jw!=1024 ||
               cfg[10]!=464*640*4 || cfg[11]!=262144*48 ||
               cfg[12]!=262144*192 || cfg[13]!=262144*4)return -2;
            auto lib=wave_library(g,program);
            w.projection=wave_pipe(g,lib,@"mapping",w.pw);
            w.early=wave_pipe(g,lib,@"early",w.ew);
            w.late=wave_pipe(g,lib,@"late",w.lw);
            w.propose=wave_pipe(g,lib,@"proposal",w.jw);
            auto upload=[&](unsigned i, size_t bytes)->Buf{
                if(!bytes||!data[i])throw std::runtime_error("missing array");
                auto b=g->alloc(bytes);memcpy(b.contents,data[i],bytes);return b;
            };
            w.factors=upload(0,cfg[10]);w.first=upload(1,cfg[11]);w.second=upload(2,cfg[12]);
            w.rows=upload(3,cfg[13]);
            if(check){
                auto audit=wave_library(g,check);
                // The fused predicate uses thread_elements. Reject a backend with another order.
                auto probe=wave_pipe(g,audit,@"layout_probe",32);
                auto src=g->alloc(256), probeOut=g->alloc(256);
                for(int j=0;j<64;j++)((float*)src.contents)[j]=j;
                auto cmd=[g->queue commandBuffer];
                auto ce=[cmd computeCommandEncoder];
                [ce setBuffer:src offset:0 atIndex:0];
                [ce setBuffer:probeOut offset:0 atIndex:1];
                [ce setComputePipelineState:probe];
                [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                [ce endEncoding];[cmd commit];[cmd waitUntilCompleted];
                if(cmd.status!=MTLCommandBufferStatusCompleted)throw std::runtime_error("matrix probe failed");
                for(int i=0;i<32;i++)for(int j=0;j<2;j++){
                    int col=2*(i&1)+4*((i/8)%2),row=(i/2)%4+4*(i/16);
                    if(((float*)probeOut.contents)[2*i+j]!=row*8+col+j)
                        throw std::runtime_error("unsupported matrix lane order");
                }
                w.vstage=wave_pipe(g,audit,@"vstage",128);
                w.vfinal=wave_pipe(g,audit,@"vfinal",512);
                for(int i: {1,2,3,4,8})w.vmat[i]=wave_pipe(g,audit,[NSString stringWithFormat:@"vmat%d",i],128);
                w.hidden=g->alloc(128*640*4);
                w.pack=g->alloc(64*640*2);
                w.candidate=g->alloc(64*544*4);
                w.halfW=g->alloc(262144*640*2);
                const uint16_t *b=(const uint16_t *)g->emb.contents;
                __fp16 *dst=(__fp16*)w.halfW.contents;
                std::atomic<int> invalid{0};auto *flag=&invalid;
                dispatch_apply(262144/64,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t block){
                    for(int j=0;j<64;j++){
                        size_t i=block*64+j;double norm=0;
                        for(int k=0;k<640;k++){
                            float v=as_float(uint32_t(b[i*640+k])<<16);
                            norm+=double(v)*v;
                            dst[(i/8)*5120+(k/8)*64+(i%8)*8+(k%8)]=__fp16(v*2048.f);
                        }
                        if(!(norm<1.09))flag->store(1);
                    }
                });
                if(invalid.load())throw std::runtime_error("row norm bound");
            }
            return 0;
        }catch(const std::exception &e){fprintf(stderr,"Wave setup: %s\n",e.what());return -3;}
    }
}
extern "C" int yds_window(GemmaGpu *g,const int *input,int length,int count,int begin,int token,int span,uint64_t *times){
    if(!g||!g->streamed||(!g->advanceToken&&(!g->wave.propose||!g->wave.halfW))||!input||!times||g->ready||g->planned||
       length<1||length>128||count<1||count>128||begin<0||begin>=count||span<1||span>64||length+count>256)return -1;
    @autoreleasepool{
        try{
            g->last=length-1;
            if(g->advanceToken){
                auto &u=g->s[g->last+1];u.pos=length-1;u.tok=2;u.width=1;u.issue=0;
            }

            if(begin==0){
                for(int i=0;i<length;i++){
                    if(input[i]<0||input[i]>=262144)return -2;
                    auto &u=g->s[i];
                    u.tok=input[i];u.pos=i;u.width=length;u.issue=0;
                }
            }else{
                if(token<0||token>=262144)return -2;
                auto &u=g->s[g->last];
                u.tok=token;u.pos=length-1+begin;u.width=1;u.issue=0;
            }
            id<MTLCommandBuffer> cmds[130];
            unsigned k=0;
            if(g->advanceToken){
                if(!g->previous)return -8;
                uint *p=(uint*)g->gate.contents;
                p[0]=begin;p[1]=begin?1:length;p[2]=std::min(begin+span,count);p[3]=count;p[4]=length;p[5]=span;p[6]=0;
                for(int j=0;j<length;j++)p[8+j]=input[j];
                auto *fr=(const uint*)g->frames.contents;
                for(int j=0;j<begin;j++)p[8+length+j]=j==begin-1?token:fr[j*128];
                g->s[length].issue=0;g->s[length].tok=2;g->s[length].pos=0;g->s[length].width=1;
            }
            int step=begin;
            if(!begin){
                cmds[k]=g->record(4,length,1,0,true,0,count==1||span==1);
                [cmds[k] commit];k++;step=1;
            }
            int shift=(!begin&&span>1)?1:0;
            while(step<count){
                int n=std::min(count-step,span-shift);
                cmds[k]=g->record(4,1,n,step,true,shift,true);
                [cmds[k] commit]; k++;
                step+=n;shift=0;
            }
            {
                auto c=cmds[k-1];
                auto end=std::chrono::steady_clock::now()+std::chrono::milliseconds(400);
                while(c.status<MTLCommandBufferStatusCompleted && std::chrono::steady_clock::now()<end){
                    for(unsigned j=0;j<48;j++)asm volatile("yield");
                }
            }
            [cmds[k-1] waitUntilCompleted];
            times[0]=times[1]=0;
            for(unsigned i=0;i<k;i++){
                [cmds[i] waitUntilCompleted];
                if(cmds[i].status!=MTLCommandBufferStatusCompleted)return -3;
                times[i||begin?1:0]+=uint64_t((cmds[i].GPUEndTime-cmds[i].GPUStartTime)*1.e9);
            }
            for(int i=0;i<length;i++)if(g->s[i].issue)return 1;
            if(g->advanceToken&&(g->s[length].issue||((uint*)g->gate.contents)[0]!=(unsigned)count))return 2;
            return 0;
        }catch(const std::exception &e){fprintf(stderr,"GPU window failure: %s\n",e.what());return -4;}
    }
}
extern "C" int yds_pack_head(GemmaGpu *g,GemmaGpu *src){
    @autoreleasepool{
        if(src){if(src->emb!=g->emb||!src->rep)return -1;g->rep=src->rep;return 0;}
        if(g->rep)return 0;
        g->rep=g->alloc(262144*640*2);
        GemmaGpu::pack((const uint16_t*)g->emb.contents,(uint16_t*)g->rep.contents,262144*640);
        return 0;
    }
}

extern "C" void set_prior(GemmaGpu *g,const float* data){
    constexpr size_t bytes=262144*8*3*4;
    g->previous=g->alloc(bytes);
    memcpy(g->previous.contents,data,bytes);
}

extern "C" int request_priority(){
    return pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED,0);
}
