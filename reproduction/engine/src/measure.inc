// Isolate the output layer on saved hidden states. The timed path and
// the diagnostic path use the exact same pipelines and shared buffers.
extern "C" int yds_eval_head(GemmaGpu *obj,const float *x,unsigned n,unsigned prefix,uint64_t *time){
    @autoreleasepool {
        if(n==0||n>128||!obj->bits||prefix<1||prefix>9)return -1;
        for(unsigned i=0;i<n;i++){
            memcpy(obj->s[i].x,x+640*i,640*4);
            obj->s[i].pos=0;obj->s[i].issue=0;obj->s[i].width=1;
        }
        // The diagnostic cutoff forces every row through the second bound.
        // This returns min(U_first,U_full) without dropping nominees.
        if(prefix==9){
            if(!obj->staged||n!=1)return -3;
            ((Picks*)obj->picks.contents)->cut=-INFINITY;
        }
        auto cb=[obj->queue commandBuffer];
        auto ce=[cb computeCommandEncoder];
        unsigned layer=0;
        [ce setBytes:&layer length:4 atIndex:1];[ce setBuffer:obj->audit offset:0 atIndex:2];
        [ce setBuffer:obj->emb offset:0 atIndex:9];
        [ce setBuffer:obj->logits offset:0 atIndex:10];
        [ce setBuffer:obj->query offset:0 atIndex:11];[ce setBuffer:obj->picks offset:0 atIndex:12];
        [ce setBuffer:obj->upper offset:0 atIndex:13];[ce setBuffer:obj->codes offset:0 atIndex:14];
        [ce setBuffer:obj->meta offset:0 atIndex:15];[ce setBuffer:obj->matrix offset:0 atIndex:16];
        [ce setBuffer:obj->mean offset:0 atIndex:17];
        if(obj->rep)[ce setBuffer:obj->rep offset:0 atIndex:27];
        auto dispatch=[&](Pipe p,unsigned size,unsigned group=128){
            [ce setComputePipelineState:p];
            [ce dispatchThreadgroups:MTLSizeMake(size/group,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
        };
        int bits=obj->bits;
        for(unsigned i=0;i<n;i++){
            [ce setBuffer:obj->state offset:i*sizeof(GemmaState) atIndex:0];
            [ce setBuffer:obj->state offset:i*sizeof(GemmaState) atIndex:20];
            [ce setBuffer:obj->frames offset:i*512 atIndex:19];
            if(bits==4)dispatch(obj->transform,(obj->guard?1280:640)*32);
            dispatch(obj->guard?obj->setupG:(bits==4?obj->setup4:obj->setup8),128);
            if(prefix==1)continue;
            dispatch(bits==4?obj->scan4:obj->scan8,262144*(bits==4?4:16),256);
            if(prefix==2)continue;
            if(prefix==9){dispatch(obj->refine,262144,256);continue;}
            if(obj->fast)dispatch(obj->nominate,512*32,128);
            else {dispatch(obj->nominate,262144,256);
                if(prefix==3)continue;
                dispatch(obj->seedScore,1024*16,128);}
            if(prefix==3)continue;
            if(prefix==4)continue;
            dispatch(obj->threshold,32,32);
            if(prefix==5)continue;
            if(!obj->staged)dispatch(obj->compact,262144,256);
            if(obj->staged)dispatch(obj->refine,262144,256);
            if(prefix==6)continue;
            dispatch(obj->verify,(bits==4?(obj->fast?2048:8192):512)*16,128);
            if(prefix==7)continue;
            dispatch(obj->finish,256,256);
        }
        [ce endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)return -2;
        *time=uint64_t((cb.GPUEndTime-cb.GPUStartTime)*1e9);
        return 0;
    }
}
