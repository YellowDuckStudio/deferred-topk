// Lossless table of the host's scalar expf for all relevant negative
// FP32 inputs. A short polynomial predicts a result. Setup stores every
// exception, so the Metal decoder recovers the CPU bit pattern.
static inline float yds_exp_predict(float d,float hi,float lo){
    float p=fmaf(d,1.f/120.f,1.f/24.f);
    p=fmaf(d,p,1.f/6.f);
    p=fmaf(d,p,.5f);
    p=fmaf(d,p,1.f);
    return hi+fmaf(d*p,hi,lo);
}
static Buf yds_build_exp(id<MTLDevice>d){
    constexpr uint32_t START=0x32800000u, STOP=0x42800000u, END=0x42d00000u;
    static_assert((STOP-START)%(1024*256)==0);
    constexpr unsigned blocks=(STOP-START)/1024, count=blocks/256;
    struct Range {float hi,lo;uint32_t mask,offset;};
    struct Chunk {std::vector<uint32_t> corrections;bool invalid=false;};
    std::vector<Range> table(blocks);
    std::vector<Chunk> chunks(count);
    Range *rows=table.data();
    Chunk *data=chunks.data();
    dispatch_apply(count,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t part){
        auto &out=data[part].corrections;
        out.reserve(2048);
        for(unsigned k=part*256;k<(part+1)*256;k++){
            const unsigned bits=START+(k<<10);
            float x=as_float(bits);
            double center=exp(-double(x));
            float hi=float(center),lo=float(center-double(hi));
            if(std::abs(lo)<0x1p-126f)lo=0.f; // device may flush subnormal residuals
            Range r={hi,lo,0,uint32_t(out.size())};
            for(unsigned j=0;j<32;j++){
                uint64_t word=0;
                for(unsigned i=0;i<32;i++){
                    float f=as_float(bits+32*j+i);
                    int delta=int(as_uint(expf(-f)))-int(as_uint(yds_exp_predict(x-f,hi,lo)));
                    if(delta< -1||delta>1)data[part].invalid=true;
                    word|=uint64_t(unsigned(delta)&3u)<<(2*i);
                }
                if(word){r.mask|=1u<<j;out.push_back(uint32_t(word));out.push_back(uint32_t(word>>32));}
            }
            rows[k]=r;
        }
    });
    unsigned size=blocks*4+(END-STOP);
    for(auto &chunk:chunks){
        if(chunk.invalid)throw std::runtime_error("host expf outside compact correction range");
        size+=chunk.corrections.size();
    }
    Buf buffer=[d newBufferWithLength:4*size options:MTLResourceStorageModeShared];
    if(!buffer)throw std::runtime_error("cannot allocate expf corrections");
    uint32_t *dest=(uint32_t*)buffer.contents;
    unsigned offset=blocks*4+(END-STOP);
    for(unsigned p=0;p<count;p++){
        for(unsigned k=p*256;k<(p+1)*256;k++)rows[k].offset+=offset;
        auto &c=chunks[p].corrections;
        if(!c.empty())memcpy(dest+offset,c.data(),4*c.size());
        offset+=c.size();
    }
    memcpy(dest,rows,blocks*sizeof(Range));
    // Include all subnormal answers without assuming support for subnormal
    // arithmetic in the polynomial itself.
    for(unsigned j=STOP;j<END;j++)dest[4*blocks+j-STOP]=as_uint(expf(-as_float(j)));
    return buffer;
}
