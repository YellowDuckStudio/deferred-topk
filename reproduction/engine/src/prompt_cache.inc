    if(n>=32 && rows>=32 && rows<=3072 && cols<=3072 && rows%32==0 && yds_parts>0){
        int kind=yds_parts/100;
        int steps=MIN(MIN(yds_parts%100,p->nth),rows/32);
        const float *expanded=kind>=2?NULL:yds_cached(s->data,rows,cols);
        if(steps>0 && (expanded || kind>=2)){
            const float *in=x->data;
            float *out=d->data;
            if(p->ith<steps){
                int start=32*((rows/32)*p->ith/steps);
                int end=32*((rows/32)*(p->ith+1)/steps);
                if(kind==0){
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,end-start,cols,1.f,in,cols,
                            expanded+(size_t)start*cols,cols,0.f,out+start,rows);
                }else if(kind==1){
                    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,end-start,cols,1.f,in,cols,
                            expanded+start,rows,0.f,out+start,rows);
                }else{
                    int step=(kind==2)?(end-start):32*(1<<MIN(kind-3,4));
                    const uint16_t *weight=s->data;
                    GGML_ASSERT(p->wsize>=sizeof(float)*(size_t)cols*rows);
                    float *tmp=((float*)p->wdata)+(size_t)start*cols;
                    for(int j=start;j<end;j+=step){
                        int nr=MIN(step,end-j);
                        for(int a=0;a<cols;a+=64)for(int r=0;r<nr;r+=8)for(int l=0;l<64;l+=8)
                            yds_unpack8(weight+(size_t)(j+r)*cols+a+l,tmp+(a+l)*nr+r,cols,nr);
                        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,nr,cols,1.f,in,cols,tmp,nr,0.f,out+j,rows);
                    }
                }
            }
            return true;
        }
    }

