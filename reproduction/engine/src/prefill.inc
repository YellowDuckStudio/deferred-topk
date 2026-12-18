// Keep the same Accelerate SGEMM call used by the pinned BLAS backend at 32+ tokens.
// Let the existing ggml workers widen a single BF16 matrix into the graph scratch arena.
    if(n>=32 && rows>=32 && rows<=3072 && cols<=3072){
        const uint16_t *src=s->data;
        const float*in=x->data;
        float *tmp=p->wdata;
        GGML_ASSERT(p->wsize >= (size_t)cols*rows*sizeof(float));
        int a=(rows*p->ith/p->nth)*cols, b=(rows*(p->ith+1)/p->nth)*cols;
        for(int j=a;j<b;j+=8){
            uint16x8_t q=vld1q_u16(src+j);
            vst1q_f32(tmp+j,yds_f32(vget_low_u16(q)));
            vst1q_f32(tmp+j+4,yds_f32(vget_high_u16(q)));
        }
        ggml_barrier(p->threadpool);
        if(p->ith==0)cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,rows,cols,1.0f,in,cols,tmp,cols,0.0f,d->data,rows);
        return true;
    }
