// These paths assume one CPU graph at a time and the pinned Gemma 3 270M shapes.
// Keep K and V in private scratch until the original graph would materialize them.
// This avoids overwriting any live intermediate that shares the graph allocator's storage.
static _Alignas(128) float yds_kv[512];
static bool yds_vec(const struct ggml_tensor * a, int n) {
    return a && a->type==GGML_TYPE_F32 && a->ne[0]==n && ggml_nrows(a)==1 && ggml_is_contiguous(a);
}
static const uint16_t *yds_ready(struct ggml_tensor * a,int n){
    const struct ggml_tensor * w=a->src[0];
    if (a->op!=GGML_OP_MUL_MAT || a->src[2] || !yds_vec(a,n) || !yds_vec(a->src[1],640) ||
        !w || w->type!=GGML_TYPE_BF16 || !ggml_is_contiguous(w) || w->ne[0]!=640 ||
        w->ne[1]!=n || ggml_nrows(w)!=n) return NULL;
    return w->data;
}
static bool yds_rms(const struct ggml_cgraph * graph,int idx) {
    const enum ggml_op ops[2]={GGML_OP_RMS_NORM,GGML_OP_MUL};
    if(!ggml_can_fuse(graph,idx,ops,2)) return false;
    struct ggml_tensor * norm=graph->nodes[idx], * mul=graph->nodes[idx+1];
    const struct ggml_tensor * w=mul->src[0]==norm?mul->src[1]:mul->src[0];
    return norm->type==GGML_TYPE_F32 && mul->type==GGML_TYPE_F32 && w->type==GGML_TYPE_F32 &&
           w->ne[0]==norm->ne[0] && w->nb[0]==4 && (mul->src[0]==norm || mul->src[1]==norm);
}
static bool yds_intersect(const struct ggml_tensor * a,const struct ggml_tensor * b) {
    uintptr_t x=(uintptr_t)a->data,y=(uintptr_t)b->data;
    return x<y+ggml_nbytes(b) && y<x+ggml_nbytes(a);
}
static int yds_fuse(const struct ggml_cgraph * graph,int i,const struct ggml_compute_params * p) {
    struct ggml_tensor * const * t=graph->nodes+i;
    const int left=graph->n_nodes-i;
    if (left>=5 && t[0]->op==GGML_OP_RMS_NORM && yds_vec(t[0],640) &&
        t[2]->op==GGML_OP_ADD && yds_vec(t[2],640) && yds_vec(t[3],640) &&
        yds_rms(graph,i) && yds_rms(graph,i+3)) {
        if (p->ith==0) {
            struct ggml_compute_params serial=*p;
            serial.nth=1;
            ggml_compute_forward_rms_norm_mul_fused(&serial,t[0],t[1]);
            ggml_compute_forward_add(&serial,t[2]);
            ggml_compute_forward_rms_norm_mul_fused(&serial,t[3],t[4]);
        }
        return 4;
    }
    if (t[0]->op!=GGML_OP_MUL_MAT || t[0]->ne[1]!=1) return 0;
    if (left>=3 && t[0]->ne[0]==2048 && t[1]->op==GGML_OP_MUL_MAT &&
        t[2]->op==GGML_OP_GLU && ggml_get_glu_op(t[2])==GGML_GLU_OP_GEGLU &&
        t[2]->src[0]==t[0] && t[2]->src[1]==t[1] && t[0]->src[1]==t[1]->src[1] && yds_vec(t[2],2048)) {
        const uint16_t * g=yds_ready(t[0],2048), * u=yds_ready(t[1],2048);
        if(!g || !u || yds_intersect(t[0],t[1]) || yds_intersect(t[0],t[0]->src[1]) ||
           yds_intersect(t[1],t[0]->src[1]) || yds_intersect(t[2],t[0]) || yds_intersect(t[2],t[1])) return 0;
        const int lo=4*(512*p->ith/p->nth),hi=4*(512*(p->ith+1)/p->nth);
        const float * x=t[0]->src[1]->data;
        float * a=t[0]->data,* b=t[1]->data,* y=t[2]->data;
        yds_rows(g,x,a,640,lo,hi);
        yds_rows(u,x,b,640,lo,hi);
        if (yds_intersect(t[2],t[0]->src[1])) ggml_barrier(p->threadpool);
        ggml_vec_geglu_f32(hi-lo,y+lo,a+lo,b+lo);
        return 2;
    }
    if (yds_mode>=3 && left>=12 && t[0]->ne[0]==1024 && t[1]->op==GGML_OP_RESHAPE &&
        t[4]->op==GGML_OP_ROPE && t[5]->op==GGML_OP_SCALE && t[6]->op==GGML_OP_MUL_MAT &&
        t[7]->op==GGML_OP_RESHAPE && t[10]->op==GGML_OP_ROPE && t[11]->op==GGML_OP_MUL_MAT &&
        t[0]->src[1]==t[6]->src[1] && t[0]->src[1]==t[11]->src[1] &&
        yds_rms(graph,i+2) && yds_rms(graph,i+8)) {
        const uint16_t * q=yds_ready(t[0],1024), * k=yds_ready(t[6],256), * v=yds_ready(t[11],256);
        if(!q || !k || !v || yds_intersect(t[0],t[0]->src[1]))return 0;
        const int lo=4*(384*p->ith/p->nth),hi=4*(384*(p->ith+1)/p->nth);
        const float * x=t[0]->src[1]->data;
        if (lo<1024)yds_rows(q,x,t[0]->data,640,lo,MIN(hi,1024));
        if (hi>1024 && lo<1280)yds_rows(k,x,yds_kv,640,MAX(lo,1024)-1024,MIN(hi,1280)-1024);
        if (hi>1280)yds_rows(v,x,yds_kv+256,640,MAX(lo,1280)-1280,hi-1280);
        ggml_barrier(p->threadpool);
        if (p->ith==0) {
            struct ggml_compute_params serial=*p;
            serial.nth=1;
            ggml_compute_forward_rms_norm_mul_fused(&serial,t[2],t[3]);
            ggml_compute_forward_rope(&serial,t[4]);
            ggml_compute_forward_scale(&serial,t[5]);
            memcpy(t[6]->data,yds_kv,256*sizeof(float));
            ggml_compute_forward_rms_norm_mul_fused(&serial,t[8],t[9]);
            ggml_compute_forward_rope(&serial,t[10]);
            memcpy(t[11]->data,yds_kv+256,256*sizeof(float));
        }
        return 11;
    }
    return 0;
}
