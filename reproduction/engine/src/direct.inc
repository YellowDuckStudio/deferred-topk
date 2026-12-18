// Direct CPU BF16 matrices x FP32 activations. No write to mapped weights.
// The reduction follows ggml's ARM FP32 path in this pinned configuration.
#include <arm_neon.h>
// Opt-in top-k callback. Bind an exact weight pointer and a caller-owned screen
// before inference. This private backend supports one active model at a time.
typedef void (*yds_head_t)(void*,const float*,float*,int,int,int,int,void*,void(*)(void*),int*);
static struct {
    const void* weight;
    void* screen;
    int k,dual;
    int* counts;
    yds_head_t evaluate;
} yds_hook;
static void yds_wait(void *team){ggml_barrier((struct ggml_threadpool*)team);}
GGML_API void yds_bind(const void* weight,void* screen,int k,int dual,int*counts,yds_head_t fn);
GGML_API void yds_bind(const void* weight,void* screen,int k,int dual,int*counts,yds_head_t fn) {
    yds_hook.weight=weight;yds_hook.screen=screen;yds_hook.k=k;
    yds_hook.dual=dual;yds_hook.counts=counts;yds_hook.evaluate=fn;
}

static int yds_mode;
static int yds_layout;
GGML_API void yds_set_layout(int layout);
GGML_API void yds_set_layout(int layout) { yds_layout=layout; }
GGML_API uint64_t yds_configure(int mode);
GGML_API uint64_t yds_configure(int mode) {
    int before=yds_mode;
    yds_mode=mode;
    return before;
}
static inline float yds_reduce(float32x4_t a0,float32x4_t a1,float32x4_t a2,float32x4_t a3) {
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0,a2),vaddq_f32(a1,a3)));
}
static inline float32x4_t yds_f32(uint16x4_t h) {
    return vreinterpretq_f32_u32(vshll_n_u16(h,16));
}
static inline __attribute__((always_inline)) void yds_kernel(
        const uint16_t * restrict w, const float * restrict x,float * restrict y,
        const int cols,const int from,const int to,const int nr,const int ahead) {
    for(int row=from;row<to;row+=nr){
        float32x4_t acc[4][4]={0};
        const uint16_t * r=w+(size_t)row*cols;
        for(int j=0;j<cols;j+=16) {
            float32x4_t v0=vld1q_f32(x+j),v1=vld1q_f32(x+j+4),v2=vld1q_f32(x+j+8),v3=vld1q_f32(x+j+12);
            #pragma clang loop unroll(full)
            for(int k=0;k<nr;k++) {
                const uint16_t * b=r+k*cols+j;
                if(ahead && (j&63)==0 && j+ahead<cols) __builtin_prefetch(b+ahead,0,0);
                uint16x8_t p=vld1q_u16(b),q=vld1q_u16(b+8);
                acc[k][0]=vfmaq_f32(acc[k][0],yds_f32(vget_low_u16(p)),v0);
                acc[k][1]=vfmaq_f32(acc[k][1],yds_f32(vget_high_u16(p)),v1);
                acc[k][2]=vfmaq_f32(acc[k][2],yds_f32(vget_low_u16(q)),v2);
                acc[k][3]=vfmaq_f32(acc[k][3],yds_f32(vget_high_u16(q)),v3);
            }
        }
        #pragma clang loop unroll(full)
        for(int k=0;k<nr;k++) y[row+k]=yds_reduce(acc[k][0],acc[k][1],acc[k][2],acc[k][3]);
    }
}
static inline __attribute__((always_inline)) void yds_stream(
        const uint16_t * restrict w,const float * restrict x,float * restrict y,
        int cols,int from,int to,int lead) {
    const uint16_t *r=w+(size_t)from*cols;
    const uint16_t *end=w+(size_t)to*cols;
    if(lead)for(int j=0;j<lead && j<end-r;j+=64)__builtin_prefetch(r+j,0,0);
    for(int row=from;row<to;row++,r+=cols){
        float32x4_t a={0},b={0},c={0},d={0};
        for(int j=0;j<cols;j+=64){
            if(lead && end-(r+j)>lead)__builtin_prefetch(r+j+lead,0,0);
            #pragma clang loop unroll(full)
            for(int k=0;k<64;k+=16){
                uint16x8_t p=vld1q_u16(r+j+k),q=vld1q_u16(r+j+k+8);
                a=vfmaq_f32(a,yds_f32(vget_low_u16(p)),vld1q_f32(x+j+k));
                b=vfmaq_f32(b,yds_f32(vget_high_u16(p)),vld1q_f32(x+j+k+4));
                c=vfmaq_f32(c,yds_f32(vget_low_u16(q)),vld1q_f32(x+j+k+8));
                d=vfmaq_f32(d,yds_f32(vget_high_u16(q)),vld1q_f32(x+j+k+12));
            }
        }
        y[row]=yds_reduce(a,b,c,d);
    }
}

static inline void yds_rows(const uint16_t * restrict w,const float * restrict x,float * restrict y,
                           const int cols,const int from,const int to) {
    switch(yds_layout) {
    case 1: yds_kernel(w,x,y,cols,from,to,1,0);break;
    case 2: yds_kernel(w,x,y,cols,from,to,2,0);break;
    case 3: yds_kernel(w,x,y,cols,from,to,4,256);break;
    case 4: yds_kernel(w,x,y,cols,from,to,2,384);break;
    case 5: yds_stream(w,x,y,cols,from,to,0);break;
    case 6: yds_stream(w,x,y,cols,from,to,128);break;
    case 7: yds_stream(w,x,y,cols,from,to,256);break;
    case 8: yds_stream(w,x,y,cols,from,to,512);break;
    case 9: yds_stream(w,x,y,cols,from,to,1024);break;
    case 10: yds_stream(w,x,y,cols,from,to,2048);break;
    default:yds_kernel(w,x,y,cols,from,to,4,0);
    }
}
// FP32 llamafile matmul is used when n>=4. It reduces four lanes, one FMA per lane and four columns.
static inline __attribute__((always_inline)) void yds_tile(const uint16_t *restrict w, const float *restrict x,
        float *restrict y, const int cols,const int rows,const int n) {
    float32x4_t a[6][4]={0};
    for(int j=0;j<cols;j+=4) {
        float32x4_t b[4];
        #pragma clang loop unroll(full)
        for(int k=0;k<4;k++) b[k]=yds_f32(vld1_u16(w+k*cols+j));
        #pragma clang loop unroll(full)
        for(int i=0;i<n;i++){
            float32x4_t v=vld1q_f32(x+cols*i+j);
            #pragma clang loop unroll(full)
            for(int k=0;k<4;k++) a[i][k]=vfmaq_f32(a[i][k],b[k],v);
        }
    }
    #pragma clang loop unroll(full)
    for(int i=0;i<n;i++) {
        float32x4_t u=vpaddq_f32(a[i][0],a[i][1]), v=vpaddq_f32(a[i][2],a[i][3]);
        vst1q_f32(y+rows*i,vpaddq_f32(u,v));
    }
}
static void yds_prefill(const uint16_t *restrict w,const float *restrict x,float *restrict y,
                        int cols,int rows,int n,int from,int to) {
    for(int r=from;r<to;r+=4){
        const uint16_t *weight=w+(size_t)cols*r;
        for(int j=0;j<n;j+=6){
            const float *xx=x+j*cols;
            float *yy=y+j*rows+r;
            switch(n-j){
                case 1: yds_tile(weight,xx,yy,cols,rows,1);break;
                case 2: yds_tile(weight,xx,yy,cols,rows,2);break;
                case 3: yds_tile(weight,xx,yy,cols,rows,3);break;
                case 4: yds_tile(weight,xx,yy,cols,rows,4);break;
                case 5: yds_tile(weight,xx,yy,cols,rows,5);break;
                default:yds_tile(weight,xx,yy,cols,rows,6);
            }
        }
    }
}
static inline bool yds_mat(const struct ggml_compute_params * p,struct ggml_tensor * d) {
    const struct ggml_tensor *s=d->src[0], *x=d->src[1];
    if(p->use_ref || d->src[2] || (s->type!=GGML_TYPE_BF16 && s->type!=GGML_TYPE_Q8_0) || x->type!=GGML_TYPE_F32 || d->type!=GGML_TYPE_F32 ||
       x->ne[2]!=1 || x->ne[3]!=1 || s->ne[2]!=1 || s->ne[3]!=1 ||
       !ggml_is_contiguous(s) || !ggml_is_contiguous(x) || !ggml_is_contiguous(d) ||
       (s->ne[0]!=640 && s->ne[0]!=2048 && s->ne[0]!=1024 && s->ne[0]!=3072) ||
       s->ne[1]>262144 || s->ne[1]%4 || x->ne[1]>512) return false;
    const int cols=(int)s->ne[0], rows=(int)s->ne[1], n=(int)x->ne[1], blocks=rows/4;
    if(yds_hook.evaluate && yds_hook.weight==s->data && n==1 && rows>=262144 && p->nth<=192){
        yds_hook.evaluate(yds_hook.screen,x->data,d->data,p->ith,p->nth,yds_hook.k,yds_hook.dual,p->threadpool,yds_wait,yds_hook.counts);
        return true;
    }
    if (s->type!=GGML_TYPE_BF16)return false;
    const int from=4*(blocks*p->ith/p->nth),to=4*(blocks*(p->ith+1)/p->nth);
    const float *a=x->data;
    float *b=d->data;
    if(n>=4) yds_prefill(s->data,a,b,cols,rows,n,from,to);
    else for(int j=0;j<n;j++) yds_rows(s->data,a+j*cols,b+j*rows,cols,from,to);
    return true;
}
