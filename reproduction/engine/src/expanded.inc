static inline float32x4_t yds_f32(uint16x4_t h);
// Optional prompt-only buffer. Owned by the engine and read-only during evaluation.
typedef struct {
    const void * input;
    const float * expanded;
    int rows, cols;
} expanded_entry_t;
static const expanded_entry_t *yds_table;
static int yds_entries, yds_parts;
GGML_API void yds_prompt_binding(const expanded_entry_t *table, int entries, int parts);
GGML_API void yds_prompt_binding(const expanded_entry_t *table, int entries, int parts) {
    yds_table = table; yds_entries = entries; yds_parts = parts;
}
static const float * yds_cached(const void *s, int rows, int cols) {
    for(int i=0;i<yds_entries;i++) {
        const expanded_entry_t *entry=yds_table+i;
        if(entry->input==s && entry->rows==rows && entry->cols==cols) return entry->expanded;
    }
    return NULL;
}
// Expand and transpose a private panel of eight BF16 rows at a time.
// The source weights stay intact in their original decode format.
static inline void yds_unpack8(const uint16_t *w,float *out,int k,int n) {
    uint16x8_t a[8], b[8], c[8];
    for(int i=0;i<8;i++)a[i]=vld1q_u16(w+i*k);
    for(int i=0;i<8;i+=2){
        b[i]=vzip1q_u16(a[i],a[i+1]);
        b[i+1]=vzip2q_u16(a[i],a[i+1]);
    }
    for(int i=0;i<8;i+=4)for(int j=0;j<2;j++){
        uint32x4_t u=vreinterpretq_u32_u16(b[i+j]),v=vreinterpretq_u32_u16(b[i+2+j]);
        c[i+2*j]=vreinterpretq_u16_u32(vzip1q_u32(u,v));
        c[i+2*j+1]=vreinterpretq_u16_u32(vzip2q_u32(u,v));
    }
    for(int i=0;i<4;i++){
        vst1q_f32(out+(2*i)*n,yds_f32(vget_low_u16(c[i])));
        vst1q_f32(out+(2*i)*n+4,yds_f32(vget_low_u16(c[i+4])));
        vst1q_f32(out+(2*i+1)*n,yds_f32(vget_high_u16(c[i])));
        vst1q_f32(out+(2*i+1)*n+4,yds_f32(vget_high_u16(c[i+4])));
    }
}
