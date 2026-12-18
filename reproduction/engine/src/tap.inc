// Optional: transfer K,V after the first multi-position call. One active
// context, one sequence, first request positions in physical order.
static uint16_t *yds_kv_dest;
static float *yds_audit_dest;
static int yds_kv_n, yds_kv_layers;
GGML_API void yds_capture(uint16_t *dst, int count, float *audit);
GGML_API void yds_capture(uint16_t *dst, int count, float *audit) {
    yds_kv_dest=dst;yds_kv_n=count;yds_kv_layers=0;yds_audit_dest=audit;
}
GGML_API int yds_captured(void);
GGML_API int yds_captured(void){return yds_kv_layers;}
static void yds_save_kv(const struct ggml_tensor *node) {
    if(!yds_kv_dest || node->op!=GGML_OP_FLASH_ATTN_EXT)return;
    if(yds_kv_layers>=18|| yds_kv_n<1||yds_kv_n>256|| node->src[5]!=NULL){yds_kv_layers=99;return;}
    for(int a=0;a<2;a++){
        const struct ggml_tensor *t=node->src[a+1];
        if(!t||t->type!=GGML_TYPE_F16||t->ne[0]!=256||t->ne[1]<yds_kv_n||
           t->nb[0]!=2||t->nb[1]!=512||t->ne[2]!=1||t->ne[3]!=1){yds_kv_layers=99;return;}
        memcpy(yds_kv_dest+(2*yds_kv_layers+a)*256*256,t->data,yds_kv_n*512);
    }
    ++yds_kv_layers;
}
