// CPU-only llama.cpp adapter. The original Gemma tokenizer and top-50 sampler live in Python.
#include "llama.h"
#include "ggml-cpu.h"
#include <algorithm>
#include "llama-model.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
static void logger(enum ggml_log_level level, const char* msg, void*) {
    if (level >= GGML_LOG_LEVEL_ERROR) fprintf(stderr,"%s",msg);
}
struct Engine {
    llama_model* model;
    llama_context* ctx;
    bool hidden;
    llama_batch_ext *batch;
    int pos;
    ggml_threadpool_t pool;
};
extern "C" void start_backend(){llama_log_set(logger,nullptr);llama_backend_init();}
extern "C" Engine* load_engine(const char* path, int threads, int batch_threads, int flash, int hidden, int kv32, int poll){
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    llama_model* m=llama_model_load_from_file(path,mp);
    if (!m) return nullptr;
    auto p=llama_context_default_params();
    p.n_ctx=512;p.n_batch=128;p.n_ubatch=128;p.n_seq_max=1;
    p.n_threads=threads;p.n_threads_batch=batch_threads;
    p.attention_type=LLAMA_ATTENTION_TYPE_CAUSAL;
    p.flash_attn_type=flash?LLAMA_FLASH_ATTN_TYPE_ENABLED:LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.type_k=p.type_v=kv32?GGML_TYPE_F32:GGML_TYPE_F16;
    p.offload_kqv=false;p.op_offload=false;p.no_perf=true;
    p.embeddings=hidden;
    if(hidden){p.pooling_type=LLAMA_POOLING_TYPE_NONE;p.n_outputs_max=1;}
    auto ctx=llama_init_from_model(m,p);
    if(!ctx){llama_model_free(m);return nullptr;}
    auto batch=llama_batch_ext_init(ctx);
    if(!batch){llama_free(ctx);llama_model_free(m);return nullptr;}
    ggml_threadpool_t pool=nullptr;
    if(poll>=0){
        auto params=ggml_threadpool_params_default(std::max(threads,batch_threads));
        params.poll=poll;
        pool=ggml_threadpool_new(&params);
        if(!pool){llama_batch_ext_free(batch);llama_free(ctx);llama_model_free(m);return nullptr;}
        llama_attach_threadpool(ctx,pool,pool);
    }
    return new Engine{m,ctx,bool(hidden),batch,0,pool};
}
extern "C" void reset_engine(Engine* e){e->pos=0;llama_memory_clear(llama_get_memory(e->ctx),false);}
extern "C" void free_engine(Engine* e){
    if(e->pool)llama_detach_threadpool(e->ctx);
    llama_batch_ext_free(e->batch);
    llama_free(e->ctx);llama_model_free(e->model);
    if(e->pool)ggml_threadpool_free(e->pool);
    delete e;
}
extern "C" float* step_engine(Engine* e, llama_token* tokens, int n){
    if(n<1 || n>128 || e->pos+n>512) return nullptr;
    auto batch=e->batch;
    llama_batch_ext_clear(batch);
    for(int i=0;i<n;i++){
        int ix=llama_batch_ext_add_token(batch,0,tokens[i]);
        const llama_pos pos=e->pos+i;
        if(ix<0 || !llama_batch_ext_set_pos(batch,ix,&pos) ||
           !llama_batch_ext_set_output_logits(batch,ix,i==n-1)) return nullptr;
    }
    if(llama_process(e->ctx,LLAMA_PROCESS_TYPE_DECODE,batch))return nullptr;
    e->pos+=n;
    return e->hidden ? llama_get_embeddings_ith(e->ctx,-1) : llama_get_logits_ith(e->ctx,-1);
}

extern "C" const void* model_tensor(Engine* e, const char* name, int type, int width, int height){
    auto t=e->model->get_tensor(name);
    return t && t->type==type && t->ne[0]==width && t->ne[1]==height &&
        t->ne[2]==1 && t->ne[3]==1 && ggml_is_contiguous(t) ? t->data : nullptr;
}
extern "C" const void *projection_ptr(Engine *e,int type,int width,int height){
    auto t=e->model->output;
    return t && t->type==type && t->ne[0]==width && t->ne[1]==height ? t->data : nullptr;
}
#include <dlfcn.h>
extern "C" const char* yds_library(int cpu){
    Dl_info info{};
    const void* symbol=cpu?(const void*)ggml_threadpool_new:(const void*)llama_init_from_model;
    return dladdr(symbol,&info) ? info.dli_fname : nullptr;
}
extern "C" void set_threads(Engine* e,int threads,int prefill){
    llama_set_n_threads(e->ctx,threads,prefill);
}
// Between timed requests let the other independent process use the CPU.
extern "C" void idle_engine(Engine* e){if(e->pool)ggml_threadpool_pause(e->pool);}
