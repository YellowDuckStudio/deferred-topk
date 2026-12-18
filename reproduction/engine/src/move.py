"""Build the opt-in selector in a private library tree. Baselines remain untouched."""
from prefill import compile_one, cpu_code, insert, src, build, shutil, subprocess
import os,sys
root = src.parent
out = build/"move"

def cpu(path):
    c=cpu_code(path)
    c=insert(c, "static int yds_mode;", (src/"expanded.inc").read_text()+"\n")
    c=insert(c, (src/"prefill.inc").read_text(), (src/"prompt_cache.inc").read_text()+"\n")
    c=insert(c,"static thread_ret_t ggml_graph_compute_thread(",(src/"tap.inc").read_text()+"\n")
    c=insert(c,"        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);",
               "        if(!state->ith && yds_kv_dest) yds_save_kv(node);\n")
    c=insert(c,"        if (state->ith == 0 && cplan->abort_callback &&", """
        if (yds_audit_dest) {
            ggml_barrier(tp);
            const struct ggml_tensor *res=cgraph->nodes[node_n];
            if(!state->ith && node_n<740 && res->type==GGML_TYPE_F32 && ggml_nelements(res)<=2048 && ggml_is_contiguous(res)){
                memcpy(yds_audit_dest+2048*node_n,res->data,ggml_nelements(res)*4);
            }
        }\n""")
    if "profile" in sys.argv:
        c=insert(c, "static thread_ret_t ggml_graph_compute_thread(", """
#include <time.h>
static uint64_t probe[2048];
GGML_API void yds_probe(uint64_t *r);
GGML_API void yds_probe(uint64_t *r){
    memcpy(r,probe,sizeof(probe)); memset(probe,0,sizeof(probe));
}
""")
        c=insert(c,"        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);", """
        uint64_t t0=state->ith ? 0:clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const int ii=node_n;
        """)
        needle="""        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }"""
        if c.count(needle)!=1: raise RuntimeError("profiling hook")
        c=c.replace(needle,needle+"""
        if(!state->ith && ii<2048) {
            probe[ii]+=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t0;
            if(getenv("YDS_GRAPH") && (ii<80 || ii>=cgraph->n_nodes-30)){
                fprintf(stderr,"g %d %s %s %lld,%lld,%lld %d %llu\\n",ii,ggml_op_name(node->op),
                    node->name,node->ne[0],node->ne[1],node->ne[2],n_fused,
                    (unsigned long long)(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)-t0));
            }
        }""")
    return c

out.mkdir(exist_ok=True)
for f in (build/"prefill").glob("*.dylib"):
    if not (out/f.name).exists(): shutil.copy2(f,out/f.name)
if "screen" in sys.argv or len(sys.argv)==1:
    subprocess.run(["sh", "src/screen.sh"],check=True,cwd=root)
    shutil.copy2(root/"screen.dylib",out/"screen.dylib")
if "cpu" in sys.argv or "profile" in sys.argv or len(sys.argv)==1:
    compile_one("ggml-cpu","ggml-cpu.c",cpu,out)
