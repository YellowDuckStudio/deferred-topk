#include "llama.h"

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto p = llama_model_quantize_default_params();
    p.nthread = 10;
    p.ftype = LLAMA_FTYPE_MOSTLY_Q4_0;
    p.pure = true;
    auto status = llama_model_quantize(argv[1], argv[2], &p);
    llama_backend_free();
    return static_cast<int>(status);
}
