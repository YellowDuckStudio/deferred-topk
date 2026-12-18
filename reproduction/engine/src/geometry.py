from runtime import *
W_NAMES = (('attn_q',640,1024),('attn_k',640,256),('attn_v',640,256),
           ('attn_output',1024,640),('ffn_gate',640,2048),('ffn_up',640,2048),('ffn_down',2048,640))
N_NAMES = (('attn_norm',640), ('post_attention_norm',640),('ffn_norm',640),
           ('post_ffw_norm',640),('attn_q_norm',256),('attn_k_norm',256))
def tables(e):
    def require(name,ty,col,row=1):
        t=tensor(e.ctx,(name+'.weight').encode(),ty,col,row)
        if not t:raise RuntimeError(f"Missing or unexpected tensor {name}")
        return t
    weights=[require(f'blk.{l}.{tag}',30,c,r) for l in range(18) for tag,c,r in W_NAMES]
    norms=[require(f'blk.{l}.{tag}',0,c) for l in range(18) for tag,c in N_NAMES]
    norms.append(require('output_norm',0,640))
    lut=ct.addressof((ct.c_uint16*65536).in_dll(cpu,'ggml_table_gelu_f16'))
    return weights,norms,lut
def taps():
    return api(cpu,'yds_capture',[P,I,P],None),api(cpu,'yds_captured',[],I)
