"""Gemma batch-one Metal engine with a CPU reference sampler and recovery."""
from runtime import clock, sample, clear, top, hashlib
from geometry import Engine, tables, taps, ct, api, cpu, P, I, lib, B, BINDIR, ROOT, np, os

device=ct.CDLL(str(BINDIR/"gemma.dylib"))
create=api(device,"yds_gpu_open",[ct.c_char_p,I,P,P,P,P,P,P,I],P)
release=api(device,"yds_gpu_free",[P],None)
buffer=api(device,"yds_gpu_buffer",[P,I],P)
decode=api(device,"yds_gpu_step",[P,P,I,I,P,P,P,P,P],I)
chain_forward=api(device,"yds_gpu_chain",[P,I,I,I,P],I)
idle=api(B,"idle_engine",[P],None)
capture,nlayers=taps()
compact=ct.cast(lib.yds_compact_top,P)
export=ct.cast(lib.yds_export_index,P)

prepare_next=api(device,'yds_prepare_next',[P,I],I)
cancel_pending=api(device,'yds_cancel_pending',[P],None)
fix_keys=api(device,'yds_fix_key_layout',[P,I],I)

class Hybrid(Engine):
    overlap=False
    packed_k=False
    seeds_per_step=1024
    def __init__(self,gpu,trace=False,prompt_gpu=True,chain=0,**params):
        self.g=None
        super().__init__(**params)
        assert self.name=="gemma" and self.dtype=="bf16" and self.k==50
        assert (gpu in (4,8) and self.sparse and self.head) or (gpu==16 and not self.head)
        self.gpu=gpu
        self.prompt_gpu=prompt_gpu
        ws,nm,gelu=tables(self)
        self.g=create(os.fsencode(ROOT/'src/decode.metal'),gpu,(P*len(ws))(*ws),(P*len(nm))(*nm),
                      self.w,gelu,self.head.ctx if self.head else None,export,int(trace))
        if not self.g: raise RuntimeError("could not open Metal path")
        self.kv=buffer(self.g,0)
        self.xbuf=buffer(self.g,1)
        self.audit=buffer(self.g,2) if trace else None
        self.logits=buffer(self.g,3)
        self.stats=ct.c_uint64()
        if not 0<=chain<=128:raise ValueError("chain length")
        self.chain=chain
        self.frames=np.ctypeslib.as_array(ct.cast(buffer(self.g,6),ct.POINTER(ct.c_int32)),shape=(128,128))
        self.args=(self.head.counts.ctypes.data if self.head else None,self.ids.ctypes.data,
                   self.values.ctypes.data,compact,ct.addressof(self.stats))
        self.reset()

    def reset(self):
        self.pos=0
        self.replay=[]
        self.stats.value=0
        self.fallback=0
        self.repeated=0

    def run(self,prompt,seed,limit=24,force=None,observe=None):
        self.reset()
        if self.chain and force is None and observe is None:
            row,txt=self.run_chain(prompt,seed,limit)
        else:
            row,txt=super().run(prompt,seed,limit,force,observe)
        row.update(device_ns=self.stats.value,fallback=self.fallback,replayed=self.repeated)
        return row,txt

    def close(self):
        if self.g:release(self.g)
        self.g=None
        super().close()

    def advance(self,x):
        if self.pos==0 and not self.prompt_gpu:
            capture(self.kv,len(x),None)
            try:
                p=super().advance(x)
                if nlayers()!=18:raise RuntimeError("unsupported KV geometry")
            finally:capture(None,0,None)
            self.pos=len(x)
            if self.packed_k and fix_keys(self.g,self.pos):
                raise RuntimeError("prompt cache repacking failed")
            idle(self.ctx)
            return p
        if self.pos>0 and len(x)!=1:raise RuntimeError("cached step is a single token")
        self.replay.append(x)
        rc=decode(self.g,x.ctypes.data,len(x),self.pos,*self.args)
        self.pos+=len(x)
        if rc<0:raise RuntimeError(("GPU decode error",rc))
        if rc:
            # A possible rounding boundary was signalled on the device.
            # CPU context is still valid at the prompt or previous recovery.
            self.fallback+=1
            self.repeated+=len(self.replay)
            for k,x_ in enumerate(self.replay):
                if self.head:self.head.counts[3]=0
                if k==len(self.replay)-1:capture(self.kv,self.pos,None)
                try:
                    p=super().advance(x_)
                    if k==len(self.replay)-1 and nlayers()!=18:
                        raise RuntimeError("unsupported recovery cache")
                finally:capture(None,0,None)
            if self.packed_k and fix_keys(self.g,self.pos):
                raise RuntimeError("cache repacking failed")
            self.replay.clear()
            idle(self.ctx)
            return p
        return self.logits

    def run_chain(self,prompt,seed,limit):
        if not 1<=limit<=128:raise ValueError("output limit")
        self.activate()
        rng=np.random.default_rng(seed)
        trace=[];ids=[]
        nseed=seen=active4=redraw=discarded=extra=peak=0
        t0=clock()
        clear(self.ctx)
        x=self.encode(prompt)
        plen=len(x)
        draws=rng.random(limit)
        start=clock()
        if self.overlap and prepare_next(self.g,min(self.chain,limit-1)):
            raise RuntimeError("cannot prepare decode chain")
        p=self.advance(x)
        first=clock()-start
        def singleton(ptr):
            if not self.head:
                if top(ptr,*self.fwd):raise RuntimeError("dense selection")
                return 0,self.v,0
            if self.head.counts[3]!=1:raise RuntimeError("selection failed")
            self.head.counts[3]=0
            return tuple(map(int,self.head.counts[:3]))
        nseed,seen,active4=singleton(p)
        token=sample(self.values,self.ids,draws[0])
        trace.append(self.ids.tobytes()+self.values.tobytes())
        ids.append(token)
        cached=0
        f=self.frames
        while len(ids)<limit and token!=self.eos:
            n=min(self.chain,limit-len(ids))
            f[:n,4].view("f")[:]=draws[len(ids):len(ids)+n]
            start=clock()
            if self.overlap and prepare_next(self.g,min(self.chain,limit-len(ids)-n)):
                raise RuntimeError("cannot prepare later decode chain")
            if chain_forward(self.g,token,self.pos,n,ct.addressof(self.stats)):
                raise RuntimeError("GPU chain failed")
            cached+=clock()-start
            for i in range(n):
                if f[i,1]:
                    # Too many tied candidates, or a numerical exception.
                    # The safe path only sees the already committed prefix.
                    start=clock()
                    ptr=self.advance(np.asarray([token],np.int32))
                    cached+=clock()-start
                    a,b,c=singleton(ptr)
                    nseed+=a;seen+=b;active4+=c
                    ii,vv=self.ids,self.values
                    discarded+=n-i
                else:
                    self.replay.append(np.asarray([token],np.int32))
                    self.pos+=1
                    peak=max(peak,int(f[i,3]))
                    ii=f[i,28:78];vv=f[i,78:128].view("f")
                    if self.head:
                        nseed+=self.seeds_per_step;seen+=int(f[i,2])-self.seeds_per_step;active4+=self.v
                    else:seen+=self.v
                token=sample(vv,ii,draws[len(ids)])
                trace.append(ii.tobytes()+vv.tobytes());ids.append(token)
                if token==self.eos:
                    extra+=n-i-1
                    break
                if f[i,1]:break
                if token!=f[i,0]:
                    redraw+=1
                    discarded+=n-i-1
                    break
        if self.overlap:cancel_pending(self.g)
        output=self.tok.decode(ids,skip_special_tokens=True)
        elapsed=clock()-t0
        return dict(plen=plen,tokens=len(ids),total_ns=elapsed,first_ns=first,
                    cached_ns=cached,head_ns=0,seeds=nseed,verified=seen,active4=active4,
                    sha=hashlib.sha256(b"".join(trace)).hexdigest(),seq=" ".join(map(str,ids)),
                    redraw=redraw,discarded=discarded,extra_steps=extra,peak_finalists=peak),output
