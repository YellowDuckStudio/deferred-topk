// Gemma 3 270M. One Metal queue, one active request, up to 128 output positions.
// The transformer and the dense control share the same packed BF16 weights.
#include <memory>
#include <unistd.h>
#include <pthread.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <stdint.h>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>
#include <stdexcept>
#include <string>

struct GemmaState {
    float x[640], r[640], qkv[1536], a[1024], v[640], ff[4096];
    float q[1024], middle[2048];
    uint32_t pos, tok, issue, width, reserved[60];
};
using Pipe = id<MTLComputePipelineState>;
using Buf = id<MTLBuffer>;

static constexpr unsigned WEIGHT_COUNT = 5570560 * 18, NORM_COUNT = 3072 * 18 + 640,
                          KV_COUNT = 18 * 2 * 256 * 256;
static uint32_t as_uint(float x) {
    uint32_t n;
    memcpy(&n, &x, 4);
    return n;
}
static float as_float(uint32_t x) {
    float n;
    memcpy(&n, &x, 4);
    return n;
}
struct Picks {
    uint32_t count;
    float cut;
    uint32_t ids[262144];
    float scores[262144];
};
// Lossless table of the host's scalar expf for all relevant negative
// FP32 inputs. A short polynomial predicts a result. Setup stores every
// exception, so the Metal decoder recovers the CPU bit pattern.
static inline float yds_exp_predict(float d, float hi, float lo) {
    float p = fmaf(d, 1.f / 120.f, 1.f / 24.f);
    p = fmaf(d, p, 1.f / 6.f);
    p = fmaf(d, p, .5f);
    p = fmaf(d, p, 1.f);
    return hi + fmaf(d * p, hi, lo);
}
static Buf yds_build_exp(id<MTLDevice> d) {
    constexpr uint32_t START = 0x32800000u, STOP = 0x42800000u, END = 0x42d00000u;
    static_assert((STOP - START) % (1024 * 256) == 0);
    constexpr unsigned blocks = (STOP - START) / 1024, count = blocks / 256;
    struct Range {
        float hi, lo;
        uint32_t mask, offset;
    };
    struct Chunk {
        std::vector<uint32_t> corrections;
        bool invalid = false;
    };
    std::vector<Range> table(blocks);
    std::vector<Chunk> chunks(count);
    Range *rows = table.data();
    Chunk *data = chunks.data();
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t part) {
      auto &out = data[part].corrections;
      out.reserve(2048);
      for (unsigned k = part * 256; k < (part + 1) * 256; k++) {
          const unsigned bits = START + (k << 10);
          float x = as_float(bits);
          double center = exp(-double(x));
          float hi = float(center), lo = float(center - double(hi));
          if (std::abs(lo) < 0x1p-126f)
              lo = 0.f; // device may flush subnormal residuals
          Range r = {hi, lo, 0, uint32_t(out.size())};
          for (unsigned j = 0; j < 32; j++) {
              uint64_t word = 0;
              for (unsigned i = 0; i < 32; i++) {
                  float f = as_float(bits + 32 * j + i);
                  int delta = int(as_uint(expf(-f))) - int(as_uint(yds_exp_predict(x - f, hi, lo)));
                  if (delta < -1 || delta > 1)
                      data[part].invalid = true;
                  word |= uint64_t(unsigned(delta) & 3u) << (2 * i);
              }
              if (word) {
                  r.mask |= 1u << j;
                  out.push_back(uint32_t(word));
                  out.push_back(uint32_t(word >> 32));
              }
          }
          rows[k] = r;
      }
    });
    unsigned size = blocks * 4 + (END - STOP);
    for (auto &chunk : chunks) {
        if (chunk.invalid)
            throw std::runtime_error("host expf outside compact correction range");
        size += chunk.corrections.size();
    }
    Buf buffer = [d newBufferWithLength:4 * size options:MTLResourceStorageModeShared];
    if (!buffer)
        throw std::runtime_error("cannot allocate expf corrections");
    uint32_t *dest = (uint32_t *)buffer.contents;
    unsigned offset = blocks * 4 + (END - STOP);
    for (unsigned p = 0; p < count; p++) {
        for (unsigned k = p * 256; k < (p + 1) * 256; k++)
            rows[k].offset += offset;
        auto &c = chunks[p].corrections;
        if (!c.empty())
            memcpy(dest + offset, c.data(), 4 * c.size());
        offset += c.size();
    }
    memcpy(dest, rows, blocks * sizeof(Range));
    // Include all subnormal answers without assuming support for subnormal
    // arithmetic in the polynomial itself.
    for (unsigned j = STOP; j < END; j++)
        dest[4 * blocks + j - STOP] = as_uint(expf(-as_float(j)));
    return buffer;
}

// Build the half-precision GeLU lookup table once, using the reference order.
static void fill_gelu(uint16_t *out) {
    for (unsigned i = 0; i != 65536; ++i) {
        uint16_t u = uint16_t(i);
        __fp16 h;
        memcpy(&h, &u, 2);
        const float x = float(h);
        const float t = 0.79788456080286535588f * x * fmaf(.044715f * x, x, 1.f);
        h = __fp16((.5f * x) * (1.f + tanhf(t)));
        memcpy(out + i, &h, 2);
    }
}

struct Wave {
    Pipe early, late, projection, propose, vstage, vfinal, vmat[9];
    Buf factors, first, second, rows, hidden, pack, candidate, halfW;
    unsigned d1, d2, group, num, pw, ew, lw, jw;
};

struct GemmaGpu {
    Wave wave{};

    Buf query, picks, rep;
    Pipe nominate, threshold;
    Pipe baseQ, baseO, baseU, baseD, joinedQ, joinedUp, joinedAtt;
    Buf pw, frames;
    Pipe finish, denseReset, denseCompact;
    Pipe shortP[4], longP[4], tileAttn;
    int last = 0;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    Buf state, audit, weights, norms, kv, rot, lut, gelu, emb, logits;
    Pipe first, qkv, output, up, down, postA, postF, geglu, rope, attn, dense;
    GemmaState *s;
    Buf alloc(size_t size) {
        auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("Failed to allocate Metal buffer");
        return b;
    }

    explicit GemmaGpu(const char *code) {
        device = MTLCreateSystemDefaultDevice();
        if (!device)
            throw std::runtime_error("Metal device unavailable");
        NSError *err = nil;
        auto src = [NSString stringWithUTF8String:code];
        auto opt = [MTLCompileOptions new];
        {
            opt.mathMode = MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        auto lib = [device newLibraryWithSource:src options:opt error:&err];
        if (!lib)
            throw std::runtime_error(err.localizedDescription.UTF8String);
        auto pipe = [&](NSString *name) -> Pipe {
            id<MTLFunction> f = [lib newFunctionWithName:name];
            if (!f)
                throw std::runtime_error(name.UTF8String);
            NSError *e = nil;
            auto pl = [device newComputePipelineStateWithFunction:f error:&e];
            if (!pl)
                throw std::runtime_error(e.localizedDescription.UTF8String);
            if (pl.threadExecutionWidth != 32)
                throw std::runtime_error("Requires a 32-lane SIMD group");
            return pl;
        };
        queue = [device newCommandQueue];
        first = pipe(@"embed");
        qkv = pipe(@"qkv");
        output = pipe(@"output_proj");
        up = pipe(@"gate_up");
        down = pipe(@"down_proj");
        postA = pipe(@"post_attn");
        postF = pipe(@"post_ff");
        geglu = pipe(@"activate_ff");
        rope = pipe(@"rotate_qk");
        attn = pipe(@"attention");
        dense = pipe(@"dense");

        nominate = pipe(@"nominate");
        threshold = pipe(@"threshold");
        joinedQ = pipe(@"joinedQ");
        joinedUp = pipe(@"joinedUp");
        joinedAtt = pipe(@"joinedAtt");
        if (joinedAtt.maxTotalThreadsPerThreadgroup < 768 ||
            joinedQ.maxTotalThreadsPerThreadgroup < 640 ||
            joinedUp.maxTotalThreadsPerThreadgroup < 640 ||
            output.maxTotalThreadsPerThreadgroup < 160 || down.maxTotalThreadsPerThreadgroup < 160)
            throw std::runtime_error("unsupported Metal threadgroup size");
        query = alloc(12288);
        shortP[0] = pipe(@"pq4");
        shortP[1] = pipe(@"po4");
        shortP[2] = pipe(@"pu4");
        shortP[3] = pipe(@"pd4");
        longP[0] = pipe(@"pq1");
        longP[1] = pipe(@"po1");
        longP[2] = pipe(@"pu1");
        longP[3] = pipe(@"pd1");
        tileAttn = pipe(@"tile_attention");
        baseQ = pipe(@"qkv_short");
        baseO = pipe(@"output_proj_short");
        baseU = pipe(@"gate_up_short");
        baseD = pipe(@"down_proj_short");
        state = alloc(sizeof(GemmaState) * 132);
        pw = alloc(WEIGHT_COUNT * 2);
        frames = alloc(128 * 512);
        picks = alloc(sizeof(Picks));
        finish = pipe(@"join_frame");
        denseReset = pipe(@"dense_reset");
        denseCompact = pipe(@"dense_compact");
        s = (GemmaState *)state.contents;
        audit = alloc(16);
        weights = alloc(WEIGHT_COUNT * 2);
        norms = alloc(NORM_COUNT * 4);
        kv = alloc(KV_COUNT * 2);
        rot = alloc(2 * 256 * 128 * 8);
        gelu = alloc(65536 * 2);
        emb = alloc(262144 * 640 * 2);
        logits = alloc(262144 * 4);
        float *r = (float *)rot.contents;
        for (float base : {10000.f, 1000000.f}) {
            float factor = powf(base, -2.f / 256);
            for (int p = 0; p < 256; p++) {
                float theta = p;
                for (int i = 0; i < 128; i++) {
                    *r++ = cosf(theta);
                    *r++ = sinf(theta);
                    theta *= factor;
                }
            }
        }
        lut = yds_build_exp(device);
    }
    static void pack(const uint16_t *src, uint16_t *dst, size_t count) {
        if (count % 128)
            throw std::runtime_error("bad matrix shape");
        dispatch_apply((count + 16383) / 16384, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tile) {
                         for (size_t u = tile * 16384; u < std::min(count, (tile + 1) * 16384);
                              u += 128) {
                             uint16_t temp[128];
                             for (unsigned j = 0; j < 16; j++)
                                 for (unsigned k = 0; k < 4; k++) {
                                     temp[j * 8 + 2 * k] = src[u + j + 16 * k];
                                     temp[j * 8 + 2 * k + 1] = src[u + j + 16 * k + 64];
                                 }
                             memcpy(dst + u, temp, sizeof(temp));
                         }
                       });
    }
    void pack_prompt(int block, const uint16_t *src) {
        static const unsigned offsets[] = {0, 0, 0, 983040, 1638400, 1638400, 4259840};
        static const unsigned rows[] = {1024, 256, 256, 640, 2048, 2048, 640};
        static const unsigned start[] = {0, 1024, 1280, 0, 0, 2048, 0};
        static const unsigned cols[] = {640, 640, 640, 1024, 640, 640, 2048};
        unsigned b = block % 7;
        uint16_t *dst = (uint16_t *)pw.contents + 5570560 * (block / 7) + offsets[b];
        unsigned k = cols[b], base = start[b];
        dispatch_apply(rows[b] / 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tile) {
                         for (unsigned j = 0; j < k; j += 8)
                             for (unsigned i = 0; i < 64; i++) {
                                 auto in = src + (tile * 64 + i) * k + j;
                                 auto out = dst + (base + tile * 64) * k + j * 64 + i * 8;
                                 for (int h = 0; h < 4; h++) {
                                     out[h * 2] = in[h];
                                     out[h * 2 + 1] = in[h + 4];
                                 }
                             }
                       });
    }

    // Encode a prompt or a sequence of cached steps. A deferred block can begin
    // at the prompt position, hence the shift of one in the hidden-state buffer.
    id<MTLCommandBuffer> record(unsigned length, unsigned steps, unsigned begin, bool defer,
                                unsigned shift, bool check) {
        auto cb = [queue commandBuffer];
        auto ce = [cb computeCommandEncoder];
        [ce setBuffer:state offset:0 atIndex:0];
        [ce setBuffer:audit offset:0 atIndex:2];
        [ce setBuffer:weights offset:0 atIndex:3];
        [ce setBuffer:norms offset:0 atIndex:4];
        [ce setBuffer:kv offset:0 atIndex:5];
        [ce setBuffer:rot offset:0 atIndex:6];
        [ce setBuffer:lut offset:0 atIndex:7];
        [ce setBuffer:gelu offset:0 atIndex:8];
        [ce setBuffer:emb offset:0 atIndex:9];
        [ce setBuffer:logits offset:0 atIndex:10];
        [ce setBuffer:picks offset:0 atIndex:12];

        [ce setBuffer:pw offset:0 atIndex:18];
        [ce setBuffer:rep offset:0 atIndex:27];
        if (defer) {
            [ce setBuffer:query offset:0 atIndex:11];
            [ce setBuffer:wave.factors offset:0 atIndex:14];
            [ce setBuffer:wave.first offset:0 atIndex:15];
            [ce setBuffer:wave.second offset:0 atIndex:16];
            [ce setBuffer:wave.rows offset:0 atIndex:13];
        }

        unsigned height = length;
        const unsigned nt = 128, pt = 640, rt = 256;
        [ce setBuffer:state offset:0 atIndex:20];
        if (begin) {
            [ce setBufferOffset:last * sizeof(GemmaState) atIndex:0];
            [ce setBufferOffset:last * sizeof(GemmaState) atIndex:20];
        }

        auto dispatch = [&](Pipe p, unsigned n, unsigned group = 64, unsigned tile = 1) {
            [ce setComputePipelineState:p];
            [ce dispatchThreadgroups:MTLSizeMake(n / group, (height + tile - 1) / tile, 1)
                threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        };
        auto mat = [&](Pipe p, int op, unsigned rows) {
            if (height < 4) {
                if (height > 1)
                    p = op == 0 ? baseQ : op == 1 ? baseO : op == 2 ? baseU : baseD;
                dispatch(p, rows * 16, length == 1 && (op == 1 || op == 3) ? 160 : 256);
            } else if (height < 32)
                dispatch(shortP[op], rows, 32, 2);
            else
                dispatch(longP[op], rows, 32, op == 2 ? 3 : 2);
        };
        // In a cached step, QKV consumes the preceding FF normalization.
        // Gate/up consumes the attention normalization of the same layer.
        const bool fused = length == 1;
        for (unsigned slot = 0; slot < std::max(steps, 1u); slot++) {
            for (unsigned l = 0; l < 18; l++) {
                [ce setBytes:&l length:4 atIndex:1];

                if (!l)
                    dispatch(first, nt, nt);
                if (fused && l)
                    dispatch(joinedQ, 640 * 39, 640);
                else
                    mat(qkv, 0, 1536);
                if (fused) {
                    height = 1;
                    unsigned group = 768;
                    unsigned groups = 56;
                    dispatch(joinedAtt, groups * group, group);
                    height = 1;
                } else {
                    dispatch(rope, 5 * rt, rt);
                    dispatch(height >= 64 ? tileAttn : attn, 4 * 256, 256);
                }
                mat(output, 1, 640);
                if (l == 17 && height > 1) {
                    [ce setBufferOffset:last * sizeof(GemmaState) atIndex:0];
                    [ce setBufferOffset:last * sizeof(GemmaState) atIndex:20];
                    height = 1;
                }
                if (!fused)
                    dispatch(postA, pt, pt);
                if (fused)
                    dispatch(joinedUp, 640 * 103, 640);
                else
                    mat(up, 2, 4096);
                if (height >= 4)
                    dispatch(geglu, 2048);
                mat(down, 3, 640);
                // A draft reads the two residuals in the cached projection itself.
                if (!fused || (l == 17 && !defer))
                    dispatch(postF, pt, pt);
            }
            height = 1;
            if (defer) {
                [ce setBuffer:frames offset:(begin + slot) * 512 atIndex:19];
                [ce setBuffer:wave.hidden offset:(shift + slot) * 640 * 4 atIndex:21];
                dispatch(wave.projection, ((wave.d1 + wave.d2 + 19) / 20) * 640, wave.pw);
                dispatch(wave.early, wave.num, wave.ew);
                dispatch(wave.late, (wave.num / wave.group) * 32, wave.lw);
                dispatch(wave.propose, wave.jw, wave.jw);
                continue;
            }

            // Full-projection baseline. The seed scores only provide a lower bound.
            dispatch(dense, 262144 * 16, 256);
            dispatch(nominate, 512 * 32, 128);
            dispatch(threshold, 32, 32);
            dispatch(denseReset, 32, 32);
            dispatch(denseCompact, 262144, 256);
            [ce setBuffer:frames offset:(begin + slot) * 512 atIndex:19];
            dispatch(finish, 256, 256);
        }
        if (check) {
            const unsigned n = shift + steps;
            unsigned tiles = (n + 7) / 8;
            if (tiles > 4)
                tiles = 8;
            const unsigned mult = tiles > 4 ? 2 : 4;
            if (!tiles || n > 64 || !wave.vmat[tiles])
                throw std::runtime_error("invalid block");
            [ce setBuffer:frames offset:(begin - shift) * 512 atIndex:19];
            [ce setBuffer:wave.hidden offset:0 atIndex:21];
            [ce setBuffer:wave.pack offset:0 atIndex:22];
            [ce setBuffer:wave.candidate offset:0 atIndex:23];
            [ce setBuffer:wave.halfW offset:0 atIndex:24];
            [ce setBytes:&n length:sizeof(n) atIndex:26];
            height = 1;
            dispatch(wave.vstage, tiles * 8 * 128, 128);
            dispatch(wave.vmat[tiles], 262144 * 4 / mult, 128);
            dispatch(wave.vfinal, n * 512, 512);
        }

        [ce endEncoding];
        return cb;
    }
};
static id<MTLLibrary> wave_library(GemmaGpu *g, const char *src) {
    auto opt = [MTLCompileOptions new];
    opt.mathMode = MTLMathModeSafe;
    opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    NSError *err = nil;
    auto lib = [g->device newLibraryWithSource:[NSString stringWithUTF8String:src]
                                       options:opt
                                         error:&err];
    if (!lib)
        throw std::runtime_error(err.localizedDescription.UTF8String);
    return lib;
}
static Pipe wave_pipe(GemmaGpu *g, id<MTLLibrary> lib, NSString *name, unsigned need) {
    NSError *err = nil;
    auto f = [lib newFunctionWithName:name];
    if (!f)
        throw std::runtime_error(name.UTF8String);
    auto p = [g->device newComputePipelineStateWithFunction:f error:&err];
    if (!p)
        throw std::runtime_error(err.localizedDescription.UTF8String);
    if (p.maxTotalThreadsPerThreadgroup < need || p.threadExecutionWidth != 32)
        throw std::runtime_error("unsupported wave size");
    return p;
}

static void load_draft(GemmaGpu *g, const char *program, const char *check, const void **data) {
    auto &w = g->wave;
    w.d1 = 80;
    w.d2 = 384;
    w.group = 512;
    w.num = 262144;
    w.pw = 640;
    w.ew = 256;
    w.lw = 256;
    w.jw = 1024;
    auto lib = wave_library(g, program);
    w.projection = wave_pipe(g, lib, @"mapping", w.pw);
    w.early = wave_pipe(g, lib, @"early", w.ew);
    w.late = wave_pipe(g, lib, @"late", w.lw);
    w.propose = wave_pipe(g, lib, @"proposal", w.jw);
    auto upload = [&](unsigned i, size_t bytes) -> Buf {
        if (!bytes || !data[i])
            throw std::runtime_error("missing array");
        auto b = g->alloc(bytes);
        memcpy(b.contents, data[i], bytes);
        return b;
    };

    w.factors = upload(0, 464 * 640 * 4);
    w.first = upload(1, 262144 * 48);
    w.second = upload(2, 262144 * 192);
    w.rows = upload(3, 262144 * 4);
    auto audit = wave_library(g, check);
    // The fused predicate uses thread_elements. Reject a backend with another order.
    auto probe = wave_pipe(g, audit, @"layout_probe", 32);
    auto src = g->alloc(256), probeOut = g->alloc(256);
    for (int j = 0; j < 64; j++)
        ((float *)src.contents)[j] = j;
    auto cmd = [g->queue commandBuffer];
    auto ce = [cmd computeCommandEncoder];
    [ce setBuffer:src offset:0 atIndex:0];
    [ce setBuffer:probeOut offset:0 atIndex:1];
    [ce setComputePipelineState:probe];
    [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [ce endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error("matrix probe failed");
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 2; j++) {
            int col = 2 * (i & 1) + 4 * ((i / 8) % 2), row = (i / 2) % 4 + 4 * (i / 16);
            if (((float *)probeOut.contents)[2 * i + j] != row * 8 + col + j)
                throw std::runtime_error("unsupported matrix lane order");
        }
    w.vstage = wave_pipe(g, audit, @"vstage", 128);
    w.vfinal = wave_pipe(g, audit, @"vfinal", 512);
    for (int i : {1, 2, 3, 4, 8})
        w.vmat[i] = wave_pipe(g, audit, [NSString stringWithFormat:@"vmat%d", i], 128);
    w.hidden = g->alloc(128 * 640 * 4);
    w.pack = g->alloc(64 * 640 * 2);
    w.candidate = g->alloc(64 * 544 * 4);
    w.halfW = g->alloc(262144 * 640 * 2);
    const uint16_t *b = (const uint16_t *)g->emb.contents;
    __fp16 *dst = (__fp16 *)w.halfW.contents;
    std::atomic<int> invalid{0};
    auto *flag = &invalid;
    dispatch_apply(
        262144 / 64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t block) {
          for (int j = 0; j < 64; j++) {
              size_t i = block * 64 + j;
              double norm = 0;
              for (int k = 0; k < 640; k++) {
                  float v = as_float(uint32_t(b[i * 640 + k]) << 16);
                  norm += double(v) * v;
                  dst[(i / 8) * 5120 + (k / 8) * 64 + (i % 8) * 8 + (k % 8)] = __fp16(v * 2048.f);
              }
              if (!(norm < 1.09))
                  flag->store(1);
          }
        });
    if (invalid.load())
        throw std::runtime_error("row norm bound");
}

extern "C" GemmaGpu *gemma_open(const char *transformer, const char *draft, const char *verifier,
                                const uint16_t **weights, const float **norms, const uint16_t *emb,
                                const void **index) {
    @autoreleasepool {
        try {
            auto obj = std::make_unique<GemmaGpu>(transformer);
            unsigned sizes[] = {640 * 1024, 640 * 256,  640 * 256, 1024 * 640,
                                640 * 2048, 640 * 2048, 2048 * 640};
            size_t offset = 0;
            for (int j = 0; j < 18 * 7; j++) {
                unsigned size = sizes[j % 7];
                obj->pack_prompt(j, weights[j]);
                GemmaGpu::pack(weights[j], (uint16_t *)obj->weights.contents + offset, size);
                offset += size;
            }
            if (offset != WEIGHT_COUNT)
                throw std::runtime_error("internal weight size");
            offset = 0;
            for (int j = 0; j <= 18 * 6; j++) {
                unsigned n = (j % 6 < 4 ? 640 : 256);
                memcpy((float *)obj->norms.contents + offset, norms[j], 4 * n);
                offset += n;
            }
            if (offset != NORM_COUNT)
                throw std::runtime_error("internal norm size");
            memcpy(obj->emb.contents, emb, 262144 * 640 * 2);

            fill_gelu((uint16_t *)obj->gelu.contents);
            obj->rep = obj->alloc(262144 * 640 * 2);
            GemmaGpu::pack(emb, (uint16_t *)obj->rep.contents, 262144 * 640);
            load_draft(obj.get(), draft, verifier, index);
            return obj.release();
        } catch (const std::exception &e) {
            fprintf(stderr, "Gemma GPU setup failed: %s\n", e.what());
            return nullptr;
        }
    }
}
extern "C" void gemma_close(GemmaGpu *g) {
    @autoreleasepool {
        delete g;
    }
}
extern "C" void *gemma_frames(GemmaGpu *g) { return g->frames.contents; }

// Restart from the prompt (begin == 0) or a verified prefix. Only one CPU
// synchronization per request attempt is needed, even with two blocks.
extern "C" int gemma_run(GemmaGpu *g, const int *input, int length, int count, int begin, int token,
                         int deferred) {
    constexpr int span = 64;
    if (!g || !input || length < 1 || length > 128 || count < 1 || count > 128 || begin < 0 ||
        begin >= count || length + count > 256)
        return -1;
    @autoreleasepool {
        try {
            g->last = length - 1;
            if (begin == 0) {
                for (int i = 0; i < length; i++) {
                    if (input[i] < 0 || input[i] >= 262144)
                        return -2;
                    auto &u = g->s[i];
                    u.tok = input[i];
                    u.pos = i;
                    u.width = length;
                    u.issue = 0;
                }
            } else {
                if (token < 0 || token >= 262144)
                    return -2;
                auto &u = g->s[g->last];
                u.tok = token;
                u.pos = length - 1 + begin;
                u.width = 1;
                u.issue = 0;
            }
            id<MTLCommandBuffer> cmds[130];
            unsigned k = 0;

            int step = begin;
            if (!begin) {
                cmds[k] = g->record(length, 1, 0, deferred, 0, deferred && count == 1);
                [cmds[k] commit];
                k++;
                step = 1;
            }
            int shift = (deferred && !begin) ? 1 : 0;
            while (step < count) {
                int n = std::min(count - step, span - shift);
                cmds[k] = g->record(1, n, step, deferred, shift, deferred);
                [cmds[k] commit];
                k++;
                step += n;
                shift = 0;
            }
            {
                auto c = cmds[k - 1];
                auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
                while (c.status < MTLCommandBufferStatusCompleted &&
                       std::chrono::steady_clock::now() < end) {
                    for (unsigned j = 0; j < 48; j++)
                        asm volatile("yield");
                }
            }
            [cmds[k - 1] waitUntilCompleted];

            for (unsigned i = 0; i < k; i++) {
                [cmds[i] waitUntilCompleted];
                if (cmds[i].status != MTLCommandBufferStatusCompleted)
                    return -3;
            }
            for (int i = 0; i < length; i++)
                if (g->s[i].issue)
                    return 1;
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "GPU request failed: %s\n", e.what());
            return -4;
        }
    }
}
extern "C" int request_priority() { return pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0); }

extern "C" int rank_draws(const uint32_t *f, const double *u, int n, int *out) {
    for (int i = 0; i < n; i++, f += 128) {
        float v[50];
        memcpy(v, f + 50, sizeof(v));
        double a[50];
        a[0] = 1.0;
        for (int k = 1; k < 50; k++)
            a[k] = a[k - 1] + std::exp(double(v[k]) - double(v[0]));
        if (!std::isfinite(a[49]))
            return 1;
        const double target = a[49] * u[i];
        int k = std::min(49, int(std::upper_bound(a, a + 50, target) - a));
        if (std::abs(target - a[k]) <= 1.e-12 * a[49] ||
            (k && std::abs(target - a[k - 1]) <= 1.e-12 * a[49]))
            return 1;
        out[i] = f[k];
    }
    return 0;
}
