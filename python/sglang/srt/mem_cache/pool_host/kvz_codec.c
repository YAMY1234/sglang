// Page codecs of the compressed HiCache host KV pool (pool_host/mha_kvz.py), built at import by
// kvz_codec.py and called through ctypes, so every call runs without the GIL.
//
// A host page is a K frame and a V frame of `frame` bytes each. Its stored blob (K frame, then
// V frame) sits in fixed-size arena segments listed in `segs[page * max_seg ...]`, in order.
// codec 0 stores both frames raw, 1 as two zstd frames, 2 as per-channel static rANS (v2, bench).
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

// libzstd.so.1 ships without its header in the image; these are its stable ABI.
typedef struct ZSTD_CCtx_s ZSTD_CCtx;
typedef struct ZSTD_DCtx_s ZSTD_DCtx;
ZSTD_CCtx* ZSTD_createCCtx(void);
ZSTD_DCtx* ZSTD_createDCtx(void);
size_t ZSTD_freeCCtx(ZSTD_CCtx*);
size_t ZSTD_freeDCtx(ZSTD_DCtx*);
size_t ZSTD_compressCCtx(ZSTD_CCtx*, void*, size_t, const void*, size_t, int);
size_t ZSTD_decompressDCtx(ZSTD_DCtx*, void*, size_t, const void*, size_t);
size_t ZSTD_compressBound(size_t);
unsigned ZSTD_isError(size_t);
unsigned ZSTD_versionNumber(void);

#define MAX_THREADS 64

typedef struct {
    ZSTD_CCtx* cctx;
    ZSTD_DCtx* dctx;
    uint8_t* tmp;
    size_t tmp_cap;
} worker_t;

typedef struct {
    int threads;
    int level;
    worker_t w[MAX_THREADS];
} kvz_ctx;

unsigned kvz_zstd_version(void) { return ZSTD_versionNumber(); }

kvz_ctx* kvz_new(int threads, int level) {
    kvz_ctx* c = calloc(1, sizeof(kvz_ctx));
    c->threads = threads < 1 ? 1 : (threads > MAX_THREADS ? MAX_THREADS : threads);
    c->level = level;
    return c;
}

void kvz_free(kvz_ctx* c) {
    for (int i = 0; i < MAX_THREADS; i++) {
        if (c->w[i].cctx) ZSTD_freeCCtx(c->w[i].cctx);
        if (c->w[i].dctx) ZSTD_freeDCtx(c->w[i].dctx);
        free(c->w[i].tmp);
    }
    free(c);
}

static uint8_t* worker_tmp(worker_t* w, size_t need) {
    if (w->tmp_cap < need) {
        free(w->tmp);
        w->tmp = malloc(need);
        w->tmp_cap = need;
    }
    return w->tmp;
}

// ---------------------------------------------------------------- CRC32C (verify mode only)
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
static uint32_t crc32c(uint32_t c, const uint8_t* p, size_t n) {
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c = __crc32cd(c, v);
    }
    for (; n; n--) c = __crc32cb(c, *p++);
    return c;
}
#elif defined(__x86_64__) && defined(__SSE4_2__)
#include <nmmintrin.h>
static uint32_t crc32c(uint32_t c, const uint8_t* p, size_t n) {
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c = (uint32_t)_mm_crc32_u64(c, v);
    }
    for (; n; n--) c = _mm_crc32_u8(c, *p++);
    return c;
}
#else
static uint32_t crc_table[256];
static pthread_once_t crc_once = PTHREAD_ONCE_INIT;
static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? (c >> 1) ^ 0x82F63B78u : c >> 1;
        crc_table[i] = c;
    }
}
static uint32_t crc32c(uint32_t c, const uint8_t* p, size_t n) {
    pthread_once(&crc_once, crc_init);
    for (; n; n--) c = crc_table[(c ^ *p++) & 0xFF] ^ (c >> 8);
    return c;
}
#endif
static uint32_t page_crc(const uint8_t* k, const uint8_t* v, size_t frame) {
    return ~crc32c(crc32c(~0u, k, frame), v, frame);
}

// ---------------------------------------------------------------- parallel-for over pages
typedef struct job_s job_t;
typedef void (*page_fn)(job_t*, worker_t*, int);
struct job_s {
    kvz_ctx* ctx;
    page_fn fn;
    int n;
    atomic_int next;
    atomic_int errors;
    // page geometry and arena
    const uint64_t* k_ptrs;
    const uint64_t* v_ptrs;
    size_t frame;
    uint8_t* arena;
    size_t seg_bytes;
    const int32_t* segs;
    int max_seg;
    int32_t* ksize;
    int32_t* vsize;
    int8_t* codec;
    uint32_t* crc;
    int32_t* bad;
    // rANS (bench)
    const uint32_t* fc;
    const uint8_t* s2s;
    int page_tokens;
    int lanes;
    uint8_t* blob;
    size_t blob_stride;
    int32_t* blob_size;
};

typedef struct {
    job_t* job;
    int slot;
} arg_t;

static void* run_worker(void* p) {
    arg_t* a = p;
    job_t* j = a->job;
    worker_t* w = &j->ctx->w[a->slot];
    for (int i; (i = atomic_fetch_add(&j->next, 1)) < j->n;) j->fn(j, w, i);
    return NULL;
}

static int run(job_t* j) {
    int t = j->ctx->threads < j->n ? j->ctx->threads : j->n;
    pthread_t th[MAX_THREADS];
    arg_t args[MAX_THREADS];
    atomic_init(&j->next, 0);
    atomic_init(&j->errors, 0);
    for (int i = 0; i < t; i++) {
        args[i].job = j;
        args[i].slot = i;
        if (i) pthread_create(&th[i], NULL, run_worker, &args[i]);
    }
    if (t) run_worker(&args[0]);
    for (int i = 1; i < t; i++) pthread_join(th[i], NULL);
    return atomic_load(&j->errors);
}

static void scatter(job_t* j, int page, const uint8_t* src, size_t n) {
    const int32_t* s = j->segs + (size_t)page * j->max_seg;
    for (size_t off = 0; off < n; off += j->seg_bytes, s++) {
        size_t len = n - off < j->seg_bytes ? n - off : j->seg_bytes;
        memcpy(j->arena + (size_t)*s * j->seg_bytes, src + off, len);
    }
}

static void gather(job_t* j, int page, uint8_t* dst, size_t n) {
    const int32_t* s = j->segs + (size_t)page * j->max_seg;
    for (size_t off = 0; off < n; off += j->seg_bytes, s++) {
        size_t len = n - off < j->seg_bytes ? n - off : j->seg_bytes;
        memcpy(dst + off, j->arena + (size_t)*s * j->seg_bytes, len);
    }
}

// ---------------------------------------------------------------- zstd pages
static void zstd_compress_page(job_t* j, worker_t* w, int i) {
    const uint8_t* k = (const uint8_t*)j->k_ptrs[i];
    const uint8_t* v = (const uint8_t*)j->v_ptrs[i];
    size_t bound = ZSTD_compressBound(j->frame);
    uint8_t* tmp = worker_tmp(w, 2 * bound);
    if (!w->cctx) w->cctx = ZSTD_createCCtx();
    if (j->crc) j->crc[i] = page_crc(k, v, j->frame);
    size_t ks = ZSTD_compressCCtx(w->cctx, tmp, bound, k, j->frame, j->ctx->level);
    size_t vs = ZSTD_isError(ks) ? ks : ZSTD_compressCCtx(w->cctx, tmp + ks, bound, v, j->frame, j->ctx->level);
    if (ZSTD_isError(ks) || ZSTD_isError(vs)) {
        atomic_fetch_add(&j->errors, 1);
        j->bad[i] = 1;
        return;
    }
    if (ks + vs >= 2 * j->frame) {  // incompressible: keep the raw bytes, which fill max_seg segments
        memcpy(tmp, k, j->frame);
        memcpy(tmp + j->frame, v, j->frame);
        ks = vs = j->frame;
        j->codec[i] = 0;
    } else {
        j->codec[i] = 1;
    }
    scatter(j, i, tmp, ks + vs);
    j->ksize[i] = (int32_t)ks;
    j->vsize[i] = (int32_t)vs;
}

static void zstd_decompress_page(job_t* j, worker_t* w, int i) {
    uint8_t* k = (uint8_t*)j->k_ptrs[i];
    uint8_t* v = (uint8_t*)j->v_ptrs[i];
    size_t ks = (size_t)j->ksize[i], vs = (size_t)j->vsize[i];
    uint8_t* tmp = worker_tmp(w, 2 * ZSTD_compressBound(j->frame));
    gather(j, i, tmp, ks + vs);
    if (j->codec[i] == 0) {
        memcpy(k, tmp, j->frame);
        memcpy(v, tmp + j->frame, j->frame);
    } else {
        if (!w->dctx) w->dctx = ZSTD_createDCtx();
        size_t a = ZSTD_decompressDCtx(w->dctx, k, j->frame, tmp, ks);
        size_t b = ZSTD_decompressDCtx(w->dctx, v, j->frame, tmp + ks, vs);
        if (ZSTD_isError(a) || ZSTD_isError(b) || a != j->frame || b != j->frame) {
            atomic_fetch_add(&j->errors, 1);
            j->bad[i] = 1;
            return;
        }
    }
    if (j->crc && page_crc(k, v, j->frame) != j->crc[i]) {
        atomic_fetch_add(&j->errors, 1);
        j->bad[i] = 2;
    }
}

// Compress n pages (K at k_ptrs[i], V at v_ptrs[i]) into their reserved segments. Per page out:
// ksize / vsize (stored bytes of each frame), codec, crc when crc != NULL; bad[i] != 0 on error.
int kvz_compress(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                 uint8_t* arena, uint64_t seg_bytes, const int32_t* segs, int max_seg, int32_t* ksize,
                 int32_t* vsize, int8_t* codec, uint32_t* crc, int32_t* bad) {
    job_t j = {.ctx = c, .fn = zstd_compress_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .arena = arena, .seg_bytes = seg_bytes, .segs = segs,
               .max_seg = max_seg, .ksize = ksize, .vsize = vsize, .codec = codec, .crc = crc,
               .bad = bad};
    return run(&j);
}

// Decompress n pages from their segments into K at k_ptrs[i], V at v_ptrs[i]; checks crc when
// crc != NULL (bad[i] = 2 on a mismatch).
int kvz_decompress(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                   uint8_t* arena, uint64_t seg_bytes, const int32_t* segs, int max_seg,
                   const int32_t* ksize, const int32_t* vsize, const int8_t* codec,
                   const uint32_t* crc, int32_t* bad) {
    job_t j = {.ctx = c, .fn = zstd_decompress_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .arena = arena, .seg_bytes = seg_bytes, .segs = segs,
               .max_seg = max_seg, .ksize = (int32_t*)ksize, .vsize = (int32_t*)vsize,
               .codec = (int8_t*)codec, .crc = (uint32_t*)crc, .bad = bad};
    return run(&j);
}

// ---------------------------------------------------------------- arena prefault
static void prefault_page(job_t* j, worker_t* w, int i) {
    (void)w;
    size_t lo = (size_t)i << 30, hi = lo + ((size_t)1 << 30);
    if (hi > j->frame) hi = j->frame;
    for (size_t off = lo; off < hi; off += 4096) ((volatile uint8_t*)j->arena)[off] = 0;
}

// Touch every 4 KB of [arena, arena + bytes) on all threads, after asking for huge pages, so the
// memory is resident (and any shortfall shows) at startup.
int kvz_prefault(kvz_ctx* c, uint8_t* arena, uint64_t bytes) {
    madvise(arena, bytes, MADV_HUGEPAGE);
    job_t j = {.ctx = c, .fn = prefault_page, .n = (int)((bytes + (1ull << 30) - 1) >> 30),
               .frame = bytes, .arena = arena};
    return run(&j);
}

// ---------------------------------------------------------------- v2: per-channel static rANS
// 32-bit state, 16-bit renormalisation, 12-bit tables. A page's byte position j in its token row
// pair (K row, then V row) is context j; `lanes` lanes per page each cover a contiguous range of
// contexts over all tokens, channel-major (a context's table stays hot for its 64 tokens), coded
// with 4 interleaved states sharing one word stream.
// fc[ctx * 256 + sym] = freq << 16 | cum; s2s[ctx << 12 | slot] = sym.
#define RANS_BITS 12
#define RANS_L (1u << 16)
#define RANS_IL 4

// A lane lies inside the K row or the V row (lanes divides each row's contexts): its byte c of
// token t sits at base + t * row + c.
static const uint8_t* lane_base(job_t* j, const uint8_t* k, const uint8_t* v, int l, int W) {
    size_t row = j->frame / j->page_tokens, c0 = (size_t)l * W;
    return c0 < row ? k + c0 : v + c0 - row;
}

static void rans_encode_page(job_t* j, worker_t* w, int i) {
    size_t row = j->frame / j->page_tokens;
    int W = (int)(2 * row) / j->lanes, T = j->page_tokens, S = W * T;
    uint16_t* words = (uint16_t*)worker_tmp(w, (size_t)S * 2 + 64);
    uint8_t* out = j->blob + (size_t)i * j->blob_stride;
    size_t pos = 0;
    for (int l = 0; l < j->lanes; l++) {
        const uint8_t* src = lane_base(j, (const uint8_t*)j->k_ptrs[i], (const uint8_t*)j->v_ptrs[i], l, W);
        const uint32_t* fc = j->fc + (size_t)l * W * 256;
        uint32_t x[RANS_IL] = {RANS_L, RANS_L, RANS_L, RANS_L};
        uint16_t* p = words + S;  // grows down
        for (int c = W - 1; c >= 0; c--) {
            const uint32_t* fcc = fc + (size_t)c * 256;
            for (int t = T - 1; t >= 0; t--) {
                uint32_t e = fcc[src[(size_t)t * row + c]];
                uint32_t f = e >> 16;
                uint32_t* xs = &x[t & (RANS_IL - 1)];
                if (*xs >= (f << (32 - RANS_BITS))) {
                    *--p = (uint16_t)*xs;
                    *xs >>= 16;
                }
                uint32_t q = *xs / f;
                *xs = (q << RANS_BITS) + (*xs - q * f) + (e & 0xFFFF);
            }
        }
        uint32_t nw = (uint32_t)(words + S - p);
        memcpy(out + pos, x, sizeof(x));
        memcpy(out + pos + sizeof(x), &nw, 4);
        memcpy(out + pos + sizeof(x) + 4, p, (size_t)nw * 2);
        pos += sizeof(x) + 4 + (size_t)nw * 2;
    }
    j->blob_size[i] = (int32_t)pos;
}

static void rans_decode_page(job_t* j, worker_t* w, int i) {
    (void)w;
    size_t row = j->frame / j->page_tokens;
    int W = (int)(2 * row) / j->lanes, T = j->page_tokens;
    const uint8_t* in = j->blob + (size_t)i * j->blob_stride;
    size_t pos = 0;
    for (int l = 0; l < j->lanes; l++) {
        uint8_t* dst = (uint8_t*)lane_base(j, (const uint8_t*)j->k_ptrs[i], (const uint8_t*)j->v_ptrs[i], l, W);
        const uint32_t* fc = j->fc + (size_t)l * W * 256;
        const uint8_t* s2s = j->s2s + ((size_t)l * W << RANS_BITS);
        uint32_t x[RANS_IL], nw;
        memcpy(x, in + pos, sizeof(x));
        memcpy(&nw, in + pos + sizeof(x), 4);
        const uint16_t* p = (const uint16_t*)(in + pos + sizeof(x) + 4);
        const uint16_t* end = p + nw;
        for (int c = 0; c < W; c++) {
            const uint32_t* fcc = fc + (size_t)c * 256;
            const uint8_t* s2c = s2s + ((size_t)c << RANS_BITS);
            for (int t = 0; t < T; t++) {
                uint32_t* xs = &x[t & (RANS_IL - 1)];
                uint32_t slot = *xs & ((1u << RANS_BITS) - 1);
                uint8_t sym = s2c[slot];
                uint32_t e = fcc[sym];
                *xs = (e >> 16) * (*xs >> RANS_BITS) + slot - (e & 0xFFFF);
                if (*xs < RANS_L && p < end) *xs = (*xs << 16) | *p++;
                dst[(size_t)t * row + c] = sym;
            }
        }
        if (p != end) {
            atomic_fetch_add(&j->errors, 1);
            j->bad[i] = 1;
        }
        pos += sizeof(x) + 4 + (size_t)nw * 2;
    }
}

int kvz_rans_encode(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                    int page_tokens, int lanes, const uint32_t* fc, uint8_t* blob,
                    uint64_t blob_stride, int32_t* blob_size) {
    if ((frame / page_tokens) % (2 * frame / page_tokens / lanes)) return -1;
    job_t j = {.ctx = c, .fn = rans_encode_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .page_tokens = page_tokens, .lanes = lanes, .fc = fc, .blob = blob,
               .blob_stride = blob_stride, .blob_size = blob_size};
    return run(&j);
}

int kvz_rans_decode(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                    int page_tokens, int lanes, const uint32_t* fc, const uint8_t* s2s,
                    const uint8_t* blob, uint64_t blob_stride, int32_t* bad) {
    if ((frame / page_tokens) % (2 * frame / page_tokens / lanes)) return -1;
    job_t j = {.ctx = c, .fn = rans_decode_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .page_tokens = page_tokens, .lanes = lanes, .fc = fc, .s2s = s2s,
               .blob = (uint8_t*)blob, .blob_stride = blob_stride, .bad = bad};
    return run(&j);
}
