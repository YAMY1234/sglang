// Page codecs of the compressed HiCache host KV pool (pool_host/mha_kvz.py), built at import by
// kvz_codec.py and called through ctypes, so every call runs without the GIL.
//
// A host page is a K frame and a V frame of `frame` bytes each. Its stored blob (K frame, then
// V frame) sits in fixed-size arena segments listed in `segs[page * max_seg ...]`, in order.
// codec 0 stores both frames raw, 1 as two zstd frames (ksize, vsize), 2 as one per-channel static
// rANS blob (ksize; vsize 0).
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
    const uint32_t* dt;
    int page_tokens;
    int lanes;
    uint8_t* blob;
    size_t blob_stride;
    int32_t* blob_size;
    int pages;  // grouped jobs: n is the number of groups of `group` pages
    int group;
    uint32_t* counts;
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
// 32-bit state, 16-bit renormalisation, RANS_BITS-bit tables. A page's byte position j in its token row
// pair (K row, then V row) is context j; `lanes` lanes per page each cover a contiguous range of
// contexts over all tokens, channel-major (a context's table stays hot for its 64 tokens), coded
// with 4 interleaved states sharing one word stream.
// fc[ctx * 256 + sym] = freq << 16 | cum; s2s[ctx << RANS_BITS | slot] = sym.
#define RANS_BITS 12
#define RANS_L (1u << 16)
#define RANS_IL 4

// A lane lies inside the K row or the V row (lanes divides each row's contexts): its byte c of
// token t sits at base + t * row + c.
static const uint8_t* lane_base(const job_t* j, const uint8_t* k, const uint8_t* v, int l, int W) {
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

// A lane lies inside the K row or the V row, and a lane's states take turns over the tokens.
static int rans_shape_ok(uint64_t frame, int page_tokens, int lanes) {
    uint64_t row = frame / page_tokens;
    return lanes > 0 && (2 * row) % lanes == 0 && row % (2 * row / lanes) == 0 &&
           page_tokens % RANS_IL == 0;
}

int kvz_rans_bits(void) { return RANS_BITS; }

int kvz_rans_encode(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                    int page_tokens, int lanes, const uint32_t* fc, uint8_t* blob,
                    uint64_t blob_stride, int32_t* blob_size) {
    if (!rans_shape_ok(frame, page_tokens, lanes)) return -1;
    job_t j = {.ctx = c, .fn = rans_encode_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .page_tokens = page_tokens, .lanes = lanes, .fc = fc, .blob = blob,
               .blob_stride = blob_stride, .blob_size = blob_size};
    return run(&j);
}

int kvz_rans_decode(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                    int page_tokens, int lanes, const uint32_t* fc, const uint8_t* s2s,
                    const uint8_t* blob, uint64_t blob_stride, int32_t* bad) {
    if (!rans_shape_ok(frame, page_tokens, lanes)) return -1;
    job_t j = {.ctx = c, .fn = rans_decode_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .page_tokens = page_tokens, .lanes = lanes, .fc = fc, .s2s = s2s,
               .blob = (uint8_t*)blob, .blob_stride = blob_stride, .bad = bad};
    return run(&j);
}

// ---------------------------------------------------------------- v2, grouped
// Same streams as above. A worker takes `group` pages and walks each lane context-major across
// all of them, so a context's tables (5 KB) serve group * page_tokens symbols, not page_tokens;
// two pages decode side by side (8 states in flight) and renormalisation is branch-free. Symbols
// go through a context-major scratch copy of the lane, moved to / from the token rows in 8 x 8
// byte blocks: the rows are `row` bytes apart and the frames a multiple of 32 KB, so byte-wise
// strided access across pages lands in the same few L1 sets.
#define RANS_GROUP_MAX 64
#define RANS_MASK ((1u << RANS_BITS) - 1)

static inline void tr8(uint64_t r[8]) {
    for (int i = 0; i < 4; i++) {
        uint64_t a = r[i], b = r[i + 4];
        r[i] = (a & 0x00000000FFFFFFFFull) | (b << 32);
        r[i + 4] = (a >> 32) | (b & 0xFFFFFFFF00000000ull);
    }
    for (int i = 0; i < 8; i += (i & 1) ? 3 : 1) {
        uint64_t a = r[i], b = r[i + 2];
        r[i] = (a & 0x0000FFFF0000FFFFull) | ((b & 0x0000FFFF0000FFFFull) << 16);
        r[i + 2] = ((a >> 16) & 0x0000FFFF0000FFFFull) | (b & 0xFFFF0000FFFF0000ull);
    }
    for (int i = 0; i < 8; i += 2) {
        uint64_t a = r[i], b = r[i + 1];
        r[i] = (a & 0x00FF00FF00FF00FFull) | ((b & 0x00FF00FF00FF00FFull) << 8);
        r[i + 1] = ((a >> 8) & 0x00FF00FF00FF00FFull) | (b & 0xFF00FF00FF00FF00ull);
    }
}

// scr[c * T + t] <-> rows[t * row + c] for a lane of W contexts, in 8 x 8 blocks.
static void lane_to_rows(uint8_t* rows, size_t row, const uint8_t* scr, int W, int T) {
    uint64_t r[8];
    int W8 = W & ~7, T8 = T & ~7;
    for (int c = 0; c < W8; c += 8)
        for (int t = 0; t < T8; t += 8) {
            for (int i = 0; i < 8; i++) memcpy(&r[i], scr + (size_t)(c + i) * T + t, 8);
            tr8(r);
            for (int i = 0; i < 8; i++) memcpy(rows + (size_t)(t + i) * row + c, &r[i], 8);
        }
    for (int t = 0; t < T; t++)
        for (int c = t < T8 ? W8 : 0; c < W; c++) rows[(size_t)t * row + c] = scr[(size_t)c * T + t];
}

static void rows_to_lane(uint8_t* scr, const uint8_t* rows, size_t row, int W, int T) {
    uint64_t r[8];
    int W8 = W & ~7, T8 = T & ~7;
    for (int t = 0; t < T8; t += 8)
        for (int c = 0; c < W8; c += 8) {
            for (int i = 0; i < 8; i++) memcpy(&r[i], rows + (size_t)(t + i) * row + c, 8);
            tr8(r);
            for (int i = 0; i < 8; i++) memcpy(scr + (size_t)(c + i) * T + t, &r[i], 8);
        }
    for (int t = 0; t < T; t++)
        for (int c = t < T8 ? W8 : 0; c < W; c++) scr[(size_t)c * T + t] = rows[(size_t)t * row + c];
}

// Decoding reads one fused table, dt[ctx << RANS_BITS | slot] = sym | freq << 8 | (slot - cum) << 20
// (freq < 4096). A renormalisation reads a word about every third
// symbol, unpredictably, so the word is read unconditionally and selected by mask; the bound is
// checked once per context, so a stream reads at most page_tokens words past its end and a blob
// must be followed by 2 * page_tokens readable bytes.
#define RANS_DEC(x, p, dtc, out)                                             \
    do {                                                                     \
        uint32_t d_ = (dtc)[(x) & RANS_MASK];                                \
        (x) = ((d_ >> 8) & 0xFFF) * ((x) >> RANS_BITS) + (d_ >> 20);     \
        uint32_t r_ = (x) < RANS_L;                                          \
        uint32_t m_ = 0u - r_;                                               \
        (x) = ((x) & ~m_) | ((((x) << 16) | *(p)) & m_);                     \
        (p) += r_;                                                           \
        (out) = (uint8_t)d_;                                                 \
    } while (0)

typedef struct {
    uint32_t x[RANS_IL];
    const uint16_t* p;
    const uint16_t* end;
    uint8_t* dst;
} rans_dstream;

static inline void rans_dec1(rans_dstream* a, const uint32_t* dtc, int T) {
    uint32_t a0 = a->x[0], a1 = a->x[1], a2 = a->x[2], a3 = a->x[3];
    const uint16_t* p = a->p;
    uint8_t* d = a->dst;
    for (int t = 0; t < T; t += 4) {
        RANS_DEC(a0, p, dtc, d[t]);
        RANS_DEC(a1, p, dtc, d[t + 1]);
        RANS_DEC(a2, p, dtc, d[t + 2]);
        RANS_DEC(a3, p, dtc, d[t + 3]);
    }
    a->x[0] = a0, a->x[1] = a1, a->x[2] = a2, a->x[3] = a3;
    a->p = p;
    a->dst = d + T;
}

static inline void rans_dec2(rans_dstream* a, rans_dstream* b, const uint32_t* dtc, int T) {
    uint32_t a0 = a->x[0], a1 = a->x[1], a2 = a->x[2], a3 = a->x[3];
    uint32_t b0 = b->x[0], b1 = b->x[1], b2 = b->x[2], b3 = b->x[3];
    const uint16_t *pa = a->p, *pb = b->p;
    uint8_t *da = a->dst, *db = b->dst;
    for (int t = 0; t < T; t += 4) {
        RANS_DEC(a0, pa, dtc, da[t]);
        RANS_DEC(b0, pb, dtc, db[t]);
        RANS_DEC(a1, pa, dtc, da[t + 1]);
        RANS_DEC(b1, pb, dtc, db[t + 1]);
        RANS_DEC(a2, pa, dtc, da[t + 2]);
        RANS_DEC(b2, pb, dtc, db[t + 2]);
        RANS_DEC(a3, pa, dtc, da[t + 3]);
        RANS_DEC(b3, pb, dtc, db[t + 3]);
    }
    a->x[0] = a0, a->x[1] = a1, a->x[2] = a2, a->x[3] = a3;
    b->x[0] = b0, b->x[1] = b1, b->x[2] = b2, b->x[3] = b3;
    a->p = pa, b->p = pb;
    a->dst = da + T, b->dst = db + T;
}

// Four pages side by side, one state each per step (16 states in flight).
static inline void rans_dec4(rans_dstream* s, const uint32_t* dtc, int T) {
    uint32_t a[RANS_IL], b[RANS_IL], c[RANS_IL], d[RANS_IL];
    memcpy(a, s[0].x, sizeof(a));
    memcpy(b, s[1].x, sizeof(b));
    memcpy(c, s[2].x, sizeof(c));
    memcpy(d, s[3].x, sizeof(d));
    const uint16_t *pa = s[0].p, *pb = s[1].p, *pc = s[2].p, *pd = s[3].p;
    uint8_t *da = s[0].dst, *db = s[1].dst, *dc = s[2].dst, *dd = s[3].dst;
    for (int t = 0; t < T; t += RANS_IL)
        for (int k = 0; k < RANS_IL; k++) {
            RANS_DEC(a[k], pa, dtc, da[t + k]);
            RANS_DEC(b[k], pb, dtc, db[t + k]);
            RANS_DEC(c[k], pc, dtc, dc[t + k]);
            RANS_DEC(d[k], pd, dtc, dd[t + k]);
        }
    memcpy(s[0].x, a, sizeof(a));
    memcpy(s[1].x, b, sizeof(b));
    memcpy(s[2].x, c, sizeof(c));
    memcpy(s[3].x, d, sizeof(d));
    s[0].p = pa, s[1].p = pb, s[2].p = pc, s[3].p = pd;
    s[0].dst = da + T, s[1].dst = db + T, s[2].dst = dc + T, s[3].dst = dd + T;
}

// Decode n blobs in[q] (each followed by 2 * page_tokens readable bytes) into the rows at k[q] /
// v[q]; bad[q] = 1 for a malformed blob. scratch: n * W * page_tokens bytes.
static void rans_dec(const job_t* j, int n, const uint8_t* const* in, uint8_t* const* k,
                     uint8_t* const* v, int32_t* bad, uint8_t* scr) {
    size_t row = j->frame / j->page_tokens;
    int W = (int)(2 * row) / j->lanes, T = j->page_tokens;
    size_t pos[RANS_GROUP_MAX] = {0};
    rans_dstream st[RANS_GROUP_MAX];
    for (int q = 0; q < n; q++) bad[q] = 0;
    for (int l = 0; l < j->lanes; l++) {
        for (int q = 0; q < n; q++) {
            const uint8_t* b = in[q] + pos[q];
            uint32_t nw;
            memcpy(st[q].x, b, sizeof(st[q].x));
            memcpy(&nw, b + sizeof(st[q].x), 4);
            st[q].p = (const uint16_t*)(b + sizeof(st[q].x) + 4);
            st[q].end = st[q].p + nw;
            st[q].dst = scr + (size_t)q * W * T;
            pos[q] += sizeof(st[q].x) + 4 + (size_t)nw * 2;
        }
        const uint32_t* dt = j->dt + ((size_t)l * W << RANS_BITS);
        for (int c = 0; c < W; c++) {
            const uint32_t* dtc = dt + ((size_t)c << RANS_BITS);
            int q = 0;
            for (; q + 3 < n; q += 4) rans_dec4(&st[q], dtc, T);
            for (; q + 1 < n; q += 2) rans_dec2(&st[q], &st[q + 1], dtc, T);
            if (q < n) rans_dec1(&st[q], dtc, T);
            for (q = 0; q < n; q++)
                if (st[q].p > st[q].end) {
                    bad[q] = 1;
                    st[q].p = st[q].end;
                }
        }
        for (int q = 0; q < n; q++) {
            if (st[q].p != st[q].end) bad[q] = 1;
            lane_to_rows((uint8_t*)lane_base(j, k[q], v[q], l, W), row, scr + (size_t)q * W * T, W, T);
        }
    }
}

// Encode the n pages with rows at k[q] / v[q] into out[q] (room for rans_blob_cap bytes);
// size[q] = blob bytes. The words of a page and lane go to a scratch area that grows down, then
// to the blob in lane order, as rans_encode_page writes them. scratch: rans_enc_scratch bytes.
static size_t rans_blob_cap(const job_t* j) { return 2 * 2 * j->frame + (size_t)j->lanes * 20; }

static size_t rans_enc_scratch(const job_t* j, int n) { return (size_t)n * 3 * 2 * j->frame / j->lanes + 16; }

static void rans_enc(const job_t* j, int n, const uint8_t* const* k, const uint8_t* const* v,
                     uint8_t* const* out, int32_t* size, uint8_t* scratch) {
    size_t row = j->frame / j->page_tokens;
    int W = (int)(2 * row) / j->lanes, T = j->page_tokens, S = W * T;
    // one word below the first area: a page's words never fill it, but the store before the
    // conditional decrement lands one below the last word
    uint16_t* words = (uint16_t*)scratch + 1;
    uint8_t* scr = (uint8_t*)(words + (size_t)n * S);
    size_t pos[RANS_GROUP_MAX] = {0};
    for (int l = 0; l < j->lanes; l++) {
        const uint32_t* fc = j->fc + (size_t)l * W * 256;
        uint32_t x[RANS_GROUP_MAX][RANS_IL];
        uint16_t* p[RANS_GROUP_MAX];
        for (int q = 0; q < n; q++) {
            for (int i = 0; i < RANS_IL; i++) x[q][i] = RANS_L;
            p[q] = words + (size_t)(q + 1) * S;
            rows_to_lane(scr + (size_t)q * S, lane_base(j, k[q], v[q], l, W), row, W, T);
        }
        for (int c = W - 1; c >= 0; c--) {
            const uint32_t* fcc = fc + (size_t)c * 256;
            for (int q = 0; q < n; q++) {
                const uint8_t* s = scr + (size_t)q * S + (size_t)c * T;
                uint16_t* pq = p[q];
                for (int t = T - 1; t >= 0; t--) {
                    uint32_t e = fcc[s[t]];
                    uint32_t f = e >> 16;
                    uint32_t xs = x[q][t & (RANS_IL - 1)];
                    uint32_t r = xs >= (f << (32 - RANS_BITS));
                    pq[-1] = (uint16_t)xs;
                    pq -= r;
                    xs >>= 16 * r;
                    uint32_t d = xs / f;
                    x[q][t & (RANS_IL - 1)] = (d << RANS_BITS) + (xs - d * f) + (e & 0xFFFF);
                }
                p[q] = pq;
            }
        }
        for (int q = 0; q < n; q++) {
            uint8_t* o = out[q] + pos[q];
            uint32_t nw = (uint32_t)(words + (size_t)(q + 1) * S - p[q]);
            memcpy(o, x[q], sizeof(x[q]));
            memcpy(o + sizeof(x[q]), &nw, 4);
            memcpy(o + sizeof(x[q]) + 4, p[q], (size_t)nw * 2);
            pos[q] += sizeof(x[q]) + 4 + (size_t)nw * 2;
        }
    }
    for (int q = 0; q < n; q++) size[q] = (int32_t)pos[q];
}

static int group_pages(job_t* j, int g, const uint8_t** k, const uint8_t** v, uint8_t** blob) {
    int p0 = g * j->group, n = j->pages - p0 < j->group ? j->pages - p0 : j->group;
    for (int q = 0; q < n; q++) {
        k[q] = (const uint8_t*)j->k_ptrs[p0 + q];
        v[q] = (const uint8_t*)j->v_ptrs[p0 + q];
        blob[q] = j->blob + (size_t)(p0 + q) * j->blob_stride;
    }
    return n;
}

static void rans_decode_group(job_t* j, worker_t* w, int g) {
    const uint8_t *k[RANS_GROUP_MAX], *v[RANS_GROUP_MAX];
    uint8_t* blob[RANS_GROUP_MAX];
    int32_t bad[RANS_GROUP_MAX];
    int n = group_pages(j, g, k, v, blob);
    size_t W = 2 * (j->frame / j->page_tokens) / j->lanes;
    rans_dec(j, n, (const uint8_t* const*)blob, (uint8_t* const*)k, (uint8_t* const*)v, bad,
             worker_tmp(w, (size_t)n * W * j->page_tokens));
    for (int q = 0; q < n; q++)
        if (bad[q]) {
            atomic_fetch_add(&j->errors, 1);
            j->bad[g * j->group + q] = 1;
        }
}

static void rans_encode_group(job_t* j, worker_t* w, int g) {
    const uint8_t *k[RANS_GROUP_MAX], *v[RANS_GROUP_MAX];
    uint8_t* blob[RANS_GROUP_MAX];
    int n = group_pages(j, g, k, v, blob);
    rans_enc(j, n, k, v, blob, j->blob_size + g * j->group, worker_tmp(w, rans_enc_scratch(j, n)));
}

int kvz_rans_encode_grouped(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs,
                            uint64_t frame, int page_tokens, int lanes, const uint32_t* fc,
                            uint8_t* blob, uint64_t blob_stride, int32_t* blob_size, int group) {
    if (!rans_shape_ok(frame, page_tokens, lanes) || group < 1 || group > RANS_GROUP_MAX)
        return -1;
    job_t j = {.ctx = c, .fn = rans_encode_group, .n = (n + group - 1) / group, .pages = n,
               .group = group, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs, .frame = frame,
               .page_tokens = page_tokens, .lanes = lanes, .fc = fc, .blob = blob,
               .blob_stride = blob_stride, .blob_size = blob_size};
    return run(&j);
}

int kvz_rans_decode_grouped(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs,
                            uint64_t frame, int page_tokens, int lanes, const uint32_t* dt,
                            const uint8_t* blob, uint64_t blob_stride, int32_t* bad, int group) {
    if (!rans_shape_ok(frame, page_tokens, lanes) || group < 1 || group > RANS_GROUP_MAX)
        return -1;
    job_t j = {.ctx = c, .fn = rans_decode_group, .n = (n + group - 1) / group, .pages = n,
               .group = group, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs, .frame = frame,
               .page_tokens = page_tokens, .lanes = lanes, .dt = dt, .blob = (uint8_t*)blob,
               .blob_stride = blob_stride, .bad = bad};
    return run(&j);
}

// ---------------------------------------------------------------- v2 tables
static void count_lane(job_t* j, worker_t* w, int l) {
    (void)w;
    size_t row = j->frame / j->page_tokens;
    int W = (int)(2 * row) / j->lanes;
    uint32_t* cnt = j->counts + ((size_t)l * W << 8);
    for (int i = 0; i < j->pages; i++) {
        const uint8_t* b = lane_base(j, (const uint8_t*)j->k_ptrs[i], (const uint8_t*)j->v_ptrs[i], l, W);
        for (int t = 0; t < j->page_tokens; t++, b += row)
            for (int c = 0; c < W; c++) cnt[((size_t)c << 8) + b[c]]++;
    }
}

// Add the byte counts of n pages to counts[ctx * 256 + byte], ctx as for the rANS lanes.
int kvz_rans_count(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                   int page_tokens, int lanes, uint32_t* counts) {
    if (!rans_shape_ok(frame, page_tokens, lanes)) return -1;
    job_t j = {.ctx = c, .fn = count_lane, .n = lanes, .pages = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .page_tokens = page_tokens, .lanes = lanes, .counts = counts};
    return run(&j);
}

// Tables of nctx contexts from their byte counts: freq = 1 + floor(p * (M - 256)), p smoothed by
// +0.5 per byte value, the remainder on the most frequent value, so every byte is codable.
void kvz_rans_build(int nctx, const uint32_t* counts, uint32_t* fc, uint32_t* dt) {
    const uint32_t M = 1u << RANS_BITS;
    for (int x = 0; x < nctx; x++) {
        const uint32_t* cn = counts + ((size_t)x << 8);
        double tot = 128.0;
        for (int s = 0; s < 256; s++) tot += cn[s];
        uint32_t f[256], sum = 0;
        int best = 0;
        for (int s = 0; s < 256; s++) {
            f[s] = 1 + (uint32_t)((cn[s] + 0.5) / tot * (M - 256));
            sum += f[s];
            if (f[s] > f[best]) best = s;
        }
        f[best] += M - sum;
        uint32_t* d = dt + ((size_t)x << RANS_BITS);
        for (uint32_t s = 0, cum = 0; s < 256; cum += f[s], s++) {
            fc[((size_t)x << 8) + s] = f[s] << 16 | cum;
            for (uint32_t k = 0; k < f[s]; k++) d[cum + k] = s | f[s] << 8 | k << 20;
        }
    }
}

// ---------------------------------------------------------------- pool entry points
#define RANS_POOL_GROUP 16

static void compress_page(job_t* j, worker_t* w, int i) {
    if (!j->fc) {
        zstd_compress_page(j, w, i);
        return;
    }
    const uint8_t* k = (const uint8_t*)j->k_ptrs[i];
    const uint8_t* v = (const uint8_t*)j->v_ptrs[i];
    size_t cap = rans_blob_cap(j);
    uint8_t* tmp = worker_tmp(w, cap + rans_enc_scratch(j, 1));
    if (j->crc) j->crc[i] = page_crc(k, v, j->frame);
    int32_t size;
    rans_enc(j, 1, &k, &v, &tmp, &size, tmp + cap);
    if ((size_t)size >= 2 * j->frame) {
        memcpy(tmp, k, j->frame);
        memcpy(tmp + j->frame, v, j->frame);
        j->ksize[i] = j->vsize[i] = (int32_t)j->frame;
        j->codec[i] = 0;
    } else {
        j->ksize[i] = size;
        j->vsize[i] = 0;
        j->codec[i] = 2;
    }
    scatter(j, i, tmp, (size_t)j->ksize[i] + j->vsize[i]);
}

static void decompress_group(job_t* j, worker_t* w, int g) {
    int p0 = g * j->group, n = j->pages - p0 < j->group ? j->pages - p0 : j->group;
    int idx[RANS_GROUP_MAX], m = 0;
    size_t off[RANS_GROUP_MAX + 1] = {0};
    for (int q = 0; q < n; q++) {
        int i = p0 + q;
        if (j->codec[i] != 2) {
            zstd_decompress_page(j, w, i);
            continue;
        }
        idx[m] = i;
        off[m + 1] = off[m] + (((size_t)j->ksize[i] + 2 * j->page_tokens + 15) & ~(size_t)15);
        m++;
    }
    if (!m) return;
    size_t W = 2 * (j->frame / j->page_tokens) / j->lanes;
    uint8_t* tmp = worker_tmp(w, off[m] + (size_t)m * W * j->page_tokens);
    const uint8_t* in[RANS_GROUP_MAX];
    uint8_t *k[RANS_GROUP_MAX], *v[RANS_GROUP_MAX];
    int32_t bad[RANS_GROUP_MAX];
    for (int r = 0; r < m; r++) {
        gather(j, idx[r], tmp + off[r], (size_t)j->ksize[idx[r]]);
        in[r] = tmp + off[r];
        k[r] = (uint8_t*)j->k_ptrs[idx[r]];
        v[r] = (uint8_t*)j->v_ptrs[idx[r]];
    }
    rans_dec(j, m, in, k, v, bad, tmp + off[m]);
    for (int r = 0; r < m; r++) {
        int i = idx[r];
        if (bad[r])
            j->bad[i] = 1;
        else if (j->crc && page_crc(k[r], v[r], j->frame) != j->crc[i])
            j->bad[i] = 2;
        if (j->bad[i]) atomic_fetch_add(&j->errors, 1);
    }
}

// Compress n pages (K at k_ptrs[i], V at v_ptrs[i]) into their reserved segments: as zstd, or with
// fc != NULL as rANS (page_tokens, lanes as for kvz_rans_encode); a page whose blob is not smaller
// is stored raw. Per page out: ksize / vsize, codec, crc when crc != NULL; bad[i] != 0 on error.
int kvz_compress(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                 uint8_t* arena, uint64_t seg_bytes, const int32_t* segs, int max_seg, int32_t* ksize,
                 int32_t* vsize, int8_t* codec, uint32_t* crc, int32_t* bad, const uint32_t* fc,
                 int page_tokens, int lanes) {
    if (fc && !rans_shape_ok(frame, page_tokens, lanes)) return -1;
    job_t j = {.ctx = c, .fn = compress_page, .n = n, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs,
               .frame = frame, .arena = arena, .seg_bytes = seg_bytes, .segs = segs,
               .max_seg = max_seg, .ksize = ksize, .vsize = vsize, .codec = codec, .crc = crc,
               .bad = bad, .fc = fc, .page_tokens = page_tokens, .lanes = lanes};
    return run(&j);
}

// Decompress n pages from their segments into K at k_ptrs[i], V at v_ptrs[i]; checks crc when
// crc != NULL (bad[i] = 2 on a mismatch). With dt != NULL (the rANS decode table) a worker takes up
// to RANS_POOL_GROUP consecutive pages and decodes their codec 2 pages together.
int kvz_decompress(kvz_ctx* c, int n, const uint64_t* k_ptrs, const uint64_t* v_ptrs, uint64_t frame,
                   uint8_t* arena, uint64_t seg_bytes, const int32_t* segs, int max_seg,
                   const int32_t* ksize, const int32_t* vsize, const int8_t* codec,
                   const uint32_t* crc, int32_t* bad, const uint32_t* dt, int page_tokens, int lanes) {
    if (dt && !rans_shape_ok(frame, page_tokens, lanes)) return -1;
    int group = dt ? n / c->threads : 1;
    group = group < 1 ? 1 : group > RANS_POOL_GROUP ? RANS_POOL_GROUP : group;
    job_t j = {.ctx = c, .fn = decompress_group, .n = (n + group - 1) / group, .pages = n,
               .group = group, .k_ptrs = k_ptrs, .v_ptrs = v_ptrs, .frame = frame, .arena = arena,
               .seg_bytes = seg_bytes, .segs = segs, .max_seg = max_seg, .ksize = (int32_t*)ksize,
               .vsize = (int32_t*)vsize, .codec = (int8_t*)codec, .crc = (uint32_t*)crc, .bad = bad,
               .dt = dt, .page_tokens = page_tokens, .lanes = lanes};
    return run(&j);
}
