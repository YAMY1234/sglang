// Fused rollout of the Domino transformer corrector (the DFlash2 Domino draft model's TransformerCorrector.propose, SGLang PR 52165)
// for one decode step: every slot, both corrector blocks, the correction head, the pool scores and the pick / q of every slot, in ONE
// persistent kernel with one 16-CTA thread-block cluster a request (256 threads a CTA; -DD1B_T512: 512).
// Shapes are compile-time constants: 2 blocks, width 256, 4 heads x 64, context window 256, candidate pool 2048, up to 8 slots
// (K = 7 or 8 drafted tokens); the host must decline any other shape.
// Each CTA owns a column slice of every projection (weights re-laid once a plan into K-contiguous [cols][K]; qkv and gate_up in the
// mma.sync m16n8k16 B-fragment order) and the CTAs exchange their slices by DSMEM pushes (st.async + mbarrier complete_tx).
// Precision: BF16 GEMMs with FP32 accumulation, FP32 norm statistics, FP32 head / scores / softmax; the rounding points of the PyTorch
// module (BF16 after every projection, the residual in FP32 rounded once). Sums are reordered (tensor-core and transpose-reduce
// order): results match the FP64 reference within the gate's tolerances, not the PyTorch module bitwise.
// Cross-CTA ordering of exchange-buffer reuse (write-after-read across CTAs; PTX ISA memory consistency model, release / acquire at
// cluster scope), one form a build:
//   D1B_SPARSE (default): the streams are split by position (slot start x0 = local writes only; push destinations x / xb / xc), so
//     every exchange destination is rewritten at least 7 exchanges later; an 8-deep mbarrier ring; one split hardware cluster barrier
//     every 4 exchanges (arrive.release at exchange e % 4 == 0, wait.acquire at e % 4 == 3).
//   D1B_WARCB: a split hardware cluster barrier at every exchange (wait.acquire of phase e-1, then arrive.release).
//   D1B_FOLD: each exchange mbarrier counts NC arrivals; after its leading barrier every CTA release-arrives on each peer's mbarrier.
//   D1B_UNSOUND_XWAR: no ordering of buffer reuse. NOT guaranteed by the PTX memory model: a timing comparison only, never for use.
//   D1B_SPARSE_MB (with SPARSE; sync review): SPARSE's schedule with the split hardware cluster barrier replaced by a release
//     mbarrier a CTA (count NC): at e % P == 0, after its pushes, lane r < NC of the last warp release-arrives
//     (mbarrier.arrive.release.cluster) on CTA r's release mbarrier (self included); at e % P == P - 1 (and at the end while an arrive
//     is pending) every thread waits on its own with try_wait.parity.acquire.cluster under the D1B_DEADLINE_NS trap. The leading
//     bar.sync of the exchange orders every thread's earlier accesses before the elected release (bar.sync synchronizes-with).
// Test-only builds: MUT_SPARSE_SKIP (with SPARSE) / MUT_FOLD_SKIP (with FOLD) plant one missing arrive: the run must hang (and trap
// at the deadline where the wait is an mbarrier wait). Params.mut plants numeric mutants for the gate; Params.abl = timing ablations.
// Every mbarrier wait traps after D1B_DEADLINE_NS of %globaltimer (default 20 s, fail closed); the hardware cluster-barrier waits
// (SPARSE, WARCB) have no deadline; SPARSE_MB has none between the first and the last cl_sync.
// -DD1B_PDL: programmatic dependent launch (d1b_launch sets ProgrammaticStreamSerialization); mbarrier init, the norm weights and the
// s.an zero rows run before griddepcontrol.wait; every other input is read after it (PTX 9.7.15.14).
// Schedule check (test build -DD1B_SCHEDCHK, SPARSE only): thread 0 of every CTA records the exchange index of its last cluster
// arrive and the arrive its last cluster wait completed; before every push it counts a violation if (a) the destination's previous
// push p has no completed wait whose arrive is >= p + 1 (peers read p's data before the leading barrier of p + 1, and only an arrive
// after that barrier releases those reads), or (b) the mbarrier ring slot's previous use e has no completed wait whose arrive is
// >= e + 1. It observes the executed arrive / wait sequence, not the period constant. CTA 0 writes the count and the first
// violation (kind, destination, previous use, exchange, covered arrive) to P.prof[b * 24 + 0..5]. Must-fail test builds:
// -DD1B_SPARSE_P=5u and -DMUT_SPARSE_DROP8 (the arrive at exchange 8 and its wait dropped by every CTA).
#include <cstdint>
#include <cmath>
#include <cuda_runtime.h>
#include <cstdio>
#include <mutex>
#include <thread>
#include <atomic>
#include <chrono>
// dv2 DV2R121.2 fail-loud NaN counter (apply_nanfix4.py v4; LEAD 11-30 07:46): device side = one relaxed atomicAdd + one record store
// per non-finite (request row, slot), no printf in any kernel (a printf call slows this kernel even when it never runs); host side =
// dv2_nf_count() / dv2_nf_records() and a poller thread (started by the first d1b_launch) that print one DV2_NONFINITE line per event.
static __device__ unsigned long long dv2_nf_n = 0ull;
static __device__ unsigned int dv2_nf_rec[1024];
static __device__ __forceinline__ bool dv2_nf_bad(float x) { return !(fabsf(x) <= 3.402823466e+38f); }  // NaN or inf
static std::mutex dv2_nf_mu;
static unsigned long long dv2_nf_shown = 0ull;  // events already printed by this process (guarded by dv2_nf_mu)
static std::atomic<int> dv2_nf_stop{0};
static std::once_flag dv2_nf_once;
static std::atomic<unsigned long long> dv2_nf_host{0ull};  // dv2 NANDUMP v0.1: the poller's newest count (host only)
struct Dv2NfStop { ~Dv2NfStop() { dv2_nf_stop.store(1); } };
static Dv2NfStop dv2_nf_stopper;
// print the events (dv2_nf_shown, n]; the caller holds dv2_nf_mu and passes a count whose events are complete (read after a sync, or
// one poll old). st == nullptr: synchronous copies.
static void dv2_nf_show(unsigned long long n, cudaStream_t st) {
  if (n == ~0ull || n <= dv2_nf_shown) return;
  const unsigned long long k0 = dv2_nf_shown, k1 = n < 1024ull ? n : 1024ull;
  if (k0 < k1) {
    static unsigned int r[1024];
    const size_t bytes = sizeof(unsigned int) * (size_t)(k1 - k0), off = sizeof(unsigned int) * (size_t)k0;
    cudaError_t e = st ? cudaMemcpyFromSymbolAsync(r, dv2_nf_rec, bytes, off, cudaMemcpyDeviceToHost, st)
                       : cudaMemcpyFromSymbol(r, dv2_nf_rec, bytes, off, cudaMemcpyDeviceToHost);
    if (st && e == cudaSuccess) e = cudaStreamSynchronize(st);
    if (e != cudaSuccess) return;
    for (unsigned long long k = k0; k < k1; ++k) {
      printf("DV2_NONFINITE lib d1b row %u slot %u raw_pick -1 count %llu (non-finite drafter scores for this request row; dv2 NaN guard: pick = cand[row, 0] when no index survived)\n", r[k - k0] >> 8, r[k - k0] & 255u, k + 1ull);
      fflush(stdout);
    }
  }
  if (n > 1024ull) { printf("DV2_NONFINITE_TOTAL lib d1b count %llu (records kept for the first 1024 events only)\n", n); fflush(stdout); }
  dv2_nf_shown = n;
}
static void dv2_nf_poll(int dev) {
  cudaStreamCaptureMode md = cudaStreamCaptureModeRelaxed;
  // midx MIDXR141.1 G0CTX fix: bind this new thread to the rank's device BEFORE any other CUDA runtime call. A fresh host thread's
  // current device is 0, so the capture-mode call below, made first, opened a primary context on device 0 in TP ranks 1-3
  // (rhea:187117 / 185548: GPU 0 -6141 MiB = 3 x 1.99 GiB under EAGER loading; control g0ctx 20261130-144347 MEASURED it).
  if (cudaSetDevice(dev) != cudaSuccess) return;
  cudaThreadExchangeStreamCaptureMode(&md);  // never trips another thread's graph capture
  cudaStream_t st = nullptr;
  if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return;
  printf("DV2_NFC_ARMED lib d1b dev %d (host poller, 200 ms)\n", dev); fflush(stdout);
  unsigned long long prev = 0ull;
  while (!dv2_nf_stop.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    unsigned long long n = 0ull;
    if (cudaMemcpyFromSymbolAsync(&n, dv2_nf_n, sizeof(n), 0, cudaMemcpyDeviceToHost, st) != cudaSuccess) break;
    if (cudaStreamSynchronize(st) != cudaSuccess) break;
    { std::lock_guard<std::mutex> g(dv2_nf_mu); dv2_nf_show(prev, st); }  // events counted at least one poll ago
    prev = n;
    dv2_nf_host.store(n);  // dv2 NANDUMP v0.1
  }
}
static inline void dv2_nf_arm() {
  std::call_once(dv2_nf_once, [] { int d = 0; if (cudaGetDevice(&d) == cudaSuccess) std::thread(dv2_nf_poll, d).detach(); });
}
extern "C" unsigned long long dv2_nf_count() {
  unsigned long long h = 0ull;
  if (cudaMemcpyFromSymbol(&h, dv2_nf_n, sizeof(h)) != cudaSuccess) return ~0ull;
  std::lock_guard<std::mutex> g(dv2_nf_mu);
  dv2_nf_show(h, nullptr);
  return h;
}
extern "C" unsigned long long dv2_nf_host_count() { return dv2_nf_host.load(); }  // dv2 NANDUMP v0.1: no CUDA call
extern "C" int dv2_nf_records(unsigned int* out, int n) {
  if (n > 1024) n = 1024;
  if (n <= 0) return 0;
  return cudaMemcpyFromSymbol(out, dv2_nf_rec, sizeof(unsigned int) * (size_t)n) == cudaSuccess ? n : -1;
}
#include <cuda_bf16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#if !defined(D1B_FOLD) && !defined(D1B_UNSOUND_XWAR) && !defined(D1B_WARCB) && !defined(D1B_SPARSE)
#define D1B_SPARSE  // the default ordering form
#endif
#if (defined(D1B_FOLD) + defined(D1B_UNSOUND_XWAR) + defined(D1B_SPARSE) + defined(D1B_WARCB)) > 1
#error "choose one of D1B_SPARSE, D1B_WARCB, D1B_FOLD, D1B_UNSOUND_XWAR"
#endif
#if defined(MUT_SPARSE_SKIP) && !defined(D1B_SPARSE)
#error "MUT_SPARSE_SKIP plants into the SPARSE form"
#endif
#if defined(MUT_FOLD_SKIP) && !defined(D1B_FOLD)
#error "MUT_FOLD_SKIP plants into the FOLD form"
#endif
#if defined(D1B_MB_SR) && defined(D1B_MB_UNSOUND_RLXARR)
#error "D1B_MB_SR and the relaxed-arrive control are exclusive"
#endif
#if (defined(D1B_MB_SR) || defined(D1B_MB_ONEPOLL) || defined(D1B_MB_PRE) || defined(D1B_MB_UNSOUND_RLXARR) || defined(D1B_MB_UNSOUND_RLXWAIT)) && !defined(D1B_SPARSE_MB)
#error "the D1B_MB_* variants work on -DD1B_SPARSE_MB"
#endif
#if defined(D1B_SPARSE_MB) && (!defined(D1B_SPARSE) || defined(D1B_T512))
#error "D1B_SPARSE_MB is a variant of the SPARSE form (256-thread build)"
#endif
// D1BLV (dv2 DV2R303.4, 12-05 PST): d1t's bitwise levers ported to d1b (the c <= 8 tier), on by default; -DD1B_LV_OFF builds the
// previous code (745f6538). In the served form (SPARSE_MB, 256 threads), D1TBW's four (kit d1tbw unit PASS on d1t, 12-03):
//   PHMASK  the SPARSE_MB mbarrier phase bits live in one register bit mask (bits 0-7 the ring's exchange mbarriers, bit 8 the
//           release mbarrier) instead of the dynamically indexed local array ph[9]; same mbarrier instructions, scopes and parities;
//   BFLY    the rmsnorm row sums by a per-row xor butterfly (same pairs and operand order on the lanes that are read);
//   PUSHC   the exchange push loop dispatched to compile-time slice lengths (same idx -> (peer, j, r, i) map, same st.async set);
//   WAITFP  one mbarrier try_wait before the deadline loop (same instruction, scope and parity).
// In every build: HSKIP-V (HP, kit d1thp unit PASS on d1t, 12-03): the history attention skips the value step of masked keys
// (a masked key adds wj = 0 and fmaf(0, 0, o) = o; nk is warp-uniform). No memory-sync edge is added or changed.
// Test plants (never serve): MUT_PHMASK_NOFLIP (exchange 9 keeps its stale ring bit), MUT_HSKIP_K0 (also skips key 0 when nk >= 2).
#ifndef D1B_LV_OFF
#if defined(D1B_SPARSE_MB) && !defined(D1B_T512)
#define D1B_PHMASK
#define D1B_BFLY
#define D1B_PUSHC
#define D1B_WAITFP
#endif
#define D1B_HSKIP_V
#endif
#if defined(D1B_PHMASK) && !defined(D1B_SPARSE_MB)
#error "D1B_PHMASK is for the SPARSE_MB form"
#endif
#if defined(MUT_PHMASK_NOFLIP) && !defined(D1B_PHMASK)
#error "MUT_PHMASK_NOFLIP plants into D1B_PHMASK"
#endif
#if defined(MUT_HSKIP_K0) && !defined(D1B_HSKIP_V)
#error "MUT_HSKIP_K0 plants into D1B_HSKIP_V"
#endif
// NOTRAIL (dv2 DV2R313.3, 12-05 PST; RIG ONLY until the LEAD's reviewer + skeptic review): -DD1B_NOTRAIL (loader word
// SGLANG_DV2_D1B_NOTRAIL=1) drops exch_push's trailing __syncthreads in the served form (SPARSE_MB, 256 threads). Every thread already
// waits on the exchange mbarrier itself (try_wait.parity.acquire.cluster) and runs its own fence.proxy.async.shared::cta, so its reads
// of the received data are ordered by its own acquire. The only accesses the trailing barrier ordered on its own are those between the
// leading and the trailing barrier: the push loop's reads of s.xbuf[p], the mbarrier / relb operations, and thread 0's SCHEDCHK / stamp
// words. The next generic write of s.xbuf[p] is two exchanges later (xp flips at every EXCH; every s.xbuf write indexes [xp]), behind
// the next exchange's leading __syncthreads; thread 0 re-arms a ring mbarrier 8 exchanges later and every relb wait / arrive follows a
// leading barrier. Without the word the kernel is D1BLV's (a92d26d9). Write-up: lanes/dv2/DESIGN_ROLLX_1205.md s13.
// TEST ONLY (kit ntlv; dv2_nt() bits >= 2; the loader refuses them without SGLANG_TEST_DV2_NT_MUT=1): D1B_JITTER (sleeps in the push
// loop and after the wait), MUT_NT_XP1 (one staging buffer: xp never flips), MUT_NOWAIT (no blocking wait), MUT_NOTRAIL_NOLEAD (no
// leading barrier either).
#if defined(D1B_NOTRAIL) && (!defined(D1B_SPARSE_MB) || defined(D1B_T512) || !defined(D1B_PHMASK) || !defined(D1B_WAITFP))
#error "D1B_NOTRAIL is a form of the D1BLV SPARSE_MB 256-thread build"
#endif
#if defined(MUT_NOTRAIL_NOLEAD) && !defined(D1B_NOTRAIL)
#error "MUT_NOTRAIL_NOLEAD plants into D1B_NOTRAIL"
#endif
#if defined(MUT_NOWAIT) && !defined(D1B_WAITFP)
#error "MUT_NOWAIT plants into the D1B_WAITFP wait"
#endif
#ifdef MUT_NT_XP1
#define D1B_XPF(x) ((void)0)  // TEST ONLY plant: one staging buffer
#else
#define D1B_XPF(x) ((x) ^= 1)
#endif
// X3G (dv2 DV2R313.3, 12-05 PST; RIG ONLY): -DD1B_X3G (loader word SGLANG_DV2_D1B_X3G=1) pushes the cross_q slice (destination
// s.qh) only to the NC / HEADS CTAs of the pusher's head group, the only CTAs that read those columns (qv = &s.qh[st][my_head * HD]);
// for that exchange each CTA arms expect_tx = (NC / HEADS) * len * 4 bytes. Same values, fewer destinations. No other edge changes:
// the same mbarrier, arrival count, parity, release schedule and wait. TEST ONLY plants: MUT_X3G_TX (expect_tx keeps ncta * len * 4:
// the wait must trap), MUT_X3G_BASE (pushes go to the next head group).
#if defined(D1B_X3G) && (!defined(D1B_PUSHC) || !defined(D1B_SPARSE_MB) || defined(D1B_T512))
#error "D1B_X3G is a form of the D1BLV SPARSE_MB 256-thread build (PUSHC dispatch)"
#endif
#if (defined(MUT_X3G_TX) || defined(MUT_X3G_BASE)) && !defined(D1B_X3G)
#error "MUT_X3G_* plant into D1B_X3G"
#endif
#ifndef D1B_SPARSE_P
#define D1B_SPARSE_P 4u  // SPARSE: one split cluster barrier every P exchanges (arrive at e % P == 0, wait at e % P == P - 1)
#endif
#if defined(D1B_SPARSE) && (D1B_SPARSE_P != 4u) && !defined(D1B_SCHEDCHK)
#error "D1B_SPARSE_P != 4 exists only as a schedule-check test build (the reuse distance of 7 needs P = 4)"
#endif
#if (defined(D1B_SCHEDCHK) || defined(MUT_SPARSE_DROP8)) && !defined(D1B_SPARSE)
#error "D1B_SCHEDCHK / MUT_SPARSE_DROP8 work on the SPARSE form"
#endif
#define SP_WAIT(e) ((((unsigned)(e)) % D1B_SPARSE_P) == D1B_SPARSE_P - 1u)
#define SP_ARR(e) ((((unsigned)(e)) % D1B_SPARSE_P) == 0u)
#ifdef D1B_SPARSE
#define XS0 s.x0   // slot-start streams
#define XSOUT s.xc // the last block's output streams
#else
#define XS0 s.x
#define XSOUT s.x
#endif
#ifndef D1B_WE
#define D1B_WE 0  // V2PORT v0.52 (RIG ONLY, -DD1B_WE=<mask>, design note): weight slices issued before the preceding exchange
#endif
#ifdef MUT_WE
#define WE_MO 2  // TEST ONLY plant (-DMUT_WE): the early loads read the next warp's column pair (its unit must FAIL)
#else
#define WE_MO 0
#endif
#ifndef D1B_MWE
#define D1B_MWE 0  // dv2 DV2R313.5 (RIG ONLY, -DD1B_MWE=<mask>): MMA weight tiles issued before the norm in front of them: 1 qkv tiles
                   // before the self norm, 2 gate_up tiles before the MLP norm, 4 gate_up tiles before the cross_out exchange (replaces 2)
#endif
#if D1B_MWE && defined(D1B_T512)
#error "D1B_MWE: the 256-thread MMA path only"
#endif
#if D1B_MWE < 0 || D1B_MWE > 7
#error "D1B_MWE: a mask 0-7"
#endif
#ifdef MUT_MWE
#define MWE_MO 1  // TEST ONLY plant (-DMUT_MWE): the early tiles are warp ^ 1's (its unit must FAIL)
#else
#define MWE_MO 0
#endif
#ifndef D1B_HPV
#define D1B_HPV 0  // dv2 DV2R313.7 (RIG ONLY, -DD1B_HPV=<form>, make_hpv.py): history keys / values as bf16x2 pairs: 1 PRIV (lane-private
                   // words a warp, both streams store; no own-slot select), 2 PAIR (the stream-0 copy as pairs; the select stays)
#endif
#if D1B_HPV < 0 || D1B_HPV > 2
#error "D1B_HPV: a form 0-2"
#endif
#if D1B_HPV && (defined(D1B_T512) || defined(D1B_KC) || !defined(D1B_HSKIP_V))
#error "D1B_HPV: the 256-thread SMAX form with HSKIP-V only"
#endif
#ifdef MUT_HPV
#define HPV_SWAP 1  // TEST ONLY plant (-DMUT_HPV): the key pair is stored swapped, (k[32 + lane], k[lane]) (its unit must FAIL)
#else
#define HPV_SWAP 0
#endif
#ifndef D1B_DEADLINE_NS
#define D1B_DEADLINE_NS 20000000000ull  // an mbarrier wait longer than this traps (fail closed)
#endif

constexpr int NC = 16;      // CTAs per cluster (one request)
#ifdef D1B_T512
constexpr int T = 512;      // threads per CTA: 16 warps, so every GEMV phase runs one column (or one K half of an MMA tile) a warp
#else
constexpr int T = 256;      // threads per CTA
#endif
constexpr int NWARP = T / 32;
constexpr int NCW = 16 / NWARP;  // columns a warp in the 16-column GEMV phases (2 or 1)
constexpr int NPH = NWARP / 4;   // pool-score partial sums a candidate (D split NPH ways)
constexpr int D = 256;      // corrector width
constexpr int HEADS = 4, HD = 64, HALF = 32;
constexpr int WIN = 256;    // context window
constexpr int POOL = 2048;  // candidate pool
constexpr int SMAX = 8;     // max slots (K = 7 or 8)
constexpr int NBLK = 2;     // corrector blocks
constexpr int ROWS_C = WIN / (NC / HEADS);  // window rows per CTA (64)
constexpr int CAND_C = POOL / NC;           // pool candidates per CTA (128)
constexpr int QKV_C = 3 * D / NC;           // qkv columns per CTA (48: 6 a warp)
constexpr int KS = 72;      // pre-rotated key row stride (floats): 2 lanes a row, interleaved 16 B chunks, conflict-free
constexpr int PWS = 264;    // pool row stride (BF16)
constexpr int XBUF = 256;   // exchange slot floats per parity (max: context partials 2 x 66)
#ifndef D1B_ANC_STRIDE      // dv2 ANCSTRIDE v0.1 (DV2R335.6): the anchor ids' element stride (8 = read in place from the block-major
#define D1B_ANC_STRIDE 1    // input-ids view; 1 = the contiguous [B] copy, as before)
#endif

struct Params {
  // per request
  const __nv_bfloat16* tok_table;  // [V, D]
  const int64_t* anchors;          // [B]
  const float* pre;                // [B, S, 2D] FP32: input_hidden(hidden) (rounded to BF16 here) || embed_proj.0 hidden part
  const __nv_bfloat16* unary;      // [B, S, POOL]
  const int64_t* cand;             // [B, POOL]
  const __nv_bfloat16* ep2;        // [V, D] embed_proj.2 weight (the pool rows are gathered in-kernel)
  const __nv_bfloat16* ctx;        // [B, WIN, NBLK, 2 * D]
  const uint8_t* valid;            // [B, WIN]
  const float* ccos;               // [WIN, HALF]
  const float* csin;               // [WIN, HALF]
  // weights, per block j, K-contiguous ([out cols][in k]; the field names follow the plan tensors they are re-laid from)
  const __nv_bfloat16* norm_self[NBLK];
  const __nv_bfloat16* norm_cross[NBLK];
  const __nv_bfloat16* norm_mlp[NBLK];
  const __nv_bfloat16* qkv_t[NBLK];    // [S, 3D, D]
  const __nv_bfloat16* self_out_t[NBLK];  // [D, D]
  const __nv_bfloat16* cross_q_t[NBLK];   // [S, D, D]
  const __nv_bfloat16* cross_out_t[NBLK]; // [D, D]
  const __nv_bfloat16* gate_up_t[NBLK];   // [8D, D] (gate rows 0..4D-1, up rows 4D..8D-1)
  const __nv_bfloat16* down_t[NBLK];      // [D, 4D]
  const __nv_bfloat16* norm_out;   // [D]
  const float* state_t;            // [D out, D in] FP32
  float eps_blk, eps_out;
  // sampling
  const float* temps;              // [B]
  const uint8_t* greedy;           // [B]
  const float* noise;              // [B, S, POOL] Exp(1)
  int S;
  int abl;                         // timing ablations (results wrong): bit0 exchanges move no data (not valid with the split-barrier
                                   // forms SPARSE / WARCB); bit1 GEMVs skipped (no loads, no FMAs); 0 for every real use
  int mut;                         // planted mutants for the gate (0 = none; 1 = context key rotation sign flipped; 2 = no self key in history)
  // outputs
  int64_t* picks;                  // [B, S]
  float* q;                        // [B, S, POOL]
  float* head_in;                  // [B, S, D] (debug: embed_proj.0 output before SiLU)
  long long* prof;                 // schedule-check report (D1B_SCHEDCHK builds only); otherwise unused
};


__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ldbf(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void cl_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ float warp_sum(float v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ void cvt8(const uint4& r, float (&w)[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
  for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(p[e]); w[2 * e] = f.x; w[2 * e + 1] = f.y; }
}
__device__ __forceinline__ void ld8(const float* p, float (&v)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Register transpose-reduce of N (power of 2) per-lane partials over the 32 lanes, fixed order (deterministic). Returns the full sum of
// value index lane >> (5 - log2 N); lanes sharing an index hold bitwise-equal sums.
template <int N>
__device__ __forceinline__ float treduce(float (&v)[N], int lane) {
  constexpr int L = (N >= 32) ? 5 : (N >= 16) ? 4 : (N >= 8) ? 3 : (N >= 4) ? 2 : (N >= 2) ? 1 : 0;
#pragma unroll
  for (int st = 0; st < L; ++st) {  // linear induction: fully unrolled, v stays in registers
    const int h = N >> (st + 1), o = 16 >> st;
    const bool hi = (lane & o) != 0;
#pragma unroll
    for (int k = 0; k < N / 2; ++k) {
      if (k < h) {
        const float keep = hi ? v[k + h] : v[k];
        const float send = hi ? v[k] : v[k + h];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, o);
      }
    }
  }
  float r = v[0];
#pragma unroll
  for (int st = L; st < 5; ++st) r += __shfl_xor_sync(0xffffffffu, r, 16 >> st);
  return r;
}

#ifdef D1B_KC
// V2PORT v0.51 (RIG ONLY, -DD1B_KC, design note): history attention over the first N key rows only, N = the smallest of 2 / 4 / 8 that
// holds the nk live keys (nk is CTA-uniform: no divergence). Bitwise equal to the SMAX form: treduce<N> sums every key over the same lane
// butterfly (lane bits 16, 8, 4, 2, 1 in that order) for any N; the max is exact; the value loop adds the live keys in the same order, and a
// dropped key would have added weight 0 times value 0 (an exact identity on den / o0 / o1, which start at +0 and never become -0).
template <int N>
__device__ __forceinline__ void hattn_kc(const __nv_bfloat16* hb, const float* kvi, float q0, float q1, int i, int nk, int lane,
                                         float& o0, float& o1, float& den) {
  constexpr int SH = (N == 8) ? 2 : (N == 4) ? 3 : 4;  // treduce<N>: the score of key lane >> SH
  constexpr int HS = HEADS * 2 * HD;                    // hist stride of one key row (BF16)
  float pv[N];
#pragma unroll
  for (int jj = 0; jj < N; ++jj) {
    const __nv_bfloat16* hj = hb + jj * HS;
    const float k0 = (jj == i) ? kvi[lane] : __bfloat162float(hj[lane]);
    const float k1 = (jj == i) ? kvi[32 + lane] : __bfloat162float(hj[32 + lane]);
    pv[jj] = fmaf(q0, k0, q1 * k1);
  }
  const float scj = treduce<N>(pv, lane);
  const bool kok = (lane >> SH) < nk;
  float top = kok ? scj : -INFINITY;
#pragma unroll
  for (int o = 1 << SH; o < 32; o <<= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
  const float wk = kok ? __expf(scj - top) : 0.f;
  den = 0.f; o0 = 0.f; o1 = 0.f;
#pragma unroll
  for (int jj = 0; jj < N; ++jj) {
    const float wj = __shfl_sync(0xffffffffu, wk, jj << SH);
    const __nv_bfloat16* hj = hb + jj * HS;
    const bool ok = jj < nk;
    const float v0 = ok ? ((jj == i) ? kvi[HD + lane] : __bfloat162float(hj[HD + lane])) : 0.f;
    const float v1 = ok ? ((jj == i) ? kvi[HD + 32 + lane] : __bfloat162float(hj[HD + 32 + lane])) : 0.f;
    den += wj; o0 = fmaf(wj, v0, o0); o1 = fmaf(wj, v1, o1);
  }
}
#endif

// Weight slice of NCW columns, NQ chunks of 8 k a lane (K = 256 * NQ), from K-contiguous BF16 [cols][K].
template <int NCW, int NQ>
struct WB { uint4 w[NCW * NQ]; };
template <int NCW, int NQ>
__device__ __forceinline__ void wload(WB<NCW, NQ>& r, const __nv_bfloat16* Wk, int col0, int lane, bool skip) {
  if (skip) return;
#pragma unroll
  for (int c = 0; c < NCW; ++c)
#pragma unroll
    for (int q = 0; q < NQ; ++q)
      r.w[c * NQ + q] = __ldg(reinterpret_cast<const uint4*>(Wk + (size_t)(col0 + c) * (D * NQ) + (lane + 32 * q) * 8));
}
// FP32 state weights [cols][256]: NCW2 columns, chunks (lane + 32 q) * 4, q = 0, 1
template <int NCW2>
struct WS { uint4 w[2 * NCW2]; };
template <int NCW2>
__device__ __forceinline__ void wload_state(WS<NCW2>& r, const float* Wk, int col0, int lane, bool skip) {
  if (skip) return;
#pragma unroll
  for (int c = 0; c < NCW2; ++c)
#pragma unroll
    for (int q = 0; q < 2; ++q) r.w[c * 2 + q] = __ldg(reinterpret_cast<const uint4*>(Wk + (size_t)(col0 + c) * D + (lane + 32 * q) * 4));
}

// K = 256, 2 rows: lane inputs in[r][e] = row r, k = lane * 8 + e. NP = padded columns a row (2 * NP a power of 2).
template <int NCW, int NP>
__device__ __forceinline__ float gemv_rows2(const WB<NCW, 1>& wr, const float (&in)[2][8], int lane, bool skip) {
  float acc[2 * NP];
#pragma unroll
  for (int c = 0; c < NP; ++c) { acc[c] = 0.f; acc[NP + c] = 0.f; }
  if (!skip) {
#pragma unroll
    for (int c = 0; c < NCW; ++c) {
      float w[8]; cvt8(wr.w[c], w);
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { a0 = fmaf(in[0][e], w[e], a0); a1 = fmaf(in[1][e], w[e], a1); }
      acc[c] = a0; acc[NP + c] = a1;
    }
  }
  return treduce<2 * NP>(acc, lane);
}
// down: K = 1024 from SMEM h rows (chunks (lane + 32 q) * 8), NCW2 columns, 2 rows -> index lane >> (5 - log2(2 NCW2)) = r * NCW2 + col
template <int NCW2>
__device__ __forceinline__ float gemv_down(const WB<NCW2, 4>& wr, const float* h0, const float* h1, int lane, bool skip) {
  float acc[2 * NCW2];
#pragma unroll
  for (int q = 0; q < 2 * NCW2; ++q) acc[q] = 0.f;
  if (!skip) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float i0[8], i1[8];
      ld8(h0 + (lane + 32 * q) * 8, i0); ld8(h1 + (lane + 32 * q) * 8, i1);
#pragma unroll
      for (int c = 0; c < NCW2; ++c) {
        float w[8]; cvt8(wr.w[c * 4 + q], w);
#pragma unroll
        for (int e = 0; e < 8; ++e) { acc[c] = fmaf(i0[e], w[e], acc[c]); acc[NCW2 + c] = fmaf(i1[e], w[e], acc[NCW2 + c]); }
      }
    }
  }
  return treduce<2 * NCW2>(acc, lane);
}

// rmsnorm of both stream rows (FP32 statistics, rmsnorm_fp32 formula, no contraction in the scale), the lane's 8 inputs, BF16 values
__device__ __forceinline__ void norm_in(const float* x0, const float* x1, const __nv_bfloat16* w, float eps, int lane, float (&in)[2][8]) {
  float xv[2][8];
  ld8(x0 + lane * 8, xv[0]); ld8(x1 + lane * 8, xv[1]);
  float ss[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float a = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) a = fmaf(xv[r][e], xv[r][e], a);
    ss[r] = a;
  }
  const float red = treduce<2>(ss, lane);  // lanes 0-15: row 0, lanes 16-31: row 1
  const float t0 = __shfl_sync(0xffffffffu, red, 0), t1 = __shfl_sync(0xffffffffu, red, 16);
  const float r0 = rsqrtf((t0 * (1.f / (float)D)) + eps), r1 = rsqrtf((t1 * (1.f / (float)D)) + eps);
  float wv[8]; cvt8(*reinterpret_cast<const uint4*>(w + lane * 8), wv);  // the norm weights' SMEM copy
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    in[0][e] = bf(__fmul_rn(__fmul_rn(xv[0][e], r0), wv[e]));
    in[1][e] = bf(__fmul_rn(__fmul_rn(xv[1][e], r1), wv[e]));
  }
}

constexpr int AS = D + 8;  // A-row stride (BF16): ldmatrix rows 528 B apart, conflict-free
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// one 8-column tile, K = 256: A rows (0, 1 real; 2..15 zero) from SMEM an, B from the fragment-ordered weight tile Wt (8 x 16 B a lane);
// returns row g, columns 2t / 2t + 1 in o0 / o1 for lanes 0-7 (g = lane >> 2 in {0, 1}). Two accumulator chains (even / odd k-steps).
__device__ __forceinline__ void mma_tile256(const __nv_bfloat16* an_sh, const __nv_bfloat16* Wt, int lane, float& o0, float& o1) {
  uint4 wb[8];
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) wb[kp] = __ldg(reinterpret_cast<const uint4*>(Wt) + kp * 32 + lane);
  float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
  // ldmatrix rows 2..15 all read the one zero row an[2] (lane row index clamped to 2): A rows 2..15 are zero, from 3 rows of SMEM.
  const int arow = (lane & 15) < 2 ? (lane & 15) : 2;
  const uint32_t abase = (uint32_t)__cvta_generic_to_shared(an_sh) + (uint32_t)((arow * AS + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(abase + (uint32_t)((kp * 32 + ks * 16) * 2)));
      const uint32_t b0 = ks ? wb[kp].z : wb[kp].x, b1 = ks ? wb[kp].w : wb[kp].y;
      if (ks) mma16816(d1, a, b0, b1); else mma16816(d0, a, b0, b1);
    }
  }
  o0 = d0[0] + d1[0];
  o1 = d0[1] + d1[1];
}
#if D1B_MWE
// dv2 DV2R313.5 MWE: mma_tile256 split into its weight loads (issued early by the caller) and its MMA part; the same operands in the
// same order, so the outputs are mma_tile256's bit for bit.
__device__ __forceinline__ void mma_wload8(const __nv_bfloat16* Wt, int lane, uint4 (&wb)[8]) {
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) wb[kp] = __ldg(reinterpret_cast<const uint4*>(Wt) + kp * 32 + lane);
}
__device__ __forceinline__ void mma_tile256w(const __nv_bfloat16* an_sh, const uint4 (&wb)[8], int lane, float& o0, float& o1) {
  float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
  const int arow = (lane & 15) < 2 ? (lane & 15) : 2;
  const uint32_t abase = (uint32_t)__cvta_generic_to_shared(an_sh) + (uint32_t)((arow * AS + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int kp = 0; kp < 8; ++kp) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(abase + (uint32_t)((kp * 32 + ks * 16) * 2)));
      const uint32_t b0 = ks ? wb[kp].z : wb[kp].x, b1 = ks ? wb[kp].w : wb[kp].y;
      if (ks) mma16816(d1, a, b0, b1); else mma16816(d0, a, b0, b1);
    }
  }
  o0 = d0[0] + d1[0];
  o1 = d0[1] + d1[1];
}
#endif
// the normalized rows of both streams -> SMEM an[0..1] as BF16 (rmsnorm_fp32 formula; every warp computes the row statistics itself)
__device__ __forceinline__ void norm_rows_to_an(const float* x0, const float* x1, const __nv_bfloat16* w, float eps, int lane,
                                                __nv_bfloat16 (*an)[AS]) {
#if defined(D1B_BFLY) && !defined(D1B_T512)
  // D1BLV BFLY (= D1TBW BFLY): the row sums by a per-row xor butterfly (same pairs, same operand order on lane 0 / lane 16,
  // commutative adds elsewhere), no broadcast shuffles; outputs bitwise the previous code's (d1t: kit d1tlo / d1tbw, M).
  float t0, t1;
  float xv[2][8];
  ld8(x0 + lane * 8, xv[0]); ld8(x1 + lane * 8, xv[1]);
  float ss[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float a = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) a = fmaf(xv[r][e], xv[r][e], a);
    ss[r] = a;
  }
  float b0 = ss[0], b1 = ss[1];
#pragma unroll
  for (int o = 16; o; o >>= 1) { b0 += __shfl_xor_sync(0xffffffffu, b0, o); b1 += __shfl_xor_sync(0xffffffffu, b1, o); }
  t0 = b0; t1 = b1;
  const float r0 = rsqrtf((t0 * (1.f / (float)D)) + eps), r1 = rsqrtf((t1 * (1.f / (float)D)) + eps);
  const int d = threadIdx.x;  // T == D: one column a thread
  const float wd = __bfloat162float(w[d]);
  an[0][d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x0[d], r0), wd));
  an[1][d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x1[d], r1), wd));
#else
  float xv[2][8];
  ld8(x0 + lane * 8, xv[0]); ld8(x1 + lane * 8, xv[1]);
  float ss[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float a = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) a = fmaf(xv[r][e], xv[r][e], a);
    ss[r] = a;
  }
  const float red = treduce<2>(ss, lane);
  const float t0 = __shfl_sync(0xffffffffu, red, 0), t1 = __shfl_sync(0xffffffffu, red, 16);
  const float r0 = rsqrtf((t0 * (1.f / (float)D)) + eps), r1 = rsqrtf((t1 * (1.f / (float)D)) + eps);
#ifdef D1B_T512
  const int d = threadIdx.x & (D - 1), rr = threadIdx.x >> 8;  // T == 2 D: one (row, column) a thread
  const float wd = __bfloat162float(w[d]);
  an[rr][d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(rr ? x1[d] : x0[d], rr ? r1 : r0), wd));
#else
  const int d = threadIdx.x;  // T == D: one column a thread
  const float wd = __bfloat162float(w[d]);
  an[0][d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x0[d], r0), wd));
  an[1][d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x1[d], r1), wd));
#endif
#endif  // D1B_BFLY
}
#ifdef D1B_T512
// one K half (k-pairs 4 kh .. 4 kh + 3) of one 8-column tile, same operands and fragment order as mma_tile256; the caller adds the
// two halves (o0, o1 of kh 0 + those of kh 1)
__device__ __forceinline__ void mma_tile_kh(const __nv_bfloat16* an_sh, const __nv_bfloat16* Wt, int lane, int kh, float& o0, float& o1) {
  uint4 wb[4];
#pragma unroll
  for (int kp = 0; kp < 4; ++kp) wb[kp] = __ldg(reinterpret_cast<const uint4*>(Wt) + (kh * 4 + kp) * 32 + lane);
  float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
  const int arow = (lane & 15) < 2 ? (lane & 15) : 2;
  const uint32_t abase = (uint32_t)__cvta_generic_to_shared(an_sh) + (uint32_t)((arow * AS + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int kp = 0; kp < 4; ++kp) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(abase + (uint32_t)(((kh * 4 + kp) * 32 + ks * 16) * 2)));
      const uint32_t b0 = ks ? wb[kp].z : wb[kp].x, b1 = ks ? wb[kp].w : wb[kp].y;
      if (ks) mma16816(d1, a, b0, b1); else mma16816(d0, a, b0, b1);
    }
  }
  o0 = d0[0] + d1[0];
  o1 = d0[1] + d1[1];
}
#endif

#if D1B_HPV
// dv2 DV2R313.7 HPV: a bf16x2 word (lo = a, hi = b) from two floats, rounded as the served BF16 history store rounds them; and back.
__device__ __forceinline__ uint32_t hpk(float a, float b) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
__device__ __forceinline__ float hlo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hhi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
#endif

struct Smem {
  alignas(16) float x[2][D];        // the two streams (BF16 values); SPARSE: = xa (self_out push destination)
#ifdef D1B_SPARSE
  alignas(16) float x0[2][D];       // SPARSE: slot-start streams (local generic writes only)
  alignas(16) float xb[2][D];       // SPARSE: cross_out push destination
  alignas(16) float xc[2][D];       // SPARSE: down push destination (= the block output)
#endif
  alignas(16) float qkv[2][3 * D];  // gathered qkv
  alignas(16) float att[2][D];      // attention outputs (BF16 values)
  alignas(16) float qh[2][D];       // cross queries (head-group form: only my head's 64 columns are written)
  alignas(16) float h[2][4 * D];    // gathered MLP hidden
  alignas(16) float cvec[D];        // head correction (FP32)
  alignas(16) float part[NC][2][HD + 2];  // gathered context partials (m, l, o[64]) a CTA a stream
  alignas(16) float stats[NC][8];
  alignas(16) float cpart[2][4][HD + 2];  // in-CTA context partials (stream, 16-row group)
  float pscs[SMAX][CAND_C];         // my pool scores, every slot (q written at the end)
  float mz[SMAX][4];                // M, Z, greedy pick of every slot
  alignas(16) float xbuf[2][XBUF];  // my exchange slot, by parity
  alignas(8) uint64_t bar[2];       // push-form exchange mbarriers, by exchange parity
#ifdef D1B_SPARSE
  alignas(8) uint64_t bar8[8];      // SPARSE: 8-deep ring by exchange index (a phase is reused 8 exchanges later)
#endif
#ifdef D1B_SPARSE_MB
  alignas(8) uint64_t relb;         // SPARSE_MB: the release mbarrier (count NC; one phase a period of D1B_SPARSE_P exchanges)
#endif
#ifdef D1B_SCHEDCHK
  const float* sc_dst[16];          // schedule check (thread 0): push destinations seen, their last push, the ring slots' last use
  int sc_last[16];
  int sc_ring[8];
  int sc_nd, sc_pend, sc_done;      // destinations seen; exchange of the last arrive; arrive exchange of the last completed wait
  int sc_viol, sc_first[5];         // violations; the first one (kind 1 dst reuse / 2 ring reuse / 3 table full, dst#, prev, exchange, covered)
#endif
  alignas(16) float ps2[NPH][CAND_C];  // pool score partial sums (D split NPH ways)
#ifdef D1B_T512
  alignas(16) float mpart[8][8][4];  // K-half partials of the MMA tiles (kh 1 -> kh 0)
#endif
  float psc[CAND_C];
  float un[SMAX][CAND_C];           // unary scores of my candidates, every slot
  float nz[SMAX][CAND_C];           // max(noise, FLT_MIN) of my candidates, every slot
#if D1B_HPV == 1
  alignas(16) uint32_t hpv[NWARP][NBLK][SMAX][2][32];  // dv2 DV2R313.7 PRIV: lane-private (k, k+32) / (v, v+32) pairs a warp
#elif D1B_HPV == 2
  alignas(16) uint32_t hpv[NBLK][SMAX][HEADS][2][32];  // dv2 DV2R313.7 PAIR: the stream-0 copy as pairs
#else
  alignas(16) __nv_bfloat16 hist[NBLK][SMAX][HEADS][2 * HD];  // stream-0 keys / values a slot (BF16 values: exact)
#endif
  alignas(16) float krot[NBLK][ROWS_C][KS];                   // my window keys of my head, rotated once (FP32)
  alignas(16) __nv_bfloat16 vwin[NBLK][ROWS_C][HD];           // my window values of my head
  uint8_t wvalid[ROWS_C];
  alignas(16) __nv_bfloat16 nw[3 * NBLK + 1][D];  // norm weights: (self, cross, mlp) x block, then output
  alignas(16) __nv_bfloat16 an[3][AS];            // MMA A rows: the normalized streams (rows 0, 1); row 2 = zeros for ldmatrix rows 2..15
  alignas(16) __nv_bfloat16 pw[CAND_C][PWS];                  // my pool rows (padded)
};

// Push exchange: the caller wrote its `len` floats into s.xbuf[p]; every one of the first ncta CTAs st.async's its slice (16 B a
// store) straight into the destination array of every CTA (same SMEM offsets in every CTA), completing tx bytes on the receiver's
// mbarrier; each receiver arms expect_tx = ncta * len * 4 bytes and waits with try_wait.parity.acquire.cluster, then
// fence.proxy.async. The ordering form (header) orders the reuse of destinations and mbarrier phases across CTAs.
// The wait deadline reads %globaltimer.
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); return g; }

// V2PORT v0.49 TEST ONLY (design note; env SGLANG_TEST_DV2_STAMPS=1 -> -DDV2_STAMPS): phase stamps on thread 0 of CTAs 0 and
// 12 of request 0. A stamp takes a word the phase just produced (an SMEM load after the phase's barrier / exchange wait, or a register the
// phase produced); a predicated trap on that word precedes the clock read, so the in-order warp cannot read the clock before the data is
// there (a clock read is not ordered by a barrier; checked in the SASS by the kit). The cycles since the previous stamp go
// to category `cat` by a fire-and-forget red.add into P.prof past the B * 24 counters, 64 a CTA: 0-9 the compute up to an exchange's
// 'slice complete' barrier (0 qkv, 1 self_out, 2 cross_q, 3 context combine, 4 cross_out, 5 gate_up, 6 down, 7 head, 8 stats, 9 J2
// predictor), 24-33 that exchange's push + wait (24 + the same index), 10 prologue, 11 slot / pass setup, 12 self norm, 13 history
// attention, 14 cross norm, 15 context partials, 16 context merge, 17 MLP norm, 18 pool scores, 19 decision, 20 tail, 21 J2 predictor
// merge, 23 other exchanges; the next two slots hold the globaltimer and clock deltas from kernel entry to the last stamp, 63 calls. The rig sizes prof for
// it (B * 24 + 128 <= max_bs * 24). Unstamped builds: the macros are empty and the code is unchanged.
#ifdef DV2_STAMPS
#define DV2_NST 64
struct Pst { unsigned long long* o; long long last; };
__device__ __forceinline__ void pst_red(unsigned long long* a, unsigned long long v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ void pst_take(Pst& q, int cat, uint32_t v) {
  long long n;
  asm volatile("{\n\t.reg .pred q;\n\tsetp.eq.u32 q, %1, 0x7fa5a5a5;\n\t@q trap;\n\tmov.u64 %0, %%clock64;\n\t}" : "=l"(n) : "r"(v) : "memory");
  pst_red(q.o + cat, (unsigned long long)(n - q.last));
  q.last = n;
}
__device__ __forceinline__ uint32_t pst_lds(const void* p) {
  uint32_t v;
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory");
  return v;
}
__device__ __forceinline__ int pst_xcat(Smem& s, const float* d) {
  return d == &s.qkv[0][0] ? 0 : d == &s.x[0][0] ? 1 : d == &s.qh[0][0] ? 2 : d == &s.part[0][0][0] ? 3 : d == &s.xb[0][0] ? 4 :
         d == &s.h[0][0] ? 5 : d == &s.xc[0][0] ? 6 : d == &s.cvec[0] ? 7 : d == &s.stats[0][0] ? 8 : 23;
}
#define PSTP(cat, ptr) do { if (pst.o) pst_take(pst, (cat), pst_lds(ptr)); } while (0)
#define PSTV(cat, val) do { if (pst.o) pst_take(pst, (cat), (uint32_t)(val)); } while (0)
#else
#define PSTP(cat, ptr) do {} while (0)
#define PSTV(cat, val) do {} while (0)
#endif
#ifdef D1B_SPARSE_MB
// SPARSE_MB: every thread waits for the release phase of parity `ph` (all NC CTAs released), then flips its parity bit.
__device__ __forceinline__ void relb_wait(Smem& s, uint32_t& ph) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(&s.relb);
  uint32_t ok = 0, n = 0;
  unsigned long long g0 = 0;
#ifdef D1B_MB_ONEPOLL
  if (threadIdx.x != 0) ok = 1;  // thread 0 polls; the __syncthreads below hands its acquire to every thread
#endif
  while (!ok) {
#ifdef D1B_MB_UNSOUND_RLXWAIT
    asm volatile("{\n\t.reg .pred Q1;\n\tmbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 Q1, [%1], %2;\n\tselp.b32 %0, 1, 0, Q1;\n\t}"
                 : "=r"(ok) : "r"(a), "r"(ph) : "memory");
#else
    asm volatile("{\n\t.reg .pred Q1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 Q1, [%1], %2;\n\tselp.b32 %0, 1, 0, Q1;\n\t}"
                 : "=r"(ok) : "r"(a), "r"(ph) : "memory");
#endif
    if (!ok && ((++n & 255u) == 0)) {  // deadline (fail closed)
      const unsigned long long g = gtimer();
      if (g0 == 0) g0 = g; else if (g - g0 > D1B_DEADLINE_NS) asm volatile("trap;");
    }
  }
#ifdef D1B_MB_ONEPOLL
  __syncthreads();
#endif
  ph ^= 1u;
}
#endif
#ifdef D1B_JITTER
// TEST ONLY (kit ntlv soak): pseudo-random per-thread sleeps (%globaltimer mixed with the thread and block ids).
__device__ __forceinline__ uint32_t jit_hash() {
  unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
  uint32_t x = (uint32_t)(g ^ (g >> 17)) * 2654435761u + threadIdx.x * 40503u + blockIdx.x * 69069u;
  x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
  return x;
}
__device__ __forceinline__ void jit_sleep() { __nanosleep(jit_hash() & 1023u); asm volatile("" ::: "memory"); }  // no load moves above it
__device__ __forceinline__ void jit_push(int peer) {  // asymmetric: only pushes to odd peers sleep long
  const uint32_t x = jit_hash();
  __nanosleep(((peer & 1) && (x & 3u) == 0u) ? 2048u + ((x >> 4) & 4095u) : ((x >> 4) & 127u));
  asm volatile("" ::: "memory");  // the s.xbuf load below stays after the sleep
}
#endif
#ifdef D1B_PUSHC
// D1BLV PUSHC (= D1TBW PUSHC): the push loop body with compile-time LEN / RS (constant divisors); dst_off_me = me * dst_off_per_cta.
template <int LEN, int RS>
__device__ __forceinline__ void push_c(const float* xb, float* dst, int dst_stride, int dst_off_me, uint32_t bar, int t) {
  constexpr int per_row = LEN / RS, nvec = LEN / 4;
  static_assert(LEN % 4 == 0 && LEN % RS == 0, "PUSHC slice");
  for (int idx = t; idx < nvec * NC; idx += T) {
    const int peer = idx / nvec, j = (idx % nvec) * 4;
#ifdef D1B_JITTER
    jit_push(peer);
#endif
    const float4 v = *reinterpret_cast<const float4*>(&xb[j]);
    const int r = j / per_row, i = j % per_row;
    const uint32_t dl = (uint32_t)__cvta_generic_to_shared(dst + r * dst_stride + dst_off_me + i);
    uint32_t rd, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dl), "r"(peer));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(peer));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(rd), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(rb)
                 : "memory");
  }
}
#endif
#ifdef D1B_X3G
// X3G: push_c to the NP CTAs pbase .. pbase + NP - 1 only (same per-peer (j, r, i) map and st.async form as push_c).
template <int LEN, int RS, int NP>
__device__ __forceinline__ void push_cg(const float* xb, float* dst, int dst_stride, int dst_off_me, uint32_t bar, int t, int pbase) {
  constexpr int per_row = LEN / RS, nvec = LEN / 4;
  static_assert(LEN % 4 == 0 && LEN % RS == 0 && NC % NP == 0 && nvec * NP <= T, "X3G slice");
  for (int idx = t; idx < nvec * NP; idx += T) {
    const int peer = pbase + idx / nvec, j = (idx % nvec) * 4;
#ifdef D1B_JITTER
    jit_push(peer);
#endif
    const float4 v = *reinterpret_cast<const float4*>(&xb[j]);
    const int r = j / per_row, i = j % per_row;
    const uint32_t dl = (uint32_t)__cvta_generic_to_shared(dst + r * dst_stride + dst_off_me + i);
    uint32_t rd, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dl), "r"(peer));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(peer));
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 :: "r"(rd), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(rb)
                 : "memory");
  }
}
#endif
__device__ void exch_push(Smem& s, int p, uint32_t* phs, int len, float* dst, int dst_stride, int dst_off_per_cta,
                          int rows_split, int ncta, int me, int abl, int& exn
#ifdef DV2_STAMPS
                          , Pst& pst
#endif
                          ) {
#if defined(D1B_T512) || defined(D1B_PHMASK)
  // the phase bits live in one register as a bit mask (bit = ring slot or parity): no local-memory array
#ifdef D1B_SPARSE
  const uint32_t pslot = (uint32_t)exn & 7u;
#else
  const uint32_t pslot = (uint32_t)p;
#endif
  const uint32_t phase = (phs[0] >> pslot) & 1u;
#else
#ifdef D1B_SPARSE
  uint32_t& phase = phs[exn & 7];
#else
  uint32_t& phase = phs[p];
#endif
#endif
  if (abl & 1) { cl_sync(); __syncthreads(); return; }  // timing ablation (results wrong)
  const int t = threadIdx.x;
#ifndef MUT_NOTRAIL_NOLEAD
  __syncthreads();  // my slice in s.xbuf[p] is complete
#endif
#ifdef DV2_STAMPS
  const int xcat = pst.o ? pst_xcat(s, dst) : 23;
  PSTP(xcat, &s.xbuf[p][0]);
#endif
#ifdef D1B_SPARSE
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s.bar8[exn & 7]);
#else
  const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&s.bar[p]);
#endif
#ifdef D1B_WARCB
  if (exn > 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // phase e-1: every CTA past its leading bar.sync of e-1
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
#endif
#ifdef D1B_SPARSE
#ifdef MUT_SPARSE_DROP8
  const bool sdrop = ((unsigned)exn == 8u || (unsigned)exn == 8u + D1B_SPARSE_P - 1u);  // test build: one pair dropped by every CTA
#else
  constexpr bool sdrop = false;
#endif
#ifdef D1B_SPARSE_MB
#ifdef D1B_PHMASK
  if (!sdrop && SP_WAIT(exn)) { uint32_t rp = (phs[0] >> 8) & 1u; relb_wait(s, rp); phs[0] ^= 1u << 8; }  // PHMASK: bit 8
#else
  if (!sdrop && SP_WAIT(exn)) relb_wait(s, phs[8]);  // the release phase armed P-1 exchanges ago (deadline trap)
#endif
#else
  if (!sdrop && SP_WAIT(exn)) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // the phase armed P-1 exchanges ago
#endif
#if defined(D1B_SPARSE_MB)
  // SPARSE_MB: the release-arrives follow the pushes (below)
#elif defined(MUT_SPARSE_SKIP)
  if (!sdrop && SP_ARR(exn) && !(me == 3 && exn == 8)) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // test plant: must hang
#else
  if (!sdrop && SP_ARR(exn)) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");  // covers every access before this bar.sync
#endif
#ifdef D1B_SCHEDCHK
  if (t == 0) {
    if (!sdrop && SP_WAIT(exn)) s.sc_done = s.sc_pend;  // a cluster wait completes the phase of this thread's last arrive
    if (!sdrop && SP_ARR(exn)) s.sc_pend = exn;
    int k = 0;
    while (k < s.sc_nd && s.sc_dst[k] != dst) ++k;
    int kind = 0, prv = -1;
    if (k == s.sc_nd) {
      if (k == 16) { kind = 3; k = 15; }
      else { s.sc_dst[k] = dst; s.sc_last[k] = -1; s.sc_nd = k + 1; }
    }
    if (!kind && s.sc_last[k] >= 0 && s.sc_done < s.sc_last[k] + 1) { kind = 1; prv = s.sc_last[k]; }
    s.sc_last[k] = exn;
    if (!kind && s.sc_ring[exn & 7] >= 0 && s.sc_done < s.sc_ring[exn & 7] + 1) { kind = 2; prv = s.sc_ring[exn & 7]; }
    s.sc_ring[exn & 7] = exn;
    if (kind) {
      if (s.sc_viol == 0) { s.sc_first[0] = kind; s.sc_first[1] = k; s.sc_first[2] = prv; s.sc_first[3] = exn; s.sc_first[4] = s.sc_done; }
      ++s.sc_viol;
    }
  }
#endif
#endif
#ifdef D1B_FOLD
  if (t >= T - 32 && t < T - 32 + NC && t - (T - 32) != me) {  // warp 7 lanes 0-15: a release-arrive on every peer's bar[p]
    const int peer = t - (T - 32);
#ifdef MUT_FOLD_SKIP
    if (!(me == 3 && peer == 5 && exn == 10)) {  // test plant: CTA 5's exchange-10 phase never completes (must trap)
#else
    {
#endif
      uint32_t rb; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(peer));
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
    }
  }
#endif
#if defined(D1B_SPARSE_MB) && defined(D1B_MB_PRE)
  if (!sdrop && SP_ARR(exn) && t >= T - 32 && t < T - 32 + NC) {  // lane r < NC of the last warp: release-arrive on CTA r's relb
    const int peer = t - (T - 32);
#ifdef MUT_SPARSE_SKIP
    if (!(me == 3 && exn == 8))  // test plant: CTA 3 never releases period 2 (every CTA's wait at exchange 11 must trap)
#endif
    {
      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(&s.relb)), "r"(peer));
#if defined(D1B_MB_UNSOUND_RLXARR)
      asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory");
#elif defined(D1B_MB_SR)
      asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");  // release my CTA's shared::cta accesses (PTX 9.4 pattern)
      asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory");
#else
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory");
#endif
    }
  }
#endif
#ifdef D1B_X3G
  constexpr int X3NP = NC / HEADS;
  const bool x3g = (dst == &s.qh[0][0]);  // the cross_q exchange: only my head group's X3NP CTAs push to me
#ifdef MUT_X3G_TX
  const uint32_t x3tx = (uint32_t)(ncta * len * 4);  // TEST ONLY plant: counts bytes that never come (the wait must trap)
#else
  const uint32_t x3tx = (uint32_t)((x3g ? X3NP : ncta) * len * 4);
#endif
  if (t == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(x3tx) : "memory");
#else
  if (t == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"((uint32_t)(ncta * len * 4)) : "memory");
#endif
  if (me < ncta) {
#ifdef D1B_PUSHC
    // D1BLV PUSHC: exch_push is not inlined, so len / rows_split are runtime values here and the served loop divides by runtime
    // nvec / per_row. Dispatch d1b's six NC 16 slice shapes (qkv, the 16-column streams, context partials, gate_up, head, stats) to
    // loops with compile-time divisors: same idx -> (peer, j, r, i) map, the same st.async set from the same threads.
    const float* xb = &s.xbuf[p][0];
    const int off_me = me * dst_off_per_cta;
#ifdef D1B_X3G
#ifdef MUT_X3G_BASE
    if (x3g) push_cg<32, 2, X3NP>(xb, dst, dst_stride, off_me, bar, t, (((me / X3NP) + 1) % (NC / X3NP)) * X3NP); else  // TEST ONLY plant
#else
    if (x3g) push_cg<32, 2, X3NP>(xb, dst, dst_stride, off_me, bar, t, (me / X3NP) * X3NP); else  // the qh site: len 32, 2 rows
#endif
#endif
    if (rows_split == 2 && len == 2 * QKV_C) push_c<2 * QKV_C, 2>(xb, dst, dst_stride, off_me, bar, t);
    else if (rows_split == 2 && len == 32) push_c<32, 2>(xb, dst, dst_stride, off_me, bar, t);
    else if (rows_split == 1 && len == 2 * (HD + 2)) push_c<2 * (HD + 2), 1>(xb, dst, dst_stride, off_me, bar, t);
    else if (rows_split == 2 && len == 2 * 64) push_c<2 * 64, 2>(xb, dst, dst_stride, off_me, bar, t);
    else if (rows_split == 1 && len == 16) push_c<16, 1>(xb, dst, dst_stride, off_me, bar, t);
    else if (rows_split == 1 && len == 8) push_c<8, 1>(xb, dst, dst_stride, off_me, bar, t);
    else
#endif
    {
    const int per_row = len / rows_split, nvec = len / 4;
    for (int idx = t; idx < nvec * NC; idx += T) {
      const int peer = idx / nvec, j = (idx % nvec) * 4;
#ifdef D1B_JITTER
      jit_push(peer);
#endif
      const float4 v = *reinterpret_cast<const float4*>(&s.xbuf[p][j]);
      const int r = j / per_row, i = j % per_row;
      const uint32_t dl = (uint32_t)__cvta_generic_to_shared(dst + r * dst_stride + me * dst_off_per_cta + i);
      uint32_t rd, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dl), "r"(peer));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(peer));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(rd), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)), "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(rb)
                   : "memory");
    }
    }
  }
#if defined(D1B_SPARSE_MB) && !defined(D1B_MB_PRE)
  if (!sdrop && SP_ARR(exn) && t >= T - 32 && t < T - 32 + NC) {  // lane r < NC of the last warp: release-arrive on CTA r's relb
    const int peer = t - (T - 32);
#ifdef MUT_SPARSE_SKIP
    if (!(me == 3 && exn == 8))  // test plant: CTA 3 never releases period 2 (every CTA's wait at exchange 11 must trap)
#endif
    {
      uint32_t ra; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(&s.relb)), "r"(peer));
#if defined(D1B_MB_UNSOUND_RLXARR)
      asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory");
#elif defined(D1B_MB_SR)
      asm volatile("fence.release.sync_restrict::shared::cta.cluster;" ::: "memory");  // release my CTA's shared::cta accesses (PTX 9.4 pattern)
      asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory");
#else
      asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(ra) : "memory");
#endif
    }
  }
#endif
  uint32_t done = 0;
#ifdef D1B_WAITFP
  // D1BLV WAITFP (= D1TBW WAITFP): one try_wait first (the same instruction, scope and parity); the deadline loop runs only on a miss.
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\tselp.b32 %0, 1, 0, P1;\n\t}"
               : "=r"(done) : "r"(bar), "r"(phase) : "memory");
#ifdef MUT_NOWAIT
  done = 1;  // TEST ONLY plant: no blocking wait (reads race the pushes)
#endif
  if (!done) {
#endif
  unsigned long long t0 = 0;
  uint32_t spins = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%1], %2;\n\tselp.b32 %0, 1, 0, P1;\n\t}"
                 : "=r"(done) : "r"(bar), "r"(phase) : "memory");
    if (!done && ((++spins & 255u) == 0)) {  // deadline (fail closed)
      const unsigned long long now = gtimer();
      if (t0 == 0) t0 = now; else if (now - t0 > D1B_DEADLINE_NS) asm volatile("trap;");
    }
  }
#ifdef D1B_WAITFP
  }
#endif
#if defined(D1B_PHMASK) && defined(MUT_PHMASK_NOFLIP)
  if (exn != 9) phs[0] ^= 1u << pslot;  // test plant: exchange 9 keeps its stale ring bit
#elif defined(D1B_T512) || defined(D1B_PHMASK)
  phs[0] ^= 1u << pslot;
#else
  phase ^= 1u;
#endif
  exn = exn + 1;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#ifndef D1B_NOTRAIL
  __syncthreads();
#endif
#ifdef D1B_JITTER
  jit_sleep();
#endif
#ifdef DV2_STAMPS
  PSTP(24 + xcat, dst);
#endif
}

#define NWP(kind, k) (&s.nw[3 * j + (k)][0])
#define NWOUT(e) __bfloat162float(s.nw[3 * NBLK][(e)])
#ifdef DV2_STAMPS
#define EXCH(len, dst, stride, off, rows, ncta, ab) exch_push(s, xp, ph, len, dst, stride, off, rows, ncta, c, ab, exn, pst)
#else
#define EXCH(len, dst, stride, off, rows, ncta, ab) exch_push(s, xp, ph, len, dst, stride, off, rows, ncta, c, ab, exn)
#endif

// ---- V2PORT v0.53d (RIG ONLY, -DD1B_GATE via SGLANG_DV2_TOGGLE=1; design note): the in-run toggle gate. Two rollout
// modules (d1b = form 0, d1j = form 1) are launched back to back every round in ONE draft graph; each runs only in the rounds of its form
// and otherwise returns right after griddepcontrol.wait (PDL builds: so its completion still implies its predecessor's), before any
// cluster barrier, exchange or DSMEM access, uniformly over the grid. Words (int64, host-allocated, shared by both modules): [0] round R,
// [1] arrivals of the ticker grid, [2] period P >= 1 (the form of round r is (r / P) & 1), [4 + f] rounds of form f, [6 + f] live calls of
// the form-f module, [8 + r % GRING] = globaltimer at round r's tick << 1 | form. The module launched SECOND (tick = 1) advances R: every
// CTA's thread 0 reads R, then fence.acq_rel.gpu + a relaxed atom.add on [1] (release pattern); the CTA whose add returns gridDim.x - 1
// (every other CTA read R before its add) runs atom + fence.acq_rel.gpu (acquire pattern), resets [1] and writes the counters, the stamp
// and R + 1 (kernel-sync-audit bucket 4, sync review: morally strong atomics on one word; the next round's reads are in later grids, ordered by kernel
// boundaries). The first module never writes R, and its reads complete before the second passes griddepcontrol.wait (PDL) or starts.
// Thread 0 decides at entry, __syncthreads_or broadcasts, __reduce_or_sync makes it uniform (v0.53d; no SMEM added). g_gw == nullptr (set_gate never called): always live, no counting.
// -DMUT_GATE (TEST ONLY): the ticker takes round r + 1's form, so at each form switch both modules run or neither does (stale picks; the
// counters disagree with the schedule): its unit must FAIL.
#ifdef D1B_GATE
constexpr long long GRING = 4096;
__constant__ long long* g_gw = nullptr;  // v0.53c: __constant__ (set by d1b_gate_set before any launch): no dependent global load
__constant__ int g_form = 0;
__constant__ int g_tick = 0;
// v0.53c: the decision, at kernel entry, before the PDL prologue. R was last written by an earlier round's ticker, which completed before
// a full-dependency launch that precedes this grid (the sampler's torch kernels between rounds), so a pre-wait read sees it; the module
// launched first never writes R and the ticker writes it only at its end, after its griddepcontrol.wait (dv2_gate_tick).
__device__ __forceinline__ bool dv2_gate_read() {
  int live = 0;
  long long r = 0;
  if (threadIdx.x == 0) {
    live = 1;
    long long* gw = g_gw;
    if (gw != nullptr) {
      asm volatile("ld.relaxed.gpu.s64 %0, [%1];" : "=l"(r) : "l"(gw) : "memory");
      const long long per = gw[2] > 0 ? gw[2] : 1;
      int form = (int)((r / per) & 1);
#ifdef MUT_GATE
      if (g_tick) form = (int)(((r + 1) / per) & 1);
#endif
      live = (form == g_form) ? 1 : 0;
      if (live && blockIdx.x == 0) gw[6 + g_form] += 1;
    }
  }
  // v0.53d: __syncthreads_or gives every thread the CTA's decision in a vector register, which ptxas cannot prove uniform (gate3 SASS:
  // the d1b body lost its uniform-datapath control, BRA.U -> BSSY / BSYNC, +7 us a K7 B1 call); REDUX writes a uniform register, so the
  // branch on it is uniform and the body keeps its served schedule.
  return __reduce_or_sync(0xffffffffu, __syncthreads_or(live) != 0 ? 1u : 0u) != 0u;
}
// v0.53c: the ticker's arrival count and the round advance, at the END of the ticker grid (after its griddepcontrol.wait): every CTA's
// thread 0 fence.acq_rel.gpu + relaxed atom.add (release pattern); the CTA whose add returns gridDim.x - 1 runs fence.acq_rel.gpu (acquire
// pattern), re-reads R (only this CTA writes it, below: no register carries it across the body), resets the count, counts the round's
// form, stamps the ring and stores R + 1 (every CTA of this grid read R at its entry, before its add).
__device__ __forceinline__ void dv2_gate_tick() {
  if (threadIdx.x != 0 || !g_tick) return;
  long long* gw = g_gw;
  if (gw == nullptr) return;
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  const unsigned long long n = atomicAdd(reinterpret_cast<unsigned long long*>(gw + 1), 1ull);
  if (n == (unsigned long long)gridDim.x - 1ull) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    long long r;
    asm volatile("ld.relaxed.gpu.s64 %0, [%1];" : "=l"(r) : "l"(gw) : "memory");
    const long long per = gw[2] > 0 ? gw[2] : 1;
    int form = (int)((r / per) & 1);
#ifdef MUT_GATE
    form = (int)(((r + 1) / per) & 1);
#endif
    unsigned long long ts;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ts));
    gw[1] = 0;
    gw[4 + form] += 1;
    gw[8 + r % GRING] = (long long)((ts << 1) | (unsigned long long)form);
    asm volatile("st.relaxed.gpu.s64 [%0], %1;" :: "l"(gw), "l"(r + 1) : "memory");
  }
}
#endif

#ifdef D1B_GATE
__device__ __forceinline__ void d1b_rollout_body(Params P);
// v0.53c: the gate wrapper. Live: the unchanged body. Dead: griddepcontrol.wait only (PDL builds), so this grid's completion still implies
// its predecessor's (standing ruling W2). Both: the ticker's tick at the end. The decision is uniform over the grid (every CTA reads the
// same R), so no CTA of a cluster enters the body without its peers.
extern "C" __global__ void __cluster_dims__(NC, 1, 1) __launch_bounds__(T, 1) d1b_rollout(Params P) {
  if (!dv2_gate_read()) {  // uniform (REDUX) early exit; the live path below is the body, straight
#ifdef D1B_PDL
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    dv2_gate_tick();
    return;
  }
  d1b_rollout_body(P);
  dv2_gate_tick();
}
__device__ __forceinline__ void d1b_rollout_body(Params P) {
#else
extern "C" __global__ void __cluster_dims__(NC, 1, 1) __launch_bounds__(T, 1) d1b_rollout(Params P) {
#endif
  extern __shared__ __align__(16) unsigned char smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  cg::cluster_group cl = cg::this_cluster();
  const int c = cl.block_rank();
  const int b = blockIdx.x / NC;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int S = P.S;
#ifdef DV2_STAMPS
  Pst pst;  // V2PORT v0.49 TEST ONLY: stamps on thread 0 of CTAs 0 / 12 of request 0 (header)
  pst.o = (t == 0 && b == 0 && (c == 0 || c == 12)) ?
      reinterpret_cast<unsigned long long*>(P.prof) + (size_t)(gridDim.x / NC) * 24 + (c == 12 ? DV2_NST : 0) : nullptr;
  pst.last = clock64();
  if (pst.o) { pst_red(pst.o + 60, 0ull - gtimer()); pst_red(pst.o + 61, 0ull - (unsigned long long)pst.last); }
#endif
  const int my_head = c / (NC / HEADS), my_quarter = c % (NC / HEADS);
  const int row0 = my_quarter * ROWS_C;
  int xp = 0;  // exchange parity
#if defined(D1B_PHMASK)
  uint32_t ph[1] = {0u};  // PHMASK: bits 0-7 the SPARSE ring's phase bits, bit 8 the release mbarrier's (one register)
#elif defined(D1B_SPARSE_MB)
  uint32_t ph[9] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};  // [0..7] the SPARSE ring's phase bits, [8] the release mbarrier's
#else
  uint32_t ph[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};  // mbarrier phase bits (parity form uses [0..1], SPARSE the 8-deep ring)
#endif
  int exn = 0;  // exchange counter (the same value in every thread)
  const int abl = P.abl;
  const bool nog = (abl & 2) != 0;
  if (t == 0) {
#ifdef D1B_SPARSE
    for (int q = 0; q < 8; ++q) {
      const uint32_t a = (uint32_t)__cvta_generic_to_shared(&s.bar8[q]);
#else
    for (int q = 0; q < 2; ++q) {
      const uint32_t a = (uint32_t)__cvta_generic_to_shared(&s.bar[q]);
#endif
#ifdef D1B_FOLD
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(NC) : "memory");  // own expect_tx arrive + 15 peers' release-arrives
#else
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(1) : "memory");
#endif
    }
#ifdef D1B_SPARSE_MB
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&s.relb)), "r"(NC) : "memory");
#endif
#ifdef D1B_SCHEDCHK
    s.sc_nd = 0; s.sc_pend = -1; s.sc_done = -1; s.sc_viol = 0;
    for (int q = 0; q < 8; ++q) s.sc_ring[q] = -1;
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

#ifdef D1B_PDL
  for (int idx = t; idx < (3 * NBLK + 1) * (D / 8); idx += T) {
    const int n = idx / (D / 8), part = idx % (D / 8), j = n / 3, kind = n % 3;
    const __nv_bfloat16* src = (n == 3 * NBLK) ? P.norm_out : (kind == 0 ? P.norm_self[j] : (kind == 1 ? P.norm_cross[j] : P.norm_mlp[j]));
    *reinterpret_cast<uint4*>(&s.nw[n][part * 8]) = __ldg(reinterpret_cast<const uint4*>(src + part * 8));
  }
  for (int idx = t; idx < 3 * AS; idx += T) (&s.an[0][0])[idx] = __float2bfloat16_rn(0.f);
  asm volatile("griddepcontrol.wait;" ::: "memory");  // every read below may be of a prerequisite grid's output
#endif
  // ---- step-constant data: my window rows of my head (keys rotated once, FP32; values BF16), validity; my pool rows; unary / noise
  for (int idx = t; idx < NBLK * ROWS_C * (HALF / 8); idx += T) {  // 16 B loads: (layer, row, 8 of the 32 rotation pairs)
    const int j = idx / (ROWS_C * (HALF / 8)), rem = idx % (ROWS_C * (HALF / 8)), w = rem / (HALF / 8), d0 = (rem % (HALF / 8)) * 8;
    const __nv_bfloat16* src = P.ctx + (((size_t)b * WIN + row0 + w) * NBLK + j) * 2 * D + my_head * HD;
    float kl[8], kr[8], cs[8], sn[8];
    cvt8(__ldg(reinterpret_cast<const uint4*>(src + d0)), kl);
    cvt8(__ldg(reinterpret_cast<const uint4*>(src + HALF + d0)), kr);
    {
      const float4* pc = reinterpret_cast<const float4*>(P.ccos + (row0 + w) * HALF + d0);
      const float4* ps = reinterpret_cast<const float4*>(P.csin + (row0 + w) * HALF + d0);
      const float4 c0 = __ldg(pc), c1 = __ldg(pc + 1), s0 = __ldg(ps), s1 = __ldg(ps + 1);
      cs[0] = c0.x; cs[1] = c0.y; cs[2] = c0.z; cs[3] = c0.w; cs[4] = c1.x; cs[5] = c1.y; cs[6] = c1.z; cs[7] = c1.w;
      sn[0] = s0.x; sn[1] = s0.y; sn[2] = s0.z; sn[3] = s0.w; sn[4] = s1.x; sn[5] = s1.y; sn[6] = s1.z; sn[7] = s1.w;
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float sne = (P.mut == 1) ? -sn[e] : sn[e];
      s.krot[j][w][d0 + e] = kl[e] * cs[e] - kr[e] * sne;
      s.krot[j][w][d0 + e + HALF] = kr[e] * cs[e] + kl[e] * sne;
    }
  }
  for (int w = t; w < ROWS_C; w += T) s.wvalid[w] = P.valid[(size_t)b * WIN + row0 + w];
  {  // cp.async (16 B, L2 only) of my window values and pool rows straight into SMEM; nothing waits on them until the first context
     // attention (cp.async.wait_all + the __syncthreads there). Candidate ids first (16 independent loads a thread), then the copies.
    int64_t ck[CAND_C * D / 8 / T];
#pragma unroll
    for (int it = 0; it < CAND_C * D / 8 / T; ++it) ck[it] = P.cand[(size_t)b * POOL + c * CAND_C + ((t + it * T) >> 5)];
#pragma unroll
    for (int it = 0; it < NBLK * ROWS_C * (HD / 8) / T; ++it) {
      const int idx = t + it * T;
      const int j = idx / (ROWS_C * (HD / 8)), rem = idx % (ROWS_C * (HD / 8)), w = rem / (HD / 8), part = rem % (HD / 8);
      const __nv_bfloat16* src = P.ctx + (((size_t)b * WIN + row0 + w) * NBLK + j) * 2 * D + D + my_head * HD + part * 8;
      const uint32_t dsm = (uint32_t)__cvta_generic_to_shared(&s.vwin[j][w][part * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dsm), "l"(src) : "memory");
    }
#pragma unroll
    for (int it = 0; it < CAND_C * D / 8 / T; ++it) {
      const int idx = t + it * T, k = idx >> 5, v = idx & 31;
      const uint32_t dsm = (uint32_t)__cvta_generic_to_shared(&s.pw[k][v * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dsm), "l"(P.ep2 + (size_t)ck[it] * D + v * 8) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  for (int idx = t; idx < S * CAND_C; idx += T) {
    const int i = idx / CAND_C, k = idx % CAND_C;
    const size_t g = ((size_t)b * S + i) * POOL + c * CAND_C + k;
    s.un[i][k] = ldbf(P.unary + g);
    s.nz[i][k] = fmaxf(P.noise[g], 1.1754943508222875e-38f);
  }
  for (int idx = t; idx < CAND_C * 4; idx += T) {  // my candidates' token rows (4 x 128 B lines each) into L2
    const int k = idx >> 2, line = idx & 3;
    const __nv_bfloat16* pp = P.tok_table + (size_t)P.cand[(size_t)b * POOL + c * CAND_C + k] * D + line * 64;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(pp));
  }
  const float temp = P.temps[b];
  const bool greedy = P.greedy[b] != 0;
  int64_t prev = P.anchors[b * D1B_ANC_STRIDE];
#ifdef D1B_T512
  float pre_x = t < D ? P.pre[((size_t)b * S) * 2 * D + t] : 0.f;
#else
  float pre_x = P.pre[((size_t)b * S) * 2 * D + t];  // T == D
#endif
  WB<6, 1> wq;
  WS<NCW> wst;
#ifndef D1B_PDL
  for (int idx = t; idx < (3 * NBLK + 1) * (D / 8); idx += T) {
    const int n = idx / (D / 8), part = idx % (D / 8), j = n / 3, kind = n % 3;
    const __nv_bfloat16* src = (n == 3 * NBLK) ? P.norm_out : (kind == 0 ? P.norm_self[j] : (kind == 1 ? P.norm_cross[j] : P.norm_mlp[j]));
    *reinterpret_cast<uint4*>(&s.nw[n][part * 8]) = __ldg(reinterpret_cast<const uint4*>(src + part * 8));
  }
  for (int idx = t; idx < 3 * AS; idx += T) (&s.an[0][0])[idx] = __float2bfloat16_rn(0.f);
#endif
  __syncthreads();
  cl_sync();  // every CTA's SMEM is live before any DSMEM access
  PSTP(10, &s.nw[0][0]);

  for (int i = 0; i < S; ++i) {
    // streams: 0 = token row, 1 = token row + hidden query (BF16 add)
#ifdef D1B_T512
    if (t < D)
#endif
    {
      const float tk = ldbf(P.tok_table + (size_t)prev * D + t);
      XS0[0][t] = tk;
      XS0[1][t] = bf(tk + bf(pre_x));
    }
    float pre_head = 0.f;
    if ((lane & (32 / NCW - 1)) == 0) pre_head = P.pre[((size_t)b * S + i) * 2 * D + D + c * 16 + warp * NCW + lane / (32 / NCW)];
#ifdef D1B_T512
    if (i + 1 < S && t < D) pre_x = P.pre[((size_t)b * S + i + 1) * 2 * D + t];
#else
    if (i + 1 < S) pre_x = P.pre[((size_t)b * S + i + 1) * 2 * D + t];
#endif
    __syncthreads();
    PSTP(11, &XS0[1][0]);
#pragma unroll 1
    for (int j = 0; j < NBLK; ++j) {
#ifdef D1B_SPARSE
      float (*xin)[D] = (j == 0) ? s.x0 : s.xc;  // the block input (slot start or the previous block's output)
      float (*xsa)[D] = s.x;                     // self_out push destination (xa)
      float (*xsb)[D] = s.xb;                    // cross_out push destination
      float (*xsc)[D] = s.xc;                    // down push destination (block output)
#else
      float (*xin)[D] = s.x;
      float (*xsa)[D] = s.x;
      float (*xsb)[D] = s.x;
      float (*xsc)[D] = s.x;
#endif
      // ---- self attention: norm (folded), qkv (my 48 columns: 6 a warp), exchange
      wload(wq, P.qkv_t[j] + (size_t)i * 3 * D * D, c * QKV_C + warp * 6, lane, nog);
#if D1B_MWE & 1
      uint4 wbq[8];  // dv2 DV2R313.5 MWE: this warp's qkv tile, issued before the self norm
      if (warp < QKV_C / 8 && !nog)
        mma_wload8(P.qkv_t[j] + (size_t)i * 3 * D * D + (size_t)(c * QKV_C + (warp ^ MWE_MO) * 8) * D, lane, wbq);
#endif
      norm_rows_to_an(&xin[0][0], &xin[1][0], NWP(self, 0), P.eps_blk, lane, s.an);
      __syncthreads();
      PSTP(12, &s.an[0][0]);
#ifdef D1B_T512
      {  // 6 tiles of 8 qkv columns, each in two K halves: warps 0-5 (kh 0) and 6-11 (kh 1); kh 1's partials through SMEM
        const int tile = warp < 6 ? warp : warp - 6, kh = warp < 6 ? 0 : 1;
        float o0 = 0.f, o1 = 0.f;
        if (warp < 12 && !nog)
          mma_tile_kh(&s.an[0][0], P.qkv_t[j] + (size_t)i * 3 * D * D + (size_t)(c * QKV_C + tile * 8) * D, lane, kh, o0, o1);
        if (warp >= 6 && warp < 12 && lane < 8) { s.mpart[tile][lane][0] = o0; s.mpart[tile][lane][1] = o1; }
        __syncthreads();
        if (warp < 6 && lane < 8) {
          const int g = lane >> 2, tt = lane & 3;
          s.xbuf[xp][g * QKV_C + tile * 8 + 2 * tt] = bf(o0 + s.mpart[tile][lane][0]);
          s.xbuf[xp][g * QKV_C + tile * 8 + 2 * tt + 1] = bf(o1 + s.mpart[tile][lane][1]);
        }
      }
#else
      if (warp < QKV_C / 8 && !nog) {  // 6 tiles of 8 qkv columns
        float o0, o1;
#if D1B_MWE & 1
        mma_tile256w(&s.an[0][0], wbq, lane, o0, o1);
#else
        mma_tile256(&s.an[0][0],
                    P.qkv_t[j] + (size_t)i * 3 * D * D + (size_t)(c * QKV_C + warp * 8) * D, lane, o0, o1);
#endif
        if (lane < 8) {
          const int g = lane >> 2, tt = lane & 3;
          s.xbuf[xp][g * QKV_C + warp * 8 + 2 * tt] = bf(o0);
          s.xbuf[xp][g * QKV_C + warp * 8 + 2 * tt + 1] = bf(o1);
        }
      } else if (warp < QKV_C / 8 && lane < 8) {
        s.xbuf[xp][(lane >> 2) * QKV_C + warp * 8 + 2 * (lane & 3)] = 0.f; s.xbuf[xp][(lane >> 2) * QKV_C + warp * 8 + 2 * (lane & 3) + 1] = 0.f;
      }
#endif
      WB<NCW, 1> wso;
#if D1B_WE & 1
      wload(wso, P.self_out_t[j], (c * 16 + warp * NCW) ^ WE_MO, lane, nog);
#endif
      EXCH(2 * QKV_C, &s.qkv[0][0], 3 * D, QKV_C, 2, NC, abl); D1B_XPF(xp);
      // history attention: warp (stream, head); slot i's own key / value read from qkv, kept as BF16 for later slots
#ifdef D1B_T512
      if (warp < 8)
#endif
      {
        const int st = warp >> 2, h = warp & 3;
        const float* kvi = &s.qkv[0][D + h * 2 * HD];
#if D1B_HPV == 1
        {  // dv2 DV2R313.7 PRIV: every warp stores its head's stream-0 key / value pairs for itself (each lane its own two words)
          uint32_t* hw = &s.hpv[warp][j][i][0][0];
          hw[lane] = HPV_SWAP ? hpk(kvi[32 + lane], kvi[lane]) : hpk(kvi[lane], kvi[32 + lane]);
          hw[32 + lane] = hpk(kvi[HD + lane], kvi[HD + 32 + lane]);
        }
#elif D1B_HPV == 2
        if (st == 0) {  // dv2 DV2R313.7 PAIR: the stream-0 warps store the pairs (one copy, as now)
          uint32_t* hw = &s.hpv[j][i][h][0][0];
          hw[lane] = HPV_SWAP ? hpk(kvi[32 + lane], kvi[lane]) : hpk(kvi[lane], kvi[32 + lane]);
          hw[32 + lane] = hpk(kvi[HD + lane], kvi[HD + 32 + lane]);
        }
#else
        if (st == 0) {
          __nv_bfloat16* hh = &s.hist[j][i][h][0];
          hh[lane] = __float2bfloat16_rn(kvi[lane]); hh[32 + lane] = __float2bfloat16_rn(kvi[32 + lane]);
          hh[HD + lane] = __float2bfloat16_rn(kvi[HD + lane]); hh[HD + 32 + lane] = __float2bfloat16_rn(kvi[HD + 32 + lane]);
        }
#endif
        const float q0 = s.qkv[st][h * HD + lane], q1 = s.qkv[st][h * HD + 32 + lane];
        const int nk = (P.mut == 2 && i > 0) ? i : i + 1;
#ifdef D1B_KC
        float o0, o1, den;
        {  // V2PORT v0.51 (-DD1B_KC): only the first N >= nk key rows (N = 2 / 4 / 8)
          const __nv_bfloat16* hb = &s.hist[j][0][h][0];
#ifdef MUT_KC
          const int nkc = nk > 2 ? (nk + 1) / 2 : nk;  // TEST ONLY plant: N one size too small drops live keys (its unit must FAIL)
#else
          const int nkc = nk;
#endif
          if (nkc <= 2) hattn_kc<2>(hb, kvi, q0, q1, i, nk, lane, o0, o1, den);
          else if (nkc <= 4) hattn_kc<4>(hb, kvi, q0, q1, i, nk, lane, o0, o1, den);
          else hattn_kc<8>(hb, kvi, q0, q1, i, nk, lane, o0, o1, den);
        }
#else
        // every lane: its 2 dims of q . k for all SMAX keys, then ONE transpose-reduce (score of key lane >> 2 in 4 lanes); masked keys
        // (not yet written, or dropped by mutant 2) never reach the softmax or the values (selects, no branches)
        float pv[SMAX];
#pragma unroll
        for (int jj = 0; jj < SMAX; ++jj) {
#if D1B_HPV == 1
          const uint32_t kp = s.hpv[warp][j][jj][0][lane];  // PRIV: this lane's own word (slot i's was stored above by this lane)
          const float k0 = hlo(kp), k1 = hhi(kp);
#elif D1B_HPV == 2
          const uint32_t kp = s.hpv[j][jj][h][0][lane];
          const float k0 = (jj == i) ? kvi[lane] : hlo(kp);
          const float k1 = (jj == i) ? kvi[32 + lane] : hhi(kp);
#else
          const __nv_bfloat16* hj = &s.hist[j][jj][h][0];
          const float k0 = (jj == i) ? kvi[lane] : __bfloat162float(hj[lane]);
          const float k1 = (jj == i) ? kvi[32 + lane] : __bfloat162float(hj[32 + lane]);
#endif
          pv[jj] = fmaf(q0, k0, q1 * k1);
        }
        const float scj = treduce<SMAX>(pv, lane);
        const bool kok = (lane >> 2) < nk;
        float top = kok ? scj : -INFINITY;
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 4));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 8));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16));
        const float wk = kok ? __expf(scj - top) : 0.f;
        float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
        for (int jj = 0; jj < SMAX; ++jj) {
#ifdef D1B_HSKIP_V
#ifdef MUT_HSKIP_K0
          if (jj < nk && (nk == 1 || jj > 0)) {  // PLANT HS (test only): also skips key 0 when nk >= 2
#else
          if (jj < nk) {  // D1BLV HSKIP-V (= HP): a masked key adds wj = 0 and fmaf(0, 0, o) = o; skip it (nk is warp-uniform)
#endif
            const float wj = __shfl_sync(0xffffffffu, wk, jj * 4);
#if D1B_HPV == 1
            const uint32_t vp = s.hpv[warp][j][jj][1][lane];  // PRIV: this lane's own word
            const float v0 = hlo(vp), v1 = hhi(vp);
#elif D1B_HPV == 2
            const uint32_t vp = s.hpv[j][jj][h][1][lane];
            const float v0 = (jj == i) ? kvi[HD + lane] : hlo(vp);
            const float v1 = (jj == i) ? kvi[HD + 32 + lane] : hhi(vp);
#else
            const __nv_bfloat16* hj = &s.hist[j][jj][h][0];
            const float v0 = (jj == i) ? kvi[HD + lane] : __bfloat162float(hj[HD + lane]);
            const float v1 = (jj == i) ? kvi[HD + 32 + lane] : __bfloat162float(hj[HD + 32 + lane]);
#endif
            den += wj; o0 = fmaf(wj, v0, o0); o1 = fmaf(wj, v1, o1);
          }
#else
          const float wj = __shfl_sync(0xffffffffu, wk, jj * 4);
          const __nv_bfloat16* hj = &s.hist[j][jj][h][0];
          const bool ok = jj < nk;
          const float v0 = ok ? ((jj == i) ? kvi[HD + lane] : __bfloat162float(hj[HD + lane])) : 0.f;
          const float v1 = ok ? ((jj == i) ? kvi[HD + 32 + lane] : __bfloat162float(hj[HD + 32 + lane])) : 0.f;
          den += wj; o0 = fmaf(wj, v0, o0); o1 = fmaf(wj, v1, o1);
#endif
        }
#endif
        s.att[st][h * HD + lane] = bf(o0 / den);
        s.att[st][h * HD + 32 + lane] = bf(o1 / den);
      }
      __syncthreads();
      PSTP(13, &s.att[0][0]);
      // self_out residual (my 16 columns: 2 a warp), exchange the streams
#if !(D1B_WE & 1)
      wload(wso, P.self_out_t[j], c * 16 + warp * NCW, lane, nog);
#endif
      {
        float in[2][8];
        ld8(&s.att[0][lane * 8], in[0]); ld8(&s.att[1][lane * 8], in[1]);
        const float v = gemv_rows2<NCW, NCW>(wso, in, lane, nog);
        const int idx = lane >> (NCW == 2 ? 3 : 4), r = idx / NCW, cc = idx % NCW;
        if ((lane & (NCW == 2 ? 7 : 15)) == 0) { const int col = c * 16 + warp * NCW + cc; s.xbuf[xp][r * 16 + warp * NCW + cc] = bf(xin[r][col] + v); }
      }
      WB<NCW, 1> wcq;
      const int cq0 = c * 16 + warp * NCW;
#if D1B_WE & 2
      wload(wcq, P.cross_q_t[j] + (size_t)i * D * D, cq0 ^ WE_MO, lane, nog);
#endif
      EXCH(32, &xsa[0][0], D, 16, 2, NC, abl); D1B_XPF(xp);
      // ---- context attention: norm (folded), cross_q
#if !(D1B_WE & 2)
      wload(wcq, P.cross_q_t[j] + (size_t)i * D * D, cq0, lane, nog);
#endif
      {
        float in[2][8];
        norm_rows_to_an(&xsa[0][0], &xsa[1][0], NWP(cross, 1), P.eps_blk, lane, s.an);
        __syncthreads();
        PSTP(14, &s.an[0][0]);
#pragma unroll
        for (int r = 0; r < 2; ++r) cvt8(*reinterpret_cast<const uint4*>(&s.an[r][lane * 8]), in[r]);
        const float v = gemv_rows2<NCW, NCW>(wcq, in, lane, nog);
        const int idx = lane >> (NCW == 2 ? 3 : 4), r = idx / NCW, cc = idx % NCW;
        if ((lane & (NCW == 2 ? 7 : 15)) == 0) s.xbuf[xp][r * 16 + warp * NCW + cc] = bf(v);
      }
      WB<NCW, 1> wco;
      asm volatile("cp.async.wait_all;" ::: "memory");  // the prologue's window values / pool rows (a no-op after the first block)
      EXCH(32, &s.qh[0][0], D, 16, 2, NC, abl); D1B_XPF(xp);
      // my (head, quarter) partial on all 8 warps: warp = (stream, 16-row group), 2 lanes a row (interleaved 16 B chunks of the 64 dims);
      // per-warp (m, l, o) -> SMEM -> warps 0 / 1 combine the 4 groups of their stream into the exchange slot (same form as the cross-CTA combine)
#ifdef D1B_T512
      if (warp < 8)
#endif
      {
        const int st = warp >> 2, g = warp & 3;
        const float* qv = &s.qh[st][my_head * HD];
        const int r = g * 16 + (lane >> 1), hf = lane & 1;
        float sa = 0.f;
#pragma unroll
        for (int m = 0; m < HD / 8; ++m) {
          const int d0 = (2 * m + hf) * 4;
          const float4 q4 = *reinterpret_cast<const float4*>(qv + d0);
          const float4 k4 = *reinterpret_cast<const float4*>(&s.krot[j][r][d0]);
          sa = fmaf(q4.x, k4.x, sa); sa = fmaf(q4.y, k4.y, sa); sa = fmaf(q4.z, k4.z, sa); sa = fmaf(q4.w, k4.w, sa);
        }
        sa += __shfl_xor_sync(0xffffffffu, sa, 1);
        const bool vr = s.wvalid[r] != 0;
        const float scv = vr ? sa : -1e30f;
        float m = scv;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
        m = fmaxf(m, -1e30f);
        const float w = vr ? __expf(scv - m) : 0.f;
        const float l = warp_sum(hf == 0 ? w : 0.f);
        float oa = 0.f, ob = 0.f;
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) {
          const float wr = __shfl_sync(0xffffffffu, w, 2 * rr);
          oa = fmaf(wr, __bfloat162float(s.vwin[j][g * 16 + rr][lane]), oa);
          ob = fmaf(wr, __bfloat162float(s.vwin[j][g * 16 + rr][lane + 32]), ob);
        }
        float* cp = &s.cpart[st][g][0];
        if (lane == 0) { cp[0] = m; cp[1] = l; }
        cp[2 + lane] = oa;
        cp[2 + 32 + lane] = ob;
      }
      __syncthreads();
      PSTP(15, &s.cpart[0][0][0]);
      if (warp < 2) {
        const int st = warp;
        float M = -1e30f;
#pragma unroll
        for (int g = 0; g < 4; ++g) M = fmaxf(M, s.cpart[st][g][0]);
        float L = 0.f, Oa = 0.f, Ob = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const float* cp = s.cpart[st][g];
          const float sc = __expf(cp[0] - M);
          L = fmaf(cp[1], sc, L); Oa = fmaf(cp[2 + lane], sc, Oa); Ob = fmaf(cp[2 + 32 + lane], sc, Ob);
        }
        float* o = &s.xbuf[xp][st * (HD + 2)];
        if (lane == 0) { o[0] = M; o[1] = L; }
        o[2 + lane] = Oa;
        o[2 + 32 + lane] = Ob;
      }
#if D1B_WE & 4
      wload(wco, P.cross_out_t[j], (c * 16 + warp * NCW) ^ WE_MO, lane, nog);
#endif
      EXCH(2 * (HD + 2), &s.part[0][0][0], 0, 2 * (HD + 2), 1, NC, abl); D1B_XPF(xp);
      for (int idx = t; idx < 2 * D; idx += T) {
        const int st = idx / D, col = idx % D, h = col / HD, d = col % HD;
        float M = -1e30f;
        for (int u = 0; u < NC / HEADS; ++u) M = fmaxf(M, s.part[h * (NC / HEADS) + u][st][0]);
        float L = 0.f, O = 0.f;
        for (int u = 0; u < NC / HEADS; ++u) {
          const float* pp = s.part[h * (NC / HEADS) + u][st];
          const float sc = __expf(pp[0] - M);
          L = fmaf(pp[1], sc, L); O = fmaf(pp[2 + d], sc, O);
        }
        s.att[st][col] = bf(L > 0.f ? O / L : 0.f);
      }
      __syncthreads();
      PSTP(16, &s.att[0][0]);
      // cross_out residual (my 16 columns), exchange the streams
#if !(D1B_WE & 4)
      wload(wco, P.cross_out_t[j], c * 16 + warp * NCW, lane, nog);
#endif
      {
        float in[2][8];
        ld8(&s.att[0][lane * 8], in[0]); ld8(&s.att[1][lane * 8], in[1]);
        const float v = gemv_rows2<NCW, NCW>(wco, in, lane, nog);
        const int idx = lane >> (NCW == 2 ? 3 : 4), r = idx / NCW, cc = idx % NCW;
        if ((lane & (NCW == 2 ? 7 : 15)) == 0) { const int col = c * 16 + warp * NCW + cc; s.xbuf[xp][r * 16 + warp * NCW + cc] = bf(xsa[r][col] + v); }
      }
      WB<8, 1> wg;
#if D1B_MWE & 4
      uint4 wbg[8], wbu[8];  // dv2 DV2R313.5 MWE: this warp's gate and up tiles, issued here
      if (!nog) {
        mma_wload8(P.gate_up_t[j] + (size_t)(c * 64 + (warp ^ MWE_MO) * 8) * D, lane, wbg);
        mma_wload8(P.gate_up_t[j] + (size_t)(4 * D + c * 64 + (warp ^ MWE_MO) * 8) * D, lane, wbu);
      }
#endif
      EXCH(32, &xsb[0][0], D, 16, 2, NC, abl); D1B_XPF(xp);
#if (D1B_MWE & 2) && !(D1B_MWE & 4)
      uint4 wbg[8], wbu[8];  // dv2 DV2R313.5 MWE: this warp's gate and up tiles, issued here
      if (!nog) {
        mma_wload8(P.gate_up_t[j] + (size_t)(c * 64 + (warp ^ MWE_MO) * 8) * D, lane, wbg);
        mma_wload8(P.gate_up_t[j] + (size_t)(4 * D + c * 64 + (warp ^ MWE_MO) * 8) * D, lane, wbu);
      }
#endif
      // ---- MLP: norm (folded), my 64 gate + 64 up columns (8 + 8 a warp), SiLU-mul, exchange the hidden; down (my 16), exchange
      norm_rows_to_an(&xsb[0][0], &xsb[1][0], NWP(mlp, 2), P.eps_blk, lane, s.an);
      __syncthreads();
      PSTP(17, &s.an[0][0]);
#ifdef D1B_T512
      {  // 8 gate + 8 up tiles of 8 columns, each in two K halves: warps 0-7 (kh 0) and 8-15 (kh 1); kh 1's partials through SMEM
        const int tile = warp & 7, kh = warp >> 3;
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
        if (!nog) {
          const __nv_bfloat16* ash = &s.an[0][0];
          mma_tile_kh(ash, P.gate_up_t[j] + (size_t)(c * 64 + tile * 8) * D, lane, kh, g0, g1);
          mma_tile_kh(ash, P.gate_up_t[j] + (size_t)(4 * D + c * 64 + tile * 8) * D, lane, kh, u0, u1);
        }
        if (kh == 1 && lane < 8) { float* mp = s.mpart[tile][lane]; mp[0] = g0; mp[1] = g1; mp[2] = u0; mp[3] = u1; }
        __syncthreads();
        if (kh == 0 && lane < 8) {
          const float* mp = s.mpart[tile][lane];
          const int g = lane >> 2, tt = lane & 3;
          const float ga = bf(g0 + mp[0]), gb = bf(g1 + mp[1]), ua = bf(u0 + mp[2]), ub = bf(u1 + mp[3]);
          s.xbuf[xp][g * 64 + tile * 8 + 2 * tt] = bf(ga / (1.f + __expf(-ga)) * ua);
          s.xbuf[xp][g * 64 + tile * 8 + 2 * tt + 1] = bf(gb / (1.f + __expf(-gb)) * ub);
        }
      }
#else
      {
        float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
        if (!nog) {
          const __nv_bfloat16* ash = &s.an[0][0];
#if D1B_MWE & 6
          mma_tile256w(ash, wbg, lane, g0, g1);
          mma_tile256w(ash, wbu, lane, u0, u1);
#else
          mma_tile256(ash, P.gate_up_t[j] + (size_t)(c * 64 + warp * 8) * D, lane, g0, g1);
          mma_tile256(ash, P.gate_up_t[j] + (size_t)(4 * D + c * 64 + warp * 8) * D, lane, u0, u1);
#endif
        }
        if (lane < 8) {
          const int g = lane >> 2, tt = lane & 3;
          const float ga = bf(g0), gb = bf(g1), ua = bf(u0), ub = bf(u1);
          s.xbuf[xp][g * 64 + warp * 8 + 2 * tt] = bf(ga / (1.f + __expf(-ga)) * ua);
          s.xbuf[xp][g * 64 + warp * 8 + 2 * tt + 1] = bf(gb / (1.f + __expf(-gb)) * ub);
        }
      }
#endif
      WB<NCW, 4> wd;
#if D1B_WE & 8
      wload(wd, P.down_t[j], (c * 16 + warp * NCW) ^ WE_MO, lane, nog);
#endif
      EXCH(2 * 64, &s.h[0][0], 4 * D, 64, 2, NC, abl); D1B_XPF(xp);
#if !(D1B_WE & 8)
      wload(wd, P.down_t[j], c * 16 + warp * NCW, lane, nog);
#endif
      {
        const float v = gemv_down(wd, &s.h[0][0], &s.h[1][0], lane, nog);
        const int idx = lane >> (NCW == 2 ? 3 : 4), r = idx / NCW, cc = idx % NCW;
        if ((lane & (NCW == 2 ? 7 : 15)) == 0) { const int col = c * 16 + warp * NCW + cc; s.xbuf[xp][r * 16 + warp * NCW + cc] = bf(xsb[r][col] + v); }
      }
      EXCH(32, &xsc[0][0], D, 16, 2, NC, abl); D1B_XPF(xp);
    }
    // ---- head: state = rmsnorm(stream 1) in FP32; my 16 columns (2 a warp) of hidden_part + state @ state^T; SiLU; exchange
    wload_state(wst, P.state_t, c * 16 + warp * NCW, lane, nog);
    {
      float xv[2][4];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const float4 a = *reinterpret_cast<const float4*>(&XSOUT[1][(lane + 32 * q) * 4]);
        xv[q][0] = a.x; xv[q][1] = a.y; xv[q][2] = a.z; xv[q][3] = a.w;
      }
      float ss = 0.f;
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) ss = fmaf(xv[q][e], xv[q][e], ss);
      ss = warp_sum(ss);
      const float rs = rsqrtf((ss * (1.f / (float)D)) + P.eps_out);
#ifdef D1B_T512
      float acc[NCW] = {0.f};
#else
      float acc[2] = {0.f, 0.f};
#endif
      if (!nog) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          float in4[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) in4[e] = __fmul_rn(__fmul_rn(xv[q][e], rs), NWOUT((lane + 32 * q) * 4 + e));
#pragma unroll
          for (int cc = 0; cc < NCW; ++cc) {
            const float* wf = reinterpret_cast<const float*>(&wst.w[cc * 2 + q]);
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[cc] = fmaf(in4[e], wf[e], acc[cc]);
          }
        }
      }
      const float v = treduce<NCW>(acc, lane);  // index lane / (32 / NCW) = column
      if ((lane & (32 / NCW - 1)) == 0) {
        const int cc = lane / (32 / NCW), col = c * 16 + warp * NCW + cc;
        const float pre = pre_head + v;
        P.head_in[((size_t)b * S + i) * D + col] = pre;
        s.xbuf[xp][warp * NCW + cc] = pre / (1.f + __expf(-pre));
      }
    }
    EXCH(16, &s.cvec[0], 0, 16, 1, NC, abl); D1B_XPF(xp);
    // my 128 pool candidates: score = unary + pool row . correction (FP32); warp halves of d, lanes = candidates
    {
      const int k = (warp & 3) * 32 + lane, hf = warp >> 2;
      const __nv_bfloat16* row = &s.pw[k][hf * (D / NPH)];
      const float* cv = &s.cvec[hf * (D / NPH)];
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int m = 0; m < D / (8 * NPH); ++m) {
        float w[8], c8[8];
        cvt8(*reinterpret_cast<const uint4*>(row + m * 8), w);
        ld8(cv + m * 8, c8);
#pragma unroll
        for (int e = 0; e < 4; ++e) { a0 = fmaf(w[e], c8[e], a0); a1 = fmaf(w[4 + e], c8[4 + e], a1); }
      }
      s.ps2[hf][k] = a0 + a1;
    }
    __syncthreads();
    PSTP(18, &s.ps2[0][0]);
    if (warp == 0) {
      // greedy argmax (first on a tie), sampled: max of score / T, sum of exp, exponential race argmax (order k = lane + 32 m)
      float psc[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int k = lane + 32 * m;
#ifdef D1B_T512
        psc[m] = s.un[i][k] + ((s.ps2[0][k] + s.ps2[1][k]) + (s.ps2[2][k] + s.ps2[3][k]));
#else
        psc[m] = s.un[i][k] + (s.ps2[0][k] + s.ps2[1][k]);
#endif
        s.psc[k] = psc[m];
        s.pscs[i][k] = psc[m];
      }
      float gm = -INFINITY; int gi = 0x7fffffff;
      float m = -INFINITY;
#pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int k = lane + 32 * mm;
        const float v = psc[mm];
        if (v > gm || (v == gm && k < gi)) { gm = v; gi = k; }
        m = fmaxf(m, v / temp);
      }
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, gm, o); const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
        if (ov > gm || (ov == gm && oi < gi)) { gm = ov; gi = oi; }
      }
      m = warp_max(m);
      float z = 0.f, rv = -1.f; int ri = 0x7fffffff;
#pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int k = lane + 32 * mm;
        const float w = __expf(psc[mm] / temp - m);
        z += w;
        const float r = w / s.nz[i][k];
        if (r > rv || (r == rv && k < ri)) { rv = r; ri = k; }
      }
      z = warp_sum(z);
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, o); const int oi = __shfl_xor_sync(0xffffffffu, ri, o);
        if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
      }
#ifdef D1B_PCOUNT
      // dv2 V2PORT v0.34 (-DD1B_PCOUNT, RIG ONLY; design note): the slot's pick over the UNCORRECTED scores (the Jacobi rollout's pass-1
      // predictor): greedy = argmax unary, sampled = argmax (unary / T - log noise) (the race order of w / noise without the correction);
      // first index wins on a tie, as the served pick. Read-only on the slot's data: picks / q / head_in are unchanged.
      float uv = -INFINITY; int ui = 0x7fffffff;
#pragma unroll
      for (int mm = 0; mm < 4; ++mm) {
        const int k = lane + 32 * mm;
        const float v = greedy ? s.un[i][k] : (s.un[i][k] / temp - __logf(s.nz[i][k]));
        if (v > uv || (v == uv && k < ui)) { uv = v; ui = k; }
      }
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, uv, o); const int oi = __shfl_xor_sync(0xffffffffu, ui, o);
        if (ov > uv || (ov == uv && oi < ui)) { uv = ov; ui = oi; }
      }
#endif
      if (lane == 0) {
        float* o = &s.xbuf[xp][0];
        o[0] = m; o[1] = z; o[2] = rv; o[3] = __int_as_float((int)((unsigned)(c * CAND_C) + (unsigned)ri)); o[4] = gm; o[5] = __int_as_float((int)((unsigned)(c * CAND_C) + (unsigned)gi));
#ifdef D1B_PCOUNT
        o[6] = uv; o[7] = __int_as_float((int)((unsigned)(c * CAND_C) + (unsigned)ui));
#endif
      }
    }
    EXCH(8, &s.stats[0][0], 0, 8, 1, NC, abl & ~1); D1B_XPF(xp);  // the pick needs real stats
    {
      // lanes 0-15 (and their mirror 16-31) hold CTA (lane & 15)'s stats: max / sum / argmax by xor shuffles; ties go to the lowest CTA
      // (first wins); Z is summed in tree order (reordered sum: q only)
      const int cc = lane & 15;
      const float sm = s.stats[cc][0], sz = s.stats[cc][1], srv = s.stats[cc][2], sg = s.stats[cc][4];
      const int sbi = __float_as_int(s.stats[cc][3]), sgi = __float_as_int(s.stats[cc][5]);
      float M = sm;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
      const float scl = __expf(sm - M);
      float Z = sz * scl;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) Z += __shfl_xor_sync(0xffffffffu, Z, o);
      float bv = srv * scl; int bc = cc;
      float gv = sg; int gc = cc;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oc = __shfl_xor_sync(0xffffffffu, bc, o);
        if (ov > bv || (ov == bv && oc < bc)) { bv = ov; bc = oc; }
        const float og = __shfl_xor_sync(0xffffffffu, gv, o); const int ogc = __shfl_xor_sync(0xffffffffu, gc, o);
        if (og > gv || (og == gv && ogc < gc)) { gv = og; gc = ogc; }
      }
      const int bi = __shfl_sync(0xffffffffu, sbi, bc);
      const int gbi = __shfl_sync(0xffffffffu, sgi, gc);
      const int pick_idx = greedy ? gbi : bi;
      const int pick_ok = ((unsigned)pick_idx < (unsigned)(POOL)) ? pick_idx : 0;  // dv2 DV2R120.1 NaN guard (rhea:184614): an all-NaN row leaves the
      // argmax placeholder; never index cand with it (0 = torch.argmax on all-NaN). Finite rows: never fires (bitwise).
#ifdef D1B_PCOUNT
      {  // v0.34: the uncorrected pick over the cluster (ties -> the lowest CTA = the lowest index), compared with the final pick
        float uvv = s.stats[cc][6]; int ucc = cc;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, uvv, o); const int oc = __shfl_xor_sync(0xffffffffu, ucc, o);
          if (ov > uvv || (ov == uvv && oc < ucc)) { uvv = ov; ucc = oc; }
        }
        const int ubi = __shfl_sync(0xffffffffu, __float_as_int(s.stats[cc][7]), ucc);
#ifdef MUT_PCOUNT
        const int cmp = gbi;  // TEST-ONLY mutant (SGLANG_TEST_DV2_PCOUNT_MUT=1): compares with the corrected greedy pick; sampled counts go wrong
#else
        const int cmp = pick_idx;
#endif
        if (c == 0 && t == 0) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&P.prof[(size_t)b * 24 + 12]), (unsigned long long)(ubi == cmp ? 1 : 0));
          atomicAdd(reinterpret_cast<unsigned long long*>(&P.prof[(size_t)b * 24 + 13]), 1ull);
          if (i + 1 < S) {  // the picks a Jacobi pass must predict (pick_i feeds slot i + 1; the last slot's pick feeds no slot)
            atomicAdd(reinterpret_cast<unsigned long long*>(&P.prof[(size_t)b * 24 + 14]), (unsigned long long)(ubi == cmp ? 1 : 0));
            atomicAdd(reinterpret_cast<unsigned long long*>(&P.prof[(size_t)b * 24 + 15]), 1ull);
          }
        }
      }
#endif
      prev = P.cand[(size_t)b * POOL + pick_ok];
      if (c == 0 && t == 0) P.picks[(size_t)b * S + i] = prev;
      if (c == 0 && t == 0 && (pick_ok != pick_idx || dv2_nf_bad(M) || dv2_nf_bad(Z))) { const unsigned long long nfn = atomicAdd(&dv2_nf_n, 1ull); if (nfn < 1024ull) dv2_nf_rec[nfn] = ((unsigned)b << 8) | ((unsigned)i & 255u); }  // dv2 DV2R121.2 fail-loud NaN counter
      if (t == 0) { s.mz[i][0] = M; s.mz[i][1] = Z; s.mz[i][2] = __int_as_float(gbi); }
    }
    PSTV(19, (uint32_t)prev);
  }
  __syncthreads();
  for (int idx = t; idx < S * CAND_C; idx += T) {  // deferred q of every slot
    const int i = idx / CAND_C, k = idx % CAND_C, gk = c * CAND_C + k;
    const float M = s.mz[i][0], Z = s.mz[i][1];
    const int gb = __float_as_int(s.mz[i][2]);
    P.q[((size_t)b * S + i) * POOL + gk] = greedy ? (gk == gb ? 1.f : 0.f) : __expf(s.pscs[i][k] / temp - M) / Z;
  }
#ifdef D1B_WARCB
  if (exn > 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // close the last split phase
#endif
#if defined(D1B_SPARSE_MB)
#ifdef D1B_PHMASK
  if ((unsigned)exn % D1B_SPARSE_P) { uint32_t rp = (ph[0] >> 8) & 1u; relb_wait(s, rp); }  // PHMASK: bit 8 (deadline trap)
#else
  if ((unsigned)exn % D1B_SPARSE_P) relb_wait(s, ph[8]);  // an arrive is still pending (deadline trap)
#endif
#elif defined(D1B_SPARSE)
  if ((unsigned)exn % D1B_SPARSE_P) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // an arrive is still pending
#endif
  cl_sync();  // no CTA exits while a peer may still write or read its SMEM
#ifdef DV2_STAMPS
  PSTP(20, &s.mz[0][0]);
  if (pst.o) { pst_red(pst.o + 60, gtimer()); pst_red(pst.o + 61, (unsigned long long)pst.last); pst_red(pst.o + 63, 1ull); }
#endif
#ifdef D1B_SCHEDCHK
  if (t == 0 && c == 0) {
    P.prof[(size_t)b * 24 + 0] = s.sc_viol;
    for (int q = 0; q < 5; ++q) P.prof[(size_t)b * 24 + 1 + q] = s.sc_viol ? s.sc_first[q] : 0;
  }
#endif
}

extern "C" int dv2_stamps() {  // V2PORT v0.49: 1 = a TEST ONLY stamped build (the loader refuses it without SGLANG_TEST_DV2_STAMPS=1)
#ifdef DV2_STAMPS
  return 1;
#else
  return 0;
#endif
}
extern "C" int dv2_nt() {  // dv2 DV2R313.3 NOTRAIL build marker: bit 0 D1B_NOTRAIL; TEST ONLY bits (the loader refuses them without
                           // SGLANG_TEST_DV2_NT_MUT=1): 2 D1B_JITTER, 4 MUT_NT_XP1, 8 MUT_NOWAIT, 16 MUT_NOTRAIL_NOLEAD
  int v = 0;
#ifdef D1B_NOTRAIL
  v |= 1;
#endif
#ifdef D1B_JITTER
  v |= 2;
#endif
#ifdef MUT_NT_XP1
  v |= 4;
#endif
#ifdef MUT_NOWAIT
  v |= 8;
#endif
#ifdef MUT_NOTRAIL_NOLEAD
  v |= 16;
#endif
#ifdef D1B_X3G
  v |= 32;  // dv2 DV2R313.3 X3G (a served-form word, not a test bit)
#endif
#ifdef MUT_X3G_TX
  v |= 64;
#endif
#ifdef MUT_X3G_BASE
  v |= 128;
#endif
  return v;
}
extern "C" int dv2_we() { return D1B_WE + (WE_MO ? 16 : 0); }
extern "C" int dv2_hpv() { return D1B_HPV + (HPV_SWAP ? 16 : 0); }  // dv2 DV2R313.7: the HPV form; +16 = MUT_HPV
extern "C" int dv2_mwe() { return D1B_MWE + (MWE_MO ? 16 : 0); }  // dv2 DV2R313.5: the MWE mask; +16 = MUT_MWE  // V2PORT v0.52: the weights-early mask (0 = served order); +16 = MUT_WE
extern "C" int dv2_kc() {  // V2PORT v0.51: 1 = key-count history attention (-DD1B_KC), 2 = its TEST ONLY plant (-DMUT_KC; the loader refuses it
#if defined(D1B_KC) && defined(MUT_KC)  // without SGLANG_TEST_DV2_KC_MUT=1)
  return 2;
#elif defined(D1B_KC)
  return 1;
#else
  return 0;
#endif
}
extern "C" int dv2_lv() {  // D1BLV build marker: bit 0 PHMASK, 1 BFLY, 2 PUSHC, 3 WAITFP, 4 HSKIP_V; +32 / +64 the TEST ONLY plants
  int v = 0;
#ifdef D1B_PHMASK
  v |= 1;
#endif
#ifdef D1B_BFLY
  v |= 2;
#endif
#ifdef D1B_PUSHC
  v |= 4;
#endif
#ifdef D1B_WAITFP
  v |= 8;
#endif
#ifdef D1B_HSKIP_V
  v |= 16;
#endif
#ifdef MUT_PHMASK_NOFLIP
  v |= 32;
#endif
#ifdef MUT_HSKIP_K0
  v |= 64;
#endif
  return v;
}
extern "C" int d1b_layout() { return 5; }  // 4 + qkv / gate_up in MMA fragment order
extern "C" int d1b_schedchk() {
#ifdef D1B_SCHEDCHK
  return 1;
#else
  return 0;
#endif
}
extern "C" int d1b_pcount() {  // v0.34: 1 = the build counts uncorrected-pick matches into prof[b, 1, 0..3] (match, slots, match / slots at i < S - 1)
#if defined(D1B_PCOUNT) && defined(MUT_PCOUNT)
  return 2;  // the planted counting mutant (test only)
#elif defined(D1B_PCOUNT)
  return 1;
#else
  return 0;
#endif
}
extern "C" int d1b_pdl() {
#ifdef D1B_PDL
  return 1;
#else
  return 0;
#endif
}
extern "C" int d1b_smem_bytes() { return (int)sizeof(Smem); }
// V2PORT v0.46 TEST ONLY (design note): -DD1B_OSM sets cudaFuncAttributeSharedMemoryMode = AllowOversized on the rollout and
// -DD1B_OSM_PAD=<bytes> adds unused dynamic SMEM to every launch (the kernel never reads past sizeof(Smem)), to learn whether a 16-CTA cluster
// launches in the oversized shared-memory mode and what the smaller L1 of that mode costs d1b. Defaults (no flags): kDyn = sizeof(Smem), served bytes.
#ifndef D1B_OSM_PAD
#define D1B_OSM_PAD 0
#endif
static constexpr size_t kDyn = sizeof(Smem) + (size_t)(D1B_OSM_PAD);
static constexpr int kOptin = 232448;  // sharedMemPerBlockOptin (normal mode); MaxDynamicSharedMemorySize above it is refused (device attribute)
extern "C" int d1b_dyn_smem_bytes() { return (int)kDyn; }
extern "C" int d1b_osm() {
#ifdef D1B_OSM
  return 1;
#else
  return 0;
#endif
}
static cudaError_t d1b_set_attrs() {
#ifdef D1B_OSM
  cudaError_t e0 = cudaFuncSetAttribute(d1b_rollout, cudaFuncAttributeSharedMemoryMode, (int)cudaSharedMemoryModeAllowOversizedSharedMemory);
  if (e0 != cudaSuccess) return e0;
#endif
  cudaError_t e = cudaFuncSetAttribute(d1b_rollout, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(kDyn <= (size_t)kOptin ? kDyn : sizeof(Smem)));
  if (e != cudaSuccess) return e;
  return cudaFuncSetAttribute(d1b_rollout, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}
// the ordering form this build carries: 1 = WARCB, 2 = FOLD, 3 = SPARSE, 4 = SPARSE_MB (other placements), 5 = SPARSE_MB + PRE + SR (the served
// S5 form), 0 = none (UNSOUND); +16 = an UNSOUND, test-plant
// or test-only build (schedule check, SPARSE_P != 4, DROP8; sync review)
extern "C" int d1b_xwar_form() {
  int f = 0;
#if defined(D1B_WARCB)
  f = 1;
#elif defined(D1B_FOLD)
  f = 2;
#elif defined(D1B_SPARSE) && defined(D1B_SPARSE_MB) && defined(D1B_MB_PRE) && defined(D1B_MB_SR)
  f = 5;  // the served S5 form (sync review)
#elif defined(D1B_SPARSE) && defined(D1B_SPARSE_MB)
  f = 4;
#elif defined(D1B_SPARSE)
  f = 3;
#endif
#if defined(D1B_UNSOUND_XWAR) || defined(MUT_FOLD_SKIP) || defined(MUT_SPARSE_SKIP) || defined(D1B_SCHEDCHK) || defined(MUT_SPARSE_DROP8) || defined(D1B_MB_UNSOUND_RLXARR) || defined(D1B_MB_UNSOUND_RLXWAIT) || \
    (D1B_SPARSE_P != 4u)
  f += 16;
#endif
  return f;
}

// How many 16-CTA clusters of this build (its SMEM, T threads) the device can hold at once; the host declines on 0 (decide it
// rank-uniformly under tensor parallelism). Negative = a CUDA error code (also a decline).
extern "C" int d1b_max_active_clusters() {
  cudaError_t e = d1b_set_attrs();
  if (e != cudaSuccess) return -1000 - (int)e;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(NC); cfg.blockDim = dim3(T); cfg.dynamicSmemBytes = kDyn;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = NC; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  e = cudaOccupancyMaxActiveClusters(&n, (void*)d1b_rollout, &cfg);
  if (e != cudaSuccess) return -3000 - (int)e;
  return n;
}
extern "C" int d1b_launch(const Params* p, int B, cudaStream_t stream) {
  dv2_nf_arm();  // dv2 DV2R121.2: start the NaN-counter poller once a process (host only)
  static bool init = false;
  if (!init) {
    cudaError_t e = d1b_set_attrs();
    if (e != cudaSuccess) return 1000 + (int)e;
    init = true;
  }
#ifdef D1B_PDL
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(B * NC); cfg.blockDim = dim3(T); cfg.dynamicSmemBytes = kDyn; cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  const cudaError_t le = cudaLaunchKernelEx(&cfg, d1b_rollout, *p);
  if (le != cudaSuccess) return (int)le;
#else
  d1b_rollout<<<B * NC, T, kDyn, stream>>>(*p);
#endif
  return (int)cudaGetLastError();
}

// V2PORT v0.53: 0 = no gate, 1 = the toggle gate (-DD1B_GATE), 3 = its TEST ONLY plant (-DMUT_GATE; the loaders refuse it without
// SGLANG_TEST_DV2_GATE_MUT=1)
extern "C" int d1b_gate() {
#if defined(D1B_GATE) && defined(MUT_GATE)
  return 3;
#elif defined(D1B_GATE)
  return 1;
#else
  return 0;
#endif
}
// V2PORT v0.53: bind the shared gate words, this module's form (0 / 1) and whether it is the ticker (launched second each round). Host
// call at setup, never during stream capture (cudaMemcpyToSymbol is synchronous). rc 0 = bound; -1 = not a gate build; > 0 = CUDA error.
extern "C" int d1b_gate_set(long long* gw, int form, int tick) {
#ifdef D1B_GATE
  cudaError_t e = cudaMemcpyToSymbol(g_gw, &gw, sizeof(gw));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_form, &form, sizeof(int));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tick, &tick, sizeof(int));
  if (e == cudaSuccess) e = cudaDeviceSynchronize();
  return e == cudaSuccess ? 0 : 1000 + (int)e;
#else
  (void)gw; (void)form; (void)tick;
  return -1;
#endif
}
