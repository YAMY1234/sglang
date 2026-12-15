// C16x2 top + F3e + RARE v2 (mk_rare.py, WATTNR301.20): rare-path row counters g_c16rare. RIG ONLY until gated.
// C16x2 v4b + F3e v1 opts smpi F3MUL 2 (mk_f3e.py, WATTNR301.18). RIG ONLY until gated.
// LS1R variant (wattn WATTNR301.11, mk_ls1.py): lcp_append_s runs one loop over all 32 candidate bits (see the LS1R comment there).
// c16sx variant ssk of C16x2 v4b (24a8a128), written by kit/c16sx mk_sx.py (wattn WATTNR301.8). RIG ONLY until gated.
// K3.1 C16x2 v4b (wattn WATTNR313.1, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until gated) = v4 (4f06c792) with the default
// C16X2_FENCE 1 (fence.acq_rel.sys by every thread at row b's start, after the bar.sync that follows row a's polls): x2fen measured form
// 2 at +12..+14 us a call, form 1 +2..+8 (apply_v4b.py). v4 header follows.
// K3.1 C16x2 v4 (wattn WATTNR313.1, 12-05 PST, Claude Code; VR200 internal; RIG ONLY until gated) = v3 (10eb130e) + E-PAIR-WAR's
// compliant form as the default (C16X2_FENCE 2: fence.acq_rel.sys by every thread of a paired CTA before its row-b sends), rig forms
// C16X2_FENCE 1 (fence at row b's start), 3 (st.release.sys header word), 0 (no fence: UNSOUND, rig only), and C16_RING 2 / 4 (slot
// sets by epoch mod C16_RING). c16_short / c16_body take x2b (1 = row b of a paired CTA). DESIGN_SELECT s150. v3 header follows.
// K3.1 C16 v30h8 (wattn WATTNR218.30, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0) = v29h6 (c5d5e94a) + the dispatch inverted in source (lean then-branch first, c16_short in the else-branch at the end; no hint)
// K3.1 C16 v26eL (wattn WATTNR218.28, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0) = v26e (bc507944) LEAN:
// mode &= LEAN_MASK (0) and stm = nullptr after the init-probe exit (stop 6); the served call (mode 0, stm null) is unchanged.
// K3.1 C16 v26e (wattn kit/c16x5, WATTNR218.24, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0) = v26s (82edad85) + the lean
// emit (7d) scan as blk_exscan (warp shuffle scan, one barrier, warp reduces) instead of cub BlockScan (whose warp-aggregate step loops
// over the 32 warp totals in every thread). Mode bit 0x10000000 keeps the cub scan (same-binary off arm). No memory-sync change.
// K3.1 C16 v26s RANK SELECT (wattn kit/c16x4, WATTNR218.24, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0) = v25e
// (9cbf12f2) + for lean rows whose entries leave the top SRW = 4,096 entry words free (split: helper count <= CAPH - SRW; else
// ct <= CAPE - SRW) and no overflow: (a) the bitmap / prefix words zeroed, one barrier; (b) the entry histogram as before, plus
// atomicOr of the code's bit into a 65,536-bit code bitmap when the counter's returned half is 0 (the code's first occurrence);
// (c) one block exclusive scan of the 2,048 bitmap words' popc in descending code order -> prefix P[w] (shuffle scan, one barrier,
// warp reduces); (d) every entry ranks its code: P[w] + popc(bits above it), and (rank < K) writes lst[rank] = code << 16 | count
// (duplicates write the same word); (e) one scan of the counts in rank order (2 ranks a thread) -> lst[r] = code << 16 | N(>= code);
// v_r = the code at the rank where N crosses K, M = that rank + 1 (= the distinct codes >= v_r): the same list v25e's step 4 writes.
// Fewer than K entries -> v19's miss path (recompute, pass 1 with two scans). No 65,536-counter group pass, no step 3, no step 4
// for these rows. Mode bits: 0x100000 = rank select off (v25e's path in this binary); MUTANTs (checks only) 0x200000 mu1 (own bit
// counted: ranks + 1), 0x8000000 mu2 (first occurrence tested on the whole counter word: a code whose pair code came first gets no
// bit). Stops (B30 as v24y): md 14 | B30 after (a) + (b); md 7 after (c); md 1 | B30 after (e) and the miss test; md 1 dbg [5] =
// path << 24 | distinct codes (path 1 rank select, 2 its miss). No memory-sync change: SMEM atomics, barriers, warp shuffles /
// reduces inside one CTA; the bitmap words are entry words the helper never writes when the condition holds (read after E2).
// K3.1 C16 v25e (wattn kit/c16x3, WATTNR218.23, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0) = v24y (833aa315) + the hop
// epoch ep[row] loaded by tid 0 at kernel start (after griddepcontrol.wait) and kept in SMEM, instead of a load after the list. Only
// this row's tid 0 writes ep[row], later in the call, so the value is the same; no flag, fence or tag change.
// K3.1 C16 v24y STOP LADDER (wattn kit/c16x2, WATTNR218.23, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0; never served)
// = v22e (0e975a26) + timing-only stops under mode bit 30 (B30; outputs invalid; bit 30 clear = v22e): md 14 | B30 after the entry
// histogram (the barrier before pass 1); md 7 | B30 after pass 1's group pass + scan, with the size-2 split kept (sact allows md 7
// under B30); md 1 | B30 after step 3 (v_r) and the miss test, before the list. No other change.
// K3.1 C16 k31_c16.cu v0.22 candidate v22e (= v22s + the lean pre-walk; header above the v22s text)
// v22e: between the sends and the receive, lean rows (no overflow / miss walk) write the slot of every entry with code >= v_r to
// SMEM h + CBASE (indexed by the entry's buffer position; < CAPE words, free in lean rows after the list); the page-table loads
// (global, read-only) are issued 4 entries a thread at a time while the hop's words are in flight; the lean emit reads them for
// codes >= v_r (t* >= V >= v_r for a lean row) and keeps slot_of otherwise. MUTANT 0x80000 (checks only): position + NRK.
// K3.1 C16 k31_c16.cu v0.22 stamps v22s (wattn kit/c16b2, WATTNR218.21, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v22 (dcffec3c) + sub-stamps when stm != null (s2 = stm + rows * 8 + row * 40, tid 0 unless noted): [0] t* round 1 | [1] lean emit
// count loop | [2] its scan | [3] its store loop | [4] the -1 fill | [5] before the receive loads | [8 + w] lane 0 of warp w after the fill.
// No other change. v22 text follows.
// K3.1 C16 k31_c16.cu v0.22 candidate v22 (wattn kit/c16t22, WATTNR218.19, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v21q (a3d99346) with the ballot reservation reverted (v20b's SHFL scan and lane-31 reservation in both lean appends; c16t21b: ballots
// +0.07..+0.49 us a call): v20b + lean helper append at opaque generic addresses + no merge copy. MUTANT 0x40000 (helper halves) kept.
// v21q text follows.
// K3.1 C16 k31_c16.cu v0.21 candidate v21q (wattn kit/c16t21, WATTNR218.19, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v21m with the helper's entry stores at opaque 64-bit generic addresses of the leader's [CAPH, CAPE) (mov.b64 once a stream; generic
// st.u32 / st.u8: the same weak generic-proxy stores to the same locations under the same E2). v21m text follows.
// K3.1 C16 k31_c16.cu v0.21 candidate v21m (wattn kit/c16t21, WATTNR218.19, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v21g without the merge copy: the helper's entries stay at [CAPH, CAPH + ctH); the entry histogram loop and the lean emit read virtual
// entry k at k < cs ? k : k + CAPH - cs (cs = ctL; the copy's order); LW_CT is not rewritten (no barriers there); LW_CM / LW_CS hold the
// merged count and cs. v21g text follows.
// K3.1 C16 k31_c16.cu v0.21 candidate v21g (wattn kit/c16t21, WATTNR218.19, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v21h with the warp reservation of both lean appends by bit-sliced ballots (6 VOTE + POPC on %lanemask_lt, one REDUX for the warp
// total, lane 0 reserves) instead of the 5-step SHFL scan. Mode 0x20000 = MUTANT gx (checks only): %lanemask_le (must FAIL). v21h text follows.
// K3.1 C16 k31_c16.cu v0.21 candidate v21h (wattn kit/c16t21, WATTNR218.19, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v20b (5cb6264a) with a lean HELPER append (lcp_append_c): st.shared::cluster.u32 / .u8 at 32-bit shared::cluster addresses of the
// leader's entries [CAPH, CAPE) (mapa.shared::cluster once a stream), raw bits + one PRMT, predicated on pos < CAPH. Same weak
// generic-proxy stores to the same locations under the same E2 release / acquire (PTX 9.7.15.3); no sync edge changes. Mode 0x40000 =
// MUTANT hx (checks only): the helper's half selectors swapped (must FAIL the checks). v20b text follows.
// K3.1 C16 k31_c16.cu v0.20 candidate v20b (wattn kit/c16t20, WATTNR218.18, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v20a with a BLOCK sample: 512 runs of 8 contiguous keys (one 16-byte sector each) at floor((2r + 1) n / 1,024) rounded down to 8 keys
// (at most n - 8); thread t loads keys 4 (t & 1) .. + 3 of run t >> 1 with one 8-byte load. Same J, select and exact miss path. v20a text follows.
// K3.1 C16 k31_c16.cu v0.20 candidate v20a (wattn kit/c16t20, WATTNR218.18, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v19s (66c7945e) with a lean LEADER append (lcp_append_s): 32-bit shared addresses, the index base tid * 8 computed once a stream,
// a branch-free word select and the entry word built by one PRMT from the RAW BF16 bits; both stores predicated on pos < cap. The
// code conversion (okey16) moves to the entry histogram loop, which rewrites every stored entry in place before any code is read; the
// helper's generic append stores raw bits too (stores, counter and barriers unchanged). Mode 0x10000 = MUTANT ax (checks only): the
// half selectors swapped (must FAIL the checks). v19s text follows.
// K3.1 C16 k31_c16.cu v0.19 candidate v19s (wattn kit/c16t19, WATTNR218.17, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v18c (34f3217f) with a ROW-WIDE SAMPLED stream bound for lean rows: 4,096 keys at positions floor((2s + 1) n / 8,192) (4 a thread,
// loaded with c0), L1 = the sample's J-th largest code, J = min(4,096, ceil(K x TMARG x 4,096 / n)) (two 8-bit radix levels in the own-list
// SMEM); no c0 histogram, no pass 0; every chunk (c0 first) streams at L1 and ALL entries enter the histogram; pass 1 as before; v_r < L1
// (fewer than K keys >= L1) -> the v0.9s recompute + walk emit (exact). The split helper computes the same L1 from the same sample: E1
// keeps only "both CTAs started" and the zeroed LW_CH; E2 and the merge are v18c's. Mode 0x10 (v19m): J >> 6 (a forced miss). v18c text follows.
// K3.1 C16 k31_c16.cu v0.18 candidate v18c (wattn kit/c16t18, WATTNR218.17, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v17t (734a2743) with a size-2 CLUSTER split of lean rows (launch: grid = 2 x rows, cluster dims (2, 1, 1); a non-cluster launch
// (implicit 1x1x1) runs v17t's path unchanged, row = blockIdx.x):
//  (1) cluster rank 0 = the leader: v17t's row (zero fill, c0 histogram, pass 0, L1); it writes L1 and a zero helper count to its own
//      SMEM, then barrier.cluster.arrive.release + wait.acquire (E1), streams processing indices [0, nch - hk) into the lower half of its
//      entry buffer (stores below CAPH = CAPE / 2), then barrier.cluster.arrive.relaxed + wait.acquire (E2) and merges.
//  (2) cluster rank 1 = the helper (lean rows only; short rows and the stop modes 5 / 6 / 7 / 0x80 exit at once): loads its first chunk,
//      arrive.relaxed + wait.acquire (E1), reads L1 from the leader's SMEM (mapa), streams [nch - hk, nch) with its OWN counter into the
//      leader's upper half [CAPH, CAPE) (generic stores through the mapped address), writes its count to the leader's LW_CH, then
//      arrive.release + wait.acquire (E2), and exits. hk = nch / 2 (mode bits 12-15 override, clamped to [1, nch - 1]).
//  (3) merge (leader, after E2 and a CTA barrier): both halves within CAPH -> the helper's entries move down to [ctL, ctL + ctH) round by
//      round (destination <= source, two barriers a round); either half past CAPH -> the overflow path (v0.9s recompute; exact).
//  Mode bits: 0x200 = no split (helpers exit; the c2n control), 0x400 = the helper prefetches up to 3 of its chunks into its own SMEM
//  before E1 (c2p), 0x800 = MUTANT c2x (checks only): the leader's E2 wait moves AFTER the merge reads (must FAIL the checks).
// Sync (our own protocol; kernel-sync-audit per-edge write-up in DESIGN_SELECT s98): every cross-CTA access is between the helper's
// E1 wait (the leader has arrived: both CTAs started) and its E2 arrive; the leader exits only after its E2 wait; each thread arrives
// once per phase and waits before its next arrive; no mixed-scope atomics (each counter has one CTA's threads only); generic proxy only.
// The hop (words, tags, polls, epochs) is v0.9s's byte for byte. v17t text follows.
// K3.1 C16 k31_c16.cu v0.17 candidate v17t (wattn kit/c16t16, WATTNR218.16, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v0.15 (5fbe1e53) with: pT: the tight stream bound L1 = c0's K1-th code (K1 = min(K, ceil(K x 2 x 32,768 / n))); pass 1 v_r < L1 -> a second stream over [L0, L1) and pass 2 (exact either way)
// No memory-sync change (the hop is v0.9s's bytes; __syncthreads, shared atomics and warp shuffles only). v0.15 text follows.
// K3.1 C16 k31_c16.cu v0.15 candidate (wattn kit/c16t14 v15, WATTNR218.15, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v0.14 (9bc3e6ea) with the lean-row stream rebuilt (rows n > 32,768 local keys):
//  (1) c0 = the last FULL chunk (n / CHK - 1); step 1 histograms it in full, pass 0 gives L0 = its KTOP-th code (a lower bound of v_r);
//  (2) stream (every chunk, c0 first; next chunk's loads in flight): no barrier, no clamp, no histogram atomic in the loop. One
//      set.geu.bf16x2 per 2 keys against L0's BF16 value (unordered: NaN passes; -0 / +0 equal), so the mask holds every key with code
//      >= L0 (a superset; entries keep the exact code). One shared atomic a warp a chunk reserves a run in ONE block-wide buffer of CAPE
//      entries (code << 16 | index in chunk, plus a chunk byte). Entries past CAPE are counted, not stored;
//  (3) one barrier; entries of chunks != c0 go into the histogram (c0's keys are counted already; counters at codes >= L0 stay
//      <= KTOP + CAPE < 65,536: L0's counter was clamped to <= KTOP, codes above L0 hold < KTOP of c0). Entries > CAPE (pathological
//      ties, a loose L0): v0.9s's chunked histogram from scratch (clamp after each chunk, two scans) and the walk emit; exact either way;
//  (4) pass 1 (tot = n) gives v_r, v0.9s's step 4 the list; the emit reads the buffer (thread t <-> entries t, t + NT, ...) with one
//      packed scan; ties at t* in that order (value-exact; the tie subset is not order-fixed, as NSF);
//  (5) timing-only stop modes (outputs invalid): md 15 | 0x80 after pass 0 (short rows: md 14 / 15 stop there too), md 15 | 0x40 stream
//      loads only, md 15 stream masks + counts only, md 14 stream with appends.
// The hop (words, tags, polls, epochs) is v0.9s's byte for byte: no memory-sync change (__syncthreads, shared atomics and warp
// shuffles only). Dynamic SMEM (NBW + CAP + PTMAX + 48 + CAPE + CAPE / 4) * 4 = 231,136 B. v0.14 text follows.
// K3.1 C16 k31_c16.cu v0.14 candidate (wattn kit/c16t13 v14, WATTNR218.14, 12-04 PST, Claude Code; VR200 internal; RIG ONLY; Tier 0)
// = v0.9s (723d2ddc) with lean rows (n > LCP_MIN local keys, default 32,768; v14a builds with 0):
//  (1) the kernel loads chunk c0 (the last chunk when it holds >= KTOP keys, else the one before; short rows: the row) and step 1
//      histograms it with v0.9s's code;
//  (2) steps 2-3 (v0.9s's thread-per-group pass, one packed scan, warp 0 in the crossing group) run twice for lean rows: pass 0 on c0's
//      histogram gives L0 = c0's KTOP-th code (a lower bound of this rank's v_r) and clamps L0's counter to <= KTOP;
//  (3) chunk passes: c0's keys >= L0 are stored; every later chunk (descending, next chunk's loads in flight) counts in the histogram
//      and stores only its keys >= L0; candidates sit in per-warp segments (576 words, code << 16 | index in chunk, per-warp chunk ends);
//      one barrier a chunk sums the candidates: past WRAPT since the last clamp, every counter is clamped to <= KTOP (v0.9s's clamp), so
//      no 16-bit counter can wrap; counts at codes >= L0 are exact (or clamped at codes <= v_r), so v_r and the list are exact;
//  (4) pass 1 (tot = n; two scans after a clamp) gives v_r; v0.9s's step 4 writes the list;
//  (5) no post-send compaction for lean rows; the emit reads the segments (thread t <-> its warp's entries lane, lane + 32, ...; chunk
//      from the per-warp ends) with one packed block scan; a full segment takes v0.9s's walk emit (exact). Ties at t* in segment order.
// The hop (words, tags, polls, epochs) is v0.9s's byte for byte: no memory-sync change (__syncthreads, shared atomics and warp shuffles
// only). Dynamic SMEM (NBW + CAP + PTMAX + 48 + NWP * 32 + NWP * SEG) * 4 = 219,360 B. v0.9s text follows.
// K3.1 C16 served source k31_c16.cu v0.9s (word package v0.2; wattn WATTNR218.9, 12-04 PST, Claude Code; VR200 internal; RIG ONLY until
// gated) = v0.8s (package v0.1, 028354ca) with:
//  (1) the compaction store pass of v0.6 (unrolled predicated stores; c16h measured v0.7's set-bit loop +0.46 us a call slower on real
//      rows); v0.7's shift slot math stays.
//  (2) long rows: n > 32,768 local keys (block-uniform per row). The served context_len 1,048,576 (r28smk boot log) gives a page-table
//      bound of about 262,144 local keys, so rows longer than the register-resident 32,768 must be exact in-kernel (a captured call
//      cannot decline per row). Long path: (a) histogram over 32,768-key chunks; after each chunk every 16-bit counter is clamped to
//      KTOP (a code holding >= KTOP keys sits at or below v_r, where only "count >= what is needed" is used: the crossing tests, the
//      cumulative list counts (<= 2 KTOP - 1) and the tie quota min(count, need) are unchanged by the clamp), so no counter can pass
//      KTOP + 32,768 < 65,536; (b) group pass with two scans (clamped sums, distinct codes) and tot = n; (c) compaction re-reads each
//      chunk (L2) and stores (code, index) pairs (CCAPL = CCAP / 2 pairs); (d) emit from the pairs, slots from the global page table;
//      (e) walk emit chunk by chunk with running offsets, ties placed after the combine's N_rank(> t*). The hop (words, tags, polls,
//      epochs) is v0.6's byte for byte: no memory-sync change. Short rows (n <= 32,768) run v0.6's code + the shift slot math.
// v0.8s text follows.
// K3.1 C16 served source k31_c16.cu = wattn kit/c16h c16v7.cu (495133a7) + out_slots -1 fill after cnt, kernel c16s_select (C16 v0.8s;
// wattn WATTNR218.8, 12-03 PST, Claude Code; VR200 internal; RIG ONLY until gated). Rig history follows.
// wattn kit/c16h c16v7.cu (WATTNR218.8, 12-03 PST, Claude Code; K3.1 campaign, VR200 internal; RIG ONLY; Tier 0 EXPLORATORY 4-GPU unit; QUESTION.md).
// C16 v0.7 = v0.6 (kit/c16g c16v6.cu d95c6883) with two local changes aimed at what c16g (gpool rhea 20261203-233931-wattn-c16g-0df6)
// measured at 88 real rows (local 7.96 | sends 1.20 | compaction after the sends +2.70, alone +3.62 | receive 1.53 | t* 1.43 | emit 1.95):
//  (a) compaction store pass: a loop over the SET bits of the candidate mask (ffs; about 2 a thread at 88 real rows) with a register
//      select of the key word, instead of 32 predicated bit positions a thread.
//  (b) emit and walk emit: slot = spt[pos >> log2(span)] << log2(span) | (pos & (span - 1)) when span is a power of two (served: 256);
//      other spans keep the division (block-uniform branch).
// No sync change: the hop (sends, tags, polls, epochs) is v0.6's byte for byte.
// C16 v0.6 text follows.
// wattn kit/c16g c16v6.cu (WATTNR218.8, 12-03 PST, Claude Code; K3.1 campaign, VR200 internal; RIG ONLY; Tier 0 EXPLORATORY 4-GPU unit; QUESTION.md).
// C16 v0.6 = v0.5 (kit/c16f c16v5.cu 96dd84be) with:
//  (a) receive side per source: thread t <-> source s = t >> 8, entry k = (t & 255) + 256 j. Each thread loads its source's header word
//      AND its first entry word in the same round (speculative; a word whose tag is not this epoch is re-polled, and words at k >= M are
//      ignored), then batches its entries j = 1..3 (k < 1024) and polls k >= 1024 one at a time (rare: list max 902 in c16f). v0.5 polled
//      the 8 header words with 8 threads, barriered, then polled the entries (two serialized round trips + a barrier). Same words, same
//      tags, same per-word Lamport validity: a payload is used only from a word whose 32-bit tag equals this call's epoch.
//  (b) mode bit 0x20 = v0.5's receive code (legacy control); mode & 15 is the stop mode. New stops: 10 after the sends (+ page-table
//      store), 11 + compaction (10 / 11 advance the epoch and do not poll), 12 (legacy only) + header polls, 13 local + compaction only
//      (no sends, no polls, epoch unchanged).
//  (c) stm (optional, may be null): tid 0 writes clock64() at 6 points a row (after the wait | before the sends | after the compaction |
//      after the receive barrier | after t* | end) for an in-kernel split; one 64-bit store each, after the point.
// Sync note: (a) changes WHEN and BY WHICH THREAD the same tagged words are loaded; no producer change, no new flag, no fence change.
// C16 v0.5 text follows.
// wattn kit/c16f c16v5.cu (WATTNR218.7, 12-03 PST, Claude Code; K3.1 campaign, VR200 internal; RIG ONLY; Tier 0 EXPLORATORY 4-GPU unit; QUESTION.md).
// C16 v0.5 = v0.4 (kit/c16e c16v4.cu 2234857a) with three changes aimed at phases c16e (gpool rhea 20261203-230251-wattn-c16e-6f29) measured:
//  (a) compaction (+5.0 us real): one MASK pass (both order keys of a 32-bit word in 4 ops: k2 = w ^ (((w >> 15) & 0x10001) * 0x7FFF |
//      0x80008000), two half compares) gives a 32-bit candidate mask a thread; nc = popc; the store pass touches only set bits.
//  (b) hop (+4.7): the page-table slice is loaded into a register at kernel start (one entry a thread, npg <= 520) and stored to SMEM after
//      the sends (v0.4 loaded it cold between the sends and the header polls); the send loop maps thread -> (destination tid & 3, word
//      tid >> 2), no integer division. The words, addresses, tags and polls are v0.2's: no change to the Lamport protocol.
//  (c) histogram: packed order keys and a valid-key mask (no per-key bounds compare).
// C16 v0.4 text follows.
// C16 v0.4 = v0.3 (kit/c16d c16v3.cu 0a305d61) + a compacted emit. c16d (gpool rhea 20261203-225336-wattn-c16d-d676) measured v0.3's emit at
// +8.2 us a call (two walks over all 32 keys a thread after the hop). v0.4 walks the row ONCE before the polls, while the hop's words are in
// flight: keys with code >= v_r (the only keys this rank can select: t* >= V >= v_r for a rank with >= K keys; a rank below K selects
// from all its keys and its v_r is its lowest code) go to SMEM as code << 16 | index, in walk order (one count, one block scan, stores).
// After t*, the emit reads only that set (contiguous chunks of about 2-3 a thread, one packed scan, stores). When the set exceeds CCAP
// (pathological ties, e.g. all-equal rows) the v0.3 walk emit runs instead. Modes 8 / 9 force the walk emit (9 = count + scan only, no
// stores; timing only) to place v0.3's +8.2. The compaction adds no memory-sync code (SMEM only); the hop code is v0.2's.
// C16 v0.3 text follows.
// C16 v0.3: exact DCP4 top-k of BF16 index logits in ONE kernel and ONE cross-GPU hop, by counting (algorithm as v0.1 / v0.2: each rank
// sends the list of its present codes >= v_r (its own K-th code) with cumulative counts; every rank computes the same t* and the same
// rank-order tie quotas from the 4 lists). Changes from v0.2 (kit/c16c c16v2.cu d3342e0a), each aimed at a phase that c16c (gpool rhea
// 20261203-223500-wattn-c16c-df02) measured:
//  (a) scans + list (+6.5 real / +5.1 iid us): the histogram is quad-swizzled (logical quad q of group g is stored at physical quad
//      (q + g) & 7), so ONE THREAD a group reads its group's 8 quads conflict-free (the 8 lanes of a 128-bit phase hold 8 consecutive
//      groups and hit 8 different bank quads). Group sums and present-code counts come from registers (no 32-iteration warp loops, no
//      shuffle reductions), ONE packed block scan (keys << 16 | codes), and each group's own thread writes its list entries walking its
//      quads from the top (cumulative counts in registers).
//  (b) combine (+14.0 real / +2.8 iid): t* by a 2-round parallel bisection on the code axis. Round 1: 256 probe codes x 4 lists, one
//      binary search a thread, 4-lane shuffle sums, __syncthreads_count gives the bracket. Round 2: every code of the <= 256-code
//      bracket x 4 lists; the one crossing lane group writes t*, need and this rank's quota. No loop over list entries.
//  (c) emit (+8.1 / +9.4): no atomics or ballots: each thread counts its keys above t* and its ties at t*, one packed block scan, then
//      predicated stores at the scanned offsets (keys above t* first, ties in thread order up to the quota after all of them).
//  (d) V (the lower bound for t*) = max v_r over ranks holding >= K keys, else the lowest v_r. v0.2 used the max over all ranks, which
//      is wrong when a rank holds fewer than K keys and t* sits below that rank's lowest code (short rows; cell s11, v0.2 as control).
//  The hop (send, page-table staging, polls) is byte-for-byte v0.2's protocol code; only the SMEM stride of the received lists changed
//  (LSTR = CAP + 8: the 4 lists start on 4 different bank octets for the round-1 searches). No memory-sync code changed.
// Sync edges (Tier 0, unchanged from v0.2): Lamport words L1 (producer: any thread, st.relaxed.sys.global.b64 to the peer's slot word;
// consumer: one thread, ld.relaxed.sys.global.b64 until the tag matches; 64-bit naturally aligned = single-copy atomic, so a matching
// tag implies its payload). Slots double-buffered by epoch parity: a rank writes epoch e+2 into the parity of e only after it read every
// peer's e+1 words, which each peer writes after its call e (and its reads of e) ended. Epochs per row in device memory (graph replay).
// Forward progress: grid = rows <= SM count, 1 CTA an SM: co-resident in this rig, not guaranteed by CUDA. Deadline 20 s -> trap.
#include <cub/block/block_scan.cuh>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <stdint.h>
#include <cuda_bf16.h>

#define LEAN_MASK (0)  // LEAN: the mode bits kept at run time
#define NT 1024
#define KTOP 2048
#define NRK 4
#define PER 4            // uint4 (8 BF16) a thread: rows up to 32,768 keys
#define NBW 32768        // histogram words: 65,536 16-bit counters
#define NG 1024          // groups of 64 codes (32 words, 8 quads); thread t <-> group NG - 1 - t
#define CAP 2048         // list entries (distinct codes >= v_r <= K)
#define LSTR (CAP + 8)   // SMEM stride of the received lists
#define SLOT64 (2 + CAP) // 64-bit words a (parity, row, src) slot: 2 headers + entries
#define PTMAX 520        // page-table entries staged a row (span >= 256 and n <= 32,768)
#define FULL 0xffffffffu
#define CBASE (4 * LSTR + 224)  // compacted keys in the histogram region, after the 4 received lists (16-byte aligned)
#define CCAP (NBW - CBASE)      // 24,320 entries
#define CCAPL (CCAP / 2)        // v0.9 long rows: 12,160 (code, index) pairs
#define CHK (NT * PER * 8)      // v0.9: keys a chunk (32,768)
#define NWP (NT / 32)           // v0.14: warps
#define CAPE 17920              // v0.15 lean rows: block-wide entries (code << 16 | index in chunk) + one chunk byte each
#define LWB (NBW + CAP + PTMAX) // v0.15: lean-row words after the page-table slice (48):
#define LW_L0 (NWP + 0)         //   L0
#define LW_FL (NWP + 1)         //   flags: 1 entries passed CAPE (recompute + walk emit), 2 the recompute ran (two scans)
#define LW_CT (NWP + 2)         //   entries reserved (the reservation counter; may pass CAPE)
#define LW_L1 (NWP + 3)         // v0.17 pT: L1 (the stream bound); flag 16 = the miss path ran
#define TMARG 2                 // v0.17 pT: K1 = min(K, ceil(K x TMARG x 32,768 / n))
#define LW_CH (NWP + 4)         // v18c: the helper's entry count (written by the helper through DSMEM before its E2 release)
#define LW_CM (NWP + 5)         // v21m: entries in all (the merged count; > CAPE = the overflow path)
#define LW_CS (NWP + 6)         // v21m: the split point cs (entries [0, cs) then [CAPH, CAPH + LW_CM - cs))
#define CAPH (CAPE / 2)         // v18c: entries a half (leader [0, CAPH), helper [CAPH, CAPE)) under the split
#define SMP (4 * NT)            // v19: sampled keys a lean row
#define CWB (LWB + 48)          // v0.15: CAPE entry words, then CAPE chunk bytes (CAPE / 4 words)
#define LCP_MIN CHK             // v0.15: rows with n > 32,768 (n >= KTOP) take the lean path
#define SRW 4096                // v26s: bitmap + prefix words (2,048 pairs) at the top of the entry words [CAPE - SRW, CAPE)
static_assert(NT == 1024 && NWP == 32 && SRW == 4 * NT && KTOP == 2 * NT && KTOP <= CAP, "v26s layout");

typedef cub::BlockScan<unsigned, NT, cub::BLOCK_SCAN_WARP_SCANS> BSU;

__device__ __forceinline__ uint32_t okey16(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); }
// swizzled histogram word of code c: group g = c >> 6, word w = (c >> 1) & 31 (quad w >> 2, lane-in-quad w & 3)
__device__ __forceinline__ uint32_t hword(uint32_t c) {
  const uint32_t g = c >> 6, w = (c >> 1) & 31u;
  return (g << 5) | ((((w >> 2) + g) & 7u) << 2) | (w & 3u);
}
// v0.9: chunk c of a row into registers (uint4 index c * NT * PER + tid + j * NT) and its valid-key mask (bit j * 8 + k)
__device__ __forceinline__ void load_chunk(const uint4* __restrict__ x8, int n, int c, int tid, uint4 (&v)[PER], uint32_t& vm) {
  vm = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i8 = c * (NT * PER) + tid + j * NT;
    v[j] = (i8 * 8 < n) ? __ldg(x8 + i8) : make_uint4(0u, 0u, 0u, 0u);
    const int nv = min(max(n - i8 * 8, 0), 8);
    vm |= ((1u << nv) - 1u) << (j * 8);
  }
}
__device__ __forceinline__ uint64_t gtime() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
// RARE (mk_rare.py v2, WATTNR301.20): rare-path row counters (relaxed device-scope atomic adds by thread 0 inside rare branches
// only; nobody waits on them). g_c16rare[p] = rows of path p: 0 F3e single miss, 1 miss -> recompute, 2 lean overflow, 3 lean group pass,
// 4 group-pass miss -> recompute, 5 short-row walk; 6, 7 unused. Read by k31_c16.py v0.12d (cuModuleGetGlobal).
__device__ unsigned int g_c16rare[8];
__device__ __forceinline__ void st_relaxed_sys64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void st_release_sys64(unsigned long long* p, unsigned long long v) {  // v4: C16X2_FENCE 3 rig form
  asm volatile("st.release.sys.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_relaxed_sys64(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned long long poll_tag(const unsigned long long* p, unsigned e) {
  unsigned long long v = ld_relaxed_sys64(p);
  if ((unsigned)(v >> 32) == e) return v;
  const uint64_t t0 = gtime();
  while ((unsigned)((v = ld_relaxed_sys64(p)) >> 32) != e)
    if (gtime() - t0 > 20000000000ull) asm volatile("trap;");
  return v;
}
__device__ __forceinline__ int wscan_inc(int x, int lane) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(FULL, x, o);
    if (lane >= o) x += y;
  }
  return x;
}
// list L[0..m) (descending codes; entries code << 16 | cumulative count): a = N(>= c), b = N(> c); valid for c >= the list's v_r
__device__ __forceinline__ void cnt_at(const uint32_t* L, int m, int c, int& a, int& b) {
  int lo = 0, hi = m;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if ((int)(L[mid] >> 16) >= c) lo = mid + 1; else hi = mid;
  }
  if (lo == 0) { a = 0; b = 0; return; }
  const uint32_t e1 = L[lo - 1];
  a = (int)(e1 & 0xFFFFu);
  b = ((int)(e1 >> 16) == c) ? (lo > 1 ? (int)(L[lo - 2] & 0xFFFFu) : 0) : a;
}

// v0.15: chunk of processing index p (c0 first, then the others ascending)
__device__ __forceinline__ int lcp_chunk(int p, int c0) { return p == 0 ? c0 : p - 1 + (p - 1 >= c0 ? 1 : 0); }
// v0.15: candidate mask of the keys in v: valid and value >= L0's BF16 value (set.geu.bf16x2: unordered compares pass, -0 == +0), so
// every key with code >= L0 is in the mask (a superset; entries keep the exact code). Bit j * 8 + c <-> key (tid + j * NT) * 8 + c.
__device__ __forceinline__ uint32_t lcp_mask(const uint4 (&v)[PER], uint32_t vm, uint32_t l2) {
  const __nv_bfloat162 lb = *reinterpret_cast<const __nv_bfloat162*>(&l2);
  uint32_t cm = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const uint32_t w0 = v[j].x, w1 = v[j].y, w2 = v[j].z, w3 = v[j].w;
    const uint32_t m0 = __hgeu2_mask(*reinterpret_cast<const __nv_bfloat162*>(&w0), lb);  // 0xFFFF per passing half (low half = .x)
    const uint32_t m1 = __hgeu2_mask(*reinterpret_cast<const __nv_bfloat162*>(&w1), lb);
    const uint32_t m2 = __hgeu2_mask(*reinterpret_cast<const __nv_bfloat162*>(&w2), lb);
    const uint32_t m3 = __hgeu2_mask(*reinterpret_cast<const __nv_bfloat162*>(&w3), lb);
    const uint32_t a = __byte_perm(m0, m1, 0x6420u), b = __byte_perm(m2, m3, 0x6420u);  // byte k = key k (0xFF / 0x00)
    cm |= ((((a & 0x08040201u) * 0x01010101u) >> 24) | ((((b & 0x08040201u) * 0x01010101u) >> 20) & 0xF0u)) << (j * 8);
  }
  return cm & vm;
}
// v0.15: the keys of mask cm into the block-wide entries: one reservation a warp (lane 31's inclusive count), positions in lane order;
// entries at positions >= CAPE are counted (the reservation) but not stored.
__device__ __forceinline__ void lcp_append(const uint4 (&v)[PER], uint32_t cm, int ck, uint32_t* ent, uint8_t* ech, uint32_t* ctr,
                                           int tid, int lane, int cap) {  // v18c: positions >= cap are counted, not stored
  const int c = __popc(cm);
  const int inc = wscan_inc(c, lane);
  const int wt = __shfl_sync(FULL, inc, 31);
  int base = 0;
  if (lane == 31 && wt > 0) base = (int)atomicAdd(ctr, (unsigned)wt);
  base = __shfl_sync(FULL, base, 31);
  int pos = base + inc - c;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    uint32_t bm = (cm >> (j * 8)) & 0xFFu;
    while (bm) {
      const int cc = __ffs(bm) - 1;
      bm &= bm - 1u;
      const int wi = cc >> 1;
      const uint32_t wd = wi == 0 ? v[j].x : (wi == 1 ? v[j].y : (wi == 2 ? v[j].z : v[j].w));
      const uint32_t code = (wd >> ((cc & 1) << 4)) & 0xFFFFu;  // v20a: RAW BF16 bits (okey16 in the entry histogram loop)
      if (pos < cap) { ent[pos] = (code << 16) | (uint32_t)((tid + j * NT) * 8 + cc); ech[pos] = (uint8_t)ck; }
      ++pos;
    }
  }
}
// v20a: predicated entry stores at 32-bit shared addresses (word ea, byte ba), both skipped when ok == 0
__device__ __forceinline__ void st_ent_s(uint32_t ea, uint32_t ew, uint32_t ba, uint32_t bv, int ok) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %4, 0;\n\t@p st.shared.u32 [%0], %1;\n\t@p st.shared.u8 [%2], %3;\n\t}"
               :: "r"(ea), "r"(ew), "r"(ba), "r"(bv), "r"(ok) : "memory");
}
// v20a: the leader's append: one reservation a warp as lcp_append; entry = RAW BF16 bits << 16 | index (index = ib + j NT 8 + key in
// the quad pair, ib = tid * 8), chunk byte ck; positions >= cap are counted, not stored. xs = 0x10000 swaps the half selectors (MUTANT).
__device__ __forceinline__ void lcp_append_s(const uint4 (&v)[PER], uint32_t cm, uint32_t ck, uint32_t ents, uint32_t echs, uint32_t* ctr,
                                             uint32_t ib, int lane, int cap, uint32_t xs) {
  const int c = __popc(cm);
  const int inc = wscan_inc(c, lane);
  const int wt = __shfl_sync(FULL, inc, 31);
  int base = 0;
  if (lane == 31 && wt > 0) base = (int)atomicAdd(ctr, (unsigned)wt);
  base = __shfl_sync(FULL, base, 31);
  int pos = base + inc - c;
  const uint32_t s0 = xs ? 0x3254u : 0x1054u, s1 = xs ? 0x1054u : 0x3254u;  // PRMT: low half (bytes 1,0) / high half (bytes 3,2) over the index
  // LS1R (wattn WATTNR301.11, kit/c16ls3): ONE loop over all 32 candidate bits, ascending (= the j-then-bit order of v20a's four per-byte
  // loops: same positions, words and chunk bytes); the key word picked from v by a select tree on cc bits 1-4 (no SMEM); trips = the max
  // over the warp's lanes of popc(cm) instead of four loops of max popc(byte) plus four loop setups.
  static_assert(PER == 4, "LS1R select tree");
  uint32_t bm = cm;
  while (bm) {
    const uint32_t cc = (uint32_t)(__ffs(bm) - 1);
    bm &= bm - 1u;
    uint32_t w[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const uint32_t lo = (cc & 2u) ? v[j].y : v[j].x, hi = (cc & 2u) ? v[j].w : v[j].z;
      w[j] = (cc & 4u) ? hi : lo;
    }
    const uint32_t wa = (cc & 8u) ? w[1] : w[0], wb = (cc & 8u) ? w[3] : w[2];
    const uint32_t wd = (cc & 16u) ? wb : wa;
    const uint32_t ew = __byte_perm(wd, ib + (cc >> 3) * (uint32_t)(NT * 8) + (cc & 7u), (cc & 1u) ? s1 : s0);
    st_ent_s(ents + 4u * (uint32_t)pos, ew, echs + (uint32_t)pos, ck, pos < cap ? 1 : 0);
    ++pos;
  }
}
// v21h: predicated entry stores into the LEADER's SMEM at 32-bit shared::cluster addresses (word ea, byte ba), both skipped when ok == 0
__device__ __forceinline__ void st_ent_c(uint32_t ea, uint32_t ew, uint32_t ba, uint32_t bv, int ok) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %4, 0;\n\t@p st.shared::cluster.u32 [%0], %1;\n\t@p st.shared::cluster.u8 [%2], %3;\n\t}"
               :: "r"(ea), "r"(ew), "r"(ba), "r"(bv), "r"(ok) : "memory");
}
// v21h: shared::cluster address in CTA r of this CTA's shared address a (PTX 9.7.10.26)
__device__ __forceinline__ uint32_t mapa_c(uint32_t a, uint32_t r) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r));
  return d;
}
// v21h: the HELPER's append (the leader's lcp_append_s with cluster stores): one reservation a warp as lcp_append; entry = RAW BF16 bits << 16 | index (index = ib + j NT 8 + key in
// the quad pair, ib = tid * 8), chunk byte ck; positions >= cap are counted, not stored. xs = 0x10000 swaps the half selectors (MUTANT).
__device__ __forceinline__ void lcp_append_c(const uint4 (&v)[PER], uint32_t cm, uint32_t ck, uint32_t ents, uint32_t echs, uint32_t* ctr,
                                             uint32_t ib, int lane, int cap, uint32_t xs) {
  const int c = __popc(cm);
  const int inc = wscan_inc(c, lane);
  const int wt = __shfl_sync(FULL, inc, 31);
  int base = 0;
  if (lane == 31 && wt > 0) base = (int)atomicAdd(ctr, (unsigned)wt);
  base = __shfl_sync(FULL, base, 31);
  int pos = base + inc - c;
  const uint32_t s0 = xs ? 0x3254u : 0x1054u, s1 = xs ? 0x1054u : 0x3254u;  // PRMT: low half (bytes 1,0) / high half (bytes 3,2) over the index
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    uint32_t bm = (cm >> (j * 8)) & 0xFFu;
    const uint32_t ibj = ib + (uint32_t)(j * NT * 8);
    while (bm) {
      const uint32_t cc = (uint32_t)(__ffs(bm) - 1);
      bm &= bm - 1u;
      const uint32_t lo = (cc & 2u) ? v[j].y : v[j].x, hi = (cc & 2u) ? v[j].w : v[j].z;
      const uint32_t wd = (cc & 4u) ? hi : lo;
      const uint32_t ew = __byte_perm(wd, ibj + cc, (cc & 1u) ? s1 : s0);
      st_ent_c(ents + 4u * (uint32_t)pos, ew, echs + (uint32_t)pos, ck, pos < cap ? 1 : 0);
      ++pos;
    }
  }
}
// v21q: predicated generic entry stores (64-bit addresses held in registers), both skipped when ok == 0
__device__ __forceinline__ void st_ent_g(unsigned long long ea, uint32_t ew, unsigned long long ba, uint32_t bv, int ok) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %4, 0;\n\t@p st.u32 [%0], %1;\n\t@p st.u8 [%2], %3;\n\t}"
               :: "l"(ea), "r"(ew), "l"(ba), "r"(bv), "r"(ok) : "memory");
}
// v21q: the HELPER's append at opaque generic addresses: one reservation a warp as lcp_append; entry = RAW BF16 bits << 16 | index (index = ib + j NT 8 + key in
// the quad pair, ib = tid * 8), chunk byte ck; positions >= cap are counted, not stored. xs = 0x10000 swaps the half selectors (MUTANT).
__device__ __forceinline__ void lcp_append_q(const uint4 (&v)[PER], uint32_t cm, uint32_t ck, unsigned long long ents, unsigned long long echs, uint32_t* ctr,
                                             uint32_t ib, int lane, int cap, uint32_t xs) {
  const int c = __popc(cm);
  const int inc = wscan_inc(c, lane);
  const int wt = __shfl_sync(FULL, inc, 31);
  int base = 0;
  if (lane == 31 && wt > 0) base = (int)atomicAdd(ctr, (unsigned)wt);
  base = __shfl_sync(FULL, base, 31);
  int pos = base + inc - c;
  const uint32_t s0 = xs ? 0x3254u : 0x1054u, s1 = xs ? 0x1054u : 0x3254u;  // PRMT: low half (bytes 1,0) / high half (bytes 3,2) over the index
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    uint32_t bm = (cm >> (j * 8)) & 0xFFu;
    const uint32_t ibj = ib + (uint32_t)(j * NT * 8);
    while (bm) {
      const uint32_t cc = (uint32_t)(__ffs(bm) - 1);
      bm &= bm - 1u;
      const uint32_t lo = (cc & 2u) ? v[j].y : v[j].x, hi = (cc & 2u) ? v[j].w : v[j].z;
      const uint32_t wd = (cc & 4u) ? hi : lo;
      const uint32_t ew = __byte_perm(wd, ibj + cc, (cc & 1u) ? s1 : s0);
      st_ent_g(ents + 4ull * (uint32_t)pos, ew, echs + (uint32_t)pos, ck, pos < cap ? 1 : 0);
      ++pos;
    }
  }
}
// v0.15 stream of a lean row (block-uniform; no barrier inside): v / vm = c0 on entry (already histogrammed).
// abl (timing only): 1 = masks + counts only, 2 = loads only (each keeps its work live through a never-true flag write).
__device__ __forceinline__ void lcp_stream(const uint4* __restrict__ x8, int n, int nch, int c0, int tid, uint4 (&v)[PER], uint32_t vm,
                                           int L0, uint32_t* lw, uint32_t* ent, uint8_t* ech, int abl, int cap, uint32_t xs) {
  const int lane = tid & 31;
  const uint32_t ents = (uint32_t)__cvta_generic_to_shared(ent), echs = (uint32_t)__cvta_generic_to_shared(ech), ib = (uint32_t)tid * 8u;  // v20a
  const uint32_t lb = (L0 & 0x8000) ? ((uint32_t)L0 & 0x7FFFu) : (~(uint32_t)L0 & 0xFFFFu);  // BF16 bits of code L0 (okey16 inverse)
  const uint32_t l2 = lb | (lb << 16);
  uint4 nv[PER];
  uint32_t nvm = 0u, acc = 0u;
  if (nch > 1) load_chunk(x8, n, lcp_chunk(1, c0), tid, nv, nvm);
  for (int p = 0; p < nch; ++p) {
    if (p > 0) {
#pragma unroll
      for (int j = 0; j < PER; ++j) v[j] = nv[j];
      vm = nvm;
      if (p + 1 < nch) load_chunk(x8, n, lcp_chunk(p + 1, c0), tid, nv, nvm);
    }
    if (abl == 2) {
#pragma unroll
      for (int j = 0; j < PER; ++j) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
      continue;
    }
    const uint32_t cm = lcp_mask(v, vm, l2);
    if (abl == 1) { acc += (uint32_t)__popc(cm); continue; }
    lcp_append_s(v, cm, (uint32_t)lcp_chunk(p, c0), ents, echs, lw + LW_CT, ib, lane, cap, xs);  // v20a
  }
  if (abl && acc == 0x9e3779b9u) atomicOr(lw + LW_FL, 4u);
}
// v0.17 pT miss path (rare): every chunk (c0 first) reloaded; keys in [Llo, Lhi) (mask at Llo minus mask at Lhi: disjoint from the first
// stream's keys, and with it a superset of the codes >= Llo) appended at the shared counter.
__device__ __noinline__ void lcp_stream2(const uint4* __restrict__ x8, int n, int nch, int c0, int tid, int Llo, int Lhi, uint32_t* lw,
                                         uint32_t* ent, uint8_t* ech) {
  const int lane = tid & 31;
  const uint32_t blo = (Llo & 0x8000) ? ((uint32_t)Llo & 0x7FFFu) : (~(uint32_t)Llo & 0xFFFFu);
  const uint32_t bhi = (Lhi & 0x8000) ? ((uint32_t)Lhi & 0x7FFFu) : (~(uint32_t)Lhi & 0xFFFFu);
  const uint32_t l2lo = blo | (blo << 16), l2hi = bhi | (bhi << 16);
  for (int p = 0; p < nch; ++p) {
    uint4 v[PER];
    uint32_t vm;
    load_chunk(x8, n, lcp_chunk(p, c0), tid, v, vm);
    const uint32_t cm = lcp_mask(v, vm, l2lo) & ~lcp_mask(v, vm, l2hi);
    lcp_append(v, cm, lcp_chunk(p, c0), ent, ech, lw + LW_CT, tid, lane, CAPE);
  }
}
// v0.15 overflow path (entries > CAPE): v0.9s's step 1 from scratch: zero fill, every chunk's keys into the histogram, every counter
// clamped to <= KTOP after each chunk (no counter can pass KTOP + 32,768 < 65,536). Rare rows only; kept out of line.
__device__ __noinline__ void lcp_recompute(const uint4* __restrict__ x8, int n, int nch, int tid, uint32_t* h) {
  uint4* h4 = reinterpret_cast<uint4*>(h);
  for (int i = tid; i < NBW / 4; i += NT) h4[i] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  for (int ck = 0; ck < nch; ++ck) {
    uint4 v[PER];
    uint32_t vm;
    load_chunk(x8, n, ck, tid, v, vm);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        const int b0 = j * 8 + 2 * hh;
        if ((vm >> b0) & 1u) { const uint32_t code = k2 & 0xFFFFu; atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }
        if ((vm >> (b0 + 1)) & 1u) { const uint32_t code = k2 >> 16; atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }
      }
    }
    __syncthreads();
    for (int i = tid; i < NBW; i += NT) {
      const uint32_t w = h[i];
      const uint32_t nw = (min(w >> 16, (uint32_t)KTOP) << 16) | min(w & 0xFFFFu, (uint32_t)KTOP);
      if (nw != w) h[i] = nw;
    }
    __syncthreads();
  }
}

// v19: the J-th largest (1 <= J <= 4 x NT) of the block's sampled codes (4 a thread): two 8-bit radix levels in cnt[0..511] (zeroed
// here); block-uniform result. Every thread of the block calls it.
__device__ __noinline__ int smp_select(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, int J, uint32_t* cnt, int tid) {
  __shared__ int s_sel[2];
  const int lane = tid & 31;
  if (tid < 512) cnt[tid] = 0u;
  __syncthreads();
  atomicAdd(&cnt[s0 >> 8], 1u); atomicAdd(&cnt[s1 >> 8], 1u); atomicAdd(&cnt[s2 >> 8], 1u); atomicAdd(&cnt[s3 >> 8], 1u);
  __syncthreads();
  if (tid < 32) {  // lane owns bins 255 - 8 lane - k (k = 0..7): lane 0 = the top bins
    uint32_t b[8];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { b[k] = cnt[255 - 8 * lane - k]; s += (int)b[k]; }
    const int inc = wscan_inc(s, lane);
    int run = inc - s;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (run < J && run + (int)b[k] >= J) { s_sel[0] = 255 - 8 * lane - k; s_sel[1] = J - run; }
      run += (int)b[k];
    }
  }
  __syncthreads();
  const uint32_t hb = (uint32_t)s_sel[0];
  if ((s0 >> 8) == hb) atomicAdd(&cnt[256 + (s0 & 255u)], 1u);
  if ((s1 >> 8) == hb) atomicAdd(&cnt[256 + (s1 & 255u)], 1u);
  if ((s2 >> 8) == hb) atomicAdd(&cnt[256 + (s2 & 255u)], 1u);
  if ((s3 >> 8) == hb) atomicAdd(&cnt[256 + (s3 & 255u)], 1u);
  __syncthreads();
  if (tid < 32) {
    const int J2 = s_sel[1];
    uint32_t b[8];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { b[k] = cnt[256 + 255 - 8 * lane - k]; s += (int)b[k]; }
    const int inc = wscan_inc(s, lane);
    int run = inc - s;
    int lb = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (run < J2 && run + (int)b[k] >= J2) lb = 255 - 8 * lane - k;
      run += (int)b[k];
    }
    const unsigned bm = __ballot_sync(FULL, lb >= 0);
    if (lane == (bm ? __ffs(bm) - 1 : 0)) s_sel[0] = (int)((hb << 8) | (uint32_t)(lb >= 0 ? lb : 0));
  }
  __syncthreads();
  return s_sel[0];
}
// v20b: block sample of a lean row: run r = tid >> 1 at floor((2r + 1) n / 1,024) & ~7 (<= (n - 8) & ~7), keys 4 (tid & 1) .. + 3
// (one 8-byte load; rows are 16-byte aligned, so the address is 8-byte aligned)
__device__ __forceinline__ void smp_load(const uint16_t* __restrict__ xr, int n, int tid, uint32_t (&sc)[4]) {
  const long long r = tid >> 1;
  const int p = min((int)((((2ll * r + 1ll) * (long long)n) / 1024ll) & ~7ll), (n - 8) & ~7) + 4 * (tid & 1);
  const uint2 w = __ldg(reinterpret_cast<const uint2*>(xr + p));
  sc[0] = okey16(w.x & 0xFFFFu); sc[1] = okey16(w.x >> 16); sc[2] = okey16(w.y & 0xFFFFu); sc[3] = okey16(w.y >> 16);
}
__device__ __forceinline__ int smp_J(int n, int mode) {
  const int J = min(SMP, (KTOP * TMARG * SMP + n - 1) / n);
  return (mode & 0x10) ? max(1, J >> 6) : J;  // 0x10: v19m forced miss
}
// v18c cluster barrier (PTX ISA 9.7.15.3; not .aligned): arrive.release / arrive.relaxed; wait.acquire
__device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_rlx() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
__device__ __forceinline__ void cl_wait_acq() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
// v18c: the helper's chunk count (both cluster ranks compute it from the same n and mode)
__device__ __forceinline__ int split_hk(int nch, int mode) {
  int hk = nch / 2;
  const int ov = (mode >> 12) & 15;
  if (ov) hk = ov;
  return max(1, min(hk, nch - 1));
}
// v25e: a plain 32-bit global load kept in program order (issued early; its value is used much later)
__device__ __forceinline__ int ld_g32_early(const int* p) { int v; asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
// v26s: block-wide exclusive sum (NT = 1,024 = 32 warps): warp scan, warp totals in sw[32], ONE barrier, then each warp's prefix and the
// block total by two warp reduces (no 31-step loop over the warp totals). The caller must not rewrite sw until every thread has read it
// (v26s uses two arrays with barriers between their uses).
__device__ __forceinline__ int blk_exscan(int x, int lane, int warp, int* sw, int& total) {
  const int inc = wscan_inc(x, lane);
  if (lane == 31) sw[warp] = inc;
  __syncthreads();
  const int wv = sw[lane];
  total = __reduce_add_sync(FULL, wv);
  return __reduce_add_sync(FULL, lane < warp ? wv : 0) + inc - x;
}
// v26s (a) + (b), inlined (a __noinline__ form put 6 spill loads into the stream loop on the local sm_90a proxy): zero the SRW bitmap / prefix words, one barrier, then the
// entry histogram (raw -> code in place, as v25e) + the code's bit at its first occurrence (the counter's returned half is 0).
// SCN (wattn WATTNR301.8): blk_exscan on unsigned values (packed fields may pass 2^31); same contract as blk_exscan.
__device__ __forceinline__ unsigned blk_exscan_u(unsigned x, int lane, int warp, unsigned* sw, unsigned& total) {
  unsigned inc = x;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned y = __shfl_up_sync(FULL, inc, o);
    if (lane >= o) inc += y;
  }
  if (lane == 31) sw[warp] = inc;
  __syncthreads();
  const unsigned wv = sw[lane];
  total = __reduce_add_sync(FULL, wv);
  return __reduce_add_sync(FULL, lane < warp ? wv : 0u) + inc - x;
}
__device__ __forceinline__ void c16_sr_entries(uint32_t* ent, uint32_t* h, int ct, int cs, int tid, int mode) {
  uint32_t* bpw = ent + (CAPE - SRW);  // bitmap word w (codes 32 w .. 32 w + 31) at bpw[2 w], its prefix at bpw[2 w + 1]
  reinterpret_cast<uint4*>(bpw)[tid] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  const bool mu2 = (mode & 0x8000000) != 0;  // MUTANT mu2 (checks only): first occurrence tested on the whole counter word
  for (int k = tid; k < ct; k += NT) {
    const int kk = k < cs ? k : k + (CAPH - cs);  // v21m: virtual entry k
    const uint32_t e0 = ent[kk], code = okey16(e0 >> 16);
    ent[kk] = (code << 16) | (e0 & 0xFFFFu);  // v20a: raw -> code in place
    const uint32_t sh = (code & 1u) << 4, old = atomicAdd(&h[hword(code)], 1u << sh);
    if (mu2 ? old == 0u : ((old >> sh) & 0xFFFFu) == 0u) atomicOr(&bpw[2u * (code >> 5)], 1u << (code & 31u));
  }
}
// v26s (c) - (e), inlined: returns 2 at stop md 7 (after (c)), 1 when fewer than K entries (miss), else 0 with lst[0 .. M) written,
// *sv = v_r, *soff = M (written before its last barrier). Every thread calls it after the barrier ending (b).
__device__ __forceinline__ int c16_sr_select(uint32_t* ent, uint32_t* lst, const uint32_t* h, int ct, int cs, int tid, int mode, int md,
                                          int* sw1, int* sw2, int* sv, int* soff, int* dbg5) {
  const int lane = tid & 31, warp = tid >> 5;
  uint4* bp4 = reinterpret_cast<uint4*>(ent + (CAPE - SRW));
  const uint2* bp2 = reinterpret_cast<const uint2*>(ent + (CAPE - SRW));
  if (tid == 0) *sv = -1;
  const uint4 q4 = bp4[NT - 1 - tid];  // {bm[wb], P[wb], bm[wa], P[wa]}: words wa = 2,047 - 2 tid > wb = wa - 1 (thread 0 = top codes)
  const int pa = __popc(q4.z), pb = __popc(q4.x);
  int nd;  // distinct codes among the entries
  const int e1 = blk_exscan(pa + pb, lane, warp, sw1, nd);
  bp4[NT - 1 - tid] = make_uint4(q4.x, (uint32_t)(e1 + pa), q4.z, (uint32_t)e1);
  __syncthreads();
  if (md == 7) return 2;  // stop B: + the bitmap prefix scan
  const bool mu1 = (mode & 0x200000) != 0;  // MUTANT mu1 (checks only): a code's own bit counted in its rank (every rank + 1)
  for (int k = tid; k < ct; k += NT) {  // every entry writes its code's (code, count) at the code's rank (duplicates: the same word)
    const int kk = k < cs ? k : k + (CAPH - cs);
    const uint32_t code = ent[kk] >> 16;
    const uint2 bw = bp2[code >> 5];
    const uint32_t ab = mu1 ? (bw.x >> (code & 31u)) : ((bw.x >> (code & 31u)) >> 1);
    const int r = (int)bw.y + __popc(ab);
    if (r < KTOP) lst[r] = (code << 16) | ((h[hword(code)] >> ((code & 1u) << 4)) & 0xFFFFu);
  }
  __syncthreads();
  const int dm = min(nd, KTOP), i0 = 2 * tid;  // ranks >= K never reach the list (K distinct codes hold >= K keys)
  uint2* lst2 = reinterpret_cast<uint2*>(lst);
  uint2 lw = lst2[tid];
  const int ca = i0 < dm ? (int)(lw.x & 0xFFFFu) : 0, cb = i0 + 1 < dm ? (int)(lw.y & 0xFFFFu) : 0;
  int ntot;
  const int e2 = blk_exscan(ca + cb, lane, warp, sw2, ntot);
  const int cum0 = e2 + ca, cum1 = cum0 + cb;  // N(>= code) <= ct <= CAPE - SRW < 65,536
  if (i0 < dm) lw.x = (lw.x & 0xFFFF0000u) | (uint32_t)cum0;
  if (i0 + 1 < dm) lw.y = (lw.y & 0xFFFF0000u) | (uint32_t)cum1;
  lst2[tid] = lw;
  if (i0 < dm && e2 < KTOP && cum0 >= KTOP) { *sv = (int)(lw.x >> 16); *soff = i0 + 1; }
  else if (i0 + 1 < dm && cum0 < KTOP && cum1 >= KTOP) { *sv = (int)(lw.y >> 16); *soff = i0 + 2; }
  __syncthreads();
  const int miss = *sv < 0 ? 1 : 0;
  if (dbg5 && tid == 0) *dbg5 = ((miss ? 2 : 1) << 24) | min(nd, 0xFFFFFF);
  return miss;
}
// v18c: valid-key mask of chunk c for this thread (load_chunk's formula)
__device__ __forceinline__ uint32_t chunk_vm(int n, int c, int tid) {
  uint32_t vm = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int nv = min(max(n - (c * (NT * PER) + tid + j * NT) * 8, 0), 8);
    vm |= ((1u << nv) - 1u) << (j * 8);
  }
  return vm;
}
// v18c helper (cluster rank 1 of a lean row): processing indices [p0, nch) at the leader's L1, appended with this CTA's own counter into
// the leader's entries [CAPH, CAPE) (positions >= CAPH counted, not stored). Kept out of line (hot-code position, s89).
__device__ __noinline__ void c16_helper(const uint4* __restrict__ x8, int n, int nch, int c0, int p0, int tid, uint32_t* sm, int pre, int mode) {
  mode &= LEAN_MASK; pre = 0;  // LEAN (pre = mode bit 0x400 at the call site, masked)
  const int lane = tid & 31, hk = nch - p0;
  uint32_t* lsm = cg::this_cluster().map_shared_rank(sm, 0);  // the leader's dynamic SMEM (generic address)
  uint32_t* hct = sm + CWB + CAPE;  // own counter: this CTA's entry-byte region is unused here
  if (tid == 0) *hct = 0u;
  uint32_t sc[4];
  smp_load(reinterpret_cast<const uint16_t*>(x8), n, tid, sc);  // v19: the leader's sample
  const int npre = pre ? min(hk - 1, 3) : 0;
  uint4* pf = reinterpret_cast<uint4*>(sm);  // own SMEM, chunks q = 1..npre (each thread reads back only its own words)
  for (int q = 1; q <= npre; ++q) {
    uint4 t[PER];
    uint32_t tm;
    load_chunk(x8, n, lcp_chunk(p0 + q, c0), tid, t, tm);
#pragma unroll
    for (int j = 0; j < PER; ++j) pf[(q - 1) * (NT * PER) + tid + j * NT] = t[j];
  }
  uint4 v[PER], nv[PER];
  uint32_t vm, nvm = 0u;
  load_chunk(x8, n, lcp_chunk(p0, c0), tid, v, vm);
  cl_arrive_rlx();  // E1 (this side publishes nothing)
  const int L1 = smp_select(sc[0], sc[1], sc[2], sc[3], smp_J(n, mode), sm + CWB + CAPE + 8, tid);  // v19: the leader's L1 (same sample,
                                                                                                    // same select; its barriers order hct = 0)
  cl_wait_acq();    // E1: the leader has arrived (both CTAs started); its zeroed LW_CH is visible
  const uint32_t lb = (L1 & 0x8000) ? ((uint32_t)L1 & 0x7FFFu) : (~(uint32_t)L1 & 0xFFFFu);  // BF16 bits of code L1
  const uint32_t l2 = lb | (lb << 16);
  unsigned long long lentg, lechg;  // v21q: opaque generic addresses of the leader's [CAPH, CAPE) words and bytes
  asm volatile("mov.b64 %0, %1;" : "=l"(lentg) : "l"(reinterpret_cast<unsigned long long>(lsm + CWB + CAPH)));
  asm volatile("mov.b64 %0, %1;" : "=l"(lechg) : "l"(reinterpret_cast<unsigned long long>(reinterpret_cast<uint8_t*>(lsm + CWB + CAPE) + CAPH)));
  const uint32_t ib = (uint32_t)tid * 8u, hxs = (mode & 0x40000) ? 0x10000u : 0u;  // v21h: index base; MUTANT hx (checks only)
  if (hk > 1 && npre == 0) load_chunk(x8, n, lcp_chunk(p0 + 1, c0), tid, nv, nvm);
  for (int q = 0; q < hk; ++q) {
    if (q > 0) {
      if (q <= npre) {
#pragma unroll
        for (int j = 0; j < PER; ++j) v[j] = pf[(q - 1) * (NT * PER) + tid + j * NT];
        vm = chunk_vm(n, lcp_chunk(p0 + q, c0), tid);
      } else {
#pragma unroll
        for (int j = 0; j < PER; ++j) v[j] = nv[j];
        vm = nvm;
      }
      if (q + 1 < hk && q + 1 > npre) load_chunk(x8, n, lcp_chunk(p0 + q + 1, c0), tid, nv, nvm);
    }
    const uint32_t cm = lcp_mask(v, vm, l2);
    lcp_append_q(v, cm, (uint32_t)lcp_chunk(p0 + q, c0), lentg, lechg, hct, ib, lane, CAPH, hxs);  // v21q
  }
  __syncthreads();  // every append of this CTA is counted
  if (tid == 0) lsm[LWB + LW_CH] = *hct;
  cl_arrive_rel();  // E2: this CTA's entries and count before the release
  cl_wait_acq();    // pairs the phase (the leader arrives after its own stream)
}

// mode 0 full; 3 = mode 0 with a planted defect (every rank takes all its ties at t*); stops: 6 load, 5 + histogram, 7 + group pass and
// scan, 1 + v_r and list (local only; epoch unchanged), 2 + hop and compaction (epoch advances), 4 + combine (t*); 8 full with the
// walk emit forced; 9 = 8 without the emit's stores (output invalid; timing only)
// v29h: the kernel's static shared variables at namespace scope, so the kernel and c16_generic share one copy (no second allocation)
static __shared__ BSU::TempStorage ts;
static __shared__ int s_gv, s_exv, s_offv, s_v, s_dv, s_M, s_m[NRK], s_vs[NRK], s_tot[NRK], s_ts, s_need, s_quota, s_bme;
static __shared__ unsigned s_e;
static __shared__ int s_ep0;  // v25e: ep[row] read at kernel start
static __shared__ int s_cmode;  // v0.14 / v0.15 lean rows
static __shared__ int s_g1, s_ex1, s_v1;  // v0.17 pT: L1's group, keys above it, L1
static __shared__ int s_w1[NWP], s_w2[NWP];  // v26s: warp totals of the two rank-select scans
// v29h2: the lean copy's 7c long-row walk emit (lean overflow rows only) out of line; v26eL 7c verbatim with lng = true, md = 0
__device__ __noinline__ int2 c16_walk_long(const uint4* __restrict__ x8, int n, int nch, int tid, int tsr, int quota, int rank, int span,
                                           const int* __restrict__ ptrow, int* orow_s, int* orow_l) {
  uint4 v[PER];
  uint32_t vm;
  const bool sp2 = (span & (span - 1)) == 0;
  const int lsp = __ffs(span) - 1, msp = span - 1;
  auto slot_of = [&](int i) -> int {
    const int pos = i * NRK + rank;
    return sp2 ? ((__ldg(ptrow + (pos >> lsp)) << lsp) | (pos & msp)) : (__ldg(ptrow + pos / span) * span + pos % span);
  };
  const int totA = s_bme;
  int pab = 0, ptb = 0;
  for (int ck = 0; ck < nch; ++ck) {
    load_chunk(x8, n, ck, tid, v, vm);
    unsigned na = 0u, nt = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int c = 0; c < 8; ++c)
        if ((vm >> (j * 8 + c)) & 1u) {
          const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
          na += code > tsr;
          nt += code == tsr;
        }
    }
    unsigned pe, pall;
    BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);  // one chunk: <= 32,768 keys, no carry between the fields
    int pa = pab + (int)(pe & 0xFFFFu), ptie = ptb + (int)(pe >> 16);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int base = (ck * (NT * PER) + tid + j * NT) * 8;
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int c = 0; c < 8; ++c)
        if ((vm >> (j * 8 + c)) & 1u) {
          const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
          int pp = -1;
          if (code > tsr) pp = pa++;
          else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
          if (pp >= 0 && pp < KTOP) {  // v29h2: md = 0 under LEAN
            const int slot = slot_of(base + c);
            orow_s[pp] = slot;
            orow_l[pp] = slot / NRK;
          }
        }
    }
    pab += (int)(pall & 0xFFFFu);
    ptb += (int)(pall >> 16);
    __syncthreads();  // the scan's temp storage is reused
  }
  return make_int2(min(totA + min(quota, ptb), KTOP), pab != totA ? 4 : 0);
}

// v29g1: the 7b walk emit (short rows whose candidates passed CCAP) out of line; v26eL 7b verbatim with lng = false, md = 0
struct C16Keys { uint4 v[PER]; };
__device__ __noinline__ int2 c16_walk_short(const C16Keys kv, int n, int tid, int tsr, int quota, int rank, int span, const int* spt,
                                            int* orow_s, int* orow_l) {
  const uint4 (&v)[PER] = kv.v;
  const bool sp2 = (span & (span - 1)) == 0;
  const int lsp = __ffs(span) - 1, msp = span - 1;
  auto slot_of = [&](int i) -> int {
    const int pos = i * NRK + rank;
    return sp2 ? ((spt[pos >> lsp] << lsp) | (pos & msp)) : (spt[pos / span] * span + pos % span);
  };
  unsigned na = 0u, nt = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int base = (tid + j * NT) * 8;
    const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
    for (int c = 0; c < 8; ++c)
      if (base + c < n) {
        const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
        na += code > tsr;
        nt += code == tsr;
      }
  }
  unsigned pe, pall;
  BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);
  int pa = (int)(pe & 0xFFFFu), ptie = (int)(pe >> 16);
  const int totA = (int)(pall & 0xFFFFu), totT = (int)(pall >> 16);
  const int cnt = min(totA + min(quota, totT), KTOP);
  const int fail = (tsr >= 0 && totA != s_bme) ? 4 : 0;  // this rank's keys above t* must equal the combine's N_rank(> t*)
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int base = (tid + j * NT) * 8;
    const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int i = base + c;
      if (i < n) {
        const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
        int pp = -1;
        if (code > tsr) pp = pa++;
        else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
        if (pp >= 0 && pp < KTOP) {  // v29g1: md = 0 under LEAN
          const int slot = slot_of(i);
          orow_s[pp] = slot;
          orow_l[pp] = slot / NRK;
        }
      }
    }
  }
  return make_int2(cnt, fail);
}

// F3e: a copy of smp_select for c16_f3d only (mk_f3e.py)
__device__ __forceinline__ int smp_select_f3(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, int J, uint32_t* cnt, int tid) {
  __shared__ int s_sel3[2];
  const int lane = tid & 31;
  if (tid < 512) cnt[tid] = 0u;
  __syncthreads();
  atomicAdd(&cnt[s0 >> 8], 1u); atomicAdd(&cnt[s1 >> 8], 1u); atomicAdd(&cnt[s2 >> 8], 1u); atomicAdd(&cnt[s3 >> 8], 1u);
  __syncthreads();
  if (tid < 32) {  // lane owns bins 255 - 8 lane - k (k = 0..7): lane 0 = the top bins
    uint32_t b[8];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { b[k] = cnt[255 - 8 * lane - k]; s += (int)b[k]; }
    const int inc = wscan_inc(s, lane);
    int run = inc - s;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (run < J && run + (int)b[k] >= J) { s_sel3[0] = 255 - 8 * lane - k; s_sel3[1] = J - run; }
      run += (int)b[k];
    }
  }
  __syncthreads();
  const uint32_t hb = (uint32_t)s_sel3[0];
  if ((s0 >> 8) == hb) atomicAdd(&cnt[256 + (s0 & 255u)], 1u);
  if ((s1 >> 8) == hb) atomicAdd(&cnt[256 + (s1 & 255u)], 1u);
  if ((s2 >> 8) == hb) atomicAdd(&cnt[256 + (s2 & 255u)], 1u);
  if ((s3 >> 8) == hb) atomicAdd(&cnt[256 + (s3 & 255u)], 1u);
  __syncthreads();
  if (tid < 32) {
    const int J2 = s_sel3[1];
    uint32_t b[8];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { b[k] = cnt[256 + 255 - 8 * lane - k]; s += (int)b[k]; }
    const int inc = wscan_inc(s, lane);
    int run = inc - s;
    int lb = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (run < J2 && run + (int)b[k] >= J2) lb = 255 - 8 * lane - k;
      run += (int)b[k];
    }
    const unsigned bm = __ballot_sync(FULL, lb >= 0);
    if (lane == (bm ? __ffs(bm) - 1 : 0)) s_sel3[0] = (int)((hb << 8) | (uint32_t)(lb >= 0 ? lb : 0));
  }
  __syncthreads();
  return s_sel3[0];
}
#define F3MUL 2  // F3d (WATTNR301.17): the miss path's second bound = the reloaded sample's (F3MUL x J)-th largest code
// F3d: the second stream (rare): every chunk (c0 first; one buffer, as lcp_stream2); keys with Llo <= code < Lhi
// (mask at Llo minus mask at Lhi) appended as RAW entries at the shared counter (lcp_append_s; positions >= cap counted, not stored).
__device__ __forceinline__ void lcp_stream3(const uint4* __restrict__ x8, int n, int nch, int c0, int tid, int Llo, int Lhi, uint32_t* lw,
                                            uint32_t* ent, uint8_t* ech, int cap) {
  const int lane = tid & 31;
  const uint32_t ents = (uint32_t)__cvta_generic_to_shared(ent), echs = (uint32_t)__cvta_generic_to_shared(ech), ib = (uint32_t)tid * 8u;
  const uint32_t blo = (Llo & 0x8000) ? ((uint32_t)Llo & 0x7FFFu) : (~(uint32_t)Llo & 0xFFFFu);
  const uint32_t bhi = (Lhi & 0x8000) ? ((uint32_t)Lhi & 0x7FFFu) : (~(uint32_t)Lhi & 0xFFFFu);
  const uint32_t l2lo = blo | (blo << 16), l2hi = bhi | (bhi << 16);
  for (int p = 0; p < nch; ++p) {  // v5: one buffer (no prefetch; the rare path pays the load latency, c16_body keeps its registers)
    uint4 v[PER];
    uint32_t vm;
    load_chunk(x8, n, lcp_chunk(p, c0), tid, v, vm);
    const uint32_t cm = lcp_mask(v, vm, l2lo) & ~lcp_mask(v, vm, l2hi);
    lcp_append_s(v, cm, (uint32_t)lcp_chunk(p, c0), ents, echs, lw + LW_CT, ib, lane, cap, 0u);
  }
}
// F3d (see mk_f3d.py v5 (2)): every thread calls it (no split: entries [0, ct) are codes; the bitmap words hold their codes' bits; LW_CM = ct
// and LW_L1 = L1 written by tid 0 before a barrier; LEAN mode 0). 0: s_v / s_offv / lst set by the rank select on all ct2 entries,
// LW_CM = LW_CS = ct2, LW_L0 = LW_L1 = L2, LW_FL |= 64 (barrier before the return). 1: LW_CM / CS / L0 / L1 / FL untouched.
__device__ __forceinline__ int c16_f3d(const uint4* __restrict__ x8, int n, int nch, int tid, uint32_t* h) {
  extern __shared__ __align__(16) uint32_t sm[];
  const int c0 = n / CHK - 1;  // c16_body's c0 (lean rows)
  const int ct = (int)sm[LWB + LW_CM], L1 = (int)sm[LWB + LW_L1];
  const int mode = 0, md = 0;  // c16_body: mode &= LEAN_MASK (0)
  uint32_t* lst = sm + NBW;
  uint32_t* ent = sm + CWB;
  uint8_t* ech = reinterpret_cast<uint8_t*>(sm + CWB + CAPE);
  uint32_t s2c[4];
  smp_load(reinterpret_cast<const uint16_t*>(x8), n, tid, s2c);  // the same sample, reloaded (one 8-byte load a thread)
  const int L2 = smp_select_f3(s2c[0], s2c[1], s2c[2], s2c[3], min(SMP, F3MUL * smp_J(n, mode)), lst, tid);  // lst: rewritten below
  if (L2 >= L1) return 1;  // block-uniform: no key below L1 to add
  lcp_stream3(x8, n, nch, c0, tid, L2, L1, sm + LWB, ent, ech, CAPE - SRW);
  __syncthreads();
  const int ct2 = (int)sm[LWB + LW_CT];  // block-uniform after the barrier
  if (ct2 < KTOP || ct2 > CAPE - SRW) return 1;  // a second miss, or the new entries reach the bitmap words: the recompute
  uint32_t* bpw = ent + (CAPE - SRW);
  for (int k = ct + tid; k < ct2; k += NT) {  // c16_sr_entries (b) for the new entries only (no zero fill; no split: entry k at k)
    const uint32_t e0 = ent[k], code = okey16(e0 >> 16);
    ent[k] = (code << 16) | (e0 & 0xFFFFu);  // raw -> code in place
    const uint32_t sh = (code & 1u) << 4, old = atomicAdd(&h[hword(code)], 1u << sh);
    if (((old >> sh) & 0xFFFFu) == 0u) atomicOr(&bpw[2u * (code >> 5)], 1u << (code & 31u));
  }
  __syncthreads();
  if (c16_sr_select(ent, lst, h, ct2, ct2, tid, mode, md, s_w1, s_w2, &s_v, &s_offv, nullptr) != 0) return 1;  // 0 whenever ct2 >= K
  if (tid == 0) {
    sm[LWB + LW_CM] = (uint32_t)ct2; sm[LWB + LW_CS] = (uint32_t)ct2; sm[LWB + LW_L0] = (uint32_t)L2; sm[LWB + LW_L1] = (uint32_t)L2;
    sm[LWB + LW_FL] |= 64u;
  }
  __syncthreads();
  return 0;
}
// F3d (see mk_f3d.py v5 (1)): c16_body's rank-select miss branch calls this in place of lcp_recompute (the same arguments)
__device__ __noinline__ void c16_miss(const uint4* __restrict__ x8, int n, int nch, int tid, uint32_t* h) {
  if (cg::this_cluster().num_blocks() == 1 && c16_f3d(x8, n, nch, tid, h) == 0) return;  // LEAN: no split <=> ncl 1
  lcp_recompute(x8, n, nch, tid, h);
}
// v29h3: the lean copy's passes >= 1 (group pass, step 3, the miss test with its recompute) and step 4, out of line: v26eL lines
// verbatim with lean = true and md = 0 (LEAN), the rig stops and the stamp removed; returns tot (s_v, s_gv, s_offv, s_dv and lst as before)
__device__ __noinline__ int c16_lean_fallback(const uint4* __restrict__ x8, int n, int nch, int tid, int lane, int warp, uint32_t* h,
                                              uint32_t* lst, uint32_t* sm) {
  constexpr bool lean = true;
  if (sm[LWB + LW_FL] & 64u) {  // F3d (WATTNR301.17): c16_miss found v_r (s_v, s_offv, lst set): the rank-select row's exit (see mk_f3d.py (3))
    __syncthreads();  // every thread has read the flag
    if (tid == 0) { s_cmode = 0; s_gv = NG; s_dv = 0; sm[LWB + LW_FL] &= ~(1u | 2u | 16u); }
    __syncthreads();
    return n;
  }
  const uint4* h4 = reinterpret_cast<const uint4*>(h);
  const int G = NG - 1 - tid;
  const uint4* hq = h4 + G * 8;
  unsigned gsum, gdis;
  int ex, dex, tot;
  for (int pass = 1;; ++pass) {
  gsum = 0u; gdis = 0u;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint4 u = hq[(q + G) & 7];
    const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      gsum += (w4[k] & 0xFFFFu) + (w4[k] >> 16);
      gdis += ((w4[k] & 0xFFFFu) != 0u) + ((w4[k] >> 16) != 0u);
    }
  }
  if (!(lean && pass > 0 && s_cmode)) {  // v0.15: counted keys <= 32,768 + CAPE < 65,536 without the recompute: the packed scan holds
    unsigned pex, ptot;
    pex = blk_exscan_u((gsum << 16) | gdis, lane, warp, reinterpret_cast<unsigned*>(s_w1), ptot);  // SCN (was cub BSU)
    ex = (int)(pex >> 16); dex = (int)(pex & 0xFFFFu); tot = (int)(ptot >> 16);
  } else {  // v0.9 long-row form (after a clamp): two scans
    unsigned a1, t1, a2, t2;
    BSU(ts).ExclusiveSum(gsum, a1, t1);
    __syncthreads();
    BSU(ts).ExclusiveSum(gdis, a2, t2);
    ex = (int)a1; dex = (int)a2;
  }
  if (lean && pass > 0) tot = n;  // v0.14: later chunks counted only keys >= L0; counts are exact at codes >= v_r
  if (tot >= KTOP) {
    if (ex < KTOP && ex + (int)gsum >= KTOP) { s_gv = G; s_exv = ex; s_offv = dex; }
  } else if (gsum > 0u && ex + (int)gsum == tot) {
    s_gv = G; s_exv = ex; s_offv = dex;  // fewer than K keys: every key is in the top K; v_r = the lowest present code
  }
  __syncthreads();
  // 3. warp 0: v_r inside group s_gv, and the present codes >= v_r there (lane = logical word 31 - lane: lane 0 = top word)
  if (warp == 0 && s_gv >= 0) {
    const int g = s_gv, w = 31 - lane;
    const uint32_t ww = h[(g << 5) | ((((w >> 2) + g) & 7) << 2) | (w & 3)];
    const int hi = (int)(ww >> 16), lo = (int)(ww & 0xFFFFu);
    const int code_hi = 64 * g + 2 * w + 1, code_lo = code_hi - 1;
    int vv;
    if (tot >= KTOP) {
      const int inc = wscan_inc(hi + lo, lane);
      const int before = s_exv + inc - (hi + lo);
      vv = (before < KTOP && before + hi >= KTOP) ? code_hi : ((before + hi < KTOP && before + hi + lo >= KTOP) ? code_lo : -1);
      const unsigned bm = __ballot_sync(FULL, vv >= 0);
      vv = bm ? __shfl_sync(FULL, vv, __ffs(bm) - 1) : 0;
    } else {
      vv = __reduce_min_sync(FULL, lo > 0 ? code_lo : (hi > 0 ? code_hi : 0x7fffffff));
    }
    const unsigned dl = (hi > 0 && code_hi >= vv) + (lo > 0 && code_lo >= vv);
    const unsigned dsum = __reduce_add_sync(FULL, dl);
    if (lane == 0) { s_v = vv; s_dv = (int)dsum; }
    if (lean && pass == 0 && (code_hi == vv || code_lo == vv))  // v0.14: L0's counter (and its pair) to <= KTOP
      h[(g << 5) | ((((w >> 2) + g) & 7) << 2) | (w & 3)] = ((uint32_t)min(hi, KTOP) << 16) | (uint32_t)min(lo, KTOP);
  }
  __syncthreads();
  if (lean && pass == 1 && s_cmode == 0 && s_v < (int)sm[LWB + LW_L1]) {  // v19 miss (block-uniform): fewer than K keys >= L1 -> recompute
    __syncthreads();
    lcp_recompute(x8, n, nch, tid, h);
    if (tid == 0) { atomicAdd(&g_c16rare[4], 1u); s_cmode = 1; s_gv = -1; sm[LWB + LW_FL] |= 3u | 16u; }  // RARE path 4
    __syncthreads();
    continue;
  }
  break;
  }
  const int vr = s_v, gv = s_gv;
  // 4. list entries: each group >= gv written by its own thread, codes from the top (odd code of a word first), cumulative counts
  if (gv >= 0 && G >= gv && gdis > 0u) {
    int cum = ex, k = dex;
#pragma unroll
    for (int q = 7; q >= 0; --q) {
      const uint4 u = hq[(q + G) & 7];
      const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int kk = 3; kk >= 0; --kk) {
        const int code_hi = 64 * G + 2 * (4 * q + kk) + 1;
        const int chi = (int)(w4[kk] >> 16), clo = (int)(w4[kk] & 0xFFFFu);
        if (chi > 0 && code_hi >= vr) { cum += chi; lst[k++] = ((uint32_t)code_hi << 16) | (uint32_t)cum; }
        if (clo > 0 && code_hi - 1 >= vr) { cum += clo; lst[k++] = ((uint32_t)(code_hi - 1) << 16) | (uint32_t)cum; }
      }
    }
  }
  return tot;
}

// v29h5: the v26eL kernel body specialised for rows that are not lean (lean = lng = false, nch = 1), out of line

#ifndef C16X2_FENCE
#define C16X2_FENCE 1  // v4b default: compliant E-PAIR-WAR at row b's start (0 = UNSOUND rig form; 2 / 3 rig A/B forms)
#endif
#ifndef C16_RING
#define C16_RING 2  // v4: hop slot sets by epoch mod C16_RING (2 = parity as v0.2..v3; 4 = rig arm r4)
#endif
#if C16_RING != 2 && C16_RING != 4
#error C16_RING must be 2 or 4
#endif
#ifndef C16X2_MUT
#define C16X2_MUT 0
#endif
#define X2NB 256  // C16x2 v2: rank buckets
#define X2MW 16   // C16x2 v2: member-bitmap words a bucket (rows <= 512)

// FS2 (wattn WATTNR301.14): Form S2 short-row local select (see c16_short)
#define S2MAX 32     // slots (top-byte bins) a row; more -> the served path
#define S2_OCC 4096  // h words: occupancy marks [4096, 4352); counters [0, 4096)
#define S2_MAP 4352  // h words: bin -> slot (-1 empty) [4352, 4608)
#define S2_BIN 4608  // h words: slot -> bin [4608, 4864)
static __shared__ int s_S2;
__device__ __forceinline__ void c16_short(const uint16_t* __restrict__ x, int stride, const int* __restrict__ lens, int rank,
             const unsigned long long* __restrict__ peers, unsigned long long* rxbuf, int max_rows, int* ep,
             const int* __restrict__ pt, int pt_stride, int span, int* out_slots, int* out_local, int* out_len, int* dbg, int mode,
             unsigned long long* stm, const int row, const int slot, const int x2b) {
  extern __shared__ __align__(16) uint32_t sm[];
  uint32_t* h = sm;                              // NBW: swizzled histogram; after the hop, the 4 received lists at h[s * LSTR]
  uint32_t* lst = sm + NBW;                      // own list (CAP)
  int* spt = reinterpret_cast<int*>(lst + CAP);  // page-table slice (PTMAX)
  const int ncl = (int)cg::this_cluster().num_blocks();  // v18c: 2 under the c2 launch (rank 0 leader, rank 1 helper), else 1
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;  // C16x2: row (data) and slot (hop slot, ep, dbg) are arguments
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // LEAN (wattn WATTNR218.28): the package's init probe (stop 6: launch form only) exits at once; every other call keeps only the
  // LEAN_MASK mode bits and no stamps, so every rig-only path folds away at compile time.
  if ((mode & 15) == 6) { if (tid == 0 && (ncl == 1 || cg::this_cluster().block_rank() == 0)) out_len[row] = 0; return; }
  mode &= LEAN_MASK;
  stm = nullptr;
  const int md = mode & 15;
  const bool legacy = (mode & 0x20) != 0;
  const bool sact = ncl == 2 && !(mode & 0x200) && md != 5 && md != 6 && (md != 7 || ((mode >> 30) & 1)) && !((md == 14 || md == 15) && (mode & 0x80));  // v18c
  if (ncl > 1 && cg::this_cluster().block_rank() != 0) {  // v18c helper: lean rows in split modes only; everything else exits at once
    const int nh = __ldg(lens + row);
    if (sact && nh > LCP_MIN && nh >= KTOP) {
      const int nchh = (nh + CHK - 1) / CHK;
      c16_helper(reinterpret_cast<const uint4*>(x + (size_t)row * stride), nh, nchh, nh / CHK - 1, nchh - split_hk(nchh, mode), tid, sm,
                 (mode & 0x400) ? 1 : 0, mode);
    }
    return;
  }
  if (stm && tid == 0) stm[slot * 8 + 0] = (unsigned long long)clock64();
  const int epv0 = tid == 0 ? ld_g32_early(ep + slot) : 0;  // v25e: only this slot's tid 0 writes ep[slot], later in this row
  unsigned long long* s2 = stm ? stm + (size_t)(gridDim.x / ncl) * 8 + (size_t)slot * 40 : nullptr;  // v22s sub-stamps
  const int n = __ldg(lens + row);
  constexpr bool lng = false;  // v29h5: rows that are not lean have n <= LCP_MIN = CHK
  constexpr int nch = 1;
  constexpr bool lean = false;  // v29h5: this copy serves rows that are not lean only
  const int c0 = lean ? n / CHK - 1 : 0;  // v0.15: the last FULL chunk (lean rows); short rows 0
  const int K1 = lean ? min(KTOP, (KTOP * TMARG * CHK + n - 1) / n) : KTOP;  // v0.17 pT
  const bool act = sact && lean;  // v18c: this row runs split (block-uniform; the helper computes the same)
  const int hk = act ? split_hk(nch, mode) : 0;
  const int npg = min(min((n * NRK + span - 1) / span + 1, PTMAX), pt_stride);  // <= PTMAX <= NT: one entry a thread
  const int ptv = tid < npg ? __ldg(pt + (size_t)row * pt_stride + tid) : 0;  // in flight during the zero fill, load and histogram
  if (tid == 0) { s_gv = -1; s_exv = 0; s_offv = 0; s_v = 0; s_dv = 0; s_ts = -2; s_need = 0; s_quota = 0; s_bme = -1; s_cmode = 0; s_g1 = -1; s_ex1 = 0; s_v1 = -1; }
  if (tid == 32) { sm[LWB + LW_CT] = 0u; sm[LWB + LW_FL] = 0u; sm[LWB + LW_L0] = 0u; }  // v0.15 (read after barriers)
  uint4* h4 = reinterpret_cast<uint4*>(h);
  const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)row * stride);
  uint4 v[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i8 = c0 * (NT * PER) + tid + j * NT;  // v0.14: chunk c0 (0 for short rows)
    v[j] = (i8 * 8 < n) ? __ldg(x8 + i8) : make_uint4(0u, 0u, 0u, 0u);
  }
  h4[tid] = make_uint4(0u, 0u, 0u, 0u);  // FS2: counters [0, 4096)
  if (tid < 64) h4[NT + tid] = make_uint4(0u, 0u, 0u, 0u);  // FS2: marks [4096, 4352)
  uint32_t sc[4] = {0u, 0u, 0u, 0u};  // v19: sampled codes (lean rows)
  if (lean) smp_load(x + (size_t)row * stride, n, tid, sc);
  if (tid == 0) s_ep0 = epv0;  // v25e (read after many barriers)
  __syncthreads();
  if (md == 6) {  // stop after the zero fill and the row load (the loads are consumed, so they stay)
    uint32_t a = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) a ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
    if (a == 0x9e3779b9u) dbg[slot * 8 + 7] = (int)a;
    if (tid == 0) out_len[row] = 0;
    return;
  }
  // valid-key mask of this thread's 32 keys: bit j * 8 + c <-> key (tid + j * NT) * 8 + c
  uint32_t vm = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int nv = min(max(n - (c0 * (NT * PER) + tid + j * NT) * 8, 0), 8);  // v0.14: chunk c0
    vm |= ((1u << nv) - 1u) << (j * 8);
  }
  // FS2 (A): occupied top bytes of the row's codes
  {
    volatile uint32_t* occ = h + S2_OCC;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      if (!((vm >> (j * 8)) & 0xFFu)) continue;
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        const int b0 = j * 8 + 2 * hh;
        if ((vm >> b0) & 1u) occ[(k2 >> 8) & 0xFFu] = 1u;
        if ((vm >> (b0 + 1)) & 1u) occ[k2 >> 24] = 1u;
      }
    }
    __syncthreads();
    // FS2 (B): warp 0 gives each occupied bin a slot in descending bin order (lane l: bins 255 - 8 l down to 248 - 8 l)
    if (warp == 0) {
      int* smap = reinterpret_cast<int*>(h + S2_MAP);
      int* sbin = reinterpret_cast<int*>(h + S2_BIN);
      const int bhi = 255 - 8 * lane;
      uint32_t f = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) f |= (occ[bhi - i] != 0u ? 1u : 0u) << i;
      const int c = __popc(f);
      const int inc = wscan_inc(c, lane);
      int sl = inc - c;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int b = bhi - i;
        if ((f >> i) & 1u) { smap[b] = sl; sbin[sl] = b; ++sl; } else { smap[b] = -1; }
      }
      if (lane == 31) s_S2 = inc;
    }
    __syncthreads();
  }
  const bool fs2 = s_S2 <= S2MAX;  // block-uniform (read after the barrier)
  if (!fs2) {  // FS2 fallback: the served histogram needs the full zero fill
    for (int i = tid; i < NBW / 4; i += NT) h4[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
  }
  // 1. histogram (swizzled words, 16-bit counters; packed order keys)
  if (!lean && !fs2) {  // FS2: the fallback only  // v19: short rows only (lean rows count their entries after the stream); v0.14: the keys in v
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      if (!((vm >> (j * 8)) & 0xFFu)) continue;  // SKJ: no valid key in quad j
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        const int b0 = j * 8 + 2 * hh;
        if ((vm >> b0) & 1u) { const uint32_t code = k2 & 0xFFFFu; atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }
        if ((vm >> (b0 + 1)) & 1u) { const uint32_t code = k2 >> 16; atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }
      }
    }
  }
  __syncthreads();
  if (md == 5) {  // stop after the histogram
    if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 6] = (int)h[NBW - 1]; }
    return;
  }
  // 2. group pass: thread t <-> group G = NG - 1 - t (thread 0 = top codes); logical quad q at physical quad (q + G) & 7
  const int G = NG - 1 - tid;
  const uint4* hq = h4 + G * 8;
  unsigned gsum, gdis;
  int ex, dex, tot;
  bool srk = false;  // v26s: this lean row takes the rank select (block-uniform)
  if (fs2) {  // FS2 (C) - (E)
    uint32_t* c2 = h;
    const int* smap = reinterpret_cast<const int*>(h + S2_MAP);
    const int S = s_S2;
#pragma unroll
    for (int j = 0; j < PER; ++j) {  // (C) 16-bit counters of the S x 256 codes: word (slot << 7) | (code & 255) >> 1
      if (!((vm >> (j * 8)) & 0xFFu)) continue;
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        const int b0 = j * 8 + 2 * hh;
        if ((vm >> b0) & 1u) { const uint32_t code = k2 & 0xFFFFu;
          atomicAdd(&c2[((uint32_t)smap[code >> 8] << 7) | ((code & 0xFFu) >> 1)], 1u << ((code & 1u) << 4)); }
        if ((vm >> (b0 + 1)) & 1u) { const uint32_t code = k2 >> 16;
          atomicAdd(&c2[((uint32_t)smap[code >> 8] << 7) | ((code & 0xFFu) >> 1)], 1u << ((code & 1u) << 4)); }
      }
    }
    __syncthreads();
    // (D) thread t: slot q = t >> 5 (descending bins), words 127 - 4 kq .. 124 - 4 kq of it (descending codes), kq = t & 31
    const int q = tid >> 5, kq = tid & 31;
    uint4 u = make_uint4(0u, 0u, 0u, 0u);
    if (q < S) u = reinterpret_cast<const uint4*>(c2)[q * 32 + 31 - kq];
    const uint32_t w4[4] = {u.w, u.z, u.y, u.x};
    const int cb = (q < S ? reinterpret_cast<const int*>(h + S2_BIN)[q] : 0) << 8;
    unsigned g2s = 0u, g2d = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      g2s += (w4[i] & 0xFFFFu) + (w4[i] >> 16);
      g2d += ((w4[i] & 0xFFFFu) != 0u) + ((w4[i] >> 16) != 0u);
    }
    unsigned p2x, p2t;
    p2x = blk_exscan_u((g2s << 16) | g2d, lane, warp, reinterpret_cast<unsigned*>(s_w1), p2t);
    const int x2 = (int)(p2x >> 16), d2 = (int)(p2x & 0xFFFFu);
    tot = n;  // the served tot: the count of valid keys
    if (tot >= KTOP) {
      if (x2 < KTOP && x2 + (int)g2s >= KTOP) {
        int cum = x2, vv = -1, md2 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int code_hi = cb | (2 * (127 - 4 * kq - i) + 1);
          const int chi = (int)(w4[i] >> 16), clo = (int)(w4[i] & 0xFFFFu);
          if (vv < 0 && chi > 0) { ++md2; cum += chi; if (cum >= KTOP) vv = code_hi; }
          if (vv < 0 && clo > 0) { ++md2; cum += clo; if (cum >= KTOP) vv = code_hi - 1; }
        }
        s_v = vv; s_gv = 0; s_offv = d2 + md2; s_dv = 0;
      }
    } else if (g2s > 0u && x2 + (int)g2s == tot) {  // fewer than K keys: v_r = the lowest present code
      int vv = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int code_hi = cb | (2 * (127 - 4 * kq - i) + 1);
        if ((w4[i] >> 16) != 0u) vv = code_hi;
        if ((w4[i] & 0xFFFFu) != 0u) vv = code_hi - 1;
      }
      s_v = vv; s_gv = 0; s_offv = d2 + (int)g2d; s_dv = 0;
    }
    __syncthreads();
    const int vr2 = s_v;
    if (s_gv >= 0 && q < S && g2d > 0u) {  // (E) the list
      int cum = x2, k = d2;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int code_hi = cb | (2 * (127 - 4 * kq - i) + 1);
        const int chi = (int)(w4[i] >> 16), clo = (int)(w4[i] & 0xFFFFu);
        if (chi > 0 && code_hi >= vr2) { cum += chi; lst[k++] = ((uint32_t)code_hi << 16) | (uint32_t)cum; }
        if (clo > 0 && code_hi - 1 >= vr2) { cum += clo; lst[k++] = ((uint32_t)(code_hi - 1) << 16) | (uint32_t)cum; }
      }
    }
  }
  for (int pass = 0; !fs2; ++pass) {  // FS2: the served passes run only on the fallback  // v0.14: lean rows run steps 2-3 twice (pass 0 on c0: L0; pass 1 after the chunk passes: v_r)
  if (lean && pass == 0) {  // v19: sampled L1, stream (+ split), merge, ALL entries into the histogram; pass 1 next
    if (act) {  // v19 E1: both CTAs started (before any DSMEM access) and the zeroed helper count
      if (tid == 0) sm[LWB + LW_CH] = 0u;
      cl_arrive_rel();
    }
    const int L1 = smp_select(sc[0], sc[1], sc[2], sc[3], smp_J(n, mode), lst, tid), L0 = L1;  // v19: the own-list SMEM is free until step 4
    if (act) cl_wait_acq();
    uint32_t* ent = sm + CWB;
    uint8_t* ech = reinterpret_cast<uint8_t*>(sm + CWB + CAPE);
    lcp_stream(x8, n, act ? nch - hk : nch, c0, tid, v, vm, L1, sm + LWB, ent, ech, md == 15 ? ((mode & 0x40) ? 2 : 1) : 0,
               act ? CAPH : CAPE, (uint32_t)(mode & 0x10000));
    if (stm && tid == 0) stm[slot * 8 + 6] = (unsigned long long)clock64();
    if (act && !(mode & 0x800)) { cl_arrive_rlx(); cl_wait_acq(); }  // v18c E2: the helper's entries and count (its arrive is a release)
    __syncthreads();
    int ct = (int)sm[LWB + LW_CT];  // block-uniform after the barrier
    int cs = ct;  // v21m: entries [0, cs) then [CAPH, CAPH + ct - cs) (no merge copy; readers remap k >= cs by CAPH - cs)
    if (act) {  // v21m: counts only; LW_CT is not rewritten, so no barrier before or after
      const int ctL = ct, ctH = (int)sm[LWB + LW_CH];
      if (ctL <= CAPH && ctH <= CAPH) {
        ct = ctL + ctH;
        cs = ctL;
      } else {
        ct = CAPE + 1;  // a half passed its capacity: the overflow path (v0.9s recompute; exact)
      }
      if (mode & 0x800) { cl_arrive_rlx(); cl_wait_acq(); }  // MUTANT c2x (checks only; not run in c16t21): E2's wait after the count reads
      if (tid == 0 && stm) { dbg[slot * 8 + 3] = ctL; dbg[slot * 8 + 4] = ctH; dbg[slot * 8 + 5] = (int)((long long)clock64() - (long long)stm[slot * 8 + 6]); }
    }
    if ((md == 14 || md == 15) && !((mode >> 30) & 1)) {  // v0.15 timing stop after the stream (v24y: not under B30)
      if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 0] = L0; dbg[slot * 8 + 1] = ct; dbg[slot * 8 + 2] = (int)sm[LWB + LW_FL]; }
      return;
    }
    // v26s: the rank select needs the SRW words [CAPE - SRW, CAPE) free of entries: one half's entries end at CAPH + ctH (split) or ct
    srk = !(mode & 0x100000) && ct <= CAPE && (act ? (int)sm[LWB + LW_CH] <= CAPH - SRW : ct <= CAPE - SRW);
    if (ct > CAPE) {  // overflow: v0.9s's chunked histogram from scratch; pass 1 with two scans; walk emit
      lcp_recompute(x8, n, nch, tid, h);
      if (tid == 0) { s_cmode = 1; sm[LWB + LW_FL] |= 3u; }
    } else if (srk) {  // v26s (a) + (b)
      c16_sr_entries(ent, h, ct, cs, tid, mode);
    } else {  // entries of the chunks != c0 into the histogram (c0's keys are counted already)
      for (int k = tid; k < ct; k += NT)
        { const int kk = k < cs ? k : k + (CAPH - cs);  // v21m: virtual entry k
          const uint32_t e0 = ent[kk], code = okey16(e0 >> 16); ent[kk] = (code << 16) | (e0 & 0xFFFFu);  // v20a: raw -> code in place
          atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }  // v19: every chunk (c0 too)
    }
    if (tid == 0) {
      s_gv = -1;
      sm[LWB + LW_CM] = (uint32_t)ct;  // v21m: read after this pass's barrier
      sm[LWB + LW_CS] = (uint32_t)cs;
      sm[LWB + LW_L0] = (uint32_t)L0;
      sm[LWB + LW_L1] = (uint32_t)L1;  // v19: read by the miss test after pass 1
      if (stm) stm[slot * 8 + 7] = ((unsigned long long)(ct > CAPE ? 1 : 0) << 63) |  // v0.17 pT: bit 62 = the miss path, set there
                                  ((unsigned long long)(uint32_t)L1 << 32) | (unsigned long long)(uint32_t)ct;
    }
    __syncthreads();
    if (md == 14 && ((mode >> 30) & 1)) { if (tid == 0) out_len[row] = 0; return; }  // v24y stop A: + the entry histogram
    if (srk) {  // v26s (c) - (e): the rank select (block-uniform result)
      if (tid == 0) { s_gv = NG; s_dv = 0; }  // gv = NG (> every group): M = s_offv and step 4 skipped; ordered by the select's barriers
      // (c16x4 run 1 wrote these after the select's last barrier: other threads read s_gv = -1, sent M = 0 list words, and the
      // receivers hit the 20 s poll deadline -> trap)
      const int rs = c16_sr_select(ent, lst, h, ct, cs, tid, mode, md, s_w1, s_w2, &s_v, &s_offv, md == 1 ? dbg + slot * 8 + 5 : nullptr);
      if (rs == 2) { if (tid == 0) out_len[row] = 0; return; }  // v26s stop B
      if (rs == 1) {  // fewer than K entries (= v19's miss: v_r < L1): v19's recompute, then pass 1 with two scans (no second miss test)
        lcp_recompute(x8, n, nch, tid, h);
        if (tid == 0) { s_cmode = 1; s_gv = -1; sm[LWB + LW_FL] |= 3u | 16u; if (stm) stm[slot * 8 + 7] |= 1ull << 62; }
        __syncthreads();
        continue;
      }
      if (md == 1 && ((mode >> 30) & 1)) { if (tid == 0) out_len[row] = 0; return; }  // v26s stop C: + the rank select and the list
      tot = n;
      break;
    }
    continue;
  }
  gsum = 0u; gdis = 0u;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const uint4 u = hq[(q + G) & 7];
    const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      gsum += (w4[k] & 0xFFFFu) + (w4[k] >> 16);
      gdis += ((w4[k] & 0xFFFFu) != 0u) + ((w4[k] >> 16) != 0u);
    }
  }
  if (!(lean && pass > 0 && s_cmode)) {  // v0.15: counted keys <= 32,768 + CAPE < 65,536 without the recompute: the packed scan holds
    unsigned pex, ptot;
    BSU(ts).ExclusiveSum((gsum << 16) | gdis, pex, ptot);  // keys <= 32,768 and codes <= 32,768: no carry between the fields
    ex = (int)(pex >> 16); dex = (int)(pex & 0xFFFFu); tot = (int)(ptot >> 16);
  } else {  // v0.9 long-row form (after a clamp): two scans
    unsigned a1, t1, a2, t2;
    BSU(ts).ExclusiveSum(gsum, a1, t1);
    __syncthreads();
    BSU(ts).ExclusiveSum(gdis, a2, t2);
    ex = (int)a1; dex = (int)a2;
  }
  if (lean && pass > 0) tot = n;  // v0.14: later chunks counted only keys >= L0; counts are exact at codes >= v_r
  if (tot >= KTOP) {
    if (ex < KTOP && ex + (int)gsum >= KTOP) { s_gv = G; s_exv = ex; s_offv = dex; }
  } else if (gsum > 0u && ex + (int)gsum == tot) {
    s_gv = G; s_exv = ex; s_offv = dex;  // fewer than K keys: every key is in the top K; v_r = the lowest present code
  }
  __syncthreads();
  if (md == 7) {
    if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 0] = s_gv; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 3. warp 0: v_r inside group s_gv, and the present codes >= v_r there (lane = logical word 31 - lane: lane 0 = top word)
  if (warp == 0 && s_gv >= 0) {
    const int g = s_gv, w = 31 - lane;
    const uint32_t ww = h[(g << 5) | ((((w >> 2) + g) & 7) << 2) | (w & 3)];
    const int hi = (int)(ww >> 16), lo = (int)(ww & 0xFFFFu);
    const int code_hi = 64 * g + 2 * w + 1, code_lo = code_hi - 1;
    int vv;
    if (tot >= KTOP) {
      const int inc = wscan_inc(hi + lo, lane);
      const int before = s_exv + inc - (hi + lo);
      vv = (before < KTOP && before + hi >= KTOP) ? code_hi : ((before + hi < KTOP && before + hi + lo >= KTOP) ? code_lo : -1);
      const unsigned bm = __ballot_sync(FULL, vv >= 0);
      vv = bm ? __shfl_sync(FULL, vv, __ffs(bm) - 1) : 0;
    } else {
      vv = __reduce_min_sync(FULL, lo > 0 ? code_lo : (hi > 0 ? code_hi : 0x7fffffff));
    }
    const unsigned dl = (hi > 0 && code_hi >= vv) + (lo > 0 && code_lo >= vv);
    const unsigned dsum = __reduce_add_sync(FULL, dl);
    if (lane == 0) { s_v = vv; s_dv = (int)dsum; }
    if (lean && pass == 0 && (code_hi == vv || code_lo == vv))  // v0.14: L0's counter (and its pair) to <= KTOP
      h[(g << 5) | ((((w >> 2) + g) & 7) << 2) | (w & 3)] = ((uint32_t)min(hi, KTOP) << 16) | (uint32_t)min(lo, KTOP);
  }
  __syncthreads();
  if (pass == 0 && (md == 14 || md == 15) && (!lean || (mode & 0x80))) {  // v0.15 timing stops: short rows / 0x80 right after pass 0
    if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 0] = s_v; }
    return;
  }
  if (lean && pass == 1 && s_cmode == 0 && s_v < (int)sm[LWB + LW_L1]) {  // v19 miss (block-uniform): fewer than K keys >= L1 -> recompute
    __syncthreads();
    lcp_recompute(x8, n, nch, tid, h);
    if (tid == 0) { s_cmode = 1; s_gv = -1; sm[LWB + LW_FL] |= 3u | 16u; if (stm) stm[slot * 8 + 7] |= 1ull << 62; }
    __syncthreads();
    continue;
  }
  if (md == 1 && ((mode >> 30) & 1)) { if (tid == 0) out_len[row] = 0; return; }  // v24y stop C: + step 3 and the miss test
  break;
  }  // v0.14 pass loop
  const int vr = s_v, gv = s_gv;
  const int M = gv < 0 ? 0 : s_offv + s_dv;
  // 4. list entries: each group >= gv written by its own thread, codes from the top (odd code of a word first), cumulative counts
  if (!fs2 && gv >= 0 && G >= gv && gdis > 0u) {  // FS2: the fallback's list
    int cum = ex, k = dex;
#pragma unroll
    for (int q = 7; q >= 0; --q) {
      const uint4 u = hq[(q + G) & 7];
      const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int kk = 3; kk >= 0; --kk) {
        const int code_hi = 64 * G + 2 * (4 * q + kk) + 1;
        const int chi = (int)(w4[kk] >> 16), clo = (int)(w4[kk] & 0xFFFFu);
        if (chi > 0 && code_hi >= vr) { cum += chi; lst[k++] = ((uint32_t)code_hi << 16) | (uint32_t)cum; }
        if (clo > 0 && code_hi - 1 >= vr) { cum += clo; lst[k++] = ((uint32_t)(code_hi - 1) << 16) | (uint32_t)cum; }
      }
    }
  }
  if (tid == 0) { s_M = M; s_e = (md == 1 || md == 13) ? 0u : (unsigned)s_ep0 + 1u; }
  __syncthreads();
  if (stm && tid == 0) stm[slot * 8 + 1] = (unsigned long long)clock64();
  if (md == 1) {
    if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 5. hop (v0.2's protocol code): 2 + M Lamport words to every rank's slot [parity][row][rank]
  const unsigned e = s_e;
  const int p = (int)(e & (unsigned)(C16_RING - 1));  // v4: slot set (C16_RING 2 = epoch parity)
  const unsigned long long tag = (unsigned long long)e << 32;
  const int nw = 2 + M;
  if (md != 13) {
    const int d = tid & 3;  // thread -> (destination tid & 3, words tid >> 2, + 256 ...): the same words as v0.2, no division
    unsigned long long* dst0 = reinterpret_cast<unsigned long long*>(peers[d]) + ((size_t)(p * max_rows + slot) * NRK + rank) * SLOT64;
#if C16X2_FENCE == 2
    if (x2b) asm volatile("fence.acq_rel.sys;" ::: "memory");  // rig form 2 (x2fen: +12..+14 us a call)
#endif
    for (int w = tid >> 2; w < nw; w += NT / 4) {
      const uint32_t pay = w == 0 ? (((uint32_t)vr << 16) | (uint32_t)M) : (w == 1 ? (uint32_t)tot : lst[w - 2]);
#if C16X2_FENCE == 3
      if (x2b && w == 0) { st_release_sys64(dst0, tag | pay); continue; }  // rig form 3: row b's header word to each destination as a release
#endif
      st_relaxed_sys64(dst0 + w, tag | pay);
    }
  }
  // page-table slice (loaded at kernel start) to SMEM
  if (tid < npg) spt[tid] = ptv;
  if (md == 10) {  // stop after the sends (epoch advances; no polls: timing only)
    if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 5b. compaction (v0.4): keys with code >= v_r, walk order, code << 16 | index (index < 32,768), while the words are in flight
  uint32_t* cand = h + CBASE;
  int ctot = 0;
  if (lean) {
    ctot = (int)sm[LWB + LW_CM];  // v0.14: lean rows stored their candidates in the chunk passes (v21m: the merged count)
  } else {
    uint32_t cm = 0u;  // candidate mask (bit j * 8 + c), packed order keys
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      if (!((vm >> (j * 8)) & 0xFFu)) continue;  // SKJ: no valid key in quad j
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        cm |= (uint32_t)((int)(k2 & 0xFFFFu) >= vr) << (j * 8 + 2 * hh);
        cm |= (uint32_t)((int)(k2 >> 16) >= vr) << (j * 8 + 2 * hh + 1);
      }
    }
    cm &= vm;
    unsigned cex, ctc;
    cex = blk_exscan_u((unsigned)__popc(cm), lane, warp, reinterpret_cast<unsigned*>(s_w1), ctc);  // SCN (was cub BSU)
    {  // v0.6 store pass (code << 16 | index, index < 32,768)
      ctot = (int)ctc;
      if (ctot <= CCAP && cm) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int base = (tid + j * NT) * 8;
          if (!((cm >> (j * 8)) & 0xFFu)) continue;  // SKJ: no candidate in quad j
          const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
          for (int c = 0; c < 8; ++c)
            if ((cm >> (j * 8 + c)) & 1u) {
              const uint32_t code = okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
              cand[cex++] = (code << 16) | (uint32_t)(base + c);
            }
        }
      }
    }
  }
  if (stm && tid == 0) stm[slot * 8 + 2] = (unsigned long long)clock64();
  if (md == 11 || md == 13) {  // stop after the compaction (11: epoch advances, no polls; 13: no sends either, epoch unchanged)
    if (tid == 0) {
      out_len[row] = 0;
      if (md == 11) ep[slot] = (int)e;
      dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = (ctot << 16) | tot; dbg[slot * 8 + 3] = (int)cand[0];
    }
    return;
  }
  if (lean && !(sm[LWB + LW_FL] & 1u)) {  // v22e pre-walk (see header)
    const uint32_t* cw_ = sm + CWB;
    const uint8_t* cb_ = reinterpret_cast<const uint8_t*>(sm + CWB + CAPE);
    uint32_t* sb = h + CBASE;
    const int pct = (int)sm[LWB + LW_CM], pcs = (int)sm[LWB + LW_CS];
    const bool psp2 = (span & (span - 1)) == 0;
    const int plsp = __ffs(span) - 1, pmsp = span - 1, padd = (mode & 0x80000) ? NRK : 0;
    const int* pptr = pt + (size_t)row * pt_stride;
    for (int k0 = tid; k0 < pct; k0 += 4 * NT) {
      int ppos[4], pkk[4], ppv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kq = k0 + u * NT;
        pkk[u] = -1;
        ppos[u] = 0;
        if (kq < pct) {
          const int kx = kq < pcs ? kq : kq + (CAPH - pcs);
          const uint32_t cw = cw_[kx];
          if ((int)(cw >> 16) >= vr) { pkk[u] = kx; ppos[u] = ((int)cb_[kx] * CHK + (int)(cw & 0xFFFFu)) * NRK + rank + padd; }
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) ppv[u] = pkk[u] >= 0 ? (psp2 ? __ldg(pptr + (ppos[u] >> plsp)) : __ldg(pptr + ppos[u] / span)) : 0;
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (pkk[u] >= 0) sb[pkk[u]] = (uint32_t)(psp2 ? ((ppv[u] << plsp) | (ppos[u] & pmsp)) : (ppv[u] * span + ppos[u] % span));
    }
  }
  if (s2 && tid == 0) s2[5] = (unsigned long long)clock64();
  const unsigned long long* rx = rxbuf + (size_t)(p * max_rows + slot) * NRK * SLOT64;
  if (legacy) {  // v0.5's receive code
    if (tid < 2 * NRK) {
      const int sidx = tid >> 1;
      const unsigned long long hv = poll_tag(rx + sidx * SLOT64 + (tid & 1), e);
      if (tid & 1) s_tot[sidx] = (int)(uint32_t)hv;
      else { s_m[sidx] = (int)(hv & 0xFFFFu); s_vs[sidx] = (int)((hv >> 16) & 0xFFFFu); }
    }
    __syncthreads();
    if (md == 12) {  // stop after the header polls (legacy only)
      if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
      return;
    }
    const int mo1 = s_m[0], mo2 = mo1 + s_m[1], mo3 = mo2 + s_m[2], tm = mo3 + s_m[3];
    for (int i = tid; i < tm; i += NT) {
      const int sidx = (i >= mo1) + (i >= mo2) + (i >= mo3);
      const int k = i - (sidx == 0 ? 0 : (sidx == 1 ? mo1 : (sidx == 2 ? mo2 : mo3)));
      h[sidx * LSTR + k] = (uint32_t)poll_tag(rx + sidx * SLOT64 + 2 + k, e);
    }
  } else {  // v0.6: per-source threads; header + first entry in one round
    const int s = tid >> 8, u = tid & 255;
    const unsigned long long* rs = rx + s * SLOT64;
    unsigned long long hv = ld_relaxed_sys64(rs);
    unsigned long long tv = u == 1 ? ld_relaxed_sys64(rs + 1) : 0ull;
    unsigned long long e0 = ld_relaxed_sys64(rs + 2 + u);  // u < 256 <= CAP: inside the slot
    if ((unsigned)(hv >> 32) != e) hv = poll_tag(rs, e);
    const int ms = (int)(hv & 0xFFFFu);
    if (u == 0) { s_m[s] = ms; s_vs[s] = (int)((hv >> 16) & 0xFFFFu); }
    if (u == 1) { if ((unsigned)(tv >> 32) != e) tv = poll_tag(rs + 1, e); s_tot[s] = (int)(uint32_t)tv; }
    if (u < ms) {
      unsigned long long e1 = 0ull, e2 = 0ull, e3 = 0ull;
      if (u + 256 < ms) e1 = ld_relaxed_sys64(rs + 2 + u + 256);
      if (u + 512 < ms) e2 = ld_relaxed_sys64(rs + 2 + u + 512);
      if (u + 768 < ms) e3 = ld_relaxed_sys64(rs + 2 + u + 768);
      if ((unsigned)(e0 >> 32) != e) e0 = poll_tag(rs + 2 + u, e);
      h[s * LSTR + u] = (uint32_t)e0;
      if (u + 256 < ms) { if ((unsigned)(e1 >> 32) != e) e1 = poll_tag(rs + 2 + u + 256, e); h[s * LSTR + u + 256] = (uint32_t)e1; }
      if (u + 512 < ms) { if ((unsigned)(e2 >> 32) != e) e2 = poll_tag(rs + 2 + u + 512, e); h[s * LSTR + u + 512] = (uint32_t)e2; }
      if (u + 768 < ms) { if ((unsigned)(e3 >> 32) != e) e3 = poll_tag(rs + 2 + u + 768, e); h[s * LSTR + u + 768] = (uint32_t)e3; }
      for (int k = u + 1024; k < ms; k += 256) h[s * LSTR + k] = (uint32_t)poll_tag(rs + 2 + k, e);
    }
  }
  __syncthreads();
  if (stm && tid == 0) stm[slot * 8 + 3] = (unsigned long long)clock64();
  if (md == 2 || md == 12) {
    if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 6. t*, need, quota: every rank computes the same values from the same 4 lists
  int V = -1, Vlo = 0x7fffffff, top = -1, tall = 0;
#pragma unroll
  for (int r = 0; r < NRK; ++r) {
    tall += s_tot[r];
    if (s_tot[r] >= KTOP) V = max(V, s_vs[r]);
    if (s_m[r] > 0) { Vlo = min(Vlo, s_vs[r]); top = max(top, (int)(h[r * LSTR] >> 16)); }
  }
  if (V < 0) V = Vlo;
  if (tall <= KTOP) {
    if (tid == 0) { s_ts = -1; s_quota = 0; }
  } else {
    const int R = top - V + 1;           // >= 1: the list that sets V holds a code >= V
    const int sstep = (R + 255) >> 8;    // round-1 probe spacing; 256 probes cover [V, V + 256 sstep) > top
    const int q = tid & 3, pi = tid >> 2;
    const uint32_t* L = h + q * LSTR;
    const int mq = s_m[q];
    int a, b;
    cnt_at(L, mq, V + pi * sstep, a, b);
    int F = a;
    F += __shfl_xor_sync(FULL, F, 1);
    F += __shfl_xor_sync(FULL, F, 2);
    const int nge = __syncthreads_count(q == 0 && F >= KTOP);  // N(>= probe) falls with the probe: nge - 1 = the bracket index
    if (s2 && tid == 0) s2[0] = (unsigned long long)clock64();
    const int c = V + (nge - 1) * sstep + pi;                   // round 2: every code of the bracket
    int a2 = 0, b2 = 0;
    if (pi < sstep) cnt_at(L, mq, c, a2, b2);
    int F2 = a2, G2 = b2;
    F2 += __shfl_xor_sync(FULL, F2, 1);
    F2 += __shfl_xor_sync(FULL, F2, 2);
    G2 += __shfl_xor_sync(FULL, G2, 1);
    G2 += __shfl_xor_sync(FULL, G2, 2);
    const int t = a2 - b2, gb = lane & ~3;
    const int t0 = __shfl_sync(FULL, t, gb), t1 = __shfl_sync(FULL, t, gb + 1), t2 = __shfl_sync(FULL, t, gb + 2),
              t3 = __shfl_sync(FULL, t, gb + 3);
    const int bme = __shfl_sync(FULL, b2, gb + rank);
    if (q == 0 && pi < sstep && nge > 0 && G2 < KTOP && F2 >= KTOP) {  // exactly one code satisfies this
      const int need = KTOP - G2;
      const int cme = rank == 0 ? t0 : (rank == 1 ? t1 : (rank == 2 ? t2 : t3));
      const int bef = (rank > 0 ? t0 : 0) + (rank > 1 ? t1 : 0) + (rank > 2 ? t2 : 0);
      s_ts = c; s_need = need; s_quota = md == 3 ? cme : max(0, min(need - bef, cme)); s_bme = bme;
    }
  }
  __syncthreads();
  if (stm && tid == 0) stm[slot * 8 + 4] = (unsigned long long)clock64();
  if (md == 4) {  // stop after t* (combine), before the emit
    if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 3] = V; dbg[slot * 8 + 4] = s_ts; }
    return;
  }
  const int tsr = s_ts, quota = s_quota;
  int fail = tsr == -2 ? 3 : 0;  // no t* found: impossible by construction; row left empty
  int cnt = 0;
  int* orow_s = out_slots + (size_t)row * KTOP;
  int* orow_l = out_local + (size_t)row * KTOP;
  const bool walk = (lean ? (sm[LWB + LW_FL] & 1u) != 0u : ctot > CCAP) || md == 8 || md == 9;  // block-uniform (v0.14: lean overflow)
  const bool sp2 = (span & (span - 1)) == 0;          // block-uniform (v0.7)
  const int lsp = __ffs(span) - 1, msp = span - 1;
  const int* ptrow = pt + (size_t)row * pt_stride;
  // v0.9: slot of local key i; long rows read the page table from global (their pages pass the PTMAX staged in SMEM)
  auto slot_of = [&](int i) -> int {
    const int pos = i * NRK + rank;
    if (!lng) return sp2 ? ((spt[pos >> lsp] << lsp) | (pos & msp)) : (spt[pos / span] * span + pos % span);
    return sp2 ? ((__ldg(ptrow + (pos >> lsp)) << lsp) | (pos & msp)) : (__ldg(ptrow + pos / span) * span + pos % span);
  };
  if (!fail && !walk && lean) {
    // 7d. v0.15 lean emit: thread t <-> entries t, t + NT, ... (<= CAPE); one packed block scan in thread order; ties in that order
    const uint32_t* ce_ = sm + CWB;
    const uint8_t* ch_ = reinterpret_cast<const uint8_t*>(sm + CWB + CAPE);
    const int ct = (int)sm[LWB + LW_CM], cs = (int)sm[LWB + LW_CS];  // v21m
    unsigned na = 0u, nt = 0u;
    for (int k = tid; k < ct; k += NT) {
      const int code = (int)(ce_[k < cs ? k : k + (CAPH - cs)] >> 16);  // v21m: virtual entry k
      na += code > tsr;
      nt += code == tsr;
    }
    if (s2 && tid == 0) s2[1] = (unsigned long long)clock64();
    unsigned pe, pall;
    if (mode & 0x10000000) {  // v26e off bit: v26s's cub scan
      BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);  // <= CAPE = 17,920 entries: no carry between the fields
    } else {  // v26e: shuffle scan, one barrier (packed sum <= 17,920 x 65,537 < 2^31; s_w1's last reader passed many barriers ago)
      int pall_i;
      pe = (unsigned)blk_exscan((int)((nt << 16) | na), lane, warp, s_w1, pall_i);
      pall = (unsigned)pall_i;
    }
    if (s2 && tid == 0) s2[2] = (unsigned long long)clock64();
    int pa = (int)(pe & 0xFFFFu), ptie = (int)(pe >> 16);
    const int totA = (int)(pall & 0xFFFFu), totT = (int)(pall >> 16);
    cnt = min(totA + min(quota, totT), KTOP);
    if (tsr >= 0 && totA != s_bme) fail = 4;
    for (int k = tid; k < ct; k += NT) {
      const int kk = k < cs ? k : k + (CAPH - cs);  // v21m: virtual entry k
      const uint32_t ce = ce_[kk];
      const int code = (int)(ce >> 16), i = (int)ch_[kk] * CHK + (int)(ce & 0xFFFFu);
      int pp = -1;
      if (code > tsr) pp = pa++;
      else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
      if (pp >= 0 && pp < KTOP) {
        const int slot = code >= vr ? (int)h[CBASE + kk] : slot_of(i);  // v22e: the pre-walk's slot
        orow_s[pp] = slot;
        orow_l[pp] = slot / NRK;
      }
    }
    if (s2 && tid == 0) s2[3] = (unsigned long long)clock64();
  } else if (!fail && !walk) {
    // 7a. emit over the compacted set: contiguous chunks (ties taken in walk order), one packed block scan, stores
    const int chn = (ctot + NT - 1) / NT, k0 = min(tid * chn, ctot), k1 = min(k0 + chn, ctot);
    unsigned na = 0u, nt = 0u;
    for (int k = k0; k < k1; ++k) {
      const int code = lng ? (int)cand[2 * k] : (int)(cand[k] >> 16);
      na += code > tsr;
      nt += code == tsr;
    }
    unsigned pe, pall;
    pe = blk_exscan_u((nt << 16) | na, lane, warp, reinterpret_cast<unsigned*>(s_w1), pall);  // SCN (was cub BSU)
    int pa = (int)(pe & 0xFFFFu), ptie = (int)(pe >> 16);
    const int totA = (int)(pall & 0xFFFFu), totT = (int)(pall >> 16);
    cnt = min(totA + min(quota, totT), KTOP);
    if (tsr >= 0 && totA != s_bme) fail = 4;
    for (int k = k0; k < k1; ++k) {
      const uint32_t ce = lng ? cand[2 * k] : cand[k];
      const int code = lng ? (int)ce : (int)(ce >> 16), i = lng ? (int)cand[2 * k + 1] : (int)(ce & 0xFFFFu);
      int pp = -1;
      if (code > tsr) pp = pa++;
      else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
      if (pp >= 0 && pp < KTOP) {
        const int slot = slot_of(i);
        orow_s[pp] = slot;
        orow_l[pp] = slot / NRK;
      }
    }
  } else if (!fail && !lng) {
    // 7b. v29g1: out of line (c16_walk_short, noinline): the v26eL short-row walk emit
    C16Keys kv;
#pragma unroll
    for (int j = 0; j < PER; ++j) kv.v[j] = v[j];
    if (tid == 0) atomicAdd(&g_c16rare[5], 1u);  // RARE path 5
    const int2 cf = c16_walk_short(kv, n, tid, tsr, quota, rank, span, spt, orow_s, orow_l);
    cnt = cf.x;
    fail = cf.y;
  } else if (!fail) {
    // 7c. v0.9 long-row walk emit: chunk by chunk (re-read from L2); keys above t* at running offsets; ties after the combine's
    //     N_rank(> t*) (s_bme) at the running tie index, up to the quota; the walk's own count above t* must equal s_bme (fail 4)
    const int totA = s_bme;
    int pab = 0, ptb = 0;
    for (int ck = 0; ck < nch; ++ck) {
      load_chunk(x8, n, ck, tid, v, vm);
      unsigned na = 0u, nt = 0u;
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int c = 0; c < 8; ++c)
          if ((vm >> (j * 8 + c)) & 1u) {
            const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
            na += code > tsr;
            nt += code == tsr;
          }
      }
      unsigned pe, pall;
      BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);  // one chunk: <= 32,768 keys, no carry between the fields
      int pa = pab + (int)(pe & 0xFFFFu), ptie = ptb + (int)(pe >> 16);
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        const int base = (ck * (NT * PER) + tid + j * NT) * 8;
        const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
        for (int c = 0; c < 8; ++c)
          if ((vm >> (j * 8 + c)) & 1u) {
            const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
            int pp = -1;
            if (code > tsr) pp = pa++;
            else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
            if (md != 9 && pp >= 0 && pp < KTOP) {
              const int slot = slot_of(base + c);
              orow_s[pp] = slot;
              orow_l[pp] = slot / NRK;
            }
          }
      }
      pab += (int)(pall & 0xFFFFu);
      ptb += (int)(pall >> 16);
      __syncthreads();  // the scan's temp storage is reused
    }
    cnt = min(totA + min(quota, ptb), KTOP);
    if (pab != totA) fail = 4;
  }
  for (int i = cnt + tid; i < KTOP; i += NT) { orow_l[i] = -1; orow_s[i] = -1; }  // v0.8s: out_slots -1 after cnt too
  if (s2 && tid == 0) s2[4] = (unsigned long long)clock64();
  if (s2 && lane == 0) s2[8 + warp] = (unsigned long long)clock64();
  if (tid == 0) {
    out_len[row] = cnt;
    ep[slot] = (int)e;
    dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = (ctot << 16) | tot; dbg[slot * 8 + 3] = V;
    dbg[slot * 8 + 4] = tsr; dbg[slot * 8 + 5] = s_need; dbg[slot * 8 + 6] = quota; dbg[slot * 8 + 7] = fail;
    if (stm) stm[slot * 8 + 5] = (unsigned long long)clock64();
  }
}

// C16x2 (WATTNR303.1): the v30h8 kernel body as a device function of (data row, slot); one inline copy (called once, in a loop)
__device__ __forceinline__ void c16_body(const uint16_t* __restrict__ x, int stride, const int* __restrict__ lens, int rank,
             const unsigned long long* __restrict__ peers, unsigned long long* rxbuf, int max_rows, int* ep,
             const int* __restrict__ pt, int pt_stride, int span, int* out_slots, int* out_local, int* out_len, int* dbg, int mode,
             unsigned long long* stm, const int row, const int slot, const int x2b) {
  extern __shared__ __align__(16) uint32_t sm[];
  uint32_t* h = sm;                              // NBW: swizzled histogram; after the hop, the 4 received lists at h[s * LSTR]
  uint32_t* lst = sm + NBW;                      // own list (CAP)
  int* spt = reinterpret_cast<int*>(lst + CAP);  // page-table slice (PTMAX)
  const int ncl = (int)cg::this_cluster().num_blocks();  // v18c: 2 under the c2 launch (rank 0 leader, rank 1 helper), else 1
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;  // C16x2: row (data) and slot (hop slot, ep, dbg) are arguments
  asm volatile("griddepcontrol.wait;" ::: "memory");
  // LEAN (wattn WATTNR218.28): the package's init probe (stop 6: launch form only) exits at once; every other call keeps only the
  // LEAN_MASK mode bits and no stamps, so every rig-only path folds away at compile time.
  if ((mode & 15) == 6) { if (tid == 0 && (ncl == 1 || cg::this_cluster().block_rank() == 0)) out_len[row] = 0; return; }
  mode &= LEAN_MASK;
  stm = nullptr;
  const int md = mode & 15;
  const bool legacy = (mode & 0x20) != 0;
  const bool sact = ncl == 2 && !(mode & 0x200) && md != 5 && md != 6 && (md != 7 || ((mode >> 30) & 1)) && !((md == 14 || md == 15) && (mode & 0x80));  // v18c
  if (ncl > 1 && cg::this_cluster().block_rank() != 0) {  // v18c helper: lean rows in split modes only; everything else exits at once
    const int nh = __ldg(lens + row);
    if (sact && nh > LCP_MIN && nh >= KTOP) {
      const int nchh = (nh + CHK - 1) / CHK;
      c16_helper(reinterpret_cast<const uint4*>(x + (size_t)row * stride), nh, nchh, nh / CHK - 1, nchh - split_hk(nchh, mode), tid, sm,
                 (mode & 0x400) ? 1 : 0, mode);
    }
    return;
  }
  if (stm && tid == 0) stm[slot * 8 + 0] = (unsigned long long)clock64();
  const int epv0 = tid == 0 ? ld_g32_early(ep + slot) : 0;  // v25e: only this slot's tid 0 writes ep[slot], later in this row
  unsigned long long* s2 = stm ? stm + (size_t)(gridDim.x / ncl) * 8 + (size_t)slot * 40 : nullptr;  // v22s sub-stamps
  const int n = __ldg(lens + row);
  if (n > LCP_MIN && n >= KTOP) {  // v30h8: lean rows run the then-branch (first in source order); rows that are not lean run c16_short in the else-branch at the end
  constexpr bool lng = true;   // v29h: lean rows have n > LCP_MIN = CHK
  const int nch = (n + CHK - 1) / CHK;
  constexpr bool lean = true;  // v29h: this copy serves lean rows only
  const int c0 = lean ? n / CHK - 1 : 0;  // v0.15: the last FULL chunk (lean rows); short rows 0
  const int K1 = lean ? min(KTOP, (KTOP * TMARG * CHK + n - 1) / n) : KTOP;  // v0.17 pT
  const bool act = sact && lean;  // v18c: this row runs split (block-uniform; the helper computes the same)
  const int hk = act ? split_hk(nch, mode) : 0;
  const int npg = min(min((n * NRK + span - 1) / span + 1, PTMAX), pt_stride);  // <= PTMAX <= NT: one entry a thread
  const int ptv = tid < npg ? __ldg(pt + (size_t)row * pt_stride + tid) : 0;  // in flight during the zero fill, load and histogram
  if (tid == 0) { s_gv = -1; s_exv = 0; s_offv = 0; s_v = 0; s_dv = 0; s_ts = -2; s_need = 0; s_quota = 0; s_bme = -1; s_cmode = 0; s_g1 = -1; s_ex1 = 0; s_v1 = -1; }
  if (tid == 32) { sm[LWB + LW_CT] = 0u; sm[LWB + LW_FL] = 0u; sm[LWB + LW_L0] = 0u; }  // v0.15 (read after barriers)
  uint4* h4 = reinterpret_cast<uint4*>(h);
  for (int i = tid; i < NBW / 4; i += NT) h4[i] = make_uint4(0u, 0u, 0u, 0u);
  const uint4* x8 = reinterpret_cast<const uint4*>(x + (size_t)row * stride);
  uint4 v[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int i8 = c0 * (NT * PER) + tid + j * NT;  // v0.14: chunk c0 (0 for short rows)
    v[j] = (i8 * 8 < n) ? __ldg(x8 + i8) : make_uint4(0u, 0u, 0u, 0u);
  }
  uint32_t sc[4] = {0u, 0u, 0u, 0u};  // v19: sampled codes (lean rows)
  if (lean) smp_load(x + (size_t)row * stride, n, tid, sc);
  if (tid == 0) s_ep0 = epv0;  // v25e (read after many barriers)
  __syncthreads();
  if (md == 6) {  // stop after the zero fill and the row load (the loads are consumed, so they stay)
    uint32_t a = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) a ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
    if (a == 0x9e3779b9u) dbg[slot * 8 + 7] = (int)a;
    if (tid == 0) out_len[row] = 0;
    return;
  }
  // valid-key mask of this thread's 32 keys: bit j * 8 + c <-> key (tid + j * NT) * 8 + c
  uint32_t vm = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const int nv = min(max(n - (c0 * (NT * PER) + tid + j * NT) * 8, 0), 8);  // v0.14: chunk c0
    vm |= ((1u << nv) - 1u) << (j * 8);
  }
  // 1. histogram (swizzled words, 16-bit counters; packed order keys)
  if (!lean) {  // v19: short rows only (lean rows count their entries after the stream); v0.14: the keys in v
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        const int b0 = j * 8 + 2 * hh;
        if ((vm >> b0) & 1u) { const uint32_t code = k2 & 0xFFFFu; atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }
        if ((vm >> (b0 + 1)) & 1u) { const uint32_t code = k2 >> 16; atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }
      }
    }
  }
  __syncthreads();
  if (md == 5) {  // stop after the histogram
    if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 6] = (int)h[NBW - 1]; }
    return;
  }
  // 2. group pass: thread t <-> group G = NG - 1 - t (thread 0 = top codes); logical quad q at physical quad (q + G) & 7
  const int G = NG - 1 - tid;
  const uint4* hq = h4 + G * 8;
  unsigned gsum, gdis;
  int ex, dex, tot;
  bool srk = false;  // v26s: this lean row takes the rank select (block-uniform)
  bool fb = true;  // v29h3: pass 0 inline (stream, rank select); the fallback passes and step 4 run out of line (c16_lean_fallback)
  do {
    if (act) {  // v19 E1: both CTAs started (before any DSMEM access) and the zeroed helper count
      if (tid == 0) sm[LWB + LW_CH] = 0u;
      cl_arrive_rel();
    }
    const int L1 = smp_select(sc[0], sc[1], sc[2], sc[3], smp_J(n, mode), lst, tid), L0 = L1;  // v19: the own-list SMEM is free until step 4
    if (act) cl_wait_acq();
    uint32_t* ent = sm + CWB;
    uint8_t* ech = reinterpret_cast<uint8_t*>(sm + CWB + CAPE);
    lcp_stream(x8, n, act ? nch - hk : nch, c0, tid, v, vm, L1, sm + LWB, ent, ech, md == 15 ? ((mode & 0x40) ? 2 : 1) : 0,
               act ? CAPH : CAPE, (uint32_t)(mode & 0x10000));
    if (stm && tid == 0) stm[slot * 8 + 6] = (unsigned long long)clock64();
    if (act && !(mode & 0x800)) { cl_arrive_rlx(); cl_wait_acq(); }  // v18c E2: the helper's entries and count (its arrive is a release)
    __syncthreads();
    int ct = (int)sm[LWB + LW_CT];  // block-uniform after the barrier
    int cs = ct;  // v21m: entries [0, cs) then [CAPH, CAPH + ct - cs) (no merge copy; readers remap k >= cs by CAPH - cs)
    if (act) {  // v21m: counts only; LW_CT is not rewritten, so no barrier before or after
      const int ctL = ct, ctH = (int)sm[LWB + LW_CH];
      if (ctL <= CAPH && ctH <= CAPH) {
        ct = ctL + ctH;
        cs = ctL;
      } else {
        ct = CAPE + 1;  // a half passed its capacity: the overflow path (v0.9s recompute; exact)
      }
      if (mode & 0x800) { cl_arrive_rlx(); cl_wait_acq(); }  // MUTANT c2x (checks only; not run in c16t21): E2's wait after the count reads
      if (tid == 0 && stm) { dbg[slot * 8 + 3] = ctL; dbg[slot * 8 + 4] = ctH; dbg[slot * 8 + 5] = (int)((long long)clock64() - (long long)stm[slot * 8 + 6]); }
    }
    if ((md == 14 || md == 15) && !((mode >> 30) & 1)) {  // v0.15 timing stop after the stream (v24y: not under B30)
      if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 0] = L0; dbg[slot * 8 + 1] = ct; dbg[slot * 8 + 2] = (int)sm[LWB + LW_FL]; }
      return;
    }
    // v26s: the rank select needs the SRW words [CAPE - SRW, CAPE) free of entries: one half's entries end at CAPH + ctH (split) or ct
    srk = !(mode & 0x100000) && ct <= CAPE && (act ? (int)sm[LWB + LW_CH] <= CAPH - SRW : ct <= CAPE - SRW);
    if (ct > CAPE) {  // overflow: v0.9s's chunked histogram from scratch; pass 1 with two scans; walk emit
      lcp_recompute(x8, n, nch, tid, h);
      if (tid == 0) { atomicAdd(&g_c16rare[2], 1u); s_cmode = 1; sm[LWB + LW_FL] |= 3u; }  // RARE path 2
    } else if (srk) {  // v26s (a) + (b)
      c16_sr_entries(ent, h, ct, cs, tid, mode);
    } else {  // entries of the chunks != c0 into the histogram (c0's keys are counted already)
      if (tid == 0) atomicAdd(&g_c16rare[3], 1u);  // RARE path 3
      for (int k = tid; k < ct; k += NT)
        { const int kk = k < cs ? k : k + (CAPH - cs);  // v21m: virtual entry k
          const uint32_t e0 = ent[kk], code = okey16(e0 >> 16); ent[kk] = (code << 16) | (e0 & 0xFFFFu);  // v20a: raw -> code in place
          atomicAdd(&h[hword(code)], 1u << ((code & 1u) << 4)); }  // v19: every chunk (c0 too)
    }
    if (tid == 0) {
      s_gv = -1;
      sm[LWB + LW_CM] = (uint32_t)ct;  // v21m: read after this pass's barrier
      sm[LWB + LW_CS] = (uint32_t)cs;
      sm[LWB + LW_L0] = (uint32_t)L0;
      sm[LWB + LW_L1] = (uint32_t)L1;  // v19: read by the miss test after pass 1
      if (stm) stm[slot * 8 + 7] = ((unsigned long long)(ct > CAPE ? 1 : 0) << 63) |  // v0.17 pT: bit 62 = the miss path, set there
                                  ((unsigned long long)(uint32_t)L1 << 32) | (unsigned long long)(uint32_t)ct;
    }
    __syncthreads();
    if (md == 14 && ((mode >> 30) & 1)) { if (tid == 0) out_len[row] = 0; return; }  // v24y stop A: + the entry histogram
    if (srk) {  // v26s (c) - (e): the rank select (block-uniform result)
      if (tid == 0) { s_gv = NG; s_dv = 0; }  // gv = NG (> every group): M = s_offv and step 4 skipped; ordered by the select's barriers
      // (c16x4 run 1 wrote these after the select's last barrier: other threads read s_gv = -1, sent M = 0 list words, and the
      // receivers hit the 20 s poll deadline -> trap)
      const int rs = c16_sr_select(ent, lst, h, ct, cs, tid, mode, md, s_w1, s_w2, &s_v, &s_offv, md == 1 ? dbg + slot * 8 + 5 : nullptr);
      if (rs == 2) { if (tid == 0) out_len[row] = 0; return; }  // v26s stop B
      if (rs == 1) {  // fewer than K entries (= v19's miss: v_r < L1): v19's recompute, then pass 1 with two scans (no second miss test)
        c16_miss(x8, n, nch, tid, h);  // F3d (WATTNR301.17): F3d, else the recompute as v4b
        if (tid == 0) { atomicAdd(&g_c16rare[(sm[LWB + LW_FL] & 64u) ? 0 : 1], 1u);  /* RARE paths 0 / 1 */ s_cmode = 1; s_gv = -1; sm[LWB + LW_FL] |= 3u | 16u; if (stm) stm[slot * 8 + 7] |= 1ull << 62; }
        __syncthreads();
        continue;
      }
      if (md == 1 && ((mode >> 30) & 1)) { if (tid == 0) out_len[row] = 0; return; }  // v26s stop C: + the rank select and the list
      tot = n;
      fb = false;  // v29h3: the rank select finished: no fallback
      break;
    }
    continue;
  } while (0);
  if (fb) tot = c16_lean_fallback(x8, n, nch, tid, lane, warp, h, lst, sm);
  const int vr = s_v, gv = s_gv;
  const int M = gv < 0 ? 0 : s_offv + s_dv;
  if (tid == 0) { s_M = M; s_e = (md == 1 || md == 13) ? 0u : (unsigned)s_ep0 + 1u; }
  __syncthreads();
  if (stm && tid == 0) stm[slot * 8 + 1] = (unsigned long long)clock64();
  if (md == 1) {
    if (tid == 0) { out_len[row] = 0; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 5. hop (v0.2's protocol code): 2 + M Lamport words to every rank's slot [parity][row][rank]
  const unsigned e = s_e;
  const int p = (int)(e & (unsigned)(C16_RING - 1));  // v4: slot set (C16_RING 2 = epoch parity)
  const unsigned long long tag = (unsigned long long)e << 32;
  const int nw = 2 + M;
  if (md != 13) {
    const int d = tid & 3;  // thread -> (destination tid & 3, words tid >> 2, + 256 ...): the same words as v0.2, no division
    unsigned long long* dst0 = reinterpret_cast<unsigned long long*>(peers[d]) + ((size_t)(p * max_rows + slot) * NRK + rank) * SLOT64;
#if C16X2_FENCE == 2
    if (x2b) asm volatile("fence.acq_rel.sys;" ::: "memory");  // rig form 2 (x2fen: +12..+14 us a call)
#endif
    for (int w = tid >> 2; w < nw; w += NT / 4) {
      const uint32_t pay = w == 0 ? (((uint32_t)vr << 16) | (uint32_t)M) : (w == 1 ? (uint32_t)tot : lst[w - 2]);
#if C16X2_FENCE == 3
      if (x2b && w == 0) { st_release_sys64(dst0, tag | pay); continue; }  // rig form 3: row b's header word to each destination as a release
#endif
      st_relaxed_sys64(dst0 + w, tag | pay);
    }
  }
  // page-table slice (loaded at kernel start) to SMEM
  if (tid < npg) spt[tid] = ptv;
  if (md == 10) {  // stop after the sends (epoch advances; no polls: timing only)
    if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 5b. compaction (v0.4): keys with code >= v_r, walk order, code << 16 | index (index < 32,768), while the words are in flight
  uint32_t* cand = h + CBASE;
  int ctot = 0;
  if (lean) {
    ctot = (int)sm[LWB + LW_CM];  // v0.14: lean rows stored their candidates in the chunk passes (v21m: the merged count)
  } else {
    uint32_t cm = 0u;  // candidate mask (bit j * 8 + c), packed order keys
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int hh = 0; hh < 4; ++hh) {
        const uint32_t k2 = w[hh] ^ ((((w[hh] >> 15) & 0x00010001u) * 0x7FFFu) | 0x80008000u);
        cm |= (uint32_t)((int)(k2 & 0xFFFFu) >= vr) << (j * 8 + 2 * hh);
        cm |= (uint32_t)((int)(k2 >> 16) >= vr) << (j * 8 + 2 * hh + 1);
      }
    }
    cm &= vm;
    unsigned cex, ctc;
    BSU(ts).ExclusiveSum((unsigned)__popc(cm), cex, ctc);
    {  // v0.6 store pass (code << 16 | index, index < 32,768)
      ctot = (int)ctc;
      if (ctot <= CCAP && cm) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
          const int base = (tid + j * NT) * 8;
          const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
          for (int c = 0; c < 8; ++c)
            if ((cm >> (j * 8 + c)) & 1u) {
              const uint32_t code = okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
              cand[cex++] = (code << 16) | (uint32_t)(base + c);
            }
        }
      }
    }
  }
  if (stm && tid == 0) stm[slot * 8 + 2] = (unsigned long long)clock64();
  if (md == 11 || md == 13) {  // stop after the compaction (11: epoch advances, no polls; 13: no sends either, epoch unchanged)
    if (tid == 0) {
      out_len[row] = 0;
      if (md == 11) ep[slot] = (int)e;
      dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = (ctot << 16) | tot; dbg[slot * 8 + 3] = (int)cand[0];
    }
    return;
  }
  if (lean && !(sm[LWB + LW_FL] & 1u)) {  // v22e pre-walk (see header)
    const uint32_t* cw_ = sm + CWB;
    const uint8_t* cb_ = reinterpret_cast<const uint8_t*>(sm + CWB + CAPE);
    uint32_t* sb = h + CBASE;
    const int pct = (int)sm[LWB + LW_CM], pcs = (int)sm[LWB + LW_CS];
    const bool psp2 = (span & (span - 1)) == 0;
    const int plsp = __ffs(span) - 1, pmsp = span - 1, padd = (mode & 0x80000) ? NRK : 0;
    const int* pptr = pt + (size_t)row * pt_stride;
    for (int k0 = tid; k0 < pct; k0 += 4 * NT) {
      int ppos[4], pkk[4], ppv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kq = k0 + u * NT;
        pkk[u] = -1;
        ppos[u] = 0;
        if (kq < pct) {
          const int kx = kq < pcs ? kq : kq + (CAPH - pcs);
          const uint32_t cw = cw_[kx];
          if ((int)(cw >> 16) >= vr) { pkk[u] = kx; ppos[u] = ((int)cb_[kx] * CHK + (int)(cw & 0xFFFFu)) * NRK + rank + padd; }
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) ppv[u] = pkk[u] >= 0 ? (psp2 ? __ldg(pptr + (ppos[u] >> plsp)) : __ldg(pptr + ppos[u] / span)) : 0;
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (pkk[u] >= 0) sb[pkk[u]] = (uint32_t)(psp2 ? ((ppv[u] << plsp) | (ppos[u] & pmsp)) : (ppv[u] * span + ppos[u] % span));
    }
  }
  if (s2 && tid == 0) s2[5] = (unsigned long long)clock64();
  const unsigned long long* rx = rxbuf + (size_t)(p * max_rows + slot) * NRK * SLOT64;
  if (legacy) {  // v0.5's receive code
    if (tid < 2 * NRK) {
      const int sidx = tid >> 1;
      const unsigned long long hv = poll_tag(rx + sidx * SLOT64 + (tid & 1), e);
      if (tid & 1) s_tot[sidx] = (int)(uint32_t)hv;
      else { s_m[sidx] = (int)(hv & 0xFFFFu); s_vs[sidx] = (int)((hv >> 16) & 0xFFFFu); }
    }
    __syncthreads();
    if (md == 12) {  // stop after the header polls (legacy only)
      if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
      return;
    }
    const int mo1 = s_m[0], mo2 = mo1 + s_m[1], mo3 = mo2 + s_m[2], tm = mo3 + s_m[3];
    for (int i = tid; i < tm; i += NT) {
      const int sidx = (i >= mo1) + (i >= mo2) + (i >= mo3);
      const int k = i - (sidx == 0 ? 0 : (sidx == 1 ? mo1 : (sidx == 2 ? mo2 : mo3)));
      h[sidx * LSTR + k] = (uint32_t)poll_tag(rx + sidx * SLOT64 + 2 + k, e);
    }
  } else {  // v0.6: per-source threads; header + first entry in one round
    const int s = tid >> 8, u = tid & 255;
    const unsigned long long* rs = rx + s * SLOT64;
    unsigned long long hv = ld_relaxed_sys64(rs);
    unsigned long long tv = u == 1 ? ld_relaxed_sys64(rs + 1) : 0ull;
    unsigned long long e0 = ld_relaxed_sys64(rs + 2 + u);  // u < 256 <= CAP: inside the slot
    if ((unsigned)(hv >> 32) != e) hv = poll_tag(rs, e);
    const int ms = (int)(hv & 0xFFFFu);
    if (u == 0) { s_m[s] = ms; s_vs[s] = (int)((hv >> 16) & 0xFFFFu); }
    if (u == 1) { if ((unsigned)(tv >> 32) != e) tv = poll_tag(rs + 1, e); s_tot[s] = (int)(uint32_t)tv; }
    if (u < ms) {
      unsigned long long e1 = 0ull, e2 = 0ull, e3 = 0ull;
      if (u + 256 < ms) e1 = ld_relaxed_sys64(rs + 2 + u + 256);
      if (u + 512 < ms) e2 = ld_relaxed_sys64(rs + 2 + u + 512);
      if (u + 768 < ms) e3 = ld_relaxed_sys64(rs + 2 + u + 768);
      if ((unsigned)(e0 >> 32) != e) e0 = poll_tag(rs + 2 + u, e);
      h[s * LSTR + u] = (uint32_t)e0;
      if (u + 256 < ms) { if ((unsigned)(e1 >> 32) != e) e1 = poll_tag(rs + 2 + u + 256, e); h[s * LSTR + u + 256] = (uint32_t)e1; }
      if (u + 512 < ms) { if ((unsigned)(e2 >> 32) != e) e2 = poll_tag(rs + 2 + u + 512, e); h[s * LSTR + u + 512] = (uint32_t)e2; }
      if (u + 768 < ms) { if ((unsigned)(e3 >> 32) != e) e3 = poll_tag(rs + 2 + u + 768, e); h[s * LSTR + u + 768] = (uint32_t)e3; }
      for (int k = u + 1024; k < ms; k += 256) h[s * LSTR + k] = (uint32_t)poll_tag(rs + 2 + k, e);
    }
  }
  __syncthreads();
  if (stm && tid == 0) stm[slot * 8 + 3] = (unsigned long long)clock64();
  if (md == 2 || md == 12) {
    if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = tot; }
    return;
  }
  // 6. t*, need, quota: every rank computes the same values from the same 4 lists
  int V = -1, Vlo = 0x7fffffff, top = -1, tall = 0;
#pragma unroll
  for (int r = 0; r < NRK; ++r) {
    tall += s_tot[r];
    if (s_tot[r] >= KTOP) V = max(V, s_vs[r]);
    if (s_m[r] > 0) { Vlo = min(Vlo, s_vs[r]); top = max(top, (int)(h[r * LSTR] >> 16)); }
  }
  if (V < 0) V = Vlo;
  if (tall <= KTOP) {
    if (tid == 0) { s_ts = -1; s_quota = 0; }
  } else {
    const int R = top - V + 1;           // >= 1: the list that sets V holds a code >= V
    const int sstep = (R + 255) >> 8;    // round-1 probe spacing; 256 probes cover [V, V + 256 sstep) > top
    const int q = tid & 3, pi = tid >> 2;
    const uint32_t* L = h + q * LSTR;
    const int mq = s_m[q];
    int a, b;
    cnt_at(L, mq, V + pi * sstep, a, b);
    int F = a;
    F += __shfl_xor_sync(FULL, F, 1);
    F += __shfl_xor_sync(FULL, F, 2);
    const int nge = __syncthreads_count(q == 0 && F >= KTOP);  // N(>= probe) falls with the probe: nge - 1 = the bracket index
    if (s2 && tid == 0) s2[0] = (unsigned long long)clock64();
    const int c = V + (nge - 1) * sstep + pi;                   // round 2: every code of the bracket
    int a2 = 0, b2 = 0;
    if (pi < sstep) cnt_at(L, mq, c, a2, b2);
    int F2 = a2, G2 = b2;
    F2 += __shfl_xor_sync(FULL, F2, 1);
    F2 += __shfl_xor_sync(FULL, F2, 2);
    G2 += __shfl_xor_sync(FULL, G2, 1);
    G2 += __shfl_xor_sync(FULL, G2, 2);
    const int t = a2 - b2, gb = lane & ~3;
    const int t0 = __shfl_sync(FULL, t, gb), t1 = __shfl_sync(FULL, t, gb + 1), t2 = __shfl_sync(FULL, t, gb + 2),
              t3 = __shfl_sync(FULL, t, gb + 3);
    const int bme = __shfl_sync(FULL, b2, gb + rank);
    if (q == 0 && pi < sstep && nge > 0 && G2 < KTOP && F2 >= KTOP) {  // exactly one code satisfies this
      const int need = KTOP - G2;
      const int cme = rank == 0 ? t0 : (rank == 1 ? t1 : (rank == 2 ? t2 : t3));
      const int bef = (rank > 0 ? t0 : 0) + (rank > 1 ? t1 : 0) + (rank > 2 ? t2 : 0);
      s_ts = c; s_need = need; s_quota = md == 3 ? cme : max(0, min(need - bef, cme)); s_bme = bme;
    }
  }
  __syncthreads();
  if (stm && tid == 0) stm[slot * 8 + 4] = (unsigned long long)clock64();
  if (md == 4) {  // stop after t* (combine), before the emit
    if (tid == 0) { out_len[row] = 0; ep[slot] = (int)e; dbg[slot * 8 + 3] = V; dbg[slot * 8 + 4] = s_ts; }
    return;
  }
  const int tsr = s_ts, quota = s_quota;
  int fail = tsr == -2 ? 3 : 0;  // no t* found: impossible by construction; row left empty
  int cnt = 0;
  int* orow_s = out_slots + (size_t)row * KTOP;
  int* orow_l = out_local + (size_t)row * KTOP;
  const bool walk = (lean ? (sm[LWB + LW_FL] & 1u) != 0u : ctot > CCAP) || md == 8 || md == 9;  // block-uniform (v0.14: lean overflow)
  const bool sp2 = (span & (span - 1)) == 0;          // block-uniform (v0.7)
  const int lsp = __ffs(span) - 1, msp = span - 1;
  const int* ptrow = pt + (size_t)row * pt_stride;
  // v0.9: slot of local key i; long rows read the page table from global (their pages pass the PTMAX staged in SMEM)
  auto slot_of = [&](int i) -> int {
    const int pos = i * NRK + rank;
    if (!lng) return sp2 ? ((spt[pos >> lsp] << lsp) | (pos & msp)) : (spt[pos / span] * span + pos % span);
    return sp2 ? ((__ldg(ptrow + (pos >> lsp)) << lsp) | (pos & msp)) : (__ldg(ptrow + pos / span) * span + pos % span);
  };
  if (!fail && !walk && lean) {
    // 7d. v0.15 lean emit: thread t <-> entries t, t + NT, ... (<= CAPE); one packed block scan in thread order; ties in that order
    const uint32_t* ce_ = sm + CWB;
    const uint8_t* ch_ = reinterpret_cast<const uint8_t*>(sm + CWB + CAPE);
    const int ct = (int)sm[LWB + LW_CM], cs = (int)sm[LWB + LW_CS];  // v21m
    unsigned na = 0u, nt = 0u;
    for (int k = tid; k < ct; k += NT) {
      const int code = (int)(ce_[k < cs ? k : k + (CAPH - cs)] >> 16);  // v21m: virtual entry k
      na += code > tsr;
      nt += code == tsr;
    }
    if (s2 && tid == 0) s2[1] = (unsigned long long)clock64();
    unsigned pe, pall;
    if (mode & 0x10000000) {  // v26e off bit: v26s's cub scan
      BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);  // <= CAPE = 17,920 entries: no carry between the fields
    } else {  // v26e: shuffle scan, one barrier (packed sum <= 17,920 x 65,537 < 2^31; s_w1's last reader passed many barriers ago)
      int pall_i;
      pe = (unsigned)blk_exscan((int)((nt << 16) | na), lane, warp, s_w1, pall_i);
      pall = (unsigned)pall_i;
    }
    if (s2 && tid == 0) s2[2] = (unsigned long long)clock64();
    int pa = (int)(pe & 0xFFFFu), ptie = (int)(pe >> 16);
    const int totA = (int)(pall & 0xFFFFu), totT = (int)(pall >> 16);
    cnt = min(totA + min(quota, totT), KTOP);
    if (tsr >= 0 && totA != s_bme) fail = 4;
    for (int k = tid; k < ct; k += NT) {
      const int kk = k < cs ? k : k + (CAPH - cs);  // v21m: virtual entry k
      const uint32_t ce = ce_[kk];
      const int code = (int)(ce >> 16), i = (int)ch_[kk] * CHK + (int)(ce & 0xFFFFu);
      int pp = -1;
      if (code > tsr) pp = pa++;
      else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
      if (pp >= 0 && pp < KTOP) {
        const int slot = code >= vr ? (int)h[CBASE + kk] : slot_of(i);  // v22e: the pre-walk's slot
        orow_s[pp] = slot;
        orow_l[pp] = slot / NRK;
      }
    }
    if (s2 && tid == 0) s2[3] = (unsigned long long)clock64();
  } else if (!fail && !walk) {
    // 7a. emit over the compacted set: contiguous chunks (ties taken in walk order), one packed block scan, stores
    const int chn = (ctot + NT - 1) / NT, k0 = min(tid * chn, ctot), k1 = min(k0 + chn, ctot);
    unsigned na = 0u, nt = 0u;
    for (int k = k0; k < k1; ++k) {
      const int code = lng ? (int)cand[2 * k] : (int)(cand[k] >> 16);
      na += code > tsr;
      nt += code == tsr;
    }
    unsigned pe, pall;
    BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);
    int pa = (int)(pe & 0xFFFFu), ptie = (int)(pe >> 16);
    const int totA = (int)(pall & 0xFFFFu), totT = (int)(pall >> 16);
    cnt = min(totA + min(quota, totT), KTOP);
    if (tsr >= 0 && totA != s_bme) fail = 4;
    for (int k = k0; k < k1; ++k) {
      const uint32_t ce = lng ? cand[2 * k] : cand[k];
      const int code = lng ? (int)ce : (int)(ce >> 16), i = lng ? (int)cand[2 * k + 1] : (int)(ce & 0xFFFFu);
      int pp = -1;
      if (code > tsr) pp = pa++;
      else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
      if (pp >= 0 && pp < KTOP) {
        const int slot = slot_of(i);
        orow_s[pp] = slot;
        orow_l[pp] = slot / NRK;
      }
    }
  } else if (!fail && !lng) {
    // 7b. walk emit (v0.3): count, one packed block scan, predicated stores (no atomics)
    unsigned na = 0u, nt = 0u;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int base = (tid + j * NT) * 8;
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int c = 0; c < 8; ++c)
        if (base + c < n) {
          const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
          na += code > tsr;
          nt += code == tsr;
        }
    }
    unsigned pe, pall;
    BSU(ts).ExclusiveSum((nt << 16) | na, pe, pall);
    int pa = (int)(pe & 0xFFFFu), ptie = (int)(pe >> 16);
    const int totA = (int)(pall & 0xFFFFu), totT = (int)(pall >> 16);
    cnt = min(totA + min(quota, totT), KTOP);
    if (tsr >= 0 && totA != s_bme) fail = 4;  // this rank's keys above t* must equal the combine's N_rank(> t*)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const int base = (tid + j * NT) * 8;
      const uint32_t w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int i = base + c;
        if (i < n) {
          const int code = (int)okey16((w[c >> 1] >> ((c & 1) << 4)) & 0xFFFFu);
          int pp = -1;
          if (code > tsr) pp = pa++;
          else if (code == tsr) { if (ptie < quota) pp = totA + ptie; ++ptie; }
          if (md != 9 && pp >= 0 && pp < KTOP) {
            const int slot = slot_of(i);
            orow_s[pp] = slot;
            orow_l[pp] = slot / NRK;
          }
        }
      }
    }
  } else if (!fail) {
    // 7c. v29h2: out of line (c16_walk_long, noinline): the v26eL long-row walk emit
    const int2 cf = c16_walk_long(x8, n, nch, tid, tsr, quota, rank, span, ptrow, orow_s, orow_l);
    cnt = cf.x;
    fail = cf.y;
  }
  for (int i = cnt + tid; i < KTOP; i += NT) { orow_l[i] = -1; orow_s[i] = -1; }  // v0.8s: out_slots -1 after cnt too
  if (s2 && tid == 0) s2[4] = (unsigned long long)clock64();
  if (s2 && lane == 0) s2[8 + warp] = (unsigned long long)clock64();
  if (tid == 0) {
    out_len[row] = cnt;
    ep[slot] = (int)e;
    dbg[slot * 8 + 0] = vr; dbg[slot * 8 + 1] = M; dbg[slot * 8 + 2] = (ctot << 16) | tot; dbg[slot * 8 + 3] = V;
    dbg[slot * 8 + 4] = tsr; dbg[slot * 8 + 5] = s_need; dbg[slot * 8 + 6] = quota; dbg[slot * 8 + 7] = fail;
    if (stm) stm[slot * 8 + 5] = (unsigned long long)clock64();
  }
  } else {  // v30h8: rows that are not lean (mode and stm as masked above)
    c16_short(x, stride, lens, rank, peers, rxbuf, max_rows, ep, pt, pt_stride, span, out_slots, out_local, out_len, dbg, mode, stm, row, slot, x2b);
  }
}

// C16x2 v3 FILL (wattn WATTNR303.2): CTA count G = the grid (Python: min(nrows, cap), or ceil(nrows / 2) under X2_HALF); ns = 2 G - nrows
// CTAs run one row (ranks 0 .. ns - 1), CTA slot >= ns runs ranks slot and nrows - 1 - (slot - ns). Form A text follows.
// C16x2 Form A (wattn WATTNR303.1, DESIGN_C16X2_1204.md eec102e0). glens null: one CTA a row, row = slot = blockIdx.x / ncl (the
// v30h8 launch, unchanged). glens set (Python: cap < nrows <= 2 cap, grid ceil(nrows / 2), ncl 1): CTA slot runs row a = the row of
// rank slot, then row b = the row of rank nrows - 1 - slot (if that rank is above slot), ranks by (global length bucket of 4,096 keys desc, index asc),
// computed in every CTA from glens (identical on the DCP ranks), so slot i pairs the same rows on every rank.
extern "C" __global__ void __launch_bounds__(NT, 1)
c16s_select(const uint16_t* __restrict__ x, int stride, const int* __restrict__ lens, int rank,
             const unsigned long long* __restrict__ peers, unsigned long long* rxbuf, int max_rows, int* ep,
             const int* __restrict__ pt, int pt_stride, int span, int* out_slots, int* out_local, int* out_len, int* dbg, int mode,
             unsigned long long* stm, const int* glens, int nrows) {
  extern __shared__ __align__(16) uint32_t sm[];
  __shared__ int s_ra, s_rb;
  const int ncl = (int)cg::this_cluster().num_blocks();
  const int slot = blockIdx.x / ncl, tid = threadIdx.x;
  int ra = slot, rb = -1;
  if (glens != nullptr) {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // glens is written by earlier grids: read it only after the wait (checklist J)
    // v2 (c16x2t M: the v1 rows^2 rank loop cost about 4-5 us a CTA): pair rank by key (bucket desc, index asc), bucket = min(glen >> 12,
    // X2NB - 1) (4,096 global keys a bucket), in O(rows): a bucket count, its exclusive scan, and per-bucket member bitmaps for the index
    // tie-break. Every rank computes the same ranks from the same glens; rows of global length 0 rank last.
    if (nrows > 32 * X2MW || nrows > NT) asm volatile("trap;");  // the package never launches Form A above 2 cap = 424 rows
    uint32_t* cnt = sm;                 // X2NB counts, then (in place) their exclusive prefix; scratch in the histogram words
    uint32_t* msk = sm + X2NB;          // X2NB x X2MW member bits (row i <-> word i >> 5, bit i & 31)
    for (int i = tid; i < X2NB * (X2MW + 1); i += NT) sm[i] = 0u;
    if (tid == 0) { s_ra = -1; s_rb = -1; }
    __syncthreads();
    int bd = 0;
    if (tid < nrows) {
      const int g = ld_g32_early(glens + tid);
      bd = X2NB - 1 - min(max(g, 0) >> 12, X2NB - 1);
      atomicAdd(&cnt[bd], 1u);
      atomicOr(&msk[bd * X2MW + (tid >> 5)], 1u << (tid & 31));
    }
    __syncthreads();
    if (tid < 32) {  // exclusive scan of the X2NB counts, X2NB / 32 a lane
      uint32_t c[X2NB / 32], s = 0u;
#pragma unroll
      for (int k = 0; k < X2NB / 32; ++k) { c[k] = cnt[tid * (X2NB / 32) + k]; s += c[k]; }
      uint32_t inc = s;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const uint32_t y = __shfl_up_sync(FULL, inc, o); if (tid >= o) inc += y; }
      uint32_t run = inc - s;
#pragma unroll
      for (int k = 0; k < X2NB / 32; ++k) { cnt[tid * (X2NB / 32) + k] = run; run += c[k]; }
    }
    __syncthreads();
    const int xg = (int)(gridDim.x / ncl), ns = 2 * xg - nrows;  // v3 fill: ns one-row CTAs (the ns longest rows)
    if (ns < 0 || xg > nrows) asm volatile("trap;");  // a row without a CTA, or a CTA without a row: never launched so by the package
    const int ib = slot >= ns ? nrows - 1 - (slot - ns) : -1;  // row b: ranks xg .. nrows - 1 (shortest with the longest paired row a)
    if (tid < nrows) {
      const uint32_t* m = msk + bd * X2MW;
      int rk = (int)cnt[bd];
      for (int w = 0; w < (tid >> 5); ++w) rk += __popc(m[w]);
      rk += __popc(m[tid >> 5] & ((1u << (tid & 31)) - 1u));
#if C16X2_MUT == 2
      if (rank == 3) rk = tid;  // must-fail twin: rank 3 pairs by index, the other ranks by the bucket rank
#endif
      if (rk == slot) s_ra = tid;
      if (rk == ib && ib >= xg) s_rb = tid;
    }
    __syncthreads();
    ra = s_ra;
    rb = s_rb;
    if (ra < 0) return;  // grid larger than ceil(nrows / 2): never launched so by the package
  }
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    const int r = j == 0 ? ra : rb;
    if (r < 0) break;
    if (j) {
      __syncthreads();  // row a's last SMEM reads (emit) before row b's zero fill; tid 0's scalar re-init after every thread's reads
#if C16X2_FENCE == 1
      asm volatile("fence.acq_rel.sys;" ::: "memory");  // v4b default (form 1): release fence for E-PAIR-WAR (row a's polls, bar.sync, this fence, row-b sends)
#endif
#if C16X2_MUT == 1
      if (tid == 0) ep[slot] -= 1;  // must-fail twin: row b reruns row a's epoch and parity (tid 0 stored ep[slot] at row a's end)
#endif
    }
    c16_body(x, stride, lens, rank, peers, rxbuf, max_rows, ep, pt, pt_stride, span, out_slots, out_local, out_len, dbg, mode, stm, r, slot, j);
  }
}
