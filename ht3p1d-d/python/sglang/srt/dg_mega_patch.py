"""Serve DeepGEMM's MegaMoE from patched headers without a new DeepGEMM wheel.

DeepGEMM JIT-compiles its kernels from ``<package>/include`` (``_C.init`` takes the
package directory at import time). With ``SGLANG_K31_DG_MEGA_PATCH=<set>`` this module
builds a node-local mirror of the installed ``deep_gemm`` package: symlinks to every
installed file except the headers in ``dg_mega_patch_data/<set>/include``, which are
real copies, and puts the mirror first on ``sys.path`` before anything imports
``deep_gemm``. A set may also replace compiled files at the top of the package
(``_PACKAGE_BASES``, from ``dg_mega_patch_data/<set>/package``; the mirror links to
them). The installed files the set replaces must match ``_BASES`` and
``_PACKAGE_BASES`` (the base release the set was made against); otherwise nothing
changes. Compiled kernels go to their own JIT cache subdirectory, so no kernel built
from the stock headers is reused.
"""

import fcntl
import hashlib
import importlib.util
import os
import sys

# set -> {header path under include/ -> sha256 of the installed file it replaces}
_BASES = {
    # DeepGEMM PRs #157 (scheduler: L1 tasks first) + #156 (barrier-free dispatch) on sgl-deep-gemm 0.2.8
    "p157_156": {
        "deep_gemm/scheduler/mega_moe.cuh": "ff588434e7371cae4ad1fec0a3750af3103aca22d8d24658d7db3f2ddde54c6a",
        "deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh": "6e98221db612fbcb88d4747d0ac6238fe17af25490e68e68c7047fc553b54a70",
        "deep_gemm/impls/sm100_bf16_mega_moe.cuh": "8d9d86c29ff2f018ebffd38bb1ecdf67156027c95d08df479d45fbada5c5320b",
    },
}
# p157_156 + K3.1 decode cut 2 (selected only by SGLANG_K31_DG_MEGA_PATCH=p157_156_c2; p157_156 and "" are unchanged), same installed base.
# sm100_fp8_fp4_mega_moe.cuh: YL3B (payload-as-flag BF16 combine without the per-rank flag wait; decode fast combine, DG_K3_VFC_MASK 1)
# + TAILCLEAN-F v5 FRT (the tail's workspace clean moves beside the GEMMs of the next call, parity-selected copies in the unused upper
# halves of MegaMoESignals' fixed-max arrays; no layout or host change). Output bitwise equal to p157_156. BF16 combine without the
# post-expert norm and without in-kernel shared experts only (static asserts). Do not run sm100_bf16_mega_moe on the same workspace in
# a process that engaged this set: the BF16 impl here is p157_156's and does not keep the moved clean.
_BASES["p157_156_c2"] = dict(_BASES["p157_156"])
# p157_156_c2 + wattn L-DGSPC (selected only by SGLANG_K31_DG_MEGA_PATCH=p157_156_c2_spc8; p157_156_c2, p157_156 and "" are
# unchanged), same installed base plus the stock sm100_mqa_logits.cuh. That header's paged MQA logits entry hands its scheduler 8 KV
# splits a chunk (an 8-stage KV mbarrier ring inside the existing 8-stage shared-memory allocation) instead of the host's 4 for paged
# FP4 on SM107; stock DeepGEMM runs 8 on every other path and vLLM's DeepGEMM runs 8 on VR200. The per-logit math is unchanged:
# output bitwise equal to p157_156_c2. The MegaMoE headers are p157_156_c2's.
_BASES["p157_156_c2_spc8"] = dict(_BASES["p157_156_c2"])
_BASES["p157_156_c2_spc8"]["deep_gemm/impls/sm100_mqa_logits.cuh"] = "a6e24818f3329aca5e1dc579e39367af07d70ddc0fdfd7ba88eabe0cc4541e55"
# p157_156_c2_spc8 + wattn MP + MPF (handoff dgpf_v0_1, 12-12; selected only by SGLANG_K31_DG_MEGA_PATCH=p157_156_c2_spc8_mpf; the
# other sets and "" are unchanged), same installed base plus the stock scheduler/sm100_paged_mqa_logits.cuh. Scheduler header = dgmp_v0_1's
# MP form; logits header = spc8 plus L2 prefetch hints of the paged scheduler inputs at kernel entry (no value read before the grid
# wait is used). Output bitwise equal to p157_156_c2_spc8. MegaMoE headers are spc8's.
_BASES["p157_156_c2_spc8_mpf"] = dict(_BASES["p157_156_c2_spc8"])
_BASES["p157_156_c2_spc8_mpf"]["deep_gemm/scheduler/sm100_paged_mqa_logits.cuh"] = "c2a172d8893b5327b0b6a752303f09803e808edbed68ad602b63fb2702ae3a85"
# p157_156_c2_spc8 + wattn MP (handoff dgmp_v0_1, 12-12; selected only by SGLANG_K31_DG_MEGA_PATCH=p157_156_c2_spc8_mp; the other
# sets and "" are unchanged), same installed base plus the stock scheduler/sm100_paged_mqa_logits.cuh. That header's metadata kernel
# charges each request 2 split costs at its start when it places the per-SM ranges (an SM boundary inside that charge starts the
# request at split 0), and RequestInfo::from_q_token probes 8 rows with independent loads. Only the per-SM split of the work moves;
# every logit is computed by one task with the same math: output bitwise equal to p157_156_c2_spc8. Logits and MegaMoE headers are spc8's.
_BASES["p157_156_c2_spc8_mp"] = dict(_BASES["p157_156_c2_spc8"])
_BASES["p157_156_c2_spc8_mp"]["deep_gemm/scheduler/sm100_paged_mqa_logits.cuh"] = "c2a172d8893b5327b0b6a752303f09803e808edbed68ad602b63fb2702ae3a85"

# set -> {file at the top of the installed package -> sha256 of the installed file it replaces}: compiled pieces a set
# carries in dg_mega_patch_data/<set>/package/ beside its headers. The mirror links to them (not a copy: the node-local
# mirror directory may not allow mapping code).
# p157_156_c2_spc8_mp: _C.so built with the wheel's own build from sgl-deep-gemm 0.2.8 plus the host hunk of
# sgl-project/DeepGEMM #158 (closed unmerged): DG_MQA_PAGED_BLOCK_Q (0-32, read at every call) sets the paged MQA logits
# Q block; unset or 0 gives the stock host's kernel arguments. This set's logits headers carry #158's scheduler hunk, and
# a 6-token paged FP4 Q block reduces as two groups of 3 (the grouped 3-token epilogue): each logit's math is unchanged,
# output bitwise equal with the variable set or unset.
_PACKAGE_BASES = {
    "p157_156_c2_spc8_mp": {"_C.so": "cccb58731e12e3aed3b99906ded8167a44268866e49be7265ca52f74bea98d52"},
}
# set -> environment variables its compiled pieces read, reported in the engaged line
_PACKAGE_WORDS = {"p157_156_c2_spc8_mp": ("DG_MQA_PAGED_BLOCK_Q",)}


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _say(msg: str) -> None:
    print(f"[sglang dg_mega_patch pid {os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _build_mirror(installed: str, patch_inc: str, files, mirror_pkg: str, patch_pkg: str = "", pkg_files=()) -> None:
    os.makedirs(mirror_pkg, exist_ok=True)
    for name in os.listdir(installed):
        if name in ("include", "__pycache__"):
            continue
        dst = os.path.join(mirror_pkg, name)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(patch_pkg if name in pkg_files else installed, name), dst)
    src_inc = os.path.join(installed, "include")
    for root, _, names in os.walk(src_inc):
        rel = os.path.relpath(root, src_inc)
        os.makedirs(os.path.join(mirror_pkg, "include", rel), exist_ok=True)
        for n in names:
            rel_file = os.path.normpath(os.path.join(rel, n))
            dst = os.path.join(mirror_pkg, "include", rel_file)
            if os.path.lexists(dst):
                continue
            if rel_file in files:
                with open(os.path.join(patch_inc, rel_file), "rb") as fi, open(dst, "wb") as fo:
                    fo.write(fi.read())
            else:
                os.symlink(os.path.join(root, n), dst)


def apply() -> None:
    from sglang.srt.environ import envs

    tag = envs.SGLANG_K31_DG_MEGA_PATCH.get()
    if not tag:
        return
    if "deep_gemm" in sys.modules:
        _say(f"set {tag} NOT engaged: deep_gemm was imported before sglang")
        return
    if tag not in _BASES:
        _say(f"set {tag} NOT engaged: unknown set (known: {sorted(_BASES)})")
        return
    spec = importlib.util.find_spec("deep_gemm")
    if spec is None or not spec.origin:
        _say(f"set {tag} NOT engaged: deep_gemm is not installed")
        return
    installed = os.path.dirname(os.path.realpath(spec.origin))
    files = _BASES[tag]
    patch_inc = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dg_mega_patch_data", tag, "include")
    if not os.path.isdir(patch_inc):  # module served from an overlay: the set's data stays under the sglang root
        patch_inc = os.path.join(os.path.dirname(os.path.abspath(sys.modules["sglang"].__file__)), "srt", "dg_mega_patch_data", tag, "include")
    bad = [f for f, want in files.items() if _sha256(os.path.join(installed, "include", f)) != want]
    if bad:
        _say(f"set {tag} NOT engaged: installed headers differ from the set's base: {bad}")
        return
    pkg_files = _PACKAGE_BASES.get(tag, {})
    patch_pkg = os.path.join(os.path.dirname(patch_inc), "package")
    bad = [f for f, want in pkg_files.items() if _sha256(os.path.join(installed, f)) != want]
    if bad:
        _say(f"set {tag} NOT engaged: installed package files differ from the set's base: {bad}")
        return
    key = hashlib.sha256(
        (installed + "".join(_sha256(os.path.join(patch_inc, f)) for f in sorted(files))
         + "".join(_sha256(os.path.join(patch_pkg, f)) for f in sorted(pkg_files))).encode()
    ).hexdigest()[:12]
    root = os.path.join(envs.SGLANG_DG_MEGA_PATCH_ROOT.get(), f"{tag}-{key}")
    mirror_pkg = os.path.join(root, "deep_gemm")
    done = os.path.join(root, "DONE")
    if not os.path.exists(done):
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, ".lock"), "w") as lk:  # one builder per node; the others wait here
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not os.path.exists(done):
                _build_mirror(installed, patch_inc, files, mirror_pkg, patch_pkg, pkg_files)
                open(done, "w").close()
    if root in sys.path:
        return
    sys.path.insert(0, root)
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != root]
    os.environ["PYTHONPATH"] = os.pathsep.join([root] + paths)
    # kernels compiled from these headers get their own cache (DG_JIT_CACHE_DIR follows SGLANG_DG_CACHE_DIR)
    cache = envs.SGLANG_DG_CACHE_DIR.get().rstrip("/")
    if not cache.endswith(f"dgpatch-{tag}-{key}"):
        os.environ["SGLANG_DG_CACHE_DIR"] = os.path.join(cache, f"dgpatch-{tag}-{key}")
    patched = [f"{f}={_sha256(os.path.join(mirror_pkg, 'include', f))[:12]}" for f in sorted(files)]
    patched += [f"{f}={_sha256(os.path.join(mirror_pkg, f))[:12]}" for f in sorted(pkg_files)]
    words = "".join(f"; {w}={os.environ.get(w, 'unset')}" for w in _PACKAGE_WORDS.get(tag, ()))
    _say(f"set {tag} engaged: deep_gemm from {mirror_pkg} (base {installed}), patched " + ", ".join(patched) + words)
