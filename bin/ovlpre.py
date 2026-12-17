"""TOOLS13 (AUDIT25 F10, 12-16): overlay preflight for a C1 one-boot A/B item, inside the served container before the
4-GPU boot. bin/tep4ab.sh (topx/bin) starts it on GPU 0 of the item's node beside the prep step; ~30-60 s instead of a
3-4 min boot that dies on the same error (14:28-14:51: e1a ImportError, t4a CuTe KeyError, pfab1/pfg1 boot errors).
  1. mounts: every overlay file (FOV/FILES 'python/...' lines, EXTRA 'src:dst' pairs replacing the same dst) is at its
     dst with the src's sha1 (a stale or missing mount boots the wrong code);
  2. imports: launch_server's chain (sglang.srt.entrypoints.http_server), then every overlay .py module, with the first
     arm's server env (MB_CFG role env + synthetic keys + MB_ENV_<tag>), as tp4mb.py builds it;
  3. compile hooks (a cheap compile at served shapes, no model): a module-level q38_preflight() in any overlay module,
     and ENVF MB_PREFLIGHT='mod:fn(literal, ...);...' (e.g. sglang.kernels.ops.gemm.hcpf_kern:_tp_fold_fn(0, 8));
  4. env keys: every key an arm sets (MB_ENV_<tag> of MB_ARMS, SGLANG_Q38_AB_ARMS) is read somewhere in the served code
     (sglang python tree incl. overlay, the MB_PY harness, flashinfer / sgl_kernel / tvm_ffi / cutlass python), and every
     SGLANG_Q38_AB_ARMS key is in q38_ab.KEYS (an unknown key fails the boot).
usage (in the container, ENVF sourced with set -a): python3 ovlpre.py RD FOV [EXTRA]
writes RD/preflight.log and RD/preflight.json; exit 0 PASS, 1 FAIL (first error in the last line)."""
import ast
import hashlib
import importlib
import json
import os
import sys
import time
import traceback

T0 = time.time()
RD, FOV = sys.argv[1], sys.argv[2]
EXTRA = sys.argv[3] if len(sys.argv) > 3 else ""
SGL = "/sgl-workspace/sglang"
# F13A 12-16: modules the served code imports only when an env key is set, and that read it at import time; step 2
# imports them only when the arm sets the key (tile32_tactics: moe/__init__.py imports it under SGLANG_Q38_MOE_TILE32_ROWS)
ENV_GATED = {"sglang.srt.layers.moe.tile32_tactics": "SGLANG_Q38_MOE_TILE32_ROWS"}
LOGF = open(os.path.join(RD, "preflight.log"), "w")
FAILS, WARNS = [], []


def say(*a):
    line = "%5.1fs %s" % (time.time() - T0, " ".join(str(x) for x in a))
    print(line, flush=True)
    LOGF.write(line + "\n")
    LOGF.flush()


def fail(what, err):
    FAILS.append("%s: %s" % (what, err))
    say("FAIL", what, err)


def sha1(p):
    with open(p, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def overlay():
    """[(src, dst)] as tep4ab.sh mounts them"""
    ex = [x.split(":", 1) for x in EXTRA.split(",") if x.strip()]
    xd = {d for _, d in ex}
    out = []
    for ln in open(os.path.join(FOV, "FILES")):
        ln = ln.strip()
        if ln.startswith("python/") and SGL + "/" + ln not in xd:
            out.append((os.path.join(FOV, ln), SGL + "/" + ln))
    return out + [(s, d) for s, d in ex]


def arm_env():
    """first arm's server env as tp4mb.arm_cfg builds it (role env | SIM | MB_ENV_<tag>), and {tag: overlay env}"""
    arms = [a for a in os.environ.get("MB_ARMS", "g").split(",") if a]
    tags = [a.partition("+")[2] for a in arms]
    per = {}
    for t in tags:
        kv = {}
        for x in os.environ.get("MB_ENV_%s" % t, "").split(";") if t else []:
            if "=" in x:
                k, v = x.split("=", 1)
                kv[k.strip()] = v
        per[t or "-"] = kv
    env = {}
    cfg = os.environ.get("MB_CFG_%s" % tags[0], os.environ.get("MB_CFG", "")) if tags and tags[0] else os.environ.get("MB_CFG", "")
    if cfg and cfg != "pub" and os.path.exists(cfg):
        try:
            import yaml
            env = {k: str(v) for k, v in yaml.safe_load(open(cfg))["roles"]["agg"]["env"].items()}
        except Exception as e:  # noqa: BLE001 -- the import check still runs with the arm keys
            WARNS.append("MB_CFG env not read: %r" % e)
    env.update({"SGLANG_SIMULATE_ACC_LEN": "2.32", "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token", "SGLANG_SPEC_ROW_ARGMAX": "0"})
    first = per.get(tags[0] or "-", {}) if tags else {}
    for k, v in first.items():
        if v == "<unset>":
            env.pop(k, None)
        else:
            env[k] = v
    return env, per


def modname(dst):
    rel = os.path.relpath(dst, SGL + "/python")
    if rel.startswith("..") or not rel.endswith(".py"):
        return None
    rel = rel[:-3]
    if rel.endswith("/__init__"):
        rel = rel[: -len("/__init__")]
    if "." in rel:  # e.g. tactic_pins/..._gemmtac.json.py is loaded by path, not imported: syntax check only
        return None
    return rel.replace("/", ".")


def call_spec(spec):
    """'pkg.mod:fn(1, 8, k="x")' -> (module, fn name, args, kwargs); literals only"""
    mod, _, call = spec.partition(":")
    node = ast.parse(call.strip(), mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("want mod:fn(literal, ...), got %r" % spec)
    return (mod.strip(), node.func.id, [ast.literal_eval(a) for a in node.args],
            {k.arg: ast.literal_eval(k.value) for k in node.keywords})


def main():
    ov = overlay()
    say("overlay %d files (FOV %s, extra %d)" % (len(ov), FOV, len([x for x in EXTRA.split(",") if x.strip()])))
    # 1. mounts
    for s, d in ov:
        if not os.path.exists(s):
            fail("mount", "source missing %s" % s)
        elif not os.path.exists(d):
            fail("mount", "dst missing in container %s" % d)
        elif sha1(s) != sha1(d):
            fail("mount", "dst %s differs from src %s" % (d, s))
    say("mounts checked")
    # 2. imports with the first arm's env
    env, per = arm_env()
    os.environ.update(env)
    sys.path.insert(0, SGL + "/python")
    for _, d in ov:  # every overlay .py compiles (also the ones loaded by path)
        if d.endswith(".py") and os.path.exists(d):
            try:
                compile(open(d, "rb").read(), d, "exec")
            except SyntaxError as e:
                fail("syntax %s" % d, repr(e)[:300])
    mods = sorted({m for m in (modname(d) for _, d in ov) if m})
    t = time.time()
    for m in ["sglang.srt.entrypoints.http_server"] + mods:
        if m in ENV_GATED and not os.environ.get(ENV_GATED[m]):
            say("import %s skipped: env-gated, %s unset (the served code does not import it)" % (m, ENV_GATED[m]))
            continue
        try:
            importlib.import_module(m)
        except BaseException as e:  # noqa: BLE001 -- SystemExit / ImportError / anything at import time
            tb = traceback.format_exc().strip().splitlines()
            fail("import %s" % m, "%s | %s" % (tb[-1][:300], " < ".join(x.strip() for x in tb[-4:-1])[:300]))
    say("imported %d overlay modules + http_server in %.1f s" % (len(mods), time.time() - t))
    # 3. compile hooks
    hooks = []
    for m in mods:
        mm = sys.modules.get(m)
        if mm is not None and callable(getattr(mm, "q38_preflight", None)):
            hooks.append(("%s.q38_preflight()" % m, mm.q38_preflight, [], {}))
    for spec in [x for x in os.environ.get("MB_PREFLIGHT", "").split(";") if x.strip()]:
        try:
            mod, fn, a, kw = call_spec(spec)
            hooks.append((spec.strip(), getattr(importlib.import_module(mod), fn), a, kw))
        except BaseException as e:  # noqa: BLE001
            fail("MB_PREFLIGHT %s" % spec.strip(), repr(e)[:300])
    for name, fn, a, kw in hooks:
        t = time.time()
        try:
            fn(*a, **kw)
            say("compile hook %s ok %.1f s" % (name, time.time() - t))
        except BaseException as e:  # noqa: BLE001
            tb = traceback.format_exc().strip().splitlines()
            fail("compile hook %s" % name, "%s | %s" % (tb[-1][:300], " < ".join(x.strip() for x in tb[-4:-1])[:300]))
    if not hooks:
        say("no compile hooks (q38_preflight() in an overlay module or MB_PREFLIGHT in ENVF)")
    # 4. env keys
    keys = {}
    for tag, kv in per.items():
        for k, v in kv.items():
            if v != "<unset>":
                keys.setdefault(k, "MB_ENV_%s" % tag)
    ab = set()
    for tag, kv in per.items():
        if kv.get("SGLANG_Q38_AB_ARMS"):
            try:
                for a in json.loads(kv["SGLANG_Q38_AB_ARMS"]):
                    ab |= set(a)
            except ValueError as e:
                fail("SGLANG_Q38_AB_ARMS (MB_ENV_%s)" % tag, "not JSON: %s" % e)
    for k in ab:
        keys.setdefault(k, "SGLANG_Q38_AB_ARMS")
    if ab:
        try:
            qk = set(importlib.import_module("sglang.srt.model_executor.runner_backend.q38_ab").KEYS)
            for k in sorted(ab - qk):
                fail("q38_ab key", "%s toggled in SGLANG_Q38_AB_ARMS but not in q38_ab.KEYS (the boot fails)" % k)
        except BaseException as e:  # noqa: BLE001
            fail("q38_ab", "KEYS not readable: %r" % e)
    t = time.time()
    # TOOLS19 12-17: keys read by the CUDA driver / NCCL, never in Python source
    EXTERNAL = {"CUDA_CACHE_DISABLE", "CUDA_CACHE_MAXSIZE", "CUDA_CACHE_PATH", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS", "NCCL_DEBUG_FILE"}
    left = {k for k in keys if k != "SGLANG_Q38_AB_ARMS" and k not in EXTERNAL}
    roots = [SGL + "/python"]
    harness = os.environ.get("MB_PY", "tp4mb.py")
    roots.append(os.path.join(os.environ.get("MB_HARNESS_DIR", "/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis/topx/bin"), harness))
    import site
    for sp in site.getsitepackages():
        for pk in ("flashinfer", "sgl_kernel", "tvm_ffi", "nvidia_cutlass_dsl", "cutlass", "deep_gemm", "triton"):
            if os.path.isdir(os.path.join(sp, pk)):
                roots.append(os.path.join(sp, pk))
    nfile = 0
    for r in roots:
        walk = [(os.path.dirname(r), [], [os.path.basename(r)])] if os.path.isfile(r) else os.walk(r)
        for dp, _, fs in walk:
            for f in fs:
                if not left:
                    break
                if not f.endswith((".py", ".cuh", ".cu", ".h", ".hpp", ".cpp", ".cc")):
                    continue
                try:
                    with open(os.path.join(dp, f), "rb") as fh:
                        b = fh.read()
                except OSError:
                    continue
                nfile += 1
                left -= {k for k in left if k.encode() in b}
    say("env keys: %d set by the arms, %d not found in %d source files (%.1f s)" % (len(keys), len(left), nfile, time.time() - t))
    for k in sorted(left):
        fail("env key", "%s (%s) is read nowhere in the served code (typo, or a key of another overlay)" % (k, keys[k]))
    res = dict(ok=not FAILS, fails=FAILS, warns=WARNS, secs=round(time.time() - T0, 1), overlay=len(ov), modules=len(mods),
               hooks=[h[0] for h in hooks], keys=len(keys))
    with open(os.path.join(RD, "preflight.json"), "w") as f:
        json.dump(res, f, indent=1)
    for w in WARNS:
        say("WARN", w)
    say("OVL-%s %d failure(s) in %.1f s%s" % ("PASS" if not FAILS else "FAIL", len(FAILS), time.time() - T0,
                                             (": " + FAILS[0][:400]) if FAILS else ""))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    rc = main()
    LOGF.close()
    os._exit(rc)  # skip interpreter teardown of imported CUDA / TVM state
