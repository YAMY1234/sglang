"""SGLANG_K31_CUTE_AOT=1 (K3.1 D, BOOT-DAOT 12-20; unset or 0: this module is never imported and cute.compile is untouched).

A CuTe DSL kernel instance is a function of its source, its compile-time inputs and the toolchain; a later boot has no reason
to trace or JIT it again. With the switch on, ``cutlass.cute.compile`` is wrapped once per process:
- key: sha256 over the callable and the compile arguments (kernel object attributes, fake tensor dtype / shape / stride /
  alignment with SymInts numbered by first use, scalars, options), the content of every non-stdlib module the callable's
  code imports inside sglang (static AST closure; a module the source-import hook redirects counts by its overlay file from
  ARIA_SOURCE_IMPORT_EXPECTED_B64) with the values of the env names those modules spell, the installed versions of the
  other packages they import, the CUTE_DSL_* env, the toolchain versions and the device (capability, name, SM count).
  Computed before any trace.
- hit: ``$SGLANG_CACHE_DIR/cute-aot/<key>.{o,meta}`` is loaded with ``cutlass.runtime.load_module`` (JITLink of the stored
  host object, the cubin inside it): no trace, no MLIR, no LLVM codegen. Attributes the trace set on the kernel object are
  restored from the meta.
- miss: the normal ``cute.compile`` runs and its result is returned; the instance is then exported (``export_to_c``) and
  written with an atomic rename. Instances the loader cannot reproduce exactly (pointer-address arguments, extra workspace
  arguments, kwargs TVM-FFI wrappers, unkeyable inputs, unpicklable trace state) are not stored and compile every boot.
"""

import ast
import base64
import enum
import functools
import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
import pickle
import re
import sys
import sysconfig
import tempfile
import time
import types
import warnings
from pathlib import Path

import cutlass
import cutlass.cute as cute
import cutlass.cute.export  # noqa: F401  (sets the export / load providers)
import cutlass.runtime
from cutlass.cute.typing import SymInt
from cutlass.cutlass_dsl.cuda_jit_executor import CudaDialectJitCompiledFunction

FORMAT = "k31-cute-aot-v1"
DIR = Path(os.environ["SGLANG_CACHE_DIR"]) / "cute-aot"
ENV_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
TOOLCHAIN = ("nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-base", "nvidia-cutlass-dsl-libs-core",
             "nvidia-cutlass-dsl-libs-cu13", "apache-tvm-ffi", "torch", "cuda-python", "cuda-bindings")
NOT_FOLLOWED = ("cutlass", "torch", "cuda", "tvm_ffi")  # versions in TOOLCHAIN
STDLIB = (sysconfig.get_paths()["stdlib"], sysconfig.get_paths()["platstdlib"])
STATS = dict(load=0, store=0, skip=0)
TVM_FFI_FN = "cutlass.cutlass_dsl.tvm_ffi_provider.TVMFFIJitCompiledFunction"


class Unkeyable(Exception):
    pass


def qualname(t):
    return f"{t.__module__}.{t.__qualname__}"


class Fingerprint:
    """Structural, process-independent description of compile inputs; records the modules whose code they bring."""

    def __init__(self):
        self.syms, self.objs, self.mods = {}, {}, set()

    def __call__(self, x):
        t = type(x)
        if x is None or t in (bool, int, float, str, bytes, complex):
            return (t.__name__, x)
        if isinstance(x, enum.Enum):
            return ("enum", qualname(t), x.name)
        if t in (tuple, list):
            return (t.__name__, tuple(self(e) for e in x))
        if t is dict:
            return ("dict", tuple(sorted((repr(self(k)), self(v)) for k, v in x.items())))
        if t in (set, frozenset):
            return (t.__name__, tuple(sorted(repr(self(e)) for e in x)))
        if isinstance(x, type):
            self.mods.add(x.__module__)
            return ("type", qualname(x))
        if isinstance(x, SymInt):
            n = self.syms.setdefault(id(x), len(self.syms))
            return ("sym", n, x.width, x.divisibility, x.symbol)
        if t.__module__ == "torch" and t.__name__ in ("dtype", "device"):
            return (t.__name__, str(x))
        if t.__module__ == "cuda.bindings.driver" and t.__name__ == "CUstream":
            return ("CUstream", int(x))
        if isinstance(x, types.MethodType):
            return ("method", self(x.__func__), self(x.__self__))
        if isinstance(x, types.FunctionType):
            self.mods.add(x.__module__)
            cells = tuple(c.cell_contents for c in x.__closure__ or ())
            return ("fn", x.__module__, x.__qualname__, self(x.__defaults__), self(x.__kwdefaults__), self(cells))
        if isinstance(x, functools.partial):
            return ("partial", self(x.func), self(x.args), self(x.keywords))
        if isinstance(x, types.ModuleType):
            self.mods.add(x.__name__)
            return ("module", x.__name__)
        if id(x) in self.objs:
            return ("ref", self.objs[id(x)])
        if not hasattr(x, "__dict__") or t.__module__.split(".")[0] in ("torch", "numpy") or "._mlir" in t.__module__:
            raise Unkeyable(qualname(t))
        self.objs[id(x)] = len(self.objs)
        self.mods.add(t.__module__)
        return ("obj", qualname(t), self(dict(vars(x))))


@functools.cache
def redirects():
    """module -> the overlay file the source-import hook executes instead of the root copy."""
    raw = os.environ.get("ARIA_SOURCE_IMPORT_EXPECTED_B64")
    if not raw:
        return {}
    exp = json.loads(base64.b64decode(raw))
    return {r["module"]: os.path.join(o["root"], r["path"]) for o in exp.get("overlays", []) for r in o["redirect"]}


@functools.cache
def module_file(name):
    """(source file or None, package dirs) of a module, found on disk without importing it; None when not found."""
    m = sys.modules.get(name)
    if m is not None and getattr(m, "__file__", None):
        return m.__file__, tuple(getattr(m, "__path__", ()))
    parent, _, leaf = name.rpartition(".")
    up = module_file(parent) if parent else (None, tuple(sys.path))
    for d in up[1] if up else ():
        base = os.path.join(d or ".", leaf)
        if os.path.isfile(os.path.join(base, "__init__.py")):
            return os.path.join(base, "__init__.py"), (base,)
        for suffix in [".py"] + importlib.machinery.EXTENSION_SUFFIXES:
            if os.path.isfile(base + suffix):
                return base + suffix, ()
        if os.path.isdir(base):
            return None, (base,)
    return None


@functools.cache
def module_facts(name):
    """(content id, imported module names, env-like names) of one module's source."""
    f = module_file(name)
    if f is None or f[0] is None or f[0].startswith(STDLIB):
        return None
    path = redirects().get(name, f[0])
    src = Path(path).read_bytes()
    cid = hashlib.sha256(src).hexdigest()
    if not path.endswith(".py"):
        return cid, (), ()
    with warnings.catch_warnings():  # (invalid escapes in some docstrings)
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(src)
    pkg = name if f[0].endswith("__init__.py") else name.rpartition(".")[0]
    imports, envs = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = pkg.split(".")[: len(pkg.split(".")) - node.level + 1]
                base = ".".join(up + ([base] if base else []))
            imports.add(base)
            imports.update(f"{base}.{a.name}" for a in node.names if a.name != "*")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and ENV_NAME.fullmatch(node.value):
            envs.add(node.value)
    return cid, tuple(sorted(i for i in imports if i)), tuple(sorted(envs))


@functools.cache
def dists():
    return importlib.metadata.packages_distributions()


@functools.cache
def closure(name):
    """sha256 of a module's code closure: its own content, then the static import closure inside sglang (content and the
    values of the env names each module spells); other packages it reaches count by their installed versions."""
    seen, todo, envs, ext = {}, [name], set(), set()
    while todo:
        n = todo.pop()
        top = n.split(".")[0]
        if n in seen or top in NOT_FOLLOWED:
            continue
        if top != "sglang" and n != name:
            ext.add(top)
            continue
        facts = module_facts(n)
        seen[n] = facts and facts[0]
        if facts:
            todo += facts[1]
            envs.update(facts[2])
    vers = {t: sorted(f"{d}=={importlib.metadata.version(d)}" for d in set(dists().get(t, ()))) for t in sorted(ext)}
    env = {k: os.environ.get(k) for k in sorted(envs)}
    return hashlib.sha256(json.dumps([sorted(seen.items()), vers, env]).encode()).hexdigest()


@functools.cache
def toolchain():
    out = {}
    for d in TOOLCHAIN:
        try:
            out[d] = importlib.metadata.version(d)
        except importlib.metadata.PackageNotFoundError:
            pass
    return [sys.version, out, sorted((k, v) for k, v in os.environ.items() if k.startswith("CUTE_DSL_"))]


def device():
    import torch

    i = torch.cuda.current_device()
    p = torch.cuda.get_device_properties(i)
    return [torch.cuda.get_device_capability(i), p.name, p.multi_processor_count]


def instance_key(func, args, kwargs):
    fp = Fingerprint()
    body = fp([func, args, kwargs])
    mods = sorted(m for m in fp.mods if m.split(".")[0] not in NOT_FOLLOWED)
    blob = json.dumps([FORMAT, body, [(m, closure(m)) for m in mods], toolchain(), device()], default=repr)
    return hashlib.sha256(blob.encode()).hexdigest()


def owner(func):
    """The object whose attributes the trace may set (the kernel instance), or None."""
    if isinstance(func, types.MethodType):
        return func.__self__
    return None if isinstance(func, types.FunctionType) else func


def say(what, msg):
    STATS[what] += 1
    if what != "load" or STATS["load"] in (1, 10, 100) or STATS["load"] % 500 == 0:
        print(f"K31 CUTE_AOT {what} {msg} (load {STATS['load']} store {STATS['store']} skip {STATS['skip']}) pid={os.getpid()}",
              file=sys.stderr, flush=True)


def load(key, obj):
    meta = pickle.loads((DIR / f"{key}.meta").read_bytes())
    fn = cutlass.runtime.load_module(str(DIR / f"{key}.o"), enable_tvm_ffi=meta["tvm_ffi"])[meta["prefix"]]
    for k, v in meta["trace_state"].items():
        setattr(obj, k, v)
    return fn


def attr_fingerprints(obj):
    """name -> (fingerprint or None when unkeyable, value) of a kernel object's attributes."""
    out = {}
    for k, v in vars(obj).items():
        try:
            out[k] = (Fingerprint()(v), v)
        except Unkeyable:
            out[k] = (None, v)
    return out


def store(key, fn, obj, before):
    """Export a fresh instance; -> None or the reason it is not stored."""
    tvm_ffi = qualname(type(fn)) == TVM_FFI_FN
    if not tvm_ffi and type(fn) is not CudaDialectJitCompiledFunction:
        return f"compiled type {qualname(type(fn))}"
    if fn.execution_args.has_pointer_address_arg_specs:
        return "pointer-address arguments"
    if not tvm_ffi and fn.total_added_arguments:
        return "workspace arguments"
    state = {}
    if obj is not None:  # attributes the trace added or changed (host code may read them after compile)
        after = attr_fingerprints(obj)
        if set(before) - set(after):
            return "the trace removed kernel attributes"
        state = {k: v for k, (f, v) in after.items()
                 if k not in before or (f != before[k][0] if f is not None else v is not before[k][1])}
    meta = pickle.dumps(dict(prefix=f"k31aot_{key[:24]}", tvm_ffi=tvm_ffi, trace_state=state))
    DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        if tvm_ffi:
            fn.export_to_c(f"{tmp}/m.o", function_name=f"k31aot_{key[:24]}")
        else:  # the object alone (dump_to_object): the loader needs no C header
            Path(f"{tmp}/m.o").write_bytes(fn.dump_to_object(f"k31aot_{key[:24]}"))
        Path(f"{tmp}/m.meta").write_bytes(meta)
        os.replace(f"{tmp}/m.o", DIR / f"{key}.o")
        os.replace(f"{tmp}/m.meta", DIR / f"{key}.meta")
    return None


class AotCompile:
    """``cute.compile`` with the stored-instance lookup in front (same call contract)."""

    def __init__(self, inner):
        self.inner = inner

    def __getitem__(self, options):
        return self.inner[options]

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, func, *args, **kwargs):
        t0 = time.perf_counter()
        obj = owner(func)
        name = qualname(type(obj)) if obj is not None else f"{func.__module__}.{func.__qualname__}"
        try:
            key = instance_key(func, args, kwargs)
        except Unkeyable as e:
            say("skip", f"{name}: unkeyable {e}")
            return self.inner(func, *args, **kwargs)
        if (DIR / f"{key}.meta").exists():
            fn = load(key, obj)
            say("load", f"{name} {key[:16]} {1e3 * (time.perf_counter() - t0):.1f} ms")
            return fn
        before = {} if obj is None else attr_fingerprints(obj)
        fn = self.inner(func, *args, **kwargs)
        t1 = time.perf_counter()
        try:
            why = store(key, fn, obj, before)
        except Exception as e:  # the export is the cold path's extra; a failure leaves the instance uncached, never wrong
            why = f"export failed: {type(e).__name__}: {e}"
        if why:
            say("skip", f"{name}: {why}")
        else:
            say("store", f"{name} {key[:16]} compile {t1 - t0:.2f} s export {time.perf_counter() - t1:.2f} s")
        return fn


if not isinstance(cute.compile, AotCompile):
    cute.compile = AotCompile(cute.compile)
