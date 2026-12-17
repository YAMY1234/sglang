#!/usr/bin/env python3
"""impchk.py FILE.py [FILE.py ...] (inside the item's container, image + overlay mounted, no GPU needed): try every
import statement in each FILE, including imports nested in functions, after applying its constant sys.path.insert
calls. `from X import a` passes if a is an attribute of X or an importable submodule X.a. Prints one OK / FAIL line per
import and IMPCHK PASS|FAIL n_fail; exit 0 only on PASS."""
import ast
import importlib
import os
import sys
import traceback

fails = 0
for path in sys.argv[1:]:
    tree = ast.parse(open(path).read(), path)
    consts = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try:
                consts[n.targets[0].id] = eval(compile(ast.Expression(n.value), path, "eval"), {"os": os}, dict(consts))
            except Exception:
                pass
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "insert"
                and ast.unparse(n.func.value) == "sys.path" and len(n.args) == 2):
            try:
                p = eval(compile(ast.Expression(n.args[1]), path, "eval"), {"os": os}, dict(consts))
                if isinstance(p, str) and p not in sys.path:
                    sys.path.insert(0, p)
            except Exception:
                pass
    seen = set()
    for n in ast.walk(tree):
        items = []
        if isinstance(n, ast.Import):
            items = [(a.name, None) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            items = [(n.module, a.name) for a in n.names if a.name != "*"]
        for mod, name in items:
            if (mod, name) in seen:
                continue
            seen.add((mod, name))
            tag = f"{mod}:{name}" if name else mod
            try:
                m = importlib.import_module(mod)
                if name and not hasattr(m, name):
                    importlib.import_module(f"{mod}.{name}")
                print(f"OK   {os.path.basename(path)} {tag}", flush=True)
            except BaseException as e:
                fails += 1
                print(f"FAIL {os.path.basename(path)} {tag}: {type(e).__name__}: {str(e)[:300]}", flush=True)
                if os.environ.get("IMPCHK_TB"):
                    traceback.print_exc()
print(f"IMPCHK {'PASS' if fails == 0 else 'FAIL'} {fails}", flush=True)
sys.exit(0 if fails == 0 else 1)
