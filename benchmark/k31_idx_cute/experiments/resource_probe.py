"""Cluster-only CuTe resource probe; no timing or profiler collection.

Run beside cutedsl_prefill_indexer.py, for example:
  python resource_probe.py --out /cluster/task/resource-probe
It launches a small scorer once per variant to materialize nested JIT artifacts.
All PTX, CUBIN and SASS files remain in --out on the cluster.
"""

import argparse
import collections
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def emit(**obj):
    print(json.dumps(obj, sort_keys=True), flush=True)


def checked(result):
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(str(status))
    return values[0] if len(values) == 1 else values


def resource_attributes(cubin, driver):
    library = checked(driver.cuLibraryLoadData(cubin, None, None, 0, None, None, 0))
    rows = []
    try:
        count = checked(driver.cuLibraryGetKernelCount(library))
        kernels = checked(driver.cuLibraryEnumerateKernels(count, library))
        for kernel in kernels:
            function = checked(driver.cuKernelGetFunction(kernel))
            row = {}
            try:
                name = checked(driver.cuKernelGetName(kernel))
                row["name"] = name.decode() if isinstance(name, bytes) else str(name)
            except Exception as exc:
                row["name_error"] = str(exc)
            for attr in (
                "NUM_REGS", "LOCAL_SIZE_BYTES", "SHARED_SIZE_BYTES",
                "MAX_DYNAMIC_SHARED_SIZE_BYTES", "MAX_THREADS_PER_BLOCK",
            ):
                try:
                    kind = getattr(driver.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + attr)
                    row[attr.lower()] = int(checked(driver.cuFuncGetAttribute(kind, function)))
                except Exception as exc:
                    row[attr.lower() + "_error"] = str(exc)
            rows.append(row)
    finally:
        checked(driver.cuLibraryUnload(library))
    return rows


def run_dump(command, output):
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    output.write_text(result.stdout)
    output.with_suffix(output.suffix + ".err").write_text(result.stderr)
    return {"returncode": result.returncode, "path": str(output)}


def instruction_counts(text, kind):
    text = re.sub(r"//[^\n]*", "", text)
    if kind == "sass":
        # Count static disassembled instructions, not dynamic executions/cycles.
        ops = re.findall(
            r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:@!?[A-Z]+\d+\s+)?([A-Z][A-Z0-9_.]*)\b",
            text, flags=re.MULTILINE,
        )
    else:
        # Select the arithmetic/memory families relevant to this experiment.
        ops = re.findall(
            r"(?<![\w.])(?:abs|add|fma|mul|ld|st|red|match|vote|setmaxnreg)"
            r"\.[a-zA-Z0-9_.]+(?=\s)", text,
        )
    return dict(sorted(collections.Counter(ops).items()))


def save_artifacts(compiled, output, label):
    saved = []
    diagnostic = {"type": type(compiled).__qualname__}
    try:
        diagnostic["class_source"] = inspect.getfile(type(compiled))
    except Exception as exc:
        diagnostic["class_source_error"] = str(exc)
    try:
        diagnostic["fields"] = {k: type(v).__qualname__ for k, v in vars(compiled).items()}
    except Exception:
        pass
    try:
        artifacts = compiled.artifacts
        diagnostic["artifacts_type"] = type(artifacts).__qualname__
    except Exception as exc:
        diagnostic["artifacts_error"] = str(exc)
        return saved, diagnostic
    for name, suffix in (("CUBIN", ".cubin"), ("PTX", ".ptx")):
        try:
            blob = getattr(artifacts, name)
            if blob is None:
                diagnostic[name] = None
                continue
            path = output / (label + suffix)
            if isinstance(blob, str):
                if suffix == ".ptx":
                    path.write_text(blob.rstrip("\x00"))
                else:
                    # Do not silently stringify an unknown binary representation.
                    source = Path(blob)
                    if not source.is_file():
                        raise TypeError("CUBIN artifact is a string but not a file")
                    shutil.copyfile(source, path)
            else:
                path.write_bytes(bytes(blob))
            saved.append(path)
            diagnostic[name] = {"path": str(path), "bytes": path.stat().st_size}
        except Exception as exc:
            diagnostic[name + "_error"] = str(exc)
    return saved, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--module", type=Path,
                        default=Path(__file__).with_name("cutedsl_prefill_indexer.py"))
    parser.add_argument("--arms", nargs="+", choices=("scalar", "packed"),
                        default=("scalar", "packed"))
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dump_dir = output / "dsl"
    dump_dir.mkdir(exist_ok=True)
    # Set before importing CuTe: some DSL settings are read at import time.
    os.environ["IDX_CUTE_BQ"] = "8"
    os.environ["IDX_CUTE_REGS"] = "0"
    os.environ["IDX_HIST_AGG"] = "1"
    os.environ["CUTE_DSL_KEEP_PTX"] = "1"
    os.environ["CUTE_DSL_KEEP_CUBIN"] = "1"
    os.environ["CUTE_DSL_DUMP_DIR"] = str(dump_dir)

    import torch
    import cutlass.cute as cute
    import cuda.bindings.driver as driver

    # The target's _compiled() remains intact; add artifact retention in this
    # isolated probe process before importing the target module.
    original_compile = cute.compile
    compiled_objects = []

    def retaining_compile(*pos, **kwargs):
        options = kwargs.get("options", "")
        if not isinstance(options, str):
            raise TypeError("probe expects string CuTe compile options")
        if "--keep-cubin" not in options:
            options += " --keep-cubin"
        kwargs["options"] = options
        compiled = original_compile(*pos, **kwargs)
        compiled_objects.append(compiled)
        return compiled

    cute.compile = retaining_compile
    spec = importlib.util.spec_from_file_location("idx_cute_resource_target", args.module)
    target = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = target
    spec.loader.exec_module(target)
    props = torch.cuda.get_device_properties(0)
    ctas = props.multi_processor_count
    emit(part="device", device=props.name, ctas=ctas, bq=target.BQ,
         hist_agg=target.HIST_AGG, output=str(output), mode="resource inspection only")

    torch.manual_seed(1210)
    q = torch.randn((8, 32, 128), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    keys = torch.randn((4096, 128), device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    scales = torch.ones((4096,), device="cuda", dtype=torch.float32)
    weights = torch.randn((8, 32), device="cuda", dtype=torch.float32)
    summaries = []
    cuobjdump = shutil.which("cuobjdump")
    for arm in args.arms:
        begin = len(compiled_objects)
        prior_files = {p: p.stat().st_mtime_ns for p in dump_dir.rglob("*") if p.is_file()}
        plan = target.ScorePlan([0] * 8, [4096] * 8, "cuda", packed=(arm == "packed"))
        plan.score(q, keys, scales, weights)
        torch.cuda.synchronize()
        actual = target._compiled(ctas, False, arm == "packed")
        objects = compiled_objects[begin:]
        if not any(obj is actual for obj in objects):
            objects.append(actual)
        row = {"arm": arm, "artifacts": [], "resources": [], "instructions": []}
        saved = []
        for i, obj in enumerate(objects):
            paths, diagnostic = save_artifacts(obj, output, f"{arm}-compiled-{i}")
            row["artifacts"].append(diagnostic)
            saved.extend(paths)
        # Nested JIT modules may own GPU artifacts while the outer FFI wrapper
        # reports no cudaLibrary_t. Retained DSL files cover that case.
        generated = [p for p in dump_dir.rglob("*") if p.is_file()
                     and p.suffix in (".cubin", ".ptx")
                     and prior_files.get(p) != p.stat().st_mtime_ns]
        for i, path in enumerate(sorted(generated)):
            copy = output / f"{arm}-dsl-{i}{path.suffix}"
            shutil.copyfile(path, copy)
            saved.append(copy)
        for path in saved:
            if path.suffix == ".ptx":
                row["instructions"].append({"path": str(path), "kind": "ptx",
                    "static_counts": instruction_counts(path.read_text(errors="replace"), "ptx")})
                continue
            entry = {"cubin": str(path)}
            try:
                entry["kernels"] = resource_attributes(path.read_bytes(), driver)
            except Exception as exc:
                entry["error"] = str(exc)
            if cuobjdump:
                entry["resource_dump"] = run_dump(
                    [cuobjdump, "--dump-resource-usage", str(path)], path.with_suffix(".resources.txt"))
                sass = path.with_suffix(".sass")
                entry["sass_dump"] = run_dump([cuobjdump, "--dump-sass", str(path)], sass)
                row["instructions"].append({"path": str(sass), "kind": "sass",
                    "static_counts": instruction_counts(sass.read_text(), "sass")})
            else:
                entry["sass_error"] = "cuobjdump not found in PATH"
            row["resources"].append(entry)
        summaries.append(row)
        (output / f"{arm}.json").write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
        emit(part="resources", **row)
    (output / "summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
