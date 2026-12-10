"""Stage the final harness and repository kernels flat; no CUDA imports/work."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


HARNESS = (
    "bench.py", "capture_check.py", "capture_all.py", "capture_sample.py",
    "public_api_check.py", "vllm_adapter.py", "final_lhr.py", "final_rhea.py",
)
KERNELS = (
    "cutedsl_prefill_indexer.py", "cute_indexer_select.py",
    "cute_indexer_select_fast.py", "cute_indexer_select_packedcmp.py",
    "cute_indexer_select_threshold.py", "cute_indexer_boundary.py",
    "cute_indexer_fallback.py", "cute_indexer_output.py", "cute_prefill_pipeline.py",
)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=here.parents[1])
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    repo, dest = args.repo_root.resolve(), args.dest.resolve()
    dsa = repo / "python/sglang/kernels/ops/attention/dsa"
    files = [(here / name, Path(name)) for name in HARNESS]
    files += [(dsa / name, Path(name)) for name in KERNELS]
    files += [(path, path.relative_to(here)) for path in sorted((here / "record").rglob("*.py"))]
    missing = [str(source) for source, _ in files if not source.is_file()]
    if missing:
        parser.error("missing source files: " + ", ".join(missing))
    manifest = {}
    for source, relative in files:
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest[str(relative)] = {
            "source": str(source),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "bytes": target.stat().st_size,
        }
    (dest / "STAGED_SOURCES.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"staged": str(dest), "files": len(files),
                      "manifest": str(dest / "STAGED_SOURCES.json"), "gpu_work": False}))


if __name__ == "__main__":
    main()
