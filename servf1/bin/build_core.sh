#!/bin/bash
# SERVF1 (12-17): build Dynamo's _core.abi3.so (ai-dynamo-runtime: the frontend's Rust HTTP service and pipeline) from
# YAMY1234/dynamo@SHA inside the served sglang image, on a `gpool cpu` step (no GPUs). Rust 1.96.1, protoc 25.3, pip
# cmake + libclang; toolchain, source and target stay node-local; only the .so, its sha256, the checks and logs land on
# Lustre under $Y/servf1/so/<sha12>/.
#   build_core.sh SHA build  release build with the wheel's features (container/templates/wheel_builder.Dockerfile, non-media)
#                            + drop-in checks: NEEDED libs, Python surface of dynamo._core vs the image's, patch string
#   build_core.sh SHA test   cargo test -p dynamo-llm --lib backend:: (debug) in the root workspace
set -euo pipefail
SHA=${1:?full commit sha}
MODE=${2:-build}
Y=/lustre/fsw/coreai_comparch_inferencex/yangminl/q38fn-rubin-solis
OUT=$Y/servf1/so/${SHA:0:12}
W=/tmp/servf1-$MODE-$$
SITE=/opt/sglang/lib/python3.12/site-packages
FEATURES="kv-indexer,slot-tracker,select-service,mm-routing,ais-forward-pass,request-trace-s3,nvtx"
mkdir -p "$OUT" "$W"
export HOME=$W PIP_NO_CACHE_DIR=1  # the container has no home mount; keep caches node-local
LOG=$OUT/$MODE.log
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
say "START mode=$MODE host=$(hostname) cpus=$(nproc) jobs=${SERVF1_JOBS:-all} sha=$SHA work=$W"
say "disk $(df -h "$W" | tail -1 | tr -s ' ')"
say "mem $(free -g | awk '/Mem/{print $2 " GB total, " $7 " GB avail"}')"

export RUSTUP_HOME=$W/rustup CARGO_HOME=$W/cargo
curl -sSf https://sh.rustup.rs -o "$W/rustup-init.sh"
sh "$W/rustup-init.sh" -y --profile minimal --default-toolchain 1.96.1 --no-modify-path > "$W/rustup.log" 2>&1
export PATH=$CARGO_HOME/bin:$PATH
say "rust $(rustc --version)"

if python3 -m pip --version > /dev/null 2>&1; then
  python3 -m pip install -q --target "$W/py" cmake libclang > "$W/pip.log" 2>&1
else
  uv pip install -q --target "$W/py" --python python3 cmake libclang > "$W/pip.log" 2>&1
fi
export PATH=$W/py/cmake/data/bin:$PATH LIBCLANG_PATH=$W/py/clang/native
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
curl -sSfL -o "$W/protoc.zip" https://github.com/protocolbuffers/protobuf/releases/download/v25.3/protoc-25.3-linux-aarch_64.zip
python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$W/protoc.zip" "$W/protoc"
chmod +x "$W/protoc/bin/protoc"
export PROTOC=$W/protoc/bin/protoc
say "tools $(cmake --version | head -1); $($PROTOC --version); libclang $(ls $LIBCLANG_PATH | tr '\n' ' '); bindgen inc $BINDGEN_EXTRA_CLANG_ARGS"

curl -sSfL -o "$W/src.tgz" "https://codeload.github.com/YAMY1234/dynamo/tar.gz/$SHA"
mkdir -p "$W/src" && tar xzf "$W/src.tgz" -C "$W/src" --strip-components=1
say "source $(du -sh "$W/src" | cut -f1)"
export CARGO_BUILD_JOBS=${SERVF1_JOBS:-$(nproc)}

if [ "$MODE" = test ]; then
  cd "$W/src"
  export CARGO_TARGET_DIR=$W/target-test
  RC=0
  timeout 1500 cargo test --locked -p dynamo-llm --lib backend:: > "$W/test.log" 2>&1 || RC=$?
  grep -E '^test |^test result|^error|^failures|panicked' "$W/test.log" | tail -120 > "$OUT/test.summary" || true
  [ "$RC" = 0 ] || tail -80 "$W/test.log" >> "$OUT/test.summary"
  say "TEST rc=$RC $(grep -h '^test result' "$W/test.log" | tail -1)"
  rm -rf "$W"
  exit $RC
fi

cd "$W/src/lib/bindings/python"
export CARGO_TARGET_DIR=$W/target
say "cargo build start"
RC=0
timeout 2700 cargo build --release --locked --lib --features "$FEATURES" > "$W/cargo.log" 2>&1 || RC=$?
grep -E '^warning: (nixl-sys|nvtx-sys|turbojpeg-sys|aws-lc-sys)' "$W/cargo.log" | sort | uniq | head -8 >> "$LOG" || true
if [ "$RC" != 0 ]; then
  { grep -E '^error' -A14 "$W/cargo.log" | head -160; echo ----; tail -40 "$W/cargo.log"; } > "$OUT/build-fail.tail"
  say "BUILD FAIL rc=$RC (see $OUT/build-fail.tail)"
  exit 1
fi
say "cargo build done $(grep -h 'Finished' "$W/cargo.log" | tail -1)"
cp "$CARGO_TARGET_DIR/release/lib_core.so" "$OUT/_core.abi3.so.tmp"
mv "$OUT/_core.abi3.so.tmp" "$OUT/_core.abi3.so"
(cd "$OUT" && sha256sum _core.abi3.so > SHA256SUMS.tmp && mv SHA256SUMS.tmp SHA256SUMS)
say "SO $(cat "$OUT/SHA256SUMS") size $(stat -c %s "$OUT/_core.abi3.so")"
say "patch strings $(grep -c -a DYN_ENABLE_STREAM_END_ON_FINISH "$OUT/_core.abi3.so") (image .so: $(grep -c -a DYN_ENABLE_STREAM_END_ON_FINISH "$SITE/dynamo/_core.abi3.so" || true))"
readelf -d "$SITE/dynamo/_core.abi3.so" | awk '/NEEDED/{print $5}' | sort > "$OUT/needed.image"
readelf -d "$OUT/_core.abi3.so" | awk '/NEEDED/{print $5}' | sort > "$OUT/needed.new"
if diff "$OUT/needed.image" "$OUT/needed.new" > "$OUT/needed.diff"; then say "NEEDED same: $(tr '\n' ' ' < "$OUT/needed.new")"; else say "NEEDED differ: $(tr '\n' ' ' < "$OUT/needed.diff")"; fi
mkdir -p "$W/pkg"
cp -r "$SITE/dynamo" "$W/pkg/"
cp "$OUT/_core.abi3.so" "$W/pkg/dynamo/_core.abi3.so"
cat > "$W/surface.py" << 'PY'
import inspect, json, sys
import dynamo._core as c
import dynamo.llm  # the package's own imports of _core names
out = {}
for name, obj in sorted(vars(c).items()):
    if not name.startswith('__'):
        out[name] = sorted(a for a in dir(obj) if not a.startswith('__')) if inspect.isclass(obj) else type(obj).__name__
json.dump({'file': c.__file__, 'surface': out}, open(sys.argv[1], 'w'))
PY
(cd "$W" && python3 -s surface.py "$W/surface.image.json") > "$W/surface.image.log" 2>&1 || say "surface image FAILED: $(tail -2 "$W/surface.image.log" | tr '\n' ' ')"
(cd "$W" && PYTHONPATH=$W/pkg python3 -s surface.py "$W/surface.new.json") > "$W/surface.new.log" 2>&1 || say "surface new FAILED: $(tail -2 "$W/surface.new.log" | tr '\n' ' ')"
python3 - "$W/surface.image.json" "$W/surface.new.json" << 'PY' | tee -a "$LOG"
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
print('SURFACE files', a['file'], b['file'])
sa, sb = a['surface'], b['surface']
diff = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
print('SURFACE', 'same' if not diff else 'differ', len(sa), 'names', diff[:20])
PY
rm -rf "$W"
say "DONE"
