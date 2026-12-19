#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Craton Bolt on an AMD GPU host: setup, kernel-cache prewarm, GPU test
# suite, and the cross-engine benchmarks. Runs ON the AMD host from the root
# of an unpacked source tree (scripts/amd/push.sh puts it there).
#
#   scripts/amd/remote.sh <phase> [<phase> ...]
#
# Phases (run in the order given; `all` = setup build prewarm test bench report):
#   setup     check ROCm + GPU, install a Rust toolchain if missing
#   build     build the test binaries and (in parallel) the release benches
#   prewarm   compile the shipped PTX corpus into the hiprtc code-object cache
#   gate      hiprtc compile gate for the committed corpus (no GPU needed)
#   test      GPU suite (gpu-first tiering) + lib GPU tests + DuckDB diff tests
#   bench     docs/BENCHMARKS.md protocol at the published scale (10M / 50M)
#   scale     the same benches at 100M and 1B rows (BOLT_SCALES to change)
#   ext       build the DuckDB extension (needs ext/ from push.sh EXT_DIR), run its sqllogictests,
#             and GPU-vs-DuckDB-CPU-vs-Polars at EXT_SCALES (default "1e8 1e9")
#   compute   heavy-arithmetic benches (c1-c6) at COMPUTE_ROWS (default 1e9), one engine per process
#   report    summarize logs + criterion estimates into $OUT/REPORT.md
#
# Environment:
#   OUT            results dir (default ~/bolt-amd-results/<UTC stamp>; reused if set)
#   GPU            HIP device ordinal to use (default 0 → HIP_VISIBLE_DEVICES=0)
#   BOLT_SCALES    space list of row counts for `scale` (default "1e8 1e9")
#   BENCH_SECS     criterion window for `bench` (default 20, the published protocol)
#   TEST_TIMEOUT   per-test-binary timeout in seconds (default 1800)
#   OFFLINE=1      build with `--offline` against a shipped vendor/ directory

set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${OUT:-$HOME/bolt-amd-results/$STAMP}"
mkdir -p "$OUT"
export HIP_VISIBLE_DEVICES="${GPU:-0}"
export CARGO_TERM_COLOR=never
FEAT_TEST="hip,storage"
FEAT_BENCH="hip,storage,reference-benches"
CARGO_FLAGS=(--no-default-features)
[ "${OFFLINE:-0}" = "1" ] && CARGO_FLAGS+=(--offline)
TEST_TIMEOUT="${TEST_TIMEOUT:-1800}"
# Release-bench and test builds use separate target dirs so they build in parallel.
TEST_TARGET="$ROOT/target"
BENCH_TARGET="$ROOT/target-bench"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$OUT/run.log"; }

source "$HOME/.cargo/env" 2>/dev/null || true

rocm_lib_dir() {
    for d in "${ROCM_PATH:-}" /opt/rocm /opt/rocm-*; do
        [ -n "$d" ] && [ -e "$d/lib/libamdhip64.so" ] && { echo "$d/lib"; return; }
    done
}

phase_setup() {
    log "== setup"
    {
        echo "# host"; uname -a; echo; lscpu | head -20; echo; free -g; echo
        echo "# ROCm"; cat /opt/rocm/.info/version 2>/dev/null; ls -d /opt/rocm* 2>/dev/null
        command -v rocminfo && rocminfo 2>/dev/null | grep -E "Marketing Name|Name:\s+gfx|Compute Unit|Wavefront Size" | head -40
        command -v rocm-smi && rocm-smi --showproductname --showmeminfo vram --showdriverversion 2>/dev/null
        command -v amd-smi && amd-smi static --asic --vram 2>/dev/null | head -60
    } > "$OUT/hardware.txt" 2>&1
    local lib; lib="$(rocm_lib_dir)"
    if [ -z "$lib" ]; then
        log "ERROR: libamdhip64.so not found under \$ROCM_PATH or /opt/rocm*. Set ROCM_PATH or BOLT_HIP_LIB."
    else
        log "ROCm libs: $lib"
        [ -e "$lib/libhiprtc.so" ] || log "WARNING: $lib/libhiprtc.so missing (needed to compile kernels)"
    fi
    if ! command -v cargo >/dev/null; then
        if [ -f "$ROOT/offline/rust.tar.xz" ]; then
            log "installing Rust from the shipped offline bundle"
            mkdir -p /tmp/rust-inst && tar -xJf "$ROOT/offline/rust.tar.xz" -C /tmp/rust-inst
            (cd /tmp/rust-inst/rust-*/ && ./install.sh --prefix="$HOME/.local/rust" >/dev/null)
            export PATH="$HOME/.local/rust/bin:$PATH"
            echo 'export PATH="$HOME/.local/rust/bin:$PATH"' > "$HOME/.cargo-env-bolt"
        else
            log "installing Rust with rustup"
            curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null
            source "$HOME/.cargo/env"
        fi
    fi
    command -v cc >/dev/null || log "WARNING: no C compiler (cc); DuckDB/zstd builds need gcc/g++"
    command -v c++ >/dev/null || log "WARNING: no C++ compiler (c++); the bundled DuckDB build needs it"
    { cargo --version; rustc --version; } | tee -a "$OUT/run.log"
    if [ "${OFFLINE:-0}" = "1" ] && [ -d "$ROOT/vendor" ]; then
        mkdir -p .cargo
        grep -q vendored-sources .cargo/config.toml 2>/dev/null || cat >> .cargo/config.toml <<'EOF'

[source.crates-io]
replace-with = "vendored-sources"

[source.vendored-sources]
directory = "vendor"
EOF
    fi
    log "hardware summary in $OUT/hardware.txt"
}

phase_build() {
    log "== build (tests: debug, target/; benches: release, target-bench/)"
    ( CARGO_TARGET_DIR="$BENCH_TARGET" cargo bench "${CARGO_FLAGS[@]}" --features "$FEAT_BENCH" \
        --bench olap_benchmarks --bench compute_benchmarks --bench query_benchmarks \
        --bench scaling_benchmarks --no-run > "$OUT/build_bench.log" 2>&1; echo "bench build exit $?" >> "$OUT/build_bench.log" ) &
    local bench_pid=$!
    CARGO_TARGET_DIR="$TEST_TARGET" cargo test "${CARGO_FLAGS[@]}" --features "$FEAT_TEST" --lib --tests --no-run \
        > "$OUT/build_test.log" 2>&1
    log "test build exit $? (log: build_test.log)"
    CARGO_TARGET_DIR="$TEST_TARGET" cargo test "${CARGO_FLAGS[@]}" --features "$FEAT_TEST,reference-tests" \
        --test diff_duckdb --test diff_duckdb_semantics --test sql_proptest --no-run >> "$OUT/build_test.log" 2>&1
    log "reference-test build exit $?"
    wait "$bench_pid"
    log "$(tail -1 "$OUT/build_bench.log")"
}

phase_gate() {
    log "== hiprtc compile gate"
    local arch; arch="$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | head -1)"
    BOLT_HIP_CACHE_DIR=off BOLT_HIPRTC_TEST_ARCHS="${arch:-gfx942}" CARGO_TARGET_DIR="$TEST_TARGET" \
        cargo test "${CARGO_FLAGS[@]}" --features "$FEAT_TEST" --lib hiprtc_compiles_committed_corpus -- --nocapture \
        > "$OUT/gate.log" 2>&1
    log "gate: $(grep -E '^test result' "$OUT/gate.log" | tail -1)"
}

phase_prewarm() {
    log "== prewarm hiprtc code-object cache from scripts/amd/ptx_corpus_full.tar.gz"
    # Every distinct module a full GPU test run generates (harvested with
    # BOLT_PTX_DUMP_DIR on the CUDA reference machine; PTX is device-independent).
    local dir="$OUT/ptx_corpus_full"
    rm -rf "$dir"
    tar -xzf "$ROOT/scripts/amd/ptx_corpus_full.tar.gz" -C "$OUT" 2>/dev/null || dir="$ROOT/tests/ptx_corpus"
    # hiprtc serialises compiles inside one process: run one shard per core.
    local lib; lib="$(ls -t "$TEST_TARGET"/debug/deps/craton_bolt-* | grep -v '\.d$' | head -1)"
    local n; n="$(nproc)"; [ "$n" -gt 64 ] && n=64
    local t0; t0="$(date +%s)"
    mkdir -p "$OUT/prewarm"
    for i in $(seq 0 $((n - 1))); do
        BOLT_HIP_PREWARM_DIR="$dir" BOLT_HIP_PREWARM_SHARD="$i/$n" \
            "$lib" hiprtc_prewarm_cache --nocapture > "$OUT/prewarm/shard_$i.log" 2>&1 &
    done
    wait
    cat "$OUT"/prewarm/shard_*.log > "$OUT/prewarm.log"
    log "prewarm: $(grep -l 'test result: ok' "$OUT"/prewarm/shard_*.log | wc -l)/$n shards ok, $(grep -l 'FAILED' "$OUT"/prewarm/shard_*.log | wc -l) failed, $(( $(date +%s) - t0 ))s"
}

run_bin() { # name exe args...
    local name="$1"; shift
    log "   $name"
    timeout --signal=KILL "$TEST_TIMEOUT" "$@" > "$OUT/test_$name.log" 2>&1
    local rc=$?
    [ $rc -eq 137 ] && echo "TIMEOUT after ${TEST_TIMEOUT}s (killed)" >> "$OUT/test_$name.log"
    echo "exit $rc" >> "$OUT/test_$name.log"
}

gpu_count() {
    local n
    n="$(rocminfo 2>/dev/null | grep -cE '^\s*Device Type:\s*GPU')"
    [ "${n:-0}" -gt 0 ] && echo "$n" || echo 1
}

phase_test() {
    # Test binaries run one per GPU in parallel (each binary is still
    # single-threaded inside), up to TEST_GPUS devices (default: all).
    local ngpu="${TEST_GPUS:-$(gpu_count)}"
    log "== GPU test suite (BOLT_TIER_POLICY=gpu-first, ${TEST_TIMEOUT}s timeout per binary, $ngpu GPU(s) in parallel)"
    export BOLT_TIER_POLICY=gpu-first
    local deps="$TEST_TARGET/debug/deps"
    local jobs=() slot=0
    for src in tests/*.rs; do
        local name; name="$(basename "$src" .rs)"
        case "$name" in flight_e2e|substrait_e2e|diff_duckdb|diff_duckdb_semantics|sql_proptest) continue ;; esac
        local exe; exe="$(ls -t "$deps/$name"-* 2>/dev/null | grep -v '\.d$' | head -1)"
        [ -n "$exe" ] && [ -x "$exe" ] || continue
        if [ "$ngpu" -le 1 ]; then
            run_bin "$name" "$exe" --include-ignored --test-threads=1
        else
            while [ "$(jobs -rp | wc -l)" -ge "$ngpu" ]; do wait -n; done
            HIP_VISIBLE_DEVICES="$slot" run_bin "$name" "$exe" --include-ignored --test-threads=1 &
            slot=$(( (slot + 1) % ngpu ))
        fi
    done
    wait
    local lib; lib="$(ls -t "$deps"/craton_bolt-* | grep -v '\.d$' | head -1)"
    run_bin lib_host "$lib" --test-threads=1
    BOLT_BENCH_GPU=1 run_bin lib_gpu "$lib" --ignored --test-threads=1
    unset BOLT_TIER_POLICY
    log "== DuckDB differential tests (default tiering, as in CI)"
    CARGO_TARGET_DIR="$TEST_TARGET" timeout "$TEST_TIMEOUT" cargo test "${CARGO_FLAGS[@]}" --features "$FEAT_TEST,reference-tests" \
        --test diff_duckdb --test diff_duckdb_semantics --test sql_proptest -- --include-ignored --test-threads=1 \
        > "$OUT/test_reference.log" 2>&1
    log "reference tests exit $?"
    python3 scripts/amd/summarize.py tests "$OUT" | tee "$OUT/tests_summary.md" | tail -30
}

bench_run() { # label bench env...
    local label="$1" bench="$2"; shift 2
    log "   $label"
    env "$@" BOLT_BENCH_GPU=1 CARGO_TARGET_DIR="$BENCH_TARGET" \
        cargo bench "${CARGO_FLAGS[@]}" --features "$FEAT_BENCH" --bench "$bench" -- --noplot \
        > "$OUT/bench_$label.log" 2>&1
    echo "exit $?" >> "$OUT/bench_$label.log"
    # Keep this run's criterion estimates apart from the next run of the same bench.
    mkdir -p "$OUT/criterion/$label"
    cp -r "$BENCH_TARGET/criterion/." "$OUT/criterion/$label/" 2>/dev/null
    rm -rf "$BENCH_TARGET/criterion"
    # The manifest helper writes under <crate>/target/bench-manifests.
    mv "$ROOT"/target/bench-manifests/*.json "$OUT/criterion/$label/" 2>/dev/null
}

phase_bench() {
    log "== benchmarks at the published scale (docs/BENCHMARKS.md protocol)"
    local secs="${BENCH_SECS:-20}"
    bench_run olap_10M olap_benchmarks BOLT_BENCH_SECS="$secs"
    bench_run compute_10M compute_benchmarks BOLT_BENCH_SECS="$secs"
    bench_run query_50M query_benchmarks BOLT_BENCH_SECS="$secs"
    bench_run scaling_default scaling_benchmarks
    python3 scripts/amd/summarize.py bench "$OUT" | tee "$OUT/bench_summary.md" | tail -40
}

phase_scale() {
    log "== large-scale benchmarks: ${BOLT_SCALES:-1e8 1e9} rows, one engine per process"
    for n in ${BOLT_SCALES:-1e8 1e9}; do
        for eng in bolt duckdb polars; do
            bench_run "olap_${n}_$eng" olap_benchmarks BOLT_OLAP_ROWS="$n" BOLT_BENCH_ENGINES="$eng" \
                BOLT_BENCH_SAMPLES=10 BOLT_BENCH_SECS=10
            bench_run "compute_${n}_$eng" compute_benchmarks BOLT_COMPUTE_ROWS="$n" BOLT_BENCH_ENGINES="$eng" \
                BOLT_BENCH_SAMPLES=10 BOLT_BENCH_SECS=10
        done
    done
    bench_run scaling_big scaling_benchmarks \
        BOLT_SCALING_ROWS=1000000,10000000,100000000,1000000000
    python3 scripts/amd/summarize.py bench "$OUT" | tee "$OUT/bench_summary.md" | tail -60
}

phase_ext() {
    log "== DuckDB extension: build, sqllogictests, GPU vs DuckDB CPU vs Polars"
    local EXT_SRC="$ROOT/ext" VENV="$HOME/bolt-ext-venv" X="$OUT/ext"
    [ -d "$EXT_SRC" ] || { log "no ext/ tree: push with EXT_DIR=<duckdb-bolt-extension checkout>"; return 1; }
    mkdir -p "$X"
    if ! "$VENV/bin/python" -c 'import duckdb, polars, duckdb_sqllogictest' 2>/dev/null; then
        if [ ! -x "$VENV/bin/pip" ]; then
            rm -rf "$VENV"
            if ! python3 -m venv "$VENV" >/dev/null 2>&1; then
                # no python3-venv package: venv without pip, then bootstrap pip from pypa
                rm -rf "$VENV"; python3 -m venv --without-pip "$VENV" || { log "python3 -m venv failed"; return 1; }
                curl -fsSL https://bootstrap.pypa.io/get-pip.py | "$VENV/bin/python" - -q >> "$X/pip.log" 2>&1                     || { log "pip bootstrap failed (apt install python3-venv)"; return 1; }
            fi
        fi
        ( cd "$HOME" && GIT_TERMINAL_PROMPT=0 timeout 1200 "$VENV/bin/pip" install -q duckdb==2.0.0 polars pyarrow numpy             "git+https://github.com/duckdb/duckdb-sqllogictest-python@2ac8dbc012ddbd96a57dca37784fd8ee3c0eb021"             >> "$X/pip.log" 2>&1 ) || { log "pip install failed, see ext/pip.log"; return 1; }
    fi
    ( cd "$EXT_SRC" && CARGO_TARGET_DIR="$ROOT/target-ext" DUCKDB_EXTENSION_NAME=bolt         DUCKDB_EXTENSION_MIN_DUCKDB_VERSION=v2.0.0 cargo build --release -p duckdb-bolt-extension         --no-default-features --features hip --config "patch.crates-io.craton-bolt.path='$ROOT'" )         > "$X/build.log" 2>&1
    log "extension build exit $? (log: ext/build.log)"
    local lib="$ROOT/target-ext/release/libbolt.so" ext="$X/bolt.duckdb_extension"
    [ -f "$lib" ] || { log "no libbolt.so, see ext/build.log"; return 1; }
    PYTHON="$VENV/bin/python" bash scripts/amd/pack_ext.sh "$EXT_SRC" "$lib" "$ext" >> "$X/build.log" 2>&1
    export LD_LIBRARY_PATH="$(rocm_lib_dir):${LD_LIBRARY_PATH:-}"
    "$VENV/bin/python" - > "$X/smoke.txt" 2>&1 <<PY
import duckdb
c = duckdb.connect(config={"allow_unsigned_extensions": "true"})
c.execute("LOAD '$ext'")
print(c.execute("select bolt_version()").fetchall())
print(c.execute("select * from bolt_devices()").fetchall())
print(c.execute("select backend from bolt_pool_stats()").fetchall())
PY
    cat "$X/smoke.txt" | tee -a "$OUT/run.log"
    : > "$X/sqllogic.txt"
    for t in "$EXT_SRC"/test/sql/*.test; do
        if (cd "$EXT_SRC" && timeout 900 "$VENV/bin/python" -m duckdb_sqllogictest --test-dir test/sql               --file-path "test/sql/$(basename "$t")" --external-extension "$ext") > "$X/sql_$(basename "$t").log" 2>&1            && grep -q SUCCESS "$X/sql_$(basename "$t").log"; then
            echo "PASS $(basename "$t")" >> "$X/sqllogic.txt"
        else
            echo "FAIL $(basename "$t")" >> "$X/sqllogic.txt"
        fi
    done
    tee -a "$OUT/run.log" < "$X/sqllogic.txt"
    local ram_kb; ram_kb=$(awk '/MemTotal/{print $2}' /proc/meminfo)
    for n in ${EXT_SCALES:-1e8 1e9}; do
        # ~100 B/row for table + Arrow copy for Polars, ~40 B/row for the DuckDB table alone
        local eng chunk=0
        eng=$(awk -v n="$n" -v kb="$ram_kb" 'BEGIN{b=kb*1024*0.7; if(n*100<b)print "bolt,duckdb,polars"; else if(n*40<b)print "bolt,duckdb"; else print "bolt"}')
        [ "$eng" = "bolt" ] && chunk=2e8
        log "ext bench rows=$n engines=$eng chunk=$chunk"
        timeout "${EXT_TIMEOUT:-7200}" "$VENV/bin/python" scripts/amd/ext_bench.py --ext "$ext" --rows "$n"             --engines "$eng" --chunk "$chunk" --reps "${EXT_REPS:-5}" --out "$X/ext_$n.json"             > "$X/bench_$n.log" 2>&1
        log "  exit $? (ext/bench_$n.log)"
        # DuckDB+Bolt ran but Polars did not fit beside the DuckDB table: run it alone (the table is
        # dropped once exported to Arrow, so the peak is two copies of the data)
        if [ "$eng" = "bolt,duckdb" ] && awk -v n="$n" -v kb="$ram_kb" 'BEGIN{exit !(n*80 < kb*1024*0.9)}'; then
            log "  Polars-only run at $n rows"
            timeout "${EXT_TIMEOUT:-7200}" "$VENV/bin/python" scripts/amd/ext_bench.py --ext "$ext" --rows "$n"                 --engines polars --reps "${EXT_REPS:-5}" --out "$X/ext_${n}_polars.json" > "$X/bench_${n}_polars.log" 2>&1
            log "  exit $? (ext/bench_${n}_polars.log)"
        fi
        # a bolt-only run is the only one that fits: add the CPU baselines on a row subset of the same data
        if [ "$eng" = "bolt" ]; then
            local sub; sub=$(awk -v kb="$ram_kb" 'BEGIN{printf "%d", kb*1024*0.5/100}')
            log "  CPU baselines on ${sub} rows (host RAM too small for $n)"
            timeout "${EXT_TIMEOUT:-7200}" "$VENV/bin/python" scripts/amd/ext_bench.py --ext "$ext" --rows "$sub"                 --engines bolt,duckdb,polars --reps "${EXT_REPS:-5}" --out "$X/ext_${n}_cpu_subset.json"                 > "$X/bench_${n}_subset.log" 2>&1
        fi
    done
    "$VENV/bin/python" scripts/amd/make_article.py report "$X" | tee "$X/ext_summary.md" | tail -60
}

phase_compute() {
    local n="${COMPUTE_ROWS:-1e9}"
    log "== heavy-arithmetic benchmark (compute_benchmarks c1-c6) at $n rows, one engine per process"
    CARGO_TARGET_DIR="$BENCH_TARGET" cargo bench "${CARGO_FLAGS[@]}" --features "$FEAT_BENCH"         --bench compute_benchmarks --no-run > "$OUT/build_compute.log" 2>&1
    log "compute build exit $?"
    for eng in bolt duckdb polars; do
        bench_run "compute_${n}_$eng" compute_benchmarks BOLT_COMPUTE_ROWS="$n" BOLT_BENCH_ENGINES="$eng"             BOLT_BENCH_SAMPLES=10 BOLT_BENCH_SECS="${BENCH_SECS:-10}"
    done
    python3 scripts/amd/summarize.py bench "$OUT" | tee "$OUT/bench_summary.md" | tail -40
}

phase_report() {
    log "== report"
    {
        echo "# Craton Bolt on AMD — run $STAMP"; echo
        echo '```'; git log -1 --format='%H %s' 2>/dev/null || cat COMMIT 2>/dev/null; echo '```'; echo
        echo '## Hardware'; echo '```'; cat "$OUT/hardware.txt" 2>/dev/null | head -60; echo '```'; echo
        [ -f "$OUT/tests_summary.md" ] && cat "$OUT/tests_summary.md"
        echo
        [ -f "$OUT/bench_summary.md" ] && cat "$OUT/bench_summary.md"
        [ -f "$OUT/ext/ext_summary.md" ] && cat "$OUT/ext/ext_summary.md"
    } > "$OUT/REPORT.md"
    log "report: $OUT/REPORT.md"
}

[ $# -eq 0 ] && set -- all
for p in "$@"; do
    case "$p" in
        all) phase_setup; phase_build; phase_prewarm; phase_test; phase_bench; phase_report ;;
        setup|build|gate|prewarm|test|bench|scale|compute|ext|report) "phase_$p" ;;
        *) echo "unknown phase $p" >&2; exit 2 ;;
    esac
done
log "done; results in $OUT"
