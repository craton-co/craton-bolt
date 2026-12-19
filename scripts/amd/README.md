# Running Craton Bolt on an AMD GPU host

Runbook for the first (and every later) run of the `hip` backend on AMD
hardware: the GPU test suite, the DuckDB differential tests, and the
cross-engine benchmarks of `docs/BENCHMARKS.md`, at the published scale and
at the scales a large-VRAM Instinct card allows. Background:
[`docs/AMD_GPU.md`](../../docs/AMD_GPU.md).

## Host prerequisites

* Linux x86_64 with ROCm 6.x or 7.x (`/opt/rocm/lib/libamdhip64.so` and
  `libhiprtc.so`; `rocminfo` lists the GPU). Set `ROCM_PATH` if it lives
  elsewhere.
* `gcc`/`g++` (the bundled DuckDB, zstd and parquet builds compile C/C++),
  `python3`, `tar`, `curl`.
* Rust is installed by `remote.sh setup` if missing (rustup, or the offline
  bundle).
* Disk: ~15 GB for two target directories. RAM: the 1e9-row benchmarks hold
  one engine's copy of a 32–36 GB table at a time.

## From the local machine

```bash
# 1. upload the tree and start everything (setup, build, prewarm, test, bench, report)
scripts/amd/push.sh user@HOST ~/.ssh/key.pem all

# 2. follow it
ssh -i ~/.ssh/key.pem user@HOST 'tail -f ~/bolt-amd-results/<stamp>/run.log'

# 3. the large-scale benches (100M and 1B rows), once 1 is done
scripts/amd/push.sh user@HOST ~/.ssh/key.pem scale     # or set BOLT_SCALES

# 4. bring the results home (logs, criterion estimates, manifests, REPORT.md)
scripts/amd/fetch.sh user@HOST ~/.ssh/key.pem latest
```

`push.sh` uploads the working tree (committed plus uncommitted files, no
build output) and runs `scripts/amd/remote.sh` under `nohup`, so a dropped
connection does not stop it. Without phases it only uploads.

No internet on the host? Run `scripts/amd/make_offline_bundle.sh` locally
first, then `OFFLINE=1 scripts/amd/push.sh …` ships vendored crates and a
Rust toolchain.

## Phases (`scripts/amd/remote.sh <phase>…` on the host)

| Phase | What | Typical time |
|---|---|---|
| `setup` | hardware summary → `hardware.txt`; ROCm check; Rust if missing | 1–2 min |
| `build` | debug test binaries and release bench binaries, in parallel | 5–15 min |
| `gate` | hiprtc compile of `tests/ptx_corpus/` for the detected gfx target | 1 min |
| `prewarm` | compiles all 778 modules a full test run generates into the code-object cache, one process per core | 1–3 min |
| `test` | every integration binary with `BOLT_TIER_POLICY=gpu-first`, one at a time with a timeout; lib tests (host, then GPU with `BOLT_BENCH_GPU=1`); DuckDB differential tests | 10–30 min |
| `bench` | `olap_benchmarks` (h2o q1–q5, 10M), `compute_benchmarks` (10M), `query_benchmarks` (50M), `scaling_benchmarks` — the published protocol | 25–35 min |
| `scale` | olap + compute at `BOLT_SCALES` (default `1e8 1e9`), one engine per process, 10 samples; scaling sweep to 1B | 30–60 min |
| `report` | `REPORT.md`: hardware, test table vs the CUDA baseline, benchmark tables | seconds |

`all` = `setup build prewarm test bench report`. Phases can be given in any
combination; `OUT=<dir>` reuses a results directory.

Short on time: `BENCH_SECS=5` cuts the measurement window of `bench`;
`BOLT_SCALES=1e9` runs only the big scale; `GPU=<n>` selects the device.

## Reading the results

* `tests_summary.md` — per test binary: passed / failed / ignored, and
  failures **not** in `baseline_failures.txt` (the tests that also fail on
  the CUDA reference machine). Anything listed there is AMD-specific.
  `TIMEOUT` means a binary was killed after `TEST_TIMEOUT` seconds — the
  signature of a kernel hang; rerun that binary alone with `BOLT_HIP_DUMP_DIR`
  set to capture the translated kernels.
* `bench_summary.md` — criterion medians per workload and engine, with Bolt's
  speed-up over the faster CPU engine.
* `criterion/<label>/` — raw criterion estimates and the reproducibility
  manifest (GPU model, gfx target, VRAM, driver, ROCm version) per bench run.

## When something fails

| Symptom | First check |
|---|---|
| `HIP_ERROR_LIBRARY_MISSING` | `ls $ROCM_PATH/lib/libamdhip64.so*`; set `BOLT_HIP_LIB` |
| `hiprtc failed to compile translated kernel …` | the log holds clang's diagnostics and the kernel name; `BOLT_HIP_DUMP_DIR=/tmp/k` writes the source |
| `could not detect the device's gfx target` | `BOLT_HIP_ARCH=gfx942` (from `rocminfo`) |
| wrong float results only | rerun with `BOLT_HIP_SAFE_FP_ATOMICS=1` |
| a test binary times out | kernel hang: note the binary/test, capture with `BOLT_HIP_DUMP_DIR`, continue with the other phases |

## DuckDB extension: GPU vs DuckDB CPU vs Polars (`ext` phase)

The extension checkout (`duckdb-bolt-extension`) ships next to the engine and is built against it
(`--no-default-features --features hip`, `craton-bolt` patched to the shipped tree):

```bash
EXT_DIR=/path/to/duckdb-bolt-extension scripts/amd/push.sh user@HOST KEY ext
EXT_SCALES="1e8 1e9 4e9" EXT_DIR=... scripts/amd/push.sh user@HOST KEY ext   # bigger tables
```

The phase creates `~/bolt-ext-venv` (duckdb 2.0.0, polars, pyarrow, sqllogictest runner), builds
`libbolt.so`, appends DuckDB's footer (`pack_ext.sh`), loads it (`ext/smoke.txt` must show a
`rocm`/`hip` device), runs the ten sqllogictests (`ext/sqllogic.txt`; `bolt_sandbox.test` fails in
the Python runner on any platform because that runner needs external access), then runs
`ext_bench.py` per scale. Scales whose table does not fit in host RAM run Bolt-only with chunked
upload (`--chunk`, correctness checked against a DuckDB view of the same generator) plus a
CPU-baseline run on the largest row count RAM allows.

Results land in `ext/ext_<rows>.json`; `ext/ext_summary.md` has the tables. The article is
generated from the JSON, headline included:

```bash
scripts/amd/fetch.sh HOST KEY latest
python scripts/amd/make_article.py article docs/ARTICLE_GPU_DUCKDB.md amd-results/<stamp>/ext/ext_*.json
```

The headline only claims what the data shows: the largest run where the three headline group-bys
ran on the GPU, matched DuckDB, and beat it.
