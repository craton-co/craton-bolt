<!--
applies-to: main
owner: maintainers
checked-by: tests/doc_consistency_test.rs (env-var parity covers the knobs named here)
-->

# AMD GPUs (ROCm / HIP)

Craton Bolt runs on AMD GPUs through a second GPU backend, `--features hip`.
Queries, plans and the generated kernels are the same as on NVIDIA; what
changes is how a kernel reaches the device and which runtime executes it.

```text
SQL ─► plan ─► PTX (one emitter per kernel family, unchanged)
                 │
                 ├─ CUDA build ─► cuModuleLoadData (ptxas) ─► NVIDIA GPU
                 │
                 └─ hip build ──► jit::ptx_hip: PTX ─► IR ─► HIP C++
                                     ─► hiprtc --offload-arch=gfx… ─► code object
                                     ─► hipModuleLoadData ─► AMD GPU
```

## Status

| Gate | Needs | What it proves | State |
|---|---|---|---|
| Corpus + golden translation | nothing | every committed PTX module (127, all 181 opcode forms seen in a full GPU test run) and every golden snapshot translates for both dialects | runs in host CI (`cargo test --lib ptx_hip`) |
| `hip` build | nothing | the backend compiles with no ROCm install (Windows and Linux) | `cargo check --no-default-features --features hip,storage` |
| NVRTC oracle | an NVIDIA GPU | the translator's C++ computes the same results as the original PTX across the whole GPU suite | **passed**: RTX 2060, 778 translated modules, identical pass/fail set (3407 / 147, the 147 pre-existing) |
| hiprtc compile gate | libhiprtc, no GPU | the HIP dialect (prelude intrinsics, flags) compiles for real AMD targets | `BOLT_HIPRTC_TEST_ARCHS=gfx90a,gfx942,gfx1100` |
| AMD execution | an AMD GPU | everything else: runtime shim, wavefront behaviour, performance | run with `scripts/amd/` |

## Building

```bash
cargo build --release --no-default-features --features hip,storage
```

`hip` replaces the CUDA driver and is mutually exclusive with `cudarc`
(a `compile_error!` says so). Nothing is linked at build time: the HIP runtime
(`libamdhip64`) and runtime compiler (`libhiprtc`) are opened with `dlopen` on
first use, so the crate builds on any host and an engine created without ROCm
fails with `HIP_ERROR_LIBRARY_MISSING` and a message naming what was tried.
Runtime requirement: ROCm 6.x or 7.x with a supported Instinct (CDNA, wave64)
or Radeon (RDNA, wave32) GPU. Libraries are searched on the loader path,
under `$ROCM_PATH`, `$HIP_PATH`, `$HIP_DIR`, `/opt/rocm`, and standard Windows
SDK install locations (`C:\Program Files\AMD\ROCm`, `C:\hip`, `C:\Program Files\HIP SDK`);
`BOLT_HIP_LIB` / `BOLT_HIPRTC_LIB` override.

Device selection follows HIP: `HIP_VISIBLE_DEVICES` (or `ROCR_VISIBLE_DEVICES`)
picks the cards a process sees; Bolt uses ordinal 0 of those.

Compiled code objects are cached under `~/.cache/craton-bolt/hip`
(`BOLT_HIP_CACHE_DIR`), keyed by the translated source, target, options and
runtime versions. hiprtc runs a full clang compile per module, so the first
query of each shape pays tens to hundreds of milliseconds and later processes
pay nothing. `hiprtc_prewarm_cache` (a unit test driven by
`BOLT_HIP_PREWARM_DIR`) compiles a dumped corpus ahead of time (sharded across processes with `BOLT_HIP_PREWARM_SHARD`; hiprtc serialises within one).

## How the translation works

`src/jit/ptx_hip/` parses PTX into a structured IR — registers with their
declared storage class, labels, instructions split into opcode and modifiers,
structured operands — and renders one `extern "C" __global__` function per
`.entry`. Registers become zero-initialised locals declared up front (so a
`goto` never crosses an initialisation), labels stay labels, branches become
`goto`. Each instruction reads its operands *as the instruction's type* and
writes back through the destination's storage type, which is PTX's relaxed
type-checking made explicit.

Semantics C++ would otherwise get wrong are spelled out, in the prelude or
inline:

| PTX | Rendered as |
|---|---|
| `shl`/`shr` by ≥ width | clamped (`0`, or the sign fill for `shr.s`) — C++ makes it UB |
| `div`/`rem` by zero, `MIN / -1` | defined results, no UB the optimiser can exploit |
| `cvt.rzi/rni/rmi/rpi.<int>.<float>` | round, then saturate, NaN → 0 |
| `setp.ne.f*` (ordered) vs `setp.neu.f*` | `a < b \|\| a > b` vs `a != b` |
| `add.cc` / `addc` / `sub.cc` / `subc` | an explicit carry flag |
| `.shared` variables | one per-kernel `__shared__` byte window; shared addresses stay byte offsets, so 32- and 64-bit address registers both work |
| `mov.b64 {lo, hi}` and other bit moves | explicit bit casts |
| `fma.rn`, `mad.rn` | `fmaf`/`fma`; everything else is compiled with `-ffp-contract=off`, so `mul` + `add` are never fused into one rounding |

Anything outside the subset Bolt emits — named barriers with a thread count,
dynamic shared memory, `.func` calls, indirect branches, non-RN rounding
modes — is refused with the kernel and line, never approximated.

### Warps and wavefronts

Bolt's PTX is written for 32-lane warps: full-mask `shfl.sync` trees, `vote`,
`tid >> 5` warp indexing, per-warp shared slots. AMD CDNA (Instinct) runs
64-lane wavefronts; RDNA runs 32. The translation scopes every warp
primitive to an aligned **group of 32 lanes**: `shfl` lowers to
`__shfl(v, src, 32)` with PTX's own segment-mask/clamp lane arithmetic, the
ballot is the 32-bit half of `__ballot` that holds the calling lane, and
`%laneid` is the lane within its 32-group. A wave64 therefore behaves exactly
like two independent 32-lane warps — what the PTX assumes — and on wave32
the scoping is the identity.

One assumption does not carry over by construction: NVIDIA sm_70+ schedules
the two sides of a diverged warp independently, AMD does not. A lane that
spins waiting for another lane of the *same* wavefront to take the other side
of a branch can hang. Bolt has one such protocol — the Tier-2 partition-reduce
hash table's claim/publish handshake — and its emitter now publishes the
winner's key with predicated stores before the divergent branch
(`partition_reduce_kernel_spill_common::emit_slot_claim_cas`), which is
correct on both vendors. All other spin loops (the float CAS min/max loops)
retry independently per lane and make progress without independent
scheduling.

### Floating point

* No contraction (`-ffp-contract=off`); correctly rounded `/` and `sqrt`
  (hiprtc defaults).
* Float atomics use hardware instructions (`-munsafe-fp-atomics`) on CDNA (`gfx9`).
  Bolt's buffers are `hipMalloc`'d (coarse-grained), where those instructions are
  exact; some CDNA parts flush denormals inside the atomic. On RDNA / APU targets
  (`gfx10`, `gfx11`), `-munsafe-fp-atomics` is omitted so hiprtc / clang does not
  reject unsupported flags. `BOLT_HIP_SAFE_FP_ATOMICS=1` compiles them as CAS loops.
* GPU float aggregates are order-nondeterministic on both vendors; the test
  suites compare with the shared relative tolerance.

### APUs and Unified Memory Architecture (Ryzen AI / Phoenix / Strix Point)

Bolt detects integrated AMD GPUs (APUs) sharing physical host RAM:
* **Detection:** `is_integrated_gpu()` inspects `hipDeviceAttributeIntegrated` /
  `hipDeviceProp_t.integrated` (ROCm 6.2+) and identifies APU targets (`gfx1103`,
  `gfx1150`, `gfx1035`, `gfx1036`, `gfx1033`, `gfx902`, etc.) or "Radeon Graphics"
  identifiers.
* **Unified Memory & Pointers:** Device attribute mappings expose
  `CU_DEVICE_ATTRIBUTE_INTEGRATED` (18), `CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY` (19),
  `CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING` (41), and `CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM` (87).
* **Mapped Host Memory:** `cuMemHostGetDevicePointer_v2` / `cuMemHostGetDevicePointer`
  resolve mapped host pointers for zero-copy access without requiring separate
  device buffer allocation.

## The NVRTC oracle

On an NVIDIA machine:

```bash
cargo test --features cudarc,storage,nvrtc-oracle --tests -- --include-ignored --test-threads=1
# with
BOLT_KERNEL_DIALECT=hip-cpp BOLT_TIER_POLICY=gpu-first
```

Every PTX module is translated to the same C++ the AMD backend compiles —
only the dozen-line intrinsic prelude differs (`__shfl_sync` for `__shfl`,
`__ballot_sync` for `__ballot`, `%laneid` for `__lane_id`) — compiled by
NVRTC, and loaded in place of the original. The whole GPU suite then runs on
the translator's output. It is the strongest check short of AMD hardware, and
it is how the translator was validated: identical pass/fail sets with and
without it.

## Running the suite and the benchmarks on an AMD host

`scripts/amd/README.md` is the runbook: copy the tree to the host, check the
ROCm install, pre-warm the kernel cache, run the GPU suite and the DuckDB
differential tests, then the cross-engine benchmarks from
`docs/BENCHMARKS.md` at the published scale and at 10× / 100× it
(`BOLT_OLAP_ROWS`, `BOLT_COMPUTE_ROWS`, `BOLT_QUERY_ROWS`) where a 192 GB card
holds what a 12 GB card cannot.

## Known gaps

* **Not yet run on AMD silicon.** The runtime shim (contexts, streams,
  events, pinned memory, module loading) is exercised only by its unit tests
  and by type-checking until the first AMD run.
* **Performance is untuned for AMD.** Block sizes, shared-memory tiling and
  the 32-lane reduction trees were chosen for NVIDIA; on wave64 a 32-lane
  shuffle tree uses half the wavefront per step.
* **CUDA graphs** (`BOLT_SORT_USE_GRAPH=1`, off by default) map onto HIP's
  graph API untested.
* **Windows:** Windows HIP SDK candidate locations (`C:\Program Files\AMD\ROCm`,
  `C:\hip`, `C:\Program Files\HIP SDK`) and versioned DLL names (`amdhip64_*.dll`,
  `hiprtc06*.dll`) are auto-discovered; tested via stub/offline check, but full
  end-to-end execution on Windows AMD hardware remains to be exercised on a physical rig.
* One process uses one device; multi-GPU placement is out of scope, as on
  NVIDIA.

## Decision record

* **Why translate PTX instead of adding a second emitter per kernel?** Bolt
  has ~60 kernel emitters producing PTX text (`src/jit/` is ≈45 k lines with tests). A second
  rendering of each would double the surface every kernel change has to
  touch and would drift. PTX is already a virtual ISA with a small, closed
  subset in use here (181 opcode forms), so one translator covers every
  kernel and every future one, and the NVRTC oracle checks it against the
  original on real hardware.
* **Why HIP C++ and not SPIR-V / Vulkan / WGSL?** hiprtc compiles text at
  runtime like the driver JIT does today; HIP's host API mirrors the CUDA
  Driver API (`hipModuleLaunchKernel` takes the same argument array), which
  kept the host side a set of one-line shims; WGSL has no `f64`, and Vulkan
  would need a descriptor-binding redesign.
* **Why not ZLUDA?** It replaces `libcuda` process-wide, targets RDNA first,
  and its PTX frontend would see the same 32-lane-warp and
  independent-scheduling assumptions without anywhere to fix them.
* **Why `libloading` instead of a `-sys` crate?** No ROCm needed to build, no
  panics on a missing library or symbol, and ~45 entry points are a small
  table to own.
