<!--
applies-to: main
owner: maintainers
-->

# OpenCL backend for AMD devices: evaluation

**Recommendation: do not build it now.** The HIP backend already reaches every AMD GPU that has a
ROCm/HIP runtime, and an OpenCL port would cost weeks, add no speed on AMD, and has two hard
blockers (device pointers and 64-bit/double atomics). Revisit it only if a concrete target needs
OpenCL and cannot run HIP (see the last section).

This is an assessment from the code and the shipped kernels. Nothing here was run on an OpenCL
runtime: the benchmark host had no ROCm OpenCL package I could check, and the host became
unreachable (changed SSH key) before I could look.

## What exists today

| Layer | HIP backend now |
|---|---|
| Kernels | ~60 emitters write PTX; `jit::ptx_hip` parses it to a typed IR and renders HIP C++ (`render.rs` 1.4k lines, `prelude.rs`, `parse.rs`, `ir.rs`). The renderer already takes a dialect (`Dialect::{Hip, Cuda}`). |
| Compile | `hiprtc` with `--offload-arch=gfx...`, code objects cached on disk. |
| Runtime | `hip_sys.rs` (~1.2k lines): the ~45 `cu*` calls the engine uses, over a lazily `dlopen`'d `libamdhip64`. |
| Checked | All 778 distinct kernel modules compile for gfx90a, gfx942 and gfx1100; runs on an MI300X. |

## What an OpenCL port would reuse and what it would add

Reusable: the PTX parser and IR. New: an OpenCL C renderer, a `cl*` runtime shim, and an OpenCL
program cache. Using the committed PTX corpus (127 modules) as a sample of what kernels need:

| PTX feature | Modules using it | OpenCL equivalent | Problem |
|---|---:|---|---|
| shared-memory atomics, 64-bit (`atom.shared.add.u64`, `.min/.max.s64`, `cas.b64`) | 28 | `atom_*` on `__local long` | needs `cl_khr_int64_extended_atomics`; optional in OpenCL 1.2/3.0 |
| `f64` atomic add/min/max (`atom.*.add.f64`) | 12 | none in core OpenCL | needs `cl_ext_float_atomics` (optional, OpenCL 3.0) or a CAS loop; the grouped-`SUM` hot path uses it |
| `atom ... cas` | 25 | `atomic_cmpxchg` | fine |
| warp shuffles (`shfl`) | 21 | `sub_group_shuffle*` | needs `cl_khr_subgroup_shuffle`; CDNA sub-groups are 64 lanes, so the same 32-lane scoping done for HIP is needed again |
| votes / ballots | 6 | `sub_group_ballot` | `cl_khr_subgroup_ballot` |
| `nanosleep` spin-waits | 22 | none | busy loop; and the AMD forward-progress hang found on the MI300X applies to OpenCL the same way |
| `bar.sync` | 56 | `barrier(CLK_LOCAL_MEM_FENCE)` | fine |
| `membar` / `ld.volatile` | 21 | `mem_fence`, `volatile` | fine |
| 64-bit raw device addresses in registers | all | needs SVM pointers | **hard blocker**, below |

### Hard blocker: raw device pointers

The engine passes device memory as 64-bit integers (`CUdeviceptr`), does pointer arithmetic on
them, and kernels cast them back to pointers. OpenCL buffers are opaque `cl_mem` handles with no
obtainable device address. The only way to keep this model is **fine- or coarse-grained SVM**
(`clSVMAlloc`), which is OpenCL 2.0, optional in 3.0, and needs
`clSetKernelExecInfo(CL_KERNEL_EXEC_INFO_SVM_PTRS)` for pointers stored inside other buffers. The
alternative is rewriting every launch path and every kernel to pass buffers plus offsets, which is
a rewrite of the engine's execution layer, not of one backend.

### Other costs

- Streams, events and graphs map to command queues, `cl_event`s and nothing (the `BOLT_SORT_USE_GRAPH`
  path would stay off), so the sort path changes behaviour.
- Pinned host memory and async copies need `CL_MEM_ALLOC_HOST_PTR` mapping tricks.
- Runtime kernel compilation is slower and less cached than `hiprtc` + code objects unless program
  binaries are cached the same way.

## Would it be faster?

No. ROCm's OpenCL compiles through the same LLVM/comgr stack as HIP, so the generated machine
code is the same for the same source. Any slowdown from CAS-loop double atomics would make it
slower on the grouped-aggregate paths.

## Where OpenCL would help, and cheaper ways to get there

| Target | HIP route | Needs OpenCL? |
|---|---|---|
| Instinct (CDNA) on Linux | works today (MI300X) | no |
| Radeon / RDNA on Linux (ROCm) | compile gate passes for gfx1100; untested on hardware | no |
| Radeon on Windows | HIP SDK provides `amdhip64` and `hiprtc`; the loader is name-based and untested on Windows | maybe, if the HIP SDK is not acceptable to users |
| Intel, ARM and other vendors | none | Vulkan/SPIR-V or SYCL would be a better fit than OpenCL |

If a Windows consumer-AMD requirement shows up, first test the existing HIP backend with the Windows
HIP SDK (a library-name change in `hip_sys.rs`, hours of work), not OpenCL (weeks).

## Estimate if it is ever needed

About 4 to 6 weeks for one engineer: OpenCL C renderer on the existing IR, `cl*` shim with SVM,
double-atomic fallback, sub-group scoping, program cache, and re-running the oracle and the full
GPU suite. Risk is dominated by SVM availability on the target driver and by `f64` atomic support.
