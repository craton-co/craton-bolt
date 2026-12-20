// SPDX-License-Identifier: Apache-2.0

//! AMD GPU backend (`--features hip`): the CUDA Driver API surface that
//! [`super::cuda_sys`] exposes, served by the HIP runtime.
//!
//! # Shape
//!
//! Bolt talks to the GPU through ~45 `cu*` entry points declared in
//! `cuda_sys`. Under `hip` those names resolve to the [`shims`] below — same
//! signatures, same `CUresult` codes — so the engine above this file is
//! unchanged. HIP's host API is near 1:1 with the CUDA Driver API and its
//! error codes, stream/event flags and host-alloc flags deliberately mirror
//! CUDA's numbering, which keeps most shims one line.
//!
//! Kernels: every PTX module Bolt generates is translated to HIP C++
//! ([`crate::jit::ptx_hip`]), compiled by hiprtc for the device's `gfx`
//! target, and loaded with `hipModuleLoadData`. Compiled code objects are
//! cached on disk (see [`HIP_CACHE_DIR_ENV`]) because hiprtc runs a full clang
//! compile per module.
//!
//! # Libraries
//!
//! `libamdhip64` and `libhiprtc` are opened with `dlopen` on first use, so
//! building needs no ROCm install and a machine without ROCm gets a clean
//! error (`cuInit` fails with [`HIP_ERROR_LIBRARY_MISSING`]) instead of a link
//! failure. Missing optional symbols never panic.
//!
//! # Contexts
//!
//! HIP's runtime has no user-visible contexts: every thread implicitly uses
//! its current device (0 by default). `CUcontext` handles are emulated as
//! `device ordinal + 1`; creating one selects the device on the calling
//! thread, destroying one synchronises the device (CUDA's destroy also waits)
//! but frees nothing, because HIP allocations are per-process.

#![allow(non_snake_case)] // reason: shims carry the CUDA C ABI names verbatim

use std::cell::Cell;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

use super::cuda_sys::{
    CUcontext, CUdevice, CUdevice_attribute, CUdeviceptr, CUevent, CUfunction, CUgraph,
    CUgraphExec, CUmodule, CUresult, CUstream, CUDA_SUCCESS,
};
use crate::error::{BoltError, BoltResult};
use crate::jit::ptx_hip::{self, Dialect};

/// Returned by every shim when `libamdhip64` could not be opened. Above the
/// HIP/CUDA error range, like `CUDA_ERROR_STUB`.
pub const HIP_ERROR_LIBRARY_MISSING: CUresult = 100_001;
/// A HIP entry point Bolt needs is missing from the loaded runtime.
pub const HIP_ERROR_SYMBOL_MISSING: CUresult = 100_002;
/// The PTX → HIP C++ translation or the hiprtc compile failed.
pub const HIP_ERROR_KERNEL_BUILD: CUresult = 100_003;

const CUDA_ERROR_INVALID_VALUE: CUresult = 1;
const CUDA_ERROR_INVALID_CONTEXT: CUresult = 201;

/// Override for the HIP runtime library path (e.g. `/opt/rocm/lib/libamdhip64.so`).
pub const HIP_LIB_ENV: &str = "BOLT_HIP_LIB";
/// Override for the hiprtc library path.
pub const HIPRTC_LIB_ENV: &str = "BOLT_HIPRTC_LIB";
/// Override the device's `gfx` target string passed to hiprtc
/// (`--offload-arch=`), e.g. `gfx942`. Normally detected.
pub const HIP_ARCH_ENV: &str = "BOLT_HIP_ARCH";
/// Directory for compiled code objects. Default
/// `$XDG_CACHE_HOME/craton-bolt/hip` (or `~/.cache/craton-bolt/hip`); set to
/// `off` to disable the disk cache.
pub const HIP_CACHE_DIR_ENV: &str = "BOLT_HIP_CACHE_DIR";
/// Extra whitespace-separated hiprtc options appended to the defaults.
pub const HIPRTC_FLAGS_ENV: &str = "BOLT_HIPRTC_FLAGS";
/// `1` disables `-munsafe-fp-atomics` (hardware float atomics on
/// coarse-grained memory; see `docs/AMD_GPU.md`).
pub const HIP_SAFE_FP_ATOMICS_ENV: &str = "BOLT_HIP_SAFE_FP_ATOMICS";

type HipErr = c_int;
type Hrtc = c_int;
type Prog = *mut c_void;

macro_rules! hip_api {
    ($($field:ident : fn($($arg:ty),*) -> $ret:ty = $sym:literal;)*) => {
        struct Api {
            _hip: libloading::Library,
            $($field: Option<unsafe extern "C" fn($($arg),*) -> $ret>,)*
        }
        impl Api {
            unsafe fn bind(lib: libloading::Library) -> Api {
                Api {
                    $($field: lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>(concat!($sym, "\0").as_bytes()).ok().map(|s| *s),)*
                    _hip: lib,
                }
            }
            fn missing_required(&self) -> Vec<&'static str> {
                let mut v = Vec::new();
                $(if self.$field.is_none() && !OPTIONAL.contains(&$sym) { v.push($sym); })*
                v
            }
        }
    };
}

hip_api! {
    init: fn(c_uint) -> HipErr = "hipInit";
    get_device_count: fn(*mut c_int) -> HipErr = "hipGetDeviceCount";
    device_get: fn(*mut c_int, c_int) -> HipErr = "hipDeviceGet";
    device_get_name: fn(*mut c_char, c_int, c_int) -> HipErr = "hipDeviceGetName";
    device_get_attribute: fn(*mut c_int, c_int, c_int) -> HipErr = "hipDeviceGetAttribute";
    device_total_mem: fn(*mut usize, c_int) -> HipErr = "hipDeviceTotalMem";
    get_device_properties: fn(*mut c_void, c_int) -> HipErr = "hipGetDevicePropertiesR0600";
    get_device_properties_legacy: fn(*mut c_void, c_int) -> HipErr = "hipGetDeviceProperties";
    set_device: fn(c_int) -> HipErr = "hipSetDevice";
    get_device: fn(*mut c_int) -> HipErr = "hipGetDevice";
    device_synchronize: fn() -> HipErr = "hipDeviceSynchronize";
    runtime_get_version: fn(*mut c_int) -> HipErr = "hipRuntimeGetVersion";
    malloc: fn(*mut *mut c_void, usize) -> HipErr = "hipMalloc";
    free: fn(*mut c_void) -> HipErr = "hipFree";
    host_malloc: fn(*mut *mut c_void, usize, c_uint) -> HipErr = "hipHostMalloc";
    host_free: fn(*mut c_void) -> HipErr = "hipHostFree";
    memcpy_htod: fn(*mut c_void, *mut c_void, usize) -> HipErr = "hipMemcpyHtoD";
    memcpy_dtoh: fn(*mut c_void, *mut c_void, usize) -> HipErr = "hipMemcpyDtoH";
    memcpy_dtod: fn(*mut c_void, *mut c_void, usize) -> HipErr = "hipMemcpyDtoD";
    memcpy_htod_async: fn(*mut c_void, *mut c_void, usize, *mut c_void) -> HipErr = "hipMemcpyHtoDAsync";
    memcpy_dtoh_async: fn(*mut c_void, *mut c_void, usize, *mut c_void) -> HipErr = "hipMemcpyDtoHAsync";
    memset_d8: fn(*mut c_void, u8, usize) -> HipErr = "hipMemsetD8";
    memset_d8_async: fn(*mut c_void, u8, usize, *mut c_void) -> HipErr = "hipMemsetD8Async";
    mem_get_info: fn(*mut usize, *mut usize) -> HipErr = "hipMemGetInfo";
    host_get_device_pointer: fn(*mut *mut c_void, *mut c_void, c_uint) -> HipErr = "hipHostGetDevicePointer";
    get_error_name: fn(HipErr) -> *const c_char = "hipGetErrorName";
    get_error_string: fn(HipErr) -> *const c_char = "hipGetErrorString";
    module_load_data: fn(*mut *mut c_void, *const c_void) -> HipErr = "hipModuleLoadData";
    module_unload: fn(*mut c_void) -> HipErr = "hipModuleUnload";
    module_get_function: fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipErr = "hipModuleGetFunction";
    module_launch_kernel: fn(*mut c_void, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> HipErr = "hipModuleLaunchKernel";
    stream_create_with_flags: fn(*mut *mut c_void, c_uint) -> HipErr = "hipStreamCreateWithFlags";
    stream_destroy: fn(*mut c_void) -> HipErr = "hipStreamDestroy";
    stream_synchronize: fn(*mut c_void) -> HipErr = "hipStreamSynchronize";
    event_create_with_flags: fn(*mut *mut c_void, c_uint) -> HipErr = "hipEventCreateWithFlags";
    event_record: fn(*mut c_void, *mut c_void) -> HipErr = "hipEventRecord";
    event_query: fn(*mut c_void) -> HipErr = "hipEventQuery";
    event_synchronize: fn(*mut c_void) -> HipErr = "hipEventSynchronize";
    event_destroy: fn(*mut c_void) -> HipErr = "hipEventDestroy";
    stream_begin_capture: fn(*mut c_void, c_uint) -> HipErr = "hipStreamBeginCapture";
    stream_end_capture: fn(*mut c_void, *mut *mut c_void) -> HipErr = "hipStreamEndCapture";
    graph_instantiate: fn(*mut *mut c_void, *mut c_void, *mut c_void, *mut c_char, usize) -> HipErr = "hipGraphInstantiate";
    graph_launch: fn(*mut c_void, *mut c_void) -> HipErr = "hipGraphLaunch";
    graph_exec_destroy: fn(*mut c_void) -> HipErr = "hipGraphExecDestroy";
    graph_destroy: fn(*mut c_void) -> HipErr = "hipGraphDestroy";
}

/// Entry points whose absence degrades a feature instead of failing init.
const OPTIONAL: &[&str] = &[
    "hipGetDevicePropertiesR0600",
    "hipGetDeviceProperties",
    "hipRuntimeGetVersion",
    "hipHostGetDevicePointer",
    "hipStreamBeginCapture",
    "hipStreamEndCapture",
    "hipGraphInstantiate",
    "hipGraphLaunch",
    "hipGraphExecDestroy",
    "hipGraphDestroy",
    "hipGetErrorName",
    "hipGetErrorString",
];

struct Rtc {
    _lib: libloading::Library,
    create: unsafe extern "C" fn(
        *mut Prog,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> Hrtc,
    compile: unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> Hrtc,
    log_size: unsafe extern "C" fn(Prog, *mut usize) -> Hrtc,
    log: unsafe extern "C" fn(Prog, *mut c_char) -> Hrtc,
    code_size: unsafe extern "C" fn(Prog, *mut usize) -> Hrtc,
    code: unsafe extern "C" fn(Prog, *mut c_char) -> Hrtc,
    destroy: unsafe extern "C" fn(*mut Prog) -> Hrtc,
    version: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> Hrtc>,
}

fn lib_candidates(env: &str, stems: &[&str]) -> Vec<std::path::PathBuf> {
    let mut v: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os(env).filter(|p| !p.is_empty()) {
        v.push(p.into());
    }
    let mut roots: Vec<std::path::PathBuf> = Vec::new();
    for var in ["ROCM_PATH", "HIP_PATH", "HIP_DIR"] {
        if let Some(r) = std::env::var_os(var).filter(|p| !p.is_empty()) {
            roots.push(r.into());
        }
    }
    #[cfg(windows)]
    {
        for p in [
            r"C:\Program Files\AMD\ROCm",
            r"C:\hip",
            r"C:\Program Files\HIP SDK",
        ] {
            let pb = std::path::PathBuf::from(p);
            if pb.is_dir() {
                // If it contains versioned subdirectories (e.g. 6.2, 6.1, 6.0), add them
                if let Ok(entries) = std::fs::read_dir(&pb) {
                    for entry in entries.flatten() {
                        if entry.path().is_dir() {
                            roots.push(entry.path());
                        }
                    }
                }
                roots.push(pb);
            }
        }
    }
    #[cfg(not(windows))]
    roots.push("/opt/rocm".into());
    for stem in stems {
        #[cfg(windows)]
        let mut names = vec![
            format!("{stem}.dll"),
            format!("{stem}_7.dll"),
            format!("{stem}_6.dll"),
            format!("{stem}64.dll"),
        ];
        #[cfg(windows)]
        if *stem == "hiprtc" {
            for ver in ["0603", "0602", "0601", "0600", "0507", "0506"] {
                names.push(format!("hiprtc{ver}.dll"));
            }
        }
        #[cfg(not(windows))]
        let names = [
            format!("lib{stem}.so"),
            format!("lib{stem}.so.7"),
            format!("lib{stem}.so.6"),
        ];
        for n in &names {
            v.push(n.into());
            for r in &roots {
                v.push(r.join("lib").join(n));
                v.push(r.join("bin").join(n));
            }
        }
    }
    v
}

fn open_first(cands: &[std::path::PathBuf]) -> Result<libloading::Library, String> {
    let mut tried = Vec::new();
    for c in cands {
        // SAFETY: opening a vendor shared library; its initialisers are the
        // vendor's. Symbols are resolved against `hip_runtime_api.h`.
        match unsafe { libloading::Library::new(c) } {
            Ok(l) => return Ok(l),
            Err(e) => tried.push(format!("{}: {e}", c.display())),
        }
    }
    Err(tried.join("; "))
}

static LOAD_ERROR: OnceLock<String> = OnceLock::new();

fn api() -> Result<&'static Api, CUresult> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = match open_first(&lib_candidates(HIP_LIB_ENV, &["amdhip64"])) {
            Ok(l) => l,
            Err(e) => {
                let _ = LOAD_ERROR.set(format!(
                    "ROCm HIP runtime (libamdhip64) not found — install ROCm or set {HIP_LIB_ENV}. Tried: {e}"
                ));
                return None;
            }
        };
        // SAFETY: symbols bound with their documented C signatures.
        let a = unsafe { Api::bind(lib) };
        let missing = a.missing_required();
        if !missing.is_empty() {
            let _ = LOAD_ERROR.set(format!("HIP runtime is missing required entry points: {missing:?}"));
            return None;
        }
        Some(a)
    })
    .as_ref()
    .ok_or(HIP_ERROR_LIBRARY_MISSING)
}

fn rtc() -> BoltResult<&'static Rtc> {
    static RTC: OnceLock<Result<Rtc, String>> = OnceLock::new();
    RTC.get_or_init(|| {
        let lib = open_first(&lib_candidates(HIPRTC_LIB_ENV, &["hiprtc"])).map_err(|e| {
            format!("hiprtc not found — install ROCm or set {HIPRTC_LIB_ENV}. Tried: {e}")
        })?;
        // SAFETY: symbols bound with their documented `hiprtc.h` signatures.
        unsafe {
            macro_rules! sym {
                ($n:literal) => {
                    *lib.get($n)
                        .map_err(|e| format!("hiprtc symbol missing: {e}"))?
                };
            }
            Ok(Rtc {
                create: sym!(b"hiprtcCreateProgram\0"),
                compile: sym!(b"hiprtcCompileProgram\0"),
                log_size: sym!(b"hiprtcGetProgramLogSize\0"),
                log: sym!(b"hiprtcGetProgramLog\0"),
                code_size: sym!(b"hiprtcGetCodeSize\0"),
                code: sym!(b"hiprtcGetCode\0"),
                destroy: sym!(b"hiprtcDestroyProgram\0"),
                version: lib.get(b"hiprtcVersion\0").ok().map(|s| *s),
                _lib: lib,
            })
        }
    })
    .as_ref()
    .map_err(|e| BoltError::Cuda(e.clone()))
}

macro_rules! call {
    ($f:ident ( $($a:expr),* )) => {{
        match api() {
            Err(code) => code,
            Ok(a) => match a.$f {
                Some(f) => f($($a),*),
                None => HIP_ERROR_SYMBOL_MISSING,
            },
        }
    }};
}

thread_local! {
    /// Emulated current context: `Some(0)` = explicitly unbound,
    /// `Some(n)` = device `n - 1`, `None` = never set (HIP's implicit device).
    static CURRENT: Cell<Option<usize>> = const { Cell::new(None) };
}

fn ctx_handle(dev: c_int) -> CUcontext {
    (dev as usize + 1) as CUcontext
}

/// Map a CUDA `CUdevice_attribute` onto `hipDeviceAttribute_t` (ROCm 6+ enum
/// numbering). Unknown attributes are refused rather than guessed.
fn map_attribute(cu: CUdevice_attribute) -> Option<c_int> {
    Some(match cu {
        1 => 56,     // MAX_THREADS_PER_BLOCK
        2 => 26,     // MAX_BLOCK_DIM_X
        5 => 29,     // MAX_GRID_DIM_X
        8 => 74,     // MAX_SHARED_MEMORY_PER_BLOCK
        9 => 83,     // TOTAL_CONSTANT_MEMORY
        10 => 87,    // WARP_SIZE
        12 => 71,    // MAX_REGISTERS_PER_BLOCK
        13 => 5,     // CLOCK_RATE
        16 => 63,    // MULTIPROCESSOR_COUNT
        18 => 16,    // INTEGRATED
        19 => 3,     // CAN_MAP_HOST_MEMORY
        36 => 60,    // MEMORY_CLOCK_RATE
        38 => 19,    // L2_CACHE_SIZE
        39 => 57,    // MAX_THREADS_PER_MULTIPROCESSOR
        41 => 85,    // UNIFIED_ADDRESSING
        75 => 23,    // COMPUTE_CAPABILITY_MAJOR
        76 => 61,    // COMPUTE_CAPABILITY_MINOR
        81 => 10002, // MAX_SHARED_MEMORY_PER_MULTIPROCESSOR (AMD-specific range)
        87 => 4,     // CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM
        97 => 75,    // MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        _ => return None,
    })
}

/// The CUDA Driver API entry points, served by HIP. Signatures match the
/// `extern "C"` block in `cuda_sys` exactly.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
/// Caching allocator for large device buffers. `hipMalloc` of a few hundred MiB costs milliseconds
/// (seen on gfx942: ~7 ms per 800 MiB temp, once per query), where CUDA's driver hides this behind
/// its own suballocation. Freed buffers of 1 MiB or more are kept, by size class and device, and
/// handed back to the next allocation of that class. `BOLT_HIP_POOL_MB` caps the cached bytes
/// (default 24 GiB, `0` disables); a failed `hipMalloc` drops the cache and retries.
mod pool {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    const MIN_CACHED: usize = 1 << 20;

    #[derive(Default)]
    struct Pool {
        /// (device, class size) -> cached pointers.
        free: HashMap<(i32, usize), Vec<usize>>,
        /// live pointer -> (device, class size), for pointers this pool handed out.
        live: HashMap<usize, (i32, usize)>,
        cached: usize,
    }

    static POOL: OnceLock<Mutex<Pool>> = OnceLock::new();

    fn pool() -> std::sync::MutexGuard<'static, Pool> {
        POOL.get_or_init(Mutex::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn cap() -> usize {
        static CAP: OnceLock<usize> = OnceLock::new();
        *CAP.get_or_init(|| {
            let mb = std::env::var("BOLT_HIP_POOL_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok());
            mb.unwrap_or(24 * 1024) << 20
        })
    }

    /// Round up to a size class: four classes per doubling (at most 25 % slack).
    pub(super) fn class_of(n: usize) -> usize {
        let p = n.next_power_of_two();
        let step = (p / 8).max(MIN_CACHED / 8);
        n.div_ceil(step) * step
    }

    pub(super) fn cached_bytes() -> usize {
        pool().cached
    }

    /// A cached pointer for `n` bytes on `dev`, if there is one.
    pub(super) fn take(dev: i32, n: usize) -> Option<usize> {
        if n < MIN_CACHED || cap() == 0 {
            return None;
        }
        let c = class_of(n);
        let mut g = pool();
        let ptr = g.free.get_mut(&(dev, c))?.pop()?;
        g.cached -= c;
        g.live.insert(ptr, (dev, c));
        Some(ptr)
    }

    /// Record a fresh `hipMalloc` of `n` bytes (made at the class size) so its free is cached.
    pub(super) fn adopt(dev: i32, ptr: usize, n: usize) {
        pool().live.insert(ptr, (dev, class_of(n)));
    }

    /// True if `ptr` was kept for reuse; false means the caller must really free it.
    pub(super) fn give_back(ptr: usize) -> bool {
        if cap() == 0 {
            return false;
        }
        let mut g = pool();
        let Some((dev, c)) = g.live.remove(&ptr) else {
            return false;
        };
        if g.cached + c > cap() {
            // over the cap: drop it for real, but remember nothing
            return false;
        }
        g.cached += c;
        g.free.entry((dev, c)).or_default().push(ptr);
        true
    }

    /// Take every cached pointer out of the pool (the caller frees them).
    pub(super) fn drain() -> Vec<usize> {
        let mut g = pool();
        g.cached = 0;
        g.free.drain().flat_map(|(_, v)| v).collect()
    }

    pub(super) fn should_cache(n: usize) -> bool {
        n >= MIN_CACHED && cap() != 0
    }
}

pub mod shims {
    use super::*;

    pub unsafe fn cuInit(_flags: c_uint) -> CUresult {
        call!(init(0))
    }
    pub unsafe fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
        call!(get_device_count(count))
    }
    pub unsafe fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult {
        call!(device_get(device, ordinal))
    }
    pub unsafe fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
        call!(device_get_name(name, len, dev))
    }
    pub unsafe fn cuDeviceGetAttribute(
        pi: *mut c_int,
        attrib: CUdevice_attribute,
        dev: CUdevice,
    ) -> CUresult {
        match map_attribute(attrib) {
            Some(h) => call!(device_get_attribute(pi, h, dev)),
            None => CUDA_ERROR_INVALID_VALUE,
        }
    }
    pub unsafe fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult {
        call!(device_total_mem(bytes, dev))
    }
    pub unsafe fn cuCtxCreate_v2(pctx: *mut CUcontext, _flags: c_uint, dev: CUdevice) -> CUresult {
        let rc = call!(set_device(dev));
        if rc == CUDA_SUCCESS {
            *pctx = ctx_handle(dev);
            CURRENT.with(|c| c.set(Some(dev as usize + 1)));
        }
        rc
    }
    pub unsafe fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult {
        if ctx.is_null() {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
        CURRENT.with(|c| {
            if c.get() == Some(ctx as usize) {
                c.set(None);
            }
        });
        let rc = call!(device_synchronize());
        free_cached();
        rc
    }
    pub unsafe fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult {
        if ctx.is_null() {
            CURRENT.with(|c| c.set(Some(0)));
            return CUDA_SUCCESS;
        }
        let rc = call!(set_device((ctx as usize - 1) as c_int));
        if rc == CUDA_SUCCESS {
            CURRENT.with(|c| c.set(Some(ctx as usize)));
        }
        rc
    }
    pub unsafe fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult {
        if CURRENT.with(|c| c.get()) == Some(0) {
            return CUDA_ERROR_INVALID_CONTEXT;
        }
        call!(get_device(device))
    }
    pub unsafe fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult {
        match CURRENT.with(|c| c.get()) {
            Some(0) => {
                *pctx = std::ptr::null_mut();
                CUDA_SUCCESS
            }
            Some(n) => {
                *pctx = n as CUcontext;
                CUDA_SUCCESS
            }
            None => {
                let mut d: c_int = 0;
                let rc = call!(get_device(&mut d));
                *pctx = if rc == CUDA_SUCCESS {
                    ctx_handle(d)
                } else {
                    std::ptr::null_mut()
                };
                CUDA_SUCCESS
            }
        }
    }
    unsafe fn current_device() -> c_int {
        let mut d: c_int = 0;
        if call!(get_device(&mut d)) == CUDA_SUCCESS {
            d
        } else {
            0
        }
    }
    unsafe fn free_cached() {
        for p in pool::drain() {
            let _ = call!(free(p as *mut c_void));
        }
    }
    pub unsafe fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult {
        let dev = current_device();
        if let Some(p) = pool::take(dev, bytesize) {
            *dptr = p as CUdeviceptr;
            return CUDA_SUCCESS;
        }
        // Large buffers are allocated at their size class so a later, slightly different size can reuse them.
        let n = if pool::should_cache(bytesize) {
            pool::class_of(bytesize)
        } else {
            bytesize
        };
        let mut p: *mut c_void = std::ptr::null_mut();
        let mut rc = call!(malloc(&mut p, n));
        if rc != CUDA_SUCCESS {
            free_cached();
            rc = call!(malloc(&mut p, bytesize));
            if rc == CUDA_SUCCESS {
                *dptr = p as CUdeviceptr;
            }
            return rc;
        }
        if pool::should_cache(bytesize) {
            pool::adopt(dev, p as usize, bytesize);
        }
        *dptr = p as CUdeviceptr;
        rc
    }
    pub unsafe fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult {
        if pool::give_back(dptr as usize) {
            return CUDA_SUCCESS;
        }
        call!(free(dptr as *mut c_void))
    }
    pub unsafe fn cuMemAllocHost_v2(pp: *mut *mut c_void, bytesize: usize) -> CUresult {
        call!(host_malloc(pp, bytesize, 0))
    }
    pub unsafe fn cuMemHostAlloc(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult {
        // CU_MEMHOSTALLOC_{PORTABLE,DEVICEMAP,WRITECOMBINED} == hipHostMalloc{Portable,Mapped,WriteCombined}.
        call!(host_malloc(pp, bytesize, flags & 0x7))
    }
    pub unsafe fn cuMemFreeHost(p: *mut c_void) -> CUresult {
        call!(host_free(p))
    }
    pub unsafe fn cuMemHostGetDevicePointer_v2(
        pdptr: *mut CUdeviceptr,
        p: *mut c_void,
        flags: c_uint,
    ) -> CUresult {
        if pdptr.is_null() || p.is_null() {
            return CUDA_ERROR_INVALID_VALUE;
        }
        match api() {
            Err(code) => code,
            Ok(a) => match a.host_get_device_pointer {
                Some(f) => {
                    let mut dev_ptr: *mut c_void = std::ptr::null_mut();
                    let rc = f(&mut dev_ptr, p, flags);
                    if rc == CUDA_SUCCESS {
                        *pdptr = dev_ptr as CUdeviceptr;
                    }
                    rc
                }
                None => {
                    // Under unified addressing / UMA, host and device pointers share the same virtual space.
                    *pdptr = p as CUdeviceptr;
                    CUDA_SUCCESS
                }
            },
        }
    }
    pub unsafe fn cuMemHostGetDevicePointer(
        pdptr: *mut CUdeviceptr,
        p: *mut c_void,
        flags: c_uint,
    ) -> CUresult {
        cuMemHostGetDevicePointer_v2(pdptr, p, flags)
    }
    pub unsafe fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult {
        call!(memcpy_htod(dst as *mut c_void, src as *mut c_void, bytes))
    }
    pub unsafe fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult {
        call!(memcpy_dtoh(dst, src as *mut c_void, bytes))
    }
    pub unsafe fn cuMemcpyDtoD_v2(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> CUresult {
        call!(memcpy_dtod(dst as *mut c_void, src as *mut c_void, bytes))
    }
    pub unsafe fn cuMemcpyHtoDAsync_v2(
        dst: CUdeviceptr,
        src: *const c_void,
        bytecount: usize,
        stream: CUstream,
    ) -> CUresult {
        call!(memcpy_htod_async(
            dst as *mut c_void,
            src as *mut c_void,
            bytecount,
            stream
        ))
    }
    pub unsafe fn cuMemcpyDtoHAsync_v2(
        dst: *mut c_void,
        src: CUdeviceptr,
        bytecount: usize,
        stream: CUstream,
    ) -> CUresult {
        call!(memcpy_dtoh_async(
            dst,
            src as *mut c_void,
            bytecount,
            stream
        ))
    }
    pub unsafe fn cuMemsetD8_v2(dst: CUdeviceptr, value: u8, count: usize) -> CUresult {
        call!(memset_d8(dst as *mut c_void, value, count))
    }
    pub unsafe fn cuMemsetD8Async(
        dst: CUdeviceptr,
        value: u8,
        count: usize,
        stream: CUstream,
    ) -> CUresult {
        call!(memset_d8_async(dst as *mut c_void, value, count, stream))
    }
    pub unsafe fn cuGetErrorName(error: CUresult, str: *mut *const c_char) -> CUresult {
        *str = error_text(error, true);
        CUDA_SUCCESS
    }
    pub unsafe fn cuGetErrorString(error: CUresult, str: *mut *const c_char) -> CUresult {
        *str = error_text(error, false);
        CUDA_SUCCESS
    }
    pub unsafe fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult {
        cuModuleLoadDataEx(module, image, 0, std::ptr::null_mut(), std::ptr::null_mut())
    }
    pub unsafe fn cuModuleLoadDataEx(
        module: *mut CUmodule,
        image: *const c_void,
        num_options: c_uint,
        options: *mut i32,
        option_values: *mut *mut c_void,
    ) -> CUresult {
        let ptx = CStr::from_ptr(image as *const c_char).to_string_lossy();
        match load_module_from_ptx(&ptx) {
            Ok(m) => {
                *module = m;
                CUDA_SUCCESS
            }
            Err(e) => {
                // Surface the build log through CU_JIT_ERROR_LOG_BUFFER (5/6).
                let msg = e.to_string();
                let (mut buf, mut cap) = (std::ptr::null_mut::<u8>(), 0usize);
                for k in 0..num_options as usize {
                    match *options.add(k) {
                        5 => buf = *option_values.add(k) as *mut u8,
                        6 => cap = *option_values.add(k) as usize,
                        _ => {}
                    }
                }
                if !buf.is_null() && cap > 0 {
                    let n = msg.len().min(cap - 1);
                    std::ptr::copy_nonoverlapping(msg.as_ptr(), buf, n);
                    *buf.add(n) = 0;
                }
                HIP_ERROR_KERNEL_BUILD
            }
        }
    }
    pub unsafe fn cuModuleUnload(module: CUmodule) -> CUresult {
        call!(module_unload(module))
    }
    pub unsafe fn cuModuleGetFunction(
        func: *mut CUfunction,
        module: CUmodule,
        name: *const c_char,
    ) -> CUresult {
        call!(module_get_function(func, module, name))
    }
    pub unsafe fn cuStreamCreate(stream: *mut CUstream, flags: c_uint) -> CUresult {
        // CU_STREAM_NON_BLOCKING == hipStreamNonBlocking == 1.
        call!(stream_create_with_flags(stream, flags))
    }
    pub unsafe fn cuStreamDestroy_v2(stream: CUstream) -> CUresult {
        call!(stream_destroy(stream))
    }
    pub unsafe fn cuStreamSynchronize(stream: CUstream) -> CUresult {
        call!(stream_synchronize(stream))
    }
    pub unsafe fn cuCtxSynchronize() -> CUresult {
        call!(device_synchronize())
    }
    pub unsafe fn cuEventCreate(event: *mut CUevent, flags: c_uint) -> CUresult {
        // CU_EVENT_DISABLE_TIMING == hipEventDisableTiming == 2.
        call!(event_create_with_flags(event, flags))
    }
    pub unsafe fn cuEventRecord(event: CUevent, stream: CUstream) -> CUresult {
        call!(event_record(event, stream))
    }
    pub unsafe fn cuEventQuery(event: CUevent) -> CUresult {
        // hipErrorNotReady == CUDA_ERROR_NOT_READY == 600.
        call!(event_query(event))
    }
    pub unsafe fn cuEventSynchronize(event: CUevent) -> CUresult {
        call!(event_synchronize(event))
    }
    pub unsafe fn cuEventDestroy_v2(event: CUevent) -> CUresult {
        call!(event_destroy(event))
    }
    pub unsafe fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        stream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult {
        // hipModuleLaunchKernel takes grid X/Y/Z then block X/Y/Z — the same
        // order as cuLaunchKernel (pinned by `launch_argument_order`).
        call!(module_launch_kernel(
            f,
            grid_dim_x,
            grid_dim_y,
            grid_dim_z,
            block_dim_x,
            block_dim_y,
            block_dim_z,
            shared_mem_bytes,
            stream,
            kernel_params,
            extra
        ))
    }
    pub unsafe fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult {
        let rc = call!(mem_get_info(free, total));
        if rc == CUDA_SUCCESS && !free.is_null() {
            // cached buffers are reusable by the next allocation: report them as free
            *free += pool::cached_bytes();
        }
        rc
    }
    pub unsafe fn cuStreamBeginCapture_v2(stream: CUstream, mode: c_uint) -> CUresult {
        // hipStreamCaptureMode mirrors CUstreamCaptureMode numerically.
        call!(stream_begin_capture(stream, mode))
    }
    pub unsafe fn cuStreamEndCapture(stream: CUstream, graph_out: *mut CUgraph) -> CUresult {
        call!(stream_end_capture(stream, graph_out))
    }
    pub unsafe fn cuGraphInstantiate_v2(
        graph_exec_out: *mut CUgraphExec,
        graph: CUgraph,
        error_node: *mut c_void,
        log_buffer: *mut c_char,
        buffer_size: usize,
    ) -> CUresult {
        call!(graph_instantiate(
            graph_exec_out,
            graph,
            error_node,
            log_buffer,
            buffer_size
        ))
    }
    pub unsafe fn cuGraphLaunch(graph_exec: CUgraphExec, stream: CUstream) -> CUresult {
        call!(graph_launch(graph_exec, stream))
    }
    pub unsafe fn cuGraphExecDestroy(graph_exec: CUgraphExec) -> CUresult {
        call!(graph_exec_destroy(graph_exec))
    }
    pub unsafe fn cuGraphDestroy(graph: CUgraph) -> CUresult {
        call!(graph_destroy(graph))
    }
}

unsafe fn error_text(error: CUresult, name: bool) -> *const c_char {
    static OWNED: OnceLock<
        parking_lot::Mutex<std::collections::HashMap<(CUresult, bool), CString>>,
    > = OnceLock::new();
    let owned = |s: String| -> *const c_char {
        let mut m = OWNED.get_or_init(Default::default).lock();
        m.entry((error, name))
            .or_insert_with(|| CString::new(s).unwrap_or_default())
            .as_ptr()
    };
    match error {
        HIP_ERROR_LIBRARY_MISSING => {
            if name {
                owned("HIP_ERROR_LIBRARY_MISSING".into())
            } else {
                owned(
                    LOAD_ERROR
                        .get()
                        .cloned()
                        .unwrap_or_else(|| "HIP runtime unavailable".into()),
                )
            }
        }
        HIP_ERROR_SYMBOL_MISSING => owned(if name {
            "HIP_ERROR_SYMBOL_MISSING".into()
        } else {
            "the loaded HIP runtime lacks an entry point this operation needs".into()
        }),
        HIP_ERROR_KERNEL_BUILD => owned(if name {
            "HIP_ERROR_KERNEL_BUILD".into()
        } else {
            "PTX -> HIP translation or hiprtc compilation failed".into()
        }),
        _ => {
            let f = api().ok().and_then(|a| {
                if name {
                    a.get_error_name
                } else {
                    a.get_error_string
                }
            });
            match f {
                Some(f) => {
                    let p = f(error);
                    if p.is_null() {
                        owned(format!("hip error {error}"))
                    } else {
                        p
                    }
                }
                None => owned(format!("hip error {error}")),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Device description
// ---------------------------------------------------------------------------

/// What the HIP backend detected about the current device.
#[derive(Clone, Debug)]
pub struct HipDeviceInfo {
    pub ordinal: i32,
    pub name: String,
    /// Full target ID, e.g. `gfx942:sramecc+:xnack-` (what hiprtc consumes).
    pub arch: String,
    pub wavefront: i32,
    pub compute_units: i32,
    pub total_mem: usize,
    pub runtime_version: i32,
    /// True if the device is an integrated GPU (APU) sharing host physical RAM.
    pub is_integrated: bool,
}

fn scan_gfx(buf: &[u8]) -> Option<String> {
    // hipDeviceProp_t's layout changes between ROCm releases; the arch name is
    // the only NUL-terminated string in it that starts "gfx<digit>".
    let mut i = 0;
    while i + 4 < buf.len() {
        if &buf[i..i + 3] == b"gfx"
            && buf[i + 3].is_ascii_alphanumeric()
            && (i == 0 || buf[i - 1] == 0)
        {
            let end = buf[i..].iter().position(|&b| b == 0).map(|e| i + e)?;
            let s = std::str::from_utf8(&buf[i..end]).ok()?;
            if s.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == ':' || c == '+' || c == '-')
            {
                return Some(s.to_string());
            }
        }
        i += 1;
    }
    None
}

fn query_device(ordinal: i32) -> Result<HipDeviceInfo, String> {
    let a = api().map_err(|_| LOAD_ERROR.get().cloned().unwrap_or_default())?;
    // SAFETY: plain HIP queries into owned buffers.
    unsafe {
        let mut name = [0 as c_char; 256];
        if let Some(f) = a.device_get_name {
            f(name.as_mut_ptr(), 256, ordinal);
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        let attr = |id: c_int| -> i32 {
            let mut v = 0;
            match a.device_get_attribute {
                Some(f) if f(&mut v, id, ordinal) == 0 => v,
                _ => 0,
            }
        };
        let mut wavefront = attr(87);
        let compute_units = attr(63);
        let mut total_mem = 0usize;
        if let Some(f) = a.device_total_mem {
            f(&mut total_mem, ordinal);
        }
        let runtime_version = runtime_version();
        let arch = match std::env::var(HIP_ARCH_ENV).ok().filter(|s| !s.is_empty()) {
            Some(a) => a,
            None => {
                let mut buf = vec![0u8; 1 << 16];
                // Either struct layout works: the scan looks for the
                // NUL-terminated `gfx…` target string, not a field offset.
                let detected = match a.get_device_properties.or(a.get_device_properties_legacy) {
                    Some(f) if f(buf.as_mut_ptr() as *mut c_void, ordinal) == 0 => scan_gfx(&buf),
                    _ => None,
                };
                detected.ok_or_else(|| {
                    format!("could not detect the device's gfx target; set {HIP_ARCH_ENV} (e.g. gfx942)")
                })?
            }
        };
        if wavefront != 32 && wavefront != 64 {
            // gfx9 (GCN/CDNA) is wave64; gfx10+ (RDNA) defaults to wave32.
            wavefront = if arch.starts_with("gfx9") { 64 } else { 32 };
        }
        let is_integrated = attr(16) != 0
            || attr(18) != 0
            || arch.starts_with("gfx1103")
            || arch.starts_with("gfx115")
            || arch.starts_with("gfx1035")
            || arch.starts_with("gfx1036")
            || arch.starts_with("gfx1033")
            || arch.starts_with("gfx902")
            || arch.starts_with("gfx909")
            || arch.starts_with("gfx90c")
            || name.contains("Radeon Graphics")
            || name.contains("Radeon(TM) Graphics");
        Ok(HipDeviceInfo {
            ordinal,
            name,
            arch,
            wavefront,
            compute_units,
            total_mem,
            runtime_version,
            is_integrated,
        })
    }
}

/// True if the current device is an integrated GPU (APU) sharing host physical memory.
pub fn is_integrated_gpu() -> bool {
    device_info().map(|d| d.is_integrated).unwrap_or(false)
}

/// `hipRuntimeGetVersion`, or 0 when unavailable. Part of the code-object
/// cache key; needs no device.
pub fn runtime_version() -> i32 {
    let mut v = 0;
    if let Ok(a) = api() {
        if let Some(f) = a.runtime_get_version {
            // SAFETY: integer out-parameter.
            unsafe { f(&mut v) };
        }
    }
    v
}

/// Device info for the calling thread's current device (cached per ordinal).
pub fn device_info() -> BoltResult<HipDeviceInfo> {
    static CACHE: OnceLock<parking_lot::Mutex<std::collections::HashMap<i32, HipDeviceInfo>>> =
        OnceLock::new();
    let mut d: c_int = 0;
    // SAFETY: integer out-parameter.
    let rc = unsafe { call!(get_device(&mut d)) };
    if rc != CUDA_SUCCESS {
        return Err(BoltError::CudaWithCode {
            code: rc,
            message: LOAD_ERROR
                .get()
                .cloned()
                .unwrap_or_else(|| "hipGetDevice failed".into()),
        });
    }
    let cache = CACHE.get_or_init(Default::default);
    if let Some(i) = cache.lock().get(&d) {
        return Ok(i.clone());
    }
    let info = query_device(d).map_err(BoltError::Cuda)?;
    log::info!(
        "craton-bolt HIP backend: device {} '{}' arch {} wave{} CUs {} mem {} GiB (integrated: {}) runtime {}",
        info.ordinal,
        info.name,
        info.arch,
        info.wavefront,
        info.compute_units,
        info.total_mem >> 30,
        info.is_integrated,
        info.runtime_version
    );
    cache.lock().insert(d, info.clone());
    Ok(info)
}

// ---------------------------------------------------------------------------
// Kernel build: PTX -> HIP C++ -> hiprtc -> code object -> module
// ---------------------------------------------------------------------------

/// 128-bit FNV-1a; stable across builds and Rust versions (the code-object
/// cache key must survive a recompiled binary).
fn fnv128(parts: &[&[u8]]) -> u128 {
    let mut h: u128 = 0x6c62272e07bb014262b821756295c58d;
    for p in parts {
        for &b in *p {
            h ^= b as u128;
            h = h.wrapping_mul(0x0000000001000000000000000000013B);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000000001000000000000000000013B);
    }
    h
}

fn cache_dir() -> Option<std::path::PathBuf> {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        match std::env::var_os(HIP_CACHE_DIR_ENV) {
            Some(v) if v == "off" || v == "0" => return None,
            Some(v) if !v.is_empty() => return Some(v.into()),
            _ => {}
        }
        let base = std::env::var_os("XDG_CACHE_HOME")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache"))
            })
            .or_else(|| std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from))?;
        Some(base.join("craton-bolt").join("hip"))
    })
    .clone()
}

fn hiprtc_options(arch: &str) -> Vec<String> {
    let mut o = vec![
        format!("--offload-arch={arch}"),
        "-O3".to_string(),
        "-std=c++17".to_string(),
        // PTX `add`/`mul` with `.rn` are two roundings; never contract.
        "-ffp-contract=off".to_string(),
        // The translated code reads one buffer through several pointer types
        // (PTX memory is untyped).
        "-fno-strict-aliasing".to_string(),
        "-w".to_string(),
    ];
    if std::env::var(HIP_SAFE_FP_ATOMICS_ENV).ok().as_deref() != Some("1") {
        // Bolt's buffers are hipMalloc'd (coarse-grained), where hardware FP
        // atomics are exact; without this flag every float atomicAdd/Min/Max
        // becomes a CAS loop.
        // NOTE: -munsafe-fp-atomics is supported on CDNA (gfx9). On RDNA (gfx10/gfx11)
        // or APUs, clang/hiprtc rejects or does not support this flag.
        if arch.starts_with("gfx9") {
            o.push("-munsafe-fp-atomics".to_string());
        }
    }
    if let Ok(extra) = std::env::var(HIPRTC_FLAGS_ENV) {
        o.extend(extra.split_whitespace().map(str::to_string));
    }
    o
}

fn hiprtc_compile(src: &str, name: &str, opts: &[String]) -> BoltResult<Vec<u8>> {
    let r = rtc()?;
    let csrc = CString::new(src).map_err(|e| BoltError::Cuda(e.to_string()))?;
    let cname = CString::new(format!("{name}.hip")).unwrap_or_default();
    let copts: Vec<CString> = opts
        .iter()
        .map(|s| CString::new(s.as_str()).unwrap_or_default())
        .collect();
    let ptrs: Vec<*const c_char> = copts.iter().map(|c| c.as_ptr()).collect();
    let mut prog: Prog = std::ptr::null_mut();
    // SAFETY: hiprtc C API per `hiprtc.h`; buffers sized from *Size queries.
    unsafe {
        let rc = (r.create)(
            &mut prog,
            csrc.as_ptr(),
            cname.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        if rc != 0 {
            return Err(BoltError::Cuda(format!(
                "hiprtcCreateProgram failed ({rc})"
            )));
        }
        let rc = (r.compile)(prog, ptrs.len() as c_int, ptrs.as_ptr());
        let mut n = 0usize;
        (r.log_size)(prog, &mut n);
        let log = if n > 1 {
            let mut buf = vec![0u8; n];
            (r.log)(prog, buf.as_mut_ptr() as *mut c_char);
            String::from_utf8_lossy(&buf)
                .trim_end_matches('\0')
                .trim()
                .to_string()
        } else {
            String::new()
        };
        if rc != 0 {
            (r.destroy)(&mut prog);
            return Err(BoltError::CudaWithCode {
                code: HIP_ERROR_KERNEL_BUILD,
                message: format!(
                    "hiprtc failed to compile translated kernel {name} (hiprtc {rc}): {log}"
                ),
            });
        }
        let mut sz = 0usize;
        (r.code_size)(prog, &mut sz);
        let mut code = vec![0u8; sz];
        (r.code)(prog, code.as_mut_ptr() as *mut c_char);
        (r.destroy)(&mut prog);
        if code.is_empty() {
            return Err(BoltError::Cuda(format!(
                "hiprtc produced an empty code object for {name}"
            )));
        }
        Ok(code)
    }
}

/// Translate a PTX module and compile it for `arch` (or fetch the cached code
/// object). Needs hiprtc but no device, so it doubles as a compile gate on
/// machines without an AMD GPU. Returns the first kernel's name, the code
/// object, and the cache file it lives in (if caching is on).
pub fn build_code_object(
    ptx: &str,
    arch: &str,
    runtime_version: i32,
) -> BoltResult<(String, Vec<u8>, Option<std::path::PathBuf>)> {
    let rendered = ptx_hip::translate(ptx, Dialect::Hip).map_err(|e| BoltError::CudaWithCode {
        code: HIP_ERROR_KERNEL_BUILD,
        message: format!("PTX -> HIP translation failed: {e}"),
    })?;
    let name = rendered
        .kernels
        .first()
        .cloned()
        .unwrap_or_else(|| "kernel".into());
    crate::jit::kernel_dialect::dump_translated(&name, &rendered.source);
    let opts = hiprtc_options(arch);
    let mut rtc_ver = String::new();
    if let Ok(r) = rtc() {
        if let Some(v) = r.version {
            let (mut ma, mut mi) = (0, 0);
            // SAFETY: integer out-parameters.
            unsafe { v(&mut ma, &mut mi) };
            rtc_ver = format!("{ma}.{mi}");
        }
    }
    let key = fnv128(&[
        rendered.source.as_bytes(),
        arch.as_bytes(),
        opts.join(" ").as_bytes(),
        rtc_ver.as_bytes(),
        runtime_version.to_string().as_bytes(),
    ]);
    let path = cache_dir().map(|d| d.join(format!("{name}-{key:032x}.co")));
    if let Some(c) = path
        .as_ref()
        .and_then(|p| std::fs::read(p).ok())
        .filter(|c| !c.is_empty())
    {
        return Ok((name, c, path));
    }
    let t0 = std::time::Instant::now();
    let c = hiprtc_compile(&rendered.source, &name, &opts)?;
    log::debug!("hiprtc compiled {name} for {arch} in {:?}", t0.elapsed());
    if let Some(p) = &path {
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        // Write-then-rename so a concurrent reader never sees a torn file.
        let tmp = p.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::write(&tmp, &c).is_ok() {
            let _ = std::fs::rename(&tmp, p);
        }
    }
    Ok((name, c, path))
}

/// Translate a PTX module, compile it for the current device (or fetch the
/// cached code object), and load it. Returns the raw `hipModule_t`.
pub fn load_module_from_ptx(ptx: &str) -> BoltResult<CUmodule> {
    let info = device_info()?;
    let (name, code, path) = build_code_object(ptx, &info.arch, info.runtime_version)?;
    let mut module: *mut c_void = std::ptr::null_mut();
    // SAFETY: `code` is a complete code object produced by hiprtc.
    let rc = unsafe {
        call!(module_load_data(
            &mut module,
            code.as_ptr() as *const c_void
        ))
    };
    if rc != CUDA_SUCCESS {
        if let Some(p) = &path {
            let _ = std::fs::remove_file(p);
        }
        return Err(BoltError::CudaWithCode {
            code: rc,
            message: format!("hipModuleLoadData({name}) failed"),
        });
    }
    Ok(module)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// hiprtc compile gate for the HIP dialect, no GPU needed: every
    /// committed corpus module must compile for each target in
    /// `BOLT_HIPRTC_TEST_ARCHS` (comma list, e.g. `gfx90a,gfx942,gfx1100`).
    /// Skipped when unset; needs libhiprtc (`BOLT_HIPRTC_LIB`).
    #[test]
    fn hiprtc_compiles_committed_corpus() {
        let Ok(archs) = std::env::var("BOLT_HIPRTC_TEST_ARCHS") else {
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("ptx_corpus");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "ptx"))
            .collect();
        files.sort();
        let mut failures = Vec::new();
        for arch in archs.split(',').map(str::trim).filter(|a| !a.is_empty()) {
            for f in &files {
                let ptx = std::fs::read_to_string(f).unwrap();
                if let Err(e) = build_code_object(&ptx, arch, 0) {
                    failures.push(format!("{arch} {}: {e}", f.display()));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures.join("\n\n")
        );
    }

    /// Pre-warm the on-disk code-object cache: compile every `.ptx` under
    /// `BOLT_HIP_PREWARM_DIR` for `BOLT_HIP_PREWARM_ARCH` (default: the
    /// current device's target) on all cores, keyed exactly as the runtime
    /// loader keys them. Bolt's PTX does not depend on the device, so a corpus
    /// harvested on any GPU (`BOLT_PTX_DUMP_DIR`) warms an AMD box before its
    /// first test run. Skipped when unset. Run several processes with
    /// `BOLT_HIP_PREWARM_SHARD=i/n` for parallelism (`scripts/amd/remote.sh`).
    #[test]
    fn hiprtc_prewarm_cache() {
        let Some(dir) = std::env::var_os("BOLT_HIP_PREWARM_DIR") else {
            return;
        };
        let (arch, rt) = match std::env::var("BOLT_HIP_PREWARM_ARCH") {
            Ok(a) if !a.is_empty() => (a, runtime_version()),
            _ => {
                let info = device_info().expect("no BOLT_HIP_PREWARM_ARCH and no HIP device");
                (info.arch, info.runtime_version)
            }
        };
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "ptx"))
            .collect();
        files.sort();
        // hiprtc serialises compiles inside one process (comgr holds a global
        // lock), so parallelism comes from processes: `BOLT_HIP_PREWARM_SHARD=i/n`
        // keeps every n-th file starting at i, and the caller runs n of them.
        if let Ok(shard) = std::env::var("BOLT_HIP_PREWARM_SHARD") {
            let (i, n) = shard
                .split_once('/')
                .expect("BOLT_HIP_PREWARM_SHARD is i/n");
            let (i, n): (usize, usize) = (i.parse().unwrap(), n.parse().unwrap());
            files = files
                .into_iter()
                .enumerate()
                .filter(|(k, _)| k % n == i)
                .map(|(_, f)| f)
                .collect();
        }
        let threads = 2;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let failed = parking_lot::Mutex::new(Vec::new());
        let t0 = std::time::Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(f) = files.get(i) else { break };
                    let ptx = std::fs::read_to_string(f).unwrap();
                    if let Err(e) = build_code_object(&ptx, &arch, rt) {
                        failed.lock().push(format!("{}: {e}", f.display()));
                    }
                });
            }
        });
        eprintln!(
            "prewarmed {} modules for {arch} on {threads} threads in {:?}",
            files.len(),
            t0.elapsed()
        );
        let failed = failed.into_inner();
        assert!(
            failed.is_empty(),
            "{} failed:\n{}",
            failed.len(),
            failed.join("\n\n")
        );
    }

    #[test]
    fn pool_size_classes_cover_the_request_with_bounded_slack() {
        for n in [1usize << 20, (1 << 20) + 1, 800 << 20, (8 << 30) + 12345] {
            let c = pool::class_of(n);
            assert!(c >= n && c as f64 <= n as f64 * 1.26, "{n} -> {c}");
        }
        // sizes within one class share it
        assert_eq!(
            pool::class_of(900 << 20),
            pool::class_of((900 << 20) + 4096)
        );
    }

    #[test]
    fn pool_keeps_only_pointers_it_handed_out() {
        assert!(!pool::give_back(0xdead_beef)); // never adopted: the caller must really free it
        pool::adopt(0, 0x1000, 4 << 20);
        assert!(pool::give_back(0x1000));
        assert_eq!(pool::take(0, 4 << 20), Some(0x1000));
        assert_eq!(pool::take(0, 4 << 20), None);
        assert!(pool::give_back(0x1000)); // a pointer handed out by take is live again
        assert_eq!(pool::drain(), vec![0x1000]);
    }

    #[test]
    fn gfx_scan_finds_target_id_anywhere_in_props() {
        let mut buf = vec![0u8; 1024];
        buf[..19].copy_from_slice(b"AMD Instinct MI300X");
        let at = 700;
        let s = b"gfx942:sramecc+:xnack-";
        buf[at..at + s.len()].copy_from_slice(s);
        assert_eq!(scan_gfx(&buf).as_deref(), Some("gfx942:sramecc+:xnack-"));
        assert_eq!(scan_gfx(&[0u8; 64]), None);
    }

    #[test]
    fn attribute_map_covers_what_bolt_queries() {
        assert_eq!(map_attribute(75), Some(23));
        assert_eq!(map_attribute(76), Some(61));
        assert_eq!(map_attribute(10), Some(87));
        assert_eq!(map_attribute(16), Some(63));
        assert_eq!(map_attribute(18), Some(16)); // INTEGRATED
        assert_eq!(map_attribute(19), Some(3)); // CAN_MAP_HOST_MEMORY
        assert_eq!(map_attribute(41), Some(85)); // UNIFIED_ADDRESSING
        assert_eq!(map_attribute(87), Some(4)); // CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM
        assert_eq!(map_attribute(12345), None);
    }

    #[test]
    fn hiprtc_options_guard_fp_atomics_by_arch() {
        let cdna = hiprtc_options("gfx942");
        assert!(cdna.contains(&"-munsafe-fp-atomics".to_string()));

        let rdna3 = hiprtc_options("gfx1100");
        assert!(!rdna3.contains(&"-munsafe-fp-atomics".to_string()));

        let apu = hiprtc_options("gfx1103");
        assert!(!apu.contains(&"-munsafe-fp-atomics".to_string()));
    }

    #[test]
    fn apu_target_scan_matches() {
        assert!(scan_gfx(b"gfx1103\0").is_some());
        assert!(scan_gfx(b"gfx1150\0").is_some());
    }

    #[test]
    fn fnv_key_is_stable() {
        assert_eq!(fnv128(&[b"abc"]), fnv128(&[b"abc"]));
        assert_ne!(fnv128(&[b"ab", b"c"]), fnv128(&[b"a", b"bc"]));
    }

    #[test]
    fn missing_runtime_is_a_clean_error_not_a_panic() {
        if api().is_ok() {
            return; // a real ROCm install is present
        }
        let mut n = 0;
        // SAFETY: integer out-parameter.
        let rc = unsafe { shims::cuDeviceGetCount(&mut n) };
        assert_eq!(rc, HIP_ERROR_LIBRARY_MISSING);
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: out-parameter receives a static/owned C string.
        unsafe { shims::cuGetErrorString(rc, &mut p) };
        let msg = unsafe { CStr::from_ptr(p) }.to_string_lossy();
        assert!(msg.contains("libamdhip64"), "{msg}");
    }

    /// `cuLaunchKernel` and `hipModuleLaunchKernel` both take grid X/Y/Z
    /// before block X/Y/Z; a transposition would still "work" for 1-D
    /// launches of some sizes, so pin the positional mapping explicitly.
    #[test]
    fn launch_argument_order() {
        let src = include_str!("hip_sys.rs");
        let launch = src.split("pub unsafe fn cuLaunchKernel(").nth(1).unwrap();
        let call = launch.split("call!(module_launch_kernel(").nth(1).unwrap();
        let args: Vec<&str> = call
            .split(')')
            .next()
            .unwrap()
            .split(',')
            .map(str::trim)
            .collect();
        assert_eq!(
            &args[..8],
            &[
                "f",
                "grid_dim_x",
                "grid_dim_y",
                "grid_dim_z",
                "block_dim_x",
                "block_dim_y",
                "block_dim_z",
                "shared_mem_bytes"
            ]
        );
    }
}
