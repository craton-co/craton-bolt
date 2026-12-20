// SPDX-License-Identifier: Apache-2.0

//! NVRTC-backed oracle for the PTX → HIP C++ translator (`--features
//! nvrtc-oracle`, `BOLT_KERNEL_DIALECT=hip-cpp`).
//!
//! The C++ the AMD backend compiles with hiprtc is, for Bolt's PTX subset,
//! also valid CUDA C++ once the vendor-intrinsic prelude is swapped
//! ([`super::ptx_hip::Dialect::Cuda`]). Compiling it with NVRTC and running it
//! on an NVIDIA GPU therefore executes *the translator's output* — every
//! register cast, saturating conversion, shuffle-lane computation and shared
//! window offset — against the same engine tests that validate the original
//! PTX. NVRTC is opened at first use; nothing is linked.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::OnceLock;

use crate::cuda::cuda_sys;
use crate::error::{BoltError, BoltResult};

use super::ptx_hip::{self, Dialect};

/// Environment variable overriding the NVRTC shared-library path.
pub const NVRTC_LIB_ENV: &str = "BOLT_NVRTC_LIB";

type Prog = *mut c_void;
type CreateFn = unsafe extern "C" fn(
    *mut Prog,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type CompileFn = unsafe extern "C" fn(Prog, c_int, *const *const c_char) -> c_int;
type SizeFn = unsafe extern "C" fn(Prog, *mut usize) -> c_int;
type GetFn = unsafe extern "C" fn(Prog, *mut c_char) -> c_int;
type DestroyFn = unsafe extern "C" fn(*mut Prog) -> c_int;
type ErrStrFn = unsafe extern "C" fn(c_int) -> *const c_char;

struct Nvrtc {
    _lib: libloading::Library,
    create: CreateFn,
    compile: CompileFn,
    ptx_size: SizeFn,
    ptx: GetFn,
    log_size: SizeFn,
    log: GetFn,
    destroy: DestroyFn,
    err: ErrStrFn,
}

fn candidates() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os(NVRTC_LIB_ENV) {
        v.push(p.into());
    }
    #[cfg(windows)]
    {
        let names = [
            "nvrtc64_130_0.dll",
            "nvrtc64_120_0.dll",
            "nvrtc64_112_0.dll",
        ];
        if let Some(root) = std::env::var_os("CUDA_PATH") {
            let root = std::path::PathBuf::from(root);
            for sub in ["bin\\x64", "bin"] {
                for n in names {
                    v.push(root.join(sub).join(n));
                }
            }
        }
        v.extend(names.iter().map(std::path::PathBuf::from));
    }
    #[cfg(not(windows))]
    {
        for n in ["libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"] {
            v.push(n.into());
            v.push(std::path::Path::new("/usr/local/cuda/lib64").join(n));
        }
    }
    v
}

unsafe fn open(path: &std::path::Path) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        // Resolve NVRTC's own dependency (`nvrtc-builtins*.dll`) from its
        // directory, not only from PATH.
        libloading::os::windows::Library::load_with_flags(
            path,
            libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH,
        )
        .map(Into::into)
    }
    #[cfg(not(windows))]
    {
        libloading::Library::new(path)
    }
}

fn nvrtc() -> BoltResult<&'static Nvrtc> {
    static LIB: OnceLock<Result<Nvrtc, String>> = OnceLock::new();
    LIB.get_or_init(|| {
        let mut tried = Vec::new();
        for c in candidates() {
            // SAFETY: loading a vendor library by name; symbols are resolved
            // below against their documented C signatures.
            let lib = match unsafe { open(&c) } {
                Ok(l) => l,
                Err(e) => {
                    tried.push(format!("{}: {e}", c.display()));
                    continue;
                }
            };
            // SAFETY: each symbol has the C ABI signature of `nvrtc.h`.
            unsafe {
                macro_rules! sym {
                    ($n:literal) => {
                        *lib.get($n)
                            .map_err(|e| format!("NVRTC symbol missing: {e}"))?
                    };
                }
                let n = Nvrtc {
                    create: sym!(b"nvrtcCreateProgram\0"),
                    compile: sym!(b"nvrtcCompileProgram\0"),
                    ptx_size: sym!(b"nvrtcGetPTXSize\0"),
                    ptx: sym!(b"nvrtcGetPTX\0"),
                    log_size: sym!(b"nvrtcGetProgramLogSize\0"),
                    log: sym!(b"nvrtcGetProgramLog\0"),
                    destroy: sym!(b"nvrtcDestroyProgram\0"),
                    err: sym!(b"nvrtcGetErrorString\0"),
                    _lib: lib,
                };
                return Ok(n);
            }
        }
        Err(format!(
            "NVRTC library not found (set {NVRTC_LIB_ENV}); tried: {}",
            tried.join("; ")
        ))
    })
    .as_ref()
    .map_err(|e| BoltError::Cuda(e.clone()))
}

fn compute_capability() -> (i32, i32) {
    const MAJOR: i32 = 75;
    const MINOR: i32 = 76;
    let dev = cuda_sys::current_device().unwrap_or(0);
    let (mut ma, mut mi) = (0, 0);
    // SAFETY: plain attribute queries into stack integers.
    unsafe {
        if cuda_sys::cuDeviceGetAttribute(&mut ma, MAJOR, dev) != cuda_sys::CUDA_SUCCESS
            || cuda_sys::cuDeviceGetAttribute(&mut mi, MINOR, dev) != cuda_sys::CUDA_SUCCESS
        {
            return (7, 0);
        }
    }
    (ma, mi)
}

/// Translate `ptx` to CUDA-dialect C++ and compile it with NVRTC; returns PTX
/// text the driver can load in place of the original.
pub(crate) fn compile_via_cpp(ptx: &str) -> BoltResult<String> {
    let rendered = ptx_hip::translate(ptx, Dialect::Cuda)
        .map_err(|e| BoltError::Cuda(format!("PTX -> C++ translation failed: {e}")))?;
    let name = rendered.kernels.first().cloned().unwrap_or_default();
    super::kernel_dialect::dump_translated(&name, &rendered.source);
    let api = nvrtc()?;
    let (ma, mi) = compute_capability();
    let src = CString::new(rendered.source).map_err(|e| BoltError::Cuda(e.to_string()))?;
    let pname = CString::new(format!("{name}.cu")).unwrap_or_default();
    let opts: Vec<CString> = [
        format!("--gpu-architecture=compute_{ma}{mi}"),
        "--fmad=false".into(),
        "--std=c++17".into(),
        "-w".into(),
    ]
    .into_iter()
    .map(|s| CString::new(s).unwrap_or_default())
    .collect();
    let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
    let mut prog: Prog = std::ptr::null_mut();
    // SAFETY: NVRTC C API used per its documented contract; every buffer is
    // sized from the matching *Size query.
    unsafe {
        let rc = (api.create)(
            &mut prog,
            src.as_ptr(),
            pname.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        if rc != 0 {
            return Err(BoltError::Cuda(format!(
                "nvrtcCreateProgram: {}",
                err_str(api, rc)
            )));
        }
        let rc = (api.compile)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr());
        if rc != 0 {
            let mut n = 0usize;
            (api.log_size)(prog, &mut n);
            let mut log = vec![0u8; n.max(1)];
            (api.log)(prog, log.as_mut_ptr() as *mut c_char);
            (api.destroy)(&mut prog);
            let log = String::from_utf8_lossy(&log)
                .trim_end_matches('\0')
                .to_string();
            return Err(BoltError::Cuda(format!(
                "NVRTC compile of translated {name} failed ({}): {log}",
                err_str(api, rc)
            )));
        }
        let mut n = 0usize;
        (api.ptx_size)(prog, &mut n);
        let mut out = vec![0u8; n.max(1)];
        (api.ptx)(prog, out.as_mut_ptr() as *mut c_char);
        (api.destroy)(&mut prog);
        let end = out.iter().position(|&b| b == 0).unwrap_or(out.len());
        out.truncate(end);
        String::from_utf8(out).map_err(|e| BoltError::Cuda(format!("NVRTC PTX is not UTF-8: {e}")))
    }
}

unsafe fn err_str(api: &Nvrtc, rc: c_int) -> String {
    let p = (api.err)(rc);
    if p.is_null() {
        format!("code {rc}")
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}
