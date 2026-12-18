// SPDX-License-Identifier: Apache-2.0

//! Which kernel source the driver-load step consumes.
//!
//! * CUDA builds hand Bolt's PTX straight to the driver (ptxas) — the
//!   production path, unchanged.
//! * `--features hip` builds translate every PTX module to HIP C++
//!   ([`super::ptx_hip`]) and compile it with hiprtc; that happens inside the
//!   HIP backend and needs no switch.
//! * `--features nvrtc-oracle` CUDA builds may set
//!   `BOLT_KERNEL_DIALECT=hip-cpp`: each PTX module is then translated to the
//!   same C++ the AMD backend would compile, built by NVRTC, and loaded in
//!   place of the original PTX. Running the GPU test suite this way checks
//!   the translator's output numerically on NVIDIA hardware.
//!
//! `BOLT_HIP_DUMP_DIR` (either path) writes every translated source as
//! `<kernel>-<hash>.cpp` for inspection.

use std::sync::OnceLock;

/// Environment variable selecting the oracle path (see module docs).
pub const KERNEL_DIALECT_ENV: &str = "BOLT_KERNEL_DIALECT";
/// Environment variable naming a directory for translated C++ sources.
pub const HIP_DUMP_DIR_ENV: &str = "BOLT_HIP_DUMP_DIR";

/// True when PTX should be routed through the PTX → C++ translator and
/// NVRTC on a CUDA build.
#[cfg_attr(not(feature = "nvrtc-oracle"), allow(dead_code))]
pub(crate) fn oracle_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var(KERNEL_DIALECT_ENV).ok().as_deref(),
            Some("hip-cpp") | Some("hip") | Some("cpp")
        )
    })
}

/// Write a translated source to `BOLT_HIP_DUMP_DIR`, if set.
#[cfg_attr(not(any(feature = "nvrtc-oracle", feature = "hip")), allow(dead_code))]
pub(crate) fn dump_translated(kernel: &str, src: &str) {
    static DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
    let dir = DIR.get_or_init(|| {
        std::env::var_os(HIP_DUMP_DIR_ENV)
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    });
    if let Some(dir) = dir {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        src.hash(&mut h);
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(dir.join(format!("{kernel}-{:016x}.cpp", h.finish())), src);
    }
}
