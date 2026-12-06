// SPDX-License-Identifier: AGPL-3.0-only
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CUDA_STUB");

    // --- Auto-rotating codegen fingerprint ------------------------------
    //
    // Hash the codegen-relevant source — the whole `src/jit/*.rs` tree
    // PLUS the `src/plan/physical_plan.rs` plan IR that codegen lowers
    // into PTX — into a stable hex digest and export it as
    // `BOLT_CODEGEN_FINGERPRINT`. The disk PTX cache
    // (src/jit/disk_cache.rs) reads it via `option_env!` and folds it
    // into the codegen salt, so ANY change to PTX-emitting source (or to
    // the plan shape it lowers) automatically rotates the on-disk cache
    // key — removing the manual `CODEGEN_VERSION` bump as a single point
    // of failure (it remains as a complementary in-release guard; the
    // fingerprint is additive).
    //
    // The digest is deterministic: files are hashed in sorted *relative
    // path* order and only file *bytes* (plus the bare relative path)
    // feed the hash — no timestamps, no absolute paths. If a directory or
    // file can't be read we emit nothing rather than panicking, so the
    // consumer falls back to `CODEGEN_VERSION` + crate version alone
    // (never weaker).
    emit_codegen_fingerprint();

    // --- GRACEFUL DEGRADATION CONTRACT (GPU-less hosts) -----------------
    //
    // This build script NEVER hard-fails (panics / nonzero exit) because a
    // CUDA toolkit is absent. Two distinct cases are both made to succeed on
    // a GPU-less host so `cargo package`, docs.rs, and cuda-stub/type-check
    // CI all work:
    //
    //   1. cuda-stub feature ON  -> skip CUDA discovery entirely and return
    //      below. No `-L` search paths are needed because the stub does not
    //      link the real driver. (Engine::new returns Err at runtime.)
    //   2. real build, no toolkit -> CUDA discovery below finds no lib dir
    //      and emits actionable `cargo:warning=` lines, then RETURNS normally
    //      (see the `!cuda_lib_found` block). The build proceeds; only a real
    //      link step (which a GPU-less `cargo package`/`cargo check` does not
    //      reach) would later fail, with the warning already pointing at the
    //      cuda-stub escape hatch.
    //
    // No build-time code generator or network fetch is invoked here.
    //
    // Skip CUDA discovery when building with the `cuda-stub` feature
    // (e.g. on docs.rs or CUDA-less hosts).
    if std::env::var_os("CARGO_FEATURE_CUDA_STUB").is_some() {
        return;
    }

    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    // Track whether any CUDA library search path was emitted below. A real
    // (non-stub) build links against `cuda.lib` / `libcuda.so`; if no lib
    // directory is discovered, the build will fail at LINK time with an
    // obscure "cannot find -lcuda" / "unresolved external symbol" error. We
    // surface a clear, actionable `cargo:warning=` up front so the failure is
    // self-explanatory and points at the CUDA-less escape hatch.
    let mut cuda_lib_found = false;

    // Check CUDA_PATH environment variable first.
    //
    // V-16: CUDA_PATH is a TRUSTED build-environment input. We use it verbatim
    // to add a linker search path (`-L`), which is the standard contract for
    // `*-sys` crates. Pointing CUDA_PATH at an attacker-controlled directory
    // is equivalent to build-host compromise (it can make the linker pick up
    // malicious import libraries), so we do not attempt to sandbox or validate
    // it beyond the exists() gating below — securing the build environment is a
    // prerequisite, not something build.rs can enforce.
    let target_os =
        std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| std::env::consts::OS.to_string());
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH")
        .unwrap_or_else(|_| std::env::consts::ARCH.to_string());

    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let path = std::path::PathBuf::from(cuda_path);
        if target_os == "windows" {
            let lib_path = path.join("lib").join("x64");
            if lib_path.exists() {
                println!("cargo:rustc-link-search=native={}", lib_path.display());
                cuda_lib_found = true;
            }
        } else {
            for candidate in cuda_lib_candidates(Some(&path), &target_arch) {
                if candidate.exists() {
                    println!("cargo:rustc-link-search=native={}", candidate.display());
                    cuda_lib_found = true;
                }
            }
        }
    } else {
        // Fallbacks if CUDA_PATH is not set.
        if target_os == "windows" {
            // Check default installation directory structure.
            // On Windows, the standard path is C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\vX.Y\lib\x64.
            // Collect all matching entries and sort by version descending so the
            // highest-version install (e.g. v12.6 beats v12.4 beats v11.8) wins.
            //
            // V-16: parse the "vMAJOR.MINOR" directory name into numeric
            // (major, minor) and sort by that, NOT lexicographically. A plain
            // string sort puts "v9.0" above "v12.0" (because '9' > '1'),
            // selecting an older CUDA. Directories that don't parse sort lowest
            // ((0, 0)) rather than panicking, preserving the exists()-gating
            // behavior below.
            fn parse_cuda_version(name: &std::ffi::OsStr) -> (u32, u32) {
                let s = name.to_string_lossy();
                let digits = s.strip_prefix('v').unwrap_or(&s);
                let mut parts = digits.split('.');
                let major = parts.next().and_then(|p| p.parse::<u32>().ok());
                let minor = parts.next().and_then(|p| p.parse::<u32>().ok());
                match major {
                    Some(major) => (major, minor.unwrap_or(0)),
                    None => (0, 0),
                }
            }
            let base_dir =
                std::path::Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
            if base_dir.exists() {
                if let Ok(entries) = std::fs::read_dir(base_dir) {
                    let mut entries: Vec<_> = entries.flatten().collect();
                    entries.sort_by_key(|b| std::cmp::Reverse(parse_cuda_version(&b.file_name())));
                    for entry in entries {
                        let path = entry.path();
                        let lib_path = path.join("lib").join("x64");
                        if lib_path.exists() {
                            println!("cargo:rustc-link-search=native={}", lib_path.display());
                            cuda_lib_found = true;
                            break;
                        }
                    }
                }
            }
        } else {
            // Standard Linux/Unix paths (x86_64, SBSA server ARM64, L4T/Tegra).
            for candidate in cuda_lib_candidates(None, &target_arch) {
                if candidate.exists() {
                    println!("cargo:rustc-link-search=native={}", candidate.display());
                    cuda_lib_found = true;
                }
            }
        }
    }

    // No CUDA library directory was discovered. This is NOT a stub build
    // (CARGO_FEATURE_CUDA_STUB was handled and returned above), so the crate
    // will try to link against the real CUDA driver and fail at the link
    // stage. Emit a clear, actionable warning rather than letting the build
    // die later with a cryptic linker error.
    if !cuda_lib_found {
        println!(
            "cargo:warning=craton-bolt: no CUDA library directory found \
             (checked CUDA_PATH and the standard install locations). This is a \
             real (non-stub) build, so it WILL FAIL at link time with an \
             unresolved CUDA driver symbol / \"cannot find -lcuda\" error."
        );
        println!(
            "cargo:warning=craton-bolt: to build WITHOUT a CUDA toolkit \
             (type-check / docs.rs / CUDA-less CI), use the cuda-stub feature: \
             `cargo build --no-default-features --features cuda-stub`. To build \
             the real GPU path, install a CUDA Toolkit >= 12 and set CUDA_PATH \
             (or place it under the standard install root)."
        );
    }
}

// ---------------------------------------------------------------------------
// Codegen fingerprint: auto-rotate the disk PTX cache key on codegen changes.
// ---------------------------------------------------------------------------
//
// Computes a stable hex digest over the codegen-relevant source — every
// `src/jit/*.rs` file PLUS `src/plan/physical_plan.rs` (the plan IR that
// codegen lowers into PTX) — and emits it as
// `cargo:rustc-env=BOLT_CODEGEN_FINGERPRINT=<digest>`, plus a
// `rerun-if-changed` on each hashed directory/file so the digest recomputes
// whenever the codegen surface changes.
//
// The hash is a self-contained 128-bit FNV-1a fold (no external crate): for
// each file, in sorted *relative-path* order, we mix in the relative path,
// the byte length, and the raw file bytes. Sorted order + relative-path-only
// (no absolute paths) + no timestamps make the digest reproducible across
// hosts and checkouts for identical source. Using the full relative path
// (e.g. `src/plan/physical_plan.rs`, not just `physical_plan.rs`) as the
// domain separator keeps files from distinct directories from aliasing.
fn emit_codegen_fingerprint() {
    use std::path::{Path, PathBuf};

    // Always re-run when the codegen dir changes (file added/removed/edited)
    // or the explicitly-named plan file changes.
    println!("cargo:rerun-if-changed=src/jit");
    println!("cargo:rerun-if-changed=src/plan/physical_plan.rs");

    // Collect `(relpath, abspath)` for every readable codegen-relevant file,
    // sorted by relative path so the hash is order-independent of the OS
    // directory listing.
    let mut files: Vec<(String, PathBuf)> = Vec::new();

    // 1. Every `*.rs` file in the `src/jit` codegen tree.
    let jit_dir = Path::new("src/jit");
    let Ok(entries) = std::fs::read_dir(jit_dir) else {
        // Codegen dir unreadable: fall back gracefully — emit no env var so
        // `option_env!` resolves to `None` and the salt uses CODEGEN_VERSION
        // + crate version alone (i.e. prior behaviour, never weaker).
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".rs") {
            files.push((format!("src/jit/{name}"), path));
        }
    }

    // 2. The plan IR codegen lowers from. A change to PhysicalPlan can alter
    //    emitted PTX for an otherwise-identical query, so it is part of the
    //    codegen surface even though it lives outside `src/jit`. If it is
    //    unreadable we fall back gracefully (emit nothing) like the dir case.
    let plan_path = PathBuf::from("src/plan/physical_plan.rs");
    if !plan_path.is_file() {
        return;
    }
    files.push(("src/plan/physical_plan.rs".to_string(), plan_path));

    files.sort_by(|a, b| a.0.cmp(&b.0));

    // 128-bit FNV-1a, split into two 64-bit lanes seeded with distinct
    // offset bases so the digest is wider than a single u64 (cheap collision
    // headroom) without pulling in a hashing crate.
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hi: u64 = FNV_OFFSET;
    let mut lo: u64 = FNV_OFFSET ^ 0x5555_5555_5555_5555;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            hi ^= u64::from(b);
            hi = hi.wrapping_mul(FNV_PRIME);
            lo ^= u64::from(b).rotate_left(1);
            lo = lo.wrapping_mul(FNV_PRIME);
        }
    };

    for (relpath, path) in &files {
        // Re-run codegen fingerprinting when this individual file changes
        // (the `src/jit` and plan-file rerun lines above already cover
        // additions/removals; this pins per-file content edits too).
        println!("cargo:rerun-if-changed={}", path.display());
        let Ok(bytes) = std::fs::read(path) else {
            // Skip an unreadable file rather than panicking; the directory
            // rerun-if-changed still covers it on a later successful build.
            continue;
        };
        // Domain-separate relpath | length | content so two files can't
        // alias by, e.g., shifting a byte across a file boundary or moving
        // identical bytes between directories.
        mix(relpath.as_bytes());
        mix(&[0x1f]); // unit separator between path and content
        mix(&(bytes.len() as u64).to_le_bytes());
        mix(&bytes);
        mix(&[0x1e]); // record separator between files
    }

    // Emit a fixed-width 32-char lowercase hex digest (same shape as the
    // disk cache's other keys). The consumer (codegen_salt) renders it as
    // `fp<digest>`.
    println!(
        "cargo:rustc-env=BOLT_CODEGEN_FINGERPRINT={:016x}{:016x}",
        hi, lo
    );
}

fn cuda_lib_candidates(
    cuda_root: Option<&std::path::Path>,
    target_arch: &str,
) -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;

    let mut paths = Vec::new();
    let mut stubs = Vec::new();
    let push_root = |paths: &mut Vec<PathBuf>, stubs: &mut Vec<PathBuf>, root: &std::path::Path| {
        match target_arch {
            "x86_64" => {
                paths.push(root.join("targets/x86_64-linux/lib"));
                stubs.push(root.join("targets/x86_64-linux/lib/stubs"));
            }
            "aarch64" => {
                // Grace Hopper / Grace Blackwell / DGX Spark (SBSA)
                paths.push(root.join("targets/sbsa-linux/lib"));
                stubs.push(root.join("targets/sbsa-linux/lib/stubs"));
                // Jetson Orin / Thor (L4T / JetPack)
                paths.push(root.join("targets/aarch64-linux/lib"));
                stubs.push(root.join("targets/aarch64-linux/lib/stubs"));
            }
            _ => {}
        }
        paths.push(root.join("lib64"));
        stubs.push(root.join("lib64/stubs"));
        paths.push(root.join("lib"));
    };

    if let Some(root) = cuda_root {
        push_root(&mut paths, &mut stubs, root);
    } else {
        push_root(
            &mut paths,
            &mut stubs,
            std::path::Path::new("/usr/local/cuda"),
        );
        match target_arch {
            "x86_64" => {
                paths.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
                stubs.push(PathBuf::from("/usr/lib/x86_64-linux-gnu/stubs"));
            }
            "aarch64" => {
                // On Ubuntu L4T (JetPack), libcuda.so.1 lives inside tegra/.
                paths.push(PathBuf::from("/usr/lib/aarch64-linux-gnu/tegra"));
                paths.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
                stubs.push(PathBuf::from("/usr/lib/aarch64-linux-gnu/stubs"));
                paths.push(PathBuf::from("/usr/lib64"));
            }
            _ => {}
        }
        paths.push(PathBuf::from("/opt/cuda/lib64"));
        stubs.push(PathBuf::from("/opt/cuda/lib64/stubs"));
    }

    // Search real driver libraries before toolkit stubs so stubs never shadow libcuda.so.
    paths.extend(stubs);
    paths
}
