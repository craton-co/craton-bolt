// SPDX-License-Identifier: Apache-2.0

//! PTX → HIP C++ translation: how Bolt's kernels run on AMD GPUs.
//!
//! Bolt generates every kernel as PTX text at query time. For AMD (and for
//! the NVIDIA-hosted oracle that checks this translator), the PTX is parsed
//! into a small structured IR ([`ir`]) and rendered as C++ ([`render`]) that
//! hiprtc compiles for the device's `gfx` target. The translation is exact
//! for the PTX subset Bolt emits and refuses — with the offending line —
//! anything outside it.
//!
//! Warp semantics: Bolt's PTX is written for 32-lane warps (full-mask
//! `shfl.sync`, `vote.sync`, `tid >> 5` warp indexing). The rendered code
//! scopes every warp primitive to an aligned group of 32 lanes, so a 64-wide
//! CDNA wavefront behaves as two independent 32-lane warps. See
//! `docs/AMD_GPU.md`.

pub mod ir;
pub mod parse;
mod prelude;
pub mod render;

pub use render::{Dialect, Rendered};

/// Translate one PTX module to C++ for `dialect`.
pub fn translate(ptx: &str, dialect: Dialect) -> Result<Rendered, String> {
    let m = parse::parse_module(ptx)?;
    render::render(&m, dialect)
}

#[cfg(test)]
mod tests;
