// SPDX-License-Identifier: AGPL-3.0-only

//! Context-tagged pool of page-locked host buffers (`cuMemAllocHost_v2` / `cuMemFreeHost`).
//!
//! Every `cuMemAllocHost_v2` + `cuMemFreeHost` round-trip pins and unpins OS
//! virtual pages and updates GPU IOMMU mappings (~5–15 ms for multi-MB buffers
//! on Windows WDDM). Recycling page-locked host blocks across queries removes
//! that per-transfer kernel/driver tax for all async H2D/D2H callers
//! ([`crate::cuda::buffer::PinnedHostBuffer`] and default-flags
//! [`crate::cuda::async_copy::PinnedBuffer`]).
//!
//! Safety invariants match [`crate::cuda::stream_pool`]:
//! - Callers fence all recorded streams BEFORE calling [`free`].
//! - Each pooled block is tagged with the `CUcontext` active when freed; only
//!   callers on that same context may acquire or evict/drain it.
//! - [`drain`] runs from [`crate::cuda::cuda_sys::CudaContext::drop`] while the
//!   context is still current.

use std::collections::VecDeque;
use std::ffi::c_void;

use parking_lot::Mutex;

use crate::cuda::cuda_sys;
use crate::error::BoltResult;

const MIN_CLASS_BYTES: usize = 4096;
const LINEAR_STEP_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;
const LINEAR_STEP_BYTES: usize = 16 * 1024 * 1024;
const DEFAULT_MAX_POOL_BYTES: usize = 1024 * 1024 * 1024;
const MAX_PER_CLASS_PER_CTX: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PooledPinned {
    ptr: usize,
    size_class: usize,
    ctx: usize,
}

#[derive(Default)]
struct PinnedPoolState {
    entries: VecDeque<PooledPinned>,
    total_bytes: usize,
}

static PINNED_POOL: Mutex<PinnedPoolState> = Mutex::new(PinnedPoolState {
    entries: VecDeque::new(),
    total_bytes: 0,
});

#[inline]
fn max_pool_bytes() -> usize {
    DEFAULT_MAX_POOL_BYTES
}

#[inline]
fn active_ctx_tag() -> usize {
    match cuda_sys::ctx_get_current() {
        Ok(Some(ctx)) => ctx as usize,
        Ok(None) => {
            if cuda_sys::ensure_ctx_current().is_ok() {
                if let Ok(Some(ctx)) = cuda_sys::ctx_get_current() {
                    return ctx as usize;
                }
            }
            0
        }
        Err(_) => 0,
    }
}

#[inline]
pub(crate) fn size_class_for(byte_len: usize) -> Option<usize> {
    if byte_len == 0 {
        return Some(0);
    }
    if byte_len <= LINEAR_STEP_THRESHOLD_BYTES {
        return byte_len
            .checked_next_power_of_two()
            .map(|p| p.max(MIN_CLASS_BYTES));
    }
    byte_len.checked_next_multiple_of(LINEAR_STEP_BYTES)
}

fn take_matching(state: &mut PinnedPoolState, ctx: usize, size_class: usize) -> Option<usize> {
    if ctx == 0 || size_class == 0 {
        return None;
    }
    // LIFO scan for warmest CPU/TLB pages.
    let pos = state
        .entries
        .iter()
        .rposition(|e| e.ctx == ctx && e.size_class == size_class)?;
    let entry = state.entries.remove(pos)?;
    state.total_bytes = state.total_bytes.saturating_sub(entry.size_class);
    Some(entry.ptr)
}

fn insert_or_evict(
    state: &mut PinnedPoolState,
    ptr: usize,
    size_class: usize,
    ctx: usize,
    cap_bytes: usize,
) -> Vec<usize> {
    let mut to_free = Vec::new();
    if ctx == 0 || size_class == 0 || size_class > cap_bytes {
        to_free.push(ptr);
        return to_free;
    }
    let same_bucket_count = state
        .entries
        .iter()
        .filter(|e| e.ctx == ctx && e.size_class == size_class)
        .count();
    if same_bucket_count >= MAX_PER_CLASS_PER_CTX {
        if let Some(pos) = state
            .entries
            .iter()
            .position(|e| e.ctx == ctx && e.size_class == size_class)
        {
            if let Some(ev) = state.entries.remove(pos) {
                state.total_bytes = state.total_bytes.saturating_sub(ev.size_class);
                to_free.push(ev.ptr);
            }
        }
    }
    while state.total_bytes.saturating_add(size_class) > cap_bytes {
        // Evict FIFO only from the SAME active context so cuMemFreeHost never
        // touches another context's registration.
        let Some(pos) = state.entries.iter().position(|e| e.ctx == ctx) else {
            to_free.push(ptr);
            return to_free;
        };
        if let Some(ev) = state.entries.remove(pos) {
            state.total_bytes = state.total_bytes.saturating_sub(ev.size_class);
            to_free.push(ev.ptr);
        }
    }
    state.entries.push_back(PooledPinned {
        ptr,
        size_class,
        ctx,
    });
    state.total_bytes = state.total_bytes.saturating_add(size_class);
    to_free
}

/// Allocate at least `byte_len` bytes of page-locked host memory (`flags = 0`),
/// returning `(raw_ptr, pooled_size_class)`. When `pooled_size_class == 0`, the
/// block bypasses the pool on [`free`].
pub(crate) fn alloc(byte_len: usize) -> BoltResult<(*mut c_void, usize)> {
    let ctx = active_ctx_tag();
    let cap = max_pool_bytes();
    if ctx != 0 && cap > 0 {
        if let Some(sc) = size_class_for(byte_len) {
            if sc <= cap {
                if let Some(ptr) = take_matching(&mut PINNED_POOL.lock(), ctx, sc) {
                    return Ok((ptr as *mut c_void, sc));
                }
                if let Ok(raw) = unsafe { cuda_sys::mem_alloc_host(sc) } {
                    return Ok((raw, sc));
                }
                drain();
            }
        }
    }
    match unsafe { cuda_sys::mem_alloc_host(byte_len) } {
        Ok(raw) => Ok((raw, 0)),
        Err(_) => {
            drain();
            let raw = unsafe { cuda_sys::mem_alloc_host(byte_len)? };
            Ok((raw, 0))
        }
    }
}

/// Return a fenced page-locked block to the pool (or free it via `cuMemFreeHost`).
///
/// # Safety
/// `ptr` must be a valid non-null pointer from `cuMemAllocHost_v2` /
/// `cuMemHostAlloc(..., 0)` with all referencing CUDA streams already synchronized.
pub(crate) unsafe fn free(ptr: *mut c_void, pooled_size_class: usize) {
    if ptr.is_null() {
        return;
    }
    let ctx = active_ctx_tag();
    let cap = max_pool_bytes();
    let to_free = if pooled_size_class == 0 || ctx == 0 || cap == 0 {
        vec![ptr as usize]
    } else {
        insert_or_evict(
            &mut PINNED_POOL.lock(),
            ptr as usize,
            pooled_size_class,
            ctx,
            cap,
        )
    };
    for p in to_free {
        if let Err(e) = unsafe { cuda_sys::mem_free_host(p as *mut c_void) } {
            log::warn!("craton-bolt: cuMemFreeHost failed ({e:?}); pinned host buffer leaked");
        }
    }
}

/// Free all pooled pinned host blocks belonging to the currently bound CUDA context.
pub(crate) fn drain() {
    let want = active_ctx_tag();
    if want == 0 {
        return;
    }
    let mut to_free = Vec::new();
    {
        let mut state = PINNED_POOL.lock();
        let mut i = 0;
        while i < state.entries.len() {
            if state.entries[i].ctx == want {
                if let Some(ev) = state.entries.remove(i) {
                    state.total_bytes = state.total_bytes.saturating_sub(ev.size_class);
                    to_free.push(ev.ptr);
                }
            } else {
                i += 1;
            }
        }
    }
    for p in to_free {
        let _ = unsafe { cuda_sys::mem_free_host(p as *mut c_void) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_class_rounds_to_page_min_and_pow2() {
        assert_eq!(size_class_for(0), Some(0));
        assert_eq!(size_class_for(1), Some(4096));
        assert_eq!(size_class_for(4096), Some(4096));
        assert_eq!(size_class_for(4097), Some(8192));
        assert_eq!(size_class_for(16 * 1024 * 1024), Some(16 * 1024 * 1024));
        // Above 16 MiB, step linearly in 16 MiB increments so 400 MB (50M f64)
        // rounds to 384 MiB (24 * 16 MiB) instead of 512 MiB and stays pooled.
        assert_eq!(size_class_for(400_000_000), Some(24 * 16 * 1024 * 1024));
    }

    #[test]
    fn context_isolation_and_eviction_never_cross_contexts() {
        let mut state = PinnedPoolState::default();
        assert!(insert_or_evict(&mut state, 0x1000, 4096, 1, 8192).is_empty());
        assert!(insert_or_evict(&mut state, 0x2000, 4096, 2, 8192).is_empty());
        // Context 1 cannot acquire context 2's block.
        assert_eq!(take_matching(&mut state, 1, 8192), None);
        assert_eq!(take_matching(&mut state, 1, 4096), Some(0x1000));
        // Context 1 cannot evict context 2's block when cap is full; returns incoming ptr to free.
        let evicted = insert_or_evict(&mut state, 0x3000, 8192, 1, 8192);
        assert_eq!(evicted, vec![0x3000]);
        assert_eq!(take_matching(&mut state, 2, 4096), Some(0x2000));
        assert_eq!(state.total_bytes, 0);
    }
}
