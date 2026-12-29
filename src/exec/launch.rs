// SPDX-License-Identifier: Apache-2.0

//! Kernel launch glue: turns `CudaFunction` + `GpuView`s into a 1D grid launch.
//!
//! The kernel ABI matches the PTX emitted in Step 8: one `.u64` device pointer
//! per input column, then one per output column, then a final `.u32` row count.

use std::ffi::c_void;
use std::ptr;

use crate::cuda::buffer::{tag_stream_set, StreamSetRef};
use crate::cuda::cuda_sys::{self, CUdeviceptr, CUstream};
use crate::cuda::{GpuView, GpuViewMut};
use crate::error::BoltResult;
use crate::jit::CudaFunction;

/// Threads per block for the 1D launch (one thread per row).
const DEFAULT_BLOCK_SIZE: u32 = 256;

/// Ceiling-divide a `u32` row count by a `u32` block size, returning the
/// number of blocks needed to cover every row (with a floor of `1` so a
/// zero-row launch still produces a valid `grid_x`).
///
/// The naive `(n_rows + block - 1) / block` form silently overflows in
/// release builds when `n_rows > u32::MAX - block`, which is reachable
/// because `n_rows_to_u32` accepts the full `u32` range. This helper does
/// the addition in `usize` (so the `+block-1` cannot wrap) and only casts
/// back to `u32` at the end — safe because `div_ceil(n, b) <= n <=
/// u32::MAX` for any `b >= 1`, so the result is always representable.
///
/// # Panics
///
/// Panics in debug if `block == 0`. In release, the underlying integer
/// division would itself panic, so this `debug_assert!` is purely for an
/// earlier, clearer failure during development.
pub(crate) fn grid_x_for(n_rows: u32, block: u32) -> u32 {
    debug_assert!(block != 0, "grid_x_for: block size must be non-zero");
    let n = n_rows as usize;
    let b = block as usize;
    // div_ceil in usize cannot overflow: n <= u32::MAX, b >= 1, so
    // (n + b - 1) <= u32::MAX + (u32::MAX) which is well within usize
    // on any platform we support (32-bit pointers still give 4 GiB-1
    // headroom, and we only ever reach this with b <= ~1024).
    let g = n.div_ceil(b);
    // Floor of 1 matches the historical `.max(1)` behaviour of every
    // call site: a zero-row launch still produces a valid (though
    // wasted) `grid_x` of 1.
    let g = g.max(1);
    // SAFETY: g = max(div_ceil(n, b), 1) <= max(n, 1) <= u32::MAX,
    // so the `as u32` cannot truncate.
    g as u32
}

/// Maximum number of blocks to launch for grid-stride scalar reduction kernels.
/// 2048 blocks @ 256 threads = 524,288 threads, which fully saturates any
/// modern GPU (MI300X has 304 CUs, RTX 4090 has 128 SMs, H100 has 132 SMs)
/// while limiting the partials buffer transferred to host to <= 16 KB.
pub(crate) const MAX_REDUCTION_BLOCKS: u32 = 2048;

/// Compute the grid size for a grid-stride scalar reduction kernel.
pub(crate) fn reduction_grid_x(n_rows: u32, block: u32) -> u32 {
    grid_x_for(n_rows, block).min(MAX_REDUCTION_BLOCKS)
}

thread_local! {
    static CALLER_STREAM: std::cell::Cell<Option<CUstream>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    static CALLER_STREAM_SYNC_HOOK: std::cell::Cell<Option<fn(CUstream)>> =
        const { std::cell::Cell::new(None) };
}

/// Synchronize a caller-supplied stream. Called on [`CallerStreamGuard::drop`]
/// and by buffer drop/fence paths while a caller stream is active on this thread.
pub(crate) fn sync_caller_stream(stream: CUstream) {
    #[cfg(test)]
    if let Some(hook) = CALLER_STREAM_SYNC_HOOK.with(|h| h.get()) {
        hook(stream);
        return;
    }
    #[cfg(not(feature = "cuda-stub"))]
    {
        // SAFETY: `sql_on_stream` requires `stream` to remain a valid CUDA
        // stream handle in the active context until `CallerStreamGuard` drops.
        let _ = unsafe { cuda_sys::cuStreamSynchronize(stream) };
    }
    #[cfg(feature = "cuda-stub")]
    let _ = stream;
}

/// Test-only hook replacing `cuStreamSynchronize` inside [`sync_caller_stream`].
#[cfg(test)]
pub(crate) fn with_caller_stream_sync_hook<R>(hook: fn(CUstream), body: impl FnOnce() -> R) -> R {
    let prev = CALLER_STREAM_SYNC_HOOK.with(|h| h.replace(Some(hook)));
    struct Restore(Option<fn(CUstream)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CALLER_STREAM_SYNC_HOOK.with(|h| h.set(self.0));
        }
    }
    let _restore = Restore(prev);
    body()
}

/// RAII guard synchronizing and restoring the previous caller-supplied stream
/// on drop (including unwind).
pub(crate) struct CallerStreamGuard {
    current: Option<CUstream>,
    prev: Option<CUstream>,
}

impl Drop for CallerStreamGuard {
    fn drop(&mut self) {
        if let Some(stream) = self.current {
            // Drain all work launched on the borrowed caller stream before
            // returning so no async work can outlive `sql_on_stream` and
            // surviving buffers never need to retain the caller's stream handle.
            sync_caller_stream(stream);
        }
        CALLER_STREAM.with(|slot| slot.set(self.prev));
    }
}

/// Scope a caller-supplied `CUstream` to the current thread so
/// [`CudaStream::null_or_default`] borrows it without returning it to the pool.
pub(crate) fn push_caller_stream(stream: CUstream) -> CallerStreamGuard {
    let next = (!stream.is_null()).then_some(stream);
    let prev = CALLER_STREAM.with(|slot| slot.replace(next));
    CallerStreamGuard {
        current: next,
        prev,
    }
}

/// Currently scoped caller stream on this thread, if any (non-null).
pub(crate) fn active_caller_stream() -> Option<CUstream> {
    CALLER_STREAM.with(|slot| slot.get())
}

/// Returns `true` if `stream` is the non-owned caller stream currently scoped
/// on this thread via [`push_caller_stream`].
pub(crate) fn is_caller_stream(stream: CUstream) -> bool {
    !stream.is_null() && CALLER_STREAM.with(|slot| slot.get() == Some(stream))
}

/// CUDA stream wrapper. NULL stream by default; create explicit ones for overlap.
pub struct CudaStream {
    raw: CUstream,
    owned: bool,
}

std::thread_local! {
    static STREAM_OVERRIDE: std::cell::Cell<Option<CUstream>> = const { std::cell::Cell::new(None) };
}

/// RAII guard that routes [`CudaStream::null_or_default`] on the current
/// thread to `stream` (borrowed, non-owning) so downstream kernel launches
/// execute on the same stream as an in-flight async H2D upload.
pub(crate) struct StreamOverrideGuard(Option<CUstream>);

impl StreamOverrideGuard {
    pub(crate) fn enter(stream: CUstream) -> Self {
        let prev = STREAM_OVERRIDE.with(|c| c.replace(Some(stream)));
        Self(prev)
    }
}

impl Drop for StreamOverrideGuard {
    fn drop(&mut self) {
        STREAM_OVERRIDE.with(|c| c.set(self.0));
    }
}

impl CudaStream {
    /// The default (NULL) stream — synchronous w.r.t. the device.
    pub fn null() -> Self {
        Self {
            raw: ptr::null_mut(),
            owned: false,
        }
    }

    /// Mint a per-call stream when possible, otherwise fall back to the
    /// NULL stream.
    ///
    /// Stage-3 helper: every executor entry point that issues async
    /// memcpys benefits from its own stream so its H2D upload, kernel,
    /// and D2H can overlap with work the engine has queued on the NULL
    /// stream. If stream creation fails (e.g. driver out of resources)
    /// we degrade to the NULL stream rather than failing the whole
    /// query — the executor is then strictly slower but functionally
    /// identical, since async operations on the NULL stream serialize
    /// with everything else.
    ///
    /// The caller still owns the stream and must `synchronize()` at the
    /// end of the executor before returning device results back to
    /// host-visible code.
    pub fn null_or_default() -> Self {
        if let Some(raw) = STREAM_OVERRIDE.with(|c| c.get()) {
            return Self { raw, owned: false };
        }
        // W1-B-001: when a caller explicitly binds a stream via
        // `Engine::sql_on_stream` / `Database::sql_on_stream`, borrow it
        // (`owned = false`) so drop neither returns it to the pool nor destroys it.
        if let Some(raw) = CALLER_STREAM.with(|slot| slot.get()) {
            return Self { raw, owned: false };
        }
        // Reuse a pooled owned stream if one is free. Pooling (rather than a
        // fresh `cuStreamCreate` per call) is what makes per-call owned streams
        // safe: a buffer can record this stream's handle in its `used_streams`
        // and only fence / `cuEventRecord` it at `Drop` long after this
        // `CudaStream` is gone. If we destroyed the stream per call that later
        // call would hit a dangling handle — UB that FAULTS the host, not a
        // clean `INVALID_HANDLE`. Pooled handles stay live until the context is
        // torn down (see `crate::cuda::stream_pool`).
        if let Some(raw) = crate::cuda::stream_pool::acquire() {
            return Self { raw, owned: true };
        }
        match Self::new() {
            Ok(s) => s,
            Err(_) => Self::null(),
        }
    }

    /// Create a new CUDA stream (`CU_STREAM_DEFAULT`, legacy default-stream-blocking).
    pub fn new() -> BoltResult<Self> {
        // Make the (cudarc primary) context current on this thread before the
        // raw cuStreamCreate FFI — a thread issuing its first CUDA op needs a
        // current context or the driver returns 201. No-op under the default
        // per-Engine-context backend.
        cuda_sys::ensure_ctx_current()?;
        let mut s: CUstream = ptr::null_mut();
        unsafe {
            cuda_sys::check(cuda_sys::cuStreamCreate(&mut s, 0))?;
        }
        Ok(Self {
            raw: s,
            owned: true,
        })
    }

    /// Raw handle accessor for the driver FFI.
    pub fn raw(&self) -> CUstream {
        self.raw
    }

    /// Block the caller until all prior work on this stream completes.
    pub fn synchronize(&self) -> BoltResult<()> {
        unsafe { cuda_sys::check(cuda_sys::cuStreamSynchronize(self.raw)) }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.owned && !self.raw.is_null() {
            // Return the handle to the pool for reuse instead of destroying it.
            // A `GpuBuffer` touched on this stream may still name its handle in
            // `used_streams` and will `cuStreamSynchronize` / `cuEventRecord` it
            // at its own (later) `Drop`; doing that on a destroyed stream is UB
            // that can fault the host. The pool destroys all handles exactly
            // once, at context teardown, after every buffer has dropped. See
            // `crate::cuda::stream_pool`.
            crate::cuda::stream_pool::release(self.raw);
        }
    }
}

// SAFETY: a CUstream may be used from any thread once its context is current.
unsafe impl Send for CudaStream {}

/// Kernel-argument list: input device pointers, then output device pointers, then n_rows.
///
/// The `'a` lifetime ties this struct to the borrowed views, so the underlying
/// `GpuVec` cannot be dropped while a launch is in flight.
///
/// ## Stream-tagging is centralized here (review finding V-1)
///
/// In addition to each view's raw device pointer, this list retains the
/// view's stream-set back-reference ([`StreamSetRef`]). The launch entry
/// points ([`launch_1d`] / [`launch_with_geometry`]) walk those back-refs and
/// tag the launch stream into every parent buffer's stream set *as part of
/// issuing the launch* — so `GpuBuffer::Drop` fences the launch stream by
/// construction, with no per-call-site `mark_launch_use` and no reliance on
/// the post-launch `synchronize()` staying in place. See [`KernelArgs::tag_launch_stream`].
pub struct KernelArgs<'a> {
    /// Device pointers, kept alive (and at stable addresses) for the launch.
    ptrs: Vec<CUdeviceptr>,
    /// Parallel set of stream-set back-references, one per view pushed via
    /// [`push_input`](Self::push_input) / [`push_output`](Self::push_output).
    /// Null entries (views over empty/placeholder buffers) are retained too;
    /// [`tag_stream_set`] no-ops on them. The launch entry points tag the
    /// launch stream into each of these so the parent buffer's `Drop` fences
    /// it — the single enforcement point for review finding V-1.
    stream_sets: Vec<StreamSetRef>,
    /// Row count passed as the final `.u32` kernel parameter.
    ///
    /// Used by [`launch_1d`] only — kernels that take additional trailing
    /// scalars push them via [`KernelArgs::push_scalar_u32`] and launch via
    /// [`launch_with_geometry`].
    n_rows: u32,
    /// Extra trailing `.u32` scalar parameters, pushed in kernel-order.
    /// Used by kernels with more than one trailing scalar (e.g. the
    /// shared-memory GROUP BY kernels which take both `n_rows` AND
    /// `n_groups`).
    scalars: Vec<u32>,
    _marker: std::marker::PhantomData<(&'a (), &'a mut ())>,
}

impl<'a> KernelArgs<'a> {
    /// Construct an empty arg list for a launch over `n_rows` rows.
    pub fn new(n_rows: u32) -> Self {
        Self {
            ptrs: Vec::new(),
            stream_sets: Vec::new(),
            n_rows,
            scalars: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Construct an empty arg list with no implicit trailing `n_rows`.
    /// Used by callers that drive their own launch geometry and pass
    /// `n_rows` (and any other scalars) explicitly via
    /// [`KernelArgs::push_scalar_u32`].
    pub fn empty() -> Self {
        Self {
            ptrs: Vec::new(),
            stream_sets: Vec::new(),
            n_rows: 0,
            scalars: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }

    /// Append an input column's device pointer to the arg list.
    ///
    /// The view's *inner* lifetime (its borrow of the underlying
    /// `GpuVec`) must outlive `'a` so dropping the vec mid-launch is a
    /// compile error. The *outer* borrow (the `&` in front of `view`)
    /// only needs to outlive the call — separated as `'b` so a Vec of
    /// views can be iterated and pushed without unification problems.
    pub fn push_input<'b, T: bytemuck::Pod>(&mut self, view: &'b GpuView<'a, T>)
    where
        'a: 'b,
    {
        self.ptrs.push(view.device_ptr());
        // V-1: retain the parent buffer's stream-set back-reference alongside
        // the bare pointer, so the launch entry point can tag the launch
        // stream centrally (see `tag_launch_stream`). The `'a` borrow keeps
        // the parent buffer alive for the whole launch, so this raw pointer
        // stays valid until `KernelArgs` is dropped.
        self.stream_sets.push(view.stream_set_ref());
    }

    /// Append an output column's device pointer to the arg list.
    ///
    /// Same lifetime split as `push_input`. The `&mut` requirement on
    /// the outer reference keeps the borrow checker enforcing that no
    /// shared alias can exist for the duration of the launch.
    pub fn push_output<'b, T: bytemuck::Pod>(&mut self, view: &'b mut GpuViewMut<'a, T>)
    where
        'a: 'b,
    {
        self.ptrs.push(view.device_ptr());
        // V-1: same central-tagging retention as `push_input`. The output
        // view writes through the parent buffer, so its launch stream must be
        // fenced at `Drop` too; retaining the back-ref lets the launch entry
        // point tag it without a per-call-site `mark_launch_use`.
        self.stream_sets.push(view.stream_set_ref());
    }

    /// Append a `u32` scalar to the arg list. Pushed after all device-ptr
    /// args by [`launch_with_geometry`], in the order they were registered.
    pub fn push_scalar_u32(&mut self, value: u32) {
        self.scalars.push(value);
    }

    /// Tag `stream` into the stream set of every buffer whose view was pushed
    /// into this arg list (review finding V-1).
    ///
    /// This is the single, central enforcement point that makes the
    /// `StreamSet`/`Drop`-fence machinery sound *by construction*: once a
    /// buffer's pointer has been forwarded into `cuLaunchKernel`, the launch
    /// stream is recorded in that buffer's set, so `GpuBuffer::Drop` fences it
    /// before the block returns to the pool — even if a future caller deletes
    /// the post-launch `synchronize()`. Called by [`launch_1d`] and
    /// [`launch_with_geometry`] right after enqueueing the kernel.
    ///
    /// Idempotent and cheap: the underlying `StreamSet` dedups, and null
    /// back-refs (views over empty/placeholder buffers) are skipped by
    /// [`tag_stream_set`].
    #[allow(clippy::not_unsafe_ptr_arg_deref)] // CUstream forwarded, not deref'd
    fn tag_launch_stream(&self, stream: CUstream) {
        for &cell in &self.stream_sets {
            // SAFETY: each `cell` was minted from a view whose `'a` borrow of
            // the parent `GpuVec` outlives this `KernelArgs`, so the pointee
            // is a live `RefCell<StreamSet>` for the whole launch. The cells
            // belong to `!Sync` buffers touched only from this thread, and
            // `tag_stream_set` null-checks before dereferencing.
            unsafe { tag_stream_set(cell, stream) }
        }
    }
}

/// Launch with caller-controlled grid + block geometry and any number of
/// trailing `u32` scalars (registered via
/// [`KernelArgs::push_scalar_u32`]).
///
/// This is the entry point for kernels whose launch geometry isn't
/// "one thread per row" — shared-memory GROUP BY, partition kernels,
/// scatter, per-partition reduce — and which take more than one trailing
/// scalar.
///
/// ## Stream-fence safety (review finding V-1)
///
/// After enqueueing the kernel this records the launch stream into every
/// buffer whose view was pushed into `args` (via
/// [`KernelArgs::tag_launch_stream`]). That is what keeps the
/// [`GpuBuffer`](crate::cuda::buffer::GpuBuffer) `Drop`-fence sound: a buffer
/// dropped while this kernel is still in flight will fence the launch stream
/// before its block returns to the pool. The `synchronize()` below is a
/// convenience (it makes results host-visible and turns the eventual `Drop`
/// fence into a cheap no-op) — it is **no longer** the thing that makes the
/// launch safe, so removing it would not reintroduce the use-after-free.
#[tracing::instrument(
    name = "launch",
    level = "info",
    skip(function, stream, args),
    fields(grid_x, block_x, shared_bytes)
)]
pub fn launch_with_geometry(
    function: CudaFunction<'_>,
    grid_x: u32,
    block_x: u32,
    shared_bytes: u32,
    stream: &CudaStream,
    args: &mut KernelArgs<'_>,
) -> BoltResult<()> {
    let mut kernel_params: Vec<*mut c_void> =
        Vec::with_capacity(args.ptrs.len() + args.scalars.len());
    for p in args.ptrs.iter_mut() {
        kernel_params.push(p as *mut CUdeviceptr as *mut c_void);
    }
    for s in args.scalars.iter_mut() {
        kernel_params.push(s as *mut u32 as *mut c_void);
    }

    // Bind the (cudarc primary) context to this thread before the raw launch —
    // a launch may run on a thread that loaded the module / created the stream
    // elsewhere; without a current context the driver returns 201. No-op under
    // the default per-Engine-context backend.
    cuda_sys::ensure_ctx_current()?;
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            function.raw(),
            grid_x,
            1,
            1,
            block_x,
            1,
            1,
            shared_bytes,
            stream.raw(),
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }

    // V-1: now that every buffer pointer has been forwarded into the launch,
    // record the launch stream in each parent buffer's stream set so its
    // `Drop` fences this stream before recycling the block. This is the
    // single enforcement point — it makes the safety hold even if the
    // `synchronize()` below is ever removed.
    args.tag_launch_stream(stream.raw());

    stream.synchronize()?;
    Ok(())
}

/// Launch the kernel with one thread per row, block size 256, on `stream`.
///
/// Like [`launch_with_geometry`], this records the launch stream into every
/// buffer pushed into `args` after enqueueing the kernel (review finding
/// V-1), so the [`GpuBuffer`](crate::cuda::buffer::GpuBuffer) `Drop` fence is
/// sound by construction; the `synchronize()` before returning is a
/// host-visibility/perf convenience, not the safety mechanism.
#[tracing::instrument(
    name = "launch",
    level = "info",
    skip(function, stream, args),
    fields(n_rows = args.n_rows)
)]
pub fn launch_1d(
    function: CudaFunction<'_>,
    stream: &CudaStream,
    args: &mut KernelArgs<'_>,
) -> BoltResult<()> {
    let grid_x = grid_x_for(args.n_rows, DEFAULT_BLOCK_SIZE);

    // Build the kernel-parameter pointer array. Each entry is a *mut c_void
    // pointing at the storage of one kernel argument (a CUdeviceptr or n_rows).
    let mut kernel_params: Vec<*mut c_void> = Vec::with_capacity(args.ptrs.len() + 1);
    for p in args.ptrs.iter_mut() {
        kernel_params.push(p as *mut CUdeviceptr as *mut c_void);
    }
    kernel_params.push(&mut args.n_rows as *mut u32 as *mut c_void);

    // Bind the (cudarc primary) context to this thread before the raw launch
    // (no-op under the default per-Engine-context backend); see launch_with_geometry.
    cuda_sys::ensure_ctx_current()?;
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            function.raw(),
            grid_x,
            1,
            1,
            DEFAULT_BLOCK_SIZE,
            1,
            1,
            0,
            stream.raw(),
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }

    // V-1: tag the launch stream into every buffer this launch touched (see
    // `launch_with_geometry` for the rationale). Single enforcement point;
    // does not depend on the `synchronize()` below staying in place.
    args.tag_launch_stream(stream.raw());

    stream.synchronize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::grid_x_for;

    /// `u32::MAX` rows / 256 threads-per-block must round up *without*
    /// overflowing the addition that the old `(n + b - 1) / b` form
    /// performed in `u32`. Expected value is the mathematical
    /// ceiling-divide: ceil((2^32 - 1) / 256) == 16_777_216.
    #[test]
    fn grid_x_for_u32_max_no_overflow() {
        // The +1 over 2^24 - 1 comes from the trailing 255 rows in the
        // final partial block: 256 * 16_777_215 = u32::MAX - 255, so we
        // need one more block to cover the residue.
        assert_eq!(grid_x_for(u32::MAX, 256), 16_777_216);
    }

    /// Zero rows still produces `grid_x = 1`: a wasted launch is
    /// preferable to a `grid_x = 0`, which CUDA rejects. Matches the
    /// historical `.max(1)` floor at every call site.
    #[test]
    fn grid_x_for_zero_rows_is_one() {
        assert_eq!(grid_x_for(0, 256), 1);
    }

    /// Just under one full block still needs a block: ceil(255/256) = 1.
    #[test]
    fn grid_x_for_just_under_block() {
        assert_eq!(grid_x_for(255, 256), 1);
    }

    /// Exactly one full block: ceil(256/256) = 1.
    #[test]
    fn grid_x_for_exactly_one_block() {
        assert_eq!(grid_x_for(256, 256), 1);
    }

    /// One row over a block needs a second block: ceil(257/256) = 2.
    #[test]
    fn grid_x_for_one_over_block() {
        assert_eq!(grid_x_for(257, 256), 2);
    }

    #[test]
    fn reduction_grid_x_caps_at_max_blocks() {
        use super::{reduction_grid_x, MAX_REDUCTION_BLOCKS};
        assert_eq!(reduction_grid_x(0, 256), 1);
        assert_eq!(reduction_grid_x(256, 256), 1);
        assert_eq!(reduction_grid_x(2560, 256), 10);
        assert_eq!(reduction_grid_x(1_000_000_000, 256), MAX_REDUCTION_BLOCKS);
        assert_eq!(reduction_grid_x(u32::MAX, 256), MAX_REDUCTION_BLOCKS);
    }

    #[test]
    fn caller_stream_guard_borrows_and_restores_on_unwind() {
        use super::{
            active_caller_stream, push_caller_stream, with_caller_stream_sync_hook, CUstream,
            CudaStream,
        };
        use std::cell::RefCell;

        thread_local! {
            static SYNCED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        }
        fn record_sync(stream: CUstream) {
            SYNCED.with(|s| s.borrow_mut().push(stream as usize));
        }

        SYNCED.with(|s| s.borrow_mut().clear());
        assert!(active_caller_stream().is_none());
        let fake_a = 0x1000usize as CUstream;
        let fake_b = 0x2000usize as CUstream;
        with_caller_stream_sync_hook(record_sync, || {
            {
                let _ga = push_caller_stream(fake_a);
                assert_eq!(active_caller_stream(), Some(fake_a));
                let s = CudaStream::null_or_default();
                assert_eq!(s.raw(), fake_a);
                assert!(!s.owned);
                drop(s);

                let panicked = std::panic::catch_unwind(|| {
                    let _gb = push_caller_stream(fake_b);
                    assert_eq!(active_caller_stream(), Some(fake_b));
                    let inner = CudaStream::null_or_default();
                    assert_eq!(inner.raw(), fake_b);
                    assert!(!inner.owned);
                    panic!("simulated unwind");
                });
                assert!(panicked.is_err());
                assert_eq!(active_caller_stream(), Some(fake_a));
            }
            assert!(active_caller_stream().is_none());
        });
        SYNCED.with(|s| {
            assert_eq!(
                *s.borrow(),
                vec![fake_b as usize, fake_a as usize],
                "CallerStreamGuard::drop must synchronize the stream on unwind and normal exit"
            );
        });
    }
}
