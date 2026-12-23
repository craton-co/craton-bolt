// SPDX-License-Identifier: Apache-2.0

//! CUDA Primary Context co-tenancy, non-blocking stream pool, and VRAM reservation semaphore.

use std::ffi::CStr;
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use libc::{c_char, c_int, c_uint, c_void};
use parking_lot::Mutex;

use crate::error::{SparkJniError, SparkJniResult};

/// CUDA Driver API error code (`0 == CUDA_SUCCESS`).
pub type CUresult = i32;
/// CUDA device ordinal handle.
pub type CUdevice = i32;
/// Opaque CUDA context handle.
pub type CUcontext = *mut c_void;
/// Opaque CUDA stream handle.
pub type CUstream = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;
pub const CUDA_ERROR_STUB: CUresult = 100_000;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const DEFAULT_STREAM_POOL_SIZE: usize = 16;

#[cfg(not(feature = "cuda-stub"))]
// Match craton-bolt's linking contract: Windows CUDA 12+ ships `cuda.lib` as a
// static stub (`pfn_cu*`), while Unix links `libcuda.so` dynamically.
#[cfg_attr(target_os = "windows", link(name = "cuda", kind = "static"))]
#[cfg_attr(not(target_os = "windows"), link(name = "cuda"))]
extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRelease(dev: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    fn cuCtxGetCurrent(pctx: *mut CUcontext) -> CUresult;
    fn cuCtxGetDevice(device: *mut CUdevice) -> CUresult;
    fn cuStreamCreate(ph_stream: *mut CUstream, flags: c_uint) -> CUresult;
    fn cuStreamDestroy_v2(h_stream: CUstream) -> CUresult;
    fn cuStreamSynchronize(h_stream: CUstream) -> CUresult;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    fn cuGetErrorString(error: CUresult, p_str: *mut *const c_char) -> CUresult;
}

#[cfg(feature = "cuda-stub")]
#[allow(dead_code, unused_variables, non_snake_case)]
mod stub_ffi {
    use super::*;

    pub(super) unsafe fn cuInit(_flags: c_uint) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuDeviceGetCount(_count: *mut c_int) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuDeviceGet(_device: *mut CUdevice, _ordinal: c_int) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuDeviceTotalMem_v2(_bytes: *mut usize, _dev: CUdevice) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuDevicePrimaryCtxRetain(
        _pctx: *mut CUcontext,
        _dev: CUdevice,
    ) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuDevicePrimaryCtxRelease(_dev: CUdevice) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuCtxSetCurrent(_ctx: CUcontext) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuCtxGetCurrent(_pctx: *mut CUcontext) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuCtxGetDevice(_device: *mut CUdevice) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuStreamCreate(_ph_stream: *mut CUstream, _flags: c_uint) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuStreamDestroy_v2(_h_stream: CUstream) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuStreamSynchronize(_h_stream: CUstream) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuMemGetInfo_v2(_free: *mut usize, _total: *mut usize) -> CUresult {
        CUDA_ERROR_STUB
    }
    pub(super) unsafe fn cuGetErrorString(_error: CUresult, p_str: *mut *const c_char) -> CUresult {
        if !p_str.is_null() {
            *p_str = ptr::null();
        }
        CUDA_ERROR_STUB
    }
}

#[cfg(feature = "cuda-stub")]
use stub_ffi::*;

fn check_cuda(op: &str, code: CUresult) -> SparkJniResult<()> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    if code == CUDA_ERROR_STUB {
        return Err(SparkJniError::Unsupported(format!(
            "{op}: cuda-stub mode compiled without GPU driver"
        )));
    }
    let detail = unsafe {
        let mut msg_ptr: *const c_char = ptr::null();
        if cuGetErrorString(code, &mut msg_ptr) == CUDA_SUCCESS && !msg_ptr.is_null() {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        } else {
            format!("unknown CUDA error code {code}")
        }
    };
    Err(SparkJniError::Cuda(format!(
        "{op} failed ({code}): {detail}"
    )))
}

/// RAII guard retaining the CUDA Primary Context on a GPU device so Craton Bolt
/// and CratonVM `gpu4j` share the same driver context and device address space.
///
/// Teardown order: any [`StreamPool`] or GPU allocations created against this
/// context must be dropped before `CudaPrimaryContextGuard` releases its
/// primary-context refcount.
pub struct CudaPrimaryContextGuard {
    device_id: i32,
    device: CUdevice,
    ctx: CUcontext,
    total_vram: u64,
    retained: bool,
    stub: bool,
}

// `CUdevice` is an integer handle and `CUcontext` is an opaque driver context handle
// that the CUDA Driver API allows binding on any host thread via `cuCtxSetCurrent`.
unsafe impl Send for CudaPrimaryContextGuard {}
unsafe impl Sync for CudaPrimaryContextGuard {}

/// Process-wide device ordinal latched by `craton-bolt`'s `cudarc` `GLOBAL_DEVICE`
/// cell (`OnceCell<Arc<CudaDevice>>`). Bolt only supports a single device ordinal per
/// process; tracking it here prevents `retain()` / `GpuBuffer` calls from silently
/// falling back to device 0 or mismatching `CudaPrimaryContextGuard` (W1-A-002).
#[cfg(not(feature = "cuda-stub"))]
static BOLT_LATCHED_DEVICE: Mutex<Option<i32>> = Mutex::new(None);

#[cfg(not(feature = "cuda-stub"))]
fn latch_bolt_device(
    device_id: i32,
    expected_device: CUdevice,
    ctx: CUcontext,
) -> SparkJniResult<()> {
    let mut latched = BOLT_LATCHED_DEVICE.lock();
    if let Some(prev) = *latched {
        if prev != device_id {
            return Err(SparkJniError::Unsupported(format!(
                "craton-bolt cudarc backend is latched to GPU ordinal {prev} for this executor \
                 process and cannot switch to device {device_id}; restart executor to change GPUs"
            )));
        }
        return Ok(());
    }

    // Initialize craton-bolt's CudaContext on `device_id` before any GpuBuffer call
    // can lazily initialize `GLOBAL_DEVICE` on ordinal 0.
    let _bolt_ctx = craton_bolt::cuda::CudaContext::new(device_id)?;
    let mut actual_device: CUdevice = -1;
    check_cuda("cuCtxGetDevice", unsafe {
        cuCtxGetDevice(&mut actual_device)
    })?;
    if actual_device != expected_device {
        return Err(SparkJniError::Cuda(format!(
            "craton-bolt bound CUDA device {actual_device}, expected device {expected_device} \
             (ordinal {device_id})"
        )));
    }
    check_cuda("cuCtxSetCurrent", unsafe { cuCtxSetCurrent(ctx) })?;
    *latched = Some(device_id);
    Ok(())
}

#[cfg(feature = "cuda-stub")]
fn latch_bolt_device(
    _device_id: i32,
    _expected_device: CUdevice,
    _ctx: CUcontext,
) -> SparkJniResult<()> {
    Ok(())
}

impl CudaPrimaryContextGuard {
    /// Retain the primary context for `device_id` and bind it to the calling thread.
    pub fn retain(device_id: i32) -> SparkJniResult<Self> {
        if device_id < 0 {
            return Err(SparkJniError::Validation(format!(
                "device_id must be non-negative, got {device_id}"
            )));
        }

        if cfg!(feature = "cuda-stub") {
            return Ok(Self {
                device_id,
                device: device_id,
                ctx: ptr::null_mut(),
                total_vram: 0,
                retained: false,
                stub: true,
            });
        }

        check_cuda("cuInit", unsafe { cuInit(0) })?;

        let mut count: c_int = 0;
        check_cuda("cuDeviceGetCount", unsafe { cuDeviceGetCount(&mut count) })?;
        if count <= 0 || device_id >= count {
            let visible =
                std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_else(|_| "<unset>".to_owned());
            return Err(SparkJniError::Validation(format!(
                "CUDA device_id {device_id} out of range (visible devices: {count}, \
                 CUDA_VISIBLE_DEVICES={visible})"
            )));
        }

        let mut device: CUdevice = 0;
        check_cuda("cuDeviceGet", unsafe {
            cuDeviceGet(&mut device, device_id)
        })?;

        let mut total_mem: usize = 0;
        check_cuda("cuDeviceTotalMem_v2", unsafe {
            cuDeviceTotalMem_v2(&mut total_mem, device)
        })?;
        let total_vram = u64::try_from(total_mem).map_err(|_| {
            SparkJniError::Validation(format!("total VRAM size overflows u64: {total_mem}"))
        })?;

        let mut ctx: CUcontext = ptr::null_mut();
        check_cuda("cuDevicePrimaryCtxRetain", unsafe {
            cuDevicePrimaryCtxRetain(&mut ctx, device)
        })?;

        if let Err(err) = check_cuda("cuCtxSetCurrent", unsafe { cuCtxSetCurrent(ctx) })
            .and_then(|()| latch_bolt_device(device_id, device, ctx))
        {
            // Release our newly retained refcount so failed init does not leak.
            let _ = unsafe { cuDevicePrimaryCtxRelease(device) };
            return Err(err);
        }

        Ok(Self {
            device_id,
            device,
            ctx,
            total_vram,
            retained: true,
            stub: false,
        })
    }

    /// Bind this primary context to the calling thread.
    pub fn bind_current_thread(&self) -> SparkJniResult<()> {
        if self.stub {
            return Ok(());
        }
        check_cuda("cuCtxSetCurrent", unsafe { cuCtxSetCurrent(self.ctx) })
    }

    /// Verify that the calling thread's current CUDA context and device ordinal
    /// match this retained primary context.
    pub fn verify_current_context(&self) -> SparkJniResult<()> {
        if self.stub {
            return Ok(());
        }
        let mut current_ctx: CUcontext = ptr::null_mut();
        check_cuda("cuCtxGetCurrent", unsafe {
            cuCtxGetCurrent(&mut current_ctx)
        })?;
        if current_ctx != self.ctx {
            return Err(SparkJniError::Cuda(format!(
                "calling thread current CUDA context ({current_ctx:p}) does not match \
                 retained primary context ({:p}) on device {}",
                self.ctx, self.device_id
            )));
        }
        let mut current_dev: CUdevice = -1;
        check_cuda("cuCtxGetDevice", unsafe {
            cuCtxGetDevice(&mut current_dev)
        })?;
        if current_dev != self.device {
            return Err(SparkJniError::Cuda(format!(
                "calling thread CUDA device ({current_dev}) does not match retained device {} \
                 (ordinal {})",
                self.device, self.device_id
            )));
        }
        Ok(())
    }

    /// Total device VRAM in bytes as reported at context retention time.
    pub fn total_vram_bytes(&self) -> u64 {
        self.total_vram
    }

    /// Query currently free device VRAM in bytes on this context.
    pub fn free_vram_bytes(&self) -> SparkJniResult<u64> {
        if self.stub {
            return Ok(0);
        }
        self.bind_current_thread()?;
        let mut free: usize = 0;
        let mut total: usize = 0;
        check_cuda("cuMemGetInfo_v2", unsafe {
            cuMemGetInfo_v2(&mut free, &mut total)
        })?;
        u64::try_from(free)
            .map_err(|_| SparkJniError::Validation(format!("free VRAM size overflows u64: {free}")))
    }

    /// Device ordinal passed to [`Self::retain`].
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    /// Underlying `CUcontext` handle (null in `cuda-stub` mode).
    pub fn raw_context(&self) -> CUcontext {
        self.ctx
    }

    /// Whether this guard was created under `cuda-stub`.
    pub fn is_stub(&self) -> bool {
        self.stub
    }
}

impl Drop for CudaPrimaryContextGuard {
    fn drop(&mut self) {
        if self.retained && !self.stub {
            let rc = unsafe { cuDevicePrimaryCtxRelease(self.device) };
            if rc != CUDA_SUCCESS {
                log::warn!(
                    "cuDevicePrimaryCtxRelease failed on device {} with code {}",
                    self.device_id,
                    rc
                );
            }
            self.retained = false;
        }
    }
}

/// Thread-safe pool of `CU_STREAM_NON_BLOCKING` CUDA streams for concurrent Spark tasks.
pub struct StreamPool {
    streams: Mutex<Vec<CUstream>>,
    ctx: CUcontext,
    capacity: usize,
    stub_overflow_seq: AtomicUsize,
    stub: bool,
}

unsafe impl Send for StreamPool {}
unsafe impl Sync for StreamPool {}

impl StreamPool {
    /// Pre-allocate `capacity` non-blocking streams on the calling thread's current
    /// CUDA context. When `stub` is true, synthetic handles are generated without
    /// touching the CUDA driver.
    pub fn new(capacity: usize, stub: bool) -> SparkJniResult<Self> {
        Self::new_with_raw_ctx(capacity, ptr::null_mut(), stub)
    }

    /// Pre-allocate `capacity` non-blocking streams bound to `guard`'s primary context,
    /// ensuring overflow stream creation and teardown always bind the right context on
    /// arbitrary JVM/Spark worker threads.
    pub fn for_context(capacity: usize, guard: &CudaPrimaryContextGuard) -> SparkJniResult<Self> {
        guard.bind_current_thread()?;
        Self::new_with_raw_ctx(capacity, guard.raw_context(), guard.is_stub())
    }

    fn new_with_raw_ctx(capacity: usize, ctx: CUcontext, stub: bool) -> SparkJniResult<Self> {
        if capacity == 0 {
            return Err(SparkJniError::Validation(
                "StreamPool capacity must be greater than 0".to_owned(),
            ));
        }

        let effective_stub = stub || cfg!(feature = "cuda-stub");
        let mut streams = Vec::with_capacity(capacity);

        if effective_stub {
            for idx in 0..capacity {
                // Distinct non-null synthetic tokens for stub-mode checkout/return tests.
                streams.push(((idx + 1) * 0x1000) as CUstream);
            }
            return Ok(Self {
                streams: Mutex::new(streams),
                ctx: ptr::null_mut(),
                capacity,
                stub_overflow_seq: AtomicUsize::new(1),
                stub: true,
            });
        }

        if !ctx.is_null() {
            check_cuda("cuCtxSetCurrent", unsafe { cuCtxSetCurrent(ctx) })?;
        }

        for _ in 0..capacity {
            let mut stream: CUstream = ptr::null_mut();
            if let Err(err) = check_cuda("cuStreamCreate", unsafe {
                cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING)
            }) {
                for created in streams.drain(..) {
                    let _ = unsafe { cuStreamDestroy_v2(created) };
                }
                return Err(err);
            }
            streams.push(stream);
        }

        Ok(Self {
            streams: Mutex::new(streams),
            ctx,
            capacity,
            stub_overflow_seq: AtomicUsize::new(1),
            stub: false,
        })
    }

    /// Check out a non-blocking stream from the pool, creating a temporary overflow
    /// stream if all pooled streams are currently leased.
    pub fn checkout(&self) -> SparkJniResult<StreamLease<'_>> {
        if let Some(stream) = self.streams.lock().pop() {
            return Ok(StreamLease {
                pool: self,
                stream,
                overflow: false,
            });
        }

        if self.stub {
            let seq = self.stub_overflow_seq.fetch_add(1, Ordering::Relaxed);
            return Ok(StreamLease {
                pool: self,
                stream: (0xDEAD_0000_usize.saturating_add(seq)) as CUstream,
                overflow: true,
            });
        }

        if !self.ctx.is_null() {
            check_cuda("cuCtxSetCurrent", unsafe { cuCtxSetCurrent(self.ctx) })?;
        }

        let mut stream: CUstream = ptr::null_mut();
        check_cuda("cuStreamCreate(overflow)", unsafe {
            cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING)
        })?;
        Ok(StreamLease {
            pool: self,
            stream,
            overflow: true,
        })
    }

    /// Number of streams currently idle in the pool.
    pub fn available(&self) -> usize {
        self.streams.lock().len()
    }

    /// Configured pre-allocated stream pool capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the pool is operating in stub mode.
    pub fn is_stub(&self) -> bool {
        self.stub
    }
}

impl Drop for StreamPool {
    fn drop(&mut self) {
        if self.stub {
            return;
        }
        if !self.ctx.is_null() {
            let _ = unsafe { cuCtxSetCurrent(self.ctx) };
        }
        for stream in self.streams.get_mut().drain(..) {
            let rc = unsafe { cuStreamDestroy_v2(stream) };
            if rc != CUDA_SUCCESS {
                log::warn!("cuStreamDestroy_v2 failed during StreamPool drop: code {rc}");
            }
        }
    }
}

/// RAII lease on a pooled CUDA stream; synchronizes and returns the stream on Drop.
pub struct StreamLease<'a> {
    pool: &'a StreamPool,
    stream: CUstream,
    overflow: bool,
}

unsafe impl Send for StreamLease<'_> {}

impl StreamLease<'_> {
    /// Raw `CUstream` handle.
    pub fn raw(&self) -> CUstream {
        self.stream
    }

    /// Synchronize all queued work on this stream.
    pub fn synchronize(&self) -> SparkJniResult<()> {
        if self.pool.stub {
            return Ok(());
        }
        check_cuda("cuStreamSynchronize", unsafe {
            cuStreamSynchronize(self.stream)
        })
    }

    /// Returns true if this lease came from an on-demand overflow stream.
    pub fn is_overflow(&self) -> bool {
        self.overflow
    }
}

impl Drop for StreamLease<'_> {
    fn drop(&mut self) {
        if !self.pool.stub {
            if !self.pool.ctx.is_null() {
                let _ = unsafe { cuCtxSetCurrent(self.pool.ctx) };
            }
            // Drain pending work so the next borrower never inherits in-flight kernels/DMA.
            let sync_rc = unsafe { cuStreamSynchronize(self.stream) };
            if sync_rc != CUDA_SUCCESS {
                log::warn!("cuStreamSynchronize failed on StreamLease drop: code {sync_rc}");
            }
        }

        if self.overflow {
            if !self.pool.stub {
                let destroy_rc = unsafe { cuStreamDestroy_v2(self.stream) };
                if destroy_rc != CUDA_SUCCESS {
                    log::warn!(
                        "cuStreamDestroy_v2 failed on overflow StreamLease drop: code {destroy_rc}"
                    );
                }
            }
            return;
        }

        self.pool.streams.lock().push(self.stream);
    }
}

/// Executor-wide atomic VRAM budget semaphore shared across concurrent Spark tasks.
pub struct VramSemaphore {
    reserved_bytes: AtomicU64,
    max_vram_bytes: AtomicU64,
    total_device_bytes: u64,
}

impl VramSemaphore {
    /// Create a semaphore with an executor budget `max_vram_bytes` on a device of
    /// `total_device_bytes`.
    pub fn new(total_device_bytes: u64, max_vram_bytes: u64) -> Self {
        Self {
            reserved_bytes: AtomicU64::new(0),
            max_vram_bytes: AtomicU64::new(max_vram_bytes),
            total_device_bytes,
        }
    }

    fn reserve_bytes(&self, bytes: u64) -> Option<u64> {
        let limit = self.max_vram_bytes.load(Ordering::Acquire);
        let mut current = self.reserved_bytes.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes)?;
            if next > limit {
                return None;
            }
            match self.reserved_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(bytes),
                Err(observed) => current = observed,
            }
        }
    }

    /// Try to reserve `bytes` from the budget without blocking; returns `None` on overflow
    /// or when the reservation would exceed the configured limit.
    pub fn try_acquire(&self, bytes: u64) -> Option<VramLease<'_>> {
        self.reserve_bytes(bytes).map(|reserved| VramLease {
            semaphore: self,
            bytes: reserved,
        })
    }

    /// Try to reserve `bytes` into an owned [`OwnedVramLease`] suitable for `'static`
    /// registries (such as `DeviceColumnRegistry`) whose lifetime spans JNI calls.
    pub fn try_acquire_owned(self: &Arc<Self>, bytes: u64) -> Option<OwnedVramLease> {
        self.reserve_bytes(bytes).map(|reserved| OwnedVramLease {
            semaphore: Arc::clone(self),
            bytes: reserved,
        })
    }

    /// Manually release `bytes` back to the semaphore, saturating at zero.
    pub fn release(&self, bytes: u64) {
        let _ = self
            .reserved_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                Some(current.saturating_sub(bytes))
            });
    }

    /// Return `(reserved_bytes, max_vram_bytes, total_device_bytes)`.
    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.reserved_bytes.load(Ordering::Acquire),
            self.max_vram_bytes.load(Ordering::Acquire),
            self.total_device_bytes,
        )
    }

    /// Update the soft VRAM reservation limit dynamically.
    pub fn update_limit(&self, limit: u64) {
        self.max_vram_bytes.store(limit, Ordering::Release);
    }
}

/// RAII lease on reserved VRAM bytes; automatically releases on Drop.
pub struct VramLease<'a> {
    semaphore: &'a VramSemaphore,
    bytes: u64,
}

impl VramLease<'_> {
    /// Number of bytes held by this lease.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for VramLease<'_> {
    fn drop(&mut self) {
        self.semaphore.release(self.bytes);
    }
}

/// Owned RAII lease on reserved VRAM bytes for `'static` / cross-call handles;
/// automatically releases back to its [`VramSemaphore`] on Drop.
pub struct OwnedVramLease {
    semaphore: Arc<VramSemaphore>,
    bytes: u64,
}

impl OwnedVramLease {
    /// Number of bytes held by this lease.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for OwnedVramLease {
    fn drop(&mut self) {
        self.semaphore.release(self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_semaphore_acquire_release_and_overflow() {
        let sem = VramSemaphore::new(8_000, 1_000);
        assert_eq!(sem.stats(), (0, 1_000, 8_000));

        let lease1 = sem.try_acquire(600).expect("first acquire fits");
        assert_eq!(sem.stats(), (600, 1_000, 8_000));

        // Exceeds remaining 400 bytes.
        assert!(sem.try_acquire(401).is_none());
        // Integer addition overflow against u64::MAX must return None rather than wrap.
        assert!(sem.try_acquire(u64::MAX).is_none());

        let lease2 = sem.try_acquire(400).expect("exact fit succeeds");
        assert_eq!(sem.stats(), (1_000, 1_000, 8_000));
        assert!(sem.try_acquire(1).is_none());

        drop(lease1);
        assert_eq!(sem.stats(), (400, 1_000, 8_000));

        drop(lease2);
        assert_eq!(sem.stats(), (0, 1_000, 8_000));

        // Manual release past zero saturates safely.
        sem.release(999);
        assert_eq!(sem.stats(), (0, 1_000, 8_000));

        sem.update_limit(2_000);
        assert_eq!(sem.stats(), (0, 2_000, 8_000));
    }

    #[test]
    fn stream_pool_stub_checkout_and_overflow_return() {
        assert!(StreamPool::new(0, true).is_err());

        let pool = StreamPool::new(2, true).expect("stub pool creates");
        assert!(pool.is_stub());
        assert_eq!(pool.capacity(), 2);
        assert_eq!(pool.available(), 2);

        let s1 = pool.checkout().expect("first lease");
        let s2 = pool.checkout().expect("second lease");
        assert!(!s1.is_overflow());
        assert!(!s2.is_overflow());
        assert_ne!(s1.raw(), s2.raw());
        assert_eq!(pool.available(), 0);

        // Exhausting capacity creates an overflow lease that does not inflate pool count.
        let s3 = pool.checkout().expect("overflow lease");
        assert!(s3.is_overflow());
        assert!(s3.synchronize().is_ok());

        drop(s3);
        assert_eq!(pool.available(), 0);

        drop(s1);
        assert_eq!(pool.available(), 1);
        drop(s2);
        assert_eq!(pool.available(), 2);
    }

    #[test]
    fn context_guard_rejects_negative_device_id() {
        let err = CudaPrimaryContextGuard::retain(-1)
            .err()
            .expect("negative rejected");
        assert!(matches!(err, SparkJniError::Validation(_)));
    }

    #[test]
    fn owned_vram_lease_releases_across_drop_and_stub_verify_succeeds() {
        let sem = Arc::new(VramSemaphore::new(4_096, 1_024));
        let owned = sem.try_acquire_owned(700).expect("owned lease fits");
        assert_eq!(owned.bytes(), 700);
        assert_eq!(sem.stats(), (700, 1_024, 4_096));
        assert!(sem.try_acquire_owned(400).is_none());

        drop(owned);
        assert_eq!(sem.stats(), (0, 1_024, 4_096));

        if cfg!(feature = "cuda-stub") {
            let guard = CudaPrimaryContextGuard::retain(0).expect("stub retain");
            assert_eq!(guard.device_id(), 0);
            assert!(guard.raw_context().is_null());
            assert_eq!(guard.total_vram_bytes(), 0);
            assert_eq!(guard.free_vram_bytes().unwrap(), 0);
            assert!(guard.bind_current_thread().is_ok());
            assert!(guard.verify_current_context().is_ok());

            let pool = StreamPool::for_context(2, &guard).expect("stub pool for_context");
            assert_eq!(pool.capacity(), 2);
            let lease = pool.checkout().unwrap();
            assert!(!lease.raw().is_null());
            assert!(lease.synchronize().is_ok());

            assert!(matches!(
                check_cuda("stub_op", CUDA_ERROR_STUB),
                Err(SparkJniError::Unsupported(_))
            ));
            assert!(matches!(
                check_cuda("err_op", 1),
                Err(SparkJniError::Cuda(_))
            ));
        }
    }
}
