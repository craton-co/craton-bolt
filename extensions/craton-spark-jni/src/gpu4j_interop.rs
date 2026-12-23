// SPDX-License-Identifier: Apache-2.0

//! Step 7 zero-copy device pointer handover to CratonVM `gpu4j`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use arrow_array::{Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::DataType;
use bytemuck::Pod;
use craton_bolt::GpuBuffer;
use parking_lot::Mutex;

use crate::context::{OwnedVramLease, StreamLease, VramSemaphore};
use crate::error::{SparkJniError, SparkJniResult};

/// Wire-protocol column type codes shared with Java `BoltGpu4jInterop`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtypeCode {
    Int32 = 1,
    Int64 = 2,
    Float32 = 3,
    Float64 = 4,
}

impl DtypeCode {
    /// Map an Arrow primitive [`DataType`] to its `gpu4j` wire code.
    pub fn from_arrow(dt: &DataType) -> SparkJniResult<Self> {
        match dt {
            DataType::Int32 => Ok(Self::Int32),
            DataType::Int64 => Ok(Self::Int64),
            DataType::Float32 => Ok(Self::Float32),
            DataType::Float64 => Ok(Self::Float64),
            other => Err(SparkJniError::Unsupported(format!(
                "gpu4j handover supports Int32/Int64/Float32/Float64 only, got {other}"
            ))),
        }
    }

    /// Numeric wire representation for JNI `[i64; 5]` export tuples.
    pub fn as_i32(self) -> i32 {
        self as i32
    }
}

/// Owned typed GPU allocation keeping the underlying `CUdeviceptr` live until
/// Java explicitly releases the handle.
pub enum OwnedGpuCol {
    Int32(GpuBuffer<i32>),
    Int64(GpuBuffer<i64>),
    Float32(GpuBuffer<f32>),
    Float64(GpuBuffer<f64>),
}

impl OwnedGpuCol {
    /// Raw `CUdeviceptr` (`0` for empty 0-row allocations).
    pub fn device_ptr(&self) -> u64 {
        match self {
            Self::Int32(b) => b.device_ptr(),
            Self::Int64(b) => b.device_ptr(),
            Self::Float32(b) => b.device_ptr(),
            Self::Float64(b) => b.device_ptr(),
        }
    }

    /// Logical element count.
    pub fn len(&self) -> usize {
        match self {
            Self::Int32(b) => b.len(),
            Self::Int64(b) => b.len(),
            Self::Float32(b) => b.len(),
            Self::Float64(b) => b.len(),
        }
    }

    /// True when the column holds zero rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Valid device byte length (`len * size_of::<T>()`).
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Int32(b) => b.byte_len(),
            Self::Int64(b) => b.byte_len(),
            Self::Float32(b) => b.byte_len(),
            Self::Float64(b) => b.byte_len(),
        }
    }

    /// Wire dtype code for this typed GPU column.
    pub fn dtype_code(&self) -> DtypeCode {
        match self {
            Self::Int32(_) => DtypeCode::Int32,
            Self::Int64(_) => DtypeCode::Int64,
            Self::Float32(_) => DtypeCode::Float32,
            Self::Float64(_) => DtypeCode::Float64,
        }
    }

    /// Block until every CUDA stream recorded on the underlying buffer has drained,
    /// ensuring `gpu4j` consumers never observe in-flight async writes.
    pub fn fence_recorded_streams(&self) {
        match self {
            Self::Int32(b) => b.fence_recorded_streams(),
            Self::Int64(b) => b.fence_recorded_streams(),
            Self::Float32(b) => b.fence_recorded_streams(),
            Self::Float64(b) => b.fence_recorded_streams(),
        }
    }
}

/// Metadata and ownership wrapper for a single exported GPU device column.
///
/// Holding `_vram_lease` alongside `_buffer` ensures exported `gpu4j` buffers
/// remain counted against the executor's [`VramSemaphore`] until released.
pub struct DeviceColumnAllocation {
    _buffer: OwnedGpuCol,
    _vram_lease: Option<OwnedVramLease>,
    pub device_ptr: u64,
    pub byte_len: usize,
    pub row_count: usize,
    pub dtype_code: i32,
}

fn upload_primitive<T: Pod>(
    values: &[T],
    wrap: fn(GpuBuffer<T>) -> OwnedGpuCol,
    stream: Option<&StreamLease<'_>>,
) -> SparkJniResult<OwnedGpuCol> {
    if values.is_empty() {
        // Avoid calling `cuMemAlloc_v2(0)` (which fails with CUDA_ERROR_INVALID_VALUE);
        // `GpuBuffer::empty()` yields `device_ptr == 0` with `byte_len == 0`.
        return Ok(wrap(GpuBuffer::empty()));
    }

    let buffer = match stream {
        Some(lease) => {
            let mut buf = GpuBuffer::with_capacity(values.len())?;
            buf.copy_from_async(values, lease.raw())?;
            // Synchronize the H2D transfer before exposing `device_ptr` to `gpu4j`.
            lease.synchronize()?;
            buf
        }
        None => GpuBuffer::from_slice(values)?,
    };

    Ok(wrap(buffer))
}

fn downcast_values<'a, A: Array + 'static>(
    col: &'a dyn Array,
    expected: &str,
) -> SparkJniResult<&'a A> {
    col.as_any().downcast_ref::<A>().ok_or_else(|| {
        SparkJniError::Validation(format!(
            "internal Arrow downcast mismatch: expected {expected}, got {}",
            col.data_type()
        ))
    })
}

/// Thread-safe registry retaining exported GPU buffers until `gpu4j` releases them.
pub struct DeviceColumnRegistry {
    entries: Mutex<HashMap<i64, DeviceColumnAllocation>>,
    vram_semaphore: Mutex<Option<Arc<VramSemaphore>>>,
    reserved_bytes: AtomicU64,
    next_id: AtomicI64,
}

impl Default for DeviceColumnRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceColumnRegistry {
    /// Create a new empty column handle registry without an attached [`VramSemaphore`].
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            vram_semaphore: Mutex::new(None),
            reserved_bytes: AtomicU64::new(0),
            next_id: AtomicI64::new(1),
        }
    }

    /// Create a registry whose allocations are bounded by and accounted against `vram_semaphore`.
    pub fn with_vram_semaphore(vram_semaphore: Arc<VramSemaphore>) -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            vram_semaphore: Mutex::new(Some(vram_semaphore)),
            reserved_bytes: AtomicU64::new(0),
            next_id: AtomicI64::new(1),
        }
    }

    /// Process-wide singleton registry used by JNI entry points.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<DeviceColumnRegistry> = OnceLock::new();
        GLOBAL.get_or_init(DeviceColumnRegistry::new)
    }

    /// Attach an executor-wide [`VramSemaphore`] so future exports reserve VRAM against it.
    pub fn attach_vram_semaphore(&self, vram_semaphore: Arc<VramSemaphore>) {
        *self.vram_semaphore.lock() = Some(vram_semaphore);
    }

    /// Detach any attached [`VramSemaphore`] (existing leases remain valid until dropped).
    pub fn detach_vram_semaphore(&self) {
        *self.vram_semaphore.lock() = None;
    }

    /// Total device bytes currently retained in this registry.
    pub fn reserved_vram_bytes(&self) -> u64 {
        self.reserved_bytes.load(Ordering::Acquire)
    }

    fn reserve_for_export(&self, byte_len: usize) -> SparkJniResult<Option<OwnedVramLease>> {
        if byte_len == 0 {
            return Ok(None);
        }
        let bytes_u64 = u64::try_from(byte_len).map_err(|_| {
            SparkJniError::Validation(format!("gpu4j column byte_len {byte_len} overflows u64"))
        })?;
        let sem_opt = self.vram_semaphore.lock().clone();
        let Some(sem) = sem_opt else {
            return Ok(None);
        };
        sem.try_acquire_owned(bytes_u64).map(Some).ok_or_else(|| {
            let (reserved, limit, total) = sem.stats();
            SparkJniError::VramExhausted(format!(
                "gpu4j handover requires {bytes_u64} bytes, exceeding VRAM semaphore \
                     (reserved={reserved}, limit={limit}, total={total})"
            ))
        })
    }

    fn register_owned(
        &self,
        col: OwnedGpuCol,
        vram_lease: Option<OwnedVramLease>,
    ) -> SparkJniResult<[i64; 5]> {
        let row_count = col.len();
        // Enforce the empty-batch ABI contract: `[handle_id, 0, 0, 0, dtype_code]`.
        let (device_ptr, byte_len) = if row_count == 0 {
            (0, 0)
        } else {
            (col.device_ptr(), col.byte_len())
        };
        let dtype_code = col.dtype_code().as_i32();

        let byte_len_i64 = i64::try_from(byte_len).map_err(|_| {
            SparkJniError::Validation(format!("gpu4j column byte_len {byte_len} exceeds i64::MAX"))
        })?;
        let row_count_i64 = i64::try_from(row_count).map_err(|_| {
            SparkJniError::Validation(format!(
                "gpu4j column row_count {row_count} exceeds i64::MAX"
            ))
        })?;
        // Bit-preserving u64 -> jlong transport for 64-bit CUdeviceptr addresses.
        let device_ptr_i64 = device_ptr as i64;
        let dtype_i64 = i64::from(dtype_code);

        let handle_id = self
            .next_id
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                cur.checked_add(1)
            })
            .map_err(|_| SparkJniError::Validation("gpu4j handle ID space exhausted".to_owned()))?;

        let alloc = DeviceColumnAllocation {
            _buffer: col,
            _vram_lease: vram_lease,
            device_ptr,
            byte_len,
            row_count,
            dtype_code,
        };

        let mut entries = self.entries.lock();
        entries.insert(handle_id, alloc);
        self.reserved_bytes
            .fetch_add(byte_len as u64, Ordering::AcqRel);

        Ok([
            handle_id,
            device_ptr_i64,
            byte_len_i64,
            row_count_i64,
            dtype_i64,
        ])
    }

    /// Upload column `col_idx` from `batch` to GPU VRAM and register an owned handle.
    ///
    /// Returns `[handle_id, device_ptr, byte_len, row_count, dtype_code]`.
    pub fn export_array_column(
        &self,
        batch: &RecordBatch,
        col_idx: usize,
    ) -> SparkJniResult<[i64; 5]> {
        self.export_array_column_on_stream(batch, col_idx, None)
    }

    /// Upload column `col_idx` from `batch` using an optional pooled CUDA stream,
    /// synchronizing all H2D work before returning the `CUdeviceptr` handle to `gpu4j`.
    ///
    /// Empty columns (`row_count == 0`) return `[handle_id, 0, 0, 0, dtype_code]` without
    /// calling `cuMemAlloc_v2(0)`.
    pub fn export_array_column_on_stream(
        &self,
        batch: &RecordBatch,
        col_idx: usize,
        stream: Option<&StreamLease<'_>>,
    ) -> SparkJniResult<[i64; 5]> {
        if col_idx >= batch.num_columns() {
            return Err(SparkJniError::Validation(format!(
                "column index {col_idx} out of bounds for RecordBatch with {} columns",
                batch.num_columns()
            )));
        }

        let col = batch.column(col_idx);
        if col.null_count() > 0 {
            return Err(SparkJniError::Unsupported(format!(
                "gpu4j handover cannot export column {col_idx} with {} nulls",
                col.null_count()
            )));
        }

        let dtype = DtypeCode::from_arrow(col.data_type())?;
        let elem_size = match dtype {
            DtypeCode::Int32 | DtypeCode::Float32 => 4usize,
            DtypeCode::Int64 | DtypeCode::Float64 => 8usize,
        };
        let byte_len = col.len().checked_mul(elem_size).ok_or_else(|| {
            SparkJniError::Validation("gpu4j column byte_len overflow".to_owned())
        })?;
        let vram_lease = self.reserve_for_export(byte_len)?;

        let owned_col = match dtype {
            DtypeCode::Int32 => {
                let arr = downcast_values::<Int32Array>(col.as_ref(), "Int32Array")?;
                upload_primitive(arr.values().as_ref(), OwnedGpuCol::Int32, stream)?
            }
            DtypeCode::Int64 => {
                let arr = downcast_values::<Int64Array>(col.as_ref(), "Int64Array")?;
                upload_primitive(arr.values().as_ref(), OwnedGpuCol::Int64, stream)?
            }
            DtypeCode::Float32 => {
                let arr = downcast_values::<Float32Array>(col.as_ref(), "Float32Array")?;
                upload_primitive(arr.values().as_ref(), OwnedGpuCol::Float32, stream)?
            }
            DtypeCode::Float64 => {
                let arr = downcast_values::<Float64Array>(col.as_ref(), "Float64Array")?;
                upload_primitive(arr.values().as_ref(), OwnedGpuCol::Float64, stream)?
            }
        };

        // Ensure any stream recorded on the buffer is drained prior to handover.
        owned_col.fence_recorded_streams();
        self.register_owned(owned_col, vram_lease)
    }

    /// Register an already device-resident [`OwnedGpuCol`] for zero-copy `gpu4j` handover.
    ///
    /// Synchronizes `stream` (when provided) and fences every stream recorded on the
    /// underlying [`GpuBuffer`] so `gpu4j` consumers cannot race in-flight async kernels.
    pub fn export_device_column(
        &self,
        col: OwnedGpuCol,
        stream: Option<&StreamLease<'_>>,
    ) -> SparkJniResult<[i64; 5]> {
        if let Some(lease) = stream {
            lease.synchronize()?;
        }
        col.fence_recorded_streams();
        let vram_lease = if col.is_empty() {
            None
        } else {
            self.reserve_for_export(col.byte_len())?
        };
        self.register_owned(col, vram_lease)
    }

    /// Release and free the GPU buffer associated with `handle_id`.
    pub fn release_handle(&self, handle_id: i64) -> SparkJniResult<()> {
        if handle_id <= 0 {
            return Err(SparkJniError::Validation(format!(
                "invalid gpu4j column handle {handle_id}"
            )));
        }
        let removed = {
            let mut entries = self.entries.lock();
            let removed = entries.remove(&handle_id);
            if let Some(ref alloc) = removed {
                self.reserved_bytes
                    .fetch_sub(alloc.byte_len as u64, Ordering::AcqRel);
            }
            removed
        };
        match removed {
            Some(alloc) => {
                drop(alloc);
                Ok(())
            }
            None => Err(SparkJniError::Validation(format!(
                "unknown or already-released gpu4j column handle {handle_id}"
            ))),
        }
    }

    /// Release an exported buffer by its raw `device_ptr` (no-op for `0`).
    ///
    /// Returns `true` if a live allocation was found and freed.
    pub fn release_device_ptr(&self, device_ptr: u64) -> bool {
        if device_ptr == 0 {
            return false;
        }
        let mut entries = self.entries.lock();
        let target_id = entries
            .iter()
            .find_map(|(&id, alloc)| (alloc.device_ptr == device_ptr).then_some(id));
        if let Some(id) = target_id {
            if let Some(alloc) = entries.remove(&id) {
                self.reserved_bytes
                    .fetch_sub(alloc.byte_len as u64, Ordering::AcqRel);
                drop(entries);
                drop(alloc);
                return true;
            }
        }
        false
    }

    /// Drop all retained GPU column allocations (called on executor shutdown).
    pub fn clear_all(&self) {
        let mut entries = self.entries.lock();
        entries.clear();
        self.reserved_bytes.store(0, Ordering::Release);
    }

    /// Number of currently retained GPU column allocations.
    pub fn active_count(&self) -> usize {
        self.entries.lock().len()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{Field, Schema};

    use super::*;

    #[test]
    fn dtype_code_maps_supported_and_rejects_unsupported() {
        assert_eq!(
            DtypeCode::from_arrow(&DataType::Int32).unwrap(),
            DtypeCode::Int32
        );
        assert_eq!(
            DtypeCode::from_arrow(&DataType::Int64).unwrap(),
            DtypeCode::Int64
        );
        assert_eq!(
            DtypeCode::from_arrow(&DataType::Float32).unwrap(),
            DtypeCode::Float32
        );
        assert_eq!(
            DtypeCode::from_arrow(&DataType::Float64).unwrap(),
            DtypeCode::Float64
        );

        let err = DtypeCode::from_arrow(&DataType::Utf8).unwrap_err();
        assert!(matches!(err, SparkJniError::Unsupported(_)));
    }

    #[test]
    fn registry_rejects_out_of_bounds_nulls_and_bad_handles() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(vec![Some(1), None])),
                Arc::new(arrow_array::StringArray::from(vec!["x", "y"])),
            ],
        )
        .unwrap();

        let reg = DeviceColumnRegistry::new();
        assert!(matches!(
            reg.export_array_column(&batch, 2),
            Err(SparkJniError::Validation(_))
        ));
        assert!(matches!(
            reg.export_array_column(&batch, 0),
            Err(SparkJniError::Unsupported(_))
        ));
        assert!(matches!(
            reg.export_array_column(&batch, 1),
            Err(SparkJniError::Unsupported(_))
        ));
        assert!(matches!(
            reg.release_handle(0),
            Err(SparkJniError::Validation(_))
        ));
        assert!(matches!(
            reg.release_handle(999),
            Err(SparkJniError::Validation(_))
        ));
        assert!(!reg.release_device_ptr(0));
    }

    #[test]
    fn registry_exports_empty_column_and_releases() {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(Vec::<i64>::new()))])
                .unwrap();

        let sem = Arc::new(VramSemaphore::new(4_096, 1_024));
        let reg = DeviceColumnRegistry::with_vram_semaphore(Arc::clone(&sem));
        let exported = reg
            .export_array_column(&batch, 0)
            .expect("empty export succeeds");
        assert_eq!(exported[0], 1);
        assert_eq!(exported[1], 0);
        assert_eq!(exported[2], 0);
        assert_eq!(exported[3], 0);
        assert_eq!(exported[4], DtypeCode::Int64.as_i32() as i64);
        assert_eq!(reg.active_count(), 1);
        assert_eq!(reg.reserved_vram_bytes(), 0);
        assert_eq!(sem.stats(), (0, 1_024, 4_096));

        reg.release_handle(exported[0]).expect("release succeeds");
        assert_eq!(reg.active_count(), 0);
        assert!(reg.release_handle(exported[0]).is_err());
    }

    #[test]
    fn registry_vram_semaphore_enforces_limit_and_releases_on_drop() {
        let sem = Arc::new(VramSemaphore::new(4_096, 1_024));
        let reg = DeviceColumnRegistry::with_vram_semaphore(Arc::clone(&sem));

        assert!(reg.reserve_for_export(0).unwrap().is_none());

        let lease = reg
            .reserve_for_export(800)
            .expect("within limit")
            .expect("non-zero lease");
        assert_eq!(sem.stats(), (800, 1_024, 4_096));
        assert!(matches!(
            reg.reserve_for_export(300),
            Err(SparkJniError::VramExhausted(_))
        ));

        drop(lease);
        assert_eq!(sem.stats(), (0, 1_024, 4_096));
    }

    #[test]
    fn export_device_column_handles_empty_buffer_cleanly() {
        let reg = DeviceColumnRegistry::new();
        let exported = reg
            .export_device_column(OwnedGpuCol::Float32(GpuBuffer::empty()), None)
            .expect("empty device column export succeeds");
        assert_eq!(exported[1], 0);
        assert_eq!(exported[2], 0);
        assert_eq!(exported[3], 0);
        assert_eq!(exported[4], DtypeCode::Float32.as_i32() as i64);
        reg.clear_all();
        assert_eq!(reg.active_count(), 0);
        assert_eq!(reg.reserved_vram_bytes(), 0);

        let col_i32 = OwnedGpuCol::Int32(GpuBuffer::empty());
        assert!(col_i32.is_empty());
        assert_eq!(col_i32.len(), 0);
        assert_eq!(col_i32.byte_len(), 0);
        assert_eq!(col_i32.device_ptr(), 0);
        assert_eq!(col_i32.dtype_code(), DtypeCode::Int32);
        col_i32.fence_recorded_streams();

        let pool = crate::context::StreamPool::new(1, true).unwrap();
        let stream = pool.checkout().unwrap();
        let exported2 = reg
            .export_device_column(OwnedGpuCol::Int64(GpuBuffer::empty()), Some(&stream))
            .unwrap();
        assert_eq!(exported2[4], DtypeCode::Int64.as_i32() as i64);
        assert!(!reg.release_device_ptr(12345));
        reg.release_handle(exported2[0]).unwrap();
    }
}
