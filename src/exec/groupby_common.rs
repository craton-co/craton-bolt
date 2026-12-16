// SPDX-License-Identifier: AGPL-3.0-only

//! Shared host-side helpers for the GROUP BY execution family.
//!
//! ## Why this module exists (dedup — groupby_common)
//!
//! The audit's top maintainability finding was that a cluster of host-side
//! helper functions and key-packing types were COPY-PASTED across the three
//! sibling GROUP BY executors —
//! [`crate::exec::groupby`] (classic sentinel kernel),
//! [`crate::exec::groupby_valid`] (sentinel-free slot-valid-flag kernel), and
//! [`crate::exec::groupby_with_pre`] (fused pre-projection + GROUP BY).
//!
//! The copies had already DRIFTED: the V-17 hardening of `pack_keys`
//! (switching the bare `<<` shift to `wrapping_shl` so a future `shift == 64`
//! regression produces a deterministic `0` instead of UB / a debug panic) had
//! to be applied to `groupby.rs` and then *separately* re-applied to
//! `groupby_valid.rs`. That class of "fix-it-twice" bug is exactly what this
//! module removes: there is now ONE canonical copy of each truly-identical
//! helper, with `pub(crate)` visibility, and the three executors import them.
//!
//! ## What lives here vs. what stayed local
//!
//! Only helpers whose copies were *byte-equivalent in behavior* (after
//! adopting the most-hardened variant where copies had drifted) were
//! consolidated. The key-packing types and functions
//! ([`KeyComponent`], [`KeyValue`], [`PackedKeys`], [`pack_keys`],
//! [`decode_key`], [`load_key_column_bits`]) lived in two of the three
//! executors with one subtle difference — the classic `groupby.rs` copy
//! carried a `KeyComponent::name` field (read by its `pack_keys` unit tests
//! and surfaced in two-column error messages) while the `groupby_valid.rs`
//! copy did not. The canonical version here keeps the SUPERSET (the `name`
//! field is present); `groupby_valid`'s production path never reads it, so
//! adopting the superset is behavior-preserving there.
//!
//! Helpers that are NOT shared (and intentionally stay local):
//!   * `key_array_contains_sentinel` (only `groupby.rs` — classic-kernel
//!     sentinel pre-flight).
//!   * `launch_keys_kernel` / `launch_agg_kernel` (each executor has a
//!     different kernel ABI — classic 4/6-param, valid-flag 8/11/12-param,
//!     with-pre 4/5/6/7-param — so they are genuinely different code, not
//!     copies).
//!   * `column_should_use_native_validity` / `dispatch_native_validity`
//!     (different per-executor kernel coverage matrices).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array,
    Int32Array, Int64Array, RecordBatch, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray,
};

use crate::cuda::cuda_sys::{self, CUdeviceptr};
use crate::cuda::GpuVec;
use crate::error::{BoltError, BoltResult};
use crate::exec::launch::CudaStream;
use crate::exec::module_cache;
use crate::exec::n_rows_to_u32;
use crate::jit::agg_kernels::ReduceOp;
use crate::plan::logical_plan::{DataType, Expr, Field, Schema, TimeUnit};
use crate::plan::physical_plan::{AggregateSpec, ColumnIO};

// ---------------------------------------------------------------------------
// Stage-3 pinned D2H helpers.
//
// dedup (groupby_common): consolidated from the byte-identical copies in
// `groupby.rs`, `groupby_valid.rs`, and `groupby_with_pre.rs`. Each
// accumulator-download site previously called `gpu_vec.to_vec()?`, which uses
// a synchronous `cuMemcpyDtoH_v2`. These helpers swap that for the pinned
// `to_pinned_async` + `stream.synchronize()` + host-host copy sequence,
// matching the Stage-3 pattern in `aggregate.rs::reduce_gpu_vec`.
//
// They are monomorphised on the element type so they can land directly in an
// `AccDownload` variant without further casts. The trailing
// `as_slice().to_vec()` is the one unavoidable host-host copy — Arrow arrays
// cannot be built directly on top of a `PinnedHostBuffer`.
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn download_pinned_i32(v: &GpuVec<i32>, stream: &CudaStream) -> BoltResult<Vec<i32>> {
    let pinned = v.to_pinned_async(stream.raw())?;
    stream.synchronize()?;
    Ok(pinned.as_slice().to_vec())
}

#[inline]
pub(crate) fn download_pinned_i64(v: &GpuVec<i64>, stream: &CudaStream) -> BoltResult<Vec<i64>> {
    let pinned = v.to_pinned_async(stream.raw())?;
    stream.synchronize()?;
    Ok(pinned.as_slice().to_vec())
}

#[inline]
pub(crate) fn download_pinned_f32(v: &GpuVec<f32>, stream: &CudaStream) -> BoltResult<Vec<f32>> {
    let pinned = v.to_pinned_async(stream.raw())?;
    stream.synchronize()?;
    Ok(pinned.as_slice().to_vec())
}

#[inline]
pub(crate) fn download_pinned_f64(v: &GpuVec<f64>, stream: &CudaStream) -> BoltResult<Vec<f64>> {
    let pinned = v.to_pinned_async(stream.raw())?;
    stream.synchronize()?;
    Ok(pinned.as_slice().to_vec())
}

// ---------------------------------------------------------------------------
// Pool-invalidated device column [min, max] bounds cache.
//
// Keyed by `CUdeviceptr`, storing `(len, min_i64, max_i64)`. Purged inline in
// `GpuBuffer::Drop` (with a lock-free `BOUNDS_COUNT == 0` guard when empty) and
// cleared in `CudaContext::Drop`, so a recycled device pointer or resized view
// can never observe stale bounds.
// ---------------------------------------------------------------------------

type DeviceBoundsMap = parking_lot::Mutex<HashMap<CUdeviceptr, (usize, i64, i64)>>;
static BOUNDS_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEVICE_COL_BOUNDS: once_cell::sync::Lazy<DeviceBoundsMap> =
    once_cell::sync::Lazy::new(|| parking_lot::Mutex::new(HashMap::new()));

#[inline]
pub(crate) fn invalidate_device_bounds(ptr: CUdeviceptr) {
    if BOUNDS_COUNT.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut map = DEVICE_COL_BOUNDS.lock();
    if map.remove(&ptr).is_some() {
        BOUNDS_COUNT.store(map.len(), Ordering::Relaxed);
    }
}

pub(crate) fn clear_device_bounds() {
    let mut map = DEVICE_COL_BOUNDS.lock();
    map.clear();
    BOUNDS_COUNT.store(0, Ordering::Relaxed);
}

const COL_MINMAX_PTX: &str = r#".version 7.5
.target sm_70
.address_size 64

.visible .entry bolt_col_minmax_i32(.param .u64 p_src, .param .u64 p_out, .param .u32 p_n)
{
    .shared .align 4 .b8 s_min[1024];
    .shared .align 4 .b8 s_max[1024];
    .reg .pred %p<5>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %nctaid.x;
    mad.lo.u32 %r4, %r1, %r2, %r0;
    mul.lo.u32 %r5, %r3, %r2;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r6, [p_n];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;

    mov.s32 %r7, 2147483647;
    mov.s32 %r8, -2147483648;

LOOP32:
    setp.ge.u32 %p0, %r4, %r6;
    @%p0 bra END32;
    mul.wide.u32 %rd2, %r4, 4;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.nc.s32 %r9, [%rd3];
    min.s32 %r7, %r7, %r9;
    max.s32 %r8, %r8, %r9;
    add.u32 %r4, %r4, %r5;
    bra LOOP32;

END32:
    mov.u64 %rd6, s_min;
    mov.u64 %rd7, s_max;
    mul.wide.u32 %rd8, %r0, 4;
    add.u64 %rd9, %rd6, %rd8;
    add.u64 %rd10, %rd7, %rd8;
    st.shared.s32 [%rd9], %r7;
    st.shared.s32 [%rd10], %r8;
    bar.sync 0;

    mov.u32 %r11, 128;
RED32:
    setp.lt.u32 %p1, %r0, %r11;
    @!%p1 bra RSYNC32;
    add.u32 %r12, %r0, %r11;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd6, %rd11;
    add.u64 %rd13, %rd7, %rd11;
    ld.shared.s32 %r13, [%rd12];
    ld.shared.s32 %r14, [%rd13];
    min.s32 %r7, %r7, %r13;
    max.s32 %r8, %r8, %r14;
    st.shared.s32 [%rd9], %r7;
    st.shared.s32 [%rd10], %r8;
RSYNC32:
    bar.sync 0;
    shr.u32 %r11, %r11, 1;
    setp.gt.u32 %p2, %r11, 0;
    @%p2 bra RED32;

    setp.ne.u32 %p3, %r0, 0;
    @%p3 ret;
    atom.global.min.s32 %r15, [%rd1], %r7;
    atom.global.max.s32 %r15, [%rd1 + 4], %r8;
    ret;
}

.visible .entry bolt_col_minmax_i64(.param .u64 p_src, .param .u64 p_out, .param .u32 p_n)
{
    .shared .align 8 .b8 s_min[2048];
    .shared .align 8 .b8 s_max[2048];
    .reg .pred %p<5>;
    .reg .b32 %r<11>;
    .reg .b64 %rd<19>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %nctaid.x;
    mad.lo.u32 %r4, %r1, %r2, %r0;
    mul.lo.u32 %r5, %r3, %r2;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r6, [p_n];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;

    mov.s64 %rd4, 9223372036854775807;
    mov.s64 %rd5, -9223372036854775808;

LOOP64:
    setp.ge.u32 %p0, %r4, %r6;
    @%p0 bra END64;
    mul.wide.u32 %rd2, %r4, 8;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.nc.s64 %rd6, [%rd3];
    min.s64 %rd4, %rd4, %rd6;
    max.s64 %rd5, %rd5, %rd6;
    add.u32 %r4, %r4, %r5;
    bra LOOP64;

END64:
    mov.u64 %rd10, s_min;
    mov.u64 %rd11, s_max;
    mul.wide.u32 %rd12, %r0, 8;
    add.u64 %rd13, %rd10, %rd12;
    add.u64 %rd14, %rd11, %rd12;
    st.shared.s64 [%rd13], %rd4;
    st.shared.s64 [%rd14], %rd5;
    bar.sync 0;

    mov.u32 %r8, 128;
RED64:
    setp.lt.u32 %p1, %r0, %r8;
    @!%p1 bra RSYNC64;
    add.u32 %r9, %r0, %r8;
    mul.wide.u32 %rd15, %r9, 8;
    add.u64 %rd16, %rd10, %rd15;
    add.u64 %rd17, %rd11, %rd15;
    ld.shared.s64 %rd7, [%rd16];
    ld.shared.s64 %rd8, [%rd17];
    min.s64 %rd4, %rd4, %rd7;
    max.s64 %rd5, %rd5, %rd8;
    st.shared.s64 [%rd13], %rd4;
    st.shared.s64 [%rd14], %rd5;
RSYNC64:
    bar.sync 0;
    shr.u32 %r8, %r8, 1;
    setp.gt.u32 %p2, %r8, 0;
    @%p2 bra RED64;

    setp.ne.u32 %p3, %r0, 0;
    @%p3 ret;
    atom.global.min.s64 %rd9, [%rd1], %rd4;
    atom.global.max.s64 %rd9, [%rd1 + 8], %rd5;
    ret;
}
"#;

pub(crate) fn device_bounds_i32_ptr(
    ptr: CUdeviceptr,
    n_rows: usize,
    stream: &CudaStream,
) -> BoltResult<(i32, i32)> {
    if n_rows == 0 {
        return Ok((0, -1));
    }
    if BOUNDS_COUNT.load(Ordering::Relaxed) != 0 {
        if let Some(&(cached_len, lo, hi)) = DEVICE_COL_BOUNDS.lock().get(&ptr) {
            if cached_len == n_rows {
                return Ok((lo as i32, hi as i32));
            }
        }
    }
    let mut n32 = n_rows_to_u32(n_rows)?;
    let grid = n32.div_ceil(256).clamp(1, 1024);
    let out = GpuVec::<i32>::from_slice_async(&[i32::MAX, i32::MIN], stream.raw())?;
    let module = module_cache::get_or_build_module(
        module_path!(),
        "bolt_col_minmax_v1".to_string(),
        None,
        || Ok(COL_MINMAX_PTX.to_string()),
    )?;
    let func = module.function("bolt_col_minmax_i32")?;
    let mut src_p = ptr;
    let mut out_p = out.device_ptr();
    let mut params: [*mut c_void; 3] = [
        &mut src_p as *mut CUdeviceptr as *mut c_void,
        &mut out_p as *mut CUdeviceptr as *mut c_void,
        &mut n32 as *mut u32 as *mut c_void,
    ];
    cuda_sys::ensure_ctx_current()?;
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            func.raw(),
            grid,
            1,
            1,
            256,
            1,
            1,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    let host = download_pinned_i32(&out, stream)?;
    let (lo, hi) = (host[0], host[1]);
    {
        let mut map = DEVICE_COL_BOUNDS.lock();
        map.insert(ptr, (n_rows, i64::from(lo), i64::from(hi)));
        BOUNDS_COUNT.store(map.len(), Ordering::Relaxed);
    }
    Ok((lo, hi))
}

pub(crate) fn device_bounds_i64_ptr(
    ptr: CUdeviceptr,
    n_rows: usize,
    stream: &CudaStream,
) -> BoltResult<(i64, i64)> {
    if n_rows == 0 {
        return Ok((0, -1));
    }
    if BOUNDS_COUNT.load(Ordering::Relaxed) != 0 {
        if let Some(&(cached_len, lo, hi)) = DEVICE_COL_BOUNDS.lock().get(&ptr) {
            if cached_len == n_rows {
                return Ok((lo, hi));
            }
        }
    }
    let mut n32 = n_rows_to_u32(n_rows)?;
    let grid = n32.div_ceil(256).clamp(1, 1024);
    let out = GpuVec::<i64>::from_slice_async(&[i64::MAX, i64::MIN], stream.raw())?;
    let module = module_cache::get_or_build_module(
        module_path!(),
        "bolt_col_minmax_v1".to_string(),
        None,
        || Ok(COL_MINMAX_PTX.to_string()),
    )?;
    let func = module.function("bolt_col_minmax_i64")?;
    let mut src_p = ptr;
    let mut out_p = out.device_ptr();
    let mut params: [*mut c_void; 3] = [
        &mut src_p as *mut CUdeviceptr as *mut c_void,
        &mut out_p as *mut CUdeviceptr as *mut c_void,
        &mut n32 as *mut u32 as *mut c_void,
    ];
    cuda_sys::ensure_ctx_current()?;
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            func.raw(),
            grid,
            1,
            1,
            256,
            1,
            1,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ))?;
    }
    let host = download_pinned_i64(&out, stream)?;
    let (lo, hi) = (host[0], host[1]);
    {
        let mut map = DEVICE_COL_BOUNDS.lock();
        map.insert(ptr, (n_rows, lo, hi));
        BOUNDS_COUNT.store(map.len(), Ordering::Relaxed);
    }
    Ok((lo, hi))
}

// ---------------------------------------------------------------------------
// Key column extraction, packing, and decoding.
//
// dedup (groupby_common): consolidated from `groupby.rs` and
// `groupby_valid.rs`. The canonical copy is the classic `groupby.rs` variant
// (the more-hardened superset): it keeps the `KeyComponent::name` field and
// the V-17 `wrapping_shl` in `pack_keys`. `groupby_valid.rs` previously had a
// `name`-less `KeyComponent`; adopting the superset is behavior-preserving
// there because its production path never reads `name`.
// ---------------------------------------------------------------------------

/// Number of bits a column's encoded value occupies inside a packed i64 key.
/// Anything wider than 64 bits total is rejected (composite-hash fallback is
/// not implemented in v1).
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`
/// (the two copies were byte-identical).
pub(crate) fn key_bit_width(dtype: DataType) -> BoltResult<u32> {
    match dtype {
        DataType::Int32 | DataType::Float32 | DataType::Bool | DataType::Date32 => Ok(32),
        DataType::Int64 | DataType::Float64 | DataType::Timestamp(_, _) => Ok(64),
        // 128-bit keys exceed the 64-bit packed slot budget, so `pack_keys`
        // triggers its `> 64 bits` branch and `execute_groupby` delegates to
        // `groupby_wide`.
        DataType::Decimal128(_, _) => Ok(128),
        DataType::Utf8 | DataType::Extended(_) => Err(BoltError::Type(format!(
            "GROUP BY key dtype {:?} not supported in v1",
            dtype
        ))),
    }
}

/// Per-group-by-column metadata: the original dtype and the bit offset at
/// which this column's value is packed inside the i64 key (low = 0).
///
/// dedup (groupby_common): the canonical (superset) variant. The `name` field
/// is read by `groupby.rs`'s `pack_keys` unit tests and surfaced in the
/// two-column row-count-mismatch error message; `groupby_valid.rs` does not
/// read it but carrying it is inert there.
#[derive(Debug, Clone)]
pub(crate) struct KeyComponent {
    /// Column name (used for error messages and field naming).
    // used by: pack_keys_two_int32 test (asserts component identity)
    #[allow(dead_code)]
    pub(crate) name: String,
    /// Original dtype as declared by the plan (drives encode/decode).
    pub(crate) original_dtype: DataType,
    /// Bit position within the i64 key — low = 0, high = 32 for the
    /// two-column pack. Single-column keys always use offset 0.
    pub(crate) bit_offset: u32,
}

/// Result of [`pack_keys`]: the per-row encoded i64 key column plus enough
/// metadata to decode each unique slot back into its constituent columns.
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`.
#[derive(Debug)]
pub(crate) struct PackedKeys {
    /// i64-encoded keys ready to upload, one entry per input row. NULL-key
    /// rows (per `key_valid`) carry an undefined bit pattern at their slot
    /// because the per-column loader propagates garbage values; callers MUST
    /// filter via `key_valid` before forwarding to the GPU.
    pub(crate) keys_i64: Vec<i64>,
    /// Per-column dtype + original ordinal in `aggregate.inputs`, in pack order.
    pub(crate) components: Vec<KeyComponent>,
    /// Per-row keep mask: `true` iff every GROUP BY key column is non-null at
    /// that row. `None` means "all key columns have zero nulls" — the fast
    /// path where no filtering is required.
    pub(crate) key_valid: Option<Vec<bool>>,
}

/// Typed per-column key value as decoded from a packed i64.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum KeyValue {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Date32(i32),
    Timestamp(i64),
}

/// Read the per-row value of one group-by column out of `batch` and return a
/// `Vec<u64>` of its low-significance bit pattern, zero-extended into u64,
/// plus an optional per-row validity mask (`Some(false)` at NULL positions).
///
/// For Int32 this is the unsigned 32-bit representation (i.e. sign bits are
/// dropped); for Int64 it's a straight bitcast; for floats it's `to_bits`.
/// The result is ready to be OR'd into a packed key at the right shift.
///
/// When the input array has no NULLs the returned mask is `None` (saves a
/// per-row allocation in the common path). Callers must treat `None` as
/// "all valid". For NULL positions the raw u64 bit pattern is whatever
/// happens to live in the values buffer — callers MUST drop those rows
/// before they reach the GPU keys kernel, otherwise garbage bytes from the
/// NULL slots will form a fake group.
///
/// Review C12: `-0.0` is canonicalised to `+0.0` (see [`canonicalise_f32`] /
/// [`canonicalise_f64`]) so signed-zero pairs hash into one group. F3: every
/// NaN bit pattern is also folded to a single canonical quiet NaN so all NaN
/// keys collapse into one group, matching DuckDB.
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`
/// (the two copies were byte-identical apart from doc wording).
pub(crate) fn load_key_column_bits(
    key_io: &ColumnIO,
    batch: &RecordBatch,
) -> BoltResult<(Vec<u64>, Option<Vec<bool>>)> {
    let idx = batch.schema().index_of(&key_io.name).map_err(|e| {
        BoltError::Plan(format!(
            "GROUP BY key '{}' not present in table batch: {}",
            key_io.name, e
        ))
    })?;
    let arr = batch.column(idx);

    // Sanity-check the dtype matches what the plan promised.
    let arr_dtype = arrow_dtype_to_plan(arr.data_type())?;
    if arr_dtype != key_io.dtype {
        return Err(BoltError::Type(format!(
            "GROUP BY key '{}' dtype mismatch: plan says {:?}, batch has {:?}",
            key_io.name, key_io.dtype, arr_dtype
        )));
    }

    let null_mask: Option<Vec<bool>> = if arr.null_count() == 0 {
        None
    } else {
        Some((0..arr.len()).map(|i| !arr.is_null(i)).collect())
    };

    let bits = match key_io.dtype {
        DataType::Int32 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| downcast_err(&key_io.name, "Int32"))?;
            pa.values().iter().map(|&v| v as u32 as u64).collect()
        }
        DataType::Int64 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| downcast_err(&key_io.name, "Int64"))?;
            pa.values().iter().map(|&v| v as u64).collect()
        }
        DataType::Float32 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| downcast_err(&key_io.name, "Float32"))?;
            // Review C12: canonicalise -0.0 -> +0.0 so signed-zero pairs hash
            // into one group. F3: all NaN payloads fold to one canonical quiet
            // NaN so NaN keys collapse into a single group (DuckDB semantics).
            pa.values()
                .iter()
                .map(|&v| canonicalise_f32(v).to_bits() as u64)
                .collect()
        }
        DataType::Float64 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| downcast_err(&key_io.name, "Float64"))?;
            // Review C12: same signed-zero canonicalisation as Float32.
            pa.values()
                .iter()
                .map(|&v| canonicalise_f64(v).to_bits())
                .collect()
        }
        DataType::Bool => {
            let ba = arr
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| downcast_err(&key_io.name, "Bool"))?;
            (0..ba.len())
                .map(|i| {
                    if !ba.is_null(i) && ba.value(i) {
                        1u64
                    } else {
                        0u64
                    }
                })
                .collect()
        }
        DataType::Date32 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Date32Array>()
                .ok_or_else(|| downcast_err(&key_io.name, "Date32"))?;
            pa.values().iter().map(|&v| v as u32 as u64).collect()
        }
        DataType::Timestamp(unit, _) => match unit {
            TimeUnit::Second => arr
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .ok_or_else(|| downcast_err(&key_io.name, "TimestampSecond"))?
                .values()
                .iter()
                .map(|&v| v as u64)
                .collect(),
            TimeUnit::Millisecond => arr
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .ok_or_else(|| downcast_err(&key_io.name, "TimestampMillisecond"))?
                .values()
                .iter()
                .map(|&v| v as u64)
                .collect(),
            TimeUnit::Microsecond => arr
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| downcast_err(&key_io.name, "TimestampMicrosecond"))?
                .values()
                .iter()
                .map(|&v| v as u64)
                .collect(),
            TimeUnit::Nanosecond => arr
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .ok_or_else(|| downcast_err(&key_io.name, "TimestampNanosecond"))?
                .values()
                .iter()
                .map(|&v| v as u64)
                .collect(),
        },
        DataType::Utf8 | DataType::Decimal128(_, _) | DataType::Extended(_) => {
            return Err(BoltError::Type(format!(
                "GROUP BY key dtype {:?} not supported in v1",
                key_io.dtype
            )))
        }
    };
    Ok((bits, null_mask))
}

/// Canonicalise a float GROUP BY / DISTINCT key so that values which SQL
/// (DuckDB) treats as equal hash into one group:
///
/// * `-0.0` is folded to `+0.0` so signed-zero pairs key the same group
///   (review C12).
/// * Every NaN bit pattern (any payload, quiet or signalling, either sign)
///   is folded to the single canonical quiet NaN (`f64::NAN`). This matches
///   DuckDB, which treats all NaN as one GROUP BY / DISTINCT key (F3). Without
///   this, two NaNs with different payloads — or even the negative-NaN half —
///   would form distinct groups, diverging from the reference engine.
///
/// All float key operators (GROUP BY, DISTINCT, JOIN) must agree on this
/// equivalence relation. `join::extract_key` carries its own copy; the
/// `distinct::` / `groupby_wide::` copies are kept in lock-step.
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`
/// (the two copies were byte-identical).
#[inline]
pub(crate) fn canonicalise_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// `f32` analogue of [`canonicalise_f64`].
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`.
#[inline]
pub(crate) fn canonicalise_f32(x: f32) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else if x == 0.0 {
        0.0
    } else {
        x
    }
}

/// Encode each group-by column (in `aggregate.group_by` order) into a single
/// i64 key per row. Returns the encoded keys plus per-column metadata for the
/// reverse trip in `build_key_arrays` / `build_key_arrays_from_entries`.
///
/// Supported packings — all LOSSLESS, so distinct tuples produce distinct
/// i64 keys and the existing single-i64-key kernel needs no changes:
///
/// | columns                      | encoding                                   |
/// |------------------------------|--------------------------------------------|
/// | (Int32,)                     | `v as u32 as u64 as i64` (sign-extended)   |
/// | (Int64,)                     | `v as i64` (identity)                      |
/// | (Float32,)                   | `f.to_bits() as u64 as i64`                |
/// | (Float64,)                   | `f.to_bits() as i64`                       |
/// | (Int32, Int32)               | `(a << 32) \| b`, b is u32 zero-extended    |
/// | (Int32, Float32)             | same, using bit patterns                   |
/// | (Float32, Float32)           | same, using bit patterns                   |
///
/// Anything wider than 64 bits of combined key material (e.g. two Int64s,
/// two Float64s, or three or more columns) returns a "not yet supported"
/// error — the composite-hash + host-side verification fallback is deferred.
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`.
/// The canonical body is the V-17-hardened one — it uses `wrapping_shl` so a
/// future regression where `shift == 64` produces a deterministic `0` instead
/// of triggering UB / a debug panic on a bare `<<` overshift. This is the
/// single source of truth that previously had to be fixed twice.
pub(crate) fn pack_keys(aggregate: &AggregateSpec, batch: &RecordBatch) -> BoltResult<PackedKeys> {
    if aggregate.group_by.is_empty() {
        return Err(BoltError::Other(
            "pack_keys: aggregate has no GROUP BY columns".into(),
        ));
    }

    // Resolve every group-by ordinal to a ColumnIO and validate widths.
    let mut col_ios: Vec<&ColumnIO> = Vec::with_capacity(aggregate.group_by.len());
    let mut total_bits: u32 = 0;
    for &ord in &aggregate.group_by {
        let io = aggregate.inputs.get(ord).ok_or_else(|| {
            BoltError::Plan(format!(
                "pack_keys: group_by ordinal {} out of range (only {} inputs)",
                ord,
                aggregate.inputs.len()
            ))
        })?;
        let bits = key_bit_width(io.dtype)?;
        total_bits = total_bits.saturating_add(bits);
        col_ios.push(io);
    }

    if aggregate.group_by.len() > 2 {
        return Err(BoltError::Other(format!(
            "multi-column GROUP BY with > 64 bits of key width not yet supported \
             ({} columns requested)",
            aggregate.group_by.len()
        )));
    }
    if total_bits > 64 {
        return Err(BoltError::Other(format!(
            "multi-column GROUP BY with > 64 bits of key width not yet supported \
             (requested columns total {} bits)",
            total_bits
        )));
    }

    // Build the per-column bit streams + the component metadata.
    //
    // Layout convention (matches the doc comment above):
    //   - For one column: the value occupies the low 32 (or 64) bits.
    //     bit_offset = 0.
    //   - For two columns: the FIRST group-by column occupies the HIGH 32
    //     bits (bit_offset = 32), the second occupies the LOW 32 bits
    //     (bit_offset = 0).
    let mut components: Vec<KeyComponent> = Vec::with_capacity(aggregate.group_by.len());
    let mut bit_streams: Vec<Vec<u64>> = Vec::with_capacity(aggregate.group_by.len());

    // Accumulate per-key-column null masks into a single combined `key_valid`
    // vector. If every key column has zero nulls we keep `combined_mask` as
    // `None` (the common fast path).
    let mut combined_mask: Option<Vec<bool>> = None;

    if aggregate.group_by.len() == 1 {
        let io = col_ios[0];
        let (bits, mask) = load_key_column_bits(io, batch)?;
        components.push(KeyComponent {
            name: io.name.clone(),
            original_dtype: io.dtype,
            bit_offset: 0,
        });
        if let Some(m) = mask {
            combined_mask = Some(m);
        }
        bit_streams.push(bits);
    } else {
        // len == 2, total_bits <= 64. Both individual widths are <= 32 (else
        // total_bits > 64), so the high column gets bit_offset=32 and the
        // low column gets bit_offset=0.
        let io_hi = col_ios[0];
        let io_lo = col_ios[1];
        let (bits_hi, mask_hi) = load_key_column_bits(io_hi, batch)?;
        let (bits_lo, mask_lo) = load_key_column_bits(io_lo, batch)?;
        if bits_hi.len() != bits_lo.len() {
            return Err(BoltError::Other(format!(
                "pack_keys: group-by columns '{}' and '{}' have different row \
                 counts ({} vs {})",
                io_hi.name,
                io_lo.name,
                bits_hi.len(),
                bits_lo.len()
            )));
        }
        components.push(KeyComponent {
            name: io_hi.name.clone(),
            original_dtype: io_hi.dtype,
            bit_offset: 32,
        });
        components.push(KeyComponent {
            name: io_lo.name.clone(),
            original_dtype: io_lo.dtype,
            bit_offset: 0,
        });
        bit_streams.push(bits_hi);
        bit_streams.push(bits_lo);
        // Combine: a row is valid iff every key column is non-null at that row.
        combined_mask = and_masks(mask_hi, mask_lo);
    }

    // OR each column's bit stream into the final i64 column at the right
    // shift. The first stream determines the row count; we already verified
    // lengths match above.
    let n_rows = bit_streams[0].len();
    let mut keys_i64: Vec<i64> = vec![0i64; n_rows];
    for (comp, stream) in components.iter().zip(bit_streams.iter()) {
        // For single-column keys the per-column width may be 64, in which
        // case we MUST avoid a shift by 64 — only the bit_offset == 0 case
        // is relevant for 64-bit widths and the shift is a no-op.
        let shift = comp.bit_offset;
        let bit_width = key_bit_width(comp.original_dtype)?;
        debug_assert!(
            shift + bit_width <= 64,
            "pack_keys: shift+width must fit i64"
        );
        // V-17: use `wrapping_shl` so that a future regression where
        // `shift == 64` (e.g. a 32-bit dtype appended after a 64-bit field)
        // produces a deterministic 0 instead of triggering UB / a debug panic
        // on a bare `<<` overshift. For the supported case (`shift` in 0..=32
        // with 32-bit widths, or `shift == 0` with a 64-bit width) this is
        // identical to `raw << shift`. Consolidating here (dedup —
        // groupby_common) is what removes the "fix-it-twice" drift class: the
        // hardening previously had to be applied to `groupby.rs` and then
        // re-applied to `groupby_valid.rs` separately.
        for (i, &raw) in stream.iter().enumerate() {
            let packed = raw.wrapping_shl(shift) as i64;
            // Bitwise OR (preserving any bits already set by earlier streams).
            keys_i64[i] = ((keys_i64[i] as u64) | (packed as u64)) as i64;
        }
    }

    Ok(PackedKeys {
        keys_i64,
        components,
        key_valid: combined_mask,
    })
}

/// Logical AND of two optional masks. `None` denotes "all-true" (no nulls
/// from that side). Returns `None` only when both inputs are `None`.
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`
/// (the two copies were byte-identical).
pub(crate) fn and_masks(a: Option<Vec<bool>>, b: Option<Vec<bool>>) -> Option<Vec<bool>> {
    match (a, b) {
        (None, None) => None,
        (Some(m), None) | (None, Some(m)) => Some(m),
        (Some(ma), Some(mb)) => {
            debug_assert_eq!(ma.len(), mb.len(), "and_masks: length mismatch");
            Some(ma.iter().zip(mb.iter()).map(|(x, y)| *x && *y).collect())
        }
    }
}

/// Reverse of [`pack_keys`] for a single packed i64 key: extract each
/// component value as a typed [`KeyValue`] in the same order the components
/// were packed (i.e. matching `aggregate.group_by` order).
///
/// dedup (groupby_common): consolidated from `groupby.rs` / `groupby_valid.rs`.
/// All copies agreed on the bare `>>` here (no overshift risk — the shifts are
/// only ever 0 or 32 for 32-bit fields, and the 64-bit field uses the whole
/// word), so the bare shift is kept verbatim.
#[cfg(test)]
pub(crate) fn decode_key(packed: i64, components: &[KeyComponent]) -> Vec<KeyValue> {
    let mut out: Vec<KeyValue> = Vec::with_capacity(components.len());
    let u = packed as u64;
    for comp in components {
        let raw = match comp.original_dtype {
            DataType::Int32 | DataType::Float32 | DataType::Bool | DataType::Date32 => {
                // 32-bit field at `bit_offset`. Mask to u32.
                (u >> comp.bit_offset) & 0xFFFF_FFFFu64
            }
            DataType::Int64 | DataType::Float64 | DataType::Timestamp(_, _) => {
                // 64-bit field: there can be at most one component and
                // bit_offset is always 0.
                u
            }
            DataType::Utf8 | DataType::Decimal128(_, _) | DataType::Extended(_) => 0,
        };
        let val = match comp.original_dtype {
            DataType::Int32 => KeyValue::I32(raw as u32 as i32),
            DataType::Int64 => KeyValue::I64(raw as i64),
            DataType::Float32 => KeyValue::F32(f32::from_bits(raw as u32)),
            DataType::Float64 => KeyValue::F64(f64::from_bits(raw)),
            DataType::Bool => KeyValue::Bool(raw != 0),
            DataType::Date32 => KeyValue::Date32(raw as u32 as i32),
            DataType::Timestamp(_, _) => KeyValue::Timestamp(raw as i64),
            DataType::Utf8 | DataType::Decimal128(_, _) | DataType::Extended(_) => KeyValue::I64(0),
        };
        out.push(val);
    }
    out
}

/// Count of distinct values in `keys`. Linear, O(n) using a HashSet.
///
/// dedup (groupby_common): consolidated from the byte-identical copies in
/// `groupby.rs`, `groupby_valid.rs`, and `groupby_with_pre.rs`.
pub(crate) fn unique_count(keys: &[i64]) -> usize {
    let mut set: HashSet<i64> = HashSet::with_capacity(keys.len().min(1 << 20));
    for &k in keys {
        set.insert(k);
    }
    set.len()
}

/// Smallest power of two >= `n` (saturating to `usize::MAX`'s previous pow-2
/// on overflow).
///
/// dedup (groupby_common): consolidated from the byte-identical copies in
/// `groupby.rs`, `groupby_valid.rs`, and `groupby_with_pre.rs`.
pub(crate) fn next_pow2(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut p: usize = 1;
    while p < n {
        match p.checked_mul(2) {
            Some(v) => p = v,
            None => return p, // already as large as we can express
        }
    }
    p
}

/// `Type` error for a failed Arrow downcast on column `name`.
pub(crate) fn downcast_err(name: &str, expected: &str) -> BoltError {
    BoltError::Type(format!(
        "GROUP BY input column '{}' could not be downcast to {}",
        name, expected
    ))
}

/// Map Arrow `DataType` to our plan `DataType`.
pub(crate) fn arrow_dtype_to_plan(d: &arrow_schema::DataType) -> BoltResult<DataType> {
    crate::exec::schema_convert::arrow_dtype_to_plan(d)
}

/// Build an Arrow `Schema` from our plan `Schema` for the output `RecordBatch`.
pub(crate) fn plan_schema_to_arrow_schema(s: &Schema) -> BoltResult<Arc<arrow_schema::Schema>> {
    crate::exec::schema_convert::plan_schema_to_arrow_schema(s)
}

/// Build an output Arrow `Schema`, upgrading any field whose corresponding
/// output `ArrayRef` carries nulls to `nullable = true`.
pub(crate) fn build_output_arrow_schema(
    schema: &Schema,
    arrays: &[ArrayRef],
) -> BoltResult<Arc<arrow_schema::Schema>> {
    let base = plan_schema_to_arrow_schema(schema)?;
    let fields: Vec<arrow_schema::FieldRef> = base
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            if !f.is_nullable() && arrays.get(i).is_some_and(|a| a.null_count() > 0) {
                Arc::new(f.as_ref().clone().with_nullable(true))
            } else {
                Arc::clone(f)
            }
        })
        .collect();
    Ok(Arc::new(arrow_schema::Schema::new(fields)))
}

/// Resolve `name` to its `ColumnIO` within `inputs`.
pub(crate) fn resolve_input<'a>(inputs: &'a [ColumnIO], name: &str) -> BoltResult<&'a ColumnIO> {
    inputs.iter().find(|c| c.name == name).ok_or_else(|| {
        BoltError::Plan(format!(
            "aggregate input column '{}' not found in plan inputs",
            name
        ))
    })
}

/// Extract the column name from a bare-column-ref expression.
pub(crate) fn bare_column_name(expr: &Expr) -> BoltResult<&str> {
    match expr {
        Expr::Column(name) => Ok(name.as_str()),
        Expr::Alias(inner, _) => bare_column_name(inner),
        _ => Err(BoltError::Other(
            "GROUP BY: aggregate input must be a bare column reference in v1".into(),
        )),
    }
}

/// Return the per-row validity mask for `col_io` in `batch`, or `None` if
/// the column has no nulls.
pub(crate) fn column_null_mask(
    col_io: &ColumnIO,
    batch: &RecordBatch,
) -> BoltResult<Option<Vec<bool>>> {
    let idx = batch.schema().index_of(&col_io.name).map_err(|e| {
        BoltError::Plan(format!(
            "aggregate input '{}' not present in table batch: {}",
            col_io.name, e
        ))
    })?;
    let arr = batch.column(idx);
    if arr.null_count() == 0 {
        Ok(None)
    } else {
        Ok(Some((0..arr.len()).map(|i| !arr.is_null(i)).collect()))
    }
}

/// A filtered key column for a single aggregate launch: either a borrowed
/// view of the shared `group_col` or a freshly-uploaded smaller column for
/// the `(key_valid AND value_valid)` joint mask.
pub(crate) enum FilteredKeys<'a> {
    Borrowed {
        group_col: &'a GpuVec<i64>,
        host_keys: &'a [i64],
        n_rows: usize,
    },
    Owned {
        group_col: GpuVec<i64>,
        host_keys: Vec<i64>,
        n_rows: usize,
    },
}

impl<'a> FilteredKeys<'a> {
    pub(crate) fn col(&self) -> &GpuVec<i64> {
        match self {
            FilteredKeys::Borrowed { group_col, .. } => group_col,
            FilteredKeys::Owned { group_col, .. } => group_col,
        }
    }

    pub(crate) fn n_rows(&self) -> usize {
        match self {
            FilteredKeys::Borrowed { n_rows, .. } | FilteredKeys::Owned { n_rows, .. } => *n_rows,
        }
    }

    pub(crate) fn host_keys(&self) -> &[i64] {
        match self {
            FilteredKeys::Borrowed { host_keys, .. } => host_keys,
            FilteredKeys::Owned { host_keys, .. } => host_keys,
        }
    }
}

/// Reuse `group_col` when `value_valid` is `None`, or host-filter
/// `cached_host_keys` against the joint `(key_valid AND value_valid)` mask
/// without a redundant D2H download and upload the compacted `i64` keys.
pub(crate) fn prepare_filtered_keys<'a>(
    group_col: &'a GpuVec<i64>,
    n_rows: usize,
    key_valid: Option<&[bool]>,
    value_valid: Option<&[bool]>,
    cached_host_keys: &'a [i64],
    stream: &CudaStream,
) -> BoltResult<FilteredKeys<'a>> {
    let Some(value_valid_unwrapped) = value_valid else {
        return Ok(FilteredKeys::Borrowed {
            group_col,
            host_keys: cached_host_keys,
            n_rows,
        });
    };

    let value_valid_filtered: Vec<bool> = match key_valid {
        Some(kv) => kv
            .iter()
            .zip(value_valid_unwrapped.iter())
            .filter_map(|(&k, &v)| if k { Some(v) } else { None })
            .collect(),
        None => value_valid_unwrapped.to_vec(),
    };
    debug_assert_eq!(value_valid_filtered.len(), n_rows);
    debug_assert_eq!(cached_host_keys.len(), n_rows);

    let filtered: Vec<i64> = cached_host_keys
        .iter()
        .zip(value_valid_filtered.iter())
        .filter_map(|(&k, &v)| if v { Some(k) } else { None })
        .collect();
    let filtered_n = filtered.len();
    let owned = GpuVec::<i64>::from_slice_async(&filtered, stream.raw())?;
    Ok(FilteredKeys::Owned {
        group_col: owned,
        host_keys: filtered,
        n_rows: filtered_n,
    })
}

/// Host-side per-group integer `SUM` overflow guard (`i64::checked_add`).
pub(crate) fn checked_group_sum(values: &[i64], host_keys: &[i64]) -> BoltResult<()> {
    debug_assert_eq!(
        values.len(),
        host_keys.len(),
        "checked_group_sum: value/key columns must be aligned 1:1",
    );
    let mut sums: HashMap<i64, i64> = HashMap::with_capacity(host_keys.len().min(1 << 20));
    for (&v, &key) in values.iter().zip(host_keys.iter()) {
        let slot = sums.entry(key).or_insert(0i64);
        *slot = slot.checked_add(v).ok_or_else(|| {
            BoltError::Type("SUM(integer) overflow: accumulator exceeds i64 range".to_string())
        })?;
    }
    Ok(())
}

/// Native-validity companion to [`checked_group_sum`].
pub(crate) fn checked_group_sum_native_validity(
    values: &[i64],
    value_valid: &[bool],
    group_col: &GpuVec<i64>,
) -> BoltResult<()> {
    debug_assert_eq!(values.len(), value_valid.len());
    let host_keys: Vec<i64> = group_col.to_vec()?;
    debug_assert_eq!(host_keys.len(), values.len());
    let mut vals: Vec<i64> = Vec::with_capacity(values.len());
    let mut keys: Vec<i64> = Vec::with_capacity(values.len());
    for ((&v, &valid), &key) in values.iter().zip(value_valid.iter()).zip(host_keys.iter()) {
        if valid {
            vals.push(v);
            keys.push(key);
        }
    }
    checked_group_sum(&vals, &keys)
}

/// Collect a primitive Arrow array's values into a `Vec`, keeping rows where
/// `(key_valid AND value_valid)` is true.
pub(crate) fn collect_filtered_primitive<P>(
    pa: &arrow_array::PrimitiveArray<P>,
    key_valid: Option<&[bool]>,
    value_valid: Option<&[bool]>,
) -> Vec<P::Native>
where
    P: arrow_array::types::ArrowPrimitiveType,
    P::Native: Copy,
{
    let n = pa.len();
    let vals = pa.values();
    let mut out: Vec<P::Native> = Vec::with_capacity(n);
    for i in 0..n {
        let kv = key_valid.map(|m| m[i]).unwrap_or(true);
        let vv = value_valid.map(|m| m[i]).unwrap_or(true);
        if kv && vv {
            out.push(vals[i]);
        }
    }
    out
}

/// NULL-filtered `i64` tick extraction for grouped `MIN`/`MAX` over `Timestamp`.
pub(crate) fn collect_filtered_timestamp(
    arr: &dyn Array,
    name: &str,
    key_valid: Option<&[bool]>,
    value_valid: Option<&[bool]>,
) -> BoltResult<Vec<i64>> {
    use arrow_array::types::{
        TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType,
    };
    use arrow_schema::{DataType as ArrowDataType, TimeUnit as ArrowTimeUnit};
    macro_rules! collect_ts {
        ($p:ty, $arr_ty:ty, $label:literal) => {{
            let pa = arr
                .as_any()
                .downcast_ref::<$arr_ty>()
                .ok_or_else(|| downcast_err(name, $label))?;
            Ok(collect_filtered_primitive::<$p>(pa, key_valid, value_valid))
        }};
    }
    match arr.data_type() {
        ArrowDataType::Timestamp(ArrowTimeUnit::Second, _) => {
            collect_ts!(TimestampSecondType, TimestampSecondArray, "TimestampSecond")
        }
        ArrowDataType::Timestamp(ArrowTimeUnit::Millisecond, _) => collect_ts!(
            TimestampMillisecondType,
            TimestampMillisecondArray,
            "TimestampMillisecond"
        ),
        ArrowDataType::Timestamp(ArrowTimeUnit::Microsecond, _) => collect_ts!(
            TimestampMicrosecondType,
            TimestampMicrosecondArray,
            "TimestampMicrosecond"
        ),
        ArrowDataType::Timestamp(ArrowTimeUnit::Nanosecond, _) => collect_ts!(
            TimestampNanosecondType,
            TimestampNanosecondArray,
            "TimestampNanosecond"
        ),
        other => Err(BoltError::Type(format!(
            "GROUP BY aggregate input '{}' is not a Timestamp array: {:?}",
            name, other
        ))),
    }
}

/// Pull a numeric/bool/decimal input column out of `batch`, convert to `f64`,
/// and drop positions where `(key_valid AND value_valid)` is false.
pub(crate) fn load_input_column_as_f64_filtered(
    col_io: &ColumnIO,
    batch: &RecordBatch,
    key_valid: Option<&[bool]>,
    value_valid: Option<&[bool]>,
) -> BoltResult<Vec<f64>> {
    let idx = batch.schema().index_of(&col_io.name).map_err(|e| {
        BoltError::Plan(format!(
            "AVG input '{}' not present in table batch: {}",
            col_io.name, e
        ))
    })?;
    let arr = batch.column(idx);
    match col_io.dtype {
        DataType::Int32 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| downcast_err(&col_io.name, "Int32"))?;
            Ok(filter_iter_to_f64(pa, key_valid, value_valid, |v| v as f64))
        }
        DataType::Int64 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| downcast_err(&col_io.name, "Int64"))?;
            Ok(filter_iter_to_f64(pa, key_valid, value_valid, |v| v as f64))
        }
        DataType::Float32 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| downcast_err(&col_io.name, "Float32"))?;
            Ok(filter_iter_to_f64(pa, key_valid, value_valid, |v| v as f64))
        }
        DataType::Float64 => {
            let pa = arr
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| downcast_err(&col_io.name, "Float64"))?;
            Ok(filter_iter_to_f64(pa, key_valid, value_valid, |v| v))
        }
        DataType::Bool => {
            let ba = arr
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| downcast_err(&col_io.name, "Bool"))?;
            let n = ba.len();
            let mut out: Vec<f64> = Vec::with_capacity(n);
            for i in 0..n {
                let kv = key_valid.map(|m| m[i]).unwrap_or(true);
                let vv = value_valid.map(|m| m[i]).unwrap_or(true);
                if kv && vv {
                    out.push(if ba.value(i) { 1.0 } else { 0.0 });
                }
            }
            Ok(out)
        }
        DataType::Decimal128(_, scale) => {
            let da = arr
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .ok_or_else(|| downcast_err(&col_io.name, "Decimal128"))?;
            let pow = 10f64.powi(scale as i32);
            Ok(filter_iter_to_f64(da, key_valid, value_valid, |v| {
                (v as f64) / pow
            }))
        }
        DataType::Utf8 | DataType::Date32 | DataType::Timestamp(_, _) | DataType::Extended(_) => {
            Err(BoltError::Type(format!(
                "AVG input dtype {:?} not supported (column '{}')",
                col_io.dtype, col_io.name
            )))
        }
    }
}

/// Walk a primitive Arrow array, apply the joint validity mask, and cast via `f`.
pub(crate) fn filter_iter_to_f64<P, F>(
    pa: &arrow_array::PrimitiveArray<P>,
    key_valid: Option<&[bool]>,
    value_valid: Option<&[bool]>,
    f: F,
) -> Vec<f64>
where
    P: arrow_array::types::ArrowPrimitiveType,
    P::Native: Copy,
    F: Fn(P::Native) -> f64,
{
    let n = pa.len();
    let vals = pa.values();
    let mut out: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        let kv = key_valid.map(|m| m[i]).unwrap_or(true);
        let vv = value_valid.map(|m| m[i]).unwrap_or(true);
        if kv && vv {
            out.push(f(vals[i]));
        }
    }
    out
}

/// Build one Arrow array per group-by column by decoding each packed `i64` key
/// through [`decode_key`]. When `null_sentinel` is `Some(sentinel)`, any group
/// whose encoded key equals `sentinel` emits SQL `NULL` across its key cells.
pub(crate) fn build_key_arrays_from_keys<I>(
    keys: I,
    components: &[KeyComponent],
    null_sentinel: Option<i64>,
) -> BoltResult<Vec<ArrayRef>>
where
    I: ExactSizeIterator<Item = i64>,
{
    let m = components.len();
    let n = keys.len();

    enum ColBuf {
        I32(Vec<i32>),
        I64(Vec<i64>),
        F32(Vec<f32>),
        F64(Vec<f64>),
        Bool(Vec<bool>),
        Date32(Vec<i32>),
        Timestamp {
            vals: Vec<i64>,
            unit: TimeUnit,
            tz: Option<&'static str>,
        },
    }

    let mut buffers: Vec<ColBuf> = Vec::with_capacity(m);
    for comp in components {
        match comp.original_dtype {
            DataType::Int32 => buffers.push(ColBuf::I32(Vec::with_capacity(n))),
            DataType::Int64 => buffers.push(ColBuf::I64(Vec::with_capacity(n))),
            DataType::Float32 => buffers.push(ColBuf::F32(Vec::with_capacity(n))),
            DataType::Float64 => buffers.push(ColBuf::F64(Vec::with_capacity(n))),
            DataType::Bool => buffers.push(ColBuf::Bool(Vec::with_capacity(n))),
            DataType::Date32 => buffers.push(ColBuf::Date32(Vec::with_capacity(n))),
            DataType::Timestamp(unit, tz) => buffers.push(ColBuf::Timestamp {
                vals: Vec::with_capacity(n),
                unit,
                tz,
            }),
            DataType::Utf8 | DataType::Decimal128(_, _) | DataType::Extended(_) => {
                return Err(BoltError::Type(format!(
                    "GROUP BY key dtype {:?} not supported on output",
                    comp.original_dtype
                )))
            }
        }
    }

    #[inline]
    fn push_decoded(buf: &mut ColBuf, u: u64, bit_offset: u32) {
        match buf {
            ColBuf::I32(v) => v.push(((u >> bit_offset) & 0xFFFF_FFFFu64) as u32 as i32),
            ColBuf::I64(v) => v.push(u as i64),
            ColBuf::F32(v) => v.push(f32::from_bits(((u >> bit_offset) & 0xFFFF_FFFFu64) as u32)),
            ColBuf::F64(v) => v.push(f64::from_bits(u)),
            ColBuf::Bool(v) => v.push(((u >> bit_offset) & 0xFFFF_FFFFu64) != 0),
            ColBuf::Date32(v) => v.push(((u >> bit_offset) & 0xFFFF_FFFFu64) as u32 as i32),
            ColBuf::Timestamp { vals, .. } => vals.push(u as i64),
        }
    }

    let mut row_valid: Vec<bool> = Vec::new();
    let mut any_null_group = false;

    if let Some(ns) = null_sentinel {
        row_valid.reserve(n);
        for k in keys {
            let is_null_group = k == ns;
            row_valid.push(!is_null_group);
            if is_null_group {
                any_null_group = true;
                for buf in buffers.iter_mut() {
                    match buf {
                        ColBuf::I32(v) => v.push(0),
                        ColBuf::I64(v) => v.push(0),
                        ColBuf::F32(v) => v.push(0.0),
                        ColBuf::F64(v) => v.push(0.0),
                        ColBuf::Bool(v) => v.push(false),
                        ColBuf::Date32(v) => v.push(0),
                        ColBuf::Timestamp { vals, .. } => vals.push(0),
                    }
                }
                continue;
            }
            let u = k as u64;
            for (buf, comp) in buffers.iter_mut().zip(components.iter()) {
                push_decoded(buf, u, comp.bit_offset);
            }
        }
    } else if m == 1 {
        let off0 = components[0].bit_offset;
        let b0 = &mut buffers[0];
        for k in keys {
            push_decoded(b0, k as u64, off0);
        }
    } else if m == 2 {
        let off0 = components[0].bit_offset;
        let off1 = components[1].bit_offset;
        let (left, right) = buffers.split_at_mut(1);
        let b0 = &mut left[0];
        let b1 = &mut right[0];
        for k in keys {
            let u = k as u64;
            push_decoded(b0, u, off0);
            push_decoded(b1, u, off1);
        }
    } else {
        for k in keys {
            let u = k as u64;
            for (buf, comp) in buffers.iter_mut().zip(components.iter()) {
                push_decoded(buf, u, comp.bit_offset);
            }
        }
    }

    let mut out: Vec<ArrayRef> = Vec::with_capacity(m);
    for buf in buffers {
        let arr: ArrayRef = if any_null_group {
            match buf {
                ColBuf::I32(v) => Arc::new(Int32Array::from(
                    v.into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect::<Vec<_>>(),
                )),
                ColBuf::I64(v) => Arc::new(Int64Array::from(
                    v.into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect::<Vec<_>>(),
                )),
                ColBuf::F32(v) => Arc::new(Float32Array::from(
                    v.into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect::<Vec<_>>(),
                )),
                ColBuf::F64(v) => Arc::new(Float64Array::from(
                    v.into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect::<Vec<_>>(),
                )),
                ColBuf::Bool(v) => Arc::new(BooleanArray::from(
                    v.into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect::<Vec<_>>(),
                )),
                ColBuf::Date32(v) => Arc::new(Date32Array::from(
                    v.into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect::<Vec<_>>(),
                )),
                ColBuf::Timestamp { vals, unit, tz } => {
                    let tz_arc: Option<Arc<str>> = tz.map(Arc::from);
                    let opts: Vec<Option<i64>> = vals
                        .into_iter()
                        .zip(row_valid.iter())
                        .map(|(x, &ok)| ok.then_some(x))
                        .collect();
                    match unit {
                        TimeUnit::Second => {
                            Arc::new(TimestampSecondArray::from(opts).with_timezone_opt(tz_arc))
                        }
                        TimeUnit::Millisecond => Arc::new(
                            TimestampMillisecondArray::from(opts).with_timezone_opt(tz_arc),
                        ),
                        TimeUnit::Microsecond => Arc::new(
                            TimestampMicrosecondArray::from(opts).with_timezone_opt(tz_arc),
                        ),
                        TimeUnit::Nanosecond => {
                            Arc::new(TimestampNanosecondArray::from(opts).with_timezone_opt(tz_arc))
                        }
                    }
                }
            }
        } else {
            match buf {
                ColBuf::I32(v) => Arc::new(Int32Array::from(v)),
                ColBuf::I64(v) => Arc::new(Int64Array::from(v)),
                ColBuf::F32(v) => Arc::new(Float32Array::from(v)),
                ColBuf::F64(v) => Arc::new(Float64Array::from(v)),
                ColBuf::Bool(v) => Arc::new(BooleanArray::from(v)),
                ColBuf::Date32(v) => Arc::new(Date32Array::from(v)),
                ColBuf::Timestamp { vals, unit, tz } => timestamp_array_from_i64(vals, unit, tz),
            }
        };
        out.push(arr);
    }
    Ok(out)
}

/// Typed batch of per-group scalar values prior to casting into Arrow.
pub(crate) enum Scalars {
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

/// Cast a [`Scalars`] batch into an Arrow array of `out_dtype`.
pub(crate) fn pack_array(out_dtype: DataType, scalars: Scalars) -> BoltResult<ArrayRef> {
    match (scalars, out_dtype) {
        (Scalars::I32(v), DataType::Int32) => Ok(Arc::new(Int32Array::from(v))),
        (Scalars::I64(v), DataType::Int64) => Ok(Arc::new(Int64Array::from(v))),
        (Scalars::F32(v), DataType::Float32) => Ok(Arc::new(Float32Array::from(v))),
        (Scalars::F64(v), DataType::Float64) => Ok(Arc::new(Float64Array::from(v))),
        (Scalars::I32(v), DataType::Int64) => Ok(Arc::new(Int64Array::from(
            v.into_iter().map(|x| x as i64).collect::<Vec<_>>(),
        ))),
        (Scalars::I32(v), DataType::Float32) => Ok(Arc::new(Float32Array::from(
            v.into_iter().map(|x| x as f32).collect::<Vec<_>>(),
        ))),
        (Scalars::I32(v), DataType::Float64) => Ok(Arc::new(Float64Array::from(
            v.into_iter().map(|x| x as f64).collect::<Vec<_>>(),
        ))),
        (Scalars::I64(v), DataType::Float64) => Ok(Arc::new(Float64Array::from(
            v.into_iter().map(|x| x as f64).collect::<Vec<_>>(),
        ))),
        (Scalars::F32(v), DataType::Float64) => Ok(Arc::new(Float64Array::from(
            v.into_iter().map(|x| x as f64).collect::<Vec<_>>(),
        ))),
        (Scalars::F64(v), DataType::Float32) => Ok(Arc::new(Float32Array::from(
            v.into_iter().map(|x| x as f32).collect::<Vec<_>>(),
        ))),
        (Scalars::I32(v), DataType::Date32) => Ok(Arc::new(Date32Array::from(v))),
        (Scalars::I64(v), DataType::Timestamp(unit, tz)) => {
            Ok(timestamp_array_from_i64(v, unit, tz))
        }
        (_, dt) => Err(BoltError::Type(format!(
            "GROUP BY: cannot pack scalars into output dtype {:?}",
            dt
        ))),
    }
}

/// Build the concrete Arrow `Timestamp*Array` for a per-group `i64` tick buffer.
pub(crate) fn timestamp_array_from_scalar_i64(
    buf: arrow_buffer::ScalarBuffer<i64>,
    unit: TimeUnit,
    tz: Option<&'static str>,
) -> ArrayRef {
    let tz_owned: Option<Arc<str>> = tz.map(Arc::from);
    match unit {
        TimeUnit::Second => {
            Arc::new(TimestampSecondArray::new(buf, None).with_timezone_opt(tz_owned))
        }
        TimeUnit::Millisecond => {
            Arc::new(TimestampMillisecondArray::new(buf, None).with_timezone_opt(tz_owned))
        }
        TimeUnit::Microsecond => {
            Arc::new(TimestampMicrosecondArray::new(buf, None).with_timezone_opt(tz_owned))
        }
        TimeUnit::Nanosecond => {
            Arc::new(TimestampNanosecondArray::new(buf, None).with_timezone_opt(tz_owned))
        }
    }
}

/// Build the concrete Arrow `Timestamp*Array` for a per-group `i64` tick `Vec`.
pub(crate) fn timestamp_array_from_i64(
    host: Vec<i64>,
    unit: TimeUnit,
    tz: Option<&'static str>,
) -> ArrayRef {
    timestamp_array_from_scalar_i64(host.into(), unit, tz)
}

/// Tag for finalising a per-group [`crate::exec::welford::WelfordState`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum WelfordOutKind {
    VarPop,
    VarSamp,
    StddevPop,
    StddevSamp,
}

/// Finalise an ordered sequence of per-group `WelfordState`s into a nullable
/// `Float64Array`.
pub(crate) fn finalize_welford_states<'a, I>(
    states: I,
    n_groups: usize,
    kind: WelfordOutKind,
    out_field: &Field,
) -> BoltResult<ArrayRef>
where
    I: IntoIterator<Item = BoltResult<&'a crate::exec::welford::WelfordState>>,
{
    if out_field.dtype != DataType::Float64 {
        return Err(BoltError::Type(format!(
            "GROUP BY VAR/STDDEV output dtype must be Float64, got {:?}",
            out_field.dtype
        )));
    }
    let mut out: Vec<Option<f64>> = Vec::with_capacity(n_groups);
    for st_res in states {
        let st = st_res?;
        let v = match kind {
            WelfordOutKind::VarPop => st.var_pop(),
            WelfordOutKind::VarSamp => st.var_samp(),
            WelfordOutKind::StddevPop => st.stddev_pop(),
            WelfordOutKind::StddevSamp => st.stddev_samp(),
        };
        out.push(v);
    }
    Ok(Arc::new(Float64Array::from(out)))
}

/// Integer accumulator identity for `i32`.
pub(crate) fn identity_i32(op: ReduceOp) -> i32 {
    match op {
        ReduceOp::Sum | ReduceOp::Count => 0,
        ReduceOp::Min => i32::MAX,
        ReduceOp::Max => i32::MIN,
    }
}

/// Integer accumulator identity for `i64`.
pub(crate) fn identity_i64(op: ReduceOp) -> i64 {
    match op {
        ReduceOp::Sum | ReduceOp::Count => 0,
        ReduceOp::Min => i64::MAX,
        ReduceOp::Max => i64::MIN,
    }
}

/// Widen a `Float32` value slice to `f64` for double-precision `SUM` accumulation.
pub(crate) fn widen_f32(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

// ---------------------------------------------------------------------------
// Tests for the consolidated key-packing helpers.
//
// dedup (groupby_common): centralised here from the formerly-duplicated test
// modules in `groupby.rs` and `groupby_valid.rs`. Coverage is the UNION of
// both sites (no coverage was dropped): single/two-column Int32, Float32,
// Int64, the >64-bit reject paths, the V-17 round-trip pins, the NULL-mask
// surfacing tests, and the `and_masks` combinator table. The executors keep
// their own `#[cfg(test)]` modules for the helpers that stayed local.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, RecordBatch};
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};

    use crate::plan::logical_plan::Schema;
    use crate::plan::physical_plan::AggregateSpec;

    /// Build a minimal `AggregateSpec` for the pack_keys tests. We only need
    /// `inputs` + `group_by`; the `aggregates` and `output_schema` aren't
    /// touched by `pack_keys`.
    fn spec(inputs: Vec<(&str, DataType)>, group_by: Vec<usize>) -> AggregateSpec {
        AggregateSpec {
            inputs: inputs
                .into_iter()
                .map(|(n, d)| ColumnIO {
                    name: n.to_string(),
                    dtype: d,
                })
                .collect(),
            group_by,
            aggregates: vec![],
            output_schema: Schema::new(vec![]),
            input_has_validity: Vec::new(),
        }
    }

    /// Build a single-column RecordBatch from a typed Arrow array. The field
    /// is marked nullable so callers can pass arrays with NULL validity
    /// bitmaps.
    fn one_col_batch(name: &str, arr: ArrayRef) -> RecordBatch {
        let dt = arr.data_type().clone();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(name, dt, true)]));
        RecordBatch::try_new(schema, vec![arr]).expect("one-col batch")
    }

    fn two_col_batch(n1: &str, a1: ArrayRef, n2: &str, a2: ArrayRef) -> RecordBatch {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(n1, a1.data_type().clone(), true),
            ArrowField::new(n2, a2.data_type().clone(), true),
        ]));
        RecordBatch::try_new(schema, vec![a1, a2]).expect("two-col batch")
    }

    /// 1. Single Int32 key column packs to i64 via sign-extension.
    #[test]
    fn pack_keys_single_int32() {
        let agg = spec(vec![("k", DataType::Int32)], vec![0]);
        let batch = one_col_batch(
            "k",
            Arc::new(Int32Array::from(vec![7i32, -3, 0, i32::MIN, i32::MAX])) as ArrayRef,
        );
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        assert_eq!(packed.components.len(), 1);
        assert_eq!(packed.components[0].original_dtype, DataType::Int32);
        assert_eq!(packed.components[0].bit_offset, 0);

        // Sign-extension: -3 as u32 = 0xFFFF_FFFD; that zero-extended into
        // u64 is 0x0000_0000_FFFF_FFFD, which `as i64` is 4294967293.
        let expected: Vec<i64> = vec![
            7i64,
            ((-3i32) as u32 as u64) as i64,
            0i64,
            (i32::MIN as u32 as u64) as i64,
            (i32::MAX as u32 as u64) as i64,
        ];
        assert_eq!(packed.keys_i64, expected);

        // Round-trip via decode_key for the -3 entry.
        let dec = decode_key(packed.keys_i64[1], &packed.components);
        assert_eq!(dec, vec![KeyValue::I32(-3)]);

        // i32::MIN round-trip.
        let dec_min = decode_key(packed.keys_i64[3], &packed.components);
        assert_eq!(dec_min, vec![KeyValue::I32(i32::MIN)]);
    }

    /// 2. (Int32, Int32) packs to `((a as u64) << 32) | (b as u32 as u64)`,
    ///    then `as i64`. Verified on the worked example a=7, b=-3. Pins the
    ///    `KeyComponent::name` field too (only the classic `groupby.rs` copy
    ///    carried it; now it's the canonical superset).
    #[test]
    fn pack_keys_two_int32() {
        let agg = spec(
            vec![("a", DataType::Int32), ("b", DataType::Int32)],
            vec![0, 1],
        );
        let batch = two_col_batch(
            "a",
            Arc::new(Int32Array::from(vec![7i32, 1, -1])) as ArrayRef,
            "b",
            Arc::new(Int32Array::from(vec![-3i32, 2, -1])) as ArrayRef,
        );
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        assert_eq!(packed.components.len(), 2);
        // First group-by column lives in the high 32 bits.
        assert_eq!(packed.components[0].name, "a");
        assert_eq!(packed.components[0].bit_offset, 32);
        assert_eq!(packed.components[1].name, "b");
        assert_eq!(packed.components[1].bit_offset, 0);

        // a=7, b=-3 → ((7u64 << 32) | (0xFFFF_FFFDu32 as u64)) as i64
        //          → 0x0000_0007_FFFF_FFFD as i64
        let expected_0 = ((7u64 << 32) | (-3i32 as u32 as u64)) as i64;
        assert_eq!(packed.keys_i64[0], expected_0);

        // Decode round-trip.
        let dec = decode_key(packed.keys_i64[0], &packed.components);
        assert_eq!(dec, vec![KeyValue::I32(7), KeyValue::I32(-3)]);

        // a=-1, b=-1 should NOT collide with a=7, b=-3 (the whole point of
        // a lossless pack).
        assert_ne!(packed.keys_i64[0], packed.keys_i64[2]);
        let dec_neg = decode_key(packed.keys_i64[2], &packed.components);
        assert_eq!(dec_neg, vec![KeyValue::I32(-1), KeyValue::I32(-1)]);
    }

    /// 3. Single Float32 key packs to `canonicalise_f32(f).to_bits() as i64`
    ///    and round-trips via `decode_key` back to the canonicalised f32 bit
    ///    pattern. Review C12: `-0.0` packs to the same key as `+0.0`.
    #[test]
    fn pack_keys_float32() {
        let agg = spec(vec![("f", DataType::Float32)], vec![0]);
        let vals = vec![1.5f32, -2.25, 0.0, -0.0, f32::INFINITY];
        let batch = one_col_batch("f", Arc::new(Float32Array::from(vals.clone())) as ArrayRef);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        assert_eq!(packed.components.len(), 1);
        assert_eq!(packed.components[0].original_dtype, DataType::Float32);
        assert_eq!(packed.components[0].bit_offset, 0);

        for (i, v) in vals.iter().enumerate() {
            // The packed key must equal the CANONICALISED bit pattern,
            // not the raw `v.to_bits()` — -0.0 collapses to +0.0.
            let canon = if *v == 0.0f32 { 0.0f32 } else { *v };
            let expected = (canon.to_bits() as u64) as i64;
            assert_eq!(packed.keys_i64[i], expected, "row {i}");
            let dec = decode_key(packed.keys_i64[i], &packed.components);
            assert_eq!(dec.len(), 1);
            match dec[0] {
                KeyValue::F32(f) => assert_eq!(f.to_bits(), canon.to_bits()),
                other => panic!("expected F32, got {:?}", other),
            }
        }

        // Review C12: -0.0 and +0.0 are canonicalised to the same key so
        // they group together (matches SQL/IEEE and DuckDB). The test
        // pins this convention.
        assert_eq!(packed.keys_i64[2], packed.keys_i64[3]);
    }

    /// F3: every NaN bit pattern (distinct payloads, both signs, quiet and
    /// signalling) is folded by `canonicalise_f32`/`f64` to a single canonical
    /// quiet NaN, so all NaN GROUP BY keys pack to the SAME `keys_i64` value
    /// and therefore collapse into one group — matching DuckDB. A finite value
    /// must remain a distinct key. This pins the GROUP-BY half of the F3
    /// decision (the DISTINCT half is pinned in `distinct.rs`).
    #[test]
    fn pack_keys_nan_collapse_f32() {
        let agg = spec(vec![("f", DataType::Float32)], vec![0]);
        let payload_nan = f32::from_bits(0x7fc0_0001); // quiet NaN, payload 1
        let signalling_nan = f32::from_bits(0x7f80_0001); // signalling NaN
        let neg_nan = f32::from_bits(0xffc0_0000); // negative NaN
        let plain_nan = f32::NAN;
        let finite = 1.5f32;
        let vals = vec![payload_nan, signalling_nan, neg_nan, plain_nan, finite];
        let batch = one_col_batch("f", Arc::new(Float32Array::from(vals)) as ArrayRef);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        // All four NaN rows pack to one key.
        let nan_key = packed.keys_i64[0];
        assert_eq!(packed.keys_i64[1], nan_key, "signalling NaN must collapse");
        assert_eq!(packed.keys_i64[2], nan_key, "negative NaN must collapse");
        assert_eq!(packed.keys_i64[3], nan_key, "plain NaN must collapse");
        // The canonical key is exactly `f32::NAN.to_bits()`.
        assert_eq!(nan_key, (f32::NAN.to_bits() as u64) as i64);
        // A finite value is a distinct group.
        assert_ne!(
            packed.keys_i64[4], nan_key,
            "finite value must NOT join NaN group"
        );
    }

    /// F3 (f64 lane): same NaN-collapse contract as `pack_keys_nan_collapse_f32`.
    #[test]
    fn pack_keys_nan_collapse_f64() {
        let agg = spec(vec![("f", DataType::Float64)], vec![0]);
        let payload_nan = f64::from_bits(0x7ff8_0000_0000_0001);
        let signalling_nan = f64::from_bits(0x7ff0_0000_0000_0001);
        let neg_nan = f64::from_bits(0xfff8_0000_0000_0000);
        let plain_nan = f64::NAN;
        let finite = -2.25f64;
        let vals = vec![payload_nan, signalling_nan, neg_nan, plain_nan, finite];
        let batch = one_col_batch("f", Arc::new(Float64Array::from(vals)) as ArrayRef);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        let nan_key = packed.keys_i64[0];
        assert_eq!(packed.keys_i64[1], nan_key, "signalling NaN must collapse");
        assert_eq!(packed.keys_i64[2], nan_key, "negative NaN must collapse");
        assert_eq!(packed.keys_i64[3], nan_key, "plain NaN must collapse");
        assert_eq!(nan_key, f64::NAN.to_bits() as i64);
        assert_ne!(
            packed.keys_i64[4], nan_key,
            "finite value must NOT join NaN group"
        );
    }

    /// 4. Three columns exceeds the v1 lossless packing budget.
    #[test]
    fn pack_keys_unsupported() {
        let agg = spec(
            vec![
                ("a", DataType::Int32),
                ("b", DataType::Int32),
                ("c", DataType::Int32),
            ],
            vec![0, 1, 2],
        );
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("a", ArrowDataType::Int32, false),
                ArrowField::new("b", ArrowDataType::Int32, false),
                ArrowField::new("c", ArrowDataType::Int32, false),
            ])),
            vec![
                Arc::new(Int32Array::from(vec![1])) as ArrayRef,
                Arc::new(Int32Array::from(vec![2])) as ArrayRef,
                Arc::new(Int32Array::from(vec![3])) as ArrayRef,
            ],
        )
        .expect("batch");

        let err = pack_keys(&agg, &batch).expect_err("should error");
        let msg = format!("{err}");
        assert!(
            msg.contains("> 64 bits") || msg.contains("not yet supported"),
            "unexpected error message: {msg}"
        );
    }

    /// 5. (Int64, Int64) is 128 bits of key material and is rejected for v1.
    #[test]
    fn pack_keys_int64_pair() {
        let agg = spec(
            vec![("a", DataType::Int64), ("b", DataType::Int64)],
            vec![0, 1],
        );
        let batch = two_col_batch(
            "a",
            Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
            "b",
            Arc::new(Int64Array::from(vec![2i64])) as ArrayRef,
        );
        let err = pack_keys(&agg, &batch).expect_err("should error");
        let msg = format!("{err}");
        assert!(
            msg.contains("> 64 bits") || msg.contains("not yet supported"),
            "unexpected error message: {msg}"
        );
    }

    // -----------------------------------------------------------------
    // NULL-handling tests (H1 fix).
    //
    // The pre-fix `pack_keys` read `.values()` straight off the Arrow
    // array, picking up garbage bytes at NULL positions and forming a
    // fake group. The post-fix `pack_keys` surfaces a `key_valid` mask
    // and the executor drops NULL-key rows before they reach the GPU.
    // -----------------------------------------------------------------

    /// pack_keys surfaces a `key_valid = None` when the key column has no nulls.
    #[test]
    fn pack_keys_no_nulls_omits_mask() {
        let agg = spec(vec![("k", DataType::Int32)], vec![0]);
        let batch = one_col_batch(
            "k",
            Arc::new(Int32Array::from(vec![1i32, 2, 3])) as ArrayRef,
        );
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        assert!(
            packed.key_valid.is_none(),
            "expected None mask for null-free input"
        );
    }

    /// pack_keys surfaces a `key_valid` mask reflecting per-row nullness
    /// when the key column has NULLs. Downstream the executor drops those
    /// rows; here we just pin the mask shape.
    #[test]
    fn pack_keys_int32_with_nulls_surfaces_mask() {
        let agg = spec(vec![("k", DataType::Int32)], vec![0]);
        let arr: ArrayRef = Arc::new(Int32Array::from(vec![
            Some(1i32),
            None,
            Some(3),
            None,
            Some(5),
        ]));
        let batch = one_col_batch("k", arr);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        let mask = packed.key_valid.expect("expected mask");
        assert_eq!(mask, vec![true, false, true, false, true]);
    }

    /// Two-column GROUP BY merges per-column null masks via logical AND.
    #[test]
    fn pack_keys_two_col_null_mask_is_and() {
        let agg = spec(
            vec![("a", DataType::Int32), ("b", DataType::Int32)],
            vec![0, 1],
        );
        let a: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), Some(2), None, Some(4)]));
        let b: ArrayRef = Arc::new(Int32Array::from(vec![Some(10), None, Some(30), Some(40)]));
        let batch = two_col_batch("a", a, "b", b);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        let mask = packed.key_valid.expect("expected mask");
        assert_eq!(mask, vec![true, false, false, true]);
    }

    /// V-17: two 32-bit keys pack into a single i64 (low at offset 0, high at
    /// offset 32) and `decode_key` recovers the originals byte-for-byte. This
    /// pins the packing semantics for the supported shifts (0 and 32) so the
    /// `wrapping_shl` hardening can never silently change the encoding.
    #[test]
    fn pack_keys_two_i32_round_trips() {
        let agg = spec(
            vec![("hi", DataType::Int32), ("lo", DataType::Int32)],
            vec![0, 1],
        );
        // `pack_keys` treats the first group-by column as the high half
        // (offset 32) and the second as the low half (offset 0).
        let hi: ArrayRef = Arc::new(Int32Array::from(vec![7i32, -3, 0]));
        let lo: ArrayRef = Arc::new(Int32Array::from(vec![11i32, 42, -1]));
        let batch = two_col_batch("hi", hi, "lo", lo);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        assert!(packed.key_valid.is_none(), "null-free input");
        let expected = [(7i32, 11i32), (-3, 42), (0, -1)];
        for (row, &(eh, el)) in expected.iter().enumerate() {
            let decoded = decode_key(packed.keys_i64[row], &packed.components);
            assert_eq!(decoded.len(), 2, "two components expected");
            assert_eq!(decoded[0], KeyValue::I32(eh), "high half round-trip");
            assert_eq!(decoded[1], KeyValue::I32(el), "low half round-trip");
        }
    }

    /// V-17: a single 64-bit key uses shift 0 (no overshift) and round-trips.
    #[test]
    fn pack_keys_single_i64_round_trips() {
        let agg = spec(vec![("k", DataType::Int64)], vec![0]);
        let arr: ArrayRef = Arc::new(Int64Array::from(vec![0i64, -1, i64::MAX, i64::MIN]));
        let batch = one_col_batch("k", arr);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        for (row, &v) in [0i64, -1, i64::MAX, i64::MIN].iter().enumerate() {
            let decoded = decode_key(packed.keys_i64[row], &packed.components);
            assert_eq!(decoded, vec![KeyValue::I64(v)], "i64 round-trip");
        }
    }

    /// `and_masks` honours `None` as all-true.
    #[test]
    fn and_masks_combinators() {
        assert_eq!(and_masks(None, None), None);
        assert_eq!(
            and_masks(Some(vec![true, false]), None),
            Some(vec![true, false])
        );
        assert_eq!(
            and_masks(None, Some(vec![false, true])),
            Some(vec![false, true])
        );
        assert_eq!(
            and_masks(Some(vec![true, true, false]), Some(vec![true, false, true])),
            Some(vec![true, false, false])
        );
    }

    /// Sentinel-collision row coverage (from `groupby_valid.rs`): a Float64
    /// `-0.0` canonicalises to `+0.0` (bit pattern 0, not i64::MIN). With a
    /// NULL row in the same batch, the mask MUST flag the NULL row and the
    /// `-0.0` rows must survive the post-mask filter.
    #[test]
    fn pack_keys_float64_neg_zero_with_null_surfaces_mask() {
        let agg = spec(vec![("k", DataType::Float64)], vec![0]);
        let arr: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(-0.0f64),
            None,
            Some(1.5),
            Some(-0.0f64),
        ]));
        let batch = one_col_batch("k", arr);
        let packed = pack_keys(&agg, &batch).expect("pack ok");
        let mask = packed.key_valid.expect("expected mask");
        assert_eq!(mask, vec![true, false, true, true]);

        // Apply the mask just like `execute_groupby_valid` does: the two
        // -0.0 rows survive (canonicalised to +0.0), the NULL row is
        // dropped, the 1.5 row survives.
        let filtered: Vec<i64> = packed
            .keys_i64
            .iter()
            .zip(mask.iter())
            .filter_map(|(k, &keep)| if keep { Some(*k) } else { None })
            .collect();
        assert_eq!(filtered.len(), 3);
        // -0.0 is canonicalised to +0.0 (see distinct::canonicalise_f64) so
        // its bit pattern is 0, not i64::MIN. Same equivalence rule applies
        // here so GROUP BY, DISTINCT, and JOIN agree on float identity.
        assert_eq!(filtered[0], 0);
        assert_eq!(filtered[2], 0);
        assert_eq!(filtered[1], 1.5f64.to_bits() as i64);
    }

    /// `next_pow2` rounds up to the next power of two and saturates at 1 for
    /// small inputs.
    #[test]
    fn next_pow2_basic() {
        assert_eq!(next_pow2(0), 1);
        assert_eq!(next_pow2(1), 1);
        assert_eq!(next_pow2(2), 2);
        assert_eq!(next_pow2(3), 4);
        assert_eq!(next_pow2(17), 32);
    }

    /// `unique_count` counts distinct values.
    #[test]
    fn unique_count_basic() {
        assert_eq!(unique_count(&[]), 0);
        assert_eq!(unique_count(&[1, 1, 1]), 1);
        assert_eq!(unique_count(&[1, 2, 3, 2, 1]), 3);
    }

    #[test]
    fn pack_keys_bool_date32_timestamp_and_decimal128_routing() {
        let two = spec(
            vec![("flag", DataType::Bool), ("day", DataType::Date32)],
            vec![0, 1],
        );
        let b_batch = two_col_batch(
            "flag",
            Arc::new(BooleanArray::from(vec![true, false, true])) as ArrayRef,
            "day",
            Arc::new(Date32Array::from(vec![19_700, -5, 0])) as ArrayRef,
        );
        let packed = pack_keys(&two, &b_batch).expect("pack (Bool, Date32)");
        assert_eq!(
            decode_key(packed.keys_i64[0], &packed.components),
            vec![KeyValue::Bool(true), KeyValue::Date32(19_700)]
        );
        assert_eq!(
            decode_key(packed.keys_i64[1], &packed.components),
            vec![KeyValue::Bool(false), KeyValue::Date32(-5)]
        );

        let ts_spec = spec(
            vec![(
                "ts",
                DataType::Timestamp(TimeUnit::Microsecond, Some("UTC")),
            )],
            vec![0],
        );
        let ts_batch = one_col_batch(
            "ts",
            Arc::new(
                TimestampMicrosecondArray::from(vec![1_700_000_000_000_000i64, -42])
                    .with_timezone("UTC"),
            ) as ArrayRef,
        );
        let ts_packed = pack_keys(&ts_spec, &ts_batch).expect("pack Timestamp");
        assert_eq!(
            decode_key(ts_packed.keys_i64[1], &ts_packed.components),
            vec![KeyValue::Timestamp(-42)]
        );

        // Decimal128 exceeds 64 bits so `pack_keys` signals `> 64 bits` for wide-key routing.
        let dec_spec = spec(vec![("d", DataType::Decimal128(10, 2))], vec![0]);
        let dec_batch = one_col_batch(
            "d",
            Arc::new(
                arrow_array::Decimal128Array::from(vec![100i128])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ) as ArrayRef,
        );
        let err = pack_keys(&dec_spec, &dec_batch).expect_err("Decimal128 routes to wide");
        assert!(format!("{err}").contains("> 64 bits"));
    }
}
