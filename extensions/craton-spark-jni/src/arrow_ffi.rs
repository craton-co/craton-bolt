// SPDX-License-Identifier: Apache-2.0

//! Zero-copy Apache Arrow C Data Interface (`FFI_ArrowArray` / `FFI_ArrowSchema`)
//! import and export between JVM off-heap memory and `arrow::record_batch::RecordBatch`.

use std::ffi::c_char;
use std::mem::{align_of, size_of};
use std::ptr;

use arrow::ffi::{from_ffi, to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::{Array, RecordBatch, StructArray};
use arrow_schema::DataType;
use arrow_select::concat::concat_batches;

use crate::error::{SparkJniError, SparkJniResult};

/// Validate that an opaque `jlong` raw address is non-null and aligned for `T`.
#[inline]
fn validate_ffi_ptr<T>(raw_ptr: i64, role: &str) -> SparkJniResult<*mut T> {
    if raw_ptr == 0 {
        return Err(SparkJniError::Validation(format!(
            "{role} pointer must be non-null (got 0)"
        )));
    }
    let addr = usize::try_from(raw_ptr as u64).map_err(|_| {
        SparkJniError::Validation(format!(
            "{role} pointer 0x{raw_ptr:x} does not fit in target pointer width"
        ))
    })?;
    let align = align_of::<T>();
    if addr % align != 0 {
        return Err(SparkJniError::Validation(format!(
            "{role} pointer 0x{addr:x} is not {align}-byte aligned"
        )));
    }
    Ok(addr as *mut T)
}

/// Check the first ABI word (`format`) of an `FFI_ArrowSchema` before passing it
/// into `arrow_schema::DataType::try_from`, which asserts `!format.is_null()`.
#[inline]
fn schema_has_null_format(schema: &FFI_ArrowSchema) -> bool {
    const _: () = assert!(size_of::<FFI_ArrowSchema>() >= size_of::<*const c_char>());
    // SAFETY: `FFI_ArrowSchema` is `#[repr(C)]` per the Arrow C Data Interface ABI,
    // with `format: *const c_char` as its first field.
    let format_ptr = unsafe { *(schema as *const FFI_ArrowSchema as *const *const c_char) };
    format_ptr.is_null()
}

/// Import a [`RecordBatch`] from caller-owned Arrow C Data Interface pointers
/// without copying column buffers.
///
/// # Ownership
/// Consumes and takes ownership of the exported C structs via
/// [`FFI_ArrowArray::from_raw`] and [`FFI_ArrowSchema::from_raw`], overwriting both
/// caller structs with empty (`release = NULL`) sentinels per the Arrow C Data
/// Interface specification. The Rust `RecordBatch` (and any cloned `Buffer`s)
/// invokes the producer's `release` callback on drop; caller cleanup of the
/// container structs becomes a safe no-op.
///
/// # Safety
/// `array_ptr` and `schema_ptr` must be valid, non-null, properly aligned
/// pointers to initialized `FFI_ArrowArray` and `FFI_ArrowSchema` structs whose
/// buffers remain valid until the producer's `release` callback is invoked.
pub unsafe fn import_record_batch_from_raw(
    array_ptr: i64,
    schema_ptr: i64,
) -> SparkJniResult<RecordBatch> {
    let array_raw = validate_ffi_ptr::<FFI_ArrowArray>(array_ptr, "in_array")?;
    let schema_raw = validate_ffi_ptr::<FFI_ArrowSchema>(schema_ptr, "in_schema")?;
    if std::ptr::eq(array_raw.cast::<()>(), schema_raw.cast::<()>()) {
        return Err(SparkJniError::Validation(
            "in_array and in_schema pointers must refer to distinct structs".to_owned(),
        ));
    }

    let ffi_array = unsafe { FFI_ArrowArray::from_raw(array_raw) };
    let ffi_schema = unsafe { FFI_ArrowSchema::from_raw(schema_raw) };

    if ffi_array.is_released() {
        return Err(SparkJniError::Validation(
            "Arrow FFI input array is uninitialized or already released".to_owned(),
        ));
    }
    if schema_has_null_format(&ffi_schema) {
        return Err(SparkJniError::Validation(
            "Arrow FFI input schema is uninitialized or already released".to_owned(),
        ));
    }

    let array_data = unsafe { from_ffi(ffi_array, &ffi_schema)? };
    if !matches!(array_data.data_type(), DataType::Struct(_)) {
        return Err(SparkJniError::Validation(format!(
            "Arrow FFI import expected Struct layout for RecordBatch, got {:?}",
            array_data.data_type()
        )));
    }
    if array_data.null_count() > 0 {
        return Err(SparkJniError::Validation(format!(
            "Arrow FFI import top-level Struct cannot contain nulls (null_count={})",
            array_data.null_count()
        )));
    }

    let struct_array = StructArray::from(array_data);
    Ok(RecordBatch::from(&struct_array))
}

/// Export a [`RecordBatch`] into caller-allocated Arrow C Data Interface structs
/// (`out_array_ptr`, `out_schema_ptr`) without copying column buffers.
///
/// # Ownership
/// Writes initialized `FFI_ArrowArray` and `FFI_ArrowSchema` values into the
/// destination addresses using `std::ptr::write` (assuming the destination holds
/// uninitialized or empty structs, as allocated by `org.apache.arrow.c.Data`).
/// The receiver becomes responsible for invoking both `release` callbacks.
///
/// # Safety
/// `out_array_ptr` and `out_schema_ptr` must be valid, non-null, aligned,
/// writable pointers to distinct `FFI_ArrowArray` and `FFI_ArrowSchema` slots
/// that do not currently own unreleased Arrow C Data Interface resources.
pub unsafe fn export_record_batch_to_raw(
    batch: &RecordBatch,
    out_array_ptr: i64,
    out_schema_ptr: i64,
) -> SparkJniResult<()> {
    let out_array_raw = validate_ffi_ptr::<FFI_ArrowArray>(out_array_ptr, "out_array")?;
    let out_schema_raw = validate_ffi_ptr::<FFI_ArrowSchema>(out_schema_ptr, "out_schema")?;
    if std::ptr::eq(out_array_raw.cast::<()>(), out_schema_raw.cast::<()>()) {
        return Err(SparkJniError::Validation(
            "out_array and out_schema pointers must refer to distinct structs".to_owned(),
        ));
    }

    let struct_array = StructArray::from(batch.clone());
    let array_data = struct_array.into_data();
    let (ffi_array, ffi_schema) = if batch.schema().metadata().is_empty() {
        to_ffi(&array_data)?
    } else {
        // `to_ffi` encodes `DataType::Struct` without top-level `Schema.metadata`;
        // use `TryFrom<&Schema>` when metadata is present.
        (
            FFI_ArrowArray::new(&array_data),
            FFI_ArrowSchema::try_from(batch.schema().as_ref())?,
        )
    };

    unsafe {
        ptr::write(out_array_raw, ffi_array);
        ptr::write(out_schema_raw, ffi_schema);
    }
    Ok(())
}

/// Coalesce one or more [`RecordBatch`] slices with a shared schema into a
/// single contiguous [`RecordBatch`].
pub fn coalesce_batches(batches: &[RecordBatch]) -> SparkJniResult<RecordBatch> {
    let first = batches.first().ok_or_else(|| {
        SparkJniError::Validation("cannot coalesce an empty list of RecordBatches".to_owned())
    })?;
    if batches.len() == 1 {
        return Ok(first.clone());
    }
    Ok(concat_batches(&first.schema(), batches)?)
}

/// Estimate total heap buffer bytes held by all columns in `batch`.
pub fn estimate_batch_bytes(batch: &RecordBatch) -> usize {
    batch.columns().iter().fold(0usize, |acc, col| {
        acc.saturating_add(col.get_array_memory_size())
    })
}
