// SPDX-License-Identifier: Apache-2.0

//! GPU-resident table storage: columns uploaded once and queried in place.

use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{
    Array, BooleanArray, Decimal128Array, DictionaryArray, Float32Array, Float64Array, Int32Array,
    Int64Array, RecordBatch, StringArray,
};

use crate::cuda::cuda_sys::CUdeviceptr;
use crate::cuda::dictionary::DictionaryColumn;
use crate::cuda::GpuVec;
use crate::error::{BoltError, BoltResult};
use crate::exec::gpu_upload::{
    upload_pinned_filled_async, upload_pinned_try_filled_async, upload_primitive_pinned_async,
    PinnedKeepalive,
};
use crate::exec::launch::CudaStream;
use crate::plan::DataType;

/// One column resident on the device.
pub struct GpuColumn {
    /// Source column name.
    pub name: String,
    /// Plan-level dtype.
    pub dtype: DataType,
    /// Owned device storage.
    pub data: GpuColumnData,
    /// Host-side revision counter at the time this column was uploaded.
    ///
    /// Compared against `Engine`'s `host_revisions[table].column_revisions[col]`
    /// in [`crate::exec::engine::Engine::ensure_gpu_table`]; a match means the
    /// upload is still fresh and the engine reuses this column in place,
    /// avoiding a redundant HtoD transfer. A mismatch triggers a re-upload
    /// (or a prefix-preserving extension for `register_batch` appends).
    ///
    /// Initialised by the engine — `GpuTable::from_record_batch` leaves it
    /// at `0` and the engine sets it to the matching host revision right
    /// after building. Callers outside the engine (direct
    /// `GpuTable::from_record_batch` users) can leave it untouched; the
    /// counter only matters when the column lives inside an engine-managed
    /// `gpu_tables` cache.
    pub host_revision: u64,
}

/// Heterogeneous owned device storage for a single column.
pub enum GpuColumnData {
    /// 32-bit signed integer column.
    I32 {
        /// Per-row i32 values on the device.
        values: GpuVec<i32>,
        /// Optional per-row validity, ONE u8 per row (0 = NULL, 1 = non-null),
        /// matching `BoolNullable` and what `emit_is_null_check` reads. `None`
        /// when the source had no nulls.
        validity: Option<GpuVec<u8>>,
    },
    /// Narrowed unsigned 8-bit (`width == 1`) or 16-bit (`width == 2`) `Int32` column.
    I32Narrow {
        values: GpuVec<u8>,
        width: u8,
        min_val: i32,
        max_val: i32,
        validity: Option<GpuVec<u8>>,
    },
    /// 64-bit signed integer column.
    I64 {
        /// Per-row i64 values on the device.
        values: GpuVec<i64>,
        /// Optional per-row validity, ONE u8 per row (0 = NULL, 1 = non-null),
        /// matching `BoolNullable` and what `emit_is_null_check` reads. `None`
        /// when the source had no nulls.
        validity: Option<GpuVec<u8>>,
    },
    /// 32-bit float column.
    F32 {
        /// Per-row f32 values on the device.
        values: GpuVec<f32>,
        /// Optional per-row validity, ONE u8 per row (0 = NULL, 1 = non-null),
        /// matching `BoolNullable` and what `emit_is_null_check` reads. `None`
        /// when the source had no nulls.
        validity: Option<GpuVec<u8>>,
    },
    /// 64-bit float column.
    F64 {
        /// Per-row f64 values on the device.
        values: GpuVec<f64>,
        /// Optional per-row validity, ONE u8 per row (0 = NULL, 1 = non-null),
        /// matching `BoolNullable` and what `emit_is_null_check` reads. `None`
        /// when the source had no nulls.
        validity: Option<GpuVec<u8>>,
    },
    /// Dictionary-encoded `Float64` column (`index_width == 1` for `u8`, `2` for `u16`).
    F64Dict {
        indices: GpuVec<u8>,
        index_width: u8,
        dict: GpuVec<f64>,
        host_dict: std::sync::Arc<[f64]>,
        validity: Option<GpuVec<u8>>,
    },
    /// Narrow fixed-point `Float64` column (`width == 1` for `u8`, `2` for `u16`),
    /// decoded as `(raw + min_scaled) / scale`.
    F64Fixed {
        values: GpuVec<u8>,
        width: u8,
        scale: i64,
        min_scaled: i64,
        max_scaled: i64,
        validity: Option<GpuVec<u8>>,
    },
    /// Boolean column, one byte per row.
    Bool(GpuVec<u8>),
    /// Nullable boolean column, values and validity mask buffers.
    BoolNullable {
        values: GpuVec<u8>,
        validity: GpuVec<u8>,
    },
    /// Utf8 column stored as i32 dictionary indices with a host-side dictionary.
    Utf8 {
        /// Per-row i32 indices on the device.
        indices: GpuVec<i32>,
        /// Host-side dictionary, `dictionary[i - 1]` decodes index `i` (slot 0 is NULL).
        dictionary: Vec<String>,
    },
    /// sub-task B: 128-bit fixed-point column. Stored as a single
    /// contiguous `GpuVec<u64>` of length `2 * n_rows`, interleaved
    /// little-endian `[lo0, hi0, lo1, hi1, ...]` so the PTX-side
    /// `Op::LoadColumn128` / `Op::Store128` (which read 16 bytes per row
    /// starting at base + tid*16) addresses each row's low / high halves
    /// at `[+0, +8]` from the row base.
    ///
    /// Storage layout note (deviation from the sub-task spec): the spec
    /// description called for two separate `GpuVec<u64>` buffers (`lo`
    /// + `hi`). That would imply TWO device base pointers per column,
    /// which the PTX emitter (committed in sub-task A) does NOT support:
    /// `Op::LoadColumn128` reads one base pointer per column and computes
    /// `[tid * 16]` / `[tid * 16 + 8]`. The interleaved single-buffer
    /// layout below is the only encoding that's compatible with the
    /// committed PTX ABI. The host upload / download paths still expose
    /// the i128 value as a logical `(lo, hi)` pair (see
    /// [`GpuColumn::upload`] for the unpack and
    /// [`crate::exec::engine`]'s download arm for the reassembly).
    ///
    /// Row `i`:
    /// * low 64 bits  = `values[2 * i + 0]`
    /// * high 64 bits = `values[2 * i + 1]`
    /// * `i128 value  = ((hi as i128) << 64) | (lo as u128 as i128)`
    ///   (the cast back is sign-preserving because the high half carries
    ///   the sign bits unchanged).
    Decimal128 {
        /// Interleaved 16-bytes-per-row buffer, length `2 * n_rows`.
        values: GpuVec<u64>,
        /// Plan-level precision (digits of significance, 1..=38).
        precision: u8,
        /// Plan-level scale (digits right of the decimal point).
        scale: i8,
        /// Optional Arrow-LE packed validity bitmap on the device, one byte
        /// per 8 rows (lsb-first), mirroring [`DictUtf8`](Self::DictUtf8)'s
        /// `valid_mask`. `None` when the upload source had no nulls. NULL
        /// rows are zeroed in `values` at upload time, so this mask is the
        /// source of truth for per-row validity — without it a NULL
        /// Decimal128 would silently read back as `0`.
        valid_mask: Option<GpuVec<u8>>,
    },
    /// **Stage 5** — native dict-encoded Utf8 column. Stage 4 worked around
    /// the lack of this variant by flattening every `DictionaryArray<i32, Utf8>`
    /// into a plain `StringArray` at registration time, which then went
    /// through the `Utf8` arm above. The cost was two materialisations: once
    /// to flatten and once to re-encode as the engine's own dictionary.
    ///
    /// `DictUtf8` keeps the **input** dictionary intact: we upload only the
    /// keys (already i32) and the dictionary stays host-side. Downstream
    /// consumers can either:
    ///   - read the device keys directly (sort, hash join, etc. that just
    ///     need lex-ordered integer comparison), or
    ///   - reattach `dict[key]` for materialisation (projection output).
    ///
    /// For compat with code that only knows the `Utf8` variant,
    /// [`GpuColumn::utf8_dictionary`] returns the dict for **both** variants
    /// — the `Utf8` `dictionary[i-1]` and `DictUtf8` `dict[i]` indexing
    /// conventions are different though (Utf8 reserves slot 0 for NULL).
    ///
    /// **Stage 6** — added `valid_mask`. NULL rows are represented by the
    /// Arrow-LE packed validity bitmap (one `u8` per 8 rows, lsb-first),
    /// matching the bitmap convention used by the PV validity path. The
    /// `keys.value(i)` for a row whose validity bit is 0 is meaningless
    /// (we zero them at upload time); callers MUST consult `valid_mask`
    /// before dereferencing `dict[keys[i]]` for nullable inputs.
    DictUtf8 {
        /// Per-row dictionary keys (the i32 indices into `dict`). NULL rows
        /// are zeroed at upload time — `valid_mask` is the source of truth
        /// for per-row validity.
        keys: GpuVec<i32>,
        /// Host-side dictionary, `dict[i]` decodes key `i`. Mirrors the
        /// Arrow dictionary's values 1:1 (no NULL offset).
        dict: Vec<String>,
        /// Optional Arrow-LE packed validity bitmap on the device, one byte
        /// per 8 rows. `None` when the upload source had no nulls.
        valid_mask: Option<GpuVec<u8>>,
    },
}

impl GpuColumnData {
    /// Raw device pointer to the column's primary buffer.
    ///
    /// For Decimal128 the buffer holds 16 bytes per row in interleaved
    /// `[lo, hi]` little-endian order — see the variant doc. The PTX-side
    /// `Op::LoadColumn128` knows to treat this single base pointer as a
    /// stride-16 buffer.
    pub fn device_ptr(&self) -> CUdeviceptr {
        match self {
            GpuColumnData::I32 { values, .. } => values.device_ptr(),
            GpuColumnData::I32Narrow { values, .. } => values.device_ptr(),
            GpuColumnData::I64 { values, .. } => values.device_ptr(),
            GpuColumnData::F32 { values, .. } => values.device_ptr(),
            GpuColumnData::F64 { values, .. } => values.device_ptr(),
            GpuColumnData::F64Dict { indices, .. } => indices.device_ptr(),
            GpuColumnData::F64Fixed { values, .. } => values.device_ptr(),
            GpuColumnData::Bool(v) => v.device_ptr(),
            GpuColumnData::BoolNullable { values, .. } => values.device_ptr(),
            GpuColumnData::Utf8 { indices, .. } => indices.device_ptr(),
            // Stage 5 — DictUtf8's primary buffer is its keys array.
            GpuColumnData::DictUtf8 { keys, .. } => keys.device_ptr(),
            // sub-task B: Decimal128's primary buffer is the
            // interleaved 16-bytes-per-row u64 array; the PTX side
            // computes per-row offsets as `tid * 16` from this base.
            GpuColumnData::Decimal128 { values, .. } => values.device_ptr(),
        }
    }

    /// Device pointer to the validity bitmap, if any. Only `DictUtf8` carries
    /// a separate bitmap today; all other variants either inline validity
    /// (e.g. `BoolNullable`) or treat the data as non-nullable.
    pub fn validity_ptr(&self) -> Option<CUdeviceptr> {
        match self {
            GpuColumnData::DictUtf8 {
                valid_mask: Some(v),
                ..
            } => Some(v.device_ptr()),
            GpuColumnData::Decimal128 {
                valid_mask: Some(v),
                ..
            } => Some(v.device_ptr()),
            GpuColumnData::BoolNullable { validity, .. } => Some(validity.device_ptr()),
            // Primitive columns carry an UNPACKED per-row validity (one u8 per
            // row, 0 = NULL / 1 = non-null) — exactly the form
            // `emit_is_null_check` reads. `None` when the source had no nulls.
            GpuColumnData::I32 { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::I32Narrow { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::I64 { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::F32 { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::F64 { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::F64Dict { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::F64Fixed { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            _ => None,
        }
    }

    /// Physical device encoding for PTX load generation.
    pub(crate) fn encoding(&self) -> crate::plan::physical_plan::ColumnEncoding {
        use crate::plan::physical_plan::ColumnEncoding;
        match self {
            GpuColumnData::I32Narrow { width: 1, .. } => ColumnEncoding::U8,
            GpuColumnData::I32Narrow { width: 2, .. } => ColumnEncoding::U16,
            GpuColumnData::F64Dict { index_width: 1, .. } => ColumnEncoding::DictU8,
            GpuColumnData::F64Dict { index_width: 2, .. } => ColumnEncoding::DictU16,
            GpuColumnData::F64Fixed {
                width: 1,
                scale,
                min_scaled,
                ..
            } => ColumnEncoding::FixedU8 {
                scale: *scale,
                min_scaled: *min_scaled,
            },
            GpuColumnData::F64Fixed {
                width: 2,
                scale,
                min_scaled,
                ..
            } => ColumnEncoding::FixedU16 {
                scale: *scale,
                min_scaled: *min_scaled,
            },
            _ => ColumnEncoding::Raw,
        }
    }

    /// Device dictionary pointer when [`Self::encoding`] is `DictU8` or `DictU16`.
    pub(crate) fn dict_ptr(&self) -> Option<CUdeviceptr> {
        match self {
            GpuColumnData::F64Dict { dict, .. } => Some(dict.device_ptr()),
            _ => None,
        }
    }
}

/// Pack `n_rows` of host-side validity bits (one `bool` per row, `true` = valid)
/// into an Arrow-LE packed bitmap, one `u8` per 8 rows, lsb-first.
///
/// This is the on-host counterpart to the PV-stage-c `pack_validity_bits`
/// device kernel: it is used at upload time to translate an Arrow
/// `NullBuffer`'s already-packed bits into our own owned `Vec<u8>` (the
/// Arrow buffer's lifetime is tied to the source array; we want an owned
/// copy to ship straight to the device).
fn pack_validity_from_arrow(null_buffer: &arrow_buffer::NullBuffer, n_rows: usize) -> Vec<u8> {
    let n_bytes = n_rows.div_ceil(8);
    let mut out = vec![0u8; n_bytes];
    for i in 0..n_rows {
        if null_buffer.is_valid(i) {
            out[i / 8] |= 1u8 << (i % 8);
        }
    }
    out
}

/// Build the UNPACKED per-row validity buffer for a primitive Arrow array:
/// one `u8` per row, `0 = NULL`, `1 = non-null`. This is the exact layout
/// `BoolNullable` uses and the only layout `emit_is_null_check` reads
/// (`ld.global.nc.u8 [vptr + tid]`, byte `tid` per row) — NOT the packed
/// bitmap produced by [`pack_validity_from_arrow`].
///
/// Returns `Ok(None)` when the array has no nulls (no validity buffer needed),
/// and `Ok(Some(GpuVec<u8>))` of length `arr.len()` otherwise.
const BIT_UNPACK_LUT: [[u8; 8]; 256] = {
    let mut lut = [[0u8; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut bit = 0usize;
        while bit < 8 {
            lut[b][bit] = ((b >> bit) & 1) as u8;
            bit += 1;
        }
        b += 1;
    }
    lut
};

/// Unpack an Arrow [`BooleanBuffer`](arrow_buffer::BooleanBuffer) (honoring any
/// non-zero bit offset) into 1-byte-per-row `0`/`1` flags using a 2 KiB LUT.
#[inline]
fn unpack_boolean_buffer_into(buf: &arrow_buffer::BooleanBuffer, dst: &mut [u8]) {
    let chunks = buf.bit_chunks();
    let mut pos = 0usize;
    for word in chunks.iter() {
        for byte in word.to_le_bytes() {
            dst[pos..pos + 8].copy_from_slice(&BIT_UNPACK_LUT[byte as usize]);
            pos += 8;
        }
    }
    let rem_len = dst.len() - pos;
    if rem_len > 0 {
        let rem = chunks.remainder_bits();
        for i in 0..rem_len {
            dst[pos + i] = ((rem >> i) & 1) as u8;
        }
    }
}

/// Unpack the bitwise AND of two Arrow [`BooleanBuffer`](arrow_buffer::BooleanBuffer)s
/// into 1-byte-per-row `0`/`1` flags (used for nullable `BooleanArray` values).
#[inline]
fn unpack_boolean_buffer_and_into(
    a: &arrow_buffer::BooleanBuffer,
    b: &arrow_buffer::BooleanBuffer,
    dst: &mut [u8],
) {
    let ca = a.bit_chunks();
    let cb = b.bit_chunks();
    let mut pos = 0usize;
    for (wa, wb) in ca.iter().zip(cb.iter()) {
        for byte in (wa & wb).to_le_bytes() {
            dst[pos..pos + 8].copy_from_slice(&BIT_UNPACK_LUT[byte as usize]);
            pos += 8;
        }
    }
    let rem_len = dst.len() - pos;
    if rem_len > 0 {
        let rem = ca.remainder_bits() & cb.remainder_bits();
        for i in 0..rem_len {
            dst[pos + i] = ((rem >> i) & 1) as u8;
        }
    }
}

fn unpacked_validity_from_arrow_on_stream(
    arr: &dyn Array,
    stream: &CudaStream,
    keepalive: &mut PinnedKeepalive,
) -> BoltResult<Option<GpuVec<u8>>> {
    let Some(nulls) = arr.nulls() else {
        return Ok(None);
    };
    if nulls.null_count() == 0 {
        return Ok(None);
    }
    let n = arr.len();
    Ok(Some(upload_pinned_filled_async(
        n,
        |dst| unpack_boolean_buffer_into(nulls.inner(), dst),
        stream,
        keepalive,
    )?))
}

const COMPRESS_MIN_ROWS: usize = 4096;

/// Narrow non-null `i32` slice to `u8` (`width == 1`) or `u16` (`width == 2`) when
/// all values fit in `0..=255` or `0..=65535`, writing directly into a pooled
/// pinned host buffer and enqueueing async H2D on `stream`.
// shortcut: skips compression when null_count > 0, generalize if nullable columns need it
type NarrowI32Gpu = (GpuVec<u8>, u8, i32, i32);
type FixedPointF64Gpu = (GpuVec<u8>, u8, i64, i64, i64);
type DictF64Gpu = (GpuVec<u8>, u8, GpuVec<f64>, Vec<f64>);

fn try_narrow_i32_on_stream(
    vals: &[i32],
    no_nulls: bool,
    stream: &CudaStream,
    keepalive: &mut PinnedKeepalive,
) -> Option<BoltResult<NarrowI32Gpu>> {
    if !no_nulls || vals.len() < COMPRESS_MIN_ROWS {
        return None;
    }
    // Quick prefix bail-out so non-narrowable columns don't scan 10M rows.
    for &v in &vals[..vals.len().min(4_096)] {
        if !(0..=65_535).contains(&v) {
            return None;
        }
    }
    let (min_v, max_v) = if vals.len() >= 262_144 {
        let enc = ActiveEncoderGuard::enter();
        let n_threads = enc.thread_budget();
        if n_threads > 1 {
            let chunk = vals.len().div_ceil(n_threads).max(1);
            let bounds: Vec<(i32, i32)> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(n_threads);
                for vc in vals.chunks(chunk) {
                    handles.push(sc.spawn(move || {
                        let (mut mn, mut mx) = (i32::MAX, i32::MIN);
                        for &v in vc {
                            mn = mn.min(v);
                            mx = mx.max(v);
                        }
                        (mn, mx)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or((i32::MIN, i32::MAX)))
                    .collect()
            });
            let (mut mn, mut mx) = (i32::MAX, i32::MIN);
            for (cmn, cmx) in bounds {
                mn = mn.min(cmn);
                mx = mx.max(cmx);
            }
            (mn, mx)
        } else {
            let (mut mn, mut mx) = (i32::MAX, i32::MIN);
            for &v in vals {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            (mn, mx)
        }
    } else {
        let (mut mn, mut mx) = (i32::MAX, i32::MIN);
        for &v in vals {
            mn = mn.min(v);
            mx = mx.max(v);
        }
        (mn, mx)
    };
    if min_v < 0 || max_v > 65_535 {
        return None;
    }
    let width = if max_v <= 255 { 1u8 } else { 2u8 };
    let byte_len = vals.len() * width as usize;
    let res = upload_pinned_filled_async(
        byte_len,
        |dst| {
            let _enc = (vals.len() >= 262_144).then(ActiveEncoderGuard::enter);
            let n_threads = _enc.as_ref().map_or(1, ActiveEncoderGuard::thread_budget);
            if width == 1 {
                if n_threads > 1 {
                    let chunk = vals.len().div_ceil(n_threads).max(1);
                    std::thread::scope(|sc| {
                        for (vc, oc) in vals.chunks(chunk).zip(dst.chunks_mut(chunk)) {
                            sc.spawn(move || {
                                for (&v, o) in vc.iter().zip(oc.iter_mut()) {
                                    *o = v as u8;
                                }
                            });
                        }
                    });
                } else {
                    for (o, &v) in dst.iter_mut().zip(vals.iter()) {
                        *o = v as u8;
                    }
                }
            } else if n_threads > 1 {
                let chunk = vals.len().div_ceil(n_threads).max(1);
                std::thread::scope(|sc| {
                    for (vc, oc) in vals.chunks(chunk).zip(dst.chunks_mut(chunk * 2)) {
                        sc.spawn(move || {
                            for (&v, o) in vc.iter().zip(oc.chunks_exact_mut(2)) {
                                o.copy_from_slice(&(v as u16).to_ne_bytes());
                            }
                        });
                    }
                });
            } else {
                for (chunk, &v) in dst.chunks_exact_mut(2).zip(vals.iter()) {
                    chunk.copy_from_slice(&(v as u16).to_ne_bytes());
                }
            }
        },
        stream,
        keepalive,
    )
    .map(|gpu| (gpu, width, min_v, max_v));
    Some(res)
}

/// Encode a non-null `f64` slice as narrow `u8`/`u16` fixed-point offsets when all
/// values are exact multiples of `1 / scale` (`scale` in `{1, 10, 100, 1000, 10000}`)
/// and `max_scaled - min_scaled <= 65_535`, writing directly into a pooled pinned
/// host buffer and enqueueing async H2D on `stream`.
// shortcut: skips compression when null_count > 0, generalize if nullable columns need it
fn try_fixed_point_f64_on_stream(
    vals: &[f64],
    no_nulls: bool,
    stream: &CudaStream,
    keepalive: &mut PinnedKeepalive,
) -> Option<BoltResult<FixedPointF64Gpu>> {
    if !no_nulls || vals.len() < COMPRESS_MIN_ROWS {
        return None;
    }
    #[inline]
    fn scale_exact(v: f64, sf: f64) -> Option<i64> {
        if !v.is_finite() {
            return None;
        }
        let r = (v * sf).round();
        if r.abs() > (i32::MAX as f64) || (r / sf - v).abs() > 1e-12 * v.abs().max(1.0) {
            return None;
        }
        Some(r as i64)
    }

    let sample = &vals[..vals.len().min(4_096)];
    let mut chosen_scale = None;
    for &s in &[1_i64, 10, 100, 1_000, 10_000] {
        let sf = s as f64;
        let mut ok = true;
        let (mut mn, mut mx) = (i64::MAX, i64::MIN);
        for &v in sample {
            let Some(ri) = scale_exact(v, sf) else {
                ok = false;
                break;
            };
            mn = mn.min(ri);
            mx = mx.max(ri);
            if mx - mn > 65_535 {
                ok = false;
                break;
            }
        }
        if ok {
            chosen_scale = Some(s);
            break;
        }
    }
    let scale = chosen_scale?;
    let sf = scale as f64;

    let (min_scaled, max_scaled) = {
        let _enc = (vals.len() >= 262_144).then(ActiveEncoderGuard::enter);
        let n_threads = _enc.as_ref().map_or(1, ActiveEncoderGuard::thread_budget);
        if n_threads > 1 {
            let chunk = vals.len().div_ceil(n_threads).max(1);
            let bounds: Vec<Option<(i64, i64)>> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(n_threads);
                for vc in vals.chunks(chunk) {
                    handles.push(sc.spawn(move || {
                        let (mut mn, mut mx) = (i64::MAX, i64::MIN);
                        for &v in vc {
                            let ri = scale_exact(v, sf)?;
                            mn = mn.min(ri);
                            mx = mx.max(ri);
                        }
                        Some((mn, mx))
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or(None))
                    .collect()
            });
            let (mut mn, mut mx) = (i64::MAX, i64::MIN);
            for b in bounds {
                let (cmn, cmx) = b?;
                mn = mn.min(cmn);
                mx = mx.max(cmx);
            }
            (mn, mx)
        } else {
            let (mut mn, mut mx) = (i64::MAX, i64::MIN);
            for &v in vals {
                let ri = scale_exact(v, sf)?;
                mn = mn.min(ri);
                mx = mx.max(ri);
            }
            (mn, mx)
        }
    };

    let span = max_scaled - min_scaled;
    if !(0..=65_535).contains(&span) {
        return None;
    }

    let width: u8 = if span <= 255 { 1 } else { 2 };
    let byte_len = vals.len() * width as usize;
    let res = upload_pinned_filled_async(
        byte_len,
        |dst| {
            let _enc = (vals.len() >= 262_144).then(ActiveEncoderGuard::enter);
            let n_threads = _enc.as_ref().map_or(1, ActiveEncoderGuard::thread_budget);
            if width == 1 {
                if n_threads > 1 {
                    let chunk = vals.len().div_ceil(n_threads).max(1);
                    std::thread::scope(|sc| {
                        for (vc, oc) in vals.chunks(chunk).zip(dst.chunks_mut(chunk)) {
                            sc.spawn(move || {
                                for (&v, o) in vc.iter().zip(oc.iter_mut()) {
                                    *o = ((v * sf).round() as i64 - min_scaled) as u8;
                                }
                            });
                        }
                    });
                } else {
                    for (v, o) in vals.iter().zip(dst.iter_mut()) {
                        *o = ((*v * sf).round() as i64 - min_scaled) as u8;
                    }
                }
            } else if n_threads > 1 {
                let chunk = vals.len().div_ceil(n_threads).max(1);
                std::thread::scope(|sc| {
                    for (vc, oc) in vals.chunks(chunk).zip(dst.chunks_mut(chunk * 2)) {
                        sc.spawn(move || {
                            for (&v, o) in vc.iter().zip(oc.chunks_exact_mut(2)) {
                                let u = ((v * sf).round() as i64 - min_scaled) as u16;
                                o.copy_from_slice(&u.to_ne_bytes());
                            }
                        });
                    }
                });
            } else {
                for (v, o) in vals.iter().zip(dst.chunks_exact_mut(2)) {
                    let u = ((*v * sf).round() as i64 - min_scaled) as u16;
                    o.copy_from_slice(&u.to_ne_bytes());
                }
            }
        },
        stream,
        keepalive,
    )
    .map(|gpu| (gpu, width, scale, min_scaled, max_scaled));
    Some(res)
}

static ACTIVE_ENCODERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tracks concurrent CPU-side column encoders so parallel `upload_batch_async`
/// workers share the host core budget instead of spawning `W * 16` threads.
struct ActiveEncoderGuard(usize);

impl ActiveEncoderGuard {
    fn enter() -> Self {
        let active = ACTIVE_ENCODERS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
        Self(active)
    }

    fn thread_budget(&self) -> usize {
        let cores = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(1, 16);
        (cores / self.0.max(1)).clamp(1, 16)
    }
}

impl Drop for ActiveEncoderGuard {
    fn drop(&mut self) {
        ACTIVE_ENCODERS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Dictionary-encode a non-null `f64` slice when distinct bit patterns `<= 4_096`
/// (32 KiB dictionary fits in GPU L1/Tex cache, avoiding L2 gather misses),
/// writing the packed indices directly into pooled pinned memory on `stream`.
// shortcut: skips compression when null_count > 0, generalize if nullable columns need it
fn try_dict_encode_f64_on_stream(
    vals: &[f64],
    no_nulls: bool,
    stream: &CudaStream,
    keepalive: &mut PinnedKeepalive,
) -> Option<BoltResult<DictF64Gpu>> {
    if !no_nulls || vals.len() < COMPRESS_MIN_ROWS {
        return None;
    }
    const MAX_DICT: usize = 4_096;
    const HT_MASK: usize = 8_192 - 1;
    #[inline]
    fn hash_f64_bits(bits: u64) -> usize {
        ((bits.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 51) as usize & HT_MASK
    }

    // `(key_bits, index_plus_1)` — `0` in `index_plus_1` marks an empty slot.
    let mut ht: Vec<(u64, u32)> = vec![(0, 0); HT_MASK + 1];
    let mut dict: Vec<f64> = Vec::with_capacity(256);

    fn insert_seq(
        vals: &[f64],
        start: usize,
        end: usize,
        ht: &mut [(u64, u32)],
        dict: &mut Vec<f64>,
        indices: &mut [u16],
    ) -> bool {
        for i in start..end {
            let v = vals[i];
            let bits = v.to_bits();
            let mut slot = hash_f64_bits(bits);
            loop {
                let (k, idx1) = ht[slot];
                if idx1 == 0 {
                    if dict.len() >= MAX_DICT {
                        return false;
                    }
                    let new_idx = dict.len() as u16;
                    dict.push(v);
                    ht[slot] = (bits, (new_idx as u32) + 1);
                    indices[i] = new_idx;
                    break;
                }
                if k == bits {
                    indices[i] = (idx1 - 1) as u16;
                    break;
                }
                slot = (slot + 1) & HT_MASK;
            }
        }
        true
    }

    // 1. Sample prefix sequentially so high-cardinality columns bail out in < 1 ms
    //    without allocating a full `2 * N`-byte index buffer up front.
    let sample_len = vals.len().min(65_536);
    let mut indices: Vec<u16> = vec![0; sample_len];
    if !insert_seq(vals, 0, sample_len, &mut ht, &mut dict, &mut indices) {
        return None;
    }

    // 2. Only after the sample passes, grow `indices` and encode the tail in
    //    parallel against the frozen sample table; any chunk that encounters
    //    an unseen value falls back to sequential insert.
    if vals.len() > sample_len {
        indices.resize(vals.len(), 0);
        let _enc = (vals.len() >= 262_144).then(ActiveEncoderGuard::enter);
        let n_threads = _enc.as_ref().map_or(1, ActiveEncoderGuard::thread_budget);
        if n_threads > 1 {
            let tail_vals = &vals[sample_len..];
            let tail_idx = &mut indices[sample_len..];
            let chunk = tail_vals.len().div_ceil(n_threads).max(1);
            let ht_ref = &ht;
            let results: Vec<bool> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_threads);
                for (vc, ic) in tail_vals.chunks(chunk).zip(tail_idx.chunks_mut(chunk)) {
                    handles.push(s.spawn(move || {
                        for (&v, out) in vc.iter().zip(ic.iter_mut()) {
                            let bits = v.to_bits();
                            let mut slot = hash_f64_bits(bits);
                            loop {
                                let (k, idx1) = ht_ref[slot];
                                if idx1 == 0 {
                                    return false;
                                }
                                if k == bits {
                                    *out = (idx1 - 1) as u16;
                                    break;
                                }
                                slot = (slot + 1) & HT_MASK;
                            }
                        }
                        true
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or(false))
                    .collect()
            });
            for (c_idx, ok) in results.into_iter().enumerate() {
                if !ok {
                    let s = sample_len + c_idx * chunk;
                    let e = (s + chunk).min(vals.len());
                    if !insert_seq(vals, s, e, &mut ht, &mut dict, &mut indices) {
                        return None;
                    }
                }
            }
        } else if !insert_seq(
            vals,
            sample_len,
            vals.len(),
            &mut ht,
            &mut dict,
            &mut indices,
        ) {
            return None;
        }
    }

    let width: u8 = if dict.len() <= 256 { 1 } else { 2 };
    let byte_len = indices.len() * width as usize;
    let res = (|| {
        let gpu_indices = upload_pinned_filled_async(
            byte_len,
            |dst| {
                if width == 1 {
                    let _enc = (indices.len() >= 262_144).then(ActiveEncoderGuard::enter);
                    let n_threads = _enc.as_ref().map_or(1, ActiveEncoderGuard::thread_budget);
                    if n_threads > 1 {
                        let chunk = indices.len().div_ceil(n_threads).max(1);
                        std::thread::scope(|sc| {
                            for (ic, oc) in indices.chunks(chunk).zip(dst.chunks_mut(chunk)) {
                                sc.spawn(move || {
                                    for (&idx, o) in ic.iter().zip(oc.iter_mut()) {
                                        *o = idx as u8;
                                    }
                                });
                            }
                        });
                    } else {
                        for (o, &idx) in dst.iter_mut().zip(indices.iter()) {
                            *o = idx as u8;
                        }
                    }
                } else {
                    dst.copy_from_slice(bytemuck::cast_slice(&indices));
                }
            },
            stream,
            keepalive,
        )?;
        let gpu_dict = upload_primitive_pinned_async(&dict, stream, keepalive)?;
        Ok((gpu_indices, width, gpu_dict, dict))
    })();
    Some(res)
}

/// Maximum `Decimal128(precision, scale)` precision stored in narrow 8-byte (`i64`)
/// per-row VRAM layout (`10^18 - 1 < i64::MAX`, halving VRAM & DRAM traffic).
pub(crate) const DECIMAL64_MAX_PRECISION: u8 = 18;

/// Pack an Arrow `Decimal128Array` for GPU upload: 1 `u64`/row (signed `i64` bit
/// pattern) when `precision <= DECIMAL64_MAX_PRECISION`, else 2 `u64`s/row (`[lo, hi]`).
pub(crate) fn pack_decimal_for_gpu(da: &Decimal128Array, precision: u8) -> BoltResult<Vec<u64>> {
    let words = if precision <= DECIMAL64_MAX_PRECISION {
        da.len()
    } else {
        da.len() * 2
    };
    let mut out = vec![0_u64; words];
    pack_decimal_into_slice(da, precision, &mut out)?;
    Ok(out)
}

fn pack_decimal_into_slice(da: &Decimal128Array, precision: u8, dst: &mut [u64]) -> BoltResult<()> {
    let n = da.len();
    if precision <= DECIMAL64_MAX_PRECISION {
        if da.null_count() == 0 {
            for (&v, slot) in da.values().iter().zip(dst.iter_mut()) {
                let v64 = i64::try_from(v).map_err(|_| {
                    BoltError::Type(format!(
                        "Decimal128({precision}, _) value {v} exceeds i64 range"
                    ))
                })?;
                *slot = v64 as u64;
            }
        } else {
            for (i, slot) in dst.iter_mut().enumerate() {
                if da.is_null(i) {
                    *slot = 0;
                } else {
                    let v = da.value(i);
                    let v64 = i64::try_from(v).map_err(|_| {
                        BoltError::Type(format!(
                            "Decimal128({precision}, _) value {v} exceeds i64 range"
                        ))
                    })?;
                    *slot = v64 as u64;
                }
            }
        }
    } else if da.null_count() == 0 {
        for (&v, pair) in da.values().iter().zip(dst.chunks_exact_mut(2)) {
            let bits = v as u128;
            pair[0] = bits as u64;
            pair[1] = (bits >> 64) as u64;
        }
    } else {
        for (i, pair) in dst.chunks_exact_mut(2).enumerate().take(n) {
            let v: i128 = if da.is_null(i) { 0 } else { da.value(i) };
            let bits = v as u128;
            pair[0] = bits as u64;
            pair[1] = (bits >> 64) as u64;
        }
    }
    Ok(())
}

impl GpuColumn {
    /// Upload an Arrow array to the GPU, downcasting per `dtype`.
    pub fn upload(name: String, arr: &dyn Array, dtype: DataType) -> BoltResult<Self> {
        let stream = CudaStream::null_or_default();
        let mut keepalive = PinnedKeepalive::new();
        let col = Self::upload_on_stream(name, arr, dtype, &stream, &mut keepalive)?;
        stream.synchronize()?;
        keepalive.clear_and_drop();
        Ok(col)
    }

    /// Stage and enqueue an async H2D upload of `arr` onto `stream`, keeping
    /// any pinned host staging buffers alive in `keepalive` until the caller
    /// calls `stream.synchronize()`.
    pub(crate) fn upload_on_stream(
        name: String,
        arr: &dyn Array,
        dtype: DataType,
        stream: &CudaStream,
        keepalive: &mut PinnedKeepalive,
    ) -> BoltResult<Self> {
        let data = match dtype {
            DataType::Int32 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| type_mismatch_err(arr, "Int32"))?;
                let validity = unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                if let Some(res) =
                    try_narrow_i32_on_stream(pa.values(), pa.null_count() == 0, stream, keepalive)
                {
                    let (values, width, min_val, max_val) = res?;
                    GpuColumnData::I32Narrow {
                        values,
                        width,
                        min_val,
                        max_val,
                        validity,
                    }
                } else {
                    GpuColumnData::I32 {
                        values: upload_primitive_pinned_async(
                            pa.values().as_ref(),
                            stream,
                            keepalive,
                        )?,
                        validity,
                    }
                }
            }
            DataType::Int64 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| type_mismatch_err(arr, "Int64"))?;
                let values =
                    upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                let validity = unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                GpuColumnData::I64 { values, validity }
            }
            DataType::Float32 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| type_mismatch_err(arr, "Float32"))?;
                let values =
                    upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                let validity = unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                GpuColumnData::F32 { values, validity }
            }
            DataType::Float64 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| type_mismatch_err(arr, "Float64"))?;
                let validity = unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                if let Some(res) = try_fixed_point_f64_on_stream(
                    pa.values(),
                    pa.null_count() == 0,
                    stream,
                    keepalive,
                ) {
                    let (values, width, scale, min_scaled, max_scaled) = res?;
                    GpuColumnData::F64Fixed {
                        values,
                        width,
                        scale,
                        min_scaled,
                        max_scaled,
                        validity,
                    }
                } else if let Some(res) = try_dict_encode_f64_on_stream(
                    pa.values(),
                    pa.null_count() == 0,
                    stream,
                    keepalive,
                ) {
                    let (indices, index_width, dict, host_dict) = res?;
                    GpuColumnData::F64Dict {
                        indices,
                        index_width,
                        dict,
                        host_dict: std::sync::Arc::from(host_dict),
                        validity,
                    }
                } else {
                    GpuColumnData::F64 {
                        values: upload_primitive_pinned_async(
                            pa.values().as_ref(),
                            stream,
                            keepalive,
                        )?,
                        validity,
                    }
                }
            }
            DataType::Bool => {
                let ba = arr
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| type_mismatch_err(arr, "Bool"))?;
                let n = ba.len();
                let vals_buf = ba.values();
                if let Some(nulls) = ba.nulls().filter(|nb| nb.null_count() > 0) {
                    let v_gpu = upload_pinned_filled_async(
                        n,
                        |dst| unpack_boolean_buffer_and_into(vals_buf, nulls.inner(), dst),
                        stream,
                        keepalive,
                    )?;
                    let m_gpu = upload_pinned_filled_async(
                        n,
                        |dst| unpack_boolean_buffer_into(nulls.inner(), dst),
                        stream,
                        keepalive,
                    )?;
                    GpuColumnData::BoolNullable {
                        values: v_gpu,
                        validity: m_gpu,
                    }
                } else {
                    GpuColumnData::Bool(upload_pinned_filled_async(
                        n,
                        |dst| unpack_boolean_buffer_into(vals_buf, dst),
                        stream,
                        keepalive,
                    )?)
                }
            }
            DataType::Utf8 => {
                // Stage 5 — accept both plain `StringArray` and
                // `DictionaryArray<I32 | I64, Utf8>` here. The plain-string
                // path stays on the engine-managed `Utf8` variant (preserves
                // the slot-0-is-NULL convention every downstream consumer
                // relies on). The dict-Utf8 path takes the new `DictUtf8`
                // variant, keeping the input dictionary intact rather than
                // materialising and re-encoding it. The engine still
                // pre-flattens dict columns at `register_table` time
                // (compat path — see `flatten_dictionary_utf8_columns`),
                // so for the SQL pipeline this `DictionaryArray` branch is
                // effectively reachable only from direct GpuTable callers
                // (and the inline tests in this module). Once every
                // downstream stage learns to read `DictUtf8` natively, the
                // engine's flatten step can be retired — Stage 6 follow-up.
                use arrow_schema::DataType as A;
                match arr.data_type() {
                    A::Utf8 => {
                        let sa = arr
                            .as_any()
                            .downcast_ref::<StringArray>()
                            .ok_or_else(|| type_mismatch_err(arr, "Utf8"))?;
                        let dict =
                            DictionaryColumn::from_string_array_on_stream(sa, stream, keepalive)?;
                        GpuColumnData::Utf8 {
                            indices: dict.indices,
                            dictionary: dict.dictionary,
                        }
                    }
                    A::Dictionary(key_ty, value_ty) if matches!(value_ty.as_ref(), A::Utf8) => {
                        let n = arr.len();
                        let (keys_i32, dict_strings) = match key_ty.as_ref() {
                            A::Int32 => {
                                let da = arr
                                    .as_any()
                                    .downcast_ref::<DictionaryArray<Int32Type>>()
                                    .ok_or_else(|| {
                                        type_mismatch_err(arr, "Dictionary<i32, Utf8>")
                                    })?;
                                let sa = da
                                    .values()
                                    .as_any()
                                    .downcast_ref::<StringArray>()
                                    .ok_or_else(|| {
                                        BoltError::Type(
                                            "GpuColumn: dict values are not StringArray".into(),
                                        )
                                    })?;
                                let mut dict_strings: Vec<String> = Vec::with_capacity(sa.len());
                                for i in 0..sa.len() {
                                    // NULL dict entries shouldn't happen for a
                                    // sane Arrow input, but defensively keep
                                    // an empty placeholder so indexing stays
                                    // aligned with the keys.
                                    if sa.is_null(i) {
                                        dict_strings.push(String::new());
                                    } else {
                                        dict_strings.push(sa.value(i).to_string());
                                    }
                                }
                                // Finding V-5: validate every key before it is
                                // copied to the device index buffer. An
                                // unvalidated negative or out-of-range key
                                // would later index the dictionary inside the
                                // GPU kernel -> OOB device read. Null slots are
                                // encoded as 0 (validity handled separately by
                                // `upload_dict_utf8`); mirror the strict bounds
                                // checks in `string_ops`.
                                let dict_len = sa.len();
                                let keys: Vec<i32> = (0..n)
                                    .map(|i| {
                                        if da.keys().is_null(i) {
                                            Ok(0)
                                        } else {
                                            let key = da.keys().value(i);
                                            if key < 0 {
                                                return Err(BoltError::Type(format!(
                                                    "GpuColumn: negative dict<i32,Utf8> key {} at row {}",
                                                    key, i
                                                )));
                                            }
                                            if (key as usize) >= dict_len {
                                                return Err(BoltError::Type(format!(
                                                    "GpuColumn: dict<i32,Utf8> key {} at row {} out of range (dictionary size {})",
                                                    key, i, dict_len
                                                )));
                                            }
                                            Ok(key)
                                        }
                                    })
                                    .collect::<BoltResult<Vec<i32>>>()?;
                                (keys, dict_strings)
                            }
                            A::Int64 => {
                                let da = arr
                                    .as_any()
                                    .downcast_ref::<DictionaryArray<Int64Type>>()
                                    .ok_or_else(|| {
                                        type_mismatch_err(arr, "Dictionary<i64, Utf8>")
                                    })?;
                                let sa = da
                                    .values()
                                    .as_any()
                                    .downcast_ref::<StringArray>()
                                    .ok_or_else(|| {
                                        BoltError::Type(
                                            "GpuColumn: dict values are not StringArray".into(),
                                        )
                                    })?;
                                let mut dict_strings: Vec<String> = Vec::with_capacity(sa.len());
                                for i in 0..sa.len() {
                                    if sa.is_null(i) {
                                        dict_strings.push(String::new());
                                    } else {
                                        dict_strings.push(sa.value(i).to_string());
                                    }
                                }
                                // Narrow i64 -> i32 keys for the device buffer.
                                // The dict can't have more than i32::MAX
                                // entries without breaking downstream codegen
                                // (matches `DictionaryColumn`'s contract).
                                if sa.len() > (i32::MAX as usize) {
                                    return Err(BoltError::Type(format!(
                                        "GpuColumn: dict<i64,Utf8> with {} entries exceeds i32 capacity",
                                        sa.len()
                                    )));
                                }
                                // Finding V-5: validate every key before the
                                // i64 -> i32 narrowing. The previous `as i32`
                                // cast SILENTLY truncated/wrapped large keys,
                                // and only the dictionary *size* was checked
                                // against i32::MAX above — never the per-key
                                // values. An unvalidated key later indexes the
                                // dictionary inside the GPU kernel -> OOB
                                // device read. Reject negative, out-of-range,
                                // and `> i32::MAX` keys so the `as i32` cast
                                // can never truncate a value that is actually
                                // used. Null slots are encoded as 0 (validity
                                // handled separately by `upload_dict_utf8`).
                                let dict_len = sa.len();
                                let keys: Vec<i32> = (0..n)
                                    .map(|i| {
                                        if da.keys().is_null(i) {
                                            Ok(0)
                                        } else {
                                            let key = da.keys().value(i);
                                            if key < 0 {
                                                return Err(BoltError::Type(format!(
                                                    "GpuColumn: negative dict<i64,Utf8> key {} at row {}",
                                                    key, i
                                                )));
                                            }
                                            if key > i32::MAX as i64 {
                                                return Err(BoltError::Type(format!(
                                                    "GpuColumn: dict<i64,Utf8> key {} at row {} exceeds i32 capacity",
                                                    key, i
                                                )));
                                            }
                                            if (key as usize) >= dict_len {
                                                return Err(BoltError::Type(format!(
                                                    "GpuColumn: dict<i64,Utf8> key {} at row {} out of range (dictionary size {})",
                                                    key, i, dict_len
                                                )));
                                            }
                                            Ok(key as i32)
                                        }
                                    })
                                    .collect::<BoltResult<Vec<i32>>>()?;
                                (keys, dict_strings)
                            }
                            other => {
                                return Err(BoltError::Type(format!(
                                    "GpuColumn: dict key type {:?} not supported (expected Int32 or Int64)",
                                    other
                                )));
                            }
                        };
                        let keys_gpu = upload_primitive_pinned_async(&keys_i32, stream, keepalive)?;
                        // Stage 6: this inline path is a fallback for direct
                        // GpuColumn::upload callers (the engine's main ingest
                        // route goes through `upload_dict_utf8` via
                        // `GpuTable::from_record_batch`, which packs the
                        // Arrow null buffer into a validity bitmap). We don't
                        // re-derive validity here — `upload_dict_utf8` is the
                        // null-aware ingress.
                        GpuColumnData::DictUtf8 {
                            keys: keys_gpu,
                            dict: dict_strings,
                            valid_mask: None,
                        }
                    }
                    other => {
                        return Err(BoltError::Type(format!(
                            "GpuColumn: dtype Utf8 backed by unsupported Arrow type {:?}",
                            other
                        )));
                    }
                }
            }
            DataType::Decimal128(precision, scale) => {
                // sub-task B: ingest a `Decimal128Array` as the
                // interleaved [lo0, hi0, lo1, hi1, ...] u64 buffer that
                // PTX `Op::LoadColumn128` expects. Each row's `i128`
                // value is split into the low / high 64-bit halves via
                // the (sign-preserving) `as u128` cast — masking with
                // `as u64` and shifting `>> 64` gives the two halves of
                // the same bit pattern.
                let da = arr
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| type_mismatch_err(arr, "Decimal128"))?;
                // The Arrow `Decimal128Array` may carry its own (p, s)
                // declaration — if it disagrees with the column's plan-
                // level dtype the schema is internally inconsistent and
                // every downstream consumer would silently mis-interpret
                // the values. Surface the mismatch eagerly.
                if let arrow_schema::DataType::Decimal128(ap, as_) = da.data_type() {
                    if *ap != precision || *as_ != scale {
                        return Err(BoltError::Type(format!(
                            "Decimal128 column '{}' upload: plan dtype \
                             Decimal128({precision}, {scale}) disagrees with Arrow \
                             dtype Decimal128({ap}, {as_})",
                            name
                        )));
                    }
                }
                let n = da.len();
                let words = if precision <= DECIMAL64_MAX_PRECISION {
                    n
                } else {
                    n * 2
                };
                let buf = upload_pinned_try_filled_async(
                    words,
                    |dst| pack_decimal_into_slice(da, precision, dst),
                    stream,
                    keepalive,
                )?;
                // Optional validity: pack from the Arrow null buffer if
                // present, exactly as `upload_dict_utf8` does for the
                // DictUtf8 keys (same u8 element type, same lsb-first
                // bitmap, same `None`-when-no-nulls contract).
                let valid_mask = if let Some(nb) = da.nulls().filter(|nb| nb.null_count() > 0) {
                    let bits = pack_validity_from_arrow(nb, n);
                    Some(upload_primitive_pinned_async(&bits, stream, keepalive)?)
                } else {
                    None
                };
                GpuColumnData::Decimal128 {
                    values: buf,
                    precision,
                    scale,
                    valid_mask,
                }
            }
            DataType::Date32 => {
                // F6: Date32 is `i32` days-since-epoch on the device — the
                // exact same fixed-width buffer layout as `Int32`. We store it
                // in the `I32` storage variant (the `GpuColumnData` enum has no
                // dedicated temporal variant, and adding one would ripple into
                // every cross-module `match` on the enum); the real
                // `DataType::Date32` rides on `GpuColumn::dtype`, so consumers
                // that care about the temporal-ness branch on the dtype, not on
                // the storage discriminant. The download/gather paths read the
                // dtype and rebuild a `Date32Array`.
                let pa = arr
                    .as_any()
                    .downcast_ref::<arrow_array::Date32Array>()
                    .ok_or_else(|| type_mismatch_err(arr, "Date32"))?;
                let values =
                    upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                let validity = unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                GpuColumnData::I32 { values, validity }
            }
            DataType::Timestamp(unit, _tz) => {
                // F6: Timestamp is `i64` ticks-since-epoch on the device — the
                // same fixed-width layout as `Int64`. Stored in the `I64`
                // storage variant for the same reason Date32 reuses `I32` (no
                // dedicated enum variant; the real dtype rides on
                // `GpuColumn::dtype`). The concrete Arrow `Timestamp*Array`
                // depends on the `TimeUnit`, so we downcast per unit; the
                // timezone never changes the stored bits (it is interpretation
                // only) so we ignore it here — the dtype carries it for the
                // download-side reconstruction.
                use crate::plan::logical_plan::TimeUnit;
                let buf = match unit {
                    TimeUnit::Second => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<arrow_array::TimestampSecondArray>()
                            .ok_or_else(|| type_mismatch_err(arr, "TimestampSecond"))?;
                        let b =
                            upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                        let validity =
                            unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                        (b, validity)
                    }
                    TimeUnit::Millisecond => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<arrow_array::TimestampMillisecondArray>()
                            .ok_or_else(|| type_mismatch_err(arr, "TimestampMillisecond"))?;
                        let b =
                            upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                        let validity =
                            unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                        (b, validity)
                    }
                    TimeUnit::Microsecond => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<arrow_array::TimestampMicrosecondArray>()
                            .ok_or_else(|| type_mismatch_err(arr, "TimestampMicrosecond"))?;
                        let b =
                            upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                        let validity =
                            unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                        (b, validity)
                    }
                    TimeUnit::Nanosecond => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<arrow_array::TimestampNanosecondArray>()
                            .ok_or_else(|| type_mismatch_err(arr, "TimestampNanosecond"))?;
                        let b =
                            upload_primitive_pinned_async(pa.values().as_ref(), stream, keepalive)?;
                        let validity =
                            unpacked_validity_from_arrow_on_stream(pa, stream, keepalive)?;
                        (b, validity)
                    }
                };
                GpuColumnData::I64 {
                    values: buf.0,
                    validity: buf.1,
                }
            }
            DataType::Extended(t) => {
                return Err(BoltError::Type(format!(
                    "{t}: extended types run on their storage type, not here"
                )))
            }
        };
        Ok(Self {
            name,
            dtype,
            data,
            host_revision: 0,
        })
    }

    /// Upload an Arrow `DictionaryArray<Int32, Utf8>` to the GPU as a native
    /// [`GpuColumnData::DictUtf8`] without going through `StringArray`
    /// flattening. Used by the engine when it ingests dictionary-encoded
    /// columns directly (Stage 6+).
    pub fn upload_dict_utf8(name: String, arr: &DictionaryArray<Int32Type>) -> BoltResult<Self> {
        let stream = CudaStream::null_or_default();
        let mut keepalive = PinnedKeepalive::new();
        let col = Self::upload_dict_utf8_on_stream(name, arr, &stream, &mut keepalive)?;
        stream.synchronize()?;
        keepalive.clear_and_drop();
        Ok(col)
    }

    pub(crate) fn upload_dict_utf8_on_stream(
        name: String,
        arr: &DictionaryArray<Int32Type>,
        stream: &CudaStream,
        keepalive: &mut PinnedKeepalive,
    ) -> BoltResult<Self> {
        // Values must be Utf8.
        let dict_vals = arr
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| {
                BoltError::Type(format!(
                    "DictionaryArray for column '{}' has non-Utf8 value type {:?}",
                    name,
                    arr.values().data_type()
                ))
            })?;
        // Host-side dictionary: copy each value as an owned String.
        let mut dict: Vec<String> = Vec::with_capacity(dict_vals.len());
        for i in 0..dict_vals.len() {
            // The dictionary itself is rarely nullable in practice; treat any
            // null value as an empty string so the key->string lookup remains
            // total. The validity for the row-level data still flows through
            // the keys' null buffer.
            if dict_vals.is_null(i) {
                dict.push(String::new());
            } else {
                dict.push(dict_vals.value(i).to_string());
            }
        }

        // Keys: validate every non-null key against `0..dict.len()` before
        // uploading so malformed Arrow batches cannot cause OOB device reads.
        let dict_len = dict.len();
        let keys_arr: &Int32Array = arr.keys();
        let n_rows = keys_arr.len();
        let keys = if keys_arr.null_count() == 0 {
            for (i, &key) in keys_arr.values().iter().enumerate() {
                if key < 0 || (key as usize) >= dict_len {
                    return Err(BoltError::Type(format!(
                        "GpuColumn: dict<i32,Utf8> key {key} at row {i} out of range (dictionary size {dict_len})"
                    )));
                }
            }
            upload_primitive_pinned_async(keys_arr.values().as_ref(), stream, keepalive)?
        } else {
            // Validate non-null keys and zero out null slots in-place inside
            // the pinned staging buffer so the device never reads garbage.
            upload_pinned_try_filled_async(
                n_rows,
                |dst| {
                    for (i, slot) in dst.iter_mut().enumerate() {
                        if keys_arr.is_null(i) {
                            *slot = 0;
                        } else {
                            let key = keys_arr.value(i);
                            if key < 0 || (key as usize) >= dict_len {
                                return Err(BoltError::Type(format!(
                                    "GpuColumn: dict<i32,Utf8> key {key} at row {i} out of range (dictionary size {dict_len})"
                                )));
                            }
                            *slot = key;
                        }
                    }
                    Ok(())
                },
                stream,
                keepalive,
            )?
        };

        // Optional validity: pack from the Arrow null buffer if any nulls are present.
        let valid_mask = if let Some(nb) = keys_arr.nulls().filter(|nb| nb.null_count() > 0) {
            let bits = pack_validity_from_arrow(nb, n_rows);
            Some(upload_primitive_pinned_async(&bits, stream, keepalive)?)
        } else {
            None
        };

        Ok(Self {
            name,
            dtype: DataType::Utf8,
            data: GpuColumnData::DictUtf8 {
                keys,
                dict,
                valid_mask,
            },
            host_revision: 0,
        })
    }

    /// Device pointer for the column's primary buffer.
    pub fn device_ptr(&self) -> CUdeviceptr {
        self.data.device_ptr()
    }

    /// Host-side Utf8 dictionary, if this is a Utf8-backed column.
    ///
    /// **Stage 5 / Stage 6** — returns the dictionary for both the legacy
    /// engine-managed `Utf8` variant (slot 0 reserved for NULL, real strings
    /// at indices `1..`) and the `DictUtf8` variant (1:1 with the Arrow
    /// dictionary; no NULL offset — NULL handling lives on the
    /// `valid_mask` bitmap). Callers that care about the layout distinction
    /// must match on `data` directly.
    pub fn utf8_dictionary(&self) -> Option<&[String]> {
        match &self.data {
            GpuColumnData::Utf8 { dictionary, .. } => Some(dictionary),
            GpuColumnData::DictUtf8 { dict, .. } => Some(dict),
            _ => None,
        }
    }
}

/// A table whose columns live on the GPU for the engine's lifetime.
pub struct GpuTable {
    /// Number of rows in every column.
    pub n_rows: usize,
    /// Columns in source-schema order.
    pub columns: Vec<GpuColumn>,
    /// Host-side `table_revision` at the time this table was last touched
    /// by [`crate::exec::engine::Engine::ensure_gpu_table`].
    ///
    /// The engine's incremental-upload path compares the host's current
    /// `table_revision` against this field on cache hit:
    ///   - Equal: the cache is fully fresh — every column was uploaded at
    ///     the current revision. Return as-is.
    ///   - Less: at least one mutation has happened since the last upload.
    ///     The engine walks `columns` and reuses any whose
    ///     `host_revision` still matches, re-uploading only the rest.
    ///
    /// `GpuTable::from_record_batch` leaves this at `0` and the engine sets
    /// it to the matching host revision right after building. Direct callers
    /// can leave it untouched.
    pub last_uploaded_revision: u64,
}

/// A [`GpuTable`] whose async H2D transfers are still in flight on
/// `stream`, paired with its pinned host staging buffers.
///
/// Handing this to [`crate::Engine::execute_prepared_transient_staged`] or
/// [`crate::Database::execute_transient_staged`] lets the GPU kernel launch
/// directly behind the H2D transfers on the same stream without a host-side
/// `cuStreamSynchronize` barrier in between.
pub struct StagedGpuTable {
    // Field drop order is load-bearing: `table` records deferred-free events
    // on `stream` and `keepalive` fences `stream` before freeing pinned host
    // memory, so `stream` MUST drop last (returning its handle to STREAM_POOL
    // only after all in-flight DMAs on it are fenced).
    pub(crate) table: GpuTable,
    pub(crate) keepalive: PinnedKeepalive,
    pub(crate) stream: CudaStream,
}

impl StagedGpuTable {
    /// Number of rows in the staged table.
    pub fn n_rows(&self) -> usize {
        self.table.n_rows
    }

    /// Number of projected columns staged for upload.
    pub fn num_columns(&self) -> usize {
        self.table.columns.len()
    }

    /// Synchronize the upload stream, release pinned staging buffers, and
    /// return the device-resident [`GpuTable`].
    ///
    /// Bindings are ordered so `stream` always drops last (after `table` and
    /// `keepalive`) even if `stream.synchronize()` fails or unwinds.
    pub(crate) fn into_table(self) -> BoltResult<GpuTable> {
        let stream = self.stream;
        let keepalive = self.keepalive;
        let table = self.table;
        let sync_res = stream.synchronize();
        if sync_res.is_ok() {
            keepalive.clear_and_drop();
        }
        sync_res?;
        Ok(table)
    }
}

impl GpuTable {
    /// Upload a single Arrow `Field`'s column from `batch` to the device,
    /// dispatching on the Arrow dtype. Used by both
    /// [`GpuTable::from_record_batch`] (full uploads) and the engine's
    /// incremental cache (per-column re-upload on `register_batch`).
    ///
    /// This is the canonical Arrow-dtype → `GpuColumn` mapping; any future
    /// dtype additions should go here so both code paths stay in sync.
    pub fn upload_column_from_batch(
        batch: &RecordBatch,
        field: &arrow_schema::Field,
        idx: usize,
    ) -> BoltResult<GpuColumn> {
        let stream = CudaStream::null_or_default();
        let mut keepalive = PinnedKeepalive::new();
        let col =
            Self::upload_column_from_batch_on_stream(batch, field, idx, &stream, &mut keepalive)?;
        stream.synchronize()?;
        keepalive.clear_and_drop();
        Ok(col)
    }

    pub(crate) fn upload_column_from_batch_on_stream(
        batch: &RecordBatch,
        field: &arrow_schema::Field,
        idx: usize,
        stream: &CudaStream,
        keepalive: &mut PinnedKeepalive,
    ) -> BoltResult<GpuColumn> {
        let arr = batch.column(idx);
        // Native ingest path for `DictionaryArray<Int32, Utf8>`: packs the
        // Arrow null buffer into an on-device validity bitmap without flattening.
        if let arrow_schema::DataType::Dictionary(key_t, val_t) = field.data_type() {
            if key_t.as_ref() == &arrow_schema::DataType::Int32
                && val_t.as_ref() == &arrow_schema::DataType::Utf8
            {
                let dict_arr = arr
                    .as_any()
                    .downcast_ref::<DictionaryArray<Int32Type>>()
                    .ok_or_else(|| {
                        BoltError::Type(format!(
                            "column '{}' declared Dictionary<Int32, Utf8> but did not \
                             downcast to DictionaryArray<Int32Type>",
                            field.name()
                        ))
                    })?;
                return GpuColumn::upload_dict_utf8_on_stream(
                    field.name().clone(),
                    dict_arr,
                    stream,
                    keepalive,
                );
            }
        }
        let dtype = match field.data_type() {
            arrow_schema::DataType::Int32 => DataType::Int32,
            arrow_schema::DataType::Int64 => DataType::Int64,
            arrow_schema::DataType::Float32 => DataType::Float32,
            arrow_schema::DataType::Float64 => DataType::Float64,
            arrow_schema::DataType::Boolean => DataType::Bool,
            arrow_schema::DataType::Utf8 => DataType::Utf8,
            arrow_schema::DataType::Decimal128(p, s) => DataType::Decimal128(*p, *s),
            arrow_schema::DataType::Date32 => DataType::Date32,
            arrow_schema::DataType::Timestamp(arrow_unit, arrow_tz) => {
                use crate::plan::logical_plan::{intern_timezone, TimeUnit};
                let unit = match arrow_unit {
                    arrow_schema::TimeUnit::Second => TimeUnit::Second,
                    arrow_schema::TimeUnit::Millisecond => TimeUnit::Millisecond,
                    arrow_schema::TimeUnit::Microsecond => TimeUnit::Microsecond,
                    arrow_schema::TimeUnit::Nanosecond => TimeUnit::Nanosecond,
                };
                let tz: Option<&'static str> =
                    arrow_tz.as_ref().map(|s| intern_timezone(s.as_ref()));
                DataType::Timestamp(unit, tz)
            }
            other => {
                return Err(BoltError::Type(format!(
                    "GpuTable: unsupported Arrow dtype {:?} for column '{}'",
                    other,
                    field.name()
                )));
            }
        };
        GpuColumn::upload_on_stream(field.name().clone(), arr.as_ref(), dtype, stream, keepalive)
    }

    /// Upload every column of `batch` to the device using pooled pinned host
    /// staging and async H2D transfers on a single CUDA stream.
    pub fn from_record_batch(batch: &RecordBatch) -> BoltResult<Self> {
        Self::from_record_batch_indices_async(batch, 0..batch.num_columns())?.into_table()
    }

    /// Upload only the columns named in `projected_columns` from `batch` to
    /// the device, preserving `n_rows` and schema column order.
    ///
    /// Columns in `batch` not present in `projected_columns` are skipped
    /// completely (zero host staging, zero PCIe transfer, zero VRAM).
    /// Names in `projected_columns` that do not exist in `batch.schema()`
    /// (such as synthetic `__idx_<col>` names) are ignored.
    pub fn from_record_batch_projected(
        batch: &RecordBatch,
        projected_columns: &[&str],
    ) -> BoltResult<Self> {
        let schema = batch.schema();
        let indices = schema
            .fields()
            .iter()
            .enumerate()
            .filter(|(_, f)| projected_columns.iter().any(|&c| c == f.name().as_str()))
            .map(|(i, _)| i);
        Self::from_record_batch_indices_async(batch, indices)?.into_table()
    }

    /// Direct-index async upload returning a [`StagedGpuTable`] whose H2D
    /// transfers are still in flight on its pooled stream.
    pub(crate) fn from_record_batch_indices_async(
        batch: &RecordBatch,
        column_indices: impl IntoIterator<Item = usize>,
    ) -> BoltResult<StagedGpuTable> {
        let stream = CudaStream::null_or_default();
        let mut keepalive = PinnedKeepalive::new();
        let n_rows = batch.num_rows();
        let schema = batch.schema();
        let iter = column_indices.into_iter();
        let mut columns: Vec<GpuColumn> = Vec::with_capacity(iter.size_hint().0);
        for idx in iter {
            let field = schema.field(idx);
            let col = Self::upload_column_from_batch_on_stream(
                batch,
                field,
                idx,
                &stream,
                &mut keepalive,
            )?;
            columns.push(col);
        }
        Ok(StagedGpuTable {
            table: Self {
                n_rows,
                columns,
                last_uploaded_revision: 0,
            },
            keepalive,
            stream,
        })
    }

    /// Borrow the column with the given name, if present.
    pub fn column(&self, name: &str) -> Option<&GpuColumn> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// Device pointer for the named column, if present.
    pub fn device_ptr(&self, name: &str) -> Option<CUdeviceptr> {
        self.column(name).map(|c| c.device_ptr())
    }
}

/// Build a `Type` error for an Arrow downcast failure.
fn type_mismatch_err(arr: &dyn Array, expected: &str) -> BoltError {
    BoltError::Type(format!(
        "Arrow array dtype {:?} does not match expected {}",
        arr.data_type(),
        expected
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::builder::StringDictionaryBuilder;
    use arrow_array::types::Int32Type as ArrowInt32Type;
    use arrow_array::{DictionaryArray, Int32Array, StringArray};
    use arrow_buffer::{BooleanBuffer, NullBuffer};
    use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
    use std::sync::Arc;

    /// `pack_validity_from_arrow` round-trips an Arrow null buffer into the
    /// PV-stage-c packed-bits layout (lsb-first per byte). This is a pure-host
    /// test — no CUDA required.
    #[test]
    fn pack_validity_from_arrow_lsb_first() {
        // Rows: [valid, null, valid, valid, null, null, valid, valid, valid]
        //  bit:  [0=1,   1=0,  2=1,   3=1,   4=0,  5=0,  6=1,   7=1,   8=1]
        // byte 0 = 0b1100_1101 = 0xCD ; byte 1 = 0b0000_0001 = 0x01
        let bools = [true, false, true, true, false, false, true, true, true];
        let nb = NullBuffer::new(BooleanBuffer::from_iter(bools.iter().copied()));
        let packed = pack_validity_from_arrow(&nb, bools.len());
        assert_eq!(packed, vec![0xCDu8, 0x01u8]);
    }

    /// F6: a temporal upload with a MISMATCHED Arrow array must surface a clean
    /// `BoltError::Type` from the downcast (not a panic), before any device
    /// allocation. Passing an `Int32Array` where a `Date32Array` /
    /// `Timestamp*Array` is expected exercises the `type_mismatch_err` path.
    ///
    /// Pure-host: the downcast fails before `primitive_to_gpu`, so no CUDA
    /// context is needed.
    #[test]
    fn temporal_upload_type_mismatch_is_clean_error() {
        use crate::plan::logical_plan::TimeUnit;
        let placeholder = Int32Array::from(Vec::<i32>::new());
        for dtype in [
            DataType::Date32,
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        ] {
            match GpuColumn::upload("ts".to_string(), &placeholder, dtype) {
                Ok(_) => panic!("{dtype:?} upload of an Int32Array must fail the downcast"),
                Err(BoltError::Type(_)) => { /* expected clean downcast error */ }
                Err(other) => {
                    panic!("{dtype:?} downcast mismatch must be BoltError::Type, got: {other:?}")
                }
            }
        }
    }

    /// F6: GPU round-trip for Date32 — a `Date32Array` uploads to the i32
    /// storage variant (same device layout) while `GpuColumn::dtype` keeps the
    /// real `Date32` so downstream gather/download rebuilds the right Arrow
    /// type. Allocates on the device, so `gpu:`-ignored.
    #[test]
    #[ignore = "gpu:tier1 — GpuVec upload allocates on device"]
    fn date32_uploads_as_i32_storage_with_date_dtype() {
        use arrow_array::Date32Array;
        let _ctx = crate::cuda::CudaContext::new(0).expect("CUDA ctx");
        let arr = Date32Array::from(vec![19000i32, 19001, 19002]);
        let col = GpuColumn::upload("d".into(), &arr, DataType::Date32).expect("upload");
        assert!(matches!(col.dtype, DataType::Date32));
        // Storage reuses the I32 variant (no dedicated temporal enum variant).
        assert!(matches!(col.data, GpuColumnData::I32 { .. }));
    }

    /// F6: GPU round-trip for Timestamp — a `TimestampMicrosecondArray` uploads
    /// to the i64 storage variant; the dtype carries the unit/tz.
    #[test]
    #[ignore = "gpu:tier1 — GpuVec upload allocates on device"]
    fn timestamp_uploads_as_i64_storage_with_ts_dtype() {
        use crate::plan::logical_plan::TimeUnit;
        use arrow_array::TimestampMicrosecondArray;
        let _ctx = crate::cuda::CudaContext::new(0).expect("CUDA ctx");
        let arr = TimestampMicrosecondArray::from(vec![1_000i64, 2_000, 3_000]);
        let col = GpuColumn::upload(
            "ts".into(),
            &arr,
            DataType::Timestamp(TimeUnit::Microsecond, None),
        )
        .expect("upload");
        assert!(matches!(
            col.dtype,
            DataType::Timestamp(TimeUnit::Microsecond, None)
        ));
        assert!(matches!(col.data, GpuColumnData::I64 { .. }));
    }

    /// Stage 5 — registering a `DictionaryArray<i32, Utf8>` column produces
    /// the new `DictUtf8` GpuColumn variant rather than the engine-managed
    /// `Utf8` variant. The input dictionary is preserved verbatim.
    ///
    /// Ignored: GpuVec uploads require a CUDA device, so this test must be
    /// run with `cargo test ... -- --ignored` on a GPU host.
    #[test]
    #[ignore = "gpu:string"]
    fn dict_column_uploads_without_flattening() {
        // Make sure a CUDA context exists. Engine::new() initialises one.
        let _ctx = crate::cuda::CudaContext::new(0).expect("CUDA ctx");

        let dict_values = vec!["alpha", "bravo", "charlie", "delta", "echo"];
        let keys: Vec<i32> = vec![3, 1, 4, 1, 0, 2, 4, 0]; // 8 rows
        let dict_arr: DictionaryArray<Int32Type> = DictionaryArray::try_new(
            Int32Array::from(keys.clone()),
            Arc::new(StringArray::from(dict_values.clone())),
        )
        .unwrap();
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "region",
            ArrowDataType::Dictionary(
                Box::new(ArrowDataType::Int32),
                Box::new(ArrowDataType::Utf8),
            ),
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(dict_arr)]).unwrap();

        let table = GpuTable::from_record_batch(&batch).expect("GpuTable upload");
        assert_eq!(table.n_rows, keys.len());
        let col = table.column("region").expect("region column");
        // Plan dtype is still Utf8 — keeps planner / consumer reasoning
        // unified on string columns.
        assert!(matches!(col.dtype, DataType::Utf8));
        // Storage variant is the new DictUtf8 — input dictionary preserved.
        match &col.data {
            GpuColumnData::DictUtf8 { dict, .. } => {
                assert_eq!(
                    dict.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                    dict_values
                );
            }
            GpuColumnData::Utf8 { .. } => {
                panic!(
                    "Stage 5 contract: GpuTable must accept DictionaryArray natively, \
                     not silently flatten to the Utf8 variant"
                );
            }
            _ => panic!("expected DictUtf8 variant, got a different GpuColumnData"),
        }
        // `utf8_dictionary()` accessor returns the same dict (compat shim
        // for code that only knows the engine's `Utf8` variant).
        let dict = col.utf8_dictionary().expect("utf8_dictionary");
        assert_eq!(dict.len(), dict_values.len());
    }

    /// Stage 5 — plain `StringArray` columns continue to route through the
    /// engine's `Utf8` variant (backward compat). Storage layout differs
    /// from `DictUtf8` (slot-0 NULL reservation, dictionary owned by
    /// `DictionaryColumn`).
    #[test]
    #[ignore = "gpu:string"]
    fn plain_utf8_column_still_takes_utf8_variant() {
        let _ctx = crate::cuda::CudaContext::new(0).expect("CUDA ctx");

        let strings = vec!["alpha", "bravo", "charlie", "alpha"];
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "name",
            ArrowDataType::Utf8,
            false,
        )]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(strings.clone()))])
                .unwrap();

        let table = GpuTable::from_record_batch(&batch).expect("GpuTable upload");
        let col = table.column("name").expect("name column");
        assert!(matches!(col.dtype, DataType::Utf8));
        assert!(matches!(col.data, GpuColumnData::Utf8 { .. }));
    }

    /// Stage 6 — upload a `DictionaryArray<Int32, Utf8>` with NULLs and
    /// verify the resulting `DictUtf8` variant carries a validity bitmap.
    /// CUDA-dependent (uploads to the device).
    #[test]
    #[ignore = "gpu:string"]
    fn dict_utf8_with_nulls_propagates_validity() {
        let mut b: StringDictionaryBuilder<ArrowInt32Type> = StringDictionaryBuilder::new();
        b.append_value("a");
        b.append_null();
        b.append_value("b");
        b.append_value("a");
        b.append_null();
        let arr = b.finish();
        assert_eq!(arr.keys().null_count(), 2);

        let col = GpuColumn::upload_dict_utf8("c".into(), &arr).expect("upload");
        match &col.data {
            GpuColumnData::DictUtf8 {
                keys,
                dict,
                valid_mask,
            } => {
                assert_eq!(keys.len(), 5);
                assert_eq!(dict.as_slice(), &["a".to_string(), "b".to_string()]);
                let mask = valid_mask
                    .as_ref()
                    .expect("validity bitmap should be present when source has nulls");
                // 5 rows → 1 byte of bitmap.
                assert_eq!(mask.len(), 1);
            }
            other => panic!("expected DictUtf8, got {:?}", std::mem::discriminant(other)),
        }
        // device_ptr / validity_ptr surface the correct buffers.
        assert!(col.data.validity_ptr().is_some());
    }

    /// Stage 6 — a `DictionaryArray` with zero nulls uploads a `DictUtf8`
    /// whose `valid_mask` is `None`.
    #[test]
    #[ignore = "gpu:string"]
    fn dict_utf8_without_nulls_omits_validity() {
        let mut b: StringDictionaryBuilder<ArrowInt32Type> = StringDictionaryBuilder::new();
        b.append_value("x");
        b.append_value("y");
        b.append_value("x");
        let arr = b.finish();
        assert_eq!(arr.keys().null_count(), 0);

        let col = GpuColumn::upload_dict_utf8("c".into(), &arr).expect("upload");
        match &col.data {
            GpuColumnData::DictUtf8 { valid_mask, .. } => {
                assert!(valid_mask.is_none(), "no-nulls upload should omit validity");
            }
            _ => panic!("expected DictUtf8"),
        }
        assert!(col.data.validity_ptr().is_none());
    }

    /// Decimal128 NULL fix — host-only check that the mask-building helper
    /// (`pack_validity_from_arrow`, the same one the Decimal128 upload path
    /// uses) packs a `Decimal128Array`'s null buffer into the expected
    /// lsb-first bitmap. No CUDA required: we exercise only the pure
    /// mask-construction step, not the device upload.
    #[test]
    fn decimal128_null_buffer_packs_lsb_first() {
        // Rows: [10, NULL, 30, 40, NULL] (p=10, s=2).
        //  valid bits: [1, 0, 1, 1, 0]  → byte 0 = 0b0000_1101 = 0x0D.
        let arr = Decimal128Array::from(vec![Some(10i128), None, Some(30), Some(40), None])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let nb = arr.nulls().expect("array has nulls");
        let packed = pack_validity_from_arrow(nb, arr.len());
        assert_eq!(packed, vec![0x0Du8]);
    }

    /// Decimal128 NULL fix — GPU round-trip: a `Decimal128Array` containing a
    /// NULL must upload (carrying a `valid_mask`) and read back as NULL, not
    /// `0`. Requires a CUDA device, so it is ignored in host-only CI.
    #[test]
    #[ignore = "gpu:tier1"]
    fn decimal128_null_roundtrips_as_null() {
        let _ctx = crate::cuda::CudaContext::new(0).expect("CUDA ctx");

        let arr = Decimal128Array::from(vec![Some(123i128), None, Some(456)])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let col = GpuColumn::upload("d".into(), &arr, DataType::Decimal128(10, 2)).expect("upload");
        // The upload must carry a validity bitmap (source had a null).
        match &col.data {
            GpuColumnData::Decimal128 { valid_mask, .. } => {
                assert!(
                    valid_mask.is_some(),
                    "Decimal128 upload with a null must carry a valid_mask"
                );
            }
            _ => panic!("expected Decimal128 variant"),
        }
        assert!(col.data.validity_ptr().is_some());
    }

    /// Decimal128 NULL fix — a no-nulls `Decimal128Array` uploads with
    /// `valid_mask == None` (mirrors the DictUtf8 no-nulls contract).
    #[test]
    #[ignore = "gpu:tier1"]
    fn decimal128_without_nulls_omits_validity() {
        let _ctx = crate::cuda::CudaContext::new(0).expect("CUDA ctx");

        let arr = Decimal128Array::from(vec![1i128, 2, 3])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let col = GpuColumn::upload("d".into(), &arr, DataType::Decimal128(10, 2)).expect("upload");
        match &col.data {
            GpuColumnData::Decimal128 { valid_mask, .. } => {
                assert!(valid_mask.is_none(), "no-nulls upload should omit validity");
            }
            _ => panic!("expected Decimal128 variant"),
        }
        assert!(col.data.validity_ptr().is_none());
    }

    #[test]
    fn bit_unpack_lut_handles_arbitrary_lengths_and_offsets() {
        for len in [0usize, 1, 7, 8, 9, 63, 64, 65, 137] {
            let bools_a: Vec<bool> = (0..len + 13).map(|i| (i * 7 + 3) % 5 < 2).collect();
            let bools_b: Vec<bool> = (0..len + 13).map(|i| (i * 11 + 1) % 3 == 0).collect();
            let buf_a = arrow_buffer::BooleanBuffer::from(bools_a.clone());
            let buf_b = arrow_buffer::BooleanBuffer::from(bools_b.clone());
            for offset in [0usize, 1, 5, 13] {
                let sa = buf_a.slice(offset, len);
                let sb = buf_b.slice(offset, len);
                let mut out = vec![0xFFu8; len];
                unpack_boolean_buffer_into(&sa, &mut out);
                let expected: Vec<u8> = (0..len).map(|i| u8::from(bools_a[offset + i])).collect();
                assert_eq!(out, expected, "len={len} offset={offset}");

                let mut out_and = vec![0xFFu8; len];
                unpack_boolean_buffer_and_into(&sa, &sb, &mut out_and);
                let expected_and: Vec<u8> = (0..len)
                    .map(|i| u8::from(bools_a[offset + i] && bools_b[offset + i]))
                    .collect();
                assert_eq!(out_and, expected_and, "and len={len} offset={offset}");
            }
        }
    }

    #[test]
    fn active_encoder_guard_cleans_up_on_drop_and_unwind() {
        use std::sync::atomic::Ordering;
        let baseline = ACTIVE_ENCODERS.load(Ordering::Acquire);
        {
            let g1 = ActiveEncoderGuard::enter();
            assert!(g1.thread_budget() >= 1);
            let _g2 = ActiveEncoderGuard::enter();
            assert!(ACTIVE_ENCODERS.load(Ordering::Acquire) >= baseline + 2);
        }
        assert_eq!(ACTIVE_ENCODERS.load(Ordering::Acquire), baseline);

        // Unwinding must also decrement ACTIVE_ENCODERS via Drop.
        let res = std::panic::catch_unwind(|| {
            let _g = ActiveEncoderGuard::enter();
            panic!("simulated encoder panic");
        });
        assert!(res.is_err());
        assert_eq!(ACTIVE_ENCODERS.load(Ordering::Acquire), baseline);
    }

    const _: fn() = || {
        fn assert_send<T: Send>() {}
        assert_send::<GpuTable>();
    };
}
