// SPDX-License-Identifier: AGPL-3.0-only

//! Heterogenous owned device output column ([`DeviceCol`]) and its
//! download / staging helpers, lifted out of `exec::engine` (pure
//! reorganization; no behavior change).

use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array,
};

use crate::cuda::cuda_sys::CUdeviceptr;
use crate::cuda::dictionary::DictionaryColumn;
use crate::cuda::GpuVec;
use crate::error::{BoltError, BoltResult};
use crate::exec::launch::CudaStream;
use crate::plan::DataType;

/// Heterogenous owned device column. Keeps each `GpuVec<T>` alive past the kernel launch.
///
/// Used only for OUTPUT buffers in `execute_projection`. Input columns are
/// resolved through `GpuTable` (uploaded once at table-registration time) and
/// fed to kernels as raw `CUdeviceptr`s; the upload-from-Arrow path that used
/// to live here as `DeviceCol::upload` is gone — `GpuColumn::upload` in
/// `gpu_table.rs` is the single source of truth for host→device column
/// uploads. The historical `BoolNullable` and `Borrowed` variants and the
/// `utf8_dictionary` accessor went with it; both were only reachable through
/// `upload`.
pub(crate) enum DeviceCol {
    /// 32-bit signed integer column.
    I32(GpuVec<i32>),
    /// 64-bit signed integer column.
    I64(GpuVec<i64>),
    /// 32-bit float column.
    F32(GpuVec<f32>),
    /// 64-bit float column.
    F64(GpuVec<f64>),
    /// Bool stored as one byte per row (0 / 1). Used when the source Arrow
    /// array has no nulls.
    Bool(GpuVec<u8>),
    /// Utf8 stored as i32 dictionary indices; host dictionary lives alongside.
    Utf8(DictionaryColumn),
    /// sub-task B: 128-bit fixed-point output column. Stored as the
    /// same interleaved `[lo0, hi0, lo1, hi1, ...]` u64 buffer the input
    /// `GpuColumnData::Decimal128` uses, so the PTX `Op::Store128` can
    /// write 16 bytes per row at offset `tid * 16` with no per-row
    /// indirection. The plan-level `(precision, scale)` rides along so
    /// the download path can reattach them to the resulting
    /// `Decimal128Array`.
    Decimal128 {
        /// Interleaved 16-bytes-per-row output buffer (length `2 * n_rows`).
        values: GpuVec<u64>,
        /// Plan-level precision (digits of significance).
        precision: u8,
        /// Plan-level scale.
        scale: i8,
        /// Optional Arrow-LE packed validity bitmap on the device, one byte
        /// per 8 rows (lsb-first) — mirrors
        /// [`GpuColumnData::Decimal128`](crate::exec::gpu_table::GpuColumnData::Decimal128)'s
        /// `valid_mask`. For pure passthrough columns we copy the source
        /// column's mask so the download path can reconstruct NULL rows as
        /// NULL rather than `0`. `None` ⇒ all rows valid (no nulls on the
        /// source, or a freshly-allocated output buffer).
        valid_mask: Option<GpuVec<u8>>,
    },
}

impl DeviceCol {
    /// Allocate an uninitialized device column of `n` rows for kernels that
    /// overwrite every element `[0..n)` before any read.
    ///
    /// `Utf8` indices still zero-initialize as a safety floor.
    pub(crate) fn alloc_uninit(dtype: DataType, n: usize) -> BoltResult<Self> {
        match dtype {
            DataType::Int32 | DataType::Date32 => Ok(DeviceCol::I32(GpuVec::<i32>::uninit(n)?)),
            DataType::Int64 | DataType::Timestamp(_, _) => {
                Ok(DeviceCol::I64(GpuVec::<i64>::uninit(n)?))
            }
            DataType::Float32 => Ok(DeviceCol::F32(GpuVec::<f32>::uninit(n)?)),
            DataType::Float64 => Ok(DeviceCol::F64(GpuVec::<f64>::uninit(n)?)),
            DataType::Bool => Ok(DeviceCol::Bool(GpuVec::<u8>::uninit(n)?)),
            DataType::Utf8 => Ok(DeviceCol::Utf8(DictionaryColumn {
                dictionary: Vec::new(),
                indices: GpuVec::<i32>::zeros(n)?,
                n_rows: n,
            })),
            DataType::Decimal128(precision, scale) => Ok(DeviceCol::Decimal128 {
                values: GpuVec::<u64>::uninit(2 * n)?,
                precision,
                scale,
                valid_mask: None,
            }),
            DataType::Extended(t) => Err(BoltError::Type(format!(
                "{t}: extended types run on their storage type, not here"
            ))),
        }
    }

    /// Allocate a zero-initialised device column of `n` rows.
    ///
    /// Utf8 outputs allocate an empty dictionary; the engine must replace it
    /// with the source column's dictionary before download (today this only
    /// works for pure column-passthrough projections — `output_schema` field
    /// name matching an input column name).
    #[cfg(test)]
    pub(crate) fn alloc_zeros(dtype: DataType, n: usize) -> BoltResult<Self> {
        match dtype {
            // Date32 is `i32` days and Timestamp `i64` ticks on the device
            // (as in `GpuColumn`); the engine restores the logical type from
            // the output schema after download (`restore_temporal_types`).
            DataType::Int32 | DataType::Date32 => Ok(DeviceCol::I32(GpuVec::<i32>::zeros(n)?)),
            DataType::Int64 | DataType::Timestamp(_, _) => {
                Ok(DeviceCol::I64(GpuVec::<i64>::zeros(n)?))
            }
            DataType::Float32 => Ok(DeviceCol::F32(GpuVec::<f32>::zeros(n)?)),
            DataType::Float64 => Ok(DeviceCol::F64(GpuVec::<f64>::zeros(n)?)),
            DataType::Bool => Ok(DeviceCol::Bool(GpuVec::<u8>::zeros(n)?)),
            DataType::Utf8 => Ok(DeviceCol::Utf8(DictionaryColumn {
                dictionary: Vec::new(),
                indices: GpuVec::<i32>::zeros(n)?,
                n_rows: n,
            })),
            // sub-task B: allocate the interleaved [lo, hi] u64 buffer
            // (length `2 * n`) that `Op::Store128` writes into. Plan-level
            // `(precision, scale)` rides on the variant so the download path
            // can rebuild a `Decimal128Array` with the correct dtype.
            DataType::Decimal128(precision, scale) => Ok(DeviceCol::Decimal128 {
                values: GpuVec::<u64>::zeros(2 * n)?,
                precision,
                scale,
                // Freshly-allocated output buffer: no validity yet. A
                // passthrough column copies the source mask in after alloc
                // (see the output-allocation loop in `run_kernel`).
                valid_mask: None,
            }),
            DataType::Extended(t) => Err(BoltError::Type(format!(
                "{t}: extended types run on their storage type, not here"
            ))),
        }
    }

    /// Raw device pointer for kernel-parameter assembly.
    pub(crate) fn device_ptr(&self) -> CUdeviceptr {
        match self {
            DeviceCol::I32(v) => v.device_ptr(),
            DeviceCol::I64(v) => v.device_ptr(),
            DeviceCol::F32(v) => v.device_ptr(),
            DeviceCol::F64(v) => v.device_ptr(),
            DeviceCol::Bool(v) => v.device_ptr(),
            DeviceCol::Utf8(d) => d.indices.device_ptr(),
            // sub-task B: the interleaved [lo, hi] u64 buffer is
            // the column's single base pointer — PTX `Op::Store128`
            // computes per-row offsets as `tid * 16`.
            DeviceCol::Decimal128 { values, .. } => values.device_ptr(),
        }
    }

    /// Record `stream` as having launched a kernel against every device
    /// buffer this output column owns, so each buffer's `Drop` fences `stream`
    /// before its block is recycled to the pool.
    ///
    /// `execute_projection` assembles its kernel parameters by hand and drives
    /// a raw `cuLaunchKernel` off `device_ptr()` rather than through
    /// [`KernelArgs`](crate::exec::launch::KernelArgs)/`launch_1d`, so it does
    /// not get the central `tag_launch_stream` enforcement that the
    /// `launch_1d` / `launch_with_geometry` callers rely on (review finding
    /// V-1 / F10a). Calling this immediately after the launch restores the
    /// same `Drop`-fence invariant for the freshly-allocated output buffers:
    /// the launch stream is recorded in each buffer's `StreamSet` exactly as
    /// `KernelArgs::tag_launch_stream` would, so a buffer dropped while the
    /// kernel is still in flight fences the stream before recycling — even if
    /// a future edit removes a downstream `synchronize()`. Delegates to the
    /// public [`GpuVec::mark_stream_use`], the documented entry point for
    /// callers that bypass `KernelArgs`.
    pub(crate) fn mark_launch_stream(&self, stream: crate::cuda::CUstream) {
        match self {
            DeviceCol::I32(v) => v.mark_stream_use(stream),
            DeviceCol::I64(v) => v.mark_stream_use(stream),
            DeviceCol::F32(v) => v.mark_stream_use(stream),
            DeviceCol::F64(v) => v.mark_stream_use(stream),
            DeviceCol::Bool(v) => v.mark_stream_use(stream),
            DeviceCol::Utf8(d) => d.indices.mark_stream_use(stream),
            DeviceCol::Decimal128 {
                values, valid_mask, ..
            } => {
                values.mark_stream_use(stream);
                if let Some(mask) = valid_mask {
                    mask.mark_stream_use(stream);
                }
            }
        }
    }

    /// Install a dictionary on a Utf8 column (for output columns whose source dictionary
    /// the engine knows). No-op for non-Utf8 columns.
    pub(crate) fn set_utf8_dictionary(&mut self, dict: Vec<String>) {
        if let DeviceCol::Utf8(d) = self {
            d.dictionary = dict;
        }
    }

    /// Install a device-side validity bitmap on a Decimal128 output column
    /// (for pure passthrough projections whose source column carries one).
    /// No-op for non-Decimal128 columns or a `None` mask. Mirrors
    /// [`Self::set_utf8_dictionary`]'s passthrough plumbing.
    pub(crate) fn set_decimal128_valid_mask(&mut self, mask: Option<GpuVec<u8>>) {
        if let DeviceCol::Decimal128 { valid_mask, .. } = self {
            if mask.is_some() {
                *valid_mask = mask;
            }
        }
    }

    /// Enqueue async D2H into pooled pinned buffers for every column in `cols` on
    /// `stream`, synchronize ONCE, and wrap primitive buffers zero-copy into Arrow.
    pub(crate) fn download_all_pinned(
        cols: Vec<Self>,
        n_rows: usize,
        stream: &CudaStream,
    ) -> BoltResult<Vec<ArrayRef>> {
        enum Pending {
            I32(StagedDownload<i32>),
            I64(StagedDownload<i64>),
            F32(StagedDownload<f32>),
            F64(StagedDownload<f64>),
            Bool(StagedDownload<u8>),
            Utf8(DictionaryColumn),
            Decimal128 {
                staged: StagedDownload<u64>,
                precision: u8,
                scale: i8,
                valid_mask: Option<GpuVec<u8>>,
            },
        }
        let raw = stream.raw();
        let mut pending = Vec::with_capacity(cols.len());
        for col in cols {
            let p = match col {
                DeviceCol::I32(v) => Pending::I32(StagedDownload::<i32>::from_gpu(&v, raw)?),
                DeviceCol::I64(v) => Pending::I64(StagedDownload::<i64>::from_gpu(&v, raw)?),
                DeviceCol::F32(v) => Pending::F32(StagedDownload::<f32>::from_gpu(&v, raw)?),
                DeviceCol::F64(v) => Pending::F64(StagedDownload::<f64>::from_gpu(&v, raw)?),
                DeviceCol::Bool(v) => Pending::Bool(StagedDownload::<u8>::from_gpu(&v, raw)?),
                DeviceCol::Utf8(d) => Pending::Utf8(d),
                DeviceCol::Decimal128 {
                    values,
                    precision,
                    scale,
                    valid_mask,
                } => Pending::Decimal128 {
                    staged: StagedDownload::<u64>::from_gpu(&values, raw)?,
                    precision,
                    scale,
                    valid_mask,
                },
            };
            pending.push(p);
        }
        stream.synchronize()?;

        let mut out = Vec::with_capacity(pending.len());
        for p in pending {
            let arr: ArrayRef = match p {
                Pending::I32(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Int32Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::I64(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Int64Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::F32(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Float32Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::F64(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Float64Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::Bool(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    let mut builder = arrow_buffer::BooleanBufferBuilder::new(n_rows);
                    for &b in s.pinned.as_slice() {
                        builder.append(b != 0);
                    }
                    Arc::new(BooleanArray::new(builder.finish(), None))
                }
                Pending::Utf8(d) => Arc::new(d.to_string_array()?),
                Pending::Decimal128 {
                    staged,
                    precision,
                    scale,
                    valid_mask,
                } => {
                    check_len(staged.pinned.len(), 2 * n_rows)?;
                    let mask_bits = valid_mask.as_ref().map(|m| m.to_vec()).transpose()?;
                    let arr = decimal128_from_interleaved(
                        staged.pinned.as_slice(),
                        n_rows,
                        mask_bits.as_deref(),
                        precision,
                        scale,
                        "Decimal128 pinned download",
                    )?;
                    Arc::new(arr)
                }
            };
            out.push(arr);
        }
        Ok(out)
    }

    /// Fast-path pinned async D2H directly from resident `GpuColumnData` inputs
    /// for pure passthrough projections (no `alloc_zeros`, no copy kernel).
    ///
    /// Returns `Ok(None)` if any column has a device validity bitmap or uses a
    /// non-primitive layout (`Bool`, `Utf8`, `Decimal128`), letting the caller
    /// fall back to the standard projection path.
    pub(crate) fn download_passthrough_pinned(
        cols: &[(&crate::exec::gpu_table::GpuColumnData, DataType)],
        n_rows: usize,
        stream: &CudaStream,
    ) -> BoltResult<Option<Vec<ArrayRef>>> {
        use crate::exec::gpu_table::GpuColumnData;

        enum Pending {
            I32(StagedDownload<i32>),
            I64(StagedDownload<i64>),
            F32(StagedDownload<f32>),
            F64(StagedDownload<f64>),
        }

        let raw = stream.raw();
        let mut pending = Vec::with_capacity(cols.len());
        for (col, dtype) in cols {
            let p = match (col, dtype) {
                (
                    GpuColumnData::I32 {
                        values,
                        validity: None,
                    },
                    DataType::Int32 | DataType::Date32,
                ) => Pending::I32(StagedDownload::<i32>::from_gpu(values, raw)?),
                (
                    GpuColumnData::I64 {
                        values,
                        validity: None,
                    },
                    DataType::Int64 | DataType::Timestamp(_, _),
                ) => Pending::I64(StagedDownload::<i64>::from_gpu(values, raw)?),
                (
                    GpuColumnData::F32 {
                        values,
                        validity: None,
                    },
                    DataType::Float32,
                ) => Pending::F32(StagedDownload::<f32>::from_gpu(values, raw)?),
                (
                    GpuColumnData::F64 {
                        values,
                        validity: None,
                    },
                    DataType::Float64,
                ) => Pending::F64(StagedDownload::<f64>::from_gpu(values, raw)?),
                _ => return Ok(None),
            };
            pending.push(p);
        }
        stream.synchronize()?;

        let mut out = Vec::with_capacity(pending.len());
        for p in pending {
            let arr: ArrayRef = match p {
                Pending::I32(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Int32Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::I64(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Int64Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::F32(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Float32Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
                Pending::F64(s) => {
                    check_len(s.pinned.len(), n_rows)?;
                    Arc::new(Float64Array::new(s.pinned.into_arrow_scalar_buffer(), None))
                }
            };
            out.push(arr);
        }
        Ok(Some(out))
    }

    /// Pipelined chunked projection + async D2H overlap for large
    /// predicate-free queries (`n_rows >= 4_000_000`).
    ///
    /// Double-buffers `8M`-row device output chunks across two CUDA streams so
    /// kernel execution on chunk `k+1` overlaps with PCIe D2H DMA of chunk `k`
    /// directly into the final contiguous `PinnedHostBuffer<T>`. Returns
    /// `Ok(None)` if any input/output type is ineligible.
    pub(crate) fn execute_pipelined_pinned(
        function: &crate::jit::CudaFunction,
        base_input_ptrs: &[CUdeviceptr],
        kernel: &crate::plan::physical_plan::KernelSpec,
        n_rows: usize,
    ) -> BoltResult<Option<Vec<ArrayRef>>> {
        use std::ffi::c_void;
        use std::ptr;

        const CHUNK_ROWS: usize = 8 * 1024 * 1024;

        if kernel.predicate.is_some()
            || !kernel.input_has_validity.iter().all(|&b| !b)
            || n_rows == 0
        {
            return Ok(None);
        }

        let mut in_strides = Vec::with_capacity(kernel.inputs.len());
        for io in &kernel.inputs {
            if io.name.starts_with("__idx_") || io.name.starts_with("__rank_") {
                return Ok(None);
            }
            let stride = match io.dtype {
                DataType::Bool => 1usize,
                DataType::Int32 | DataType::Date32 | DataType::Float32 => 4usize,
                DataType::Int64 | DataType::Timestamp(_, _) | DataType::Float64 => 8usize,
                _ => return Ok(None),
            };
            in_strides.push(stride);
        }

        enum PinnedCol {
            I32(crate::cuda::PinnedHostBuffer<i32>),
            I64(crate::cuda::PinnedHostBuffer<i64>),
            F32(crate::cuda::PinnedHostBuffer<f32>),
            F64(crate::cuda::PinnedHostBuffer<f64>),
        }

        let mut pinned = Vec::with_capacity(kernel.outputs.len());
        for io in &kernel.outputs {
            let p = match io.dtype {
                DataType::Int32 | DataType::Date32 => {
                    PinnedCol::I32(crate::cuda::PinnedHostBuffer::<i32>::new(n_rows)?)
                }
                DataType::Int64 | DataType::Timestamp(_, _) => {
                    PinnedCol::I64(crate::cuda::PinnedHostBuffer::<i64>::new(n_rows)?)
                }
                DataType::Float32 => {
                    PinnedCol::F32(crate::cuda::PinnedHostBuffer::<f32>::new(n_rows)?)
                }
                DataType::Float64 => {
                    PinnedCol::F64(crate::cuda::PinnedHostBuffer::<f64>::new(n_rows)?)
                }
                _ => return Ok(None),
            };
            pinned.push(p);
        }

        let chunk_cap = CHUNK_ROWS.min(n_rows);
        let mut slot_cols = [
            Vec::with_capacity(kernel.outputs.len()),
            Vec::with_capacity(kernel.outputs.len()),
        ];
        for io in &kernel.outputs {
            slot_cols[0].push(Self::alloc_uninit(io.dtype, chunk_cap)?);
            slot_cols[1].push(Self::alloc_uninit(io.dtype, chunk_cap)?);
        }

        let streams = [CudaStream::null_or_default(), CudaStream::null_or_default()];
        let mut device_ptrs: Vec<CUdeviceptr> =
            vec![0; base_input_ptrs.len() + kernel.outputs.len()];

        for (chunk_idx, chunk_start) in (0..n_rows).step_by(chunk_cap).enumerate() {
            let chunk_len = (n_rows - chunk_start).min(chunk_cap);
            let slot = chunk_idx & 1;
            if chunk_idx >= 2 {
                streams[slot].synchronize()?;
            }

            for (i, &base) in base_input_ptrs.iter().enumerate() {
                device_ptrs[i] = base + (chunk_start * in_strides[i]) as u64;
            }
            for (j, col) in slot_cols[slot].iter().enumerate() {
                device_ptrs[base_input_ptrs.len() + j] = col.device_ptr();
            }

            let mut chunk_len_u32 = u32::try_from(chunk_len).map_err(|_| {
                BoltError::Plan(format!("chunk row count {chunk_len} exceeds u32::MAX"))
            })?;
            let mut kernel_params: Vec<*mut c_void> = Vec::with_capacity(device_ptrs.len() + 1);
            for p in device_ptrs.iter_mut() {
                kernel_params.push(p as *mut CUdeviceptr as *mut c_void);
            }
            kernel_params.push(&mut chunk_len_u32 as *mut u32 as *mut c_void);

            let raw_stream = streams[slot].raw();
            let grid_x = chunk_len_u32.div_ceil(256).max(1);
            unsafe {
                crate::cuda::cuda_sys::check(crate::cuda::cuda_sys::cuLaunchKernel(
                    function.raw(),
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    raw_stream,
                    kernel_params.as_mut_ptr(),
                    ptr::null_mut(),
                ))?;
            }
            crate::metrics::metrics().inc(crate::metrics::Counter::GpuLaunchesTotal);

            for (j, col) in slot_cols[slot].iter().enumerate() {
                col.mark_launch_stream(raw_stream);
                let src = col.device_ptr();
                match &mut pinned[j] {
                    PinnedCol::I32(p) => {
                        p.mark_stream_use(raw_stream);
                        unsafe {
                            crate::cuda::cuda_sys::memcpy_d2h_async(
                                p.as_mut_ptr().add(chunk_start),
                                src,
                                chunk_len,
                                raw_stream,
                            )?;
                        }
                    }
                    PinnedCol::I64(p) => {
                        p.mark_stream_use(raw_stream);
                        unsafe {
                            crate::cuda::cuda_sys::memcpy_d2h_async(
                                p.as_mut_ptr().add(chunk_start),
                                src,
                                chunk_len,
                                raw_stream,
                            )?;
                        }
                    }
                    PinnedCol::F32(p) => {
                        p.mark_stream_use(raw_stream);
                        unsafe {
                            crate::cuda::cuda_sys::memcpy_d2h_async(
                                p.as_mut_ptr().add(chunk_start),
                                src,
                                chunk_len,
                                raw_stream,
                            )?;
                        }
                    }
                    PinnedCol::F64(p) => {
                        p.mark_stream_use(raw_stream);
                        unsafe {
                            crate::cuda::cuda_sys::memcpy_d2h_async(
                                p.as_mut_ptr().add(chunk_start),
                                src,
                                chunk_len,
                                raw_stream,
                            )?;
                        }
                    }
                }
            }
        }

        streams[0].synchronize()?;
        streams[1].synchronize()?;

        let mut out = Vec::with_capacity(pinned.len());
        for p in pinned {
            let arr: ArrayRef = match p {
                PinnedCol::I32(b) => {
                    check_len(b.len(), n_rows)?;
                    Arc::new(Int32Array::new(b.into_arrow_scalar_buffer(), None))
                }
                PinnedCol::I64(b) => {
                    check_len(b.len(), n_rows)?;
                    Arc::new(Int64Array::new(b.into_arrow_scalar_buffer(), None))
                }
                PinnedCol::F32(b) => {
                    check_len(b.len(), n_rows)?;
                    Arc::new(Float32Array::new(b.into_arrow_scalar_buffer(), None))
                }
                PinnedCol::F64(b) => {
                    check_len(b.len(), n_rows)?;
                    Arc::new(Float64Array::new(b.into_arrow_scalar_buffer(), None))
                }
            };
            out.push(arr);
        }
        Ok(Some(out))
    }
}

/// Tiny invariant check used by the pinned-download path: every
/// `DeviceCol` output buffer is sized at allocation time to `n_rows`, so
/// a length mismatch on download is a bug, not a runtime condition.
pub(crate) fn check_len(have: usize, want: usize) -> BoltResult<()> {
    if have != want {
        return Err(BoltError::Other(format!(
            "internal: device buffer length {} did not match expected {}",
            have, want
        )));
    }
    Ok(())
}

/// Decimal128 NULL fix — shared reassembly used by BOTH download sites
/// (`DeviceCol::download` and `DeviceCol::download_pinned`) so they cannot
/// drift. Reconstruct each row's `i128` from the interleaved `[lo, hi]` u64
/// pair, then attach Arrow validity from the (optional, lsb-first packed)
/// `mask_bits`: a row whose validity bit is 0 becomes an Arrow NULL rather
/// than the zeroed bit-pattern it was stored as. `mask_bits == None` ⇒ every
/// row is valid (non-null source), preserving the original non-null
/// behaviour byte-for-byte.
///
/// `host` must be `2 * n_rows` u64s (already length-checked by callers).
fn decimal128_from_interleaved(
    host: &[u64],
    n_rows: usize,
    mask_bits: Option<&[u8]>,
    precision: u8,
    scale: i8,
    ctx: &str,
) -> BoltResult<Decimal128Array> {
    let mut vals: Vec<i128> = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let lo = host[2 * row];
        let hi = host[2 * row + 1];
        vals.push(((lo as u128) | ((hi as u128) << 64)) as i128);
    }
    let nulls = mask_bits.and_then(|b| {
        let mut nb = arrow_buffer::NullBufferBuilder::new(n_rows);
        for row in 0..n_rows {
            // lsb-first packed bitmap: bit `row % 8` of byte `row / 8`.
            let byte = b.get(row / 8).copied().unwrap_or(0);
            nb.append((byte >> (row % 8)) & 1 == 1);
        }
        nb.finish()
    });
    Decimal128Array::new(vals.into(), nulls)
        .with_precision_and_scale(precision, scale)
        .map_err(|e| {
            BoltError::Type(format!(
                "{ctx}: precision/scale ({precision}, {scale}) rejected by Arrow: {e}"
            ))
        })
}

/// Stage-3 D2H staging buffer: async-copies a `GpuVec<T>` into a
/// page-locked host buffer on a caller-supplied stream, synchronises
/// once, and produces a regular `Vec<T>` for Arrow consumption.
///
/// Why a separate type vs. an inline call? Arrow array constructors
/// (`Int32Array::from(Vec<i32>)`) want owned `Vec`s with the standard
/// allocator — they will NOT accept a `PinnedHostBuffer` as a
/// zero-copy backing buffer (the lifecycle is incompatible: pinned
/// memory must be released via `cuMemFreeHost`, while Arrow buffers
/// release through the global allocator). So the pinned hop is purely
/// to get a true DMA without staging through a kernel-managed bounce
/// buffer; the final `.to_vec()` is the one host-host copy we keep.
///
/// Usage:
///
/// ```ignore
/// let staged = StagedDownload::from_gpu(&gpu_vec, stream.raw())?;
/// stream.synchronize()?;
/// let arrow_vec: Vec<i32> = staged.into_vec();
/// ```
struct StagedDownload<T: bytemuck::Pod> {
    pinned: crate::cuda::PinnedHostBuffer<T>,
}

impl<T: bytemuck::Pod> StagedDownload<T> {
    /// Enqueue an async D2H from `v` into a fresh pinned host buffer on
    /// `stream`. The caller MUST synchronize `stream` before borrowing the
    /// pinned slice.
    fn from_gpu(v: &GpuVec<T>, stream: crate::cuda::CUstream) -> BoltResult<Self> {
        let pinned = v.to_pinned_async(stream)?;
        Ok(Self { pinned })
    }
}

#[cfg(test)]
mod tests {
    //! Host-only tests for the Decimal128 download reassembly + the
    //! length-mismatch guard. None of these touch CUDA: the device-buffer
    //! download is split so the i128 reconstruction + validity decode live
    //! in `decimal128_from_interleaved`, a pure function over `&[u64]` /
    //! `Option<&[u8]>` that we exercise directly. (`copy_back` and the
    //! `GpuVec` variants require a live device and are covered elsewhere.)

    use super::*;
    use arrow_array::Array;

    /// Build the interleaved `[lo0, hi0, lo1, hi1, ...]` u64 buffer from a
    /// slice of i128 row values (matching what `Op::Store128` writes).
    fn interleave(rows: &[i128]) -> Vec<u64> {
        let mut out = Vec::with_capacity(rows.len() * 2);
        for &v in rows {
            let bits = v as u128;
            out.push(bits as u64); // lo
            out.push((bits >> 64) as u64); // hi
        }
        out
    }

    /// Pack a per-row validity bool slice into the Arrow-LE lsb-first bitmap
    /// (one bit per row, bit `row % 8` of byte `row / 8`).
    fn pack_mask(valid: &[bool]) -> Vec<u8> {
        let mut bytes = vec![0u8; valid.len().div_ceil(8)];
        for (row, &v) in valid.iter().enumerate() {
            if v {
                bytes[row / 8] |= 1 << (row % 8);
            }
        }
        bytes
    }

    /// Round-trip a handful of positive values with no validity mask: every
    /// row is valid and reconstructs to its original i128.
    #[test]
    fn positive_values_round_trip() {
        let rows = [0i128, 1, 42, 1_000_000_000_000i128];
        let host = interleave(&rows);
        let arr = decimal128_from_interleaved(&host, rows.len(), None, 38, 0, "test").unwrap();
        assert_eq!(arr.len(), rows.len());
        assert_eq!(arr.null_count(), 0);
        for (i, &want) in rows.iter().enumerate() {
            assert_eq!(arr.value(i), want, "row {i}");
        }
    }

    /// The sign-preservation guard: a NEGATIVE i128 packs its sign bits into
    /// the high u64 half; reconstructing via `lo | (hi << 64)` then `as i128`
    /// must recover the original negative value, not a huge positive one.
    #[test]
    fn negative_values_preserve_sign() {
        let rows = [-1i128, -42, i128::MIN, -170_141_183_460_469_231_731i128];
        let host = interleave(&rows);
        let arr = decimal128_from_interleaved(&host, rows.len(), None, 38, 0, "test").unwrap();
        for (i, &want) in rows.iter().enumerate() {
            assert_eq!(arr.value(i), want, "negative row {i} must keep its sign");
        }
    }

    /// Validity decode: a row whose validity bit is 0 must become an Arrow
    /// NULL — NOT `Some(0)`. This is the Decimal128 NULL fix: a zeroed
    /// bit-pattern for a null row must not surface as the value 0.
    #[test]
    fn zero_validity_bit_yields_null_not_zero() {
        // Row 1 is null but its stored bit-pattern is 0 (the same bits a
        // legitimate 0 would have) — only the mask distinguishes them.
        let rows = [7i128, 0, 9];
        let host = interleave(&rows);
        let mask = pack_mask(&[true, false, true]);
        let arr =
            decimal128_from_interleaved(&host, rows.len(), Some(&mask), 10, 2, "test").unwrap();
        assert_eq!(arr.null_count(), 1);
        assert!(arr.is_valid(0));
        assert_eq!(arr.value(0), 7);
        assert!(arr.is_null(1), "row 1 must be NULL, not Some(0)");
        assert!(arr.is_valid(2));
        assert_eq!(arr.value(2), 9);
    }

    /// A non-null value that happens to be 0 stays `Some(0)` when its
    /// validity bit is set — the complement of the test above, confirming
    /// the mask (not the value) drives nullness.
    #[test]
    fn zero_value_with_valid_bit_is_some_zero() {
        let rows = [0i128];
        let host = interleave(&rows);
        let mask = pack_mask(&[true]);
        let arr = decimal128_from_interleaved(&host, 1, Some(&mask), 10, 2, "test").unwrap();
        assert_eq!(arr.null_count(), 0);
        assert!(arr.is_valid(0));
        assert_eq!(arr.value(0), 0);
    }

    /// A validity mask shorter than `n_rows` (or absent bytes) decodes the
    /// missing rows as NULL via the `unwrap_or(0)` byte fallback — defensive
    /// against an under-sized mask rather than panicking.
    #[test]
    fn short_mask_treats_missing_rows_as_null() {
        let rows = [1i128, 2, 3];
        let host = interleave(&rows);
        // Mask covers only row 0 (one byte, bit 0 set) — rows 1 & 2 read a
        // missing byte => 0 => NULL.
        let mask = vec![0b0000_0001u8];
        let arr =
            decimal128_from_interleaved(&host, rows.len(), Some(&mask), 10, 0, "test").unwrap();
        assert!(arr.is_valid(0));
        assert!(arr.is_null(1));
        assert!(arr.is_null(2));
    }

    /// `with_precision_and_scale` rejects an out-of-range precision; the
    /// helper surfaces that as a `BoltError::Type` carrying the supplied
    /// context string rather than panicking.
    #[test]
    fn invalid_precision_is_a_typed_error() {
        let rows = [1i128];
        let host = interleave(&rows);
        // precision 0 is invalid for Arrow Decimal128 (must be 1..=38).
        let err = decimal128_from_interleaved(&host, 1, None, 0, 0, "ctx-marker")
            .expect_err("precision 0 must be rejected");
        match err {
            BoltError::Type(msg) => assert!(
                msg.contains("ctx-marker"),
                "error must carry the caller's context string, got: {msg}"
            ),
            other => panic!("expected BoltError::Type, got {other:?}"),
        }
    }

    /// `check_len` is the pinned-download invariant guard: equal lengths pass,
    /// a mismatch returns an `Err` (it is a bug, not a runtime condition).
    #[test]
    fn check_len_passes_on_match_errors_on_mismatch() {
        assert!(check_len(4, 4).is_ok());
        assert!(check_len(0, 0).is_ok());
        let err = check_len(3, 4).expect_err("mismatched lengths must error");
        match err {
            BoltError::Other(msg) => {
                assert!(msg.contains('3') && msg.contains('4'), "msg: {msg}");
            }
            other => panic!("expected BoltError::Other, got {other:?}"),
        }
    }
}
