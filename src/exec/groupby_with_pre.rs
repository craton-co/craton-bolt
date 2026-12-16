// SPDX-License-Identifier: AGPL-3.0-only

//! Fused pre-projection + GROUP BY aggregate execution.
//!
//! Runs the GPU pre-projection kernel (and optional predicate-only mask kernel)
//! from [`KernelSpec`], compacts surviving rows into an Arrow [`RecordBatch`]
//! preserving per-column validity bitmaps, and delegates the grouped reduction
//! to [`crate::exec::groupby::execute_groupby`].
//!
//! Delegating the post-pre stage to [`execute_groupby`](crate::exec::groupby::execute_groupby)
//! gives `pre = Some(_)` queries full feature parity with bare-column `GROUP BY`:
//!
//! - Single-column and lossless 2-column 64-bit packed keys (`Int32`, `Int64`,
//!   `Float32`, `Float64`, `Bool`, `Date32`, `Timestamp`), including all Tier-1
//!   shared-memory and Tier-2 hash-partitioned GPU fast paths.
//! - Wide composite keys (`> 64` bits or `3+` columns, plus `Decimal128`) via
//!   [`crate::exec::groupby_wide::execute_groupby_wide`].
//! - Sentinel-free fallback via [`crate::exec::groupby_valid::execute_groupby_valid`]
//!   when packed keys collide with `I64_EMPTY_SENTINEL` (`i64::MIN`, e.g.
//!   `(i32::MIN, 0)` or `-0.0`) or `NULL_GROUP_KEY` (`i64::MAX`).
//! - Checked `SUM(Int64)` overflow, grouped `Decimal128` `SUM`/`MIN`/`MAX`,
//!   float `MIN`/`MAX` CAS atomics, temporal `MIN`/`MAX`, and `VAR_*`/`STDDEV_*`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array,
    Int32Array, Int64Array, RecordBatch, RecordBatchOptions, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray,
};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use bytemuck::Pod;

use crate::cuda::buffer::primitive_to_gpu;
use crate::cuda::cuda_sys::{self, CUdeviceptr};
use crate::cuda::GpuVec;
use crate::error::{BoltError, BoltResult};
use crate::exec::expr_agg;
use crate::exec::gpu_table::GpuTable;
use crate::exec::groupby::{identity_f32, identity_f64};
use crate::exec::groupby_common::{
    build_key_arrays_from_keys, build_output_arrow_schema, device_bounds_i32_ptr,
    device_bounds_i64_ptr, identity_i32, identity_i64, next_pow2, pack_array, KeyComponent,
    Scalars,
};
use crate::exec::launch::{grid_x_for, CudaStream};
use crate::exec::module_cache;
use crate::exec::n_rows_to_u32;
use crate::jit::agg_kernels::ReduceOp;
use crate::jit::compile_ptx;
use crate::jit::hash_kernels::{packed_validity_word_count, I64_EMPTY_SENTINEL};
use crate::jit::ptx_gen::{
    compile_direct_compact_512_kernel, compile_direct_groupby_kernel_encoded,
    compile_direct_reduce_512_kernel, compile_direct_unpack_kernel,
    compile_fused_groupby_kernel_encoded, compile_fused_groupby_part_count_kernel,
    compile_fused_groupby_part_reduce_compact_kernel, compile_fused_groupby_part_scatter_kernel,
    compile_gather_sorted_acc_kernel, compile_hash_unpack_kernel, compile_minmax_i32_kernel,
    compile_prefix_sum_kernel, compile_radix256_hist_kernel, compile_radix256_scan16k_kernel,
    compile_radix256_scatter_kernel, compile_radix_count_kernel, compile_radix_scatter_kernel,
    compile_radix_tile_agg_kernel, output_input_dependencies, output_nullable_input_deps,
    supports_fused_partitioned_aggs, FusedGroupAgg, FusedGroupKey, FusedPartMode,
    DIRECT_PART_BUCKET_SIZE, DIRECT_PART_NUM_BUCKETS, FUSED_GROUPBY_BLOCK_SIZE,
    FUSED_PART_BLOCK_GROUPS, FUSED_PART_BLOCK_THREADS, FUSED_PART_NUM_PARTITIONS, RADIX256_BLOCKS,
    RADIX256_THREADS,
};
use crate::plan::logical_plan::{AggregateExpr, BinaryOp, DataType, Expr, Literal, TimeUnit};
use crate::plan::physical_plan::{AggregateSpec, ColumnIO, KernelSpec, Op, PhysicalPlan, Reg};

/// PTX entry-point name for the pre-projection kernel.
const PRE_KERNEL_ENTRY: &str = "bolt_pre_kernel";

/// PTX entry-point name for the predicate-only kernel that materialises the mask.
const PRE_PREDICATE_ENTRY: &str = "bolt_pre_predicate";

/// Threads per block for the pre-projection / predicate launches.
const PRE_BLOCK_SIZE: u32 = 256;

/// PV-stage-e: observability counter — increments once per agg launch that
/// dispatches through the native `_with_validity` GPU kernel path during a
/// `groupby_with_pre` execution. Forwarded from
/// [`crate::exec::groupby::NATIVE_VALIDITY_LAUNCHES`].
#[doc(hidden)]
pub static NATIVE_VALIDITY_LAUNCHES: AtomicUsize = AtomicUsize::new(0);

/// Execute an `Aggregate` plan that has BOTH a `pre` kernel AND a non-empty
/// `group_by`.
pub fn execute_groupby_with_pre(
    plan: &PhysicalPlan,
    table_batch: &RecordBatch,
) -> BoltResult<RecordBatch> {
    let (table, pre, aggregate) = match plan {
        PhysicalPlan::Aggregate {
            table,
            pre,
            aggregate,
        } => (table, pre, aggregate),
        other => {
            return Err(BoltError::Other(format!(
                "execute_groupby_with_pre: expected Aggregate plan, got {:?}",
                std::mem::discriminant(other)
            )))
        }
    };

    let pre_spec = pre.as_ref().ok_or_else(|| {
        BoltError::Other("execute_groupby_with_pre: pre kernel is None; use execute_groupby".into())
    })?;

    if aggregate.group_by.is_empty() {
        return Err(BoltError::Other(
            "execute_groupby_with_pre: aggregate has no GROUP BY columns; \
             use execute_aggregate_with_pre"
                .into(),
        ));
    }

    if let Some(batch) = try_execute_fused_host_batch(pre_spec, aggregate, table_batch)? {
        return Ok(batch);
    }

    let (rewritten_plan, pre_batch) =
        materialize_pre_stage_batch(table, pre_spec, aggregate, table_batch)?;

    let before = crate::exec::groupby::NATIVE_VALIDITY_LAUNCHES.load(Ordering::Relaxed);
    let res = crate::exec::groupby::execute_groupby(&rewritten_plan, &pre_batch);
    let after = crate::exec::groupby::NATIVE_VALIDITY_LAUNCHES.load(Ordering::Relaxed);
    if after > before {
        NATIVE_VALIDITY_LAUNCHES.fetch_add(after - before, Ordering::Relaxed);
    }
    res
}

const RES_FILL_B64: &str = "bolt_res_fill_b64";
const RES_FILL_B32: &str = "bolt_res_fill_b32";
const RES_FILL_DEC_MINMAX: &str = "bolt_res_fill_dec_minmax";
const RES_BITSET_COUNTS: &str = "bolt_bitset_block_counts";
const RES_UNPACK_BITS: &str = "bolt_res_unpack_bits";
const RES_BLOCK_SCAN: &str = "bolt_bitset_block_scan";
const RES_U32_SCAN_BLOCKS: &str = "bolt_u32_scan_blocks";
const RES_U32_ADD_BASES: &str = "bolt_u32_add_bases";

fn resident_groupby_ptx() -> String {
    format!(
        r#".version 7.5
.target sm_70
.address_size 64

.visible .entry {RES_FILL_B64}(.param .u64 p_dst, .param .b64 p_val, .param .u32 p_n)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<5>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_n];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 ret;
    ld.param.u64 %rd0, [p_dst];
    ld.param.b64 %rd1, [p_val];
    cvta.to.global.u64 %rd0, %rd0;
    mul.wide.u32 %rd2, %r3, 8;
    add.u64 %rd3, %rd0, %rd2;
    st.global.b64 [%rd3], %rd1;
    ret;
}}

.visible .entry {RES_FILL_B32}(.param .u64 p_dst, .param .b32 p_val, .param .u32 p_n)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_n];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 ret;
    ld.param.u64 %rd0, [p_dst];
    ld.param.b32 %r5, [p_val];
    cvta.to.global.u64 %rd0, %rd0;
    mul.wide.u32 %rd1, %r3, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.b32 [%rd2], %r5;
    ret;
}}

.visible .entry {RES_FILL_DEC_MINMAX}(.param .u64 p_dst, .param .b64 p_lo, .param .b64 p_hi, .param .u32 p_n)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_n];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 ret;
    ld.param.u64 %rd0, [p_dst];
    ld.param.b64 %rd1, [p_lo];
    ld.param.b64 %rd2, [p_hi];
    cvta.to.global.u64 %rd0, %rd0;
    mul.wide.u32 %rd3, %r3, 24;
    add.u64 %rd4, %rd0, %rd3;
    st.global.b64 [%rd4], %rd1;
    st.global.b64 [%rd4+8], %rd2;
    mov.u64 %rd5, 0;
    st.global.u64 [%rd4+16], %rd5;
    ret;
}}

.visible .entry {RES_BITSET_COUNTS}(
    .param .u64 p_bits,
    .param .u64 p_word_offs,
    .param .u64 p_block_totals,
    .param .u32 p_n_words
)
{{
    .shared .align 4 .b8 s_scan[1024];
    .reg .pred %p<5>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<13>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    shl.b32 %r2, %r1, 8;
    add.u32 %r3, %r2, %r0;
    ld.param.u64 %rd0, [p_bits];
    ld.param.u64 %rd1, [p_word_offs];
    ld.param.u64 %rd2, [p_block_totals];
    ld.param.u32 %r4, [p_n_words];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r5, 0;
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra LOAD_DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.nc.u32 %r6, [%rd4];
    popc.b32 %r5, %r6;
LOAD_DONE:
    mov.u64 %rd8, s_scan;
    mul.wide.u32 %rd9, %r0, 4;
    add.u64 %rd10, %rd8, %rd9;
    mov.u32 %r8, %r5;
    st.shared.u32 [%rd10], %r8;
    bar.sync 0;

    mov.u32 %r9, 1;
SCAN_STEP:
    mov.u32 %r10, 0;
    setp.ge.u32 %p1, %r0, %r9;
    @!%p1 bra SCAN_BAR;
    sub.u32 %r11, %r0, %r9;
    mul.wide.u32 %rd11, %r11, 4;
    add.u64 %rd12, %rd8, %rd11;
    ld.shared.u32 %r10, [%rd12];
SCAN_BAR:
    bar.sync 0;
    add.u32 %r8, %r8, %r10;
    st.shared.u32 [%rd10], %r8;
    bar.sync 0;
    shl.b32 %r9, %r9, 1;
    setp.lt.u32 %p2, %r9, 256;
    @%p2 bra SCAN_STEP;

    @%p0 bra WRITE_BLK;
    sub.u32 %r12, %r8, %r5;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd1, %rd5;
    st.global.u32 [%rd6], %r12;
WRITE_BLK:
    setp.ne.u32 %p3, %r0, 255;
    @%p3 ret;
    mul.wide.u32 %rd7, %r1, 4;
    add.u64 %rd7, %rd2, %rd7;
    st.global.u32 [%rd7], %r8;
    ret;
}}

.visible .entry {RES_UNPACK_BITS}(.param .u64 p_src, .param .u64 p_dst, .param .u32 p_n)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<5>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_n];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 ret;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    shr.u32 %r5, %r3, 3;
    and.b32 %r6, %r3, 7;
    mul.wide.u32 %rd2, %r5, 1;
    add.u64 %rd3, %rd0, %rd2;
    ld.global.nc.u8 %r7, [%rd3];
    shr.u32 %r7, %r7, %r6;
    and.b32 %r7, %r7, 1;
    mul.wide.u32 %rd4, %r3, 1;
    add.u64 %rd4, %rd1, %rd4;
    st.global.u8 [%rd4], %r7;
    ret;
}}

.visible .entry {RES_BLOCK_SCAN}(
    .param .u64 p_in,
    .param .u64 p_bases,
    .param .u64 p_total,
    .param .u32 p_n
)
{{
    .shared .align 4 .b8 s_scan[4096];
    .reg .pred %p<5>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<10>;

    mov.u32 %r0, %tid.x;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_bases];
    ld.param.u64 %rd2, [p_total];
    ld.param.u32 %r1, [p_n];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;

    mov.u32 %r2, 0;
    setp.ge.u32 %p0, %r0, %r1;
    @%p0 bra BSCAN_LOAD_DONE;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.u32 %r2, [%rd4];
BSCAN_LOAD_DONE:
    mov.u64 %rd5, s_scan;
    mul.wide.u32 %rd6, %r0, 4;
    add.u64 %rd7, %rd5, %rd6;
    mov.u32 %r3, %r2;
    st.shared.u32 [%rd7], %r3;
    bar.sync 0;

    mov.u32 %r4, 1;
BSCAN_STEP:
    mov.u32 %r5, 0;
    setp.ge.u32 %p1, %r0, %r4;
    @!%p1 bra BSCAN_BAR;
    sub.u32 %r6, %r0, %r4;
    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd9, %rd5, %rd8;
    ld.shared.u32 %r5, [%rd9];
BSCAN_BAR:
    bar.sync 0;
    add.u32 %r3, %r3, %r5;
    st.shared.u32 [%rd7], %r3;
    bar.sync 0;
    shl.b32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, 1024;
    @%p2 bra BSCAN_STEP;

    @%p0 bra BSCAN_TOTAL;
    sub.u32 %r7, %r3, %r2;
    mul.wide.u32 %rd3, %r0, 4;
    add.u64 %rd4, %rd1, %rd3;
    st.global.u32 [%rd4], %r7;
BSCAN_TOTAL:
    setp.ne.u32 %p3, %r0, 1023;
    @%p3 ret;
    setp.eq.u64 %p4, %rd2, 0;
    @%p4 ret;
    cvta.to.global.u64 %rd2, %rd2;
    st.global.u32 [%rd2], %r3;
    ret;
}}

.visible .entry {RES_U32_SCAN_BLOCKS}(
    .param .u64 p_in,
    .param .u64 p_excl,
    .param .u64 p_block_totals,
    .param .u32 p_n
)
{{
    .shared .align 4 .b8 s_scan[1024];
    .reg .pred %p<5>;
    .reg .b32 %r<13>;
    .reg .b64 %rd<13>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    shl.b32 %r2, %r1, 8;
    add.u32 %r3, %r2, %r0;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_excl];
    ld.param.u64 %rd2, [p_block_totals];
    ld.param.u32 %r4, [p_n];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;

    mov.u32 %r5, 0;
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra USCAN_LOAD_DONE;
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd0, %rd3;
    ld.global.u32 %r5, [%rd4];
USCAN_LOAD_DONE:
    mov.u64 %rd8, s_scan;
    mul.wide.u32 %rd9, %r0, 4;
    add.u64 %rd10, %rd8, %rd9;
    mov.u32 %r8, %r5;
    st.shared.u32 [%rd10], %r8;
    bar.sync 0;

    mov.u32 %r9, 1;
USCAN_STEP:
    mov.u32 %r10, 0;
    setp.ge.u32 %p1, %r0, %r9;
    @!%p1 bra USCAN_BAR;
    sub.u32 %r11, %r0, %r9;
    mul.wide.u32 %rd11, %r11, 4;
    add.u64 %rd12, %rd8, %rd11;
    ld.shared.u32 %r10, [%rd12];
USCAN_BAR:
    bar.sync 0;
    add.u32 %r8, %r8, %r10;
    st.shared.u32 [%rd10], %r8;
    bar.sync 0;
    shl.b32 %r9, %r9, 1;
    setp.lt.u32 %p2, %r9, 256;
    @%p2 bra USCAN_STEP;

    @%p0 bra USCAN_BLK;
    sub.u32 %r12, %r8, %r5;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd1, %rd5;
    st.global.u32 [%rd6], %r12;
USCAN_BLK:
    setp.ne.u32 %p3, %r0, 255;
    @%p3 ret;
    mul.wide.u32 %rd7, %r1, 4;
    add.u64 %rd7, %rd2, %rd7;
    st.global.u32 [%rd7], %r8;
    ret;
}}

.visible .entry {RES_U32_ADD_BASES}(
    .param .u64 p_excl,
    .param .u64 p_block_bases,
    .param .u32 p_n
)
{{
    .reg .pred %p<2>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<7>;

    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %ctaid.x;
    shl.b32 %r2, %r1, 8;
    add.u32 %r3, %r2, %r0;
    ld.param.u32 %r4, [p_n];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 ret;
    ld.param.u64 %rd0, [p_excl];
    ld.param.u64 %rd1, [p_block_bases];
    cvta.to.global.u64 %rd0, %rd0;
    cvta.to.global.u64 %rd1, %rd1;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.nc.u32 %r5, [%rd3];
    mul.wide.u32 %rd4, %r3, 4;
    add.u64 %rd5, %rd0, %rd4;
    ld.global.u32 %r6, [%rd5];
    add.u32 %r6, %r6, %r5;
    st.global.u32 [%rd5], %r6;
    ret;
}}
"#
    )
}

fn launch_res_grid_op(
    entry: &str,
    grid_x: u32,
    block_x: u32,
    params: &mut [*mut c_void],
    stream: &CudaStream,
) -> BoltResult<()> {
    if grid_x == 0 {
        return Ok(());
    }
    let module = module_cache::get_or_build_debug_keyed(
        module_path!(),
        RES_BITSET_COUNTS,
        &"groupby_resident_ops_v6",
        None,
        || Ok(resident_groupby_ptx()),
    )?;
    let function = module.function(entry)?;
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
            0,
            stream.raw(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }
    Ok(())
}

fn launch_res_op(
    entry: &str,
    n: usize,
    params: &mut [*mut c_void],
    stream: &CudaStream,
) -> BoltResult<()> {
    if n == 0 {
        return Ok(());
    }
    let n_u32 = n_rows_to_u32(n)?;
    launch_res_grid_op(
        entry,
        grid_x_for(n_u32, PRE_BLOCK_SIZE),
        PRE_BLOCK_SIZE,
        params,
        stream,
    )
}

fn fill_device_b64<T: Pod>(
    dst: &mut GpuVec<T>,
    val_bits: u64,
    n: usize,
    stream: &CudaStream,
) -> BoltResult<()> {
    debug_assert_eq!(std::mem::size_of::<T>(), 8);
    let mut d = dst.device_ptr();
    let mut v = val_bits;
    let mut n32 = n_rows_to_u32(n)?;
    let mut params: [*mut c_void; 3] = [
        &mut d as *mut CUdeviceptr as *mut c_void,
        &mut v as *mut u64 as *mut c_void,
        &mut n32 as *mut u32 as *mut c_void,
    ];
    launch_res_op(RES_FILL_B64, n, &mut params, stream)?;
    dst.mark_stream_use(stream.raw());
    Ok(())
}

fn fill_device_b32<T: Pod>(
    dst: &mut GpuVec<T>,
    val_bits: u32,
    n: usize,
    stream: &CudaStream,
) -> BoltResult<()> {
    debug_assert_eq!(std::mem::size_of::<T>(), 4);
    let mut d = dst.device_ptr();
    let mut v = val_bits;
    let mut n32 = n_rows_to_u32(n)?;
    let mut params: [*mut c_void; 3] = [
        &mut d as *mut CUdeviceptr as *mut c_void,
        &mut v as *mut u32 as *mut c_void,
        &mut n32 as *mut u32 as *mut c_void,
    ];
    launch_res_op(RES_FILL_B32, n, &mut params, stream)?;
    dst.mark_stream_use(stream.raw());
    Ok(())
}

fn fill_device_dec_minmax(
    dst: &mut GpuVec<u64>,
    identity: i128,
    n_slots: usize,
    stream: &CudaStream,
) -> BoltResult<()> {
    let mut d = dst.device_ptr();
    let mut lo = identity as u64;
    let mut hi = (identity >> 64) as u64;
    let mut n32 = n_rows_to_u32(n_slots)?;
    let mut params: [*mut c_void; 4] = [
        &mut d as *mut CUdeviceptr as *mut c_void,
        &mut lo as *mut u64 as *mut c_void,
        &mut hi as *mut u64 as *mut c_void,
        &mut n32 as *mut u32 as *mut c_void,
    ];
    launch_res_op(RES_FILL_DEC_MINMAX, n_slots, &mut params, stream)?;
    dst.mark_stream_use(stream.raw());
    Ok(())
}

/// Unpack an Arrow-LE packed validity bitmap (`1` bit per row, LSB-first) into a
/// 1-byte-per-row device buffer (`0 = NULL, 1 = valid`) on `stream`.
pub(crate) fn unpack_packed_validity_on_gpu(
    packed: &GpuVec<u8>,
    n_rows: usize,
    stream: &CudaStream,
) -> BoltResult<GpuVec<u8>> {
    let out = GpuVec::<u8>::uninit(n_rows)?;
    let mut s = packed.device_ptr();
    let mut d = out.device_ptr();
    let mut n32 = n_rows_to_u32(n_rows)?;
    let mut params: [*mut c_void; 3] = [
        &mut s as *mut CUdeviceptr as *mut c_void,
        &mut d as *mut CUdeviceptr as *mut c_void,
        &mut n32 as *mut u32 as *mut c_void,
    ];
    launch_res_op(RES_UNPACK_BITS, n_rows, &mut params, stream)?;
    out.mark_stream_use(stream.raw());
    Ok(out)
}

/// Fully on-device fast path for `PhysicalPlan::Aggregate { pre: Some(_), group_by: non-empty }`.
///
/// Reads `pre` inputs directly from the resident [`GpuTable`], runs the `pre`
/// projection + optional `WHERE` predicate + prefix-scan + gather on VRAM,
/// packs 1-column or 2-column 64-bit group keys on VRAM, and runs the GPU
/// open-addressing hash-table keys + aggregate kernels without bouncing
/// intermediate columns to host RAM. Returns `Ok(None)` when any precondition
/// is outside device coverage (nullable inputs/outputs, `Decimal128`/`Utf8`,
/// wide `>64`-bit keys, `SUM(Int64)`, `VAR_*`/`STDDEV_*`, or sentinel collision).
pub(crate) type SyntheticColInfo = (DataType, CUdeviceptr, Option<(i64, i64)>);

fn int_type_bounds(dt: DataType) -> Option<(i128, i128)> {
    match dt {
        DataType::Bool => Some((0, 1)),
        DataType::Int32 | DataType::Date32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        DataType::Int64 | DataType::Timestamp(_, _) => {
            Some((i128::from(i64::MIN), i128::from(i64::MAX)))
        }
        _ => None,
    }
}

/// Propagate exact integer `[lo, hi]` bounds through `pre_spec.ops` for the outputs used as
/// `GROUP BY` keys (`key_out_cols`), lazily scanning only the base device columns that feed them.
fn infer_key_output_bounds(
    pre_spec: &KernelSpec,
    key_out_cols: &[usize],
    input_ptrs: &[CUdeviceptr],
    known_input_bounds: &[Option<(i64, i64)>],
    n_rows: usize,
    stream: &CudaStream,
) -> Vec<Option<(i64, i64)>> {
    let mut needed_regs: std::collections::HashSet<Reg> = std::collections::HashSet::new();
    for op in pre_spec.ops.iter().rev() {
        match *op {
            Op::Store { src, col_idx, .. } if key_out_cols.contains(&col_idx) => {
                needed_regs.insert(src);
            }
            Op::Cast { dst, src, .. } if needed_regs.contains(&dst) => {
                needed_regs.insert(src);
            }
            Op::Binary { dst, lhs, rhs, .. } if needed_regs.contains(&dst) => {
                needed_regs.insert(lhs);
                needed_regs.insert(rhs);
            }
            Op::Select {
                dst,
                then_val,
                else_val,
                ..
            } if needed_regs.contains(&dst) => {
                needed_regs.insert(then_val);
                needed_regs.insert(else_val);
            }
            _ => {}
        }
    }

    let pred_col_bounds: HashMap<usize, (i128, i128)> = if let Some(pred_reg) = pre_spec.predicate {
        let mut reg_col: HashMap<Reg, usize> = HashMap::new();
        let mut reg_const: HashMap<Reg, i128> = HashMap::new();
        let mut reg_preds: HashMap<Reg, Vec<(usize, i128, i128)>> = HashMap::new();
        for op in &pre_spec.ops {
            match *op {
                Op::LoadColumn { dst, col_idx, .. } => {
                    reg_col.insert(dst, col_idx);
                }
                Op::Const { dst, ref lit } => {
                    let c = match *lit {
                        Literal::Int32(v) | Literal::Date32(v) => Some(i128::from(v)),
                        Literal::Int64(v) | Literal::Timestamp(v, _, _) => Some(i128::from(v)),
                        _ => None,
                    };
                    if let Some(v) = c {
                        reg_const.insert(dst, v);
                    }
                }
                Op::Binary {
                    dst,
                    op: bop,
                    lhs,
                    rhs,
                    ..
                } => {
                    if bop == BinaryOp::And {
                        if let (Some(l), Some(r)) = (reg_preds.get(&lhs), reg_preds.get(&rhs)) {
                            let mut merged = l.clone();
                            merged.extend_from_slice(r);
                            reg_preds.insert(dst, merged);
                        } else if let Some(l) = reg_preds.get(&lhs) {
                            reg_preds.insert(dst, l.clone());
                        } else if let Some(r) = reg_preds.get(&rhs) {
                            reg_preds.insert(dst, r.clone());
                        }
                    } else if let (Some(&col_idx), Some(&c)) =
                        (reg_col.get(&lhs), reg_const.get(&rhs))
                    {
                        let b = match bop {
                            BinaryOp::Lt => Some((i128::MIN, c.saturating_sub(1))),
                            BinaryOp::LtEq => Some((i128::MIN, c)),
                            BinaryOp::Gt => Some((c.saturating_add(1), i128::MAX)),
                            BinaryOp::GtEq => Some((c, i128::MAX)),
                            BinaryOp::Eq => Some((c, c)),
                            _ => None,
                        };
                        if let Some((lo, hi)) = b {
                            reg_preds.insert(dst, vec![(col_idx, lo, hi)]);
                        }
                    } else if let (Some(&c), Some(&col_idx)) =
                        (reg_const.get(&lhs), reg_col.get(&rhs))
                    {
                        let b = match bop {
                            BinaryOp::Lt => Some((c.saturating_add(1), i128::MAX)),
                            BinaryOp::LtEq => Some((c, i128::MAX)),
                            BinaryOp::Gt => Some((i128::MIN, c.saturating_sub(1))),
                            BinaryOp::GtEq => Some((i128::MIN, c)),
                            BinaryOp::Eq => Some((c, c)),
                            _ => None,
                        };
                        if let Some((lo, hi)) = b {
                            reg_preds.insert(dst, vec![(col_idx, lo, hi)]);
                        }
                    }
                }
                _ => {}
            }
        }
        let mut out = HashMap::new();
        if let Some(list) = reg_preds.get(&pred_reg) {
            for &(col_idx, lo, hi) in list {
                let entry = out.entry(col_idx).or_insert((i128::MIN, i128::MAX));
                entry.0 = entry.0.max(lo);
                entry.1 = entry.1.min(hi);
            }
        }
        out
    } else {
        HashMap::new()
    };

    let mut in_cache: Vec<Option<Option<(i128, i128)>>> = vec![None; pre_spec.inputs.len()];
    let mut reg_bounds: HashMap<Reg, (i128, i128)> = HashMap::new();
    let mut out_bounds: Vec<Option<(i64, i64)>> = vec![None; pre_spec.outputs.len()];

    for op in &pre_spec.ops {
        match op {
            Op::LoadColumn {
                dst,
                col_idx,
                dtype,
            } if needed_regs.contains(dst) => {
                let b_opt = match in_cache.get(*col_idx).copied().flatten() {
                    Some(cached) => cached,
                    None => {
                        let base = if let Some((lo, hi)) =
                            known_input_bounds.get(*col_idx).copied().flatten()
                        {
                            Some((i128::from(lo), i128::from(hi)))
                        } else {
                            match *dtype {
                                DataType::Bool => Some((0, 1)),
                                DataType::Int32 | DataType::Date32 => {
                                    device_bounds_i32_ptr(input_ptrs[*col_idx], n_rows, stream)
                                        .ok()
                                        .map(|(lo, hi)| (i128::from(lo), i128::from(hi)))
                                }
                                DataType::Int64 | DataType::Timestamp(_, _) => {
                                    device_bounds_i64_ptr(input_ptrs[*col_idx], n_rows, stream)
                                        .ok()
                                        .map(|(lo, hi)| (i128::from(lo), i128::from(hi)))
                                }
                                _ => None,
                            }
                        };
                        let computed = base.map(|(lo, hi)| {
                            if let Some(&(f_lo, f_hi)) = pred_col_bounds.get(col_idx) {
                                let n_lo = lo.max(f_lo);
                                let n_hi = hi.min(f_hi);
                                if n_lo <= n_hi {
                                    (n_lo, n_hi)
                                } else {
                                    (lo, lo)
                                }
                            } else {
                                (lo, hi)
                            }
                        });
                        if let Some(slot) = in_cache.get_mut(*col_idx) {
                            *slot = Some(computed);
                        }
                        computed
                    }
                };
                if let Some(iv) = b_opt {
                    reg_bounds.insert(*dst, iv);
                }
            }
            Op::Const { dst, lit } if needed_regs.contains(dst) => {
                let iv = match lit {
                    Literal::Bool(b) => Some((i128::from(*b), i128::from(*b))),
                    Literal::Int32(v) | Literal::Date32(v) => {
                        Some((i128::from(*v), i128::from(*v)))
                    }
                    Literal::Int64(v) | Literal::Timestamp(v, _, _) => {
                        Some((i128::from(*v), i128::from(*v)))
                    }
                    _ => None,
                };
                if let Some(iv) = iv {
                    reg_bounds.insert(*dst, iv);
                }
            }
            Op::Cast { dst, src, from, to } if needed_regs.contains(dst) => {
                if int_type_bounds(*from).is_some() {
                    if let (Some(&(lo, hi)), Some((tmin, tmax))) =
                        (reg_bounds.get(src), int_type_bounds(*to))
                    {
                        if lo >= tmin && hi <= tmax {
                            reg_bounds.insert(*dst, (lo, hi));
                        }
                    }
                }
            }
            Op::Binary {
                dst,
                op: bop,
                lhs,
                rhs,
                result_dtype,
                ..
            } if needed_regs.contains(dst) => {
                if let (Some(&(a0, a1)), Some(&(b0, b1)), Some((tmin, tmax))) = (
                    reg_bounds.get(lhs),
                    reg_bounds.get(rhs),
                    int_type_bounds(*result_dtype),
                ) {
                    let iv = match *bop {
                        BinaryOp::Add => a0.checked_add(b0).zip(a1.checked_add(b1)),
                        BinaryOp::Sub => a0.checked_sub(b1).zip(a1.checked_sub(b0)),
                        BinaryOp::Mul => {
                            if let (Some(p0), Some(p1), Some(p2), Some(p3)) = (
                                a0.checked_mul(b0),
                                a0.checked_mul(b1),
                                a1.checked_mul(b0),
                                a1.checked_mul(b1),
                            ) {
                                Some((p0.min(p1).min(p2).min(p3), p0.max(p1).max(p2).max(p3)))
                            } else {
                                None
                            }
                        }
                        BinaryOp::Div if b0 > 0 || b1 < 0 => {
                            let c = [a0 / b0, a0 / b1, a1 / b0, a1 / b1];
                            Some((*c.iter().min().unwrap(), *c.iter().max().unwrap()))
                        }
                        BinaryOp::Mod if b0 == b1 && b0 > 0 => {
                            if a0 >= 0 {
                                Some((0, (b0 - 1).min(a1)))
                            } else {
                                Some((-(b0 - 1), b0 - 1))
                            }
                        }
                        BinaryOp::BitAnd if b0 == b1 && b0 >= 0 && a0 >= 0 => Some((0, b0.min(a1))),
                        BinaryOp::Shr if b0 == b1 && (0..63).contains(&b0) => {
                            Some((a0 >> b0, a1 >> b0))
                        }
                        _ => None,
                    };
                    if let Some((lo, hi)) = iv {
                        if lo <= hi && lo >= tmin && hi <= tmax {
                            reg_bounds.insert(*dst, (lo, hi));
                        }
                    }
                }
            }
            Op::Select {
                dst,
                then_val,
                else_val,
                dtype,
                ..
            } if needed_regs.contains(dst) => {
                if let (Some(&(t0, t1)), Some(&(e0, e1)), Some((tmin, tmax))) = (
                    reg_bounds.get(then_val),
                    reg_bounds.get(else_val),
                    int_type_bounds(*dtype),
                ) {
                    let (lo, hi) = (t0.min(e0), t1.max(e1));
                    if lo >= tmin && hi <= tmax {
                        reg_bounds.insert(*dst, (lo, hi));
                    }
                }
            }
            Op::Store { src, col_idx, .. } if key_out_cols.contains(col_idx) => {
                if let Some(&(lo, hi)) = reg_bounds.get(src) {
                    if let (Ok(lo64), Ok(hi64)) = (i64::try_from(lo), i64::try_from(hi)) {
                        out_bounds[*col_idx] = Some((lo64, hi64));
                    }
                }
            }
            _ => {}
        }
    }
    out_bounds
}

/// Resident `GROUP BY` entry point that also accelerates dictionary-encoded `Utf8`
/// group keys directly on their resident `DictionaryColumnAny::I32` device buffers.
pub(crate) fn try_execute_fused_resident_with_dicts(
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    resident: &GpuTable,
    dict_registry: &crate::exec::dict_registry::DictRegistry,
    table_name: &str,
) -> BoltResult<Option<RecordBatch>> {
    if std::env::var("BOLT_DEVICE_PIPELINE").is_ok_and(|v| v == "0") {
        return Ok(None);
    }
    let resolve_idx = |name: &str| -> Option<SyntheticColInfo> {
        let original = name
            .strip_prefix("__idx_")
            .or_else(|| name.strip_prefix("__dict_key_"))?;
        let dict = dict_registry.dictionary(table_name, original)?;
        if dict.n_rows() != resident.n_rows {
            return None;
        }
        Some((
            dict.index_dtype(),
            dict.indices_device_ptr(),
            Some((0, dict.dictionary().len() as i64)),
        ))
    };

    let has_utf8 = pre_spec.inputs.iter().any(|io| io.dtype == DataType::Utf8)
        || pre_spec.outputs.iter().any(|io| io.dtype == DataType::Utf8)
        || aggregate.inputs.iter().any(|io| io.dtype == DataType::Utf8);
    if !has_utf8 {
        return try_execute_fused_resident_inner(pre_spec, aggregate, resident, &resolve_idx, true);
    }

    if aggregate.group_by.is_empty() || aggregate.group_by.len() > 2 {
        return Ok(None);
    }

    // Verify every Utf8 input is a resident I32 dictionary column, and guard SQL NULL
    // semantics (`COUNT(utf8_col)` or `IsNullCheck` on a nullable Utf8 column must not
    // conflate `0 = NULL` with a non-null row).
    let mut utf8_in_names: std::collections::HashMap<usize, (CUdeviceptr, i64, bool)> =
        std::collections::HashMap::new();
    for (idx, io) in pre_spec.inputs.iter().enumerate() {
        if io.dtype == DataType::Utf8 {
            let Some(crate::cuda::dictionary_any::DictionaryColumnAny::I32(d)) =
                dict_registry.dictionary(table_name, &io.name)
            else {
                return Ok(None);
            };
            if d.n_rows != resident.n_rows {
                return Ok(None);
            }
            let has_nulls = pre_spec
                .input_has_validity
                .get(idx)
                .copied()
                .unwrap_or(false)
                || aggregate
                    .inputs
                    .iter()
                    .enumerate()
                    .find(|(_, aio)| aio.name == io.name)
                    .and_then(|(aidx, _)| aggregate.input_has_validity.get(aidx).copied())
                    .unwrap_or(true);
            utf8_in_names.insert(
                idx,
                (d.indices.device_ptr(), d.dictionary.len() as i64, has_nulls),
            );
        }
    }

    let mut utf8_regs: std::collections::HashMap<Reg, usize> = std::collections::HashMap::new();
    let mut utf8_out_to_in: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    for op in &pre_spec.ops {
        match *op {
            Op::LoadColumn {
                dst,
                col_idx,
                dtype: DataType::Utf8,
            } => {
                if !utf8_in_names.contains_key(&col_idx) {
                    return Ok(None);
                }
                utf8_regs.insert(dst, col_idx);
            }
            Op::Store {
                src,
                col_idx,
                dtype: DataType::Utf8,
            } => {
                let Some(&in_idx) = utf8_regs.get(&src) else {
                    return Ok(None);
                };
                utf8_out_to_in.insert(col_idx, in_idx);
            }
            Op::IsNullCheck { validity_input, .. }
                if utf8_in_names
                    .get(&validity_input)
                    .is_some_and(|&(_, _, has_nulls)| has_nulls) =>
            {
                return Ok(None);
            }
            _ => {}
        }
    }

    let Ok(name_to_pre_ord) = build_pre_output_index(pre_spec) else {
        return Ok(None);
    };
    // Only group-key outputs may carry Utf8; `COUNT(utf8_col)` is only sound when null-free.
    for agg in &aggregate.aggregates {
        if let AggregateExpr::Count(e) = agg {
            if let Some(cname) = expr_agg::try_bare_column(e) {
                if let Some(&pord) = name_to_pre_ord.get(cname) {
                    if let Some(&in_idx) = utf8_out_to_in.get(&pord) {
                        if utf8_in_names[&in_idx].2 {
                            return Ok(None);
                        }
                    }
                }
            }
        }
    }

    let mut utf8_key_positions: Vec<(usize, String)> = Vec::new();
    for (pos, &key_ord) in aggregate.group_by.iter().enumerate() {
        let Some(kio) = aggregate.inputs.get(key_ord) else {
            return Ok(None);
        };
        if kio.dtype == DataType::Utf8 {
            let Some(&pord) = name_to_pre_ord.get(&kio.name) else {
                return Ok(None);
            };
            let Some(&in_idx) = utf8_out_to_in.get(&pord) else {
                return Ok(None);
            };
            utf8_key_positions.push((pos, pre_spec.inputs[in_idx].name.clone()));
        }
    }
    if utf8_key_positions.is_empty() {
        return Ok(None);
    }

    let mut rw_pre = pre_spec.clone();
    let mut dict_synth: std::collections::HashMap<String, SyntheticColInfo> =
        std::collections::HashMap::new();
    for (idx, io) in rw_pre.inputs.iter_mut().enumerate() {
        if io.dtype == DataType::Utf8 {
            let (ptr, dlen, _) = utf8_in_names[&idx];
            let synth_name = format!("__dict_gb_{}", io.name);
            dict_synth.insert(synth_name.clone(), (DataType::Int32, ptr, Some((0, dlen))));
            io.name = synth_name;
            io.dtype = DataType::Int32;
            if let Some(v) = rw_pre.input_has_validity.get_mut(idx) {
                *v = false;
            }
        }
    }
    for (out_idx, io) in rw_pre.outputs.iter_mut().enumerate() {
        if io.dtype == DataType::Utf8 {
            if !utf8_out_to_in.contains_key(&out_idx) {
                return Ok(None);
            }
            io.dtype = DataType::Int32;
            if let Some(v) = rw_pre.output_has_validity.get_mut(out_idx) {
                *v = false;
            }
        }
    }
    for op in &mut rw_pre.ops {
        match op {
            Op::LoadColumn { dtype, .. } | Op::Store { dtype, .. } if *dtype == DataType::Utf8 => {
                *dtype = DataType::Int32;
            }
            _ => {}
        }
    }

    let mut rw_agg = aggregate.clone();
    for &key_ord in &rw_agg.group_by {
        if rw_agg.inputs[key_ord].dtype == DataType::Utf8 {
            rw_agg.inputs[key_ord].dtype = DataType::Int32;
            if let Some(v) = rw_agg.input_has_validity.get_mut(key_ord) {
                *v = false;
            }
        }
    }
    for &(pos, _) in &utf8_key_positions {
        rw_agg.output_schema.fields[pos].dtype = DataType::Int32;
    }

    let combined_synth = |name: &str| -> Option<SyntheticColInfo> {
        dict_synth.get(name).copied().or_else(|| resolve_idx(name))
    };
    let Some(code_batch) =
        try_execute_fused_resident_inner(&rw_pre, &rw_agg, resident, &combined_synth, true)?
    else {
        return Ok(None);
    };

    let mut cols: Vec<ArrayRef> = code_batch.columns().to_vec();
    for (pos, base_col_name) in utf8_key_positions {
        let Some(dict) = dict_registry.dictionary(table_name, &base_col_name) else {
            return Ok(None);
        };
        let dict_slice = dict.dictionary();
        let codes = cols[pos]
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| {
                BoltError::Other("expected Int32Array for Utf8 dict group key".into())
            })?;
        let str_arr: StringArray = codes
            .values()
            .iter()
            .map(|&c| {
                if c <= 0 {
                    None
                } else {
                    dict_slice.get((c as usize) - 1).map(String::as_str)
                }
            })
            .collect();
        cols[pos] = Arc::new(str_arr);
    }
    let arrow_schema = build_output_arrow_schema(&aggregate.output_schema, &cols)?;
    Ok(Some(RecordBatch::try_new(arrow_schema, cols).map_err(
        |e| BoltError::Other(format!("failed to rebuild Utf8 GROUP BY batch: {e}")),
    )?))
}

/// Host-`RecordBatch` counterpart to [`try_execute_fused_resident`]: uploads only
/// the null-free columns referenced by `pre_spec.inputs` into a temporary
/// [`GpuTable`] and executes the single-pass fused GROUP BY without materialising
/// intermediate `pre` columns back to host RAM or incrementing `DevicePipelines`.
pub(crate) fn try_execute_fused_host_batch(
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    batch: &RecordBatch,
) -> BoltResult<Option<RecordBatch>> {
    if std::env::var("BOLT_DEVICE_PIPELINE").is_ok_and(|v| v == "0") {
        return Ok(None);
    }
    let n_rows = batch.num_rows();
    if n_rows < 256 || u32::try_from(n_rows).is_err() {
        return Ok(None);
    }
    if pre_spec.output_has_validity.iter().any(|&v| v) {
        return Ok(None);
    }
    let mut columns = Vec::with_capacity(pre_spec.inputs.len());
    for io in &pre_spec.inputs {
        if matches!(io.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Ok(None);
        }
        let Some(arr) = batch.column_by_name(&io.name) else {
            return Ok(None);
        };
        let Ok(col) =
            crate::exec::gpu_table::GpuColumn::upload(io.name.clone(), arr.as_ref(), io.dtype)
        else {
            return Ok(None);
        };
        columns.push(col);
    }
    let tmp_table = GpuTable {
        n_rows,
        columns,
        last_uploaded_revision: 0,
    };
    try_execute_fused_resident_inner(pre_spec, aggregate, &tmp_table, &|_| None, false)
}

/// Single-pass fused GPU resident GROUP BY executor.
///
/// Compiles `WHERE` + pre-projection + key-packing + hash-table insert/probe +
/// all `SUM`/`AVG`/`COUNT`/`MIN`/`MAX` atomics into ONE PTX kernel touching
/// DRAM once with zero intermediate buffers.
pub(crate) fn try_execute_fused_resident(
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    resident: &GpuTable,
    synthetic: &dyn Fn(&str) -> Option<(DataType, CUdeviceptr)>,
) -> BoltResult<Option<RecordBatch>> {
    let wrapped = |name: &str| synthetic(name).map(|(dt, ptr)| (dt, ptr, None));
    try_execute_fused_resident_inner(pre_spec, aggregate, resident, &wrapped, true)
}

fn try_execute_fused_resident_inner(
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    resident: &GpuTable,
    synthetic: &dyn Fn(&str) -> Option<SyntheticColInfo>,
    count_device_pipeline: bool,
) -> BoltResult<Option<RecordBatch>> {
    if aggregate.group_by.is_empty() {
        return Ok(None);
    }
    if pre_spec.output_has_validity.iter().any(|&v| v) {
        return Ok(None);
    }
    let n_rows = resident.n_rows;
    if n_rows == 0 || u32::try_from(n_rows).is_err() {
        return Ok(None);
    }

    let stream = CudaStream::null_or_default();
    let known_input_bounds: Vec<Option<(i64, i64)>> = pre_spec
        .inputs
        .iter()
        .map(|io| {
            if let Some(col) = resident.columns.iter().find(|c| c.name == io.name) {
                match &col.data {
                    crate::exec::gpu_table::GpuColumnData::I32Narrow {
                        min_val, max_val, ..
                    } => Some((i64::from(*min_val), i64::from(*max_val))),
                    _ => None,
                }
            } else {
                synthetic(&io.name).and_then(|(_, _, kb)| kb)
            }
        })
        .collect();
    let known_fixed_bounds: Vec<Option<(i64, i64, i64)>> = pre_spec
        .inputs
        .iter()
        .map(|io| {
            resident
                .columns
                .iter()
                .find(|c| c.name == io.name)
                .and_then(|col| match &col.data {
                    crate::exec::gpu_table::GpuColumnData::F64Fixed {
                        scale,
                        min_scaled,
                        max_scaled,
                        ..
                    } => Some((*scale, *min_scaled, *max_scaled)),
                    _ => None,
                })
        })
        .collect();
    let synth_2 = |name: &str| synthetic(name).map(|(dt, ptr, _)| (dt, ptr));

    // 1. Resolve resident input value & validity pointers on device.
    let Some(resolved) = crate::exec::agg_with_pre::resolve_fused_resident_inputs(
        pre_spec, resident, &synth_2, &stream,
    )?
    else {
        return Ok(None);
    };
    let input_ptrs = &resolved.input_ptrs;
    let validity_ptrs = &resolved.validity_ptrs;
    let input_encodings = &resolved.input_encodings;
    let dict_ptrs = &resolved.dict_ptrs;
    let all_raw_inputs = input_encodings
        .iter()
        .all(|e| *e == crate::plan::physical_plan::ColumnEncoding::Raw);
    let pre_spec_no_val = &resolved.spec;
    let pre_spec = pre_spec_no_val;
    let out_all_deps = output_input_dependencies(pre_spec);
    let out_valid_deps = output_nullable_input_deps(pre_spec);

    // 2. Validate pre outputs, group keys (1-col <=64b or 2-col 32b+32b), and aggregates.
    for io in &pre_spec.outputs {
        match io.dtype {
            DataType::Int32
            | DataType::Int64
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal128(_, _)
            | DataType::Bool
            | DataType::Date32
            | DataType::Timestamp(_, _) => {}
            _ => return Ok(None),
        }
    }
    let Ok(name_to_pre_ord) = build_pre_output_index(pre_spec) else {
        return Ok(None);
    };

    let n_keys = aggregate.group_by.len();
    if n_keys > 2 || aggregate.output_schema.fields.len() != n_keys + aggregate.aggregates.len() {
        return Ok(None);
    }
    let mut fused_keys: Vec<FusedGroupKey> = Vec::with_capacity(n_keys);
    let mut key_components: Vec<KeyComponent> = Vec::with_capacity(n_keys);
    let mut total_key_bits: u32 = 0;
    for (pos, &key_ord) in aggregate.group_by.iter().enumerate() {
        let Some(key_io) = aggregate.inputs.get(key_ord) else {
            return Ok(None);
        };
        let Some(&pre_ord) = name_to_pre_ord.get(&key_io.name) else {
            return Ok(None);
        };
        if pre_spec.outputs[pre_ord].dtype != key_io.dtype {
            return Ok(None);
        }
        if out_all_deps
            .get(pre_ord)
            .is_some_and(|deps| deps.iter().any(|&c| resolved.input_is_nullable[c]))
        {
            return Ok(None);
        }
        let bits = match key_io.dtype {
            DataType::Int32 | DataType::Float32 | DataType::Bool | DataType::Date32 => 32u32,
            DataType::Int64 | DataType::Float64 | DataType::Timestamp(_, _) => 64u32,
            _ => return Ok(None),
        };
        total_key_bits = total_key_bits.saturating_add(bits);
        fused_keys.push(FusedGroupKey {
            out_col: pre_ord,
            dtype: key_io.dtype,
        });
        key_components.push(KeyComponent {
            name: key_io.name.clone(),
            original_dtype: key_io.dtype,
            bit_offset: if n_keys == 2 && pos == 0 { 32 } else { 0 },
        });
    }

    let mut fused_aggs: Vec<FusedGroupAgg> = Vec::with_capacity(aggregate.aggregates.len());
    for agg in &aggregate.aggregates {
        match agg {
            AggregateExpr::Count(e) => {
                if matches!(e, Expr::Literal(l) if !matches!(l, Literal::Null)) {
                    fused_aggs.push(FusedGroupAgg::CountRow);
                } else if let Some(name) = expr_agg::try_bare_column(e) {
                    let Some(&pre_ord) = name_to_pre_ord.get(name) else {
                        return Ok(None);
                    };
                    if out_valid_deps.get(pre_ord).is_some_and(|d| !d.is_empty()) {
                        fused_aggs.push(FusedGroupAgg::CountCol { out_col: pre_ord });
                    } else {
                        fused_aggs.push(FusedGroupAgg::CountRow);
                    }
                } else {
                    return Ok(None);
                }
            }
            AggregateExpr::Sum(e) | AggregateExpr::Min(e) | AggregateExpr::Max(e) => {
                let Some(name) = expr_agg::try_bare_column(e) else {
                    return Ok(None);
                };
                let Some(&pre_ord) = name_to_pre_ord.get(name) else {
                    return Ok(None);
                };
                let in_dtype = pre_spec.outputs[pre_ord].dtype;
                let op = ReduceOp::from_agg(agg)?;
                match (op, in_dtype) {
                    (
                        ReduceOp::Sum,
                        DataType::Int32
                        | DataType::Int64
                        | DataType::Float32
                        | DataType::Float64
                        | DataType::Decimal128(_, _),
                    ) => {}
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int32
                        | DataType::Int64
                        | DataType::Float32
                        | DataType::Float64
                        | DataType::Decimal128(_, _)
                        | DataType::Date32
                        | DataType::Timestamp(_, _),
                    ) => {}
                    _ => return Ok(None),
                }
                fused_aggs.push(FusedGroupAgg::Reduce {
                    out_col: pre_ord,
                    op,
                    in_dtype,
                });
            }
            AggregateExpr::Avg(e) => {
                let Some(name) = expr_agg::try_bare_column(e) else {
                    return Ok(None);
                };
                let Some(&pre_ord) = name_to_pre_ord.get(name) else {
                    return Ok(None);
                };
                let in_dtype = pre_spec.outputs[pre_ord].dtype;
                match in_dtype {
                    DataType::Int32
                    | DataType::Int64
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Decimal128(_, _)
                    | DataType::Bool => {}
                    _ => return Ok(None),
                }
                fused_aggs.push(FusedGroupAgg::Avg {
                    out_col: pre_ord,
                    in_dtype,
                });
            }
            _ => return Ok(None),
        }
    }

    let agg_has_val_cnt: Vec<bool> = fused_aggs
        .iter()
        .map(|a| match *a {
            FusedGroupAgg::CountRow => false,
            FusedGroupAgg::CountCol { .. } => true,
            FusedGroupAgg::Reduce { out_col, .. } | FusedGroupAgg::Avg { out_col, .. } => {
                out_valid_deps
                    .get(out_col)
                    .is_some_and(|deps| !deps.is_empty())
            }
        })
        .collect();
    let any_nullable_agg = agg_has_val_cnt.iter().any(|&b| b);
    let needs_count = fused_aggs.iter().enumerate().any(|(i, a)| {
        matches!(a, FusedGroupAgg::CountRow)
            || (matches!(a, FusedGroupAgg::Avg { .. }) && !agg_has_val_cnt[i])
    });
    let mut n_rows_u32 = n_rows_to_u32(n_rows)?;
    let grid_x = grid_x_for(n_rows_u32, FUSED_GROUPBY_BLOCK_SIZE);

    enum AccBuf {
        None,
        I32(GpuVec<i32>),
        I64(GpuVec<i64>),
        F32(GpuVec<f32>),
        F64(GpuVec<f64>),
        Pair128(GpuVec<u64>),
        Sum192(GpuVec<u64>),
        DecMinMax(GpuVec<u64>),
    }
    impl AccBuf {
        fn ptr(&self) -> Option<CUdeviceptr> {
            match self {
                AccBuf::None => None,
                AccBuf::I32(v) => Some(v.device_ptr()),
                AccBuf::I64(v) => Some(v.device_ptr()),
                AccBuf::F32(v) => Some(v.device_ptr()),
                AccBuf::F64(v) => Some(v.device_ptr()),
                AccBuf::Pair128(v) | AccBuf::Sum192(v) | AccBuf::DecMinMax(v) => {
                    Some(v.device_ptr())
                }
            }
        }
    }

    let alloc_acc_bufs = |slots: usize| -> BoltResult<Option<Vec<AccBuf>>> {
        let mut abufs: Vec<AccBuf> = Vec::with_capacity(fused_aggs.len());
        for fa in &fused_aggs {
            let buf = match *fa {
                FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => AccBuf::None,
                FusedGroupAgg::Avg { .. } => {
                    AccBuf::F64(GpuVec::<f64>::zeros_async(slots, stream.raw())?)
                }
                FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                    (ReduceOp::Sum, DataType::Int32) => {
                        AccBuf::I64(GpuVec::<i64>::zeros_async(slots, stream.raw())?)
                    }
                    (ReduceOp::Sum, DataType::Int64) => {
                        AccBuf::Pair128(GpuVec::<u64>::zeros_async(slots * 2, stream.raw())?)
                    }
                    (ReduceOp::Sum, DataType::Decimal128(_, _)) => {
                        AccBuf::Sum192(GpuVec::<u64>::zeros_async(slots * 3, stream.raw())?)
                    }
                    (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                        AccBuf::F64(GpuVec::<f64>::zeros_async(slots, stream.raw())?)
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Decimal128(_, _)) => {
                        let mut v = GpuVec::<u64>::uninit(slots * 3)?;
                        let id = if op == ReduceOp::Min {
                            i128::MAX
                        } else {
                            i128::MIN
                        };
                        fill_device_dec_minmax(&mut v, id, slots, &stream)?;
                        AccBuf::DecMinMax(v)
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                        let mut v = GpuVec::<i32>::uninit(slots)?;
                        fill_device_b32(&mut v, identity_i32(op) as u32, slots, &stream)?;
                        AccBuf::I32(v)
                    }
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int64 | DataType::Timestamp(_, _),
                    ) => {
                        let mut v = GpuVec::<i64>::uninit(slots)?;
                        fill_device_b64(&mut v, identity_i64(op) as u64, slots, &stream)?;
                        AccBuf::I64(v)
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Float32) => {
                        let mut v = GpuVec::<f32>::uninit(slots)?;
                        fill_device_b32(&mut v, identity_f32(op).to_bits(), slots, &stream)?;
                        AccBuf::F32(v)
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Float64) => {
                        let mut v = GpuVec::<f64>::uninit(slots)?;
                        fill_device_b64(&mut v, identity_f64(op).to_bits(), slots, &stream)?;
                        AccBuf::F64(v)
                    }
                    _ => return Ok(None),
                },
            };
            abufs.push(buf);
        }
        Ok(Some(abufs))
    };

    enum OutGpuCol {
        U8(GpuVec<u8>),
        I32(GpuVec<i32>),
        I64(GpuVec<i64>),
        F32(GpuVec<f32>),
        F64(GpuVec<f64>),
        Pair128(GpuVec<u64>),
        Sum192(GpuVec<u64>),
        Dec128(GpuVec<u64>),
    }
    impl OutGpuCol {
        fn ptr(&self) -> CUdeviceptr {
            match self {
                OutGpuCol::U8(v) => v.device_ptr(),
                OutGpuCol::I32(v) => v.device_ptr(),
                OutGpuCol::I64(v) => v.device_ptr(),
                OutGpuCol::F32(v) => v.device_ptr(),
                OutGpuCol::F64(v) => v.device_ptr(),
                OutGpuCol::Pair128(v) | OutGpuCol::Sum192(v) | OutGpuCol::Dec128(v) => {
                    v.device_ptr()
                }
            }
        }
        fn mark_stream_use(&self, stream: crate::cuda::cuda_sys::CUstream) {
            match self {
                OutGpuCol::U8(v) => v.mark_stream_use(stream),
                OutGpuCol::I32(v) => v.mark_stream_use(stream),
                OutGpuCol::I64(v) => v.mark_stream_use(stream),
                OutGpuCol::F32(v) => v.mark_stream_use(stream),
                OutGpuCol::F64(v) => v.mark_stream_use(stream),
                OutGpuCol::Pair128(v) | OutGpuCol::Sum192(v) | OutGpuCol::Dec128(v) => {
                    v.mark_stream_use(stream)
                }
            }
        }
    }
    enum PendingPinned {
        U8(crate::cuda::PinnedHostBuffer<u8>),
        I32(crate::cuda::PinnedHostBuffer<i32>),
        I64(crate::cuda::PinnedHostBuffer<i64>),
        F32(crate::cuda::PinnedHostBuffer<f32>),
        F64(crate::cuda::PinnedHostBuffer<f64>),
        Pair128(crate::cuda::PinnedHostBuffer<u64>),
        Sum192(crate::cuda::PinnedHostBuffer<u64>),
        Dec128(crate::cuda::PinnedHostBuffer<u64>),
    }
    impl PendingPinned {
        unsafe fn truncate_groups(&mut self, groups: usize) {
            match self {
                PendingPinned::U8(b) => b.set_len(groups),
                PendingPinned::I32(b) => b.set_len(groups),
                PendingPinned::I64(b) => b.set_len(groups),
                PendingPinned::F32(b) => b.set_len(groups),
                PendingPinned::F64(b) => b.set_len(groups),
                PendingPinned::Pair128(b) | PendingPinned::Dec128(b) => b.set_len(groups * 2),
                PendingPinned::Sum192(b) => b.set_len(groups * 3),
            }
        }
    }
    let enqueue_download_prefix = |col: &OutGpuCol, groups: usize| -> BoltResult<PendingPinned> {
        Ok(match col {
            OutGpuCol::U8(v) => PendingPinned::U8(v.to_pinned_prefix_async(groups, stream.raw())?),
            OutGpuCol::I32(v) => {
                PendingPinned::I32(v.to_pinned_prefix_async(groups, stream.raw())?)
            }
            OutGpuCol::I64(v) => {
                PendingPinned::I64(v.to_pinned_prefix_async(groups, stream.raw())?)
            }
            OutGpuCol::F32(v) => {
                PendingPinned::F32(v.to_pinned_prefix_async(groups, stream.raw())?)
            }
            OutGpuCol::F64(v) => {
                PendingPinned::F64(v.to_pinned_prefix_async(groups, stream.raw())?)
            }
            OutGpuCol::Pair128(v) => {
                PendingPinned::Pair128(v.to_pinned_prefix_async(groups * 2, stream.raw())?)
            }
            OutGpuCol::Sum192(v) => {
                PendingPinned::Sum192(v.to_pinned_prefix_async(groups * 3, stream.raw())?)
            }
            OutGpuCol::Dec128(v) => {
                PendingPinned::Dec128(v.to_pinned_prefix_async(groups * 2, stream.raw())?)
            }
        })
    };
    let enqueue_download = |col: &OutGpuCol| -> BoltResult<PendingPinned> {
        Ok(match col {
            OutGpuCol::U8(v) => PendingPinned::U8(v.to_pinned_async(stream.raw())?),
            OutGpuCol::I32(v) => PendingPinned::I32(v.to_pinned_async(stream.raw())?),
            OutGpuCol::I64(v) => PendingPinned::I64(v.to_pinned_async(stream.raw())?),
            OutGpuCol::F32(v) => PendingPinned::F32(v.to_pinned_async(stream.raw())?),
            OutGpuCol::F64(v) => PendingPinned::F64(v.to_pinned_async(stream.raw())?),
            OutGpuCol::Pair128(v) => PendingPinned::Pair128(v.to_pinned_async(stream.raw())?),
            OutGpuCol::Sum192(v) => PendingPinned::Sum192(v.to_pinned_async(stream.raw())?),
            OutGpuCol::Dec128(v) => PendingPinned::Dec128(v.to_pinned_async(stream.raw())?),
        })
    };
    let alloc_key_out_col = |dtype: DataType, len: usize| -> BoltResult<OutGpuCol> {
        Ok(match dtype {
            DataType::Bool => OutGpuCol::U8(GpuVec::<u8>::uninit(len)?),
            DataType::Int32 | DataType::Date32 => OutGpuCol::I32(GpuVec::<i32>::uninit(len)?),
            DataType::Float32 => OutGpuCol::F32(GpuVec::<f32>::uninit(len)?),
            DataType::Int64 | DataType::Timestamp(_, _) => {
                OutGpuCol::I64(GpuVec::<i64>::uninit(len)?)
            }
            DataType::Float64 => OutGpuCol::F64(GpuVec::<f64>::uninit(len)?),
            other => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: unsupported key dtype {:?}",
                    other
                )))
            }
        })
    };
    let alloc_agg_out_col = |fa: FusedGroupAgg, len: usize| -> BoltResult<OutGpuCol> {
        Ok(match fa {
            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => {
                OutGpuCol::I64(GpuVec::<i64>::uninit(len)?)
            }
            FusedGroupAgg::Avg { .. } => OutGpuCol::F64(GpuVec::<f64>::uninit(len)?),
            FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                    OutGpuCol::I32(GpuVec::<i32>::uninit(len)?)
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Float32) => {
                    OutGpuCol::F32(GpuVec::<f32>::uninit(len)?)
                }
                (ReduceOp::Sum, DataType::Int32)
                | (ReduceOp::Min | ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _)) => {
                    OutGpuCol::I64(GpuVec::<i64>::uninit(len)?)
                }
                (ReduceOp::Sum, DataType::Int64) => {
                    OutGpuCol::Pair128(GpuVec::<u64>::uninit(len * 2)?)
                }
                (ReduceOp::Sum, DataType::Decimal128(_, _)) => {
                    OutGpuCol::Sum192(GpuVec::<u64>::uninit(len * 3)?)
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Decimal128(_, _)) => {
                    OutGpuCol::Dec128(GpuVec::<u64>::uninit(len * 2)?)
                }
                (ReduceOp::Sum, DataType::Float32 | DataType::Float64)
                | (ReduceOp::Min | ReduceOp::Max, DataType::Float64) => {
                    OutGpuCol::F64(GpuVec::<f64>::uninit(len)?)
                }
                _ => {
                    return Err(BoltError::Other(format!(
                        "fused_groupby: unsupported agg ({op:?}, {in_dtype:?})"
                    )))
                }
            },
        })
    };
    let decode_wide_agg = |p: &PendingPinned,
                           out_dtype: DataType,
                           order: Option<&[usize]>|
     -> BoltResult<ArrayRef> {
        let len = match p {
            PendingPinned::Pair128(b) | PendingPinned::Dec128(b) => b.len() / 2,
            PendingPinned::Sum192(b) => b.len() / 3,
            _ => unreachable!(),
        };
        let idx_at = |k: usize| order.map_or(k, |o| o[k]);
        match p {
            PendingPinned::Pair128(b) => {
                let s = b.as_slice();
                let mut vals = Vec::with_capacity(len);
                for k in 0..len {
                    let j = idx_at(k);
                    let raw128 = (((s[j * 2 + 1] as u128) << 64) | (s[j * 2] as u128)) as i128;
                    let v = i64::try_from(raw128).map_err(|_| {
                        BoltError::Type(
                            "SUM(integer) overflow: accumulator exceeds i64 range".into(),
                        )
                    })?;
                    vals.push(v);
                }
                pack_array(out_dtype, Scalars::I64(vals))
            }
            PendingPinned::Sum192(b) => {
                let DataType::Decimal128(out_p, out_s) = out_dtype else {
                    return Err(BoltError::Type(format!(
                            "GROUP BY Decimal128 aggregate output dtype must be Decimal128, got {out_dtype:?}"
                        )));
                };
                let s = b.as_slice();
                let mut vals = Vec::with_capacity(len);
                for k in 0..len {
                    let j = idx_at(k);
                    let v = crate::exec::agg_with_pre::i192_to_checked_i128((
                        s[j * 3],
                        s[j * 3 + 1],
                        s[j * 3 + 2] as i64,
                    ))
                    .ok_or_else(|| {
                        BoltError::Type(
                            "SUM(Decimal128) precision overflow: accumulator exceeds i128 range"
                                .into(),
                        )
                    })?;
                    vals.push(v);
                }
                let arr = Decimal128Array::from(vals)
                        .with_precision_and_scale(out_p, out_s)
                        .map_err(|e| {
                            BoltError::Type(format!(
                                "GROUP BY Decimal128 result: precision/scale ({out_p}, {out_s}) invalid: {e}"
                            ))
                        })?;
                Ok(Arc::new(arr) as ArrayRef)
            }
            PendingPinned::Dec128(b) => {
                let DataType::Decimal128(out_p, out_s) = out_dtype else {
                    return Err(BoltError::Type(format!(
                            "GROUP BY Decimal128 aggregate output dtype must be Decimal128, got {out_dtype:?}"
                        )));
                };
                let s = b.as_slice();
                let vals: Vec<i128> = (0..len)
                    .map(|k| {
                        let j = idx_at(k);
                        (((s[j * 2 + 1] as u128) << 64) | (s[j * 2] as u128)) as i128
                    })
                    .collect();
                let arr = Decimal128Array::from(vals)
                        .with_precision_and_scale(out_p, out_s)
                        .map_err(|e| {
                            BoltError::Type(format!(
                                "GROUP BY Decimal128 result: precision/scale ({out_p}, {out_s}) invalid: {e}"
                            ))
                        })?;
                Ok(Arc::new(arr) as ArrayRef)
            }
            _ => unreachable!(),
        }
    };
    let pinned_to_key_array = |p: PendingPinned, dtype: DataType| -> BoltResult<ArrayRef> {
        Ok(match (p, dtype) {
            (PendingPinned::U8(b), DataType::Bool) => Arc::new(BooleanArray::from(
                b.as_slice().iter().map(|&x| x != 0).collect::<Vec<bool>>(),
            )),
            (PendingPinned::I32(b), DataType::Int32) => {
                Arc::new(Int32Array::new(b.into_arrow_scalar_buffer(), None))
            }
            (PendingPinned::I32(b), DataType::Date32) => {
                Arc::new(Date32Array::new(b.into_arrow_scalar_buffer(), None))
            }
            (PendingPinned::F32(b), DataType::Float32) => {
                Arc::new(Float32Array::new(b.into_arrow_scalar_buffer(), None))
            }
            (PendingPinned::I64(b), DataType::Int64) => {
                Arc::new(Int64Array::new(b.into_arrow_scalar_buffer(), None))
            }
            (PendingPinned::I64(b), DataType::Timestamp(unit, tz)) => {
                crate::exec::groupby_common::timestamp_array_from_scalar_i64(
                    b.into_arrow_scalar_buffer(),
                    unit,
                    tz,
                )
            }
            (PendingPinned::F64(b), DataType::Float64) => {
                Arc::new(Float64Array::new(b.into_arrow_scalar_buffer(), None))
            }
            (_, other) => {
                return Err(BoltError::Other(format!(
                    "fused_groupby: key output mismatch for {:?}",
                    other
                )))
            }
        })
    };
    let pinned_to_agg_array = |p: PendingPinned, out_dtype: DataType| -> BoltResult<ArrayRef> {
        match (p, out_dtype) {
            (PendingPinned::I32(b), DataType::Int32) => Ok(Arc::new(Int32Array::new(
                b.into_arrow_scalar_buffer(),
                None,
            ))),
            (PendingPinned::I32(b), DataType::Date32) => Ok(Arc::new(Date32Array::new(
                b.into_arrow_scalar_buffer(),
                None,
            ))),
            (PendingPinned::I64(b), DataType::Int64) => Ok(Arc::new(Int64Array::new(
                b.into_arrow_scalar_buffer(),
                None,
            ))),
            (PendingPinned::I64(b), DataType::Timestamp(unit, tz)) => Ok(
                crate::exec::groupby_common::timestamp_array_from_scalar_i64(
                    b.into_arrow_scalar_buffer(),
                    unit,
                    tz,
                ),
            ),
            (PendingPinned::F32(b), DataType::Float32) => Ok(Arc::new(Float32Array::new(
                b.into_arrow_scalar_buffer(),
                None,
            ))),
            (PendingPinned::F64(b), DataType::Float64) => Ok(Arc::new(Float64Array::new(
                b.into_arrow_scalar_buffer(),
                None,
            ))),
            (PendingPinned::I32(b), dt) => pack_array(dt, Scalars::I32(b.as_slice().to_vec())),
            (PendingPinned::I64(b), dt) => pack_array(dt, Scalars::I64(b.as_slice().to_vec())),
            (PendingPinned::F32(b), dt) => pack_array(dt, Scalars::F32(b.as_slice().to_vec())),
            (PendingPinned::F64(b), dt) => pack_array(dt, Scalars::F64(b.as_slice().to_vec())),
            (
                wide @ (PendingPinned::Pair128(_)
                | PendingPinned::Sum192(_)
                | PendingPinned::Dec128(_)),
                dt,
            ) => decode_wide_agg(&wide, dt, None),
            (PendingPinned::U8(_), _) => Err(BoltError::Other(
                "fused_groupby: unexpected U8 agg buffer".into(),
            )),
        }
    };
    let finish_empty = || -> BoltResult<Option<RecordBatch>> {
        let arrow_schema =
            crate::exec::groupby_common::plan_schema_to_arrow_schema(&aggregate.output_schema)?;
        if count_device_pipeline {
            crate::metrics::metrics().inc(crate::metrics::Counter::DevicePipelines);
        }
        Ok(Some(RecordBatch::new_empty(arrow_schema)))
    };

    // shortcut: DIRECT_MAX_SLOTS = 4_194_304 (~33.5 MiB accumulator working set); wider sparse
    // key domains fall through to `compile_fused_groupby_kernel` open-addressing hash + compaction.
    const DIRECT_MAX_SLOTS: i128 = 4_194_304;
    let key_out_cols: Vec<usize> = fused_keys.iter().map(|gk| gk.out_col).collect();
    let inferred_out_bounds = infer_key_output_bounds(
        pre_spec,
        &key_out_cols,
        input_ptrs,
        &known_input_bounds,
        n_rows,
        &stream,
    );
    let mut direct_bounds: Option<Vec<(i64, u32)>> = Some(Vec::with_capacity(n_keys));
    let mut known_large_span = false;
    for gk in &fused_keys {
        let Some((lo, hi)) = inferred_out_bounds.get(gk.out_col).copied().flatten() else {
            direct_bounds = None;
            break;
        };
        let span = i128::from(hi) - i128::from(lo) + 1;
        if span <= 0 || span > DIRECT_MAX_SLOTS {
            if span > DIRECT_MAX_SLOTS {
                known_large_span = true;
            }
            direct_bounds = None;
            break;
        }
        if let Some(v) = &mut direct_bounds {
            v.push((lo, span as u32));
        }
    }
    let has_dec_minmax = fused_aggs.iter().any(|a| {
        matches!(
            a,
            FusedGroupAgg::Reduce {
                op: ReduceOp::Min | ReduceOp::Max,
                in_dtype: DataType::Decimal128(_, _),
                ..
            }
        )
    });
    let direct_plan = if has_dec_minmax || any_nullable_agg {
        None
    } else {
        direct_bounds.and_then(|b| {
            if b.len() == 2 {
                let (sp0, sp1) = (b[0].1, b[1].1);
                let total_exact = i128::from(sp0).checked_mul(i128::from(sp1))?;
                if !(1..=DIRECT_MAX_SLOTS).contains(&total_exact) {
                    known_large_span = true;
                    return None;
                }
                // Odd row stride (`sp1 | 1`) breaks power-of-2 L2 cache-slice / GDDR6 channel
                // aliasing across `k0` rows while keeping strict `(k0, k1)` ascending slot order.
                let sp1_odd = sp1 | 1;
                let total_odd = i128::from(sp0).saturating_mul(i128::from(sp1_odd));
                if sp0 > 1 && total_odd <= DIRECT_MAX_SLOTS {
                    Some((total_odd as usize, sp1_odd, b))
                } else {
                    Some((total_exact as usize, sp1, b))
                }
            } else {
                Some((b[0].1 as usize, 1, b))
            }
        })
    };

    if let Some((r_slots, span1_stride, key_bounds)) = direct_plan {
        let count_agg_idx = fused_aggs
            .iter()
            .position(|a| matches!(a, FusedGroupAgg::CountRow));
        let mut owned_fp_dicts: Vec<GpuVec<i64>> = Vec::new();
        let mut fp_spec_opt: Option<KernelSpec> = None;
        let mut fp_input_ptrs: Vec<CUdeviceptr> = Vec::new();
        let mut fp_input_encodings: Vec<crate::plan::physical_plan::ColumnEncoding> = Vec::new();
        let mut fp_dict_ptrs: Vec<CUdeviceptr> = Vec::new();
        let mut fp_dict_lens: Vec<Option<usize>> = Vec::new();
        let mut fp_aggs = fused_aggs.clone();
        let mut fp_meta: Vec<Option<(f64, bool)>> = vec![None; fused_aggs.len()];
        if validity_ptrs.is_empty() && n_rows >= 4_096 && !all_raw_inputs {
            if let Some(rw) = try_rewrite_fixed_point_aggs(
                pre_spec_no_val,
                &fused_aggs,
                &known_input_bounds,
                &known_fixed_bounds,
                input_ptrs,
                input_encodings,
                dict_ptrs,
                &resolved.dict_lens,
                &resolved.host_dicts,
                count_agg_idx.is_some(),
                n_rows,
                &stream,
            )? {
                fp_spec_opt = Some(rw.spec);
                fp_aggs = rw.aggs;
                fp_input_ptrs = rw.input_ptrs;
                fp_input_encodings = rw.input_encodings;
                fp_dict_ptrs = rw.dict_ptrs;
                fp_dict_lens = rw.dict_lens;
                owned_fp_dicts = rw.owned_dicts;
                fp_meta = rw.meta;
            }
        }
        let pre_spec_no_val = fp_spec_opt.as_ref().unwrap_or(pre_spec_no_val);
        let fused_aggs = &fp_aggs;
        let input_ptrs = if fp_spec_opt.is_some() {
            fp_input_ptrs.as_slice()
        } else {
            input_ptrs
        };
        let input_encodings = if fp_spec_opt.is_some() {
            fp_input_encodings.as_slice()
        } else {
            input_encodings
        };
        let dict_ptrs = if fp_spec_opt.is_some() {
            fp_dict_ptrs.as_slice()
        } else {
            dict_ptrs
        };
        let dict_lens = if fp_spec_opt.is_some() {
            fp_dict_lens.as_slice()
        } else {
            &resolved.dict_lens
        };
        if all_raw_inputs
            && validity_ptrs.is_empty()
            && r_slots > 65_536
            && r_slots <= 1_048_576
            && n_rows >= 200_000
            && supports_fused_partitioned_aggs(fused_aggs)
            && PartScatterBuf::within_vram_budget(fused_aggs, 4, n_rows)
            && ((fused_keys.len() == 1
                && fused_keys[0].dtype == DataType::Int32
                && i32::try_from(key_bounds[0].0).is_ok())
                || (fused_keys.len() == 2
                    && fused_keys[0].dtype == DataType::Int32
                    && fused_keys[1].dtype == DataType::Int32
                    && i32::try_from(key_bounds[0].0).is_ok()
                    && i32::try_from(key_bounds[1].0).is_ok()))
        {
            let bounds = if fused_keys.len() == 1 {
                DirectBounds::OneKey {
                    lo0: key_bounds[0].0 as i32,
                    r_slots: r_slots as u32,
                }
            } else {
                DirectBounds::TwoKey {
                    lo0: key_bounds[0].0 as i32,
                    lo1: key_bounds[1].0 as i32,
                    span1_stride,
                    r_slots: r_slots as u32,
                }
            };
            if let Some(batch) = try_execute_fused_direct_radix(
                pre_spec_no_val,
                aggregate,
                input_ptrs,
                0,
                &fused_keys,
                fused_aggs,
                n_rows_u32,
                Some(bounds),
                count_device_pipeline,
                &stream,
            )? {
                return Ok(Some(batch));
            }
        }
        let can_shmem_aggs = !fused_aggs.iter().any(|a| {
            matches!(
                a,
                FusedGroupAgg::CountCol { .. }
                    | FusedGroupAgg::Reduce {
                        op: ReduceOp::Min | ReduceOp::Max,
                        in_dtype: DataType::Float32
                            | DataType::Float64
                            | DataType::Decimal128(_, _),
                        ..
                    }
                    | FusedGroupAgg::Reduce {
                        op: ReduceOp::Sum,
                        in_dtype: DataType::Int64 | DataType::Decimal128(_, _),
                        ..
                    }
                    | FusedGroupAgg::Avg {
                        in_dtype: DataType::Decimal128(_, _),
                        ..
                    }
            )
        });
        let shmem_slots = if r_slots <= 1024 && can_shmem_aggs {
            let pres_b = r_slots.div_ceil(4) * 4;
            let cnt_b = if needs_count { r_slots * 4 } else { 0 };
            let agg_b: usize = fused_aggs
                .iter()
                .map(|a| match *a {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
                    FusedGroupAgg::Reduce {
                        op: ReduceOp::Min | ReduceOp::Max,
                        in_dtype: DataType::Int32 | DataType::Date32,
                        ..
                    } => r_slots * 4,
                    _ => r_slots * 8,
                })
                .sum();
            (pres_b + cnt_b + agg_b <= 24_576).then_some(r_slots as u32)
        } else {
            None
        };

        const TILE_SLOTS: usize = 2048;
        const RADIX_SCATTER_BLOCKS: u32 = 60;
        const RADIX_SCATTER_THREADS: u32 = 512;
        const RADIX_MAX_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
        let is_i64_tmp: Vec<bool> = fused_aggs
            .iter()
            .enumerate()
            .map(|(i, a)| {
                fp_meta[i].is_some()
                    || matches!(
                        a,
                        FusedGroupAgg::Reduce {
                            in_dtype: DataType::Int64,
                            ..
                        }
                    )
            })
            .collect();
        let tile_shmem_bytes: usize = 256
            + if needs_count { TILE_SLOTS * 4 } else { 0 }
            + fused_aggs
                .iter()
                .map(|a| match *a {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
                    FusedGroupAgg::Reduce {
                        op: ReduceOp::Min | ReduceOp::Max,
                        in_dtype: DataType::Int32 | DataType::Date32,
                        ..
                    } => TILE_SLOTS * 4,
                    _ => TILE_SLOTS * 8,
                })
                .sum::<usize>();
        let val_row_bytes: usize = fused_aggs
            .iter()
            .enumerate()
            .map(|(i, a)| {
                if is_i64_tmp[i] {
                    return 8;
                }
                match *a {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
                    FusedGroupAgg::Reduce {
                        in_dtype: DataType::Int32 | DataType::Date32 | DataType::Float32,
                        ..
                    } => 4,
                    _ => 8,
                }
            })
            .sum();
        let scratch_bytes = n_rows.saturating_mul(2 + val_row_bytes);
        let use_radix_tiles = all_raw_inputs
            && validity_ptrs.is_empty()
            && can_shmem_aggs
            && r_slots > 131_072
            && n_rows >= 262_144
            && tile_shmem_bytes <= 45_056
            && scratch_bytes <= RADIX_MAX_SCRATCH_BYTES
            && {
                let pooled = crate::cuda::mem_pool::POOL.total_pooled_bytes();
                let driver_free = cuda_sys::mem_get_info().map_or(0, |(f, _)| f);
                scratch_bytes <= driver_free.saturating_add(pooled) / 3
            };

        const DIRECT_UNPACK_ENTRY: &str = "bolt_direct_unpack";
        let n_words = r_slots.div_ceil(32);
        let mut min0_u64 = key_bounds[0].0 as u64;
        let mut min1_u64 = key_bounds.get(1).map_or(0, |x| x.0 as u64);
        let mut span1_u32 = span1_stride;

        let (present_bits, count_buf, acc_bufs, split_u32_sum) = if use_radix_tiles {
            const RADIX_COUNT_ENTRY: &str = "bolt_radix_count";
            const RADIX_SCATTER_ENTRY: &str = "bolt_radix_scatter";
            const RADIX_TILE_ENTRY: &str = "bolt_radix_tile_agg";

            let count_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                RADIX_COUNT_ENTRY,
                &(
                    "radix_cnt_v2",
                    &pre_spec_no_val,
                    &fused_keys,
                    input_encodings,
                ),
                None,
                || {
                    compile_radix_count_kernel(
                        pre_spec_no_val,
                        &fused_keys,
                        RADIX_COUNT_ENTRY,
                        input_encodings,
                    )
                },
            )?;
            let scatter_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                RADIX_SCATTER_ENTRY,
                &(
                    "radix_scat_v2",
                    &pre_spec_no_val,
                    &fused_keys,
                    &fused_aggs,
                    input_encodings,
                ),
                None,
                || {
                    compile_radix_scatter_kernel(
                        pre_spec_no_val,
                        &fused_keys,
                        fused_aggs,
                        RADIX_SCATTER_ENTRY,
                        input_encodings,
                    )
                },
            )?;
            let tile_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                RADIX_TILE_ENTRY,
                &("radix_tile_v2", &fused_aggs, &is_i64_tmp),
                None,
                || compile_radix_tile_agg_kernel(fused_aggs, RADIX_TILE_ENTRY, &is_i64_tmp),
            )?;
            let count_fn = count_mod.function(RADIX_COUNT_ENTRY)?;
            let scatter_fn = scatter_mod.function(RADIX_SCATTER_ENTRY)?;
            let tile_fn = tile_mod.function(RADIX_TILE_ENTRY)?;

            let n_parts = r_slots.div_ceil(TILE_SLOTS);
            debug_assert!(n_parts <= 2048);
            let m_hist = n_parts * (RADIX_SCATTER_BLOCKS as usize);
            let n_hblocks = m_hist.div_ceil(PRE_BLOCK_SIZE as usize).max(1);
            debug_assert!(n_hblocks <= 1024);

            let block_hist = GpuVec::<u32>::uninit(m_hist)?;
            let block_offs = GpuVec::<u32>::uninit(m_hist)?;
            let hscan_btot = GpuVec::<u32>::uninit(n_hblocks)?;
            let hscan_bbases = GpuVec::<u32>::uninit(n_hblocks)?;
            let total_surv_gpu = GpuVec::<u32>::uninit(1)?;
            let tmp_slot = GpuVec::<u16>::uninit(n_rows)?;
            let mut tmp_aggs: Vec<Option<OutGpuCol>> = Vec::with_capacity(fused_aggs.len());
            for (i, &fa) in fused_aggs.iter().enumerate() {
                let col = match fa {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => None,
                    FusedGroupAgg::Avg { .. } => {
                        Some(OutGpuCol::F64(GpuVec::<f64>::uninit(n_rows)?))
                    }
                    FusedGroupAgg::Reduce { in_dtype, .. } => Some(if is_i64_tmp[i] {
                        OutGpuCol::I64(GpuVec::<i64>::uninit(n_rows)?)
                    } else {
                        match in_dtype {
                            DataType::Int32 | DataType::Date32 => {
                                OutGpuCol::I32(GpuVec::<i32>::uninit(n_rows)?)
                            }
                            DataType::Float32 => OutGpuCol::F32(GpuVec::<f32>::uninit(n_rows)?),
                            DataType::Float64 => OutGpuCol::F64(GpuVec::<f64>::uninit(n_rows)?),
                            DataType::Int64 | DataType::Timestamp(_, _) => {
                                OutGpuCol::I64(GpuVec::<i64>::uninit(n_rows)?)
                            }
                            _ => unreachable!(),
                        }
                    }),
                };
                tmp_aggs.push(col);
            }

            let present_bits = GpuVec::<u32>::uninit(n_words)?;
            let count_buf = if needs_count {
                Some(GpuVec::<u32>::uninit(r_slots)?)
            } else {
                None
            };
            let mut acc_bufs: Vec<AccBuf> = Vec::with_capacity(fused_aggs.len());
            for &fa in fused_aggs {
                let ab = match fa {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => AccBuf::None,
                    FusedGroupAgg::Avg { .. } => AccBuf::F64(GpuVec::<f64>::uninit(r_slots)?),
                    FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                        (ReduceOp::Sum, DataType::Int32)
                        | (
                            ReduceOp::Min | ReduceOp::Max,
                            DataType::Int64 | DataType::Timestamp(_, _),
                        ) => AccBuf::I64(GpuVec::<i64>::uninit(r_slots)?),
                        (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                            AccBuf::F64(GpuVec::<f64>::uninit(r_slots)?)
                        }
                        (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                            AccBuf::I32(GpuVec::<i32>::uninit(r_slots)?)
                        }
                        _ => unreachable!(),
                    },
                };
                acc_bufs.push(ab);
            }

            let mut n_parts_u32 = n_rows_to_u32(n_parts)?;
            cuda_sys::ensure_ctx_current()?;

            // 1a. `bolt_radix_count`
            {
                let mut cptrs: Vec<CUdeviceptr> =
                    Vec::with_capacity(input_ptrs.len() + dict_ptrs.len() + 1);
                cptrs.extend_from_slice(input_ptrs);
                cptrs.extend_from_slice(dict_ptrs);
                cptrs.push(block_hist.device_ptr());
                let mut cparams: Vec<*mut c_void> = Vec::with_capacity(cptrs.len() + 5);
                for p in cptrs.iter_mut() {
                    cparams.push(p as *mut CUdeviceptr as *mut c_void);
                }
                cparams.push(&mut n_rows_u32 as *mut u32 as *mut c_void);
                cparams.push(&mut n_parts_u32 as *mut u32 as *mut c_void);
                cparams.push(&mut min0_u64 as *mut u64 as *mut c_void);
                if n_keys == 2 {
                    cparams.push(&mut min1_u64 as *mut u64 as *mut c_void);
                    cparams.push(&mut span1_u32 as *mut u32 as *mut c_void);
                }
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        count_fn.raw(),
                        RADIX_SCATTER_BLOCKS,
                        1,
                        1,
                        RADIX_SCATTER_THREADS,
                        1,
                        1,
                        0,
                        stream.raw(),
                        cparams.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }
                block_hist.mark_stream_use(stream.raw());
            }

            // 1b. Exclusive prefix sum over `block_hist[0..m_hist]` -> `block_offs` + `total_surv_gpu`.
            {
                let mut p_in = block_hist.device_ptr();
                let mut p_excl = block_offs.device_ptr();
                let mut p_btot = hscan_btot.device_ptr();
                let mut mh_u32 = n_rows_to_u32(m_hist)?;
                let mut p1: [*mut c_void; 4] = [
                    &mut p_in as *mut CUdeviceptr as *mut c_void,
                    &mut p_excl as *mut CUdeviceptr as *mut c_void,
                    &mut p_btot as *mut CUdeviceptr as *mut c_void,
                    &mut mh_u32 as *mut u32 as *mut c_void,
                ];
                launch_res_op(RES_U32_SCAN_BLOCKS, m_hist, &mut p1, &stream)?;
                block_offs.mark_stream_use(stream.raw());
                hscan_btot.mark_stream_use(stream.raw());

                let mut p_bbases = hscan_bbases.device_ptr();
                let mut p_tsurv = total_surv_gpu.device_ptr();
                let mut nhb_u32 = n_rows_to_u32(n_hblocks)?;
                let mut p2: [*mut c_void; 4] = [
                    &mut p_btot as *mut CUdeviceptr as *mut c_void,
                    &mut p_bbases as *mut CUdeviceptr as *mut c_void,
                    &mut p_tsurv as *mut CUdeviceptr as *mut c_void,
                    &mut nhb_u32 as *mut u32 as *mut c_void,
                ];
                launch_res_grid_op(RES_BLOCK_SCAN, 1, 1024, &mut p2, &stream)?;
                hscan_bbases.mark_stream_use(stream.raw());
                total_surv_gpu.mark_stream_use(stream.raw());

                let mut p3: [*mut c_void; 3] = [
                    &mut p_excl as *mut CUdeviceptr as *mut c_void,
                    &mut p_bbases as *mut CUdeviceptr as *mut c_void,
                    &mut mh_u32 as *mut u32 as *mut c_void,
                ];
                launch_res_op(RES_U32_ADD_BASES, m_hist, &mut p3, &stream)?;
            }

            // 1c. `bolt_radix_scatter`
            {
                let mut sptrs: Vec<CUdeviceptr> =
                    Vec::with_capacity(input_ptrs.len() + dict_ptrs.len() + 2 + tmp_aggs.len());
                sptrs.extend_from_slice(input_ptrs);
                sptrs.extend_from_slice(dict_ptrs);
                sptrs.push(block_offs.device_ptr());
                sptrs.push(tmp_slot.device_ptr());
                for c in tmp_aggs.iter().flatten() {
                    sptrs.push(c.ptr());
                }
                let mut sparams: Vec<*mut c_void> = Vec::with_capacity(sptrs.len() + 5);
                for p in sptrs.iter_mut() {
                    sparams.push(p as *mut CUdeviceptr as *mut c_void);
                }
                sparams.push(&mut n_rows_u32 as *mut u32 as *mut c_void);
                sparams.push(&mut n_parts_u32 as *mut u32 as *mut c_void);
                sparams.push(&mut min0_u64 as *mut u64 as *mut c_void);
                if n_keys == 2 {
                    sparams.push(&mut min1_u64 as *mut u64 as *mut c_void);
                    sparams.push(&mut span1_u32 as *mut u32 as *mut c_void);
                }
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        scatter_fn.raw(),
                        RADIX_SCATTER_BLOCKS,
                        1,
                        1,
                        RADIX_SCATTER_THREADS,
                        1,
                        1,
                        0,
                        stream.raw(),
                        sparams.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }
                tmp_slot.mark_stream_use(stream.raw());
                for c in tmp_aggs.iter().flatten() {
                    c.mark_stream_use(stream.raw());
                }
            }

            // 2. `bolt_radix_tile_agg`
            {
                let mut tptrs: Vec<CUdeviceptr> =
                    Vec::with_capacity(4 + tmp_aggs.len() + 1 + acc_bufs.len());
                tptrs.push(block_offs.device_ptr());
                tptrs.push(total_surv_gpu.device_ptr());
                tptrs.push(tmp_slot.device_ptr());
                for c in tmp_aggs.iter().flatten() {
                    tptrs.push(c.ptr());
                }
                tptrs.push(present_bits.device_ptr());
                if let Some(cb) = &count_buf {
                    tptrs.push(cb.device_ptr());
                }
                for ab in &acc_bufs {
                    if let Some(p) = ab.ptr() {
                        tptrs.push(p);
                    }
                }
                let mut sblocks_u32 = RADIX_SCATTER_BLOCKS;
                let mut r_slots_u32 = n_rows_to_u32(r_slots)?;
                let mut nw_u32 = n_rows_to_u32(n_words)?;
                let mut tparams: Vec<*mut c_void> = Vec::with_capacity(tptrs.len() + 4);
                for p in tptrs.iter_mut() {
                    tparams.push(p as *mut CUdeviceptr as *mut c_void);
                }
                tparams.push(&mut n_parts_u32 as *mut u32 as *mut c_void);
                tparams.push(&mut sblocks_u32 as *mut u32 as *mut c_void);
                tparams.push(&mut r_slots_u32 as *mut u32 as *mut c_void);
                tparams.push(&mut nw_u32 as *mut u32 as *mut c_void);
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        tile_fn.raw(),
                        n_parts_u32,
                        1,
                        1,
                        FUSED_GROUPBY_BLOCK_SIZE,
                        1,
                        1,
                        0,
                        stream.raw(),
                        tparams.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }
                present_bits.mark_stream_use(stream.raw());
                if let Some(cb) = &count_buf {
                    cb.mark_stream_use(stream.raw());
                }
                for ab in &acc_bufs {
                    match ab {
                        AccBuf::None => {}
                        AccBuf::I32(v) => v.mark_stream_use(stream.raw()),
                        AccBuf::I64(v) => v.mark_stream_use(stream.raw()),
                        AccBuf::F32(v) => v.mark_stream_use(stream.raw()),
                        AccBuf::F64(v) => v.mark_stream_use(stream.raw()),
                        AccBuf::Pair128(v) | AccBuf::Sum192(v) | AccBuf::DecMinMax(v) => {
                            v.mark_stream_use(stream.raw())
                        }
                    }
                }
            }
            (
                present_bits,
                count_buf,
                acc_bufs,
                vec![false; fused_aggs.len()],
            )
        } else {
            const DIRECT_GB_ENTRY: &str = "bolt_direct_groupby";
            let mut shmem_budget = if let Some(s_slots) = shmem_slots {
                let s = s_slots as usize;
                let per_warp = s <= 64;
                let mult = if per_warp {
                    (FUSED_GROUPBY_BLOCK_SIZE / 32) as usize
                } else {
                    1
                };
                s.div_ceil(4) * 4
                    + (if needs_count { s * 4 * mult } else { 0 })
                    + fused_aggs
                        .iter()
                        .map(|a| match *a {
                            FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
                            FusedGroupAgg::Reduce {
                                op: ReduceOp::Min | ReduceOp::Max,
                                in_dtype: DataType::Int32 | DataType::Date32,
                                ..
                            } => s * 4 * mult,
                            _ => s * 8 * mult,
                        })
                        .sum::<usize>()
            } else {
                0
            };
            let mut dict_shmem_lens: Vec<Option<u32>> = vec![None; input_encodings.len()];
            if n_rows >= 4_096 {
                for (i, &enc) in input_encodings.iter().enumerate() {
                    if !enc.is_dict() {
                        continue;
                    }
                    if let Some(len) = dict_lens.get(i).copied().flatten() {
                        if len > 0 && len <= 512 && shmem_budget + len * 8 <= 24_576 {
                            dict_shmem_lens[i] = Some(len as u32);
                            shmem_budget += len * 8;
                        }
                    }
                }
            }
            let gb_grid = if shmem_slots.is_some() {
                grid_x.min(240)
            } else {
                grid_x.min(4096)
            };
            let max_rows_per_block = n_rows
                .div_ceil((gb_grid.max(1) as usize) * (FUSED_GROUPBY_BLOCK_SIZE as usize))
                .saturating_mul(FUSED_GROUPBY_BLOCK_SIZE as usize);
            let shmem_i32_sum: Vec<bool> = fused_aggs
                .iter()
                .enumerate()
                .map(|(i, agg)| {
                    if shmem_slots.is_none() || fp_meta[i].is_some() {
                        return false;
                    }
                    let FusedGroupAgg::Reduce {
                        out_col,
                        op: ReduceOp::Sum,
                        in_dtype: DataType::Int32,
                    } = *agg
                    else {
                        return false;
                    };
                    let Some(src_reg) = pre_spec_no_val.ops.iter().find_map(|op| match *op {
                        Op::Store {
                            col_idx,
                            src,
                            dtype: DataType::Int32,
                        } if col_idx == out_col => Some(src),
                        _ => None,
                    }) else {
                        return false;
                    };
                    let Some(in_col) = pre_spec_no_val.ops.iter().find_map(|op| match *op {
                        Op::LoadColumn { dst, col_idx, .. } if dst == src_reg => Some(col_idx),
                        _ => None,
                    }) else {
                        return false;
                    };
                    known_input_bounds
                        .get(in_col)
                        .copied()
                        .flatten()
                        .is_some_and(|(lo, hi)| {
                            i128::from(lo.abs().max(hi.abs()))
                                .saturating_mul(max_rows_per_block as i128)
                                <= i128::from(i32::MAX)
                        })
                })
                .collect();
            let l2_bytes = crate::cuda::cuda_sys::l2_cache_bytes();
            let raw_table_bytes =
                r_slots * (fused_aggs.len() * 8 + if needs_count { 4 } else { 0 });
            let split_u32_sum: Vec<bool> = fused_aggs
                .iter()
                .map(|agg| {
                    shmem_slots.is_none()
                        && l2_bytes > 0
                        && raw_table_bytes > l2_bytes
                        && matches!(
                            *agg,
                            FusedGroupAgg::Reduce {
                                op: ReduceOp::Sum,
                                in_dtype: DataType::Int32,
                                ..
                            }
                        )
                })
                .collect();
            let gb_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                DIRECT_GB_ENTRY,
                &(
                    "direct_gb_v13",
                    shmem_slots,
                    &dict_shmem_lens,
                    &shmem_i32_sum,
                    &split_u32_sum,
                    &pre_spec_no_val,
                    &fused_keys,
                    &fused_aggs,
                    input_encodings,
                ),
                None,
                || {
                    compile_direct_groupby_kernel_encoded(
                        pre_spec_no_val,
                        &fused_keys,
                        fused_aggs,
                        shmem_slots,
                        DIRECT_GB_ENTRY,
                        input_encodings,
                        &dict_shmem_lens,
                        &shmem_i32_sum,
                        &split_u32_sum,
                    )
                },
            )?;
            let gb_fn = gb_mod.function(DIRECT_GB_ENTRY)?;

            let present_bits = GpuVec::<u32>::zeros_async(n_words, stream.raw())?;
            let count_buf = if needs_count {
                Some(GpuVec::<u32>::zeros_async(r_slots, stream.raw())?)
            } else {
                None
            };
            let Some(acc_bufs) = alloc_acc_bufs(r_slots)? else {
                return Ok(None);
            };

            let mut ptrs: Vec<CUdeviceptr> = Vec::with_capacity(
                input_ptrs.len() + validity_ptrs.len() + dict_ptrs.len() + 2 + acc_bufs.len(),
            );
            ptrs.extend_from_slice(input_ptrs);
            ptrs.extend_from_slice(validity_ptrs);
            ptrs.extend_from_slice(dict_ptrs);
            ptrs.push(present_bits.device_ptr());
            if let Some(cb) = &count_buf {
                ptrs.push(cb.device_ptr());
            }
            for ab in &acc_bufs {
                if let Some(p) = ab.ptr() {
                    ptrs.push(p);
                }
            }

            let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 4);
            for p in ptrs.iter_mut() {
                params.push(p as *mut CUdeviceptr as *mut c_void);
            }
            params.push(&mut n_rows_u32 as *mut u32 as *mut c_void);
            params.push(&mut min0_u64 as *mut u64 as *mut c_void);
            if n_keys == 2 {
                params.push(&mut min1_u64 as *mut u64 as *mut c_void);
                params.push(&mut span1_u32 as *mut u32 as *mut c_void);
            }
            // Key-range slices: with many groups the accumulator table exceeds L2, so atomics
            // go to DRAM. Each pass only touches `[lo, hi)` slots, trading extra streaming reads
            // of the (cheap, coalesced) inputs for L2-resident atomics.
            let active_acc_bytes: usize =
                split_u32_sum.iter().map(|&s| if s { 4 } else { 8 }).sum();
            let table_bytes = r_slots * (active_acc_bytes + if needs_count { 4 } else { 0 });
            let n_slices = direct_gb_slices(table_bytes, n_rows, r_slots, l2_bytes);
            let mut slice_args = [0u32, r_slots as u32];
            params.push(&mut slice_args[0] as *mut u32 as *mut c_void);
            params.push(&mut slice_args[1] as *mut u32 as *mut c_void);
            let mut r_slots_gb_u32 = n_rows_to_u32(r_slots)?;
            if split_u32_sum.iter().any(|&x| x) {
                params.push(&mut r_slots_gb_u32 as *mut u32 as *mut c_void);
            }

            let gb_grid = if shmem_slots.is_some() {
                grid_x.min(240)
            } else {
                grid_x.min(4096)
            };
            cuda_sys::ensure_ctx_current()?;
            let slice_step = r_slots.div_ceil(n_slices) as u32;
            for s in 0..n_slices as u32 {
                slice_args[0] = s * slice_step;
                slice_args[1] = ((s + 1) * slice_step).min(r_slots as u32);
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        gb_fn.raw(),
                        gb_grid,
                        1,
                        1,
                        FUSED_GROUPBY_BLOCK_SIZE,
                        1,
                        1,
                        0,
                        stream.raw(),
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }
            }
            drop(params);
            drop(ptrs);
            (present_bits, count_buf, acc_bufs, split_u32_sum)
        };

        // Prefix-count `present_bits` across `n_words` u32 words (`<= 131_072` words), scan
        // `block_totals` (`<= 512` blocks) into `block_bases` + `total_groups` on GPU, and launch
        // `bolt_direct_unpack` in one uninterrupted stream batch with zero H2D `block_bases` bounce.
        let n_blocks = n_words.div_ceil(PRE_BLOCK_SIZE as usize).max(1);
        debug_assert!(n_blocks <= 1024);
        let word_offs = GpuVec::<u32>::uninit(n_words)?;
        let block_totals = GpuVec::<u32>::uninit(n_blocks)?;
        let block_bases = GpuVec::<u32>::uninit(n_blocks)?;
        let total_groups_gpu = GpuVec::<u32>::uninit(1)?;
        {
            let mut p_bits = present_bits.device_ptr();
            let mut p_woffs = word_offs.device_ptr();
            let mut p_btot = block_totals.device_ptr();
            let mut nw_u32 = n_rows_to_u32(n_words)?;
            let mut cparams: [*mut c_void; 4] = [
                &mut p_bits as *mut CUdeviceptr as *mut c_void,
                &mut p_woffs as *mut CUdeviceptr as *mut c_void,
                &mut p_btot as *mut CUdeviceptr as *mut c_void,
                &mut nw_u32 as *mut u32 as *mut c_void,
            ];
            launch_res_op(RES_BITSET_COUNTS, n_words, &mut cparams, &stream)?;
            word_offs.mark_stream_use(stream.raw());
            block_totals.mark_stream_use(stream.raw());
        }
        {
            let mut p_btot = block_totals.device_ptr();
            let mut p_bbases = block_bases.device_ptr();
            let mut p_tot = total_groups_gpu.device_ptr();
            let mut nb_u32 = n_rows_to_u32(n_blocks)?;
            let mut sparams: [*mut c_void; 4] = [
                &mut p_btot as *mut CUdeviceptr as *mut c_void,
                &mut p_bbases as *mut CUdeviceptr as *mut c_void,
                &mut p_tot as *mut CUdeviceptr as *mut c_void,
                &mut nb_u32 as *mut u32 as *mut c_void,
            ];
            launch_res_grid_op(RES_BLOCK_SCAN, 1, 1024, &mut sparams, &stream)?;
            block_bases.mark_stream_use(stream.raw());
            total_groups_gpu.mark_stream_use(stream.raw());
        }

        let fp_scales: Vec<Option<f64>> = fp_meta
            .iter()
            .map(|m| match *m {
                Some((scale, false)) => Some(scale),
                _ => None,
            })
            .collect();
        let fp_scale_bits: Vec<Option<u64>> =
            fp_scales.iter().map(|o| o.map(f64::to_bits)).collect();
        let mut out_key_cols: Vec<OutGpuCol> = Vec::with_capacity(n_keys);
        for gk in &fused_keys {
            out_key_cols.push(alloc_key_out_col(gk.dtype, r_slots)?);
        }
        let mut out_agg_cols: Vec<OutGpuCol> = Vec::with_capacity(fused_aggs.len());
        for (i, &fa) in fused_aggs.iter().enumerate() {
            if fp_scales[i].is_some() {
                out_agg_cols.push(OutGpuCol::F64(GpuVec::<f64>::uninit(r_slots)?));
            } else {
                out_agg_cols.push(alloc_agg_out_col(fa, r_slots)?);
            }
        }

        let unpack_mod = module_cache::get_or_build_debug_keyed(
            module_path!(),
            DIRECT_UNPACK_ENTRY,
            &(
                "direct_unpack_v3",
                &fused_keys,
                &fused_aggs,
                &split_u32_sum,
                &fp_scale_bits,
            ),
            None,
            || {
                compile_direct_unpack_kernel(
                    &fused_keys,
                    fused_aggs,
                    DIRECT_UNPACK_ENTRY,
                    &split_u32_sum,
                    &fp_scales,
                )
            },
        )?;
        let unpack_fn = unpack_mod.function(DIRECT_UNPACK_ENTRY)?;

        let mut uptrs: Vec<CUdeviceptr> =
            Vec::with_capacity(4 + acc_bufs.len() + n_keys + fused_aggs.len());
        uptrs.push(present_bits.device_ptr());
        uptrs.push(word_offs.device_ptr());
        uptrs.push(block_bases.device_ptr());
        if let Some(cb) = &count_buf {
            uptrs.push(cb.device_ptr());
        }
        for ab in &acc_bufs {
            if let Some(p) = ab.ptr() {
                uptrs.push(p);
            }
        }
        for kc in &out_key_cols {
            uptrs.push(kc.ptr());
        }
        for ac in &out_agg_cols {
            uptrs.push(ac.ptr());
        }
        let mut r_slots_u32 = n_rows_to_u32(r_slots)?;

        let mut uparams: Vec<*mut c_void> = Vec::with_capacity(uptrs.len() + 4);
        for p in uptrs.iter_mut() {
            uparams.push(p as *mut CUdeviceptr as *mut c_void);
        }
        uparams.push(&mut r_slots_u32 as *mut u32 as *mut c_void);
        uparams.push(&mut min0_u64 as *mut u64 as *mut c_void);
        if n_keys == 2 {
            uparams.push(&mut min1_u64 as *mut u64 as *mut c_void);
            uparams.push(&mut span1_u32 as *mut u32 as *mut c_void);
        }
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                unpack_fn.raw(),
                grid_x_for(r_slots_u32, FUSED_GROUPBY_BLOCK_SIZE),
                1,
                1,
                FUSED_GROUPBY_BLOCK_SIZE,
                1,
                1,
                0,
                stream.raw(),
                uparams.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
        for kc in &out_key_cols {
            kc.mark_stream_use(stream.raw());
        }
        for ac in &out_agg_cols {
            ac.mark_stream_use(stream.raw());
        }
        drop(uparams);
        drop(uptrs);

        // When `r_slots <= 16_384`, enqueue all D2H copies up front so the entire query drains in
        // a single `stream.synchronize()` and truncates the pooled pinned buffers in-place.
        let (pending_keys, pending_aggs) = if r_slots <= 16_384 {
            let tot_pinned = total_groups_gpu.to_pinned_async(stream.raw())?;
            let mut pkeys: Vec<PendingPinned> = Vec::with_capacity(n_keys);
            for kc in &out_key_cols {
                pkeys.push(enqueue_download(kc)?);
            }
            let mut paggs: Vec<PendingPinned> = Vec::with_capacity(fused_aggs.len());
            for ac in &out_agg_cols {
                paggs.push(enqueue_download(ac)?);
            }
            stream.synchronize()?;
            let total_groups = tot_pinned.as_slice()[0] as usize;
            if total_groups == 0 {
                return finish_empty();
            }
            for pk in &mut pkeys {
                unsafe { pk.truncate_groups(total_groups) };
            }
            for pa in &mut paggs {
                unsafe { pa.truncate_groups(total_groups) };
            }
            (pkeys, paggs)
        } else {
            let tot_pinned = total_groups_gpu.to_pinned_async(stream.raw())?;
            stream.synchronize()?;
            let total_groups = tot_pinned.as_slice()[0] as usize;
            if total_groups == 0 {
                return finish_empty();
            }
            let mut pkeys: Vec<PendingPinned> = Vec::with_capacity(n_keys);
            for kc in &out_key_cols {
                pkeys.push(enqueue_download_prefix(kc, total_groups)?);
            }
            let mut paggs: Vec<PendingPinned> = Vec::with_capacity(fused_aggs.len());
            for ac in &out_agg_cols {
                paggs.push(enqueue_download_prefix(ac, total_groups)?);
            }
            stream.synchronize()?;
            (pkeys, paggs)
        };

        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(n_keys + fused_aggs.len());
        for (pk, gk) in pending_keys.into_iter().zip(fused_keys.iter()) {
            arrays.push(pinned_to_key_array(pk, gk.dtype)?);
        }
        let fp_counts: Option<Vec<i64>> = if fp_meta.iter().any(|m| matches!(m, Some((_, true)))) {
            count_agg_idx.and_then(|ci| match &pending_aggs[ci] {
                PendingPinned::I64(b) => Some(b.as_slice().to_vec()),
                _ => None,
            })
        } else {
            None
        };
        for (i, pa) in pending_aggs.into_iter().enumerate() {
            let out_dtype = aggregate.output_schema.fields[n_keys + i].dtype;
            if let (Some((scale, is_avg)), PendingPinned::I64(b)) = (fp_meta[i], &pa) {
                let vals: Vec<f64> = if is_avg {
                    let cnts = fp_counts.as_ref().expect("fp avg requires count");
                    b.as_slice()
                        .iter()
                        .zip(cnts.iter())
                        .map(|(&v, &c)| (v as f64) / ((c as f64) * scale))
                        .collect()
                } else {
                    b.as_slice().iter().map(|&v| (v as f64) / scale).collect()
                };
                arrays.push(Arc::new(Float64Array::from(vals)) as ArrayRef);
            } else {
                arrays.push(pinned_to_agg_array(pa, out_dtype)?);
            }
        }
        drop(owned_fp_dicts);
        let arrow_schema = build_output_arrow_schema(&aggregate.output_schema, &arrays)?;
        if count_device_pipeline {
            crate::metrics::metrics().inc(crate::metrics::Counter::DevicePipelines);
        }
        return Ok(Some(RecordBatch::try_new(arrow_schema, arrays).map_err(
            |e| {
                BoltError::Other(format!(
                    "failed to build resident GROUP BY RecordBatch: {e}"
                ))
            },
        )?));
    }

    // 3B. Open-addressing fused hash-table path with active-slot GPU compaction (<= 64-bit packed key).
    if total_key_bits > 64 {
        return Ok(None);
    }
    const FUSED_GB_ENTRY: &str = "bolt_fused_groupby";
    let module = module_cache::get_or_build_debug_keyed(
        module_path!(),
        FUSED_GB_ENTRY,
        &(
            "fused_gb_v5",
            pre_spec_no_val,
            &fused_keys,
            &fused_aggs,
            input_encodings,
        ),
        None,
        || {
            compile_fused_groupby_kernel_encoded(
                pre_spec_no_val,
                &fused_keys,
                &fused_aggs,
                FUSED_GB_ENTRY,
                input_encodings,
            )
        },
    )?;
    let function = module.function(FUSED_GB_ENTRY)?;

    let max_k = next_pow2(n_rows.saturating_mul(2).saturating_add(16)).clamp(64, 1 << 24);
    let mut k = if max_k <= 65_536 {
        max_k
    } else if known_large_span && n_rows >= 524_288 {
        2_097_152.min(max_k)
    } else {
        65_536
    };

    let (keys_table, group_slots, count_buf, acc_bufs, val_cnt_bufs, n_groups) = loop {
        let Ok(mut k_u32) = u32::try_from(k) else {
            return Ok(None);
        };
        let mut max_probes_u32 = if k < max_k { k.min(64) as u32 } else { k_u32 };

        let mut kt = GpuVec::<i64>::uninit(k)?;
        fill_device_b64(&mut kt, I64_EMPTY_SENTINEL as u64, k, &stream)?;
        let gslots = GpuVec::<u32>::uninit(k)?;
        gslots.mark_stream_use(stream.raw());
        let cbuf = if needs_count {
            Some(GpuVec::<u32>::zeros_async(k, stream.raw())?)
        } else {
            None
        };
        let Some(abufs) = alloc_acc_bufs(k)? else {
            return Ok(None);
        };
        let mut vcbufs: Vec<Option<GpuVec<u32>>> = Vec::with_capacity(fused_aggs.len());
        for &need_vc in &agg_has_val_cnt {
            if need_vc {
                vcbufs.push(Some(GpuVec::<u32>::zeros_async(k, stream.raw())?));
            } else {
                vcbufs.push(None);
            }
        }
        // status = [overflow, sentinel_hit, n_groups]
        let status = GpuVec::<u32>::zeros_async(3, stream.raw())?;

        let mut ptrs: Vec<CUdeviceptr> = Vec::with_capacity(
            input_ptrs.len()
                + validity_ptrs.len()
                + dict_ptrs.len()
                + 4
                + abufs.len()
                + vcbufs.len(),
        );
        ptrs.extend_from_slice(input_ptrs);
        ptrs.extend_from_slice(validity_ptrs);
        ptrs.extend_from_slice(dict_ptrs);
        ptrs.push(kt.device_ptr());
        ptrs.push(gslots.device_ptr());
        if let Some(cb) = &cbuf {
            ptrs.push(cb.device_ptr());
        }
        for ab in &abufs {
            if let Some(p) = ab.ptr() {
                ptrs.push(p);
            }
        }
        for vcb in vcbufs.iter().flatten() {
            ptrs.push(vcb.device_ptr());
        }
        ptrs.push(status.device_ptr());

        let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 3);
        for p in ptrs.iter_mut() {
            params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        params.push(&mut n_rows_u32 as *mut u32 as *mut c_void);
        params.push(&mut k_u32 as *mut u32 as *mut c_void);
        params.push(&mut max_probes_u32 as *mut u32 as *mut c_void);

        cuda_sys::ensure_ctx_current()?;
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                function.raw(),
                grid_x.min(4096),
                1,
                1,
                FUSED_GROUPBY_BLOCK_SIZE,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
        drop(params);
        drop(ptrs);

        let st_pinned = status.to_pinned_async(stream.raw())?;
        stream.synchronize()?;
        let st = st_pinned.as_slice();
        if st[1] != 0 {
            return Ok(None);
        }
        if st[0] == 0 {
            break (kt, gslots, cbuf, abufs, vcbufs, st[2] as usize);
        }
        drop(st_pinned);
        if k >= max_k {
            return Ok(None);
        }
        if all_raw_inputs
            && k == 65_536
            && validity_ptrs.is_empty()
            && supports_fused_partitioned_aggs(&fused_aggs)
            && PartScatterBuf::within_vram_budget(&fused_aggs, 8, n_rows)
        {
            if let Some(res) = try_execute_fused_partitioned(
                pre_spec_no_val,
                aggregate,
                input_ptrs,
                &fused_keys,
                &fused_aggs,
                &key_components,
                n_rows_u32,
                fused_keys.len() == 2
                    || matches!(
                        fused_keys[0].dtype,
                        DataType::Int64 | DataType::Float64 | DataType::Timestamp(_, _)
                    ),
                count_device_pipeline,
                &stream,
            )? {
                return Ok(res);
            }
        }
        k = if k == 65_536 && max_k >= 2_097_152 {
            2_097_152
        } else {
            (k.saturating_mul(8)).min(max_k)
        };
    };

    if n_groups == 0 {
        return finish_empty();
    }

    const HASH_UNPACK_ENTRY: &str = "bolt_hash_unpack";
    let emit_packed = n_groups <= 65_536;
    let unpack_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        HASH_UNPACK_ENTRY,
        &(
            "hash_unpack_v2",
            emit_packed,
            &fused_keys,
            &fused_aggs,
            &agg_has_val_cnt,
        ),
        None,
        || {
            compile_hash_unpack_kernel(
                &fused_keys,
                &fused_aggs,
                &agg_has_val_cnt,
                emit_packed,
                HASH_UNPACK_ENTRY,
            )
        },
    )?;
    let unpack_fn = unpack_mod.function(HASH_UNPACK_ENTRY)?;

    let packed_keys_out = if emit_packed {
        Some(GpuVec::<i64>::uninit(n_groups)?)
    } else {
        None
    };
    let mut out_key_cols: Vec<OutGpuCol> = Vec::with_capacity(if emit_packed { 0 } else { n_keys });
    if !emit_packed {
        for gk in &fused_keys {
            out_key_cols.push(alloc_key_out_col(gk.dtype, n_groups)?);
        }
    }
    let mut out_agg_cols: Vec<OutGpuCol> = Vec::with_capacity(fused_aggs.len());
    let mut out_valid_cols: Vec<Option<GpuVec<u8>>> = Vec::with_capacity(fused_aggs.len());
    for (i, &fa) in fused_aggs.iter().enumerate() {
        out_agg_cols.push(alloc_agg_out_col(fa, n_groups)?);
        if agg_has_val_cnt[i] && !matches!(fa, FusedGroupAgg::CountCol { .. }) {
            let v = GpuVec::<u8>::uninit(n_groups)?;
            v.mark_stream_use(stream.raw());
            out_valid_cols.push(Some(v));
        } else {
            out_valid_cols.push(None);
        }
    }

    let mut uptrs: Vec<CUdeviceptr> =
        Vec::with_capacity(3 + acc_bufs.len() * 2 + n_keys + fused_aggs.len() * 2);
    uptrs.push(group_slots.device_ptr());
    uptrs.push(keys_table.device_ptr());
    if let Some(cb) = &count_buf {
        uptrs.push(cb.device_ptr());
    }
    for ab in &acc_bufs {
        if let Some(p) = ab.ptr() {
            uptrs.push(p);
        }
    }
    for vcb in val_cnt_bufs.iter().flatten() {
        uptrs.push(vcb.device_ptr());
    }
    if let Some(pk) = &packed_keys_out {
        uptrs.push(pk.device_ptr());
    } else {
        for kc in &out_key_cols {
            uptrs.push(kc.ptr());
        }
    }
    for ac in &out_agg_cols {
        uptrs.push(ac.ptr());
    }
    for ov in out_valid_cols.iter().flatten() {
        uptrs.push(ov.device_ptr());
    }
    let mut ng_u32 = n_rows_to_u32(n_groups)?;
    let mut uparams: Vec<*mut c_void> = Vec::with_capacity(uptrs.len() + 1);
    for p in uptrs.iter_mut() {
        uparams.push(p as *mut CUdeviceptr as *mut c_void);
    }
    uparams.push(&mut ng_u32 as *mut u32 as *mut c_void);
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            unpack_fn.raw(),
            grid_x_for(ng_u32, FUSED_GROUPBY_BLOCK_SIZE),
            1,
            1,
            FUSED_GROUPBY_BLOCK_SIZE,
            1,
            1,
            0,
            stream.raw(),
            uparams.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }
    drop(uparams);
    drop(uptrs);

    let pending_packed = match &packed_keys_out {
        Some(pk) => Some(pk.to_pinned_async(stream.raw())?),
        None => None,
    };
    let mut pending_keys: Vec<PendingPinned> = Vec::with_capacity(out_key_cols.len());
    for kc in &out_key_cols {
        pending_keys.push(enqueue_download(kc)?);
    }
    let mut pending_aggs: Vec<PendingPinned> = Vec::with_capacity(fused_aggs.len());
    for ac in &out_agg_cols {
        pending_aggs.push(enqueue_download(ac)?);
    }
    let mut pending_valids: Vec<Option<crate::cuda::PinnedHostBuffer<u8>>> =
        Vec::with_capacity(fused_aggs.len());
    for ov in &out_valid_cols {
        match ov {
            Some(v) => pending_valids.push(Some(v.to_pinned_async(stream.raw())?)),
            None => pending_valids.push(None),
        }
    }
    stream.synchronize()?;
    drop(resolved);

    let apply_valid = |arr: ArrayRef,
                       vp: Option<&crate::cuda::PinnedHostBuffer<u8>>,
                       order: Option<&[usize]>|
     -> BoltResult<ArrayRef> {
        let Some(vp) = vp else {
            return Ok(arr);
        };
        let raw = vp.as_slice();
        if !raw.contains(&0) {
            return Ok(arr);
        }
        let null_mask: BooleanArray = match order {
            Some(ord) => ord.iter().map(|&j| Some(raw[j] == 0)).collect(),
            None => raw.iter().map(|&b| Some(b == 0)).collect(),
        };
        arrow::compute::nullif(arr.as_ref(), &null_mask)
            .map_err(|e| BoltError::Other(format!("fused_groupby nullif: {e}")))
    };

    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(n_keys + fused_aggs.len());
    if let Some(pk_pinned) = pending_packed {
        let pk_slice = pk_pinned.as_slice();
        let mut order: Vec<usize> = (0..n_groups).collect();
        order.sort_unstable_by_key(|&i| pk_slice[i]);
        arrays.extend(build_key_arrays_from_keys(
            order.iter().map(|&i| pk_slice[i]),
            &key_components,
            None,
        )?);
        for (i, pa) in pending_aggs.into_iter().enumerate() {
            let out_dtype = aggregate.output_schema.fields[n_keys + i].dtype;
            let arr = match pa {
                PendingPinned::I32(b) => {
                    let s = b.as_slice();
                    pack_array(
                        out_dtype,
                        Scalars::I32(order.iter().map(|&j| s[j]).collect()),
                    )?
                }
                PendingPinned::I64(b) => {
                    let s = b.as_slice();
                    pack_array(
                        out_dtype,
                        Scalars::I64(order.iter().map(|&j| s[j]).collect()),
                    )?
                }
                PendingPinned::F32(b) => {
                    let s = b.as_slice();
                    pack_array(
                        out_dtype,
                        Scalars::F32(order.iter().map(|&j| s[j]).collect()),
                    )?
                }
                PendingPinned::F64(b) => {
                    let s = b.as_slice();
                    pack_array(
                        out_dtype,
                        Scalars::F64(order.iter().map(|&j| s[j]).collect()),
                    )?
                }
                wide @ (PendingPinned::Pair128(_)
                | PendingPinned::Sum192(_)
                | PendingPinned::Dec128(_)) => decode_wide_agg(&wide, out_dtype, Some(&order))?,
                PendingPinned::U8(_) => unreachable!(),
            };
            arrays.push(apply_valid(arr, pending_valids[i].as_ref(), Some(&order))?);
        }
    } else {
        for (pk, gk) in pending_keys.into_iter().zip(fused_keys.iter()) {
            arrays.push(pinned_to_key_array(pk, gk.dtype)?);
        }
        for (i, pa) in pending_aggs.into_iter().enumerate() {
            let out_dtype = aggregate.output_schema.fields[n_keys + i].dtype;
            let arr = pinned_to_agg_array(pa, out_dtype)?;
            arrays.push(apply_valid(arr, pending_valids[i].as_ref(), None)?);
        }
    }

    let arrow_schema = build_output_arrow_schema(&aggregate.output_schema, &arrays)?;
    if count_device_pipeline {
        crate::metrics::metrics().inc(crate::metrics::Counter::DevicePipelines);
    }
    Ok(Some(RecordBatch::try_new(arrow_schema, arrays).map_err(
        |e| {
            BoltError::Other(format!(
                "failed to build resident GROUP BY RecordBatch: {e}"
            ))
        },
    )?))
}

#[derive(Clone, Copy)]
enum DirectBounds {
    OneKey {
        lo0: i32,
        r_slots: u32,
    },
    TwoKey {
        lo0: i32,
        lo1: i32,
        span1_stride: u32,
        r_slots: u32,
    },
}

enum PartScatterBuf {
    None,
    I32(GpuVec<i32>),
    I64(GpuVec<i64>),
    F32(GpuVec<f32>),
    F64(GpuVec<f64>),
    Dec128(GpuVec<u64>),
}

impl PartScatterBuf {
    fn within_vram_budget(aggs: &[FusedGroupAgg], key_bytes: usize, n_rows: usize) -> bool {
        let val_bytes: usize =
            aggs.iter()
                .map(|fa| match *fa {
                    FusedGroupAgg::CountRow | FusedGroupAgg::CountCol { .. } => 0,
                    FusedGroupAgg::Avg { in_dtype, .. }
                    | FusedGroupAgg::Reduce { in_dtype, .. } => match in_dtype {
                        DataType::Int32 | DataType::Date32 | DataType::Bool | DataType::Float32 => {
                            4
                        }
                        DataType::Decimal128(_, _) => 16,
                        _ => 8,
                    },
                })
                .sum();
        let scratch = n_rows.saturating_mul(key_bytes + val_bytes);
        if scratch > 256 * 1024 * 1024 {
            return false;
        }
        let pooled = crate::cuda::mem_pool::POOL.total_pooled_bytes();
        let driver_free = cuda_sys::mem_get_info().map_or(0, |(f, _)| f);
        scratch <= driver_free.saturating_add(pooled) / 3
    }

    fn ptr(&self) -> Option<CUdeviceptr> {
        match self {
            Self::None => None,
            Self::I32(v) => Some(v.device_ptr()),
            Self::I64(v) => Some(v.device_ptr()),
            Self::F32(v) => Some(v.device_ptr()),
            Self::F64(v) => Some(v.device_ptr()),
            Self::Dec128(v) => Some(v.device_ptr()),
        }
    }

    fn alloc_many(aggs: &[FusedGroupAgg], n_rows: usize) -> BoltResult<Option<Vec<Self>>> {
        let mut out = Vec::with_capacity(aggs.len());
        for fa in aggs {
            let buf = match *fa {
                FusedGroupAgg::CountRow => Self::None,
                FusedGroupAgg::CountCol { .. } => return Ok(None),
                FusedGroupAgg::Avg { in_dtype, .. } | FusedGroupAgg::Reduce { in_dtype, .. } => {
                    match in_dtype {
                        DataType::Int32 | DataType::Date32 | DataType::Bool => {
                            Self::I32(GpuVec::<i32>::uninit(n_rows)?)
                        }
                        DataType::Int64 | DataType::Timestamp(_, _) => {
                            Self::I64(GpuVec::<i64>::uninit(n_rows)?)
                        }
                        DataType::Float32 => Self::F32(GpuVec::<f32>::uninit(n_rows)?),
                        DataType::Float64 => Self::F64(GpuVec::<f64>::uninit(n_rows)?),
                        DataType::Decimal128(_, _) => {
                            Self::Dec128(GpuVec::<u64>::uninit(n_rows * 2)?)
                        }
                        _ => return Ok(None),
                    }
                }
            };
            out.push(buf);
        }
        Ok(Some(out))
    }
}

enum PartAccBuf {
    None,
    I32(GpuVec<i32>),
    I64(GpuVec<i64>),
    F64(GpuVec<f64>),
    Pair128(GpuVec<u64>),
    Sum192(GpuVec<u64>),
}

enum PartPinnedAcc {
    None,
    I32(crate::cuda::PinnedHostBuffer<i32>),
    I64(crate::cuda::PinnedHostBuffer<i64>),
    F64(crate::cuda::PinnedHostBuffer<f64>),
    Pair128(crate::cuda::PinnedHostBuffer<u64>),
    Sum192(crate::cuda::PinnedHostBuffer<u64>),
}

impl PartAccBuf {
    fn ptr(&self) -> Option<CUdeviceptr> {
        match self {
            Self::None => None,
            Self::I32(v) => Some(v.device_ptr()),
            Self::I64(v) => Some(v.device_ptr()),
            Self::F64(v) => Some(v.device_ptr()),
            Self::Pair128(v) | Self::Sum192(v) => Some(v.device_ptr()),
        }
    }

    fn alloc_many(aggs: &[FusedGroupAgg], slots: usize) -> BoltResult<Option<Vec<Self>>> {
        let mut out = Vec::with_capacity(aggs.len());
        for fa in aggs {
            let buf = match *fa {
                FusedGroupAgg::CountRow => Self::None,
                FusedGroupAgg::CountCol { .. } => return Ok(None),
                FusedGroupAgg::Avg { .. } => Self::F64(GpuVec::<f64>::uninit(slots)?),
                FusedGroupAgg::Reduce { op, in_dtype, .. } => match (op, in_dtype) {
                    (ReduceOp::Sum, DataType::Int32) => Self::I64(GpuVec::<i64>::uninit(slots)?),
                    (ReduceOp::Sum, DataType::Int64) => {
                        Self::Pair128(GpuVec::<u64>::uninit(slots * 2)?)
                    }
                    (ReduceOp::Sum, DataType::Decimal128(_, _)) => {
                        Self::Sum192(GpuVec::<u64>::uninit(slots * 3)?)
                    }
                    (ReduceOp::Sum, DataType::Float32 | DataType::Float64) => {
                        Self::F64(GpuVec::<f64>::uninit(slots)?)
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32) => {
                        Self::I32(GpuVec::<i32>::uninit(slots)?)
                    }
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int64 | DataType::Timestamp(_, _),
                    ) => Self::I64(GpuVec::<i64>::uninit(slots)?),
                    _ => return Ok(None),
                },
            };
            out.push(buf);
        }
        Ok(Some(out))
    }

    fn download_many(
        accs: &[Self],
        g: usize,
        stream: cuda_sys::CUstream,
    ) -> BoltResult<Vec<PartPinnedAcc>> {
        let mut out = Vec::with_capacity(accs.len());
        for oa in accs {
            let p = match oa {
                Self::None => PartPinnedAcc::None,
                Self::I32(v) => PartPinnedAcc::I32(v.to_pinned_prefix_async(g, stream)?),
                Self::I64(v) => PartPinnedAcc::I64(v.to_pinned_prefix_async(g, stream)?),
                Self::F64(v) => PartPinnedAcc::F64(v.to_pinned_prefix_async(g, stream)?),
                Self::Pair128(v) => {
                    PartPinnedAcc::Pair128(v.to_pinned_prefix_async(g * 2, stream)?)
                }
                Self::Sum192(v) => PartPinnedAcc::Sum192(v.to_pinned_prefix_async(g * 3, stream)?),
            };
            out.push(p);
        }
        Ok(out)
    }
}

fn finalize_part_aggs(
    fused_aggs: &[FusedGroupAgg],
    aggregate: &AggregateSpec,
    n_keys: usize,
    g: usize,
    p_count: Option<&crate::cuda::PinnedHostBuffer<i64>>,
    mut p_accs: Vec<PartPinnedAcc>,
) -> BoltResult<Vec<ArrayRef>> {
    let mut arrays = Vec::with_capacity(fused_aggs.len());
    for (i, fa) in fused_aggs.iter().enumerate() {
        let out_dtype = aggregate.output_schema.fields[n_keys + i].dtype;
        let arr = match *fa {
            FusedGroupAgg::CountRow => {
                let cnt = p_count.expect("p_count").as_slice();
                pack_array(out_dtype, Scalars::I64(cnt.to_vec()))?
            }
            FusedGroupAgg::CountCol { .. } => unreachable!(),
            FusedGroupAgg::Avg { .. } => {
                let PartPinnedAcc::F64(sum_p) = &p_accs[i] else {
                    unreachable!();
                };
                let sum = sum_p.as_slice();
                let cnt = p_count.expect("p_count").as_slice();
                let out: Vec<Option<f64>> = (0..g)
                    .map(|idx| {
                        let c = cnt[idx];
                        (c != 0).then(|| sum[idx] / (c as f64))
                    })
                    .collect();
                Arc::new(Float64Array::from(out)) as ArrayRef
            }
            FusedGroupAgg::Reduce { .. } => {
                let acc = std::mem::replace(&mut p_accs[i], PartPinnedAcc::None);
                match acc {
                    PartPinnedAcc::I32(p) if out_dtype == DataType::Int32 => Arc::new(
                        arrow_array::Int32Array::new(p.into_arrow_scalar_buffer(), None),
                    )
                        as ArrayRef,
                    PartPinnedAcc::I32(p) => {
                        pack_array(out_dtype, Scalars::I32(p.as_slice().to_vec()))?
                    }
                    PartPinnedAcc::I64(p) if out_dtype == DataType::Int64 => Arc::new(
                        arrow_array::Int64Array::new(p.into_arrow_scalar_buffer(), None),
                    )
                        as ArrayRef,
                    PartPinnedAcc::I64(p) => {
                        pack_array(out_dtype, Scalars::I64(p.as_slice().to_vec()))?
                    }
                    PartPinnedAcc::F64(p) if out_dtype == DataType::Float64 => {
                        Arc::new(Float64Array::new(p.into_arrow_scalar_buffer(), None)) as ArrayRef
                    }
                    PartPinnedAcc::F64(p) => {
                        pack_array(out_dtype, Scalars::F64(p.as_slice().to_vec()))?
                    }
                    PartPinnedAcc::Pair128(b) => {
                        let s = b.as_slice();
                        let mut vals = Vec::with_capacity(g);
                        for j in 0..g {
                            let raw128 =
                                (((s[j * 2 + 1] as u128) << 64) | (s[j * 2] as u128)) as i128;
                            let v = i64::try_from(raw128).map_err(|_| {
                                BoltError::Type(
                                    "SUM(integer) overflow: accumulator exceeds i64 range".into(),
                                )
                            })?;
                            vals.push(v);
                        }
                        pack_array(out_dtype, Scalars::I64(vals))?
                    }
                    PartPinnedAcc::Sum192(b) => {
                        let DataType::Decimal128(out_p, out_s) = out_dtype else {
                            return Err(BoltError::Type(format!(
                                "GROUP BY Decimal128 aggregate output dtype must be Decimal128, got {out_dtype:?}"
                            )));
                        };
                        let s = b.as_slice();
                        let mut vals = Vec::with_capacity(g);
                        for j in 0..g {
                            let v = crate::exec::agg_with_pre::i192_to_checked_i128((
                                s[j * 3],
                                s[j * 3 + 1],
                                s[j * 3 + 2] as i64,
                            ))
                            .ok_or_else(|| {
                                BoltError::Type(
                                    "SUM(Decimal128) precision overflow: accumulator exceeds i128 range"
                                        .into(),
                                )
                            })?;
                            vals.push(v);
                        }
                        let arr = Decimal128Array::from(vals)
                            .with_precision_and_scale(out_p, out_s)
                            .map_err(|e| {
                                BoltError::Type(format!(
                                    "GROUP BY Decimal128 result: precision/scale ({out_p}, {out_s}) invalid: {e}"
                                ))
                            })?;
                        Arc::new(arr) as ArrayRef
                    }
                    PartPinnedAcc::None => unreachable!(),
                }
            }
        };
        arrays.push(arr);
    }
    Ok(arrays)
}

/// Two-pass hash-partitioned shared-memory GPU GROUP BY + GPU output compaction.
///
/// Returns `Ok(Some(Some(batch)))` on success, `Ok(Some(None))` when a sentinel
/// key was encountered (caller should fall back to non-fused path), or `Ok(None)`
/// when a partition spilled (caller should fall back to global-atomic loop).
#[allow(clippy::too_many_arguments)]
fn try_execute_fused_partitioned(
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    input_ptrs: &[CUdeviceptr],
    fused_keys: &[FusedGroupKey],
    fused_aggs: &[FusedGroupAgg],
    key_components: &[KeyComponent],
    n_rows_u32: u32,
    needs_sentinel: bool,
    count_device_pipeline: bool,
    stream: &CudaStream,
) -> BoltResult<Option<Option<RecordBatch>>> {
    const COUNT_ENTRY: &str = "bolt_fused_gb_part_count";
    const PREFIX_ENTRY: &str = "bolt_prefix_sum_4096";
    const SCATTER_ENTRY: &str = "bolt_fused_gb_part_scatter";
    const REDUCE_ENTRY: &str = "bolt_fused_gb_part_reduce_compact";

    let single_i32_key = fused_keys.len() == 1 && fused_keys[0].dtype == DataType::Int32;
    if single_i32_key {
        if let Some(key_ptr) = find_identity_i32_key_ptr(pre_spec, fused_keys, input_ptrs) {
            if let Some(batch) = try_execute_fused_direct_radix(
                pre_spec,
                aggregate,
                input_ptrs,
                key_ptr,
                fused_keys,
                fused_aggs,
                n_rows_u32,
                None,
                count_device_pipeline,
                stream,
            )? {
                return Ok(Some(Some(batch)));
            }
        }
    }
    let needs_count = fused_aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));

    let count_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        COUNT_ENTRY,
        &("fused_part_cnt", pre_spec, fused_keys),
        None,
        || {
            compile_fused_groupby_part_count_kernel(
                pre_spec,
                fused_keys,
                FusedPartMode::Hash,
                COUNT_ENTRY,
            )
        },
    )?;
    let prefix_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        PREFIX_ENTRY,
        &"fused_part_prefix_4096",
        None,
        || compile_prefix_sum_kernel(FUSED_PART_NUM_PARTITIONS, PREFIX_ENTRY),
    )?;
    let scatter_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        SCATTER_ENTRY,
        &("fused_part_scat", pre_spec, fused_keys, fused_aggs),
        None,
        || {
            compile_fused_groupby_part_scatter_kernel(
                pre_spec,
                fused_keys,
                fused_aggs,
                FusedPartMode::Hash,
                SCATTER_ENTRY,
            )
        },
    )?;
    let reduce_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        REDUCE_ENTRY,
        &("fused_part_red", single_i32_key, fused_aggs),
        None,
        || {
            compile_fused_groupby_part_reduce_compact_kernel(
                fused_aggs,
                single_i32_key,
                REDUCE_ENTRY,
            )
        },
    )?;

    let count_fn = count_mod.function(COUNT_ENTRY)?;
    let prefix_fn = prefix_mod.function(PREFIX_ENTRY)?;
    let scatter_fn = scatter_mod.function(SCATTER_ENTRY)?;
    let reduce_fn = reduce_mod.function(REDUCE_ENTRY)?;

    let n_part = FUSED_PART_NUM_PARTITIONS as usize;
    let n_rows = n_rows_u32 as usize;

    let counts = GpuVec::<u32>::zeros_async(n_part, stream.raw())?;
    let offsets = GpuVec::<u32>::uninit(n_part + 1)?;
    let cursors = GpuVec::<u32>::uninit(n_part)?;
    let sent = if needs_sentinel {
        Some(GpuVec::<u32>::zeros_async(1, stream.raw())?)
    } else {
        None
    };

    // Pass 1: count rows per partition.
    {
        let mut ptrs: Vec<CUdeviceptr> = Vec::with_capacity(input_ptrs.len() + 1);
        ptrs.extend_from_slice(input_ptrs);
        ptrs.push(counts.device_ptr());
        let mut n_rows_arg = n_rows_u32;
        let mut sent_ptr = sent.as_ref().map_or(0, |s| s.device_ptr());
        let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 2);
        for p in ptrs.iter_mut() {
            params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        params.push(&mut n_rows_arg as *mut u32 as *mut c_void);
        if needs_sentinel {
            params.push(&mut sent_ptr as *mut CUdeviceptr as *mut c_void);
        }
        let grid_cnt = grid_x_for(n_rows_u32, FUSED_PART_BLOCK_THREADS).min(256);
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                count_fn.raw(),
                grid_cnt,
                1,
                1,
                FUSED_PART_BLOCK_THREADS,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    // Pass 1b: GPU prefix sum over 4096 partition counts.
    {
        let mut c_ptr = counts.device_ptr();
        let mut o_ptr = offsets.device_ptr();
        let mut cur_ptr = cursors.device_ptr();
        let mut params: [*mut c_void; 3] = [
            &mut c_ptr as *mut CUdeviceptr as *mut c_void,
            &mut o_ptr as *mut CUdeviceptr as *mut c_void,
            &mut cur_ptr as *mut CUdeviceptr as *mut c_void,
        ];
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                prefix_fn.raw(),
                1,
                1,
                1,
                1024,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    // Allocate scatter buffers.
    let scatter_keys = GpuVec::<i64>::uninit(n_rows)?;
    let Some(scatter_vals) = PartScatterBuf::alloc_many(fused_aggs, n_rows)? else {
        return Ok(None);
    };

    // Pass 2a: scatter keys and values into partition slices.
    {
        let mut ptrs: Vec<CUdeviceptr> =
            Vec::with_capacity(input_ptrs.len() + 3 + scatter_vals.len());
        ptrs.extend_from_slice(input_ptrs);
        ptrs.push(offsets.device_ptr());
        ptrs.push(cursors.device_ptr());
        ptrs.push(scatter_keys.device_ptr());
        for sv in &scatter_vals {
            if let Some(p) = sv.ptr() {
                ptrs.push(p);
            }
        }
        let mut n_rows_arg = n_rows_u32;
        let mut sent_ptr = sent.as_ref().map_or(0, |s| s.device_ptr());
        let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 2);
        for p in ptrs.iter_mut() {
            params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        params.push(&mut n_rows_arg as *mut u32 as *mut c_void);
        if needs_sentinel {
            params.push(&mut sent_ptr as *mut CUdeviceptr as *mut c_void);
        }
        let grid_scat = grid_x_for(n_rows_u32, FUSED_PART_BLOCK_THREADS).min(512);
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                scatter_fn.raw(),
                grid_scat,
                1,
                1,
                FUSED_PART_BLOCK_THREADS,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    // Allocate compacted output buffers.
    let max_out = n_rows.min(n_part * (FUSED_PART_BLOCK_GROUPS as usize));
    enum OutKeyBuf {
        I32(GpuVec<i32>),
        I64(GpuVec<i64>),
    }
    impl OutKeyBuf {
        fn ptr(&self) -> CUdeviceptr {
            match self {
                Self::I32(v) => v.device_ptr(),
                Self::I64(v) => v.device_ptr(),
            }
        }
    }

    let out_keys = if single_i32_key {
        OutKeyBuf::I32(GpuVec::<i32>::uninit(max_out)?)
    } else {
        OutKeyBuf::I64(GpuVec::<i64>::uninit(max_out)?)
    };
    let out_count = if needs_count {
        Some(GpuVec::<i64>::uninit(max_out)?)
    } else {
        None
    };
    let Some(out_accs) = PartAccBuf::alloc_many(fused_aggs, max_out)? else {
        return Ok(None);
    };
    let meta = GpuVec::<u32>::zeros_async(2, stream.raw())?;

    // Pass 2b: per-partition shared-memory reduce + GPU compaction.
    {
        let mut ptrs: Vec<CUdeviceptr> =
            Vec::with_capacity(4 + scatter_vals.len() + out_accs.len() + 1);
        ptrs.push(offsets.device_ptr());
        ptrs.push(scatter_keys.device_ptr());
        for sv in &scatter_vals {
            if let Some(p) = sv.ptr() {
                ptrs.push(p);
            }
        }
        ptrs.push(out_keys.ptr());
        if let Some(oc) = &out_count {
            ptrs.push(oc.device_ptr());
        }
        for oa in &out_accs {
            if let Some(p) = oa.ptr() {
                ptrs.push(p);
            }
        }
        ptrs.push(meta.device_ptr());
        let mut params: Vec<*mut c_void> = ptrs
            .iter_mut()
            .map(|p| p as *mut CUdeviceptr as *mut c_void)
            .collect();
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                reduce_fn.raw(),
                FUSED_PART_NUM_PARTITIONS,
                1,
                1,
                FUSED_PART_BLOCK_THREADS,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    stream.synchronize()?;
    if let Some(s) = &sent {
        if s.to_vec()?.first().copied().unwrap_or(0) != 0 {
            return Ok(Some(None));
        }
    }
    let meta_host = meta.to_vec()?;
    if meta_host.get(1).copied().unwrap_or(0) != 0 {
        return Ok(None);
    }
    let g = meta_host[0] as usize;
    if g > max_out {
        return Err(BoltError::Other(format!(
            "fused_part: output group count {g} exceeds buffer capacity {max_out}"
        )));
    }
    drop(scatter_keys);
    drop(scatter_vals);
    drop(offsets);
    drop(cursors);
    drop(counts);

    let (mut out_keys, mut out_count, mut out_accs) = (out_keys, out_count, out_accs);
    if single_i32_key && g > 1 {
        if let OutKeyBuf::I32(keys_a) = out_keys {
            let g_u32 = g as u32;
            let chunk_u32 = g_u32.div_ceil(RADIX256_BLOCKS);
            const R_HIST_ENTRY: &str = "bolt_radix256_hist";
            const R_SCAN_ENTRY: &str = "bolt_radix256_scan16k";
            const R_SCAT_ENTRY: &str = "bolt_radix256_scatter";
            const GATHER_ENTRY: &str = "bolt_gather_sorted_acc";

            let r_hist_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                R_HIST_ENTRY,
                &"radix256_hist",
                None,
                || compile_radix256_hist_kernel(R_HIST_ENTRY),
            )?;
            let r_scan_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                R_SCAN_ENTRY,
                &"radix256_scan16k",
                None,
                || compile_radix256_scan16k_kernel(R_SCAN_ENTRY),
            )?;
            let r_scat_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                R_SCAT_ENTRY,
                &"radix256_scatter",
                None,
                || compile_radix256_scatter_kernel(R_SCAT_ENTRY),
            )?;
            let gather_mod = module_cache::get_or_build_debug_keyed(
                module_path!(),
                GATHER_ENTRY,
                &("gather_sorted_acc", fused_aggs),
                None,
                || compile_gather_sorted_acc_kernel(fused_aggs, GATHER_ENTRY),
            )?;

            let r_hist_fn = r_hist_mod.function(R_HIST_ENTRY)?;
            let r_scan_fn = r_scan_mod.function(R_SCAN_ENTRY)?;
            let r_scat_fn = r_scat_mod.function(R_SCAT_ENTRY)?;
            let gather_fn = gather_mod.function(GATHER_ENTRY)?;

            let mut keys_cur = keys_a;
            let mut keys_alt = GpuVec::<i32>::uninit(g)?;
            let mut perm_cur = GpuVec::<u32>::uninit(g)?;
            let mut perm_alt = GpuVec::<u32>::uninit(g)?;
            let block_hist = GpuVec::<u32>::uninit((RADIX256_BLOCKS as usize) * 256)?;
            let block_offs = GpuVec::<u32>::uninit((RADIX256_BLOCKS as usize) * 256)?;

            for (pass, shift) in [0u32, 8, 16, 24].iter().copied().enumerate() {
                let mut k_in_ptr = keys_cur.device_ptr();
                let mut h_ptr = block_hist.device_ptr();
                let mut g_arg = g_u32;
                let mut chunk_arg = chunk_u32;
                let mut shift_arg = shift;
                let mut h_params: [*mut c_void; 5] = [
                    &mut k_in_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut h_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut g_arg as *mut u32 as *mut c_void,
                    &mut chunk_arg as *mut u32 as *mut c_void,
                    &mut shift_arg as *mut u32 as *mut c_void,
                ];
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        r_hist_fn.raw(),
                        RADIX256_BLOCKS,
                        1,
                        1,
                        RADIX256_THREADS,
                        1,
                        1,
                        0,
                        stream.raw(),
                        h_params.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }

                let mut o_ptr = block_offs.device_ptr();
                let mut s_params: [*mut c_void; 2] = [
                    &mut h_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut o_ptr as *mut CUdeviceptr as *mut c_void,
                ];
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        r_scan_fn.raw(),
                        1,
                        1,
                        1,
                        1024,
                        1,
                        1,
                        0,
                        stream.raw(),
                        s_params.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }

                let mut v_in_ptr = perm_cur.device_ptr();
                let mut k_out_ptr = keys_alt.device_ptr();
                let mut v_out_ptr = perm_alt.device_ptr();
                let mut init_perm_arg: u32 = u32::from(pass == 0);
                let mut sc_params: [*mut c_void; 9] = [
                    &mut k_in_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut v_in_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut k_out_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut v_out_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut o_ptr as *mut CUdeviceptr as *mut c_void,
                    &mut g_arg as *mut u32 as *mut c_void,
                    &mut chunk_arg as *mut u32 as *mut c_void,
                    &mut shift_arg as *mut u32 as *mut c_void,
                    &mut init_perm_arg as *mut u32 as *mut c_void,
                ];
                unsafe {
                    cuda_sys::check(cuda_sys::cuLaunchKernel(
                        r_scat_fn.raw(),
                        RADIX256_BLOCKS,
                        1,
                        1,
                        RADIX256_THREADS,
                        1,
                        1,
                        0,
                        stream.raw(),
                        sc_params.as_mut_ptr(),
                        ptr::null_mut(),
                    ))?;
                }
                std::mem::swap(&mut keys_cur, &mut keys_alt);
                std::mem::swap(&mut perm_cur, &mut perm_alt);
            }

            let sorted_count = if out_count.is_some() {
                Some(GpuVec::<i64>::uninit(g)?)
            } else {
                None
            };
            let sorted_accs =
                PartAccBuf::alloc_many(fused_aggs, g)?.expect("already validated fused_aggs");

            let mut ptrs: Vec<CUdeviceptr> = Vec::with_capacity(1 + 2 + out_accs.len() * 2);
            ptrs.push(perm_cur.device_ptr());
            if let (Some(ic), Some(oc)) = (&out_count, &sorted_count) {
                ptrs.push(ic.device_ptr());
                ptrs.push(oc.device_ptr());
            }
            for (ia, oa) in out_accs.iter().zip(sorted_accs.iter()) {
                if let (Some(ip), Some(op)) = (ia.ptr(), oa.ptr()) {
                    ptrs.push(ip);
                    ptrs.push(op);
                }
            }
            let mut g_arg = g_u32;
            let mut g_params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 1);
            for p in ptrs.iter_mut() {
                g_params.push(p as *mut CUdeviceptr as *mut c_void);
            }
            g_params.push(&mut g_arg as *mut u32 as *mut c_void);
            let grid_g = grid_x_for(g_u32, 256);
            unsafe {
                cuda_sys::check(cuda_sys::cuLaunchKernel(
                    gather_fn.raw(),
                    grid_g,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream.raw(),
                    g_params.as_mut_ptr(),
                    ptr::null_mut(),
                ))?;
            }
            out_keys = OutKeyBuf::I32(keys_cur);
            out_count = sorted_count;
            out_accs = sorted_accs;
        } else {
            unreachable!();
        }
    }

    // Enqueue all D2H prefix copies on `stream` before a single sync.
    enum PinnedKeys {
        I32(crate::cuda::PinnedHostBuffer<i32>),
        I64(crate::cuda::PinnedHostBuffer<i64>),
    }
    let p_keys = match &out_keys {
        OutKeyBuf::I32(v) => PinnedKeys::I32(v.to_pinned_prefix_async(g, stream.raw())?),
        OutKeyBuf::I64(v) => PinnedKeys::I64(v.to_pinned_prefix_async(g, stream.raw())?),
    };
    let p_count = match &out_count {
        Some(v) => Some(v.to_pinned_prefix_async(g, stream.raw())?),
        None => None,
    };
    let p_accs = PartAccBuf::download_many(&out_accs, g, stream.raw())?;
    stream.synchronize()?;

    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(fused_keys.len() + fused_aggs.len());
    match p_keys {
        PinnedKeys::I32(p) => {
            arrays.push(Arc::new(Int32Array::new(p.into_arrow_scalar_buffer(), None)) as ArrayRef);
        }
        PinnedKeys::I64(p) => {
            arrays.extend(build_key_arrays_from_keys(
                p.as_slice().iter().copied(),
                key_components,
                None,
            )?);
        }
    }

    arrays.extend(finalize_part_aggs(
        fused_aggs,
        aggregate,
        fused_keys.len(),
        g,
        p_count.as_ref(),
        p_accs,
    )?);

    let arrow_schema = build_output_arrow_schema(&aggregate.output_schema, &arrays)?;
    if count_device_pipeline {
        crate::metrics::metrics().inc(crate::metrics::Counter::DevicePipelines);
    }
    Ok(Some(Some(
        RecordBatch::try_new(arrow_schema, arrays).map_err(|e| {
            BoltError::Other(format!(
                "failed to build partitioned resident GROUP BY RecordBatch: {e}"
            ))
        })?,
    )))
}

fn find_identity_i32_key_ptr(
    pre_spec: &KernelSpec,
    fused_keys: &[FusedGroupKey],
    input_ptrs: &[CUdeviceptr],
) -> Option<CUdeviceptr> {
    if fused_keys.len() != 1 || fused_keys[0].dtype != DataType::Int32 {
        return None;
    }
    let out_col = fused_keys[0].out_col;
    let src_reg = pre_spec.ops.iter().find_map(|op| match op {
        crate::plan::physical_plan::Op::Store {
            src,
            col_idx,
            dtype: DataType::Int32,
        } if *col_idx == out_col => Some(*src),
        _ => None,
    })?;
    let in_idx = pre_spec.ops.iter().find_map(|op| match op {
        crate::plan::physical_plan::Op::LoadColumn {
            dst,
            col_idx,
            dtype: DataType::Int32,
        } if *dst == src_reg => Some(*col_idx),
        _ => None,
    })?;
    input_ptrs.get(in_idx).copied()
}

/// Bounded-range direct-indexed 512-bucket GPU GROUP BY (`r_slots <= 1_048_576`).
/// Produces 100% sorted output with zero hash probing and zero radix sort.
#[allow(clippy::too_many_arguments)]
fn try_execute_fused_direct_radix(
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    input_ptrs: &[CUdeviceptr],
    key_ptr: CUdeviceptr,
    fused_keys: &[FusedGroupKey],
    fused_aggs: &[FusedGroupAgg],
    n_rows_u32: u32,
    known_bounds: Option<DirectBounds>,
    count_device_pipeline: bool,
    stream: &CudaStream,
) -> BoltResult<Option<RecordBatch>> {
    let bounds = if let Some(b) = known_bounds {
        b
    } else {
        const MINMAX_ENTRY: &str = "bolt_minmax_i32";

        let minmax_mod = module_cache::get_or_build_debug_keyed(
            module_path!(),
            MINMAX_ENTRY,
            &"minmax_i32",
            None,
            || compile_minmax_i32_kernel(MINMAX_ENTRY),
        )?;
        let minmax_fn = minmax_mod.function(MINMAX_ENTRY)?;
        let minmax_buf = GpuVec::<i32>::from_slice_async(&[i32::MAX, i32::MIN], stream.raw())?;
        {
            let mut kp = key_ptr;
            let mut mp = minmax_buf.device_ptr();
            let mut nr = n_rows_u32;
            let mut params: [*mut c_void; 3] = [
                &mut kp as *mut CUdeviceptr as *mut c_void,
                &mut mp as *mut CUdeviceptr as *mut c_void,
                &mut nr as *mut u32 as *mut c_void,
            ];
            let grid_mm = grid_x_for(n_rows_u32, 256).min(256);
            unsafe {
                cuda_sys::check(cuda_sys::cuLaunchKernel(
                    minmax_fn.raw(),
                    grid_mm,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    stream.raw(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ))?;
            }
        }
        let mm_host = minmax_buf.to_pinned_async(stream.raw())?;
        stream.synchronize()?;
        let min_key = mm_host.as_slice()[0];
        let max_key = mm_host.as_slice()[1];
        let span = (max_key as i64).saturating_sub(min_key as i64);
        if max_key < min_key || !(0..1_048_576).contains(&span) {
            return Ok(None);
        }
        DirectBounds::OneKey {
            lo0: min_key,
            r_slots: (span + 1) as u32,
        }
    };
    let (mode, direct_2key, lo0, lo1, span1_stride, r_slots) = match bounds {
        DirectBounds::OneKey { lo0, r_slots } => {
            (FusedPartMode::Direct1Key, false, lo0, 0i32, 1u32, r_slots)
        }
        DirectBounds::TwoKey {
            lo0,
            lo1,
            span1_stride,
            r_slots,
        } => (
            FusedPartMode::Direct2Key,
            true,
            lo0,
            lo1,
            span1_stride,
            r_slots,
        ),
    };
    if r_slots == 0 || r_slots > 1_048_576 {
        return Ok(None);
    }

    let n_buckets = r_slots.div_ceil(DIRECT_PART_BUCKET_SIZE);
    let n_part = DIRECT_PART_NUM_BUCKETS as usize;
    let n_rows = n_rows_u32 as usize;
    let needs_count = fused_aggs
        .iter()
        .any(|a| matches!(a, FusedGroupAgg::CountRow | FusedGroupAgg::Avg { .. }));

    const COUNT_ENTRY: &str = "bolt_fused_gb_direct_count";
    const PREFIX_ENTRY: &str = "bolt_prefix_sum_2048";
    const SCATTER_ENTRY: &str = "bolt_fused_gb_direct_scatter";
    const DRED_ENTRY: &str = "bolt_direct_reduce_512";
    const DCOMP_ENTRY: &str = "bolt_direct_compact_512";

    let count_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        COUNT_ENTRY,
        &("direct_cnt", mode, pre_spec, fused_keys),
        None,
        || compile_fused_groupby_part_count_kernel(pre_spec, fused_keys, mode, COUNT_ENTRY),
    )?;
    let prefix_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        PREFIX_ENTRY,
        &"fused_part_prefix_2048",
        None,
        || compile_prefix_sum_kernel(DIRECT_PART_NUM_BUCKETS, PREFIX_ENTRY),
    )?;
    let scatter_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        SCATTER_ENTRY,
        &("direct_scat", mode, pre_spec, fused_keys, fused_aggs),
        None,
        || {
            compile_fused_groupby_part_scatter_kernel(
                pre_spec,
                fused_keys,
                fused_aggs,
                mode,
                SCATTER_ENTRY,
            )
        },
    )?;
    let dred_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        DRED_ENTRY,
        &("direct_red_512", fused_aggs),
        None,
        || compile_direct_reduce_512_kernel(fused_aggs, DRED_ENTRY),
    )?;
    let dcomp_mod = module_cache::get_or_build_debug_keyed(
        module_path!(),
        DCOMP_ENTRY,
        &("direct_comp_512", direct_2key, fused_aggs),
        None,
        || compile_direct_compact_512_kernel(fused_aggs, direct_2key, DCOMP_ENTRY),
    )?;

    let count_fn = count_mod.function(COUNT_ENTRY)?;
    let prefix_fn = prefix_mod.function(PREFIX_ENTRY)?;
    let scatter_fn = scatter_mod.function(SCATTER_ENTRY)?;
    let dred_fn = dred_mod.function(DRED_ENTRY)?;
    let dcomp_fn = dcomp_mod.function(DCOMP_ENTRY)?;

    let counts = GpuVec::<u32>::zeros_async(n_part, stream.raw())?;
    let offsets = GpuVec::<u32>::uninit(n_part + 1)?;
    let cursors = GpuVec::<u32>::uninit(n_part)?;

    // Pass 1: count
    {
        let mut ptrs: Vec<CUdeviceptr> = Vec::with_capacity(input_ptrs.len() + 1);
        ptrs.extend_from_slice(input_ptrs);
        ptrs.push(counts.device_ptr());
        let mut n_rows_arg = n_rows_u32;
        let mut lo0_arg = lo0;
        let mut lo1_arg = lo1;
        let mut stride_arg = span1_stride;
        let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 4);
        for p in ptrs.iter_mut() {
            params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        params.push(&mut n_rows_arg as *mut u32 as *mut c_void);
        params.push(&mut lo0_arg as *mut i32 as *mut c_void);
        if direct_2key {
            params.push(&mut lo1_arg as *mut i32 as *mut c_void);
            params.push(&mut stride_arg as *mut u32 as *mut c_void);
        }
        let grid_cnt = grid_x_for(n_rows_u32, FUSED_PART_BLOCK_THREADS).min(256);
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                count_fn.raw(),
                grid_cnt,
                1,
                1,
                FUSED_PART_BLOCK_THREADS,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    // Pass 1b: prefix sum
    {
        let mut c_ptr = counts.device_ptr();
        let mut o_ptr = offsets.device_ptr();
        let mut cur_ptr = cursors.device_ptr();
        let mut params: [*mut c_void; 3] = [
            &mut c_ptr as *mut CUdeviceptr as *mut c_void,
            &mut o_ptr as *mut CUdeviceptr as *mut c_void,
            &mut cur_ptr as *mut CUdeviceptr as *mut c_void,
        ];
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                prefix_fn.raw(),
                1,
                1,
                1,
                DIRECT_PART_NUM_BUCKETS / 4,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    let scatter_keys = GpuVec::<u32>::uninit(n_rows)?;
    let Some(scatter_vals) = PartScatterBuf::alloc_many(fused_aggs, n_rows)? else {
        return Ok(None);
    };

    // Pass 2a: scatter
    {
        let mut ptrs: Vec<CUdeviceptr> =
            Vec::with_capacity(input_ptrs.len() + 3 + scatter_vals.len());
        ptrs.extend_from_slice(input_ptrs);
        ptrs.push(offsets.device_ptr());
        ptrs.push(cursors.device_ptr());
        ptrs.push(scatter_keys.device_ptr());
        for sv in &scatter_vals {
            if let Some(p) = sv.ptr() {
                ptrs.push(p);
            }
        }
        let mut n_rows_arg = n_rows_u32;
        let mut lo0_arg = lo0;
        let mut lo1_arg = lo1;
        let mut stride_arg = span1_stride;
        let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 4);
        for p in ptrs.iter_mut() {
            params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        params.push(&mut n_rows_arg as *mut u32 as *mut c_void);
        params.push(&mut lo0_arg as *mut i32 as *mut c_void);
        if direct_2key {
            params.push(&mut lo1_arg as *mut i32 as *mut c_void);
            params.push(&mut stride_arg as *mut u32 as *mut c_void);
        }
        let grid_scat = grid_x_for(n_rows_u32, FUSED_PART_BLOCK_THREADS).min(512);
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                scatter_fn.raw(),
                grid_scat,
                1,
                1,
                FUSED_PART_BLOCK_THREADS,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    let dense_slots = (n_buckets as usize) * (DIRECT_PART_BUCKET_SIZE as usize);
    let dense_seen = GpuVec::<u32>::uninit((n_buckets as usize) * 16)?;
    let dense_count = if needs_count {
        Some(GpuVec::<i64>::uninit(dense_slots)?)
    } else {
        None
    };
    let Some(dense_accs) = PartAccBuf::alloc_many(fused_aggs, dense_slots)? else {
        return Ok(None);
    };
    let block_counts = if n_buckets < DIRECT_PART_NUM_BUCKETS {
        GpuVec::<u32>::zeros_async(n_part, stream.raw())?
    } else {
        GpuVec::<u32>::uninit(n_part)?
    };
    let out_offsets = GpuVec::<u32>::uninit(n_part + 1)?;

    // Pass 2b: direct reduce (512 slots/partition)
    {
        let mut ptrs: Vec<CUdeviceptr> =
            Vec::with_capacity(4 + scatter_vals.len() + dense_accs.len() + 2);
        ptrs.push(offsets.device_ptr());
        ptrs.push(scatter_keys.device_ptr());
        for sv in &scatter_vals {
            if let Some(p) = sv.ptr() {
                ptrs.push(p);
            }
        }
        ptrs.push(dense_seen.device_ptr());
        if let Some(dc) = &dense_count {
            ptrs.push(dc.device_ptr());
        }
        for da in &dense_accs {
            if let Some(p) = da.ptr() {
                ptrs.push(p);
            }
        }
        ptrs.push(block_counts.device_ptr());
        let mut params: Vec<*mut c_void> = ptrs
            .iter_mut()
            .map(|p| p as *mut CUdeviceptr as *mut c_void)
            .collect();
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                dred_fn.raw(),
                n_buckets,
                1,
                1,
                256,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    // Pass 3a: prefix sum over block_counts
    {
        let mut c_ptr = block_counts.device_ptr();
        let mut o_ptr = out_offsets.device_ptr();
        let mut cur_ptr = cursors.device_ptr();
        let mut params: [*mut c_void; 3] = [
            &mut c_ptr as *mut CUdeviceptr as *mut c_void,
            &mut o_ptr as *mut CUdeviceptr as *mut c_void,
            &mut cur_ptr as *mut CUdeviceptr as *mut c_void,
        ];
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                prefix_fn.raw(),
                1,
                1,
                1,
                DIRECT_PART_NUM_BUCKETS / 4,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    let max_out = n_rows.min(dense_slots);
    let out_k0 = GpuVec::<i32>::uninit(max_out)?;
    let out_k1 = if direct_2key {
        Some(GpuVec::<i32>::uninit(max_out)?)
    } else {
        None
    };
    let out_count = if needs_count {
        Some(GpuVec::<i64>::uninit(max_out)?)
    } else {
        None
    };
    let Some(out_accs) = PartAccBuf::alloc_many(fused_aggs, max_out)? else {
        return Ok(None);
    };

    // Pass 3b: direct compact
    {
        let mut ptrs: Vec<CUdeviceptr> = Vec::with_capacity(4 + dense_accs.len() * 2 + 3);
        ptrs.push(out_offsets.device_ptr());
        ptrs.push(dense_seen.device_ptr());
        if let Some(dc) = &dense_count {
            ptrs.push(dc.device_ptr());
        }
        for da in &dense_accs {
            if let Some(p) = da.ptr() {
                ptrs.push(p);
            }
        }
        ptrs.push(out_k0.device_ptr());
        if let Some(k1) = &out_k1 {
            ptrs.push(k1.device_ptr());
        }
        if let Some(oc) = &out_count {
            ptrs.push(oc.device_ptr());
        }
        for oa in &out_accs {
            if let Some(p) = oa.ptr() {
                ptrs.push(p);
            }
        }
        let mut lo0_arg = lo0;
        let mut lo1_arg = lo1;
        let mut stride_arg = span1_stride;
        let mut params: Vec<*mut c_void> = Vec::with_capacity(ptrs.len() + 3);
        for p in ptrs.iter_mut() {
            params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        params.push(&mut lo0_arg as *mut i32 as *mut c_void);
        if direct_2key {
            params.push(&mut lo1_arg as *mut i32 as *mut c_void);
            params.push(&mut stride_arg as *mut u32 as *mut c_void);
        }
        unsafe {
            cuda_sys::check(cuda_sys::cuLaunchKernel(
                dcomp_fn.raw(),
                n_buckets,
                1,
                1,
                256,
                1,
                1,
                0,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
        }
    }

    let p_offs = out_offsets.to_pinned_prefix_async(n_part + 1, stream.raw())?;
    stream.synchronize()?;
    let g = p_offs.as_slice()[n_part] as usize;
    if g > max_out {
        return Err(BoltError::Other(format!(
            "direct_radix: group count {g} exceeds max_out {max_out}"
        )));
    }

    let p_k0 = out_k0.to_pinned_prefix_async(g, stream.raw())?;
    let p_k1 = match &out_k1 {
        Some(v) => Some(v.to_pinned_prefix_async(g, stream.raw())?),
        None => None,
    };
    let p_count = match &out_count {
        Some(v) => Some(v.to_pinned_prefix_async(g, stream.raw())?),
        None => None,
    };
    let p_accs = PartAccBuf::download_many(&out_accs, g, stream.raw())?;
    stream.synchronize()?;
    let n_keys = if direct_2key { 2 } else { 1 };
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(n_keys + fused_aggs.len());
    arrays.push(Arc::new(Int32Array::new(p_k0.into_arrow_scalar_buffer(), None)) as ArrayRef);
    if let Some(k1) = p_k1 {
        arrays.push(Arc::new(Int32Array::new(k1.into_arrow_scalar_buffer(), None)) as ArrayRef);
    }
    arrays.extend(finalize_part_aggs(
        fused_aggs,
        aggregate,
        n_keys,
        g,
        p_count.as_ref(),
        p_accs,
    )?);
    let arrow_schema = build_output_arrow_schema(&aggregate.output_schema, &arrays)?;
    if count_device_pipeline {
        crate::metrics::metrics().inc(crate::metrics::Counter::DevicePipelines);
    }
    Ok(Some(RecordBatch::try_new(arrow_schema, arrays).map_err(
        |e| {
            BoltError::Other(format!(
                "failed to build direct radix GROUP BY RecordBatch: {e}"
            ))
        },
    )?))
}

/// Run `pre_spec` on `table_batch` (projection + optional predicate mask),
/// compact surviving rows into a host [`RecordBatch`], and rewrite `aggregate`
/// into an equivalent `pre: None` [`PhysicalPlan::Aggregate`].
///
/// Shared with [`crate::exec::agg_with_pre::execute_aggregate_with_pre`] when a
/// scalar pre-aggregation carries temporal, boolean, or `Decimal128` columns.
pub(crate) fn materialize_pre_stage_batch(
    table: &str,
    pre_spec: &KernelSpec,
    aggregate: &AggregateSpec,
    table_batch: &RecordBatch,
) -> BoltResult<(PhysicalPlan, RecordBatch)> {
    let n_rows = table_batch.num_rows();
    let compacted = run_pre_stage(pre_spec, table_batch, n_rows)?;
    let n_compacted = compacted.n_rows(n_rows);
    let name_to_pre_ord = build_pre_output_index(pre_spec)?;

    // Validate and remap GROUP BY ordinals into `pre_spec.outputs` order.
    let mut rewritten_group_by: Vec<usize> = Vec::with_capacity(aggregate.group_by.len());
    for &key_ord in &aggregate.group_by {
        let key_io = aggregate.inputs.get(key_ord).ok_or_else(|| {
            BoltError::Plan(format!(
                "execute_groupby_with_pre: group_by ordinal {} out of range (only {} inputs)",
                key_ord,
                aggregate.inputs.len()
            ))
        })?;
        let &pre_ord = name_to_pre_ord.get(&key_io.name).ok_or_else(|| {
            BoltError::Plan(format!(
                "execute_groupby_with_pre: GROUP BY key '{}' not among pre kernel outputs",
                key_io.name
            ))
        })?;
        let pre_out = &pre_spec.outputs[pre_ord];
        if pre_out.dtype != key_io.dtype {
            return Err(BoltError::Type(format!(
                "GROUP BY key '{}' pre output dtype {:?} does not match plan dtype {:?}",
                key_io.name, pre_out.dtype, key_io.dtype
            )));
        }
        if !host_col_matches_dtype(&compacted.cols[pre_ord], key_io.dtype) {
            return Err(BoltError::Type(format!(
                "GROUP BY key '{}' compacted column dtype does not match plan dtype {:?}",
                key_io.name, key_io.dtype
            )));
        }
        rewritten_group_by.push(pre_ord);
    }

    // Resolve any non-bare aggregate expressions (hand-crafted plans or literal
    // `COUNT(1)` before materialising `compacted.cols` into Arrow arrays).
    let n_group_keys = aggregate.group_by.len();
    let mut extra_cols: Vec<(ColumnIO, HostCol)> = Vec::new();
    let mut rewritten_aggs: Vec<AggregateExpr> = Vec::with_capacity(aggregate.aggregates.len());
    let mut lazy_env: Option<Vec<(String, expr_agg::HostColumn)>> = None;

    for (i, agg) in aggregate.aggregates.iter().enumerate() {
        let inner = inner_expr_of(agg);
        if let Some(name) = expr_agg::try_bare_column(inner) {
            let &pre_ord = name_to_pre_ord.get(name).ok_or_else(|| {
                BoltError::Plan(format!(
                    "aggregate input '{}' not found among pre kernel outputs",
                    name
                ))
            })?;
            let pre_dtype = pre_spec.outputs[pre_ord].dtype;
            if let Some(plan_io) = aggregate.inputs.iter().find(|c| c.name == name) {
                if plan_io.dtype != pre_dtype {
                    return Err(BoltError::Type(format!(
                        "aggregate input '{}' pre output dtype {:?} does not match plan dtype {:?}",
                        name, pre_dtype, plan_io.dtype
                    )));
                }
            }
            if !host_col_matches_dtype(&compacted.cols[pre_ord], pre_dtype) {
                return Err(BoltError::Type(format!(
                    "aggregate input '{}' compacted dtype does not match plan dtype {:?}",
                    name, pre_dtype
                )));
            }
            rewritten_aggs.push(agg.clone());
            continue;
        }

        if let AggregateExpr::Count(Expr::Literal(lit)) = agg {
            if !matches!(lit, Literal::Null) {
                // `aggregate`, `groupby`, `groupby_valid`, `groupby_wide`, and
                // the Tier-1/Tier-2 COUNT(*) fast paths all execute
                // `Count(Literal)` directly without a backing column.
                rewritten_aggs.push(agg.clone());
                continue;
            }
        }

        // Slow path: evaluate expression over compacted pre outputs via `expr_agg`.
        let eval_dtype = slow_path_eval_dtype(agg, aggregate, n_group_keys, i)?;
        if lazy_env.is_none() {
            let wrapped: Vec<(String, expr_agg::HostColumn)> = compacted
                .cols
                .iter()
                .enumerate()
                .map(|(j, c)| (pre_spec.outputs[j].name.clone(), to_expr_host(c)))
                .collect();
            lazy_env = Some(wrapped);
        }
        let wrapped = lazy_env.as_ref().expect("populated above");
        let env: expr_agg::ColumnEnv<'_> = wrapped.iter().map(|(n, c)| (n.clone(), c)).collect();
        let evaluated = expr_agg::eval_expr(inner, &env, eval_dtype, n_compacted)?;
        let host_col = from_expr_host(evaluated)?;
        let synth_name = format!("__bolt_pre_eval_{i}");
        extra_cols.push((
            ColumnIO {
                name: synth_name.clone(),
                dtype: eval_dtype,
            },
            host_col,
        ));
        rewritten_aggs.push(rebuild_agg_with_col(agg, synth_name));
    }
    drop(lazy_env);

    // Convert all compacted + synthetic columns into an Arrow RecordBatch.
    let total_cols = pre_spec.outputs.len() + extra_cols.len();
    let mut rewritten_inputs: Vec<ColumnIO> = Vec::with_capacity(total_cols);
    let mut arrow_fields: Vec<ArrowField> = Vec::with_capacity(total_cols);
    let mut arrow_cols: Vec<ArrayRef> = Vec::with_capacity(total_cols);

    for (io, host_col) in pre_spec.outputs.iter().cloned().zip(compacted.cols) {
        let (arr, has_nulls) = host_col.into_arrow_array()?;
        let arrow_dt = crate::exec::schema_convert::plan_dtype_to_arrow(io.dtype)?;
        arrow_fields.push(ArrowField::new(&io.name, arrow_dt, has_nulls));
        arrow_cols.push(arr);
        rewritten_inputs.push(io);
    }
    for (io, host_col) in extra_cols {
        let (arr, has_nulls) = host_col.into_arrow_array()?;
        let arrow_dt = crate::exec::schema_convert::plan_dtype_to_arrow(io.dtype)?;
        arrow_fields.push(ArrowField::new(&io.name, arrow_dt, has_nulls));
        arrow_cols.push(arr);
        rewritten_inputs.push(io);
    }

    // Propagate the planner's `input_has_validity` signal to the rewritten
    // `AggregateSpec` so `execute_groupby` exercises native `_with_validity`
    // GPU kernels when the planner flagged nullable inputs.
    let any_pre_input_has_validity = pre_spec.input_has_validity.iter().any(|&v| v);
    let input_has_validity = if any_pre_input_has_validity {
        let mut flags: Vec<bool> = arrow_cols.iter().map(|c| c.null_count() > 0).collect();
        if !flags.iter().any(|&b| b) && !flags.is_empty() {
            flags[0] = true;
        }
        flags
    } else {
        Vec::new()
    };

    let arrow_schema = Arc::new(ArrowSchema::new(arrow_fields));
    let options = RecordBatchOptions::new().with_row_count(Some(n_compacted));
    let pre_batch = RecordBatch::try_new_with_options(arrow_schema, arrow_cols, &options)
        .map_err(|e| BoltError::Other(format!("failed to build pre-stage RecordBatch: {e}")))?;

    let rewritten_spec = AggregateSpec {
        inputs: rewritten_inputs,
        group_by: rewritten_group_by,
        aggregates: rewritten_aggs,
        output_schema: aggregate.output_schema.clone(),
        input_has_validity,
    };
    let rewritten_plan = PhysicalPlan::Aggregate {
        table: table.to_string(),
        pre: None,
        aggregate: rewritten_spec,
    };

    Ok((rewritten_plan, pre_batch))
}

/// Determine the evaluation dtype for a slow-path (non-bare) aggregate input.
fn slow_path_eval_dtype(
    agg: &AggregateExpr,
    aggregate: &AggregateSpec,
    n_group_keys: usize,
    agg_idx: usize,
) -> BoltResult<DataType> {
    if n_group_keys + aggregate.aggregates.len() == aggregate.inputs.len() {
        if let Some(io) = aggregate.inputs.get(n_group_keys + agg_idx) {
            return Ok(io.dtype);
        }
    }
    match agg {
        AggregateExpr::Count(_) => Ok(DataType::Int64),
        AggregateExpr::Avg(_)
        | AggregateExpr::VarPop(_)
        | AggregateExpr::VarSamp(_)
        | AggregateExpr::StddevPop(_)
        | AggregateExpr::StddevSamp(_) => Ok(DataType::Float64),
        AggregateExpr::Sum(_) | AggregateExpr::Min(_) | AggregateExpr::Max(_) => aggregate
            .output_schema
            .fields
            .get(n_group_keys + agg_idx)
            .map(|f| f.dtype)
            .ok_or_else(|| {
                BoltError::Plan(format!(
                    "groupby_with_pre: output_schema missing field for aggregate index {}",
                    agg_idx
                ))
            }),
    }
}

/// Rebuild `agg` replacing its operand with `Expr::Column(col_name)`.
fn rebuild_agg_with_col(agg: &AggregateExpr, col_name: String) -> AggregateExpr {
    let col = Expr::Column(col_name);
    match agg {
        AggregateExpr::Count(_) => AggregateExpr::Count(col),
        AggregateExpr::Sum(_) => AggregateExpr::Sum(col),
        AggregateExpr::Min(_) => AggregateExpr::Min(col),
        AggregateExpr::Max(_) => AggregateExpr::Max(col),
        AggregateExpr::Avg(_) => AggregateExpr::Avg(col),
        AggregateExpr::VarPop(_) => AggregateExpr::VarPop(Box::new(col)),
        AggregateExpr::VarSamp(_) => AggregateExpr::VarSamp(Box::new(col)),
        AggregateExpr::StddevPop(_) => AggregateExpr::StddevPop(Box::new(col)),
        AggregateExpr::StddevSamp(_) => AggregateExpr::StddevSamp(Box::new(col)),
    }
}

// ===========================================================================
// Pre stage — GPU projection + optional predicate mask + host compaction.
// ===========================================================================

struct CompactedPreOutputs {
    cols: Vec<HostCol>,
    post_filter_rows: Option<usize>,
}

impl CompactedPreOutputs {
    fn n_rows(&self, source_rows: usize) -> usize {
        if let Some(c) = self.cols.first() {
            c.len()
        } else {
            self.post_filter_rows.unwrap_or(source_rows)
        }
    }
}

fn run_pre_stage(
    spec: &KernelSpec,
    table_batch: &RecordBatch,
    n_rows: usize,
) -> BoltResult<CompactedPreOutputs> {
    for io in &spec.outputs {
        if matches!(io.dtype, DataType::Utf8 | DataType::Extended(_)) {
            return Err(BoltError::Type(format!(
                "groupby_with_pre: pre kernel output dtype {:?} not supported",
                io.dtype
            )));
        }
    }

    let mut input_cols: Vec<PreCol> = Vec::with_capacity(spec.inputs.len());
    for io in &spec.inputs {
        let idx = table_batch.schema().index_of(&io.name).map_err(|e| {
            BoltError::Plan(format!(
                "pre kernel input column '{}' not present in table batch: {}",
                io.name, e
            ))
        })?;
        let arr = table_batch.column(idx);
        let arr_dtype = arrow_dtype_to_plan(arr.data_type())?;
        if arr_dtype != io.dtype {
            return Err(BoltError::Type(format!(
                "pre kernel input '{}' dtype mismatch: plan says {:?}, batch has {:?}",
                io.name, io.dtype, arr_dtype
            )));
        }
        input_cols.push(PreCol::upload(&io.name, arr.as_ref(), io.dtype)?);
    }

    for (i, col) in input_cols.iter_mut().enumerate() {
        if spec.input_has_validity.get(i).copied().unwrap_or(false) && !col.has_validity() {
            col.ensure_validity(n_rows)?;
        }
    }
    let input_has_validity: Vec<bool> = input_cols.iter().map(|c| c.has_validity()).collect();
    let any_input_validity: bool = input_has_validity.iter().any(|b| *b);
    let output_has_validity: Vec<bool> = if any_input_validity {
        vec![true; spec.outputs.len()]
    } else {
        vec![false; spec.outputs.len()]
    };

    let mut output_cols: Vec<PreCol> = Vec::with_capacity(spec.outputs.len());
    for io in &spec.outputs {
        output_cols.push(PreCol::alloc_zeros(io.dtype, n_rows, any_input_validity)?);
    }

    let stream = CudaStream::null_or_default();

    if !spec.outputs.is_empty() {
        let pre_spec_for_ptx = KernelSpec {
            input_has_validity: input_has_validity.clone(),
            output_has_validity: output_has_validity.clone(),
            ..spec.clone()
        };
        let module = module_cache::get_or_build_module(
            module_path!(),
            format!("pre_kernel:{}:{:?}", PRE_KERNEL_ENTRY, pre_spec_for_ptx),
            None,
            || compile_ptx(&pre_spec_for_ptx, PRE_KERNEL_ENTRY),
        )?;
        let function = module.function(PRE_KERNEL_ENTRY)?;

        let mut device_ptrs: Vec<CUdeviceptr> = Vec::with_capacity(
            input_cols.len() + output_cols.len() + input_cols.len() + output_cols.len(),
        );
        for c in &input_cols {
            device_ptrs.push(c.device_ptr());
        }
        for c in &output_cols {
            device_ptrs.push(c.device_ptr());
        }
        for (i, has) in input_has_validity.iter().enumerate() {
            if *has {
                let vp = input_cols[i].validity_device_ptr().ok_or_else(|| {
                    BoltError::Other(
                        "internal: input flagged with validity has no valid_mask device pointer"
                            .into(),
                    )
                })?;
                device_ptrs.push(vp);
            }
        }
        for (i, has) in output_has_validity.iter().enumerate() {
            if *has {
                let vp = output_cols[i].validity_device_ptr().ok_or_else(|| {
                    BoltError::Other(
                        "internal: output flagged with validity has no valid_mask device pointer"
                            .into(),
                    )
                })?;
                device_ptrs.push(vp);
            }
        }
        let mut n_rows_u32: u32 = n_rows_to_u32(n_rows)?;

        let mut kernel_params: Vec<*mut c_void> = Vec::with_capacity(device_ptrs.len() + 1);
        for p in device_ptrs.iter_mut() {
            kernel_params.push(p as *mut CUdeviceptr as *mut c_void);
        }
        kernel_params.push(&mut n_rows_u32 as *mut u32 as *mut c_void);

        if n_rows > 0 {
            let grid_x = grid_x_for(n_rows_u32, PRE_BLOCK_SIZE);
            // SAFETY: `function` is borrowed from a live `CudaModule`; every entry
            // of `kernel_params` points into `device_ptrs` or `n_rows_u32`, both of
            // which outlive the launch + synchronize below.
            unsafe {
                cuda_sys::check(cuda_sys::cuLaunchKernel(
                    function.raw(),
                    grid_x,
                    1,
                    1,
                    PRE_BLOCK_SIZE,
                    1,
                    1,
                    0,
                    stream.raw(),
                    kernel_params.as_mut_ptr(),
                    ptr::null_mut(),
                ))?;
            }
            stream.synchronize()?;
        }
    }

    let host_mask: Option<Vec<bool>> = if spec.predicate.is_some() {
        let pred_spec = KernelSpec {
            input_has_validity: input_has_validity.clone(),
            ..spec.clone()
        };
        let pred_module = module_cache::get_or_build_module(
            module_path!(),
            format!("predicate_kernel:{}:{:?}", PRE_PREDICATE_ENTRY, pred_spec),
            None,
            || crate::jit::scan_kernel::compile_predicate_kernel(&pred_spec, PRE_PREDICATE_ENTRY),
        )?;
        let pred_function = pred_module.function(PRE_PREDICATE_ENTRY)?;

        let mask = crate::exec::compact::alloc_mask_buffer(n_rows)?;
        let input_ptrs: Vec<CUdeviceptr> = input_cols.iter().map(|c| c.device_ptr()).collect();
        let validity_ptrs: Vec<CUdeviceptr> = input_cols
            .iter()
            .filter_map(|c| c.validity_device_ptr())
            .collect();
        crate::exec::compact::launch_predicate_kernel(
            pred_function,
            &input_ptrs,
            mask.device_ptr(),
            &validity_ptrs,
            n_rows_to_u32(n_rows)?,
            &stream,
        )?;
        Some(crate::exec::compact::download_mask(
            mask.device_ptr(),
            n_rows,
            &stream,
        )?)
    } else {
        None
    };

    drop(input_cols);

    let post_filter_rows = host_mask
        .as_ref()
        .map(|m| m.iter().filter(|&&keep| keep).count());

    let mut cols: Vec<HostCol> = Vec::with_capacity(output_cols.len());
    for col in output_cols {
        let host = col.to_host_col(n_rows)?;
        let compact = match &host_mask {
            Some(mask) => host.compact(mask)?,
            None => host,
        };
        cols.push(compact);
    }

    Ok(CompactedPreOutputs {
        cols,
        post_filter_rows,
    })
}

fn build_pre_output_index(pre_spec: &KernelSpec) -> BoltResult<HashMap<String, usize>> {
    let mut map: HashMap<String, usize> = HashMap::with_capacity(pre_spec.outputs.len());
    for (j, io) in pre_spec.outputs.iter().enumerate() {
        if map.insert(io.name.clone(), j).is_some() {
            return Err(BoltError::Other(format!(
                "execute_groupby_with_pre: duplicate pre output name '{}'",
                io.name
            )));
        }
    }
    Ok(map)
}

/// Stage C: pack a `Vec<u8>` validity stream (`1` = valid, `0` = null,
/// one byte per row, Arrow-style row-major) into a packed-bit `Vec<u32>`
/// suitable for upload to the GPU.
///
/// Consumed by [`crate::exec::groupby`] and [`crate::exec::groupby_valid`] on
/// their native-validity kernel paths.
/// Number of key-range passes for the direct GROUP BY kernel: one when the accumulator table
/// fits in L2 (or there are too few rows per slot to amortize re-streaming the inputs),
/// otherwise enough passes that each slice is ~0.45 of L2 (measured best on RTX 2060).
fn direct_gb_slices(table_bytes: usize, n_rows: usize, r_slots: usize, l2_bytes: usize) -> usize {
    if l2_bytes == 0 || table_bytes <= l2_bytes || r_slots < 65_536 || n_rows < 4 * r_slots {
        return 1;
    }
    table_bytes.div_ceil((l2_bytes * 9 / 20).max(1)).min(8)
}

pub(crate) fn pack_validity_bits(bytes: &[u8]) -> Vec<u32> {
    let n_words = packed_validity_word_count(bytes.len());
    let mut out: Vec<u32> = vec![0u32; n_words];
    for (i, &b) in bytes.iter().enumerate() {
        if b != 0 {
            let word = i / 32;
            let bit = (i % 32) as u32;
            out[word] |= 1u32 << bit;
        }
    }
    out
}

fn inner_expr_of(agg: &AggregateExpr) -> &Expr {
    match agg {
        AggregateExpr::Sum(e)
        | AggregateExpr::Min(e)
        | AggregateExpr::Max(e)
        | AggregateExpr::Avg(e)
        | AggregateExpr::Count(e) => e,
        AggregateExpr::VarPop(e)
        | AggregateExpr::VarSamp(e)
        | AggregateExpr::StddevPop(e)
        | AggregateExpr::StddevSamp(e) => e.as_ref(),
    }
}

fn to_expr_host(c: &HostCol) -> expr_agg::HostColumn {
    let valid_at = |i: usize| -> bool {
        match &c.validity {
            Some(v) => v[i] != 0,
            None => true,
        }
    };
    fn lift<T: Copy>(values: &[T], valid_at: impl Fn(usize) -> bool) -> Vec<Option<T>> {
        values
            .iter()
            .enumerate()
            .map(|(i, x)| if valid_at(i) { Some(*x) } else { None })
            .collect()
    }
    match &c.values {
        HostColValues::I32(v) | HostColValues::Date32(v) => {
            expr_agg::HostColumn::I32(lift(v, valid_at))
        }
        HostColValues::I64(v) | HostColValues::Timestamp { values: v, .. } => {
            expr_agg::HostColumn::I64(lift(v, valid_at))
        }
        HostColValues::F32(v) => expr_agg::HostColumn::F32(lift(v, valid_at)),
        HostColValues::F64(v) => expr_agg::HostColumn::F64(lift(v, valid_at)),
        HostColValues::Bool(v) => {
            let lifted = v
                .iter()
                .enumerate()
                .map(|(i, &b)| if valid_at(i) { Some(b != 0) } else { None })
                .collect();
            expr_agg::HostColumn::Bool(lifted)
        }
        HostColValues::Decimal128 { values, scale, .. } => {
            let pow = 10f64.powi(*scale as i32);
            let lifted = values
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if valid_at(i) {
                        Some((v as f64) / pow)
                    } else {
                        None
                    }
                })
                .collect();
            expr_agg::HostColumn::F64(lifted)
        }
    }
}

fn from_expr_host(c: expr_agg::HostColumn) -> BoltResult<HostCol> {
    fn split<T: Copy + Default>(v: Vec<Option<T>>) -> (Vec<T>, Option<Vec<u8>>) {
        let any_null = v.iter().any(|x| x.is_none());
        if !any_null {
            return (v.into_iter().map(|x| x.unwrap_or_default()).collect(), None);
        }
        let mut values: Vec<T> = Vec::with_capacity(v.len());
        let mut validity: Vec<u8> = Vec::with_capacity(v.len());
        for x in v.into_iter() {
            match x {
                Some(val) => {
                    values.push(val);
                    validity.push(1);
                }
                None => {
                    values.push(T::default());
                    validity.push(0);
                }
            }
        }
        (values, Some(validity))
    }
    match c {
        expr_agg::HostColumn::I32(v) => {
            let (vals, valid) = split::<i32>(v);
            Ok(HostCol {
                values: HostColValues::I32(vals),
                validity: valid,
            })
        }
        expr_agg::HostColumn::I64(v) => {
            let (vals, valid) = split::<i64>(v);
            Ok(HostCol {
                values: HostColValues::I64(vals),
                validity: valid,
            })
        }
        expr_agg::HostColumn::F32(v) => {
            let (vals, valid) = split::<f32>(v);
            Ok(HostCol {
                values: HostColValues::F32(vals),
                validity: valid,
            })
        }
        expr_agg::HostColumn::F64(v) => {
            let (vals, valid) = split::<f64>(v);
            Ok(HostCol {
                values: HostColValues::F64(vals),
                validity: valid,
            })
        }
        expr_agg::HostColumn::Bool(v) => {
            let as_u8: Vec<Option<u8>> = v
                .into_iter()
                .map(|opt| opt.map(|b| if b { 1u8 } else { 0u8 }))
                .collect();
            let (vals, valid) = split::<u8>(as_u8);
            Ok(HostCol {
                values: HostColValues::Bool(vals),
                validity: valid,
            })
        }
        expr_agg::HostColumn::Utf8(_) => Err(BoltError::Type(
            "groupby_with_pre: Utf8 aggregate inputs not supported by the \
             primitive reduction path"
                .into(),
        )),
    }
}

// ===========================================================================
// Heterogeneous device + host columns for the pre kernel.
// ===========================================================================

struct PreCol {
    values: PreColValues,
    valid_mask: Option<GpuVec<u8>>,
}

enum PreColValues {
    I32(GpuVec<i32>),
    I64(GpuVec<i64>),
    F32(GpuVec<f32>),
    F64(GpuVec<f64>),
    Bool(GpuVec<u8>),
    Date32(GpuVec<i32>),
    Timestamp {
        values: GpuVec<i64>,
        unit: TimeUnit,
        tz: Option<&'static str>,
    },
    Decimal128 {
        values: GpuVec<u64>,
        precision: u8,
        scale: i8,
    },
}

impl PreCol {
    fn upload(name: &str, arr: &dyn Array, dtype: DataType) -> BoltResult<Self> {
        let n = arr.len();
        let valid_mask = if arr.null_count() > 0 {
            let mut bytes: Vec<u8> = Vec::with_capacity(n);
            for i in 0..n {
                bytes.push(if arr.is_null(i) { 0 } else { 1 });
            }
            Some(GpuVec::<u8>::from_slice(&bytes)?)
        } else {
            None
        };
        let values = match dtype {
            DataType::Int32 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| downcast_err("input", "Int32"))?;
                PreColValues::I32(GpuVec::from_buffer(primitive_to_gpu(pa)?))
            }
            DataType::Int64 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| downcast_err("input", "Int64"))?;
                PreColValues::I64(GpuVec::from_buffer(primitive_to_gpu(pa)?))
            }
            DataType::Float32 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| downcast_err("input", "Float32"))?;
                PreColValues::F32(GpuVec::from_buffer(primitive_to_gpu(pa)?))
            }
            DataType::Float64 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| downcast_err("input", "Float64"))?;
                PreColValues::F64(GpuVec::from_buffer(primitive_to_gpu(pa)?))
            }
            DataType::Bool => {
                let ba = arr
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .ok_or_else(|| downcast_err("input", "Bool"))?;
                let mut bytes: Vec<u8> = Vec::with_capacity(n);
                for i in 0..n {
                    bytes.push(if !ba.is_null(i) && ba.value(i) { 1 } else { 0 });
                }
                PreColValues::Bool(GpuVec::<u8>::from_slice(&bytes)?)
            }
            DataType::Date32 => {
                let pa = arr
                    .as_any()
                    .downcast_ref::<Date32Array>()
                    .ok_or_else(|| downcast_err("input", "Date32"))?;
                PreColValues::Date32(GpuVec::from_buffer(primitive_to_gpu(pa)?))
            }
            DataType::Timestamp(unit, tz) => {
                let values = match unit {
                    TimeUnit::Second => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<TimestampSecondArray>()
                            .ok_or_else(|| downcast_err("input", "TimestampSecond"))?;
                        GpuVec::from_buffer(primitive_to_gpu(pa)?)
                    }
                    TimeUnit::Millisecond => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<TimestampMillisecondArray>()
                            .ok_or_else(|| downcast_err("input", "TimestampMillisecond"))?;
                        GpuVec::from_buffer(primitive_to_gpu(pa)?)
                    }
                    TimeUnit::Microsecond => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<TimestampMicrosecondArray>()
                            .ok_or_else(|| downcast_err("input", "TimestampMicrosecond"))?;
                        GpuVec::from_buffer(primitive_to_gpu(pa)?)
                    }
                    TimeUnit::Nanosecond => {
                        let pa = arr
                            .as_any()
                            .downcast_ref::<TimestampNanosecondArray>()
                            .ok_or_else(|| downcast_err("input", "TimestampNanosecond"))?;
                        GpuVec::from_buffer(primitive_to_gpu(pa)?)
                    }
                };
                PreColValues::Timestamp { values, unit, tz }
            }
            DataType::Decimal128(precision, scale) => {
                let da = arr
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| downcast_err("input", "Decimal128"))?;
                if let ArrowDataType::Decimal128(ap, as_) = da.data_type() {
                    if *ap != precision || *as_ != scale {
                        return Err(BoltError::Type(format!(
                            "Decimal128 column '{}' upload: plan dtype \
                             Decimal128({precision}, {scale}) disagrees with Arrow \
                             dtype Decimal128({ap}, {as_})",
                            name
                        )));
                    }
                }
                let packed = crate::exec::gpu_table::pack_decimal_for_gpu(da, precision)?;
                PreColValues::Decimal128 {
                    values: GpuVec::<u64>::from_slice(&packed)?,
                    precision,
                    scale,
                }
            }
            DataType::Utf8 | DataType::Extended(_) => {
                return Err(BoltError::Type(format!(
                    "groupby_with_pre: pre kernel column dtype {:?} not supported",
                    dtype
                )))
            }
        };
        Ok(PreCol { values, valid_mask })
    }

    fn alloc_zeros(dtype: DataType, n: usize, with_validity: bool) -> BoltResult<Self> {
        let values = match dtype {
            DataType::Int32 => PreColValues::I32(GpuVec::<i32>::zeros(n)?),
            DataType::Int64 => PreColValues::I64(GpuVec::<i64>::zeros(n)?),
            DataType::Float32 => PreColValues::F32(GpuVec::<f32>::zeros(n)?),
            DataType::Float64 => PreColValues::F64(GpuVec::<f64>::zeros(n)?),
            DataType::Bool => PreColValues::Bool(GpuVec::<u8>::zeros(n)?),
            DataType::Date32 => PreColValues::Date32(GpuVec::<i32>::zeros(n)?),
            DataType::Timestamp(unit, tz) => PreColValues::Timestamp {
                values: GpuVec::<i64>::zeros(n)?,
                unit,
                tz,
            },
            DataType::Decimal128(precision, scale) => PreColValues::Decimal128 {
                values: GpuVec::<u64>::zeros(2 * n)?,
                precision,
                scale,
            },
            DataType::Utf8 | DataType::Extended(_) => {
                return Err(BoltError::Type(format!(
                    "groupby_with_pre: pre kernel output dtype {:?} not supported",
                    dtype
                )))
            }
        };
        let valid_mask = if with_validity {
            Some(GpuVec::<u8>::zeros(n)?)
        } else {
            None
        };
        Ok(PreCol { values, valid_mask })
    }

    fn device_ptr(&self) -> CUdeviceptr {
        match &self.values {
            PreColValues::I32(v) | PreColValues::Date32(v) => v.device_ptr(),
            PreColValues::I64(v) | PreColValues::Timestamp { values: v, .. } => v.device_ptr(),
            PreColValues::F32(v) => v.device_ptr(),
            PreColValues::F64(v) => v.device_ptr(),
            PreColValues::Bool(v) => v.device_ptr(),
            PreColValues::Decimal128 { values, .. } => values.device_ptr(),
        }
    }

    fn validity_device_ptr(&self) -> Option<CUdeviceptr> {
        self.valid_mask.as_ref().map(|m| m.device_ptr())
    }

    fn has_validity(&self) -> bool {
        self.valid_mask.is_some()
    }

    fn ensure_validity(&mut self, n_rows: usize) -> BoltResult<()> {
        if self.valid_mask.is_none() {
            self.valid_mask = Some(GpuVec::<u8>::from_slice(&vec![1u8; n_rows])?);
        }
        Ok(())
    }

    #[allow(clippy::wrong_self_convention)]
    fn to_host_col(self, n_rows: usize) -> BoltResult<HostCol> {
        let PreCol { values, valid_mask } = self;
        let validity: Option<Vec<u8>> = match valid_mask {
            Some(v) => Some(copy_back::<u8>(&v, n_rows)?),
            None => None,
        };
        let host_values = match values {
            PreColValues::I32(v) => HostColValues::I32(copy_back::<i32>(&v, n_rows)?),
            PreColValues::I64(v) => HostColValues::I64(copy_back::<i64>(&v, n_rows)?),
            PreColValues::F32(v) => HostColValues::F32(copy_back::<f32>(&v, n_rows)?),
            PreColValues::F64(v) => HostColValues::F64(copy_back::<f64>(&v, n_rows)?),
            PreColValues::Bool(v) => HostColValues::Bool(copy_back::<u8>(&v, n_rows)?),
            PreColValues::Date32(v) => HostColValues::Date32(copy_back::<i32>(&v, n_rows)?),
            PreColValues::Timestamp { values, unit, tz } => HostColValues::Timestamp {
                values: copy_back::<i64>(&values, n_rows)?,
                unit,
                tz,
            },
            PreColValues::Decimal128 {
                values,
                precision,
                scale,
            } => {
                let raw = copy_back::<u64>(&values, 2 * n_rows)?;
                let mut i128_vals: Vec<i128> = Vec::with_capacity(n_rows);
                for pair in raw.chunks_exact(2) {
                    let lo = pair[0] as u128;
                    let hi = (pair[1] as u128) << 64;
                    i128_vals.push((lo | hi) as i128);
                }
                HostColValues::Decimal128 {
                    values: i128_vals,
                    precision,
                    scale,
                }
            }
        };
        Ok(HostCol {
            values: host_values,
            validity,
        })
    }
}

pub(crate) struct HostCol {
    values: HostColValues,
    validity: Option<Vec<u8>>,
}

enum HostColValues {
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Bool(Vec<u8>),
    Date32(Vec<i32>),
    Timestamp {
        values: Vec<i64>,
        unit: TimeUnit,
        tz: Option<&'static str>,
    },
    Decimal128 {
        values: Vec<i128>,
        precision: u8,
        scale: i8,
    },
}

impl HostCol {
    fn len(&self) -> usize {
        match &self.values {
            HostColValues::I32(v) | HostColValues::Date32(v) => v.len(),
            HostColValues::I64(v) | HostColValues::Timestamp { values: v, .. } => v.len(),
            HostColValues::F32(v) => v.len(),
            HostColValues::F64(v) => v.len(),
            HostColValues::Bool(v) => v.len(),
            HostColValues::Decimal128 { values, .. } => values.len(),
        }
    }

    fn compact(self, mask: &[bool]) -> BoltResult<HostCol> {
        if mask.len() != self.len() {
            return Err(BoltError::Other(format!(
                "groupby_with_pre: mask length {} != column length {}",
                mask.len(),
                self.len()
            )));
        }
        let HostCol { values, validity } = self;
        let values = match values {
            HostColValues::I32(v) => HostColValues::I32(filter_vec(v, mask)),
            HostColValues::I64(v) => HostColValues::I64(filter_vec(v, mask)),
            HostColValues::F32(v) => HostColValues::F32(filter_vec(v, mask)),
            HostColValues::F64(v) => HostColValues::F64(filter_vec(v, mask)),
            HostColValues::Bool(v) => HostColValues::Bool(filter_vec(v, mask)),
            HostColValues::Date32(v) => HostColValues::Date32(filter_vec(v, mask)),
            HostColValues::Timestamp { values, unit, tz } => HostColValues::Timestamp {
                values: filter_vec(values, mask),
                unit,
                tz,
            },
            HostColValues::Decimal128 {
                values,
                precision,
                scale,
            } => HostColValues::Decimal128 {
                values: filter_vec(values, mask),
                precision,
                scale,
            },
        };
        let validity = validity.map(|v| filter_vec(v, mask));
        Ok(HostCol { values, validity })
    }

    #[cfg(test)]
    fn strip_nulls(self) -> HostCol {
        let HostCol { values, validity } = self;
        let Some(v) = validity else {
            return HostCol {
                values,
                validity: None,
            };
        };
        let keep: Vec<bool> = v.iter().map(|b| *b != 0).collect();
        let values = match values {
            HostColValues::I32(x) => HostColValues::I32(filter_vec(x, &keep)),
            HostColValues::I64(x) => HostColValues::I64(filter_vec(x, &keep)),
            HostColValues::F32(x) => HostColValues::F32(filter_vec(x, &keep)),
            HostColValues::F64(x) => HostColValues::F64(filter_vec(x, &keep)),
            HostColValues::Bool(x) => HostColValues::Bool(filter_vec(x, &keep)),
            HostColValues::Date32(x) => HostColValues::Date32(filter_vec(x, &keep)),
            HostColValues::Timestamp { values, unit, tz } => HostColValues::Timestamp {
                values: filter_vec(values, &keep),
                unit,
                tz,
            },
            HostColValues::Decimal128 {
                values,
                precision,
                scale,
            } => HostColValues::Decimal128 {
                values: filter_vec(values, &keep),
                precision,
                scale,
            },
        };
        HostCol {
            values,
            validity: None,
        }
    }

    /// Materialise this host column as an Arrow [`ArrayRef`], returning
    /// `(array, has_nulls)`. Only attaches a [`NullBuffer`] when `validity`
    /// actually carries at least one `0` byte, keeping non-null columns on the
    /// fast null-free downstream paths.
    fn into_arrow_array(self) -> BoltResult<(ArrayRef, bool)> {
        let HostCol { values, validity } = self;
        let null_buf: Option<NullBuffer> = match validity {
            Some(v) if v.contains(&0) => {
                let bools: Vec<bool> = v.into_iter().map(|b| b != 0).collect();
                Some(NullBuffer::from(bools))
            }
            _ => None,
        };
        let has_nulls = null_buf.is_some();

        let arr: ArrayRef = match values {
            HostColValues::I32(v) => Arc::new(Int32Array::new(v.into(), null_buf)),
            HostColValues::I64(v) => Arc::new(Int64Array::new(v.into(), null_buf)),
            HostColValues::F32(v) => Arc::new(Float32Array::new(v.into(), null_buf)),
            HostColValues::F64(v) => Arc::new(Float64Array::new(v.into(), null_buf)),
            HostColValues::Bool(v) => {
                let bits = BooleanBuffer::from(v.into_iter().map(|b| b != 0).collect::<Vec<_>>());
                Arc::new(BooleanArray::new(bits, null_buf))
            }
            HostColValues::Date32(v) => Arc::new(Date32Array::new(v.into(), null_buf)),
            HostColValues::Timestamp { values, unit, tz } => {
                let tz_arc: Option<Arc<str>> = tz.map(Arc::from);
                match unit {
                    TimeUnit::Second => Arc::new(
                        TimestampSecondArray::new(values.into(), null_buf)
                            .with_timezone_opt(tz_arc),
                    ),
                    TimeUnit::Millisecond => Arc::new(
                        TimestampMillisecondArray::new(values.into(), null_buf)
                            .with_timezone_opt(tz_arc),
                    ),
                    TimeUnit::Microsecond => Arc::new(
                        TimestampMicrosecondArray::new(values.into(), null_buf)
                            .with_timezone_opt(tz_arc),
                    ),
                    TimeUnit::Nanosecond => Arc::new(
                        TimestampNanosecondArray::new(values.into(), null_buf)
                            .with_timezone_opt(tz_arc),
                    ),
                }
            }
            HostColValues::Decimal128 {
                values,
                precision,
                scale,
            } => {
                let da = Decimal128Array::new(values.into(), null_buf)
                    .with_precision_and_scale(precision, scale)
                    .map_err(|e| {
                        BoltError::Type(format!(
                            "Decimal128 pre output precision/scale ({precision}, {scale}) invalid: {e}"
                        ))
                    })?;
                Arc::new(da)
            }
        };
        Ok((arr, has_nulls))
    }
}

fn host_col_matches_dtype(col: &HostCol, dtype: DataType) -> bool {
    match (&col.values, dtype) {
        (HostColValues::I32(_), DataType::Int32)
        | (HostColValues::I64(_), DataType::Int64)
        | (HostColValues::F32(_), DataType::Float32)
        | (HostColValues::F64(_), DataType::Float64)
        | (HostColValues::Bool(_), DataType::Bool)
        | (HostColValues::Date32(_), DataType::Date32) => true,
        (
            HostColValues::Timestamp {
                unit: u1, tz: tz1, ..
            },
            DataType::Timestamp(u2, tz2),
        ) => *u1 == u2 && *tz1 == tz2,
        (
            HostColValues::Decimal128 {
                precision: p1,
                scale: s1,
                ..
            },
            DataType::Decimal128(p2, s2),
        ) => *p1 == p2 && *s1 == s2,
        _ => false,
    }
}

fn filter_vec<T: Copy>(v: Vec<T>, mask: &[bool]) -> Vec<T> {
    v.into_iter()
        .zip(mask.iter())
        .filter_map(|(x, &k)| if k { Some(x) } else { None })
        .collect()
}

fn copy_back<T>(v: &GpuVec<T>, n_rows: usize) -> BoltResult<Vec<T>>
where
    T: Pod,
{
    let host = v.to_vec()?;
    if host.len() != n_rows {
        return Err(BoltError::Other(format!(
            "internal: device buffer length {} did not match expected {}",
            host.len(),
            n_rows
        )));
    }
    Ok(host)
}

fn downcast_err(role: &str, expected: &str) -> BoltError {
    BoltError::Type(format!(
        "groupby_with_pre: pre kernel {} could not be downcast to {}",
        role, expected
    ))
}

fn arrow_dtype_to_plan(d: &ArrowDataType) -> BoltResult<DataType> {
    crate::exec::schema_convert::arrow_dtype_to_plan(d)
}

pub(crate) struct FixedPointExprRewrite {
    pub(crate) spec: KernelSpec,
    pub(crate) replaced: Vec<Option<(usize, f64, bool)>>,
    pub(crate) input_ptrs: Vec<CUdeviceptr>,
    pub(crate) input_encodings: Vec<crate::plan::physical_plan::ColumnEncoding>,
    pub(crate) dict_ptrs: Vec<CUdeviceptr>,
    pub(crate) dict_lens: Vec<Option<usize>>,
    pub(crate) owned_dicts: Vec<GpuVec<i64>>,
}

pub(crate) type KnownBounds = (Vec<Option<(i64, i64)>>, Vec<Option<(i64, i64, i64)>>);

pub(crate) fn resident_known_bounds(spec: &KernelSpec, resident: &GpuTable) -> KnownBounds {
    let int_bounds = spec
        .inputs
        .iter()
        .map(|io| {
            resident
                .columns
                .iter()
                .find(|c| c.name == io.name)
                .and_then(|col| match &col.data {
                    crate::exec::gpu_table::GpuColumnData::I32Narrow {
                        min_val, max_val, ..
                    } => Some((i64::from(*min_val), i64::from(*max_val))),
                    _ => None,
                })
        })
        .collect();
    let fixed_bounds = spec
        .inputs
        .iter()
        .map(|io| {
            resident
                .columns
                .iter()
                .find(|c| c.name == io.name)
                .and_then(|col| match &col.data {
                    crate::exec::gpu_table::GpuColumnData::F64Fixed {
                        scale,
                        min_scaled,
                        max_scaled,
                        ..
                    } => Some((*scale, *min_scaled, *max_scaled)),
                    _ => None,
                })
        })
        .collect();
    (int_bounds, fixed_bounds)
}

struct FixedPointRewrite {
    spec: KernelSpec,
    aggs: Vec<FusedGroupAgg>,
    input_ptrs: Vec<CUdeviceptr>,
    input_encodings: Vec<crate::plan::physical_plan::ColumnEncoding>,
    dict_ptrs: Vec<CUdeviceptr>,
    dict_lens: Vec<Option<usize>>,
    owned_dicts: Vec<GpuVec<i64>>,
    meta: Vec<Option<(f64, bool)>>,
}

#[allow(clippy::too_many_arguments)]
fn try_rewrite_fixed_point_aggs(
    spec: &KernelSpec,
    aggs: &[FusedGroupAgg],
    known_input_bounds: &[Option<(i64, i64)>],
    known_fixed_bounds: &[Option<(i64, i64, i64)>],
    input_ptrs: &[CUdeviceptr],
    input_encodings: &[crate::plan::physical_plan::ColumnEncoding],
    dict_ptrs: &[CUdeviceptr],
    dict_lens: &[Option<usize>],
    host_dicts: &[Option<std::sync::Arc<[f64]>>],
    has_count_agg: bool,
    n_rows: usize,
    stream: &CudaStream,
) -> BoltResult<Option<FixedPointRewrite>> {
    let targets: Vec<Option<(usize, bool)>> = aggs
        .iter()
        .map(|agg| match *agg {
            FusedGroupAgg::Reduce {
                out_col,
                op: ReduceOp::Sum,
                in_dtype: DataType::Float64,
            } => Some((out_col, false)),
            FusedGroupAgg::Avg {
                out_col,
                in_dtype: DataType::Float64,
            } if has_count_agg => Some((out_col, true)),
            _ => None,
        })
        .collect();
    let Some(rw) = try_rewrite_fixed_point_exprs(
        spec,
        &targets,
        known_input_bounds,
        known_fixed_bounds,
        input_ptrs,
        input_encodings,
        dict_ptrs,
        dict_lens,
        host_dicts,
        n_rows,
        stream,
    )?
    else {
        return Ok(None);
    };
    let mut new_aggs = aggs.to_vec();
    let mut meta = vec![None; aggs.len()];
    for (i, r) in rw.replaced.iter().enumerate() {
        if let Some((new_out_col, scale, is_avg)) = *r {
            new_aggs[i] = FusedGroupAgg::Reduce {
                out_col: new_out_col,
                op: ReduceOp::Sum,
                in_dtype: DataType::Int32,
            };
            meta[i] = Some((scale, is_avg));
        }
    }
    Ok(Some(FixedPointRewrite {
        spec: rw.spec,
        aggs: new_aggs,
        input_ptrs: rw.input_ptrs,
        input_encodings: rw.input_encodings,
        dict_ptrs: rw.dict_ptrs,
        dict_lens: rw.dict_lens,
        owned_dicts: rw.owned_dicts,
        meta,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_rewrite_fixed_point_exprs(
    spec: &KernelSpec,
    targets: &[Option<(usize, bool)>],
    known_input_bounds: &[Option<(i64, i64)>],
    known_fixed_bounds: &[Option<(i64, i64, i64)>],
    input_ptrs: &[CUdeviceptr],
    input_encodings: &[crate::plan::physical_plan::ColumnEncoding],
    dict_ptrs: &[CUdeviceptr],
    dict_lens: &[Option<usize>],
    host_dicts: &[Option<std::sync::Arc<[f64]>>],
    max_rows_in_acc: usize,
    stream: &CudaStream,
) -> BoltResult<Option<FixedPointExprRewrite>> {
    #[derive(Clone)]
    enum FpNode {
        Const(i64),
        I32Col(usize),
        DictI64Col(usize),
        FixedI64Col(usize, bool),
        Bin(BinaryOp, Box<FpNode>, Box<FpNode>, bool),
    }
    #[derive(Clone)]
    struct FpVal {
        scale: i64,
        min: i64,
        max: i64,
        node: FpNode,
    }

    let find_exact_scale = |vals: &[f64]| -> Option<(i64, i64, i64, Vec<i64>)> {
        for &s in &[1_i64, 10, 100, 1_000, 10_000] {
            let sf = s as f64;
            let mut ok = true;
            let mut min_v = i64::MAX;
            let mut max_v = i64::MIN;
            let mut scaled = Vec::with_capacity(vals.len());
            for &v in vals {
                if !v.is_finite() {
                    ok = false;
                    break;
                }
                let r = (v * sf).round();
                if r.abs() > (i32::MAX as f64) || (r / sf - v).abs() > 1e-12 * v.abs().max(1.0) {
                    ok = false;
                    break;
                }
                let ri = r as i64;
                min_v = min_v.min(ri);
                max_v = max_v.max(ri);
                scaled.push(ri);
            }
            if ok && min_v <= max_v {
                return Some((s, min_v, max_v, scaled));
            }
        }
        None
    };

    type ScaledDictEntry = Option<(i64, i64, i64, Vec<i64>)>;
    let mut dict_scaled: Vec<ScaledDictEntry> = vec![None; host_dicts.len()];
    for (i, hd_opt) in host_dicts.iter().enumerate() {
        if let Some(hd) = hd_opt {
            dict_scaled[i] = find_exact_scale(hd);
        }
    }

    let mut reg_fp: HashMap<u32, FpVal> = HashMap::new();
    let mut store_src: HashMap<usize, u32> = HashMap::new();
    let mut cmp_rewrites: HashMap<u32, (BinaryOp, FpNode, FpNode)> = HashMap::new();
    for op in &spec.ops {
        match *op {
            Op::Const {
                dst,
                lit: Literal::Int32(v),
            } => {
                reg_fp.insert(
                    dst.id(),
                    FpVal {
                        scale: 1,
                        min: i64::from(v),
                        max: i64::from(v),
                        node: FpNode::Const(i64::from(v)),
                    },
                );
            }
            Op::Const {
                dst,
                lit: Literal::Float64(v),
            } => {
                if let Some((s, mn, mx, _)) = find_exact_scale(&[v]) {
                    reg_fp.insert(
                        dst.id(),
                        FpVal {
                            scale: s,
                            min: mn,
                            max: mx,
                            node: FpNode::Const(mn),
                        },
                    );
                }
            }
            Op::LoadColumn {
                dst,
                col_idx,
                dtype: DataType::Int32,
            } => {
                if let Some(Some((lo, hi))) = known_input_bounds.get(col_idx) {
                    if *lo >= i64::from(i32::MIN) && *hi <= i64::from(i32::MAX) {
                        reg_fp.insert(
                            dst.id(),
                            FpVal {
                                scale: 1,
                                min: *lo,
                                max: *hi,
                                node: FpNode::I32Col(col_idx),
                            },
                        );
                    }
                }
            }
            Op::LoadColumn {
                dst,
                col_idx,
                dtype: DataType::Float64,
            } => {
                use crate::plan::physical_plan::ColumnEncoding;
                match input_encodings.get(col_idx) {
                    Some(
                        enc @ (ColumnEncoding::FixedU8 { scale, min_scaled }
                        | ColumnEncoding::FixedU16 { scale, min_scaled }),
                    ) => {
                        let span = if matches!(enc, ColumnEncoding::FixedU8 { .. }) {
                            255_i64
                        } else {
                            65_535_i64
                        };
                        let (s, mn, mx) = known_fixed_bounds
                            .get(col_idx)
                            .copied()
                            .flatten()
                            .unwrap_or((*scale, *min_scaled, *min_scaled + span));
                        let fits_i32 = mn >= i64::from(i32::MIN) && mx <= i64::from(i32::MAX);
                        reg_fp.insert(
                            dst.id(),
                            FpVal {
                                scale: s,
                                min: mn,
                                max: mx,
                                node: FpNode::FixedI64Col(col_idx, fits_i32),
                            },
                        );
                    }
                    _ => {
                        if let Some(Some((s, mn, mx, _))) = dict_scaled.get(col_idx) {
                            reg_fp.insert(
                                dst.id(),
                                FpVal {
                                    scale: *s,
                                    min: *mn,
                                    max: *mx,
                                    node: FpNode::DictI64Col(col_idx),
                                },
                            );
                        }
                    }
                }
            }
            Op::Cast {
                dst,
                src,
                from: DataType::Int32,
                to: DataType::Float64,
            } => {
                if let Some(v) = reg_fp.get(&src.id()).cloned() {
                    reg_fp.insert(dst.id(), v);
                }
            }
            Op::Binary {
                dst,
                op: bin_op @ (BinaryOp::Mul | BinaryOp::Add | BinaryOp::Sub),
                lhs,
                rhs,
                dtype: DataType::Float64,
                result_dtype: DataType::Float64,
            } => {
                if let (Some(l), Some(r)) = (reg_fp.get(&lhs.id()), reg_fp.get(&rhs.id())) {
                    let combined = match bin_op {
                        BinaryOp::Mul => l.scale.checked_mul(r.scale).and_then(|ns| {
                            if ns > 100_000_000 {
                                return None;
                            }
                            let p = [
                                i128::from(l.min) * i128::from(r.min),
                                i128::from(l.min) * i128::from(r.max),
                                i128::from(l.max) * i128::from(r.min),
                                i128::from(l.max) * i128::from(r.max),
                            ];
                            let mn = *p.iter().min().unwrap();
                            let mx = *p.iter().max().unwrap();
                            if mn >= i128::from(i64::MIN / 2) && mx <= i128::from(i64::MAX / 2) {
                                let fits_i32 = mn >= i128::from(i32::MIN)
                                    && mx <= i128::from(i32::MAX)
                                    && l.min >= i64::from(i32::MIN)
                                    && l.max <= i64::from(i32::MAX)
                                    && r.min >= i64::from(i32::MIN)
                                    && r.max <= i64::from(i32::MAX);
                                Some(FpVal {
                                    scale: ns,
                                    min: mn as i64,
                                    max: mx as i64,
                                    node: FpNode::Bin(
                                        BinaryOp::Mul,
                                        Box::new(l.node.clone()),
                                        Box::new(r.node.clone()),
                                        fits_i32,
                                    ),
                                })
                            } else {
                                None
                            }
                        }),
                        BinaryOp::Add | BinaryOp::Sub => {
                            let target_s = l.scale.max(r.scale);
                            if target_s % l.scale == 0 && target_s % r.scale == 0 {
                                let fl = target_s / l.scale;
                                let fr = target_s / r.scale;
                                let scale_node =
                                    |n: &FpNode,
                                     v_min: i64,
                                     v_max: i64,
                                     f: i64|
                                     -> Option<FpNode> {
                                        if f == 1 {
                                            Some(n.clone())
                                        } else {
                                            let pmin = i128::from(v_min) * i128::from(f);
                                            let pmax = i128::from(v_max) * i128::from(f);
                                            let fits_i32 = pmin >= i128::from(i32::MIN)
                                                && pmax <= i128::from(i32::MAX)
                                                && v_min >= i64::from(i32::MIN)
                                                && v_max <= i64::from(i32::MAX)
                                                && i32::try_from(f).is_ok();
                                            Some(FpNode::Bin(
                                                BinaryOp::Mul,
                                                Box::new(n.clone()),
                                                Box::new(FpNode::Const(f)),
                                                fits_i32,
                                            ))
                                        }
                                    };
                                if let (Some(ln), Some(rn)) = (
                                    scale_node(&l.node, l.min, l.max, fl),
                                    scale_node(&r.node, r.min, r.max, fr),
                                ) {
                                    let lmn = i128::from(l.min) * i128::from(fl);
                                    let lmx = i128::from(l.max) * i128::from(fl);
                                    let rmn = i128::from(r.min) * i128::from(fr);
                                    let rmx = i128::from(r.max) * i128::from(fr);
                                    let (mn, mx) = if bin_op == BinaryOp::Add {
                                        (lmn + rmn, lmx + rmx)
                                    } else {
                                        (lmn - rmx, lmx - rmn)
                                    };
                                    if mn >= i128::from(i64::MIN / 2)
                                        && mx <= i128::from(i64::MAX / 2)
                                    {
                                        let fits_i32 = mn >= i128::from(i32::MIN)
                                            && mx <= i128::from(i32::MAX)
                                            && lmn >= i128::from(i32::MIN)
                                            && lmx <= i128::from(i32::MAX)
                                            && rmn >= i128::from(i32::MIN)
                                            && rmx <= i128::from(i32::MAX);
                                        Some(FpVal {
                                            scale: target_s,
                                            min: mn as i64,
                                            max: mx as i64,
                                            node: FpNode::Bin(
                                                bin_op,
                                                Box::new(ln),
                                                Box::new(rn),
                                                fits_i32,
                                            ),
                                        })
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(cv) = combined {
                        reg_fp.insert(dst.id(), cv);
                    }
                }
            }
            Op::Store { col_idx, src, .. } => {
                store_src.insert(col_idx, src.id());
            }
            Op::Binary {
                dst,
                op:
                    cmp_op @ (BinaryOp::Eq
                    | BinaryOp::NotEq
                    | BinaryOp::Lt
                    | BinaryOp::LtEq
                    | BinaryOp::Gt
                    | BinaryOp::GtEq),
                lhs,
                rhs,
                dtype: DataType::Float64,
                result_dtype: DataType::Bool,
            } => {
                if let (Some(l), Some(r)) = (reg_fp.get(&lhs.id()), reg_fp.get(&rhs.id())) {
                    let target_s = l.scale.max(r.scale);
                    if target_s % l.scale == 0 && target_s % r.scale == 0 {
                        let fl = target_s / l.scale;
                        let fr = target_s / r.scale;
                        let scale_ok = |v: &FpVal, f: i64| -> Option<FpNode> {
                            if f == 1 {
                                Some(v.node.clone())
                            } else {
                                let mn = i128::from(v.min) * i128::from(f);
                                let mx = i128::from(v.max) * i128::from(f);
                                if mn >= i128::from(i64::MIN / 2) && mx <= i128::from(i64::MAX / 2)
                                {
                                    let fits_i32 = mn >= i128::from(i32::MIN)
                                        && mx <= i128::from(i32::MAX)
                                        && v.min >= i64::from(i32::MIN)
                                        && v.max <= i64::from(i32::MAX)
                                        && i32::try_from(f).is_ok();
                                    Some(FpNode::Bin(
                                        BinaryOp::Mul,
                                        Box::new(v.node.clone()),
                                        Box::new(FpNode::Const(f)),
                                        fits_i32,
                                    ))
                                } else {
                                    None
                                }
                            }
                        };
                        if let (Some(ln), Some(rn)) = (scale_ok(l, fl), scale_ok(r, fr)) {
                            cmp_rewrites.insert(dst.id(), (cmp_op, ln, rn));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let n_rows_128 = max_rows_in_acc as i128;
    let i64_limit = i128::from(i64::MAX / 2);
    let mut conversions: Vec<(usize, usize, FpVal, bool)> = Vec::new();
    for (agg_i, target) in targets.iter().enumerate() {
        let Some((out_col, is_avg)) = *target else {
            continue;
        };
        let Some(&src_id) = store_src.get(&out_col) else {
            continue;
        };
        let Some(fv) = reg_fp.get(&src_id) else {
            continue;
        };
        let max_abs = i128::from(fv.max.abs().max(fv.min.abs()));
        if max_abs.saturating_mul(n_rows_128) <= i64_limit {
            conversions.push((agg_i, out_col, fv.clone(), is_avg));
        }
    }
    if conversions.is_empty() {
        return Ok(None);
    }

    let mut new_spec = spec.clone();
    let mut new_input_ptrs = input_ptrs.to_vec();
    let mut new_input_encodings = input_encodings.to_vec();
    let mut new_dict_ptrs = dict_ptrs.to_vec();
    let mut new_dict_lens = dict_lens.to_vec();
    let mut owned_dicts: Vec<GpuVec<i64>> = Vec::new();
    let mut replaced: Vec<Option<(usize, f64, bool)>> = vec![None; targets.len()];
    let mut dict_col_cache: HashMap<usize, usize> = HashMap::new();
    let mut next_reg = new_spec.register_count.max(
        new_spec
            .ops
            .iter()
            .filter_map(|o| match *o {
                Op::LoadColumn { dst, .. }
                | Op::Const { dst, .. }
                | Op::Cast { dst, .. }
                | Op::Binary { dst, .. } => Some(dst.id() + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0),
    );
    let mut fresh = || {
        let r = Reg(next_reg);
        next_reg += 1;
        r
    };

    fn emit_fp_node(
        node: &FpNode,
        ops: &mut Vec<Op>,
        fresh: &mut dyn FnMut() -> Reg,
        dict_col_cache: &mut HashMap<usize, usize>,
        dict_scaled: &[ScaledDictEntry],
        new_spec: &mut KernelSpec,
        new_input_ptrs: &mut Vec<CUdeviceptr>,
        new_input_encodings: &mut Vec<crate::plan::physical_plan::ColumnEncoding>,
        new_dict_ptrs: &mut Vec<CUdeviceptr>,
        new_dict_lens: &mut Vec<Option<usize>>,
        owned_dicts: &mut Vec<GpuVec<i64>>,
        stream: &CudaStream,
    ) -> BoltResult<(Reg, DataType)> {
        match node {
            FpNode::Const(v) => {
                let r = fresh();
                if let Ok(v32) = i32::try_from(*v) {
                    ops.push(Op::Const {
                        dst: r,
                        lit: Literal::Int32(v32),
                    });
                    Ok((r, DataType::Int32))
                } else {
                    ops.push(Op::Const {
                        dst: r,
                        lit: Literal::Int64(*v),
                    });
                    Ok((r, DataType::Int64))
                }
            }
            FpNode::I32Col(col_idx) => {
                let r32 = fresh();
                ops.push(Op::LoadColumn {
                    dst: r32,
                    col_idx: *col_idx,
                    dtype: DataType::Int32,
                });
                Ok((r32, DataType::Int32))
            }
            FpNode::FixedI64Col(col_idx, fits_i32) => {
                let r = fresh();
                let dt = if *fits_i32 {
                    DataType::Int32
                } else {
                    DataType::Int64
                };
                ops.push(Op::LoadColumn {
                    dst: r,
                    col_idx: *col_idx,
                    dtype: dt,
                });
                Ok((r, dt))
            }
            FpNode::DictI64Col(orig_col) => {
                let fp_col = if let Some(&c) = dict_col_cache.get(orig_col) {
                    c
                } else {
                    let (_, _, _, ref scaled_vec) = dict_scaled[*orig_col].as_ref().unwrap();
                    let gpu_d = GpuVec::<i64>::from_slice_async(scaled_vec, stream.raw())?;
                    let dp = gpu_d.device_ptr();
                    let dl = gpu_d.len();
                    owned_dicts.push(gpu_d);
                    let c = new_spec.inputs.len();
                    new_spec.inputs.push(ColumnIO {
                        name: format!("__fp_dict_{orig_col}"),
                        dtype: DataType::Int64,
                    });
                    new_spec.input_has_validity.push(false);
                    new_input_ptrs.push(new_input_ptrs[*orig_col]);
                    new_input_encodings.push(new_input_encodings[*orig_col]);
                    new_dict_ptrs.push(dp);
                    new_dict_lens.push(Some(dl));
                    dict_col_cache.insert(*orig_col, c);
                    c
                };
                let r64 = fresh();
                ops.push(Op::LoadColumn {
                    dst: r64,
                    col_idx: fp_col,
                    dtype: DataType::Int64,
                });
                Ok((r64, DataType::Int64))
            }
            FpNode::Bin(op, l, r, fits_i32) => {
                let (mut lr, ldt) = emit_fp_node(
                    l,
                    ops,
                    fresh,
                    dict_col_cache,
                    dict_scaled,
                    new_spec,
                    new_input_ptrs,
                    new_input_encodings,
                    new_dict_ptrs,
                    new_dict_lens,
                    owned_dicts,
                    stream,
                )?;
                let (mut rr, rdt) = emit_fp_node(
                    r,
                    ops,
                    fresh,
                    dict_col_cache,
                    dict_scaled,
                    new_spec,
                    new_input_ptrs,
                    new_input_encodings,
                    new_dict_ptrs,
                    new_dict_lens,
                    owned_dicts,
                    stream,
                )?;
                let dt = if *fits_i32 && ldt == DataType::Int32 && rdt == DataType::Int32 {
                    DataType::Int32
                } else {
                    if ldt == DataType::Int32 {
                        let r64 = fresh();
                        ops.push(Op::Cast {
                            dst: r64,
                            src: lr,
                            from: DataType::Int32,
                            to: DataType::Int64,
                        });
                        lr = r64;
                    }
                    if rdt == DataType::Int32 {
                        let r64 = fresh();
                        ops.push(Op::Cast {
                            dst: r64,
                            src: rr,
                            from: DataType::Int32,
                            to: DataType::Int64,
                        });
                        rr = r64;
                    }
                    DataType::Int64
                };
                let dst = fresh();
                ops.push(Op::Binary {
                    dst,
                    op: *op,
                    lhs: lr,
                    rhs: rr,
                    dtype: dt,
                    result_dtype: dt,
                });
                Ok((dst, dt))
            }
        }
    }

    let mut extra_ops: Vec<Op> = Vec::new();
    let mut replaced_outs_set: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (agg_i, old_out_col, fv, is_avg) in conversions {
        let (mut res_reg, res_dt) = emit_fp_node(
            &fv.node,
            &mut extra_ops,
            &mut fresh,
            &mut dict_col_cache,
            &dict_scaled,
            &mut new_spec,
            &mut new_input_ptrs,
            &mut new_input_encodings,
            &mut new_dict_ptrs,
            &mut new_dict_lens,
            &mut owned_dicts,
            stream,
        )?;
        if res_dt == DataType::Int32 {
            let r64 = fresh();
            extra_ops.push(Op::Cast {
                dst: r64,
                src: res_reg,
                from: DataType::Int32,
                to: DataType::Int64,
            });
            res_reg = r64;
        }
        let new_out_col = new_spec.outputs.len();
        new_spec.outputs.push(ColumnIO {
            name: format!("__fp_agg_{agg_i}"),
            dtype: DataType::Int64,
        });
        new_spec.output_has_validity.push(false);
        extra_ops.push(Op::Store {
            src: res_reg,
            col_idx: new_out_col,
            dtype: DataType::Int64,
        });
        replaced[agg_i] = Some((new_out_col, fv.scale as f64, is_avg));
        replaced_outs_set.insert(old_out_col);
    }
    let old_ops = std::mem::take(&mut new_spec.ops);
    let mut new_ops: Vec<Op> = Vec::with_capacity(old_ops.len() + extra_ops.len());
    for op in old_ops {
        if let Op::Binary {
            dst,
            dtype: DataType::Float64,
            result_dtype: DataType::Bool,
            ..
        } = op
        {
            if let Some((cmp_op, ln, rn)) = cmp_rewrites.get(&dst.id()) {
                let (mut lr, ldt) = emit_fp_node(
                    ln,
                    &mut new_ops,
                    &mut fresh,
                    &mut dict_col_cache,
                    &dict_scaled,
                    &mut new_spec,
                    &mut new_input_ptrs,
                    &mut new_input_encodings,
                    &mut new_dict_ptrs,
                    &mut new_dict_lens,
                    &mut owned_dicts,
                    stream,
                )?;
                let (mut rr, rdt) = emit_fp_node(
                    rn,
                    &mut new_ops,
                    &mut fresh,
                    &mut dict_col_cache,
                    &dict_scaled,
                    &mut new_spec,
                    &mut new_input_ptrs,
                    &mut new_input_encodings,
                    &mut new_dict_ptrs,
                    &mut new_dict_lens,
                    &mut owned_dicts,
                    stream,
                )?;
                let cmp_dt = if ldt == DataType::Int32 && rdt == DataType::Int32 {
                    DataType::Int32
                } else {
                    if ldt == DataType::Int32 {
                        let r64 = fresh();
                        new_ops.push(Op::Cast {
                            dst: r64,
                            src: lr,
                            from: DataType::Int32,
                            to: DataType::Int64,
                        });
                        lr = r64;
                    }
                    if rdt == DataType::Int32 {
                        let r64 = fresh();
                        new_ops.push(Op::Cast {
                            dst: r64,
                            src: rr,
                            from: DataType::Int32,
                            to: DataType::Int64,
                        });
                        rr = r64;
                    }
                    DataType::Int64
                };
                new_ops.push(Op::Binary {
                    dst,
                    op: *cmp_op,
                    lhs: lr,
                    rhs: rr,
                    dtype: cmp_dt,
                    result_dtype: DataType::Bool,
                });
                continue;
            }
        }
        new_ops.push(op);
    }
    new_ops.extend(extra_ops);
    new_spec.ops = new_ops;
    new_spec.register_count = next_reg;

    // Prune dead Float64 ops/stores that are no longer referenced by any non-replaced target.
    let mut live_outs: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (i, t) in targets.iter().enumerate() {
        if replaced[i].is_none() {
            if let Some((out_col, _)) = *t {
                live_outs.insert(out_col);
            }
        }
    }
    let replaced_outs: std::collections::HashSet<usize> = replaced_outs_set
        .into_iter()
        .filter(|c| !live_outs.contains(c))
        .collect();
    if !replaced_outs.is_empty() {
        new_spec.ops.retain(|op| match *op {
            Op::Store { col_idx, .. } => !replaced_outs.contains(&col_idx),
            _ => true,
        });
    }
    let mut needed = std::collections::HashSet::<u32>::new();
    if let Some(p) = new_spec.predicate {
        needed.insert(p.id());
    }
    for op in &new_spec.ops {
        if let Op::Store { src, .. } = *op {
            needed.insert(src.id());
        } else if let Op::Store128 { src_lo, src_hi, .. } = *op {
            needed.insert(src_lo.id());
            needed.insert(src_hi.id());
        }
    }
    let mut keep = vec![false; new_spec.ops.len()];
    for (idx, op) in new_spec.ops.iter().enumerate().rev() {
        let is_needed = match *op {
            Op::Store { .. } | Op::Store128 { .. } => true,
            Op::LoadColumn { dst, .. }
            | Op::Const { dst, .. }
            | Op::Cast { dst, .. }
            | Op::Binary { dst, .. }
            | Op::IsNullCheck { dst, .. }
            | Op::Select { dst, .. }
            | Op::Not { dst, .. }
            | Op::Cmp128 { dst, .. }
            | Op::NarrowI128ToInt { dst, .. }
            | Op::I128ToF64 { dst, .. } => needed.contains(&dst.id()),
            Op::LoadColumn128 { dst_lo, dst_hi, .. }
            | Op::Const128 { dst_lo, dst_hi, .. }
            | Op::Add128 { dst_lo, dst_hi, .. }
            | Op::Sub128 { dst_lo, dst_hi, .. }
            | Op::Mul128 { dst_lo, dst_hi, .. }
            | Op::Div128 { dst_lo, dst_hi, .. }
            | Op::WidenToI128 { dst_lo, dst_hi, .. }
            | Op::F64ToI128 { dst_lo, dst_hi, .. }
            | Op::Select128 { dst_lo, dst_hi, .. } => {
                needed.contains(&dst_lo.id()) || needed.contains(&dst_hi.id())
            }
        };
        if !is_needed {
            continue;
        }
        keep[idx] = true;
        match *op {
            Op::Cast { src, .. }
            | Op::Not { src, .. }
            | Op::WidenToI128 { src, .. }
            | Op::F64ToI128 { src, .. } => {
                needed.insert(src.id());
            }
            Op::Binary { lhs, rhs, .. } => {
                needed.insert(lhs.id());
                needed.insert(rhs.id());
            }
            Op::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                needed.insert(cond.id());
                needed.insert(then_val.id());
                needed.insert(else_val.id());
            }
            _ => {}
        }
    }
    let mut k_iter = keep.into_iter();
    new_spec.ops.retain(|_| k_iter.next().unwrap_or(false));

    Ok(Some(FixedPointExprRewrite {
        spec: new_spec,
        replaced,
        input_ptrs: new_input_ptrs,
        input_encodings: new_input_encodings,
        dict_ptrs: new_dict_ptrs,
        dict_lens: new_dict_lens,
        owned_dicts,
    }))
}

#[cfg(test)]
mod null_propagation_tests {
    use super::*;
    use crate::exec::groupby_common::{
        download_pinned_f64, download_pinned_i32, download_pinned_i64,
    };

    #[test]
    fn host_col_compact_validity_alignment() {
        let col = HostCol {
            values: HostColValues::I32(vec![1, 2, 3, 4]),
            validity: Some(vec![1, 0, 1, 0]),
        };
        let mask = vec![true, true, false, true];
        let compact = col.compact(&mask).expect("compact");
        match compact.values {
            HostColValues::I32(v) => assert_eq!(v, vec![1, 2, 4]),
            _ => panic!("dtype changed"),
        }
        assert_eq!(compact.validity.as_deref(), Some(&[1u8, 0, 0][..]));
    }

    #[test]
    fn host_col_strip_nulls_drops_invalid_rows() {
        let col = HostCol {
            values: HostColValues::F64(vec![1.0, 2.0, 3.0]),
            validity: Some(vec![1, 0, 1]),
        };
        let stripped = col.strip_nulls();
        assert!(stripped.validity.is_none());
        match stripped.values {
            HostColValues::F64(v) => assert_eq!(v, vec![1.0, 3.0]),
            _ => panic!("dtype changed"),
        }
    }

    #[test]
    fn host_col_into_arrow_array_preserves_temporal_and_decimal_nulls() {
        let dec_col = HostCol {
            values: HostColValues::Decimal128 {
                values: vec![1234, 0, -5678],
                precision: 10,
                scale: 2,
            },
            validity: Some(vec![1, 0, 1]),
        };
        let (arr, has_nulls) = dec_col.into_arrow_array().expect("decimal array");
        assert!(has_nulls);
        assert_eq!(arr.null_count(), 1);
        assert!(arr.is_null(1));
        let da = arr.as_any().downcast_ref::<Decimal128Array>().unwrap();
        assert_eq!(da.value(0), 1234);
        assert_eq!(da.value(2), -5678);

        let date_col = HostCol {
            values: HostColValues::Date32(vec![19_000, 19_001]),
            validity: Some(vec![1, 1]),
        };
        let (d_arr, d_nulls) = date_col.into_arrow_array().expect("date array");
        assert!(!d_nulls, "all-valid mask must not attach a NullBuffer");
        assert_eq!(d_arr.null_count(), 0);
    }

    #[test]
    fn to_expr_host_surfaces_nulls() {
        let col = HostCol {
            values: HostColValues::I64(vec![10, 20, 30]),
            validity: Some(vec![1, 0, 1]),
        };
        let lifted = to_expr_host(&col);
        match lifted {
            expr_agg::HostColumn::I64(v) => {
                assert_eq!(v, vec![Some(10), None, Some(30)]);
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn from_expr_host_preserves_validity() {
        let col = expr_agg::HostColumn::F32(vec![Some(1.5f32), None, Some(3.5f32)]);
        let out = from_expr_host(col).expect("ok");
        assert_eq!(out.validity.as_deref(), Some(&[1u8, 0, 1][..]));
        match out.values {
            HostColValues::F32(v) => assert_eq!(v, vec![1.5, 0.0, 3.5]),
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn arrow_null_bearing_int64_array_extracts_validity_bytes() {
        let arr = Int64Array::from(vec![Some(1i64), None, Some(3i64), None, Some(5i64)]);
        assert_eq!(arr.null_count(), 2);
        let bytes: Vec<u8> = (0..arr.len())
            .map(|i| if arr.is_null(i) { 0 } else { 1 })
            .collect();
        assert_eq!(bytes, vec![1, 0, 1, 0, 1]);
    }

    #[test]
    fn direct_gb_slices_targets_l2_resident_slices() {
        const L2: usize = 3 << 20; // RTX 2060
                                   // 500K groups x one 8-byte accumulator = 4 MB > L2 -> 3 slices at 10M+ rows.
        assert_eq!(direct_gb_slices(500_000 * 8, 10_000_000, 500_000, L2), 3);
        // table fits in L2, too few rows, few groups, or unknown L2 -> single pass.
        assert_eq!(direct_gb_slices(1 << 20, 10_000_000, 100_000, L2), 1);
        assert_eq!(direct_gb_slices(500_000 * 8, 1_000_000, 500_000, L2), 1);
        assert_eq!(direct_gb_slices(500_000 * 8, 10_000_000, 500_000, 0), 1);
        assert_eq!(direct_gb_slices(8 << 20, 100_000_000, 60_000, L2), 1);
        // huge tables are capped.
        assert_eq!(direct_gb_slices(1 << 30, 1 << 31, 1 << 20, L2), 8);
    }

    #[test]
    fn pack_validity_bits_small_little_endian() {
        let bytes = vec![1u8, 0, 1, 0, 1];
        let packed = pack_validity_bits(&bytes);
        assert_eq!(packed.len(), 1, "5 rows fit in one u32 word");
        assert_eq!(packed[0], 0b10101, "bit 0 = row 0; bit 4 = row 4");
    }

    #[test]
    fn pack_validity_bits_crosses_word_boundary() {
        let mut bytes = vec![1u8; 35];
        bytes[33] = 0;
        let packed = pack_validity_bits(&bytes);
        assert_eq!(packed.len(), 2);
        assert_eq!(packed[0], 0xFFFF_FFFFu32);
        assert_eq!(packed[1], 0b101);
    }

    #[test]
    fn pack_validity_bits_round_trip() {
        let bytes: Vec<u8> = (0..100u8).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
        let packed = pack_validity_bits(&bytes);
        for (i, &expected) in bytes.iter().enumerate() {
            let word = packed[i / 32];
            let bit = ((word >> (i % 32)) & 1) as u8;
            assert_eq!(bit, expected, "row {i} round-trip mismatch");
        }
    }

    #[test]
    fn pack_validity_bits_empty_pads_to_one_word() {
        let packed = pack_validity_bits(&[]);
        assert_eq!(packed, vec![0u32]);
    }

    #[test]
    #[ignore = "gpu:tier1"]
    fn v07_async_download_pinned_helpers_do_not_panic() {
        let stream = CudaStream::null_or_default();
        let Ok(v_i32) = GpuVec::<i32>::from_slice_async(&[1, 2, 3, 4], stream.raw()) else {
            return;
        };
        let _ = download_pinned_i32(&v_i32, &stream);
        let Ok(v_i64) = GpuVec::<i64>::from_slice_async(&[1i64, 2, 3, 4], stream.raw()) else {
            return;
        };
        let _ = download_pinned_i64(&v_i64, &stream);
        let Ok(v_f32) = GpuVec::<f32>::from_slice_async(&[1.0f32, 2.0, 3.0, 4.0], stream.raw())
        else {
            return;
        };
        let _ = crate::exec::groupby_common::download_pinned_f32(&v_f32, &stream);
        let Ok(v_f64) = GpuVec::<f64>::from_slice_async(&[1.0f64, 2.0, 3.0, 4.0], stream.raw())
        else {
            return;
        };
        let _ = download_pinned_f64(&v_f64, &stream);
    }

    #[test]
    #[ignore = "gpu:tier1"]
    fn v07_async_groupby_with_pre_round_trip() {
        use crate::Engine;

        let mut engine = Engine::new().expect("ctx");
        let keys: Vec<i32> = (0..9i32).map(|i| i % 3).collect();
        let vals: Vec<i64> = (0..9i64).collect();
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("k", ArrowDataType::Int32, false),
            ArrowField::new("v", ArrowDataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(keys)) as ArrayRef,
                Arc::new(Int64Array::from(vals)) as ArrayRef,
            ],
        )
        .unwrap();
        engine.register_table("t", batch).unwrap();

        let h = match engine.sql("SELECT k, SUM(v + v) FROM t GROUP BY k") {
            Ok(h) => h,
            Err(_) => return,
        };
        let out = h.record_batch();
        let mut expected: HashMap<i32, i64> = HashMap::new();
        for v in 0..9i64 {
            *expected.entry((v as i32) % 3).or_default() += v + v;
        }
        let ks = out.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        let ss = out.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        for i in 0..out.num_rows() {
            let k = ks.value(i);
            let s = ss.value(i);
            assert_eq!(Some(&s), expected.get(&k), "k={k} sum={s}");
        }
    }
}
