// SPDX-License-Identifier: AGPL-3.0-only

//! Aggregate execution with a pre-projection / filter pass.
//!
//! The companion to `aggregate.rs`. That module handles the trivial scalar case
//! where every aggregate input is a bare column reference and there is no
//! filter — the physical plan then carries `pre = None` and the aggregator can
//! read columns straight off the scan. This module handles the other case:
//! `pre = Some(KernelSpec)`, used when an aggregate input is a non-trivial
//! expression (e.g. `SUM(price * tax)`) or a filter is present (e.g.
//! `... WHERE region_id = 1`).
//!
//! Pipeline:
//!   1. JIT-compile `pre` as a projection kernel (potentially with a filter)
//!      and launch it to materialise the pre-aggregation columns as device
//!      buffers, exactly the way `engine.rs::execute_projection` does.
//!   2. If `pre.predicate` is set, run a separate predicate-only kernel to
//!      materialise a `u8` keep-mask. The projection kernel leaves zeros in
//!      masked slots (see `engine.rs` TODO), so we just download each column
//!      to the host and compact via the mask.
//!   3. For each `AggregateExpr`, reduce the matching compacted column via
//!      the existing per-block GPU reduction kernel from `agg_kernels`.
//!      `COUNT(_)` uses the post-mask row count directly; `AVG` launches a
//!      single **fused** kernel (`bolt_avg_reduce`) that emits per-block
//!      `(f64 sum, u32 count)` partials in one pass — strictly faster than
//!      the old "SUM kernel + host-side count + host divide" decomposition.
//!   4. Pack the resulting scalars into a single-row Arrow `RecordBatch`
//!      matching `aggregate.output_schema`.
//!
//! Scope (first cut):
//!   - No GROUP BY. `aggregate.group_by` must be empty — `groupby.rs` handles
//!     that case separately.
//!   - Primitive dtypes only (Int32, Int64, Float32, Float64). Bool and Utf8
//!     are rejected; aggregate-input expressions never carry those through
//!     `pre`.
//!   - One-batch-per-launch: `table_batch` is the entire source.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Date32Array, Decimal128Array, Float32Array, Float64Array, Int32Array,
    Int64Array, RecordBatch, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray,
};
use arrow_schema::{DataType as ArrowDataType, Schema as ArrowSchema};
use bytemuck::Pod;

use crate::cuda::buffer::primitive_to_gpu;
use crate::cuda::cuda_sys::{self, CUdeviceptr};
use crate::cuda::GpuVec;
use crate::error::{BoltError, BoltResult};
use crate::exec::aggregate::{null_scalar_array, stddev_to_array};
use crate::exec::expr_agg;
use crate::exec::gpu_table::{GpuColumnData, GpuTable};
use crate::exec::launch::CudaStream;
use crate::exec::module_cache;
use crate::exec::n_rows_to_u32;
use crate::jit::agg_kernels::{
    compile_avg_reduction_kernel, compile_reduction_kernel, ReduceOp, AVG_KERNEL_ENTRY, BLOCK_SIZE,
    REDUCTION_KERNEL_ENTRY,
};
use crate::jit::compile_ptx;
use crate::jit::ptx_gen::{
    compile_fused_scalar_agg_kernel_encoded, output_input_dependencies,
    output_nullable_input_deps, FusedScalarAgg, FUSED_SCALAR_BLOCK_SIZE,
};
use crate::plan::logical_plan::{
    AggregateExpr, BinaryOp, DataType, Expr, Field, Literal, Schema, TimeUnit,
};
use crate::plan::physical_plan::{AggregateSpec, ColumnIO, KernelSpec, Op, PhysicalPlan, Reg};

/// PTX entry-point name for the pre-projection kernel.
const PRE_KERNEL_ENTRY: &str = "bolt_pre_kernel";

/// PTX entry-point name for the predicate-only kernel that materialises the mask.
const PRE_PREDICATE_ENTRY: &str = "bolt_pre_predicate";

/// Threads per block for the pre-projection / predicate launches.
const PRE_BLOCK_SIZE: u32 = 256;

/// Execute an aggregate plan whose `pre` is `Some(_)`.
///
/// Pipeline:
///   1. Run `pre` as a projection (possibly with filter) kernel to materialise
///      pre-aggregation columns as `GpuVec`s.
///   2. (If `pre.predicate`) build a `u8` mask via the predicate-only kernel,
///      then compact each materialised column on host into a contiguous prefix.
///   3. Reduce each compacted column via the existing scalar reduction path.
///   4. Pack scalar results into a single-row Arrow `RecordBatch` matching
///      `aggregate.output_schema`.
///
/// Errors if `aggregate.group_by` is non-empty (handled elsewhere) or if `pre`
/// is `None` (caller should use the scalar reduction path in `aggregate.rs`).
pub fn execute_aggregate_with_pre(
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
                "execute_aggregate_with_pre: expected Aggregate plan, got {:?}",
                std::mem::discriminant(other)
            )))
        }
    };

    let pre_spec = pre.as_ref().ok_or_else(|| {
        BoltError::Other(
            "execute_aggregate_with_pre: pre kernel is None; use aggregate::execute_aggregate"
                .into(),
        )
    })?;

    if !aggregate.group_by.is_empty() {
        return Err(BoltError::Other(
            "agg_with_pre: GROUP BY handled separately".into(),
        ));
    }

    // When the pre kernel reads or produces Bool, temporal, or Decimal128
    // columns, materialise the post-filter pre-stage batch via the shared
    // wider pre-stage runner and delegate to `aggregate::execute_aggregate`.
    if pre_spec
        .inputs
        .iter()
        .chain(pre_spec.outputs.iter())
        .any(|io| {
            matches!(
                io.dtype,
                DataType::Bool
                    | DataType::Date32
                    | DataType::Timestamp(_, _)
                    | DataType::Decimal128(_, _)
            )
        })
    {
        let (rewritten_plan, pre_batch) =
            crate::exec::groupby_with_pre::materialize_pre_stage_batch(
                table,
                pre_spec,
                aggregate,
                table_batch,
            )?;
        return crate::exec::aggregate::execute_aggregate(&rewritten_plan, &pre_batch);
    }

    let n_rows = table_batch.num_rows();

    // 1+2. Run the pre kernel (and, if present, the predicate-only kernel),
    //      then download + host-compact each output column.
    let compacted = run_pre_stage(pre_spec, table_batch, n_rows)?;

    // 3+4. Reduce each materialised column and assemble the output batch.
    let arrow_schema = plan_schema_to_arrow_schema(&aggregate.output_schema)?;
    let arrays = build_scalar_aggregates(aggregate, pre_spec, &compacted)?;

    RecordBatch::try_new(arrow_schema, arrays)
        .map_err(|e| BoltError::Other(format!("failed to build aggregate RecordBatch: {e}")))
}

/// Resident, fully **on-device** fast path for `pre.is_some()` scalar
/// aggregates — the performance fix for the per-query host round-trip.
///
/// The default [`execute_aggregate_with_pre`] path re-uploads every input
/// column from the host batch on each query, downloads the pre-kernel
/// outputs, host-compacts, then re-uploads for the reduce — ~480 MB of PCIe
/// traffic per query for a 4-column SUM at 10M rows, which dominates the
/// wall-clock (~100x below the device bandwidth roofline). This path instead:
///
///   1. reads the pre-kernel **inputs straight from the resident
///      [`GpuTable`]** (already uploaded by `register_table` / cached by
///      `ensure_gpu_table`) — zero per-query input H2D;
///   2. runs the pre kernel into device output buffers;
///   3. **reduces each output buffer in place on the device** — no D2H, no
///      host-compact, no re-upload. Only the final scalars come back.
///
/// When the plan carries a `WHERE` predicate the survivors are compacted
/// **on the device** (`prefix_scan_mask` + `gather_one`, the same tested
/// primitives the projection path uses) before the reduce — so filtered
/// scalar aggregates stay device-resident end-to-end too.
///
/// It is deliberately conservative: it returns `Ok(None)` (the caller then
/// falls back to the host path, preserving behaviour) whenever a precondition
/// isn't met — any input carries NULLs, an input/output dtype isn't a plain
/// numeric, the resident row count disagrees, an aggregate isn't a
/// bare-column `SUM`/`MIN`/`MAX`/`COUNT` (or `COUNT(*)`), or a
/// `SUM`/`MIN`/`MAX` would require accumulator widening (output dtype ≠
/// pre-output dtype). `AVG`/`STDDEV` stay on the host route for now.
///
/// `synthetic` resolves a pre-kernel input that is not a [`GpuTable`] column
/// — the rewriter-emitted `__idx_<col>` dictionary-index columns, which live
/// in the engine's dictionary registry — to its `(dtype, device pointer)`.
/// The pointer must stay valid for the duration of this call.
/// Resolved device pointers and rewritten [`KernelSpec`] for fused resident
/// scalar / `GROUP BY` kernels when columns may carry validity bitmaps.
pub(crate) struct ResolvedFusedInputs {
    pub spec: KernelSpec,
    pub input_ptrs: Vec<CUdeviceptr>,
    pub validity_ptrs: Vec<CUdeviceptr>,
    pub input_encodings: Vec<crate::plan::physical_plan::ColumnEncoding>,
    pub dict_ptrs: Vec<CUdeviceptr>,
    pub dict_lens: Vec<Option<usize>>,
    pub host_dicts: Vec<Option<std::sync::Arc<[f64]>>>,
    pub input_is_nullable: Vec<bool>,
    pub _owned_validity_bufs: Vec<GpuVec<u8>>,
    pub _owned_dict_bufs: Vec<GpuVec<f64>>,
}

/// Returns `true` if any `Store` / `Store128` output transitively reaches a
/// non-strict op (`Select`/`Select128` for `CASE`/`COALESCE`, `IsNullCheck`,
/// `Const(Null)`, or boolean `AND`/`OR`) whose output validity is not simply
/// the conjunction of its referenced input validities.
fn store_ops_have_non_strict_nulls(spec: &KernelSpec) -> bool {
    let mut needed = std::collections::HashSet::<u32>::new();
    for op in &spec.ops {
        match *op {
            Op::Store { src, .. } => {
                needed.insert(src.id());
            }
            Op::Store128 { src_lo, src_hi, .. } => {
                needed.insert(src_lo.id());
                needed.insert(src_hi.id());
            }
            _ => {}
        }
    }
    for op in spec.ops.iter().rev() {
        let used = match *op {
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
            | Op::WidenToI128 { dst_lo, dst_hi, .. }
            | Op::Div128 { dst_lo, dst_hi, .. }
            | Op::F64ToI128 { dst_lo, dst_hi, .. }
            | Op::Select128 { dst_lo, dst_hi, .. } => {
                needed.contains(&dst_lo.id()) || needed.contains(&dst_hi.id())
            }
            Op::Store { .. } | Op::Store128 { .. } => false,
        };
        if !used {
            continue;
        }
        match *op {
            Op::Select { .. }
            | Op::Select128 { .. }
            | Op::IsNullCheck { .. }
            | Op::Const {
                lit: Literal::Null, ..
            }
            | Op::Binary {
                op: BinaryOp::And | BinaryOp::Or,
                ..
            } => return true,
            Op::LoadColumn { .. }
            | Op::Const { .. }
            | Op::LoadColumn128 { .. }
            | Op::Const128 { .. }
            | Op::Store { .. }
            | Op::Store128 { .. } => {}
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
            Op::Add128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Sub128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Mul128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Div128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Cmp128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                needed.insert(a_lo.id());
                needed.insert(a_hi.id());
                needed.insert(b_lo.id());
                needed.insert(b_hi.id());
            }
            Op::NarrowI128ToInt { src_lo, src_hi, .. } | Op::I128ToF64 { src_lo, src_hi, .. } => {
                needed.insert(src_lo.id());
                needed.insert(src_hi.id());
            }
        }
    }
    false
}

/// Resolve resident input value & validity pointers, unpacking packed `Decimal128`
/// bitmaps on-GPU when needed, folding `Op::IsNullCheck` on null-free columns to
/// constants, and wiring `input_has_validity` for genuinely nullable columns.
pub(crate) fn resolve_fused_resident_inputs(
    spec: &KernelSpec,
    resident: &GpuTable,
    synthetic: &dyn Fn(&str) -> Option<(DataType, CUdeviceptr)>,
    stream: &CudaStream,
) -> BoltResult<Option<ResolvedFusedInputs>> {
    if spec.output_has_validity.iter().any(|&v| v) {
        return Ok(None);
    }
    let n_in = spec.inputs.len();
    let mut input_ptrs: Vec<CUdeviceptr> = Vec::with_capacity(n_in);
    let mut raw_vptrs: Vec<Option<CUdeviceptr>> = Vec::with_capacity(n_in);
    let mut input_encodings = Vec::with_capacity(n_in);
    let mut dict_ptrs: Vec<CUdeviceptr> = Vec::new();
    let mut dict_lens: Vec<Option<usize>> = Vec::with_capacity(n_in);
    let mut host_dicts: Vec<Option<std::sync::Arc<[f64]>>> = Vec::with_capacity(n_in);
    let mut proven_null_free: Vec<bool> = Vec::with_capacity(n_in);
    let mut owned_validity_bufs: Vec<GpuVec<u8>> = Vec::new();
    let mut owned_dict_bufs: Vec<GpuVec<f64>> = Vec::new();

    for io in &spec.inputs {
        let Some(col) = resident.columns.iter().find(|c| c.name == io.name) else {
            match synthetic(&io.name) {
                Some((dtype, ptr)) if dtype == io.dtype => {
                    input_ptrs.push(ptr);
                    raw_vptrs.push(None);
                    input_encodings.push(crate::plan::physical_plan::ColumnEncoding::Raw);
                    dict_lens.push(None);
                    host_dicts.push(None);
                    proven_null_free.push(false);
                    continue;
                }
                _ => return Ok(None),
            }
        };
        if col.dtype != io.dtype {
            return Ok(None);
        }
        let vptr = match &col.data {
            GpuColumnData::I32 { validity, .. }
            | GpuColumnData::I32Narrow { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::I64 { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::F32 { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::F64 { validity, .. }
            | GpuColumnData::F64Dict { validity, .. }
            | GpuColumnData::F64Fixed { validity, .. } => validity.as_ref().map(|v| v.device_ptr()),
            GpuColumnData::Bool(_) => None,
            GpuColumnData::BoolNullable { validity, .. } => Some(validity.device_ptr()),
            GpuColumnData::Decimal128 { valid_mask, .. } => match valid_mask {
                Some(packed) => {
                    let unpacked = crate::exec::groupby_with_pre::unpack_packed_validity_on_gpu(
                        packed,
                        resident.n_rows,
                        stream,
                    )?;
                    let p = unpacked.device_ptr();
                    owned_validity_bufs.push(unpacked);
                    Some(p)
                }
                None => None,
            },
            _ => return Ok(None),
        };
        input_ptrs.push(col.data.device_ptr());
        input_encodings.push(col.data.encoding());
        if let Some(dp) = col.data.dict_ptr() {
            dict_ptrs.push(dp);
        }
        match &col.data {
            GpuColumnData::F64Dict {
                host_dict,
                validity: None,
                ..
            } => {
                dict_lens.push(Some(host_dict.len()));
                host_dicts.push(Some(std::sync::Arc::clone(host_dict)));
            }
            GpuColumnData::F64Dict { host_dict, .. } => {
                dict_lens.push(Some(host_dict.len()));
                host_dicts.push(None);
            }
            _ => {
                dict_lens.push(None);
                host_dicts.push(None);
            }
        }
        proven_null_free.push(vptr.is_none());
        raw_vptrs.push(vptr);
    }

    let mut input_is_nullable: Vec<bool> = raw_vptrs.iter().map(|v| v.is_some()).collect();
    if input_is_nullable.iter().any(|&b| b) && store_ops_have_non_strict_nulls(spec) {
        return Ok(None);
    }

    let mut needed_validity = vec![false; n_in];
    let mut ops = Vec::with_capacity(spec.ops.len());
    for op in &spec.ops {
        match op {
            Op::IsNullCheck {
                dst,
                validity_input,
                want_null,
            } => {
                if proven_null_free.get(*validity_input) == Some(&true) {
                    ops.push(Op::Const {
                        dst: *dst,
                        lit: Literal::Bool(!*want_null),
                    });
                } else if raw_vptrs.get(*validity_input).and_then(|o| *o).is_some() {
                    needed_validity[*validity_input] = true;
                    ops.push(op.clone());
                } else {
                    return Ok(None);
                }
            }
            other => ops.push(other.clone()),
        }
    }

    let mut inputs = spec.inputs.clone();
    if resident.n_rows >= 4_096 && host_dicts.iter().any(Option::is_some) {
        pre_evaluate_f64dict_subtrees(
            &mut ops,
            spec.predicate,
            &mut inputs,
            &mut input_ptrs,
            &mut input_encodings,
            &mut dict_ptrs,
            &mut dict_lens,
            &mut host_dicts,
            &mut input_is_nullable,
            &mut needed_validity,
            &mut raw_vptrs,
            &mut owned_dict_bufs,
            stream,
        )?;
    }

    let mut rewritten = KernelSpec {
        inputs,
        ops,
        input_has_validity: vec![false; input_ptrs.len()],
        output_has_validity: vec![false; spec.outputs.len()],
        ..spec.clone()
    };
    for deps in output_input_dependencies(&rewritten) {
        for c in deps {
            if input_is_nullable.get(c) == Some(&true) {
                needed_validity[c] = true;
            }
        }
    }
    rewritten.input_has_validity = needed_validity.clone();

    let mut validity_ptrs = Vec::new();
    for (i, &need) in needed_validity.iter().enumerate() {
        if need {
            let Some(vp) = raw_vptrs[i] else {
                return Ok(None);
            };
            validity_ptrs.push(vp);
        }
    }

    Ok(Some(ResolvedFusedInputs {
        spec: rewritten,
        input_ptrs,
        validity_ptrs,
        input_encodings,
        dict_ptrs,
        dict_lens,
        host_dicts,
        input_is_nullable,
        _owned_validity_bufs: owned_validity_bufs,
        _owned_dict_bufs: owned_dict_bufs,
    }))
}

#[allow(clippy::too_many_arguments)]
fn pre_evaluate_f64dict_subtrees(
    ops: &mut Vec<Op>,
    predicate: Option<crate::plan::physical_plan::Reg>,
    inputs: &mut Vec<crate::plan::physical_plan::ColumnIO>,
    input_ptrs: &mut Vec<CUdeviceptr>,
    input_encodings: &mut Vec<crate::plan::physical_plan::ColumnEncoding>,
    dict_ptrs: &mut Vec<CUdeviceptr>,
    dict_lens: &mut Vec<Option<usize>>,
    host_dicts: &mut Vec<Option<std::sync::Arc<[f64]>>>,
    input_is_nullable: &mut Vec<bool>,
    needed_validity: &mut Vec<bool>,
    raw_vptrs: &mut Vec<Option<CUdeviceptr>>,
    owned_dict_bufs: &mut Vec<GpuVec<f64>>,
    stream: &CudaStream,
) -> BoltResult<()> {
    use crate::plan::logical_plan::BinaryOp;
    #[derive(Clone)]
    enum Val {
        Const(f64),
        Dict {
            col_idx: usize,
            op_count: usize,
            vals: Vec<f64>,
        },
    }
    let eval_bin = |op: BinaryOp, a: f64, b: f64| -> Option<f64> {
        Some(match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            _ => return None,
        })
    };

    let mut reg_vals: std::collections::HashMap<u32, Val> = std::collections::HashMap::new();
    let mut dict_op_idx: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for (idx, op) in ops.iter().enumerate() {
        match *op {
            Op::Const {
                dst,
                lit: Literal::Float64(v),
            } => {
                reg_vals.insert(dst.id(), Val::Const(v));
            }
            Op::Const {
                dst,
                lit: Literal::Float32(v),
            } => {
                reg_vals.insert(dst.id(), Val::Const(f64::from(v)));
            }
            Op::Cast {
                dst,
                src,
                from: DataType::Int32 | DataType::Int64 | DataType::Float32,
                to: DataType::Float64,
            } => {
                if let Some(Val::Const(v)) = reg_vals.get(&src.id()) {
                    reg_vals.insert(dst.id(), Val::Const(*v));
                }
            }
            Op::LoadColumn {
                dst,
                col_idx,
                dtype: DataType::Float64,
            } => {
                if let Some(Some(hd)) = host_dicts.get(col_idx) {
                    if hd.len() <= 16_384 {
                        reg_vals.insert(
                            dst.id(),
                            Val::Dict {
                                col_idx,
                                op_count: 0,
                                vals: hd.to_vec(),
                            },
                        );
                        dict_op_idx.insert(dst.id(), idx);
                    }
                }
            }
            Op::Binary {
                dst,
                op,
                lhs,
                rhs,
                dtype: DataType::Float64,
                result_dtype: DataType::Float64,
            } => {
                let res = match (reg_vals.get(&lhs.id()), reg_vals.get(&rhs.id())) {
                    (Some(Val::Const(a)), Some(Val::Const(b))) => {
                        eval_bin(op, *a, *b).map(Val::Const)
                    }
                    (
                        Some(Val::Dict {
                            col_idx,
                            op_count,
                            vals,
                        }),
                        Some(Val::Const(b)),
                    ) => eval_bin(op, 1.0, *b).map(|_| Val::Dict {
                        col_idx: *col_idx,
                        op_count: op_count + 1,
                        vals: vals
                            .iter()
                            .map(|&a| eval_bin(op, a, *b).unwrap())
                            .collect(),
                    }),
                    (
                        Some(Val::Const(a)),
                        Some(Val::Dict {
                            col_idx,
                            op_count,
                            vals,
                        }),
                    ) => eval_bin(op, *a, 1.0).map(|_| Val::Dict {
                        col_idx: *col_idx,
                        op_count: op_count + 1,
                        vals: vals
                            .iter()
                            .map(|&b| eval_bin(op, *a, b).unwrap())
                            .collect(),
                    }),
                    (
                        Some(Val::Dict {
                            col_idx: c1,
                            op_count: n1,
                            vals: v1,
                        }),
                        Some(Val::Dict {
                            col_idx: c2,
                            op_count: n2,
                            vals: v2,
                        }),
                    ) if c1 == c2 => eval_bin(op, 1.0, 1.0).map(|_| Val::Dict {
                        col_idx: *c1,
                        op_count: n1 + n2 + 1,
                        vals: v1
                            .iter()
                            .zip(v2.iter())
                            .map(|(&a, &b)| eval_bin(op, a, b).unwrap())
                            .collect(),
                    }),
                    _ => None,
                };
                if let Some(v) = res {
                    reg_vals.insert(dst.id(), v);
                    dict_op_idx.insert(dst.id(), idx);
                }
            }
            _ => {}
        }
    }

    // Find Dict registers with op_count >= 1 that are consumed by Store or any non-Dict op.
    let mut roots: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let mut mark_if_dict = |r: u32| {
        if let Some(Val::Dict { op_count, .. }) = reg_vals.get(&r) {
            if *op_count >= 1 {
                roots.insert(r);
            }
        }
    };
    if let Some(p) = predicate {
        mark_if_dict(p.id());
    }
    for op in ops.iter() {
        match *op {
            Op::Store { src, .. } => mark_if_dict(src.id()),
            Op::Store128 { src_lo, src_hi, .. } => {
                mark_if_dict(src_lo.id());
                mark_if_dict(src_hi.id());
            }
            Op::Cast { dst, src, .. } | Op::Not { dst, src } => {
                if !matches!(reg_vals.get(&dst.id()), Some(Val::Dict { .. })) {
                    mark_if_dict(src.id());
                }
            }
            Op::WidenToI128 { src, .. } | Op::F64ToI128 { src, .. } => {
                mark_if_dict(src.id());
            }
            Op::Binary { dst, lhs, rhs, .. } => {
                if !matches!(reg_vals.get(&dst.id()), Some(Val::Dict { .. })) {
                    mark_if_dict(lhs.id());
                    mark_if_dict(rhs.id());
                }
            }
            Op::Select {
                dst,
                cond,
                then_val,
                else_val,
                ..
            } => {
                if !matches!(reg_vals.get(&dst.id()), Some(Val::Dict { .. })) {
                    mark_if_dict(cond.id());
                    mark_if_dict(then_val.id());
                    mark_if_dict(else_val.id());
                }
            }
            _ => {}
        }
    }
    if roots.is_empty() {
        return Ok(());
    }

    for dst_id in roots {
        let Some(Val::Dict { col_idx, vals, .. }) = reg_vals.get(&dst_id) else {
            continue;
        };
        let Some(&op_i) = dict_op_idx.get(&dst_id) else {
            continue;
        };
        let dst_reg = match ops[op_i] {
            Op::Binary { dst, .. } => dst,
            _ => continue,
        };
        let gpu_dict = GpuVec::<f64>::from_slice_async(vals, stream.raw())?;
        let dp = gpu_dict.device_ptr();
        let new_len = gpu_dict.len();
        owned_dict_bufs.push(gpu_dict);

        let new_col_idx = inputs.len();
        inputs.push(crate::plan::physical_plan::ColumnIO {
            name: format!("__f64dict_eval_{col_idx}_{dst_id}"),
            dtype: DataType::Float64,
        });
        input_ptrs.push(input_ptrs[*col_idx]);
        input_encodings.push(input_encodings[*col_idx]);
        dict_ptrs.push(dp);
        dict_lens.push(Some(new_len));
        host_dicts.push(Some(std::sync::Arc::from(vals.as_slice())));
        input_is_nullable.push(false);
        needed_validity.push(false);
        raw_vptrs.push(None);

        ops[op_i] = Op::LoadColumn {
            dst: dst_reg,
            col_idx: new_col_idx,
            dtype: DataType::Float64,
        };
    }

    // Prune dead ops now that roots load directly from pre-evaluated dicts.
    let mut needed = std::collections::HashSet::<u32>::new();
    if let Some(p) = predicate {
        needed.insert(p.id());
    }
    for op in ops.iter() {
        match *op {
            Op::Store { src, .. } => {
                needed.insert(src.id());
            }
            Op::Store128 { src_lo, src_hi, .. } => {
                needed.insert(src_lo.id());
                needed.insert(src_hi.id());
            }
            _ => {}
        }
    }
    let mut keep = vec![false; ops.len()];
    for (idx, op) in ops.iter().enumerate().rev() {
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
            Op::Add128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Sub128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Mul128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Div128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            }
            | Op::Cmp128 {
                a_lo,
                a_hi,
                b_lo,
                b_hi,
                ..
            } => {
                needed.insert(a_lo.id());
                needed.insert(a_hi.id());
                needed.insert(b_lo.id());
                needed.insert(b_hi.id());
            }
            Op::Select128 {
                cond,
                then_lo,
                then_hi,
                else_lo,
                else_hi,
                ..
            } => {
                needed.insert(cond.id());
                needed.insert(then_lo.id());
                needed.insert(then_hi.id());
                needed.insert(else_lo.id());
                needed.insert(else_hi.id());
            }
            Op::NarrowI128ToInt { src_lo, src_hi, .. } | Op::I128ToF64 { src_lo, src_hi, .. } => {
                needed.insert(src_lo.id());
                needed.insert(src_hi.id());
            }
            _ => {}
        }
    }
    let mut k_iter = keep.into_iter();
    ops.retain(|_| k_iter.next().unwrap_or(false));
    Ok(())
}

#[inline]
pub(crate) fn add_i192(a: (u64, u64, i64), b: (u64, u64, i64)) -> (u64, u64, i64) {
    let (lo, c0) = a.0.overflowing_add(b.0);
    let (mid1, c1a) = a.1.overflowing_add(b.1);
    let (mid, c1b) = mid1.overflowing_add(u64::from(c0));
    let hi = a.2.wrapping_add(b.2).wrapping_add(i64::from(c1a || c1b));
    (lo, mid, hi)
}

#[inline]
pub(crate) fn i192_to_checked_i128((lo, mid, hi): (u64, u64, i64)) -> Option<i128> {
    if hi != ((mid as i64) >> 63) {
        return None;
    }
    Some((((mid as u128) << 64) | (lo as u128)) as i128)
}

/// Resident on-device fast path for bare-column scalar aggregates (`pre: None`,
/// `group_by` empty): synthesises a zero-overhead identity `KernelSpec` over the
/// referenced columns and delegates to [`try_execute_resident`].
pub(crate) fn try_execute_resident_bare(
    plan: &PhysicalPlan,
    resident: &GpuTable,
) -> BoltResult<Option<RecordBatch>> {
    let PhysicalPlan::Aggregate {
        table,
        pre: None,
        aggregate,
    } = plan
    else {
        return Ok(None);
    };
    if !aggregate.group_by.is_empty() {
        return Ok(None);
    }
    let mut used_names: Vec<String> = Vec::new();
    for agg in &aggregate.aggregates {
        match agg {
            AggregateExpr::Count(e) => {
                if let Some(name) = expr_agg::try_bare_column(e) {
                    if !used_names.iter().any(|n| n == name) {
                        used_names.push(name.to_string());
                    }
                } else if !matches!(e, Expr::Literal(l) if !matches!(l, Literal::Null)) {
                    return Ok(None);
                }
            }
            AggregateExpr::Sum(e)
            | AggregateExpr::Min(e)
            | AggregateExpr::Max(e)
            | AggregateExpr::Avg(e) => {
                let Some(name) = expr_agg::try_bare_column(e) else {
                    return Ok(None);
                };
                if !used_names.iter().any(|n| n == name) {
                    used_names.push(name.to_string());
                }
            }
            _ => return Ok(None),
        }
    }

    let mut cols: Vec<ColumnIO> = Vec::with_capacity(used_names.len());
    let mut ops: Vec<Op> = Vec::with_capacity(used_names.len() * 2);
    let mut next_reg: u32 = 0;
    for (idx, name) in used_names.iter().enumerate() {
        let Some(io) = aggregate.inputs.iter().find(|c| &c.name == name) else {
            return Ok(None);
        };
        cols.push(io.clone());
        if matches!(io.dtype, DataType::Decimal128(_, _)) {
            let lo = Reg(next_reg);
            let hi = Reg(next_reg + 1);
            next_reg += 2;
            ops.push(Op::LoadColumn128 {
                dst_lo: lo,
                dst_hi: hi,
                col_idx: idx,
            });
            ops.push(Op::Store128 {
                src_lo: lo,
                src_hi: hi,
                col_idx: idx,
            });
        } else {
            let reg = Reg(next_reg);
            next_reg += 1;
            ops.push(Op::LoadColumn {
                dst: reg,
                col_idx: idx,
                dtype: io.dtype,
            });
            ops.push(Op::Store {
                src: reg,
                col_idx: idx,
                dtype: io.dtype,
            });
        }
    }
    let identity_spec = KernelSpec {
        inputs: cols.clone(),
        outputs: cols,
        ops,
        predicate: None,
        register_count: next_reg,
        input_has_validity: vec![false; used_names.len()],
        output_has_validity: vec![false; used_names.len()],
    };
    let synth = PhysicalPlan::Aggregate {
        table: table.clone(),
        pre: Some(identity_spec),
        aggregate: aggregate.clone(),
    };
    try_execute_resident(&synth, resident, &|_| None)
}

pub fn try_execute_resident(
    plan: &PhysicalPlan,
    resident: &GpuTable,
    synthetic: &dyn Fn(&str) -> Option<(DataType, CUdeviceptr)>,
) -> BoltResult<Option<RecordBatch>> {
    if std::env::var("BOLT_DEVICE_PIPELINE").is_ok_and(|v| v == "0") {
        return Ok(None);
    }
    let (pre, aggregate) = match plan {
        PhysicalPlan::Aggregate { pre, aggregate, .. } => (pre, aggregate),
        _ => return Ok(None),
    };
    let Some(pre_spec) = pre.as_ref() else {
        return Ok(None);
    };
    if !aggregate.group_by.is_empty() {
        return Ok(None);
    }
    if pre_spec.output_has_validity.iter().any(|&v| v) {
        return Ok(None);
    }
    let n_rows = resident.n_rows;
    if n_rows == 0 {
        // Degenerate: let the host path return the typed NULL.
        return Ok(None);
    }
    let Ok(mut n_rows_u32) = u32::try_from(n_rows) else {
        return Ok(None);
    };

    // -- (1) Resolve resident input value & validity pointers on device.
    let stream = CudaStream::null();
    let Some(resolved) = resolve_fused_resident_inputs(pre_spec, resident, synthetic, &stream)?
    else {
        return Ok(None);
    };
    let pre_spec_rewritten = &resolved.spec;
    let out_valid_deps = output_nullable_input_deps(pre_spec_rewritten);

    // -- (2) Pre-resolve every aggregate BEFORE compiling/launching, so a
    //        fallback costs nothing. Supports SUM/MIN/MAX/COUNT/AVG.
    let out_ordinal = |expr: &Expr| -> Option<usize> {
        let name = expr_agg::try_bare_column(expr)?;
        pre_spec_rewritten
            .outputs
            .iter()
            .position(|o| o.name == name)
    };
    if aggregate.output_schema.fields.len() != aggregate.aggregates.len() {
        return Ok(None);
    }
    let mut plans: Vec<FusedScalarAgg> = Vec::with_capacity(aggregate.aggregates.len());
    for (i, agg) in aggregate.aggregates.iter().enumerate() {
        let out_dtype = aggregate.output_schema.fields[i].dtype;
        let fa = match agg {
            AggregateExpr::Sum(e) | AggregateExpr::Min(e) | AggregateExpr::Max(e) => {
                let Some(idx) = out_ordinal(e) else {
                    return Ok(None);
                };
                let in_dtype = pre_spec_rewritten.outputs[idx].dtype;
                let op = ReduceOp::from_agg(agg)?;
                let supported = match (op, in_dtype, out_dtype) {
                    (ReduceOp::Sum, DataType::Int32 | DataType::Int64, DataType::Int64)
                    | (ReduceOp::Sum, DataType::Int32, DataType::Int32)
                    | (
                        ReduceOp::Sum,
                        DataType::Float32 | DataType::Float64,
                        DataType::Float32 | DataType::Float64,
                    ) => true,
                    (ReduceOp::Sum, DataType::Decimal128(_, s1), DataType::Decimal128(_, s2))
                        if s1 == s2 =>
                    {
                        true
                    }
                    (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32, d)
                        if d == in_dtype =>
                    {
                        true
                    }
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Int64 | DataType::Timestamp(_, _),
                        d,
                    ) if d == in_dtype => true,
                    (ReduceOp::Min | ReduceOp::Max, DataType::Float32, DataType::Float32)
                    | (ReduceOp::Min | ReduceOp::Max, DataType::Float64, DataType::Float64) => true,
                    (
                        ReduceOp::Min | ReduceOp::Max,
                        DataType::Decimal128(p1, s1),
                        DataType::Decimal128(p2, s2),
                    ) if p1 == p2 && s1 == s2 => true,
                    _ => false,
                };
                if !supported {
                    return Ok(None);
                }
                FusedScalarAgg::Reduce {
                    out_col: idx,
                    op,
                    in_dtype,
                    out_dtype,
                }
            }
            AggregateExpr::Avg(e) => {
                let Some(idx) = out_ordinal(e) else {
                    return Ok(None);
                };
                let in_dtype = pre_spec_rewritten.outputs[idx].dtype;
                if out_dtype != DataType::Float64
                    || !matches!(
                        in_dtype,
                        DataType::Int32
                            | DataType::Int64
                            | DataType::Float32
                            | DataType::Float64
                            | DataType::Bool
                            | DataType::Decimal128(_, _)
                    )
                {
                    return Ok(None);
                }
                FusedScalarAgg::Avg {
                    out_col: idx,
                    in_dtype,
                }
            }
            AggregateExpr::Count(e) => {
                if matches!(e, Expr::Literal(l) if !matches!(l, Literal::Null)) {
                    FusedScalarAgg::Count
                } else if let Some(idx) = out_ordinal(e) {
                    if out_valid_deps.get(idx).is_some_and(|d| !d.is_empty()) {
                        FusedScalarAgg::CountCol { out_col: idx }
                    } else {
                        FusedScalarAgg::Count
                    }
                } else {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        };
        plans.push(fa);
    }

    let mut fp_meta: Vec<Option<(f64, bool)>> = vec![None; plans.len()];
    let mut fp_rw_opt = None;
    let all_raw_inputs = resolved
        .input_encodings
        .iter()
        .all(|e| *e == crate::plan::physical_plan::ColumnEncoding::Raw);
    if resolved.validity_ptrs.is_empty() && n_rows >= 4_096 && !all_raw_inputs {
        let targets: Vec<Option<(usize, bool)>> = plans
            .iter()
            .map(|p| match *p {
                FusedScalarAgg::Reduce {
                    out_col,
                    op: ReduceOp::Sum,
                    in_dtype: DataType::Float64,
                    out_dtype: DataType::Float64,
                } => Some((out_col, false)),
                FusedScalarAgg::Avg {
                    out_col,
                    in_dtype: DataType::Float64,
                } => Some((out_col, true)),
                _ => None,
            })
            .collect();
        if targets.iter().any(Option::is_some) {
            let (known_int, known_fixed) =
                crate::exec::groupby_with_pre::resident_known_bounds(pre_spec_rewritten, resident);
            if let Some(rw) = crate::exec::groupby_with_pre::try_rewrite_fixed_point_exprs(
                pre_spec_rewritten,
                &targets,
                &known_int,
                &known_fixed,
                &resolved.input_ptrs,
                &resolved.input_encodings,
                &resolved.dict_ptrs,
                &resolved.dict_lens,
                &resolved.host_dicts,
                1,
                &stream,
            )? {
                for (i, r) in rw.replaced.iter().enumerate() {
                    if let Some((new_out_col, scale, is_avg)) = *r {
                        plans[i] = FusedScalarAgg::Reduce {
                            out_col: new_out_col,
                            op: ReduceOp::Sum,
                            in_dtype: DataType::Int64,
                            out_dtype: DataType::Int64,
                        };
                        fp_meta[i] = Some((scale, is_avg));
                    }
                }
                fp_rw_opt = Some(rw);
            }
        }
    }
    let pre_spec_exec = fp_rw_opt
        .as_ref()
        .map_or(pre_spec_rewritten, |rw| &rw.spec);
    let exec_input_ptrs = fp_rw_opt
        .as_ref()
        .map_or(resolved.input_ptrs.as_slice(), |rw| rw.input_ptrs.as_slice());
    let exec_input_encodings = fp_rw_opt
        .as_ref()
        .map_or(resolved.input_encodings.as_slice(), |rw| {
            rw.input_encodings.as_slice()
        });
    let exec_dict_ptrs = fp_rw_opt
        .as_ref()
        .map_or(resolved.dict_ptrs.as_slice(), |rw| rw.dict_ptrs.as_slice());

    // -- (3) Single-pass fused kernel: WHERE + pre-projection + block-reduce.
    const FUSED_SCALAR_ENTRY: &str = "bolt_fused_scalar_agg";
    let module = module_cache::get_or_build_debug_keyed(
        module_path!(),
        FUSED_SCALAR_ENTRY,
        &(
            "fused_scalar_v5",
            pre_spec_exec,
            &plans,
            exec_input_encodings,
        ),
        None,
        || {
            compile_fused_scalar_agg_kernel_encoded(
                pre_spec_exec,
                &plans,
                FUSED_SCALAR_ENTRY,
                exec_input_encodings,
            )
        },
    )?;
    let function = module.function(FUSED_SCALAR_ENTRY)?;

    let grid_x = crate::exec::launch::grid_x_for(n_rows_u32, FUSED_SCALAR_BLOCK_SIZE).min(1024);
    let n_blocks = grid_x as usize;

    #[derive(Clone, Copy)]
    enum PartialSlot {
        None,
        I32(usize),
        I64(usize),
        F32(usize),
        F64(usize),
        Pair128(usize),
        Sum192(usize),
    }

    let mut u64_cursor = n_blocks; // [0..n_blocks] holds per-block survivor counts
    let mut partial_slots: Vec<PartialSlot> = Vec::with_capacity(plans.len());
    for fa in &plans {
        let slot = match *fa {
            FusedScalarAgg::Count | FusedScalarAgg::CountCol { .. } => PartialSlot::None,
            FusedScalarAgg::Avg { .. } => {
                let off = u64_cursor;
                u64_cursor += n_blocks;
                PartialSlot::F64(off)
            }
            FusedScalarAgg::Reduce {
                op,
                in_dtype,
                out_dtype,
                ..
            } => match (op, in_dtype, out_dtype) {
                (
                    ReduceOp::Sum,
                    DataType::Int32 | DataType::Int64,
                    DataType::Int32 | DataType::Int64,
                )
                | (
                    ReduceOp::Min | ReduceOp::Max,
                    DataType::Decimal128(_, _),
                    DataType::Decimal128(_, _),
                ) => {
                    let off = u64_cursor;
                    u64_cursor += n_blocks * 2;
                    PartialSlot::Pair128(off)
                }
                (ReduceOp::Sum, DataType::Decimal128(_, _), DataType::Decimal128(_, _)) => {
                    let off = u64_cursor;
                    u64_cursor += n_blocks * 3;
                    PartialSlot::Sum192(off)
                }
                (
                    ReduceOp::Sum,
                    DataType::Float32 | DataType::Float64,
                    DataType::Float32 | DataType::Float64,
                )
                | (ReduceOp::Min | ReduceOp::Max, DataType::Float64, _) => {
                    let off = u64_cursor;
                    u64_cursor += n_blocks;
                    PartialSlot::F64(off)
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int32 | DataType::Date32, _) => {
                    let off = u64_cursor;
                    u64_cursor += n_blocks.div_ceil(2);
                    PartialSlot::I32(off)
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Int64 | DataType::Timestamp(_, _), _) => {
                    let off = u64_cursor;
                    u64_cursor += n_blocks;
                    PartialSlot::I64(off)
                }
                (ReduceOp::Min | ReduceOp::Max, DataType::Float32, _) => {
                    let off = u64_cursor;
                    u64_cursor += n_blocks.div_ceil(2);
                    PartialSlot::F32(off)
                }
                _ => return Ok(None),
            },
        };
        partial_slots.push(slot);
    }

    let mut val_cnt_slots: Vec<Option<usize>> = Vec::with_capacity(plans.len());
    for fa in &plans {
        let needs_vc = match *fa {
            FusedScalarAgg::Count => false,
            FusedScalarAgg::CountCol { .. } => true,
            FusedScalarAgg::Reduce { out_col, .. } | FusedScalarAgg::Avg { out_col, .. } => {
                out_valid_deps
                    .get(out_col)
                    .is_some_and(|deps| !deps.is_empty())
            }
        };
        if needs_vc {
            let off = u64_cursor;
            u64_cursor += n_blocks;
            val_cnt_slots.push(Some(off));
        } else {
            val_cnt_slots.push(None);
        }
    }

    let scratch = GpuVec::<u64>::uninit(u64_cursor)?;
    let base_ptr = scratch.device_ptr();

    let mut device_ptrs: Vec<CUdeviceptr> = Vec::with_capacity(
        exec_input_ptrs.len()
            + resolved.validity_ptrs.len()
            + exec_dict_ptrs.len()
            + 1
            + plans.len() * 2,
    );
    device_ptrs.extend_from_slice(exec_input_ptrs);
    device_ptrs.extend_from_slice(&resolved.validity_ptrs);
    device_ptrs.extend_from_slice(exec_dict_ptrs);
    device_ptrs.push(base_ptr);
    for slot in &partial_slots {
        let off = match *slot {
            PartialSlot::None => continue,
            PartialSlot::I32(o)
            | PartialSlot::I64(o)
            | PartialSlot::F32(o)
            | PartialSlot::F64(o)
            | PartialSlot::Pair128(o)
            | PartialSlot::Sum192(o) => o,
        };
        device_ptrs.push(base_ptr + (off * 8) as u64);
    }
    for vc_slot in &val_cnt_slots {
        if let Some(off) = *vc_slot {
            device_ptrs.push(base_ptr + (off * 8) as u64);
        }
    }
    let mut kernel_params: Vec<*mut c_void> = Vec::with_capacity(device_ptrs.len() + 1);
    for p in device_ptrs.iter_mut() {
        kernel_params.push(p as *mut CUdeviceptr as *mut c_void);
    }
    kernel_params.push(&mut n_rows_u32 as *mut u32 as *mut c_void);

    // SAFETY: `function` is borrowed from a live module; every param slot
    // points into `device_ptrs` or `n_rows_u32`, all outliving the launch + sync.
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            function.raw(),
            grid_x,
            1,
            1,
            FUSED_SCALAR_BLOCK_SIZE,
            1,
            1,
            0,
            stream.raw(),
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }
    scratch.mark_stream_use(stream.raw());
    let pinned = scratch.to_pinned_async(stream.raw())?;
    stream.synchronize()?;
    drop(kernel_params);
    drop(device_ptrs);
    drop(scratch);
    drop(resolved);

    let raw_all = pinned.as_slice();
    let survivors: u64 = raw_all[..n_blocks].iter().copied().sum();

    // -- (4) Finish tiny cross-block reduction (<= 1024 elements) from single pinned buffer.
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(plans.len());
    for (i, fa) in plans.iter().enumerate() {
        let out_field = &aggregate.output_schema.fields[i];
        let out_dtype = out_field.dtype;
        let eff_cnt: u64 = match val_cnt_slots[i] {
            Some(off) => raw_all[off..off + n_blocks].iter().copied().sum(),
            None => survivors,
        };
        let array = match *fa {
            FusedScalarAgg::Count | FusedScalarAgg::CountCol { .. } => {
                scalar_to_array(Scalar::I64(eff_cnt as i64), out_dtype)?
            }
            _ if out_field.nullable && eff_cnt == 0 => null_scalar_array(out_dtype)?,
            FusedScalarAgg::Avg { in_dtype, .. } => {
                let PartialSlot::F64(off) = partial_slots[i] else {
                    unreachable!();
                };
                let f64_slice: &[f64] = bytemuck::cast_slice(&raw_all[off..off + n_blocks]);
                let mut sum = neumaier_sum_f64(f64_slice.iter().copied());
                if let DataType::Decimal128(_, s) = in_dtype {
                    sum /= 10f64.powi(s as i32);
                }
                let val = if eff_cnt == 0 {
                    0.0
                } else {
                    sum / (eff_cnt as f64)
                };
                scalar_to_array(Scalar::F64(val), out_dtype)?
            }
            FusedScalarAgg::Reduce { op, .. } => {
                let scalar = match partial_slots[i] {
                    PartialSlot::I32(off) => {
                        let s32: &[i32] =
                            &bytemuck::cast_slice(&raw_all[off..off + n_blocks.div_ceil(2)])
                                [..n_blocks];
                        let val = match op {
                            ReduceOp::Min => s32.iter().copied().fold(i32::MAX, i32::min),
                            ReduceOp::Max => s32.iter().copied().fold(i32::MIN, i32::max),
                            _ => unreachable!(),
                        };
                        Scalar::I32(val)
                    }
                    PartialSlot::I64(off) => {
                        let s64: &[i64] = bytemuck::cast_slice(&raw_all[off..off + n_blocks]);
                        let val = match op {
                            ReduceOp::Min => s64.iter().copied().fold(i64::MAX, i64::min),
                            ReduceOp::Max => s64.iter().copied().fold(i64::MIN, i64::max),
                            _ => unreachable!(),
                        };
                        Scalar::I64(val)
                    }
                    PartialSlot::F32(off) => {
                        let sf32: &[f32] =
                            &bytemuck::cast_slice(&raw_all[off..off + n_blocks.div_ceil(2)])
                                [..n_blocks];
                        let val = match op {
                            ReduceOp::Min => sf32.iter().copied().fold(f32::INFINITY, f32::min),
                            ReduceOp::Max => sf32.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                            _ => unreachable!(),
                        };
                        Scalar::F32(val)
                    }
                    PartialSlot::F64(off) => {
                        let sf64: &[f64] = bytemuck::cast_slice(&raw_all[off..off + n_blocks]);
                        match op {
                            ReduceOp::Sum => {
                                let sum = neumaier_sum_f64(sf64.iter().copied());
                                if out_dtype == DataType::Float32 {
                                    Scalar::F32(sum as f32)
                                } else {
                                    Scalar::F64(sum)
                                }
                            }
                            ReduceOp::Min => {
                                Scalar::F64(sf64.iter().copied().fold(f64::INFINITY, f64::min))
                            }
                            ReduceOp::Max => {
                                Scalar::F64(sf64.iter().copied().fold(f64::NEG_INFINITY, f64::max))
                            }
                            ReduceOp::Count => unreachable!(),
                        }
                    }
                    PartialSlot::Pair128(off) => {
                        let raw = &raw_all[off..off + n_blocks * 2];
                        let unpack = |chunk: &[u64]| -> i128 {
                            (((chunk[1] as u128) << 64) | (chunk[0] as u128)) as i128
                        };
                        match (op, out_dtype) {
                            (ReduceOp::Sum, DataType::Float64) if fp_meta[i].is_some() => {
                                let (scale, is_avg) = fp_meta[i].unwrap();
                                let sum128 = raw.chunks_exact(2).map(unpack).sum::<i128>();
                                let mut val = (sum128 as f64) / scale;
                                if is_avg && eff_cnt > 0 {
                                    val /= eff_cnt as f64;
                                }
                                Scalar::F64(val)
                            }
                            (ReduceOp::Sum, DataType::Int64) => {
                                let sum128 = raw.chunks_exact(2).map(unpack).sum::<i128>();
                                let v = i64::try_from(sum128).map_err(|_| {
                                    BoltError::Type(
                                        "SUM(integer) overflow: accumulator exceeds i64 range"
                                            .to_string(),
                                    )
                                })?;
                                Scalar::I64(v)
                            }
                            (ReduceOp::Sum, DataType::Int32) => {
                                let sum128 = raw.chunks_exact(2).map(unpack).sum::<i128>();
                                let v = i32::try_from(sum128).map_err(|_| {
                                    BoltError::Type(
                                        "SUM(integer) overflow: accumulator exceeds i32 range"
                                            .to_string(),
                                    )
                                })?;
                                Scalar::I32(v)
                            }
                            (ReduceOp::Min, DataType::Decimal128(_, _)) => {
                                let v = raw.chunks_exact(2).map(unpack).fold(i128::MAX, i128::min);
                                Scalar::Decimal128(v)
                            }
                            (ReduceOp::Max, DataType::Decimal128(_, _)) => {
                                let v = raw.chunks_exact(2).map(unpack).fold(i128::MIN, i128::max);
                                Scalar::Decimal128(v)
                            }
                            _ => unreachable!(),
                        }
                    }
                    PartialSlot::Sum192(off) => {
                        let raw = &raw_all[off..off + n_blocks * 3];
                        let mut total = (0u64, 0u64, 0i64);
                        for chunk in raw.chunks_exact(3) {
                            total = add_i192(total, (chunk[0], chunk[1], chunk[2] as i64));
                        }
                        let v = i192_to_checked_i128(total).ok_or_else(|| {
                            BoltError::Type(
                                "SUM(Decimal128) precision overflow: accumulator exceeds i128 range"
                                    .to_string(),
                            )
                        })?;
                        Scalar::Decimal128(v)
                    }
                    PartialSlot::None => unreachable!(),
                };
                scalar_to_array(scalar, out_dtype)?
            }
        };
        arrays.push(array);
    }
    let arrow_schema =
        crate::exec::schema_convert::plan_schema_to_arrow_schema(&aggregate.output_schema)?;
    let batch = RecordBatch::try_new(arrow_schema, arrays).map_err(|e| {
        BoltError::Other(format!(
            "failed to build resident on-device aggregate RecordBatch: {e}"
        ))
    })?;
    Ok(Some(batch))
}

/// Materialised, host-side, post-filter output of the pre kernel: one host
/// vector per `pre.outputs`, parallel to `pre.outputs` by index.
struct CompactedPreOutputs {
    /// One host-side compacted column per `pre.outputs[i]`.
    cols: Vec<HostCol>,
}

impl CompactedPreOutputs {
    /// Post-filter row count. Identical across all columns; we use the first
    /// for the canonical value (the COUNT path leans on this).
    fn n_rows(&self) -> usize {
        self.cols.first().map(|c| c.len()).unwrap_or(0)
    }
}

/// Step 1+2: upload pre-kernel inputs, launch the projection (and optional
/// predicate) kernels, download the outputs, host-compact via the mask if any.
///
/// **NULL handling (Option B)**: per input column with `null_count() > 0`,
/// `PreCol::upload` materialises a parallel `valid_mask` (`u8`-per-row)
/// alongside the value buffer. If any input carries validity we re-issue
/// the pre kernel with `KernelSpec::input_has_validity` /
/// `output_has_validity` flags set so the JIT emits the
/// AND-then-store-validity sequence (see `jit/ptx_gen.rs::compile`). The
/// per-output validity buffer is then downloaded alongside each value
/// buffer in `to_host_col`. When no input has NULLs, every flag stays
/// `false` and the historical PTX shape + param list are emitted
/// bit-for-bit.
fn run_pre_stage(
    spec: &KernelSpec,
    table_batch: &RecordBatch,
    n_rows: usize,
) -> BoltResult<CompactedPreOutputs> {
    // -- Upload inputs.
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
        input_cols.push(PreCol::upload(arr.as_ref(), io.dtype)?);
    }

    // -- (Option B) Detect which inputs carry validity. If any do, every
    //    output must also carry validity so the kernel has a target buffer
    //    for the per-row combined AND.
    // An input the kernel reads validity of (`IS NULL`) gets a mask even
    // when it has no NULLs, so the kernel's validity parameters line up.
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

    // -- Allocate zero-initialised output buffers (with validity if any
    //    input carries NULLs).
    let mut output_cols: Vec<PreCol> = Vec::with_capacity(spec.outputs.len());
    for io in &spec.outputs {
        output_cols.push(PreCol::alloc_zeros(io.dtype, n_rows, any_input_validity)?);
    }

    // -- JIT-compile the projection PTX with validity flags threaded
    //    through `KernelSpec`. The default (no-validity) path produces the
    //    historical PTX byte-for-byte; the flagged path appends `*u8`
    //    validity params and emits the AND-store sequence.
    let pre_spec_for_ptx = KernelSpec {
        input_has_validity: input_has_validity.clone(),
        output_has_validity: output_has_validity.clone(),
        ..spec.clone()
    };
    // Route through the consolidated `exec::module_cache`. The pre-kernel's
    // PTX is a function of the (validity-aware) `KernelSpec` plus the
    // PRE_KERNEL_ENTRY name, so the spec id Debug-hashes both.
    let module = module_cache::get_or_build_module(
        module_path!(),
        format!("pre_kernel:{}:{:?}", PRE_KERNEL_ENTRY, pre_spec_for_ptx),
        None,
        || compile_ptx(&pre_spec_for_ptx, PRE_KERNEL_ENTRY),
    )?;
    let function = module.function(PRE_KERNEL_ENTRY)?;

    // -- Assemble kernel parameters: inputs..., outputs...,
    //    [input_validity..., output_validity...,] n_rows u32. Order matches
    //    `ptx_gen::compile`'s param walk.
    let mut device_ptrs: Vec<CUdeviceptr> = Vec::with_capacity(
        input_cols.len() + output_cols.len() + input_cols.len() + output_cols.len(),
    );
    for c in &input_cols {
        device_ptrs.push(c.device_ptr());
    }
    for c in &output_cols {
        device_ptrs.push(c.device_ptr());
    }
    // Validity pointers in the same order as the `_has_validity` flags.
    for (i, has) in input_has_validity.iter().enumerate() {
        if *has {
            let vp = input_cols[i].validity_device_ptr().ok_or_else(|| {
                BoltError::Other(
                    "internal: input flagged with validity has no valid_mask device pointer".into(),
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

    // -- Launch one thread per row.
    let stream = CudaStream::null();
    if n_rows > 0 {
        let grid_x = crate::exec::launch::grid_x_for(n_rows_u32, PRE_BLOCK_SIZE);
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

    // -- Optional predicate kernel: builds a u8 keep-mask we download.
    let host_mask: Option<Vec<bool>> = if spec.predicate.is_some() {
        // Same validity flags as the projection kernel: an `IS NULL`
        // predicate reads the flagged inputs' masks (after the mask output).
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

    // Inputs no longer needed past this point.
    drop(input_cols);

    // -- Download each pre output, then host-compact via the mask if any.
    let mut cols: Vec<HostCol> = Vec::with_capacity(output_cols.len());
    for col in output_cols {
        let host = col.to_host_col(n_rows)?;
        let compact = match &host_mask {
            Some(mask) => host.compact(mask)?,
            None => host,
        };
        cols.push(compact);
    }

    Ok(CompactedPreOutputs { cols })
}

/// Build one Arrow scalar array per `AggregateExpr`, in `aggregate.aggregates`
/// order, against the post-filter host columns produced by the pre kernel.
fn build_scalar_aggregates(
    aggregate: &AggregateSpec,
    pre_spec: &KernelSpec,
    compacted: &CompactedPreOutputs,
) -> BoltResult<Vec<ArrayRef>> {
    if aggregate.output_schema.fields.len() != aggregate.aggregates.len() {
        return Err(BoltError::Other(format!(
            "internal: aggregate output schema has {} fields but plan has {} aggregates",
            aggregate.output_schema.fields.len(),
            aggregate.aggregates.len()
        )));
    }

    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(aggregate.aggregates.len());
    for (i, agg) in aggregate.aggregates.iter().enumerate() {
        let out_field = &aggregate.output_schema.fields[i];
        let array = build_one_aggregate(agg, out_field, pre_spec, compacted)?;
        arrays.push(array);
    }
    Ok(arrays)
}

/// Compute a single aggregate and return its single-row Arrow array.
fn build_one_aggregate(
    agg: &AggregateExpr,
    out_field: &Field,
    pre_spec: &KernelSpec,
    compacted: &CompactedPreOutputs,
) -> BoltResult<ArrayRef> {
    match agg {
        AggregateExpr::Sum(expr) | AggregateExpr::Min(expr) | AggregateExpr::Max(expr) => {
            let op = ReduceOp::from_agg(agg)?;
            let resolved = resolve_agg_input_col(expr, pre_spec, compacted, out_field.dtype)?;
            // SQL: SUM/MIN/MAX over zero non-NULL (post-filter) values is
            // NULL, not the reduction identity. Same rule as the plain
            // scalar path in `aggregate::build_one_aggregate`.
            if out_field.nullable && resolved.non_null_count() == 0 {
                return null_scalar_array(out_field.dtype);
            }
            let scalar = reduce_host_col(op, resolved.as_ref())?;
            scalar_to_array(scalar, out_field.dtype)
        }
        AggregateExpr::Count(expr) => {
            // SQL COUNT(col) counts non-NULL rows; COUNT(*) (planner-emitted
            // as `Count(Literal(1))`) counts every surviving row. The
            // distinction falls out naturally: `resolve_agg_input_col`
            // returns a column whose `non_null_count` already excludes
            // NULLs from expression evaluation, and a literal can never
            // produce NULLs so it matches the full row count.
            //
            // We materialise at Int64 since that's the COUNT result dtype.
            let resolved = resolve_agg_input_col(expr, pre_spec, compacted, DataType::Int64)?;
            let count = resolved.non_null_count() as i64;
            scalar_to_array(Scalar::I64(count), out_field.dtype)
        }
        AggregateExpr::StddevPop(expr) | AggregateExpr::StddevSamp(expr) => {
            // STDDEV with a pre-aggregation (Project/Filter) stage.
            // cut: the pre-aggregated scalar path is still in scope (a
            // SELECT/WHERE feeding STDDEV doesn't involve GROUP BY), so
            // we resolve the value column through the same expression
            // evaluator AVG uses, then fold it with the host Welford
            // state. `resolve_agg_input_col` materialises a NULL-aware
            // HostCol; we then route through `strip_nulls_borrowed` (the
            // same NULL handling AVG uses) so the Welford fold only sees
            // valid values.
            //
            // `expected_dtype` is Float64 because Welford accumulates
            // in f64 — but the helper still validates the cast for
            // narrower dtypes, so we don't lose the type-error surface.
            let resolved =
                resolve_agg_input_col(expr.as_ref(), pre_spec, compacted, DataType::Float64)?;
            let host_col = resolved.as_ref();
            let stripped = strip_nulls_borrowed(host_col);
            let mut state = crate::exec::welford::WelfordState::empty();
            match &stripped.values {
                HostColValues::I32(v) => state.push_slice_i32(v),
                HostColValues::I64(v) => state.push_slice_i64(v),
                HostColValues::F32(v) => state.push_slice_f32(v),
                HostColValues::F64(v) => state.push_slice_f64(v),
            }
            let kind = match agg {
                AggregateExpr::StddevPop(_) => crate::exec::welford::StddevKind::Pop,
                AggregateExpr::StddevSamp(_) => crate::exec::welford::StddevKind::Samp,
                _ => unreachable!("matched in outer arm"),
            };
            stddev_to_array(crate::exec::welford::finalize(&state, kind), agg, out_field)
        }
        AggregateExpr::Avg(expr) => {
            // AVG via the **fused** kernel: one launch produces both the
            // numerator (sum, f64) and the denominator (count, u32) as
            // per-block partials. Replaces the previous "run SUM kernel,
            // then divide by the host-side `non_null_count`" shape — the
            // two-launch / two-PTX-compile decomposition is gone.
            //
            // NULL handling: `resolve_agg_input_col` already filters NULL
            // rows out of the slow-path column and the fast-path column
            // can't carry NULLs. We then strip any residual validity in
            // `fused_avg_host_col` before uploading so the GPU never sees
            // garbage at NULL positions.
            //
            // F4: SQL returns NULL for AVG over zero matching rows. When the
            // output field is nullable we surface that NULL; otherwise we keep
            // 0.0 (a null in a non-nullable column would be rejected by
            // RecordBatch::try_new). Mirrors the scalar path in `aggregate.rs`.
            let resolved = resolve_agg_input_col(expr, pre_spec, compacted, DataType::Float64)?;
            let (sum_f64, count_u64) = fused_avg_host_col(resolved.as_ref())?;
            Ok(crate::exec::aggregate::avg_result_array(
                sum_f64,
                count_u64,
                out_field.nullable,
            ))
        }
        AggregateExpr::VarPop(expr) | AggregateExpr::VarSamp(expr) => {
            // host-side Welford reduction over the slow-path
            // pre-aggregation column, materialised at Float64. Matches
            // the scalar-aggregate path in `aggregate.rs` so the two
            // entry points produce identical results for a given input.
            let resolved =
                resolve_agg_input_col(expr.as_ref(), pre_spec, compacted, DataType::Float64)?;
            let xs = host_col_as_f64(resolved.as_ref())?;
            let is_pop = matches!(agg, AggregateExpr::VarPop(_));
            let result: Option<f64> = if is_pop {
                crate::exec::welford::var_pop_f64(&xs)
            } else {
                crate::exec::welford::var_samp_f64(&xs)
            };
            // F4: VAR_POP/VAR_SAMP over zero matching rows (and VAR_SAMP over a
            // single row) is SQL NULL. Gate that NULL on the output field's
            // nullability exactly like the AVG sibling above: when the field is
            // nullable surface the `None`, otherwise fall back to 0.0 (a null in
            // a non-nullable column would be rejected by RecordBatch::try_new).
            let cell: Option<f64> = if out_field.nullable {
                result
            } else {
                Some(result.unwrap_or(0.0))
            };
            Ok(Arc::new(Float64Array::from(vec![cell])) as ArrayRef)
        }
    }
}

/// Materialise a (NULL-stripped) host column as `Vec<f64>` for the
/// Welford pass. The slow path of `resolve_agg_input_col` already
/// validity-filters NULLs out of `Owned`; the fast path uses borrowed
/// pre-stage outputs that carry no NULLs. This helper widens whichever
/// dtype landed in `HostCol` to `f64` for the variance accumulator.
fn host_col_as_f64(col: &HostCol) -> BoltResult<Vec<f64>> {
    // If the borrowed fast-path column happens to carry residual validity
    // (it shouldn't — the upload path rejects validity-bearing pre cols
    // outright), strip it here so a stray garbage value at a NULL slot
    // doesn't poison the Welford state.
    let valid_at = |i: usize| -> bool {
        match &col.validity {
            Some(v) => v[i] != 0,
            None => true,
        }
    };
    let n = col.len();
    let mut out: Vec<f64> = Vec::with_capacity(n);
    match &col.values {
        HostColValues::I32(v) => {
            for (i, x) in v.iter().enumerate() {
                if valid_at(i) {
                    out.push(*x as f64);
                }
            }
        }
        HostColValues::I64(v) => {
            for (i, x) in v.iter().enumerate() {
                if valid_at(i) {
                    out.push(*x as f64);
                }
            }
        }
        HostColValues::F32(v) => {
            for (i, x) in v.iter().enumerate() {
                if valid_at(i) {
                    out.push(*x as f64);
                }
            }
        }
        HostColValues::F64(v) => {
            for (i, x) in v.iter().enumerate() {
                if valid_at(i) {
                    out.push(*x);
                }
            }
        }
    }
    Ok(out)
}

/// Resolve an aggregate input expression to a host column ready for reduction.
///
/// Fast path: when `expr` (after stripping aliases) is a bare column ref whose
/// name matches one of `pre.outputs`, return a borrowed view of that compacted
/// column — no extra allocation.
///
/// Slow path: when `expr` is anything else (e.g. `Sum(price * tax)` where the
/// planner didn't pre-materialise the product), build a [`expr_agg::ColumnEnv`]
/// over the already-compacted pre outputs and use [`expr_agg::eval_expr`] to
/// materialise the value column. NULL rows produced by the host-side
/// evaluator are filtered out of the returned column so the GPU reduction
/// sees only valid values; the count of surviving rows is reported via
/// [`ResolvedHostCol::non_null_count`] (used by AVG and COUNT(col)). The
/// result is owned. `expected_dtype` is the caller-chosen materialisation
/// dtype: SUM/MIN/MAX use `out_field.dtype`, AVG uses `Float64` (the
/// reduction accumulator), and COUNT uses `Int64` (only the non-NULL count
/// is consumed, not the values).
fn resolve_agg_input_col<'a>(
    expr: &Expr,
    pre_spec: &KernelSpec,
    compacted: &'a CompactedPreOutputs,
    expected_dtype: DataType,
) -> BoltResult<ResolvedHostCol<'a>> {
    if let Some(name) = expr_agg::try_bare_column(expr) {
        let idx = pre_spec
            .outputs
            .iter()
            .position(|o| o.name == name)
            .ok_or_else(|| {
                BoltError::Plan(format!(
                    "aggregate input '{}' not found among pre kernel outputs",
                    name
                ))
            })?;
        if idx >= compacted.cols.len() {
            return Err(BoltError::Other(format!(
                "internal: pre output ordinal {} out of range (have {} compacted cols)",
                idx,
                compacted.cols.len()
            )));
        }
        let col = &compacted.cols[idx];
        // Fast path: the pre output column itself. Its NULLs (an input's,
        // propagated by the kernel) are in its validity bitmap.
        let n = match &col.validity {
            Some(v) => v.iter().filter(|b| **b != 0).count(),
            None => col.len(),
        };
        return Ok(ResolvedHostCol::Borrowed { col, non_null: n });
    }

    // Slow path: materialise via the host-side evaluator over the compacted
    // pre outputs. Each compacted column is wrapped lazily (lifting to
    // `Option`, which never carries a None on this path) so the evaluator can
    // run unchanged. The evaluator itself can introduce NULLs (e.g. integer
    // division by zero, or any operand of a binary op being NULL), which we
    // then filter out below so the reduction sees only valid rows.
    let n_rows = compacted.n_rows();
    let wrapped: Vec<(String, expr_agg::HostColumn)> = pre_spec
        .outputs
        .iter()
        .enumerate()
        .map(|(j, io)| (io.name.clone(), to_expr_host(&compacted.cols[j])))
        .collect();
    let env: expr_agg::ColumnEnv<'_> = wrapped.iter().map(|(n, c)| (n.clone(), c)).collect();
    let materialised = expr_agg::eval_expr(expr, &env, expected_dtype, n_rows)?;
    let filtered = from_expr_host(materialised)?;
    // PV (Option B): `filtered.validity` carries per-row NULL info as a
    // `Vec<u8>` (`1` = valid, `0` = NULL). The fast path's `non_null` is
    // the full column length; the slow path's `non_null` is the popcount
    // of validity, falling back to the full length when validity is `None`.
    let non_null = match &filtered.validity {
        Some(v) => v.iter().filter(|b| **b != 0).count(),
        None => filtered.len(),
    };
    Ok(ResolvedHostCol::Owned {
        col: filtered,
        non_null,
    })
}

/// Borrowed or owned host column. Lets the fast path return `&HostCol` from
/// the compacted store while the slow path returns a freshly-materialised
/// value from `expr_agg`, with a single `as_ref()` method to feed either into
/// `reduce_host_col`.
///
/// `non_null` is the number of rows that were not SQL NULL in the source
/// column (after pre-filtering and expression evaluation). SQL aggregate
/// semantics — `SUM`, `MIN`, `MAX`, `AVG`, `COUNT(col)` — all ignore NULL
/// rows, so the executor exposes this count to callers that need it for
/// the AVG denominator and the COUNT result.
enum ResolvedHostCol<'a> {
    /// Borrowed view of a pre-stage output (no NULLs possible here).
    Borrowed { col: &'a HostCol, non_null: usize },
    /// Freshly materialised + NULL-filtered slow-path column.
    Owned { col: HostCol, non_null: usize },
}

impl<'a> ResolvedHostCol<'a> {
    fn as_ref(&self) -> &HostCol {
        match self {
            ResolvedHostCol::Borrowed { col, .. } => col,
            ResolvedHostCol::Owned { col, .. } => col,
        }
    }

    /// Number of non-NULL rows in the original (pre-filter) input. Used by
    /// AVG (denominator) and COUNT(col) (result). For the fast path this
    /// equals the column length; for the slow path it equals the length
    /// of the filtered column (since NULL rows have been dropped).
    fn non_null_count(&self) -> usize {
        match self {
            ResolvedHostCol::Borrowed { non_null, .. } => *non_null,
            ResolvedHostCol::Owned { non_null, .. } => *non_null,
        }
    }
}

/// Lift a local primitive [`HostCol`] into the `Option`-carrying
/// [`expr_agg::HostColumn`] shape consumed by the host-side evaluator.
///
/// **NULL handling (Option B)**: when the source `HostCol` carries a
/// validity bitmap, NULL rows surface as `None` so the evaluator's 3VL
/// machinery (see `expr_agg`) propagates them correctly. When validity
/// is `None` every cell is `Some(_)` (the pre-Option-B behaviour).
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
        HostColValues::I32(v) => expr_agg::HostColumn::I32(lift(v, valid_at)),
        HostColValues::I64(v) => expr_agg::HostColumn::I64(lift(v, valid_at)),
        HostColValues::F32(v) => expr_agg::HostColumn::F32(lift(v, valid_at)),
        HostColValues::F64(v) => expr_agg::HostColumn::F64(lift(v, valid_at)),
    }
}

/// Convert a materialised [`expr_agg::HostColumn`] back into the local
/// primitive [`HostCol`] shape consumed by the reduction path. NULLs are
/// **preserved** as a `validity` bitmap (Option B) rather than silently
/// collapsing to the dtype's zero — the downstream reducer
/// (`reduce_host_col`) strips the NULL rows before launching the GPU
/// kernel. This is the correctness contract that previously required
/// `PreCol::upload` to reject NULL-bearing arrays outright (Option A);
/// Stage B propagation makes the rejection unnecessary as long as the
/// validity rides all the way through.
///
/// Bool / Utf8 materialisations are rejected — the reduction kernels
/// only accept primitive numeric inputs.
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
        expr_agg::HostColumn::Bool(_) | expr_agg::HostColumn::Utf8(_) => Err(BoltError::Type(
            "agg_with_pre: Bool/Utf8 aggregate inputs not supported by the \
                 primitive reduction path"
                .into(),
        )),
    }
}

/// Run a GPU reduction over `col` and return the scalar result.
///
/// **NULL handling (Option B)**: if `col` carries a validity bitmap, the
/// NULL rows are stripped on the host before the values are uploaded —
/// the reduction kernels (`agg_kernels::compile_reduction_kernel`) do
/// not consume validity, so this is the surgical layer that bridges
/// Stage B (NULLs survive the pre-stage) and Stage C (validity flows
/// into the reduction itself). Stripping at the host costs a single
/// pass and a temporary `Vec`; for typical batch sizes that's negligible
/// next to the GPU launch overhead.
fn reduce_host_col(op: ReduceOp, col: &HostCol) -> BoltResult<Scalar> {
    // Materialise a NULL-free view. The `strip_nulls` no-op when validity
    // is None, so the all-valid fast path pays zero cost.
    let stripped = strip_nulls_borrowed(col);
    match &stripped.values {
        // SUM(Int32) accumulates in i64 partials: widen before the upload so
        // the partial buffer has the accumulator's width.
        HostColValues::I32(v) if op == ReduceOp::Sum => {
            let wide: Vec<i64> = v.iter().map(|&x| i64::from(x)).collect();
            reduce_host_slice::<i64>(op, DataType::Int64, &wide)
        }
        HostColValues::I32(v) => reduce_host_slice::<i32>(op, DataType::Int32, v),
        HostColValues::I64(v) => reduce_host_slice::<i64>(op, DataType::Int64, v),
        // W8-B-007: SUM(Float32) accumulates in f64 (exact widening on the
        // host, one rounding to the Float32 output in `scalar_to_array`).
        HostColValues::F32(v) if op == ReduceOp::Sum => {
            let wide: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
            reduce_host_slice::<f64>(op, DataType::Float64, &wide)
        }
        HostColValues::F32(v) => reduce_host_slice::<f32>(op, DataType::Float32, v),
        HostColValues::F64(v) => reduce_host_slice::<f64>(op, DataType::Float64, v),
    }
}

/// Run the **fused** AVG reduction over `col` and return `(sum_f64,
/// count_u64)`. NULL rows are stripped on the host before upload (the kernel
/// expects a contiguous value buffer). Replaces the "run SUM kernel, then
/// divide by host-known count" decomposition in the AVG branch.
///
/// The kernel does its own per-block count, which matches the post-strip row
/// count: every in-range thread contributes 1 to the count.
fn fused_avg_host_col(col: &HostCol) -> BoltResult<(f64, u64)> {
    let stripped = strip_nulls_borrowed(col);
    match &stripped.values {
        HostColValues::I32(v) => fused_avg_host_slice::<i32>(DataType::Int32, v),
        HostColValues::I64(v) => fused_avg_host_slice::<i64>(DataType::Int64, v),
        HostColValues::F32(v) => fused_avg_host_slice::<f32>(DataType::Float32, v),
        HostColValues::F64(v) => fused_avg_host_slice::<f64>(DataType::Float64, v),
    }
}

/// Upload a host slice, then launch the fused AVG kernel over it. Returns
/// `(sum_f64, count_u64)`. `dtype` is the input element dtype.
fn fused_avg_host_slice<TIn>(dtype: DataType, host: &[TIn]) -> BoltResult<(f64, u64)>
where
    TIn: Pod,
{
    if host.is_empty() {
        return Ok((0.0, 0));
    }

    let dev = GpuVec::<TIn>::from_slice(host)?;
    let n_rows = host.len();

    let block = BLOCK_SIZE;
    let mut n_rows_u32: u32 = n_rows_to_u32(n_rows)?;
    let grid_x = crate::exec::launch::grid_x_for(n_rows_u32, block);

    let block_sums = GpuVec::<f64>::zeros(grid_x as usize)?;
    let block_counts = GpuVec::<u32>::zeros(grid_x as usize)?;

    let module = crate::exec::module_cache::get_or_build_module(
        module_path!(),
        format!("avg_reduce_{:?}", dtype),
        None,
        || compile_avg_reduction_kernel(dtype),
    )?;
    let function = module.function(AVG_KERNEL_ENTRY)?;

    let mut input_ptr: CUdeviceptr = dev.device_ptr();
    let mut sums_ptr: CUdeviceptr = block_sums.device_ptr();
    let mut counts_ptr: CUdeviceptr = block_counts.device_ptr();

    let mut kernel_params: [*mut c_void; 4] = [
        &mut input_ptr as *mut CUdeviceptr as *mut c_void,
        &mut sums_ptr as *mut CUdeviceptr as *mut c_void,
        &mut counts_ptr as *mut CUdeviceptr as *mut c_void,
        &mut n_rows_u32 as *mut u32 as *mut c_void,
    ];

    let stream = CudaStream::null();
    // SAFETY: `function` borrowed from a live module; param slots point into
    // stack locals that outlive `synchronize`.
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            function.raw(),
            grid_x,
            1,
            1,
            block,
            1,
            1,
            0,
            stream.raw(),
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }
    stream.synchronize()?;

    let _ = input_ptr;
    let _ = sums_ptr;
    let _ = counts_ptr;

    let host_sums = block_sums.to_vec()?;
    let host_counts = block_counts.to_vec()?;
    drop(block_sums);
    drop(block_counts);

    // Neumaier-compensated host finalize over the per-block f64 partials so
    // the AVG numerator matches the GPU's tree-order sum to low bits and
    // tracks DuckDB's compensated summation (a naive left-fold drifts).
    let total_sum: f64 = neumaier_sum_f64(host_sums.iter().copied());
    let total_count: u64 = host_counts.iter().copied().map(u64::from).sum();
    Ok((total_sum, total_count))
}

/// Borrowing version of `HostCol::strip_nulls`. Returns an owned `HostCol`
/// because the row count differs from the input when NULLs are present.
/// All-valid fast path returns a fresh `HostCol` that shares the input's
/// vector contents via clone — Stage C can switch to a real borrow once
/// the reduction path accepts validity natively.
fn strip_nulls_borrowed(col: &HostCol) -> HostCol {
    let Some(v) = &col.validity else {
        // All-valid: clone the values; the reducer needs an owned slice
        // either way for the upload. This is the hot path so the clone
        // matters — but `Vec::clone` on the slice is a single memcpy.
        let values = match &col.values {
            HostColValues::I32(x) => HostColValues::I32(x.clone()),
            HostColValues::I64(x) => HostColValues::I64(x.clone()),
            HostColValues::F32(x) => HostColValues::F32(x.clone()),
            HostColValues::F64(x) => HostColValues::F64(x.clone()),
        };
        return HostCol {
            values,
            validity: None,
        };
    };
    let keep: Vec<bool> = v.iter().map(|b| *b != 0).collect();
    let values = match &col.values {
        HostColValues::I32(x) => HostColValues::I32(filter_vec(x.clone(), &keep)),
        HostColValues::I64(x) => HostColValues::I64(filter_vec(x.clone(), &keep)),
        HostColValues::F32(x) => HostColValues::F32(filter_vec(x.clone(), &keep)),
        HostColValues::F64(x) => HostColValues::F64(filter_vec(x.clone(), &keep)),
    };
    HostCol {
        values,
        validity: None,
    }
}

/// Upload a host slice, then run the standard GPU reduction over it.
fn reduce_host_slice<T>(op: ReduceOp, dtype: DataType, host: &[T]) -> BoltResult<Scalar>
where
    T: Pod + ReduceScalar,
{
    let dev = GpuVec::<T>::from_slice(host)?;
    reduce_gpu_vec::<T>(op, dtype, &dev, host.len())
}

/// Launch the per-block reduction kernel against `input` and finish the
/// reduction on the host. Returns the final scalar as a `Scalar`.
fn reduce_gpu_vec<T>(
    op: ReduceOp,
    dtype: DataType,
    input: &GpuVec<T>,
    n_rows: usize,
) -> BoltResult<Scalar>
where
    T: Pod + ReduceScalar,
{
    // The kernel writes one accumulator per block; `partials` is sized for
    // `T`, so the accumulator must be `T` too (a widening reduction would
    // write past the buffer).
    if crate::jit::agg_kernels::reduction_output_dtype(op, dtype) != dtype {
        return Err(BoltError::Other(format!(
            "internal: {op:?} over {dtype:?} accumulates in a wider type; widen the input first"
        )));
    }
    reduce_gpu_vec_acc::<T, T>(op, dtype, input, n_rows)
}

/// [`reduce_gpu_vec`] with the per-block partials (and host finalize) at the
/// kernel's accumulator type `TAcc`, which is wider than the input `TIn` for
/// a widening reduction (`reduction_output_dtype(op, dtype) != dtype`).
fn reduce_gpu_vec_acc<TIn, TAcc>(
    op: ReduceOp,
    dtype: DataType,
    input: &GpuVec<TIn>,
    n_rows: usize,
) -> BoltResult<Scalar>
where
    TIn: Pod,
    TAcc: Pod + ReduceScalar,
{
    let acc_dtype = crate::jit::agg_kernels::reduction_output_dtype(op, dtype);
    // 0-row degenerate case: skip the launch entirely and return the identity.
    if n_rows == 0 {
        return TAcc::identity_scalar(op, acc_dtype);
    }

    let block = BLOCK_SIZE;
    let mut n_rows_u32: u32 = n_rows_to_u32(n_rows)?;
    let grid_x = crate::exec::launch::grid_x_for(n_rows_u32, block);
    let partials = GpuVec::<TAcc>::zeros(grid_x as usize)?;

    let module = module_cache::get_or_build_module(
        module_path!(),
        format!("reduction:{:?}:{:?}", op, dtype),
        None,
        || compile_reduction_kernel(op, dtype),
    )?;
    let function = module.function(REDUCTION_KERNEL_ENTRY)?;

    let mut input_ptr: CUdeviceptr = input.device_ptr();
    let mut output_ptr: CUdeviceptr = partials.device_ptr();

    let mut kernel_params: [*mut c_void; 3] = [
        &mut input_ptr as *mut CUdeviceptr as *mut c_void,
        &mut output_ptr as *mut CUdeviceptr as *mut c_void,
        &mut n_rows_u32 as *mut u32 as *mut c_void,
    ];

    let stream = CudaStream::null();
    // SAFETY: `function` is borrowed from a live `CudaModule`; every entry of
    // `kernel_params` points to a stack local that outlives the synchronize.
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            function.raw(),
            grid_x,
            1,
            1,
            block,
            1,
            1,
            0,
            stream.raw(),
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }
    stream.synchronize()?;

    let _ = input_ptr;
    let _ = output_ptr;

    let host_partials = partials.to_vec()?;
    drop(partials);
    TAcc::finalize(op, acc_dtype, &host_partials)
}

/// Heterogenous owned device column for the pre kernel's inputs and outputs.
/// Only primitive numeric dtypes are reachable here — Bool / Utf8 are rejected
/// because aggregate inputs (and the expressions feeding them) never carry
/// those types.
///
/// **NULL handling (Option B)**: each `PreCol` may additionally carry a
/// parallel `valid_mask: GpuVec<u8>` (`1` = valid row, `0` = NULL) that
/// rides alongside the value buffer through the pre-stage GPU kernel. The
/// pre kernel emits a per-row AND of input validities into each output
/// `valid_mask` (see `jit/ptx_gen.rs::compile`). After download +
/// host-compaction the NULL rows are stripped, so downstream reductions
/// see only valid values.
///
/// A `valid_mask` of `None` means "all rows are valid" — the fast path
/// when the input Arrow array has `null_count() == 0`. Carrying the
/// `Option` (rather than always allocating an all-ones buffer) keeps the
/// common NULL-free pipeline allocation-free.
struct PreCol {
    /// The value buffer.
    values: PreColValues,
    /// Optional per-row validity bitmap; `None` = all rows valid.
    valid_mask: Option<GpuVec<u8>>,
}

/// Typed value buffer for a `PreCol`. Split out from the validity bitmap
/// so the existing dtype dispatch keeps its readable match arm structure.
enum PreColValues {
    I32(GpuVec<i32>),
    I64(GpuVec<i64>),
    F32(GpuVec<f32>),
    F64(GpuVec<f64>),
    /// Decimal128 input rows, two u64 halves each (never an output).
    Dec128(GpuVec<u64>),
}

impl PreCol {
    /// Upload an Arrow array to the GPU, downcasting per `dtype`.
    ///
    /// **NULL handling (Option B)**: when `arr.null_count() > 0` this also
    /// builds a parallel `Vec<u8>` validity mask (`1` = valid, `0` = null)
    /// from the Arrow validity bitmap and uploads it as `valid_mask`. The
    /// caller (`run_pre_stage`) is responsible for plumbing the validity
    /// pointer into the pre kernel's parameter list when present.
    ///
    /// When `arr.null_count() == 0` we skip the bitmap allocation entirely
    /// — `valid_mask` stays `None` — so NULL-free queries pay no extra
    /// memory or PTX cost.
    fn upload(arr: &dyn Array, dtype: DataType) -> BoltResult<Self> {
        let n = arr.len();
        let valid_mask = if arr.null_count() > 0 {
            // Build a host-side `Vec<u8>` from the Arrow validity bitmap.
            // We deliberately materialise byte-per-row rather than ship the
            // packed Arrow bitmap to keep the GPU side dead-simple (`ld.u8`
            // + `and.b32`). The 8x size bloat versus a packed bitmap is the
            // tradeoff Option B accepts — Stage C can switch to a packed
            // representation behind the same `valid_mask` field.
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
            // An input only (`WHERE dec IS NULL`, `WHERE dec > 2.5`): the
            // interleaved `[lo, hi]` u64 rows `Op::LoadColumn128` reads, as
            // in `GpuColumnData::Decimal128`.
            DataType::Decimal128(precision, _) => {
                let da = arr
                    .as_any()
                    .downcast_ref::<arrow_array::Decimal128Array>()
                    .ok_or_else(|| downcast_err("input", "Decimal128"))?;
                let rows = crate::exec::gpu_table::pack_decimal_for_gpu(da, precision)?;
                PreColValues::Dec128(GpuVec::from_slice(&rows)?)
            }
            DataType::Bool
            | DataType::Utf8
            | DataType::Date32
            | DataType::Timestamp(_, _)
            | DataType::Extended(_) => {
                return Err(BoltError::Type(format!(
                    "agg_with_pre: pre kernel column dtype {:?} not supported",
                    dtype
                )))
            }
        };
        Ok(PreCol { values, valid_mask })
    }

    /// Allocate a zero-initialised device column of `n` rows.
    ///
    /// Used for pre-kernel **output** buffers. `with_validity` controls
    /// whether a parallel zero-initialised validity buffer is also
    /// allocated: when any input carries validity the corresponding
    /// outputs must carry a parallel buffer so the kernel has somewhere
    /// to store the per-row combined-validity AND result. We zero-init
    /// the validity buffer too — out-of-bounds threads exit before
    /// touching it, and the pre kernel's `tid >= n_rows` guard ensures
    /// undefined positions stay zero (i.e. "null"), which is the safe
    /// default.
    fn alloc_zeros(dtype: DataType, n: usize, with_validity: bool) -> BoltResult<Self> {
        let values = match dtype {
            DataType::Int32 => PreColValues::I32(GpuVec::<i32>::zeros(n)?),
            DataType::Int64 => PreColValues::I64(GpuVec::<i64>::zeros(n)?),
            DataType::Float32 => PreColValues::F32(GpuVec::<f32>::zeros(n)?),
            DataType::Float64 => PreColValues::F64(GpuVec::<f64>::zeros(n)?),
            DataType::Bool
            | DataType::Utf8
            | DataType::Decimal128(_, _)
            | DataType::Date32
            | DataType::Timestamp(_, _)
            | DataType::Extended(_) => {
                return Err(BoltError::Type(format!(
                    "agg_with_pre: pre kernel output dtype {:?} not supported",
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

    /// Raw device pointer for kernel-parameter assembly (value buffer).
    fn device_ptr(&self) -> CUdeviceptr {
        match &self.values {
            PreColValues::I32(v) => v.device_ptr(),
            PreColValues::I64(v) => v.device_ptr(),
            PreColValues::F32(v) => v.device_ptr(),
            PreColValues::F64(v) => v.device_ptr(),
            PreColValues::Dec128(v) => v.device_ptr(),
        }
    }

    /// Raw device pointer for the validity buffer, if present.
    fn validity_device_ptr(&self) -> Option<CUdeviceptr> {
        self.valid_mask.as_ref().map(|m| m.device_ptr())
    }

    /// True iff this `PreCol` carries a per-row validity bitmap.
    fn has_validity(&self) -> bool {
        self.valid_mask.is_some()
    }

    /// Attach an all-valid mask (for a kernel that reads this input's
    /// validity although it has no NULLs).
    fn ensure_validity(&mut self, n_rows: usize) -> BoltResult<()> {
        if self.valid_mask.is_none() {
            self.valid_mask = Some(GpuVec::<u8>::from_slice(&vec![1u8; n_rows])?);
        }
        Ok(())
    }

    /// Download the column to host and verify the length matches `n_rows`.
    /// Also downloads the validity bitmap (if present) parallel to the
    /// values.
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
            PreColValues::Dec128(_) => return Err(decimal_output_err()),
        };
        Ok(HostCol {
            values: host_values,
            validity,
        })
    }
}

/// A Decimal128 `PreCol` is a kernel input; `alloc_zeros` never makes one
/// an output, so reducing or downloading one is a planner bug.
fn decimal_output_err() -> BoltError {
    BoltError::Other("agg_with_pre: a Decimal128 pre-kernel column is input-only".into())
}

/// Host-side typed column produced by downloading a `PreCol`. Carries a
/// parallel `validity` vector when the source column had NULLs (Option B);
/// `None` means "all rows valid".
struct HostCol {
    values: HostColValues,
    /// Per-row validity, parallel to `values`. `Some(v)` => `v[i] == 0` is
    /// a NULL. `None` => all rows valid (fast path).
    validity: Option<Vec<u8>>,
}

/// Typed host-side values for a `HostCol`. Mirrors `PreColValues`.
enum HostColValues {
    I32(Vec<i32>),
    I64(Vec<i64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

impl HostCol {
    /// Number of elements in the column.
    fn len(&self) -> usize {
        match &self.values {
            HostColValues::I32(v) => v.len(),
            HostColValues::I64(v) => v.len(),
            HostColValues::F32(v) => v.len(),
            HostColValues::F64(v) => v.len(),
        }
    }

    /// Return a new column containing only positions where `mask[i]` is true.
    /// The pre-projection kernel leaves zeros in masked slots, so we drop those
    /// positions and keep the rest in original order. The validity bitmap (if
    /// any) is compacted in lockstep.
    fn compact(self, mask: &[bool]) -> BoltResult<HostCol> {
        if mask.len() != self.len() {
            return Err(BoltError::Other(format!(
                "agg_with_pre: mask length {} != column length {}",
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
        };
        let validity = validity.map(|v| filter_vec(v, mask));
        Ok(HostCol { values, validity })
    }

    /// Drop the NULL rows according to the validity bitmap; returns a new
    /// `HostCol` with `validity = None`. No-op when validity is already
    /// `None`. Used to feed downstream reduction kernels that don't yet
    /// consume validity (so the value buffer must be NULL-stripped first).
    #[allow(dead_code)]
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
        };
        HostCol {
            values,
            validity: None,
        }
    }
}

/// Keep `v[i]` iff `mask[i]`; returns a fresh Vec.
fn filter_vec<T: Copy>(v: Vec<T>, mask: &[bool]) -> Vec<T> {
    v.into_iter()
        .zip(mask.iter())
        .filter_map(|(x, &k)| if k { Some(x) } else { None })
        .collect()
}

/// Copy back a `GpuVec<T>` into a host `Vec<T>` of length `n_rows`.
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

/// A typed scalar result of a reduction.
#[derive(Debug, Clone, Copy)]
enum Scalar {
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Decimal128(i128),
}

/// Neumaier-compensated summation (an improved Kahan variant) over an `f64`
/// iterator. Used by the float SUM/AVG host finalize so the host-side fold of
/// GPU partials matches the device's tree-order sum to low bits and tracks
/// DuckDB's compensated summation — a naive left-fold (`fold(0.0, |a, b| a +
/// b)`) loses the low bits and drifts vs both. Mirrors the helper of the same
/// name in `aggregate.rs` so the scalar and pre-stage paths agree bit-for-bit.
///
/// Accumulation is always in `f64` (callers upcast `f32` partials), which is
/// both more accurate and the typical engine behavior. Summing nothing yields
/// `0.0`. Non-finite terms fall back to a plain IEEE fold (a `+Inf`/`-Inf`/`NaN`
/// summand makes the compensation evaluate `inf - inf == NaN`, which would
/// wrongly turn `SUM` over a column containing `+Inf` into `NaN`); the naive
/// fold propagates `Inf`/`NaN` per the SQL/IEEE contract.
#[inline]
fn neumaier_sum_f64(iter: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64; // running compensation for lost low-order bits
    let mut naive = 0.0_f64; // plain IEEE fold, used as the non-finite fallback
    let mut saw_nonfinite = false;
    for v in iter {
        if !v.is_finite() {
            saw_nonfinite = true;
        }
        naive += v;
        let t = sum + v;
        if sum.abs() >= v.abs() {
            // `sum` is larger: the low-order bits of `v` are lost.
            c += (sum - t) + v;
        } else {
            // `v` is larger: the low-order bits of `sum` are lost.
            c += (v - t) + sum;
        }
        sum = t;
    }
    // Compensated summation is only valid for finite terms (see doc above).
    if saw_nonfinite {
        naive
    } else {
        sum + c
    }
}

/// Per-`T` helpers for the GPU reduction path. Mirrors the trait in
/// `aggregate.rs` exactly so this module stays self-contained.
trait ReduceScalar: Sized + Copy {
    fn finalize(op: ReduceOp, dtype: DataType, host: &[Self]) -> BoltResult<Scalar>;
    fn identity_scalar(op: ReduceOp, dtype: DataType) -> BoltResult<Scalar>;
}

impl ReduceScalar for i32 {
    /// V-10: SUM(Int32) widens to i64 and is overflow-checked.
    ///
    /// SQL `SUM(Int32)` has an Int64 result dtype (the planner widens it), so
    /// folding at i32 width would wrap at `i32::MAX` for sums that legitimately
    /// fit i64 — silently wrong. Unlike `aggregate.rs` (whose i32 finalize
    /// asserts the SUM arm is unreachable because SUM(Int32) is pre-widened
    /// there), the pre-stage host reduce reaches this finalize at the column's
    /// NATIVE i32 dtype for a bare `SUM(int32_col)` (`resolve_agg_input_col`'s
    /// bare-column fast path returns the compacted col untyped-by-expected, and
    /// `reduce_host_col` dispatches on the stored dtype). We therefore widen the
    /// accumulator to i64 here and return `Scalar::I64`; `scalar_to_array` packs
    /// it into the Int64 output. The `checked_add` mirrors the i64 contract for
    /// the (practically unreachable) case that the widened sum exceeds i64.
    ///
    /// MIN/MAX stay at i32 width (non-arithmetic, never overflow, Int32 output).
    /// COUNT never reaches this finalize on the pre-stage path (it is computed
    /// from `non_null_count`), so the Sum arm is exercised only by real
    /// SUM(Int32).
    fn finalize(op: ReduceOp, _dtype: DataType, host: &[Self]) -> BoltResult<Scalar> {
        match op {
            ReduceOp::Sum | ReduceOp::Count => {
                let mut sum: i64 = 0;
                for &v in host {
                    sum = match sum.checked_add(v as i64) {
                        Some(s) => s,
                        None => {
                            return Err(BoltError::Type(
                                "SUM(integer) overflow: accumulator exceeds i64 range".to_string(),
                            ));
                        }
                    };
                }
                Ok(Scalar::I64(sum))
            }
            ReduceOp::Min => Ok(Scalar::I32(host.iter().copied().fold(i32::MAX, i32::min))),
            ReduceOp::Max => Ok(Scalar::I32(host.iter().copied().fold(i32::MIN, i32::max))),
        }
    }
    fn identity_scalar(op: ReduceOp, _dtype: DataType) -> BoltResult<Scalar> {
        Ok(Scalar::I32(match op {
            ReduceOp::Sum | ReduceOp::Count => 0,
            ReduceOp::Min => i32::MAX,
            ReduceOp::Max => i32::MIN,
        }))
    }
}

impl ReduceScalar for i64 {
    /// V-10: Integer SUM overflow contract (pre-stage scalar finalize).
    ///
    /// This MUST mirror `aggregate.rs`'s `ReduceScalar for i64` exactly: a
    /// scalar `SELECT SUM(int_col) ...` that exceeds `i64::MAX` must ERROR with
    /// the canonical `"SUM(integer) overflow"` message rather than silently
    /// wrapping (the engine's "never silently wrong" invariant). Previously
    /// this arm merged `Sum | Count` into `i64::wrapping_add`, so the
    /// pre-aggregated scalar path (`try_execute_resident` reducing a resident
    /// Int64 column, and `build_one_aggregate` reducing a host-materialised
    /// Int64 column) returned a wrapped (often negative) answer — while the
    /// non-pre scalar path in `aggregate.rs` over the SAME data errored. This
    /// restores consistency between the two scalar paths.
    ///
    /// COUNT (synthesized as a SUM over ones) deliberately keeps `wrapping_add`:
    /// a row count cannot realistically exceed `i64::MAX` and COUNT stays
    /// infallible, matching `aggregate.rs`. MIN/MAX never overflow.
    fn finalize(op: ReduceOp, _dtype: DataType, host: &[Self]) -> BoltResult<Scalar> {
        let acc = match op {
            ReduceOp::Sum => {
                let mut sum: i64 = 0;
                for &v in host {
                    sum = match sum.checked_add(v) {
                        Some(s) => s,
                        None => {
                            return Err(BoltError::Type(
                                "SUM(integer) overflow: accumulator exceeds i64 range".to_string(),
                            ));
                        }
                    };
                }
                sum
            }
            ReduceOp::Count => host.iter().copied().fold(0i64, i64::wrapping_add),
            ReduceOp::Min => host.iter().copied().fold(i64::MAX, i64::min),
            ReduceOp::Max => host.iter().copied().fold(i64::MIN, i64::max),
        };
        Ok(Scalar::I64(acc))
    }
    fn identity_scalar(op: ReduceOp, _dtype: DataType) -> BoltResult<Scalar> {
        Ok(Scalar::I64(match op {
            ReduceOp::Sum | ReduceOp::Count => 0,
            ReduceOp::Min => i64::MAX,
            ReduceOp::Max => i64::MIN,
        }))
    }
}

impl ReduceScalar for f32 {
    fn finalize(op: ReduceOp, _dtype: DataType, host: &[Self]) -> BoltResult<Scalar> {
        let acc = match op {
            // SUM/COUNT: Neumaier-compensated summation in f64 (upcasting the
            // f32 partials) so the host finalize matches the GPU's tree-order
            // sum to low bits and tracks DuckDB's compensated summation; a
            // naive f32 left-fold drifts. The accumulated f64 is narrowed back
            // to f32 to preserve the SUM(Float32) output dtype. NaN/Inf
            // propagate through Neumaier unchanged.
            ReduceOp::Sum | ReduceOp::Count => {
                neumaier_sum_f64(host.iter().copied().map(f64::from)) as f32
            }
            // NaN is the largest value (see `aggregate::float_total_cmp`):
            // MAX keeps a NaN partial, MIN is NaN only when every partial is.
            ReduceOp::Min => {
                crate::exec::aggregate::float_total_extreme(host, false).unwrap_or(f32::NAN)
            }
            ReduceOp::Max => {
                crate::exec::aggregate::float_total_extreme(host, true).unwrap_or(f32::NEG_INFINITY)
            }
        };
        Ok(Scalar::F32(acc))
    }
    fn identity_scalar(op: ReduceOp, _dtype: DataType) -> BoltResult<Scalar> {
        Ok(Scalar::F32(match op {
            ReduceOp::Sum | ReduceOp::Count => 0.0,
            ReduceOp::Min => f32::INFINITY,
            ReduceOp::Max => f32::NEG_INFINITY,
        }))
    }
}

impl ReduceScalar for f64 {
    fn finalize(op: ReduceOp, _dtype: DataType, host: &[Self]) -> BoltResult<Scalar> {
        let acc = match op {
            // SUM/COUNT: Neumaier-compensated summation so the host finalize
            // matches the GPU's tree-order sum to low bits and tracks DuckDB's
            // compensated summation; a naive left-fold drifts. NaN/Inf
            // propagate through Neumaier unchanged.
            ReduceOp::Sum | ReduceOp::Count => neumaier_sum_f64(host.iter().copied()),
            // NaN is the largest value (see `aggregate::float_total_cmp`):
            // MAX keeps a NaN partial, MIN is NaN only when every partial is.
            ReduceOp::Min => {
                crate::exec::aggregate::float_total_extreme(host, false).unwrap_or(f64::NAN)
            }
            ReduceOp::Max => {
                crate::exec::aggregate::float_total_extreme(host, true).unwrap_or(f64::NEG_INFINITY)
            }
        };
        Ok(Scalar::F64(acc))
    }
    fn identity_scalar(op: ReduceOp, _dtype: DataType) -> BoltResult<Scalar> {
        Ok(Scalar::F64(match op {
            ReduceOp::Sum | ReduceOp::Count => 0.0,
            ReduceOp::Min => f64::INFINITY,
            ReduceOp::Max => f64::NEG_INFINITY,
        }))
    }
}

/// Convert a `Scalar` into a single-element Arrow array of `out_dtype`.
fn scalar_to_array(scalar: Scalar, out_dtype: DataType) -> BoltResult<ArrayRef> {
    match (scalar, out_dtype) {
        (Scalar::I32(v), DataType::Int32) => Ok(Arc::new(Int32Array::from(vec![v])) as ArrayRef),
        (Scalar::I64(v), DataType::Int64) => Ok(Arc::new(Int64Array::from(vec![v])) as ArrayRef),
        (Scalar::F32(v), DataType::Float32) => {
            Ok(Arc::new(Float32Array::from(vec![v])) as ArrayRef)
        }
        (Scalar::F64(v), DataType::Float64) => {
            Ok(Arc::new(Float64Array::from(vec![v])) as ArrayRef)
        }

        // Common cross-dtype output paths (AVG -> Float64, COUNT -> Int64).
        (Scalar::I32(v), DataType::Int64) => {
            Ok(Arc::new(Int64Array::from(vec![v as i64])) as ArrayRef)
        }
        (Scalar::I32(v), DataType::Float32) => {
            Ok(Arc::new(Float32Array::from(vec![v as f32])) as ArrayRef)
        }
        (Scalar::I32(v), DataType::Float64) => {
            Ok(Arc::new(Float64Array::from(vec![v as f64])) as ArrayRef)
        }
        (Scalar::I64(v), DataType::Float64) => {
            Ok(Arc::new(Float64Array::from(vec![v as f64])) as ArrayRef)
        }
        (Scalar::F32(v), DataType::Float64) => {
            Ok(Arc::new(Float64Array::from(vec![v as f64])) as ArrayRef)
        }
        // W8-B-007: SUM(Float32) accumulated in f64, rounded once here.
        (Scalar::F64(v), DataType::Float32) => {
            Ok(Arc::new(Float32Array::from(vec![v as f32])) as ArrayRef)
        }
        (Scalar::Decimal128(v), DataType::Decimal128(p, s)) => {
            let arr = Decimal128Array::from(vec![v])
                .with_precision_and_scale(p, s)
                .map_err(|e| {
                    BoltError::Type(format!("agg_with_pre: invalid Decimal128({p}, {s}): {e}"))
                })?;
            Ok(Arc::new(arr) as ArrayRef)
        }
        (Scalar::I32(v), DataType::Date32) => Ok(Arc::new(Date32Array::from(vec![v])) as ArrayRef),
        (Scalar::I64(v), DataType::Timestamp(unit, tz)) => {
            let tz_arc = tz.map(Arc::<str>::from);
            Ok(match unit {
                TimeUnit::Second => {
                    Arc::new(TimestampSecondArray::from(vec![v]).with_timezone_opt(tz_arc))
                }
                TimeUnit::Millisecond => {
                    Arc::new(TimestampMillisecondArray::from(vec![v]).with_timezone_opt(tz_arc))
                }
                TimeUnit::Microsecond => {
                    Arc::new(TimestampMicrosecondArray::from(vec![v]).with_timezone_opt(tz_arc))
                }
                TimeUnit::Nanosecond => {
                    Arc::new(TimestampNanosecondArray::from(vec![v]).with_timezone_opt(tz_arc))
                }
            })
        }

        (s, dt) => Err(BoltError::Type(format!(
            "agg_with_pre: cannot pack scalar {:?} into output dtype {:?}",
            s, dt
        ))),
    }
}

/// Build a `Type` error for a failed Arrow downcast.
fn downcast_err(role: &str, expected: &str) -> BoltError {
    BoltError::Type(format!(
        "agg_with_pre: pre kernel {} could not be downcast to {}",
        role, expected
    ))
}

/// Map Arrow `DataType` to our plan `DataType`. Mirror of the helper in
/// `aggregate.rs` and `engine.rs`, copied here to avoid reaching across module
/// privacy.
fn arrow_dtype_to_plan(d: &ArrowDataType) -> BoltResult<DataType> {
    crate::exec::schema_convert::arrow_dtype_to_plan_basic(d, "")
}

/// Build an Arrow `Schema` from our plan `Schema` for the output `RecordBatch`.
fn plan_schema_to_arrow_schema(s: &Schema) -> BoltResult<Arc<ArrowSchema>> {
    crate::exec::schema_convert::plan_schema_to_arrow_schema_no_temporal(
        s,
        "this aggregate output path",
    )
}

#[cfg(test)]
mod null_propagation_tests {
    //! Host-only tests for the Option B NULL-propagation gates added to the
    //! pre-stage. None of these reach CUDA: `PreCol::upload` is exercised
    //! via integration tests with `#[ignore]` (or downstream e2e), while
    //! the host-side `to_expr_host` / `from_expr_host` / `strip_nulls`
    //! contracts can be verified pure.
    use super::*;

    // ---- HostCol round-trip --------------------------------------------------

    #[test]
    fn host_col_strip_nulls_drops_invalid_rows() {
        let col = HostCol {
            values: HostColValues::I64(vec![10, 20, 30, 40]),
            validity: Some(vec![1, 0, 1, 0]),
        };
        let stripped = col.strip_nulls();
        assert!(stripped.validity.is_none());
        match stripped.values {
            HostColValues::I64(v) => assert_eq!(v, vec![10, 30]),
            _ => panic!("dtype changed"),
        }
    }

    #[test]
    fn host_col_strip_nulls_is_noop_when_all_valid() {
        let col = HostCol {
            values: HostColValues::F64(vec![1.0, 2.0, 3.0]),
            validity: None,
        };
        let stripped = col.strip_nulls();
        match stripped.values {
            HostColValues::F64(v) => assert_eq!(v, vec![1.0, 2.0, 3.0]),
            _ => panic!("dtype changed"),
        }
    }

    // ---- to_expr_host: validity surfaces as None ----------------------------

    #[test]
    fn to_expr_host_propagates_validity_as_none_i32() {
        let col = HostCol {
            values: HostColValues::I32(vec![1, 2, 3, 4]),
            validity: Some(vec![1, 0, 1, 0]),
        };
        let lifted = to_expr_host(&col);
        match lifted {
            expr_agg::HostColumn::I32(v) => {
                assert_eq!(v, vec![Some(1), None, Some(3), None]);
            }
            _ => panic!("wrong variant"),
        }
    }

    #[test]
    fn to_expr_host_all_some_when_validity_none() {
        let col = HostCol {
            values: HostColValues::F32(vec![1.5, 2.5, 3.5]),
            validity: None,
        };
        let lifted = to_expr_host(&col);
        match lifted {
            expr_agg::HostColumn::F32(v) => {
                assert_eq!(v, vec![Some(1.5), Some(2.5), Some(3.5)]);
            }
            _ => panic!("wrong variant"),
        }
    }

    // ---- from_expr_host: preserves NULLs as validity ------------------------

    #[test]
    fn from_expr_host_preserves_nulls_as_validity_i32() {
        let col = expr_agg::HostColumn::I32(vec![Some(1), None, Some(3)]);
        let out = from_expr_host(col).expect("should succeed");
        match out.values {
            HostColValues::I32(v) => assert_eq!(v, vec![1, 0, 3]),
            _ => panic!("wrong variant"),
        }
        assert_eq!(out.validity.as_deref(), Some(&[1u8, 0, 1][..]));
    }

    #[test]
    fn from_expr_host_no_validity_when_all_some_f64() {
        let col = expr_agg::HostColumn::F64(vec![Some(1.0), Some(2.0)]);
        let out = from_expr_host(col).expect("should succeed");
        match out.values {
            HostColValues::F64(v) => assert_eq!(v, vec![1.0, 2.0]),
            _ => panic!("wrong variant"),
        }
        assert!(out.validity.is_none(), "all-valid -> no validity bitmap");
    }

    // ---- HostCol::compact compacts validity alongside values ----------------

    #[test]
    fn host_col_compact_preserves_validity_alignment() {
        // Predicate-driven compaction: drop rows 1 and 3. Validity must
        // shrink in lockstep.
        let col = HostCol {
            values: HostColValues::I64(vec![10, 20, 30, 40, 50]),
            validity: Some(vec![1, 0, 1, 0, 1]),
        };
        let mask = vec![true, false, true, false, true];
        let compact = col.compact(&mask).expect("compact");
        match compact.values {
            HostColValues::I64(v) => assert_eq!(v, vec![10, 30, 50]),
            _ => panic!("dtype changed"),
        }
        assert_eq!(compact.validity.as_deref(), Some(&[1u8, 1, 1][..]));
    }

    // ---- Arrow NULL-bearing upload would be accepted ------------------------
    //
    // NOTE: PreCol::upload reaches `primitive_to_gpu` which allocates a
    // CUDA buffer; we can't run that without the driver. Instead we verify
    // the host-side branch (`arr.null_count() > 0`) takes the validity
    // path by inspecting an intermediate value buffer via Arrow itself.
    // The full GPU path is exercised by integration tests.

    #[test]
    fn null_bearing_array_has_null_count_positive() {
        let arr = Int32Array::from(vec![Some(1i32), None, Some(3i32)]);
        assert_eq!(arr.null_count(), 1, "Arrow should report 1 null");
        // The branch that builds the host-side `Vec<u8>` validity matches
        // `arr.is_null(i)`. This is exactly the predicate `PreCol::upload`
        // uses, so we mirror it here as a regression guard against a
        // future refactor that swaps the predicate (e.g. to a bitmap walk
        // that off-by-ones the high bit).
        let expected: Vec<u8> = (0..arr.len())
            .map(|i| if arr.is_null(i) { 0 } else { 1 })
            .collect();
        assert_eq!(expected, vec![1, 0, 1]);
    }

    // ---- Neumaier compensated summation (float SUM/AVG host finalize) --------

    /// Neumaier compensated summation recovers an ill-conditioned sequence whose
    /// low-order terms a naive left-fold drops. For `[1e16, 1.0, -1e16, 1.0]`
    /// the naive fold loses the FIRST `+1.0` (below 1e16's ULP) and yields
    /// `1.0`; Neumaier recovers both and yields `2.0`.
    #[test]
    fn neumaier_sum_is_accurate_on_ill_conditioned_input() {
        let data = [1e16_f64, 1.0, -1e16, 1.0];
        let naive = data.iter().copied().fold(0.0_f64, |a, b| a + b);
        assert_eq!(naive, 1.0, "precondition: naive fold drops the first +1.0");
        let neumaier = neumaier_sum_f64(data.iter().copied());
        assert_eq!(neumaier, 2.0, "Neumaier must recover the exact sum");
    }

    /// NaN and Inf propagate through Neumaier summation (IEEE arithmetic).
    #[test]
    fn neumaier_sum_propagates_nan_and_inf() {
        let with_nan = [1.0_f64, f64::NAN, 2.0];
        assert!(
            neumaier_sum_f64(with_nan.iter().copied()).is_nan(),
            "NaN summand must produce NaN"
        );
        let with_inf = [1.0_f64, f64::INFINITY, 2.0];
        assert_eq!(
            neumaier_sum_f64(with_inf.iter().copied()),
            f64::INFINITY,
            "+Inf summand must produce +Inf"
        );
        let mixed_inf = [f64::INFINITY, f64::NEG_INFINITY];
        assert!(
            neumaier_sum_f64(mixed_inf.iter().copied()).is_nan(),
            "+Inf and -Inf together must produce NaN"
        );
    }

    // ---- empty / all-NULL post-filter input is SQL NULL (craton-bolt-003) ----

    /// One pre output `x` of `dtype`, compacted to `col`.
    fn one_col(dtype: DataType, col: HostCol) -> (KernelSpec, CompactedPreOutputs) {
        let io = crate::plan::physical_plan::ColumnIO {
            name: "x".into(),
            dtype,
        };
        let spec = KernelSpec {
            inputs: vec![io.clone()],
            outputs: vec![io],
            ops: Vec::new(),
            predicate: None,
            register_count: 0,
            input_has_validity: Vec::new(),
            output_has_validity: Vec::new(),
        };
        (spec, CompactedPreOutputs { cols: vec![col] })
    }

    fn agg_cell(agg: AggregateExpr, dtype: DataType, col: HostCol) -> ArrayRef {
        let (spec, compacted) = one_col(dtype, col);
        let out = Field {
            name: "a".into(),
            dtype: if matches!(agg, AggregateExpr::Count(_)) {
                DataType::Int64
            } else if matches!(
                agg,
                AggregateExpr::StddevPop(_)
                    | AggregateExpr::StddevSamp(_)
                    | AggregateExpr::VarPop(_)
                    | AggregateExpr::VarSamp(_)
                    | AggregateExpr::Avg(_)
            ) {
                DataType::Float64
            } else {
                dtype
            },
            nullable: true,
        };
        build_one_aggregate(&agg, &out, &spec, &compacted).expect("aggregate")
    }

    #[test]
    fn aggregates_over_empty_or_all_null_input_are_null() {
        let x = || Expr::Column("x".into());
        let empty = || HostCol {
            values: HostColValues::F64(Vec::new()),
            validity: None,
        };
        let all_null = || HostCol {
            values: HostColValues::I64(vec![1_000, 1_000]),
            validity: Some(vec![0, 0]),
        };
        let one = || HostCol {
            values: HostColValues::F64(vec![3.0]),
            validity: None,
        };
        for (agg, dtype, col) in [
            (AggregateExpr::Sum(x()), DataType::Float64, empty()),
            (AggregateExpr::Min(x()), DataType::Float64, empty()),
            (AggregateExpr::Max(x()), DataType::Float64, empty()),
            (AggregateExpr::Sum(x()), DataType::Int64, all_null()),
            (AggregateExpr::Min(x()), DataType::Int64, all_null()),
            (AggregateExpr::Max(x()), DataType::Int64, all_null()),
            (AggregateExpr::Avg(x()), DataType::Float64, empty()),
            (
                AggregateExpr::StddevPop(Box::new(x())),
                DataType::Float64,
                empty(),
            ),
            (
                AggregateExpr::StddevSamp(Box::new(x())),
                DataType::Float64,
                one(),
            ),
            (
                AggregateExpr::VarPop(Box::new(x())),
                DataType::Float64,
                empty(),
            ),
            (
                AggregateExpr::VarSamp(Box::new(x())),
                DataType::Float64,
                one(),
            ),
        ] {
            let label = format!("{agg:?} over {dtype:?}");
            let cell = agg_cell(agg, dtype, col);
            assert_eq!(cell.len(), 1, "{label}");
            assert!(cell.is_null(0), "{label} must be NULL");
        }
        // STDDEV_POP over one value is 0, not NULL.
        let cell = agg_cell(
            AggregateExpr::StddevPop(Box::new(x())),
            DataType::Float64,
            one(),
        );
        assert!(!cell.is_null(0));
        // COUNT over an all-NULL input stays 0.
        let cell = agg_cell(AggregateExpr::Count(x()), DataType::Int64, all_null());
        let cell = cell.as_any().downcast_ref::<Int64Array>().expect("i64");
        assert_eq!(cell.value(0), 0);
    }
}
