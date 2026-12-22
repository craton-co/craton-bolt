// SPDX-License-Identifier: Apache-2.0
//! Fused GPU Star-Schema Join + Aggregate executor.
//!
//! Recognizes `AggregateOverInput` whose input is an inner equi-join star
//! around one large GPU-resident fact table and 1..N small dimension tables
//! with unique integer keys, and executes the entire fact scan + fact filter
//! + multi-dimension probe + dense GROUP BY / scalar SUM in a single fused
//! PTX kernel directly over resident VRAM — zero intermediate join
//! materialisation, zero host `take`, and only the final aggregated rows
//! (typically 1..800) downloaded back to host.

use crate::error::BoltResult;
use crate::exec::engine::{Engine, QueryHandle};
use crate::plan::logical_plan::Schema;
use crate::plan::physical_plan::PhysicalPlan;

#[cfg(not(feature = "cuda-stub"))]
use std::collections::{HashMap, HashSet};
#[cfg(not(feature = "cuda-stub"))]
use std::ffi::c_void;
#[cfg(not(feature = "cuda-stub"))]
use std::fmt::Write as _;
#[cfg(not(feature = "cuda-stub"))]
use std::ptr;
#[cfg(not(feature = "cuda-stub"))]
use std::sync::Arc;

#[cfg(not(feature = "cuda-stub"))]
use arrow_array::{Array, ArrayRef, Int32Array, Int64Array, RecordBatch, StringArray};
#[cfg(not(feature = "cuda-stub"))]
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};

#[cfg(not(feature = "cuda-stub"))]
use crate::cuda::cuda_sys::{self, CUdeviceptr};
#[cfg(not(feature = "cuda-stub"))]
use crate::cuda::GpuVec;
#[cfg(not(feature = "cuda-stub"))]
use crate::error::BoltError;
#[cfg(not(feature = "cuda-stub"))]
use crate::exec::gpu_table::GpuColumnData;
#[cfg(not(feature = "cuda-stub"))]
use crate::exec::launch::CudaStream;
#[cfg(not(feature = "cuda-stub"))]
use crate::plan::logical_plan::{AggregateExpr, BinaryOp, DataType, Expr, JoinType, Literal};
#[cfg(not(feature = "cuda-stub"))]
use crate::plan::physical_plan::{AggregateSpec, KernelSpec, Op};

#[cfg(not(feature = "cuda-stub"))]
const BLOCK: u32 = 256;
#[cfg(not(feature = "cuda-stub"))]
const MAX_GRID: u32 = 1024;
/// Maximum key span (`max_key - min_key + 1`) for direct-indexed dimension lookup.
#[cfg(not(feature = "cuda-stub"))]
const MAX_DIRECT_SPAN: i64 = 2_097_152;
/// Maximum dense group-by slots for shared-memory pre-aggregation.
#[cfg(not(feature = "cuda-stub"))]
const MAX_SHMEM_SLOTS: usize = 2048;
/// Maximum dense group-by slots for global-memory dense aggregation.
#[cfg(not(feature = "cuda-stub"))]
const MAX_GLOBAL_SLOTS: usize = 1_048_576;

/// Entry point called from [`Engine::execute_aggregate_over_input`].
///
/// Returns `Ok(Some(handle))` when the star-join fast path executes the query,
/// or `Ok(None)` to fall back cleanly to the general executor.
pub(crate) fn try_execute_star_join_agg(
    engine: &Engine,
    input: &PhysicalPlan,
    _input_schema: &Schema,
    aggregate: &PhysicalPlan,
) -> BoltResult<Option<QueryHandle>> {
    #[cfg(feature = "cuda-stub")]
    {
        let _ = (engine, input, aggregate);
        Ok(None)
    }

    #[cfg(not(feature = "cuda-stub"))]
    {
        if std::env::var("BOLT_STAR_JOIN").map_or(false, |v| v == "0") {
            return Ok(None);
        }
        execute_star_join_agg_gpu(engine, input, aggregate)
    }
}

#[cfg(not(feature = "cuda-stub"))]
#[derive(Debug, Clone)]
struct LeafScan {
    table: String,
    predicates: Vec<Expr>,
}

/// Unwrap a star-join tree into base table leaves and equi-join key pairs.
#[cfg(not(feature = "cuda-stub"))]
fn flatten_star_input(
    plan: &PhysicalPlan,
    leaves: &mut Vec<LeafScan>,
    edges: &mut Vec<(String, String)>,
) -> bool {
    match plan {
        PhysicalPlan::Project { input, exprs, .. } => {
            // Only pure column projections allowed above the join tree.
            let all_cols = exprs.iter().all(|e| {
                let mut cur = e;
                while let Expr::Alias(inner, _) = cur {
                    cur = inner;
                }
                matches!(cur, Expr::Column(_))
            });
            if !all_cols {
                return false;
            }
            flatten_star_input(input, leaves, edges)
        }
        PhysicalPlan::Join {
            left,
            right,
            join_type: JoinType::Inner,
            on,
            filter: None,
            ..
        } if on.len() == 1 => {
            let (lk, rk) = match (&on[0].0, &on[0].1) {
                (Expr::Column(l), Expr::Column(r)) => (l.clone(), r.clone()),
                _ => return false,
            };
            edges.push((lk, rk));
            flatten_star_input(left, leaves, edges) && flatten_star_input(right, leaves, edges)
        }
        _ => {
            if let Some(leaf) = extract_leaf(plan) {
                leaves.push(leaf);
                true
            } else {
                false
            }
        }
    }
}

#[cfg(not(feature = "cuda-stub"))]
fn extract_leaf(plan: &PhysicalPlan) -> Option<LeafScan> {
    let mut predicates = Vec::new();
    let mut cur = plan;
    loop {
        match cur {
            PhysicalPlan::Project { input, exprs, .. } => {
                let all_cols = exprs.iter().all(|e| {
                    let mut e = e;
                    while let Expr::Alias(inner, _) = e {
                        e = inner;
                    }
                    matches!(e, Expr::Column(_))
                });
                if !all_cols {
                    return None;
                }
                cur = input;
            }
            PhysicalPlan::Filter { input, predicate } => {
                predicates.push(predicate.clone());
                cur = input;
            }
            PhysicalPlan::StringProject { table, outputs, .. } => {
                let all_pass = outputs.iter().all(|o| {
                    matches!(
                        o,
                        crate::plan::physical_plan::StringProjectOutput::Passthrough { .. }
                    )
                });
                if !all_pass {
                    return None;
                }
                return Some(LeafScan {
                    table: table.clone(),
                    predicates,
                });
            }
            _ => return None,
        }
    }
}

#[cfg(not(feature = "cuda-stub"))]
#[derive(Debug, Clone)]
enum AggValueExpr {
    Column(String),
    Binary {
        op: BinaryOp,
        lhs: String,
        rhs: String,
    },
}

/// Extract the single `SUM(<fact_expr>)` from `PhysicalPlan::Aggregate`.
#[cfg(not(feature = "cuda-stub"))]
fn extract_sum_agg(
    pre: Option<&KernelSpec>,
    agg_spec: &AggregateSpec,
) -> Option<(Vec<String>, AggValueExpr, DataType)> {
    if agg_spec.aggregates.len() != 1 {
        return None;
    }
    let AggregateExpr::Sum(agg_expr) = &agg_spec.aggregates[0] else {
        return None;
    };
    let out_dtype = agg_spec.output_schema.fields.last()?.dtype;
    if out_dtype != DataType::Int64 {
        return None;
    }

    // Group-by column names.
    let mut group_cols = Vec::with_capacity(agg_spec.group_by.len());
    for &ord in &agg_spec.group_by {
        let io = agg_spec.inputs.get(ord)?;
        // If `pre` exists, trace passthrough group keys back to their source column name.
        if let Some(pre_k) = pre {
            if let Some(src_name) = trace_pre_passthrough(pre_k, &io.name) {
                group_cols.push(src_name);
            } else {
                group_cols.push(io.name.clone());
            }
        } else {
            group_cols.push(io.name.clone());
        }
    }

    // Trace the SUM input expression.
    let agg_input_col = match agg_expr {
        Expr::Column(c) => c.as_str(),
        _ => return None,
    };

    let val_expr = if let Some(pre_k) = pre {
        if let Some(expr) = trace_pre_agg_expr(pre_k, agg_input_col) {
            expr
        } else {
            AggValueExpr::Column(agg_input_col.to_string())
        }
    } else {
        AggValueExpr::Column(agg_input_col.to_string())
    };

    Some((group_cols, val_expr, out_dtype))
}

#[cfg(not(feature = "cuda-stub"))]
fn trace_pre_passthrough(pre: &KernelSpec, out_name: &str) -> Option<String> {
    let out_idx = pre.outputs.iter().position(|o| o.name == out_name)?;
    let mut reg_col: HashMap<u32, usize> = HashMap::new();
    for op in &pre.ops {
        match op {
            Op::LoadColumn { dst, col_idx, .. } => {
                reg_col.insert(dst.0, *col_idx);
            }
            Op::Store { src, col_idx, .. } if *col_idx == out_idx => {
                let in_idx = *reg_col.get(&src.0)?;
                return Some(pre.inputs.get(in_idx)?.name.clone());
            }
            _ => {}
        }
    }
    None
}

#[cfg(not(feature = "cuda-stub"))]
fn trace_pre_agg_expr(pre: &KernelSpec, out_name: &str) -> Option<AggValueExpr> {
    let out_idx = pre.outputs.iter().position(|o| o.name == out_name)?;
    #[derive(Clone)]
    enum Val {
        Col(String),
        Bin(BinaryOp, String, String),
    }
    let mut regs: HashMap<u32, Val> = HashMap::new();
    for op in &pre.ops {
        match op {
            Op::LoadColumn { dst, col_idx, .. } => {
                regs.insert(dst.0, Val::Col(pre.inputs.get(*col_idx)?.name.clone()));
            }
            Op::Cast { dst, src, .. } => {
                if let Some(v) = regs.get(&src.0).cloned() {
                    regs.insert(dst.0, v);
                }
            }
            Op::Binary {
                dst, op, lhs, rhs, ..
            } => {
                if !matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) {
                    return None;
                }
                if let (Some(Val::Col(l)), Some(Val::Col(r))) = (regs.get(&lhs.0), regs.get(&rhs.0))
                {
                    regs.insert(dst.0, Val::Bin(*op, l.clone(), r.clone()));
                } else {
                    return None;
                }
            }
            Op::Store { src, col_idx, .. } if *col_idx == out_idx => {
                return match regs.get(&src.0)? {
                    Val::Col(c) => Some(AggValueExpr::Column(c.clone())),
                    Val::Bin(op, l, r) => Some(AggValueExpr::Binary {
                        op: *op,
                        lhs: l.clone(),
                        rhs: r.clone(),
                    }),
                };
            }
            _ => {}
        }
    }
    None
}

/// Evaluate a boolean predicate directly on a host `RecordBatch` (plus optional
/// `DictRegistry` `__idx_<col>` columns) without copying any untouched columns.
#[cfg(not(feature = "cuda-stub"))]
fn eval_dim_predicate(
    engine: &Engine,
    table_name: &str,
    batch: &RecordBatch,
    expr: &Expr,
) -> Option<Vec<bool>> {
    let n = batch.num_rows();
    match expr {
        Expr::Binary { left, op, right } => match op {
            BinaryOp::And => {
                let mut l = eval_dim_predicate(engine, table_name, batch, left)?;
                let r = eval_dim_predicate(engine, table_name, batch, right)?;
                for (a, b) in l.iter_mut().zip(r) {
                    *a &= b;
                }
                Some(l)
            }
            BinaryOp::Or => {
                let mut l = eval_dim_predicate(engine, table_name, batch, left)?;
                let r = eval_dim_predicate(engine, table_name, batch, right)?;
                for (a, b) in l.iter_mut().zip(r) {
                    *a |= b;
                }
                Some(l)
            }
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::Lt
            | BinaryOp::LtEq
            | BinaryOp::Gt
            | BinaryOp::GtEq => eval_dim_cmp(engine, table_name, batch, left, *op, right, n),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(not(feature = "cuda-stub"))]
fn eval_dim_cmp(
    engine: &Engine,
    table_name: &str,
    batch: &RecordBatch,
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
    n: usize,
) -> Option<Vec<bool>> {
    let (col_name, cmp_op, lit) = match (left, right) {
        (Expr::Column(c), Expr::Literal(l)) => (c.as_str(), op, l),
        (Expr::Literal(l), Expr::Column(c)) => {
            let flipped = match op {
                BinaryOp::Lt => BinaryOp::Gt,
                BinaryOp::LtEq => BinaryOp::GtEq,
                BinaryOp::Gt => BinaryOp::Lt,
                BinaryOp::GtEq => BinaryOp::LtEq,
                other => other,
            };
            (c.as_str(), flipped, l)
        }
        _ => return None,
    };

    // Synthetic `__idx_<col>` from DictRegistry: resolve 1-based code back to its string
    // literal for Eq/NotEq against the host StringArray (0 is NULL, never matches).
    if let Some(orig_col) = col_name.strip_prefix("__idx_") {
        if !matches!(cmp_op, BinaryOp::Eq | BinaryOp::NotEq) {
            return None;
        }
        let target_i64 = match lit {
            Literal::Int32(v) => i64::from(*v),
            Literal::Int64(v) => *v,
            _ => return None,
        };
        if target_i64 <= 0 {
            return Some(vec![false; n]);
        }
        let target_str = {
            let dict_reg = engine.dict_registry.borrow();
            let dcol = dict_reg.dictionary(table_name, orig_col)?;
            dcol.dictionary().get((target_i64 - 1) as usize)?.clone()
        };
        let col_idx = batch.schema().index_of(orig_col).ok()?;
        let a = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<StringArray>()?;
        let mut out = vec![false; n];
        for (i, o) in out.iter_mut().enumerate() {
            if !a.is_null(i) {
                let eq = a.value(i) == target_str.as_str();
                *o = if cmp_op == BinaryOp::Eq { eq } else { !eq };
            }
        }
        return Some(out);
    }

    let col_idx = batch.schema().index_of(col_name).ok()?;
    let arr = batch.column(col_idx);
    let mut out = vec![false; n];

    match (arr.data_type(), lit) {
        (ArrowDataType::Int32, Literal::Int32(v)) => {
            let a = arr.as_any().downcast_ref::<Int32Array>()?;
            let tv = i64::from(*v);
            for (i, o) in out.iter_mut().enumerate() {
                if !a.is_null(i) {
                    *o = cmp_i64(i64::from(a.value(i)), cmp_op, tv);
                }
            }
            Some(out)
        }
        (ArrowDataType::Int32, Literal::Int64(v)) => {
            let a = arr.as_any().downcast_ref::<Int32Array>()?;
            for (i, o) in out.iter_mut().enumerate() {
                if !a.is_null(i) {
                    *o = cmp_i64(i64::from(a.value(i)), cmp_op, *v);
                }
            }
            Some(out)
        }
        (ArrowDataType::Int64, Literal::Int32(v)) => {
            let a = arr.as_any().downcast_ref::<Int64Array>()?;
            let tv = i64::from(*v);
            for (i, o) in out.iter_mut().enumerate() {
                if !a.is_null(i) {
                    *o = cmp_i64(a.value(i), cmp_op, tv);
                }
            }
            Some(out)
        }
        (ArrowDataType::Int64, Literal::Int64(v)) => {
            let a = arr.as_any().downcast_ref::<Int64Array>()?;
            for (i, o) in out.iter_mut().enumerate() {
                if !a.is_null(i) {
                    *o = cmp_i64(a.value(i), cmp_op, *v);
                }
            }
            Some(out)
        }
        (ArrowDataType::Utf8, Literal::Utf8(s)) => {
            let a = arr.as_any().downcast_ref::<StringArray>()?;
            let sv = s.as_str();
            for (i, o) in out.iter_mut().enumerate() {
                if !a.is_null(i) {
                    let v = a.value(i);
                    *o = match cmp_op {
                        BinaryOp::Eq => v == sv,
                        BinaryOp::NotEq => v != sv,
                        BinaryOp::Lt => v < sv,
                        BinaryOp::LtEq => v <= sv,
                        BinaryOp::Gt => v > sv,
                        BinaryOp::GtEq => v >= sv,
                        _ => false,
                    };
                }
            }
            Some(out)
        }
        _ => None,
    }
}

#[cfg(not(feature = "cuda-stub"))]
#[inline]
fn cmp_i64(a: i64, op: BinaryOp, b: i64) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::NotEq => a != b,
        BinaryOp::Lt => a < b,
        BinaryOp::LtEq => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::GtEq => a >= b,
        _ => false,
    }
}

#[cfg(not(feature = "cuda-stub"))]
enum PayloadDecoder {
    I32(Vec<i32>),
    Utf8(Vec<String>),
}

#[cfg(not(feature = "cuda-stub"))]
struct BuiltDim {
    fact_key_col: String,
    min_key: i32,
    span: i32,
    selectivity: f64,
    /// `None` when filter-only (`u8` bitmap), `Some` when carrying payload (`i32` code, -1 = miss).
    payload_group_idx: Option<usize>,
    /// Device lookup table: either `u8` (filter-only) or `i32` (payload code, -1 = miss).
    dev_u8: Option<GpuVec<u8>>,
    dev_i32: Option<GpuVec<i32>>,
}

#[cfg(not(feature = "cuda-stub"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FactColLayout {
    I32,
    I32NarrowU8(i32),
    I32NarrowU16(i32),
    I64,
}

#[cfg(not(feature = "cuda-stub"))]
fn fact_col_ptr_and_layout(data: &GpuColumnData) -> Option<(CUdeviceptr, FactColLayout)> {
    match data {
        GpuColumnData::I32 {
            values,
            validity: None,
        } => Some((values.device_ptr(), FactColLayout::I32)),
        GpuColumnData::I32Narrow {
            values,
            width: 1,
            min_val,
            validity: None,
            ..
        } => Some((values.device_ptr(), FactColLayout::I32NarrowU8(*min_val))),
        GpuColumnData::I32Narrow {
            values,
            width: 2,
            min_val,
            validity: None,
            ..
        } => Some((values.device_ptr(), FactColLayout::I32NarrowU16(*min_val))),
        GpuColumnData::I64 {
            values,
            validity: None,
        } => Some((values.device_ptr(), FactColLayout::I64)),
        _ => None,
    }
}

#[cfg(not(feature = "cuda-stub"))]
#[derive(Debug, Clone)]
enum FactPredNode {
    And(Box<FactPredNode>, Box<FactPredNode>),
    Or(Box<FactPredNode>, Box<FactPredNode>),
    Cmp {
        col_idx: usize,
        op: BinaryOp,
        lit: i64,
    },
}

#[cfg(not(feature = "cuda-stub"))]
fn lower_fact_pred(
    expr: &Expr,
    fact_cols: &mut Vec<String>,
    col_map: &mut HashMap<String, usize>,
) -> Option<FactPredNode> {
    match expr {
        Expr::Binary { left, op, right } => match op {
            BinaryOp::And => Some(FactPredNode::And(
                Box::new(lower_fact_pred(left, fact_cols, col_map)?),
                Box::new(lower_fact_pred(right, fact_cols, col_map)?),
            )),
            BinaryOp::Or => Some(FactPredNode::Or(
                Box::new(lower_fact_pred(left, fact_cols, col_map)?),
                Box::new(lower_fact_pred(right, fact_cols, col_map)?),
            )),
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::Lt
            | BinaryOp::LtEq
            | BinaryOp::Gt
            | BinaryOp::GtEq => {
                let (col, cmp_op, lit) = match (left.as_ref(), right.as_ref()) {
                    (Expr::Column(c), Expr::Literal(l)) => (c, *op, l),
                    (Expr::Literal(l), Expr::Column(c)) => {
                        let f = match op {
                            BinaryOp::Lt => BinaryOp::Gt,
                            BinaryOp::LtEq => BinaryOp::GtEq,
                            BinaryOp::Gt => BinaryOp::Lt,
                            BinaryOp::GtEq => BinaryOp::LtEq,
                            o => *o,
                        };
                        (c, f, l)
                    }
                    _ => return None,
                };
                let lit_i64 = match *lit {
                    Literal::Int32(v) => i64::from(v),
                    Literal::Int64(v) => v,
                    _ => return None,
                };
                let idx = intern_col(col, fact_cols, col_map);
                Some(FactPredNode::Cmp {
                    col_idx: idx,
                    op: cmp_op,
                    lit: lit_i64,
                })
            }
            _ => None,
        },
        _ => None,
    }
}

#[cfg(not(feature = "cuda-stub"))]
fn intern_col(name: &str, cols: &mut Vec<String>, map: &mut HashMap<String, usize>) -> usize {
    if let Some(&idx) = map.get(name) {
        return idx;
    }
    let idx = cols.len();
    cols.push(name.to_string());
    map.insert(name.to_string(), idx);
    idx
}

#[cfg(not(feature = "cuda-stub"))]
fn execute_star_join_agg_gpu(
    engine: &Engine,
    input: &PhysicalPlan,
    aggregate: &PhysicalPlan,
) -> BoltResult<Option<QueryHandle>> {
    // 1. Inspect inner Aggregate (also unwrap nested AggregateOverInput from
    // `materialize_feeds`, e.g. Q4.1–Q4.3 where `Project[..., (lo_revenue - lo_supplycost) AS __bolt_feed_0]`
    // feeds `Aggregate[SUM(__bolt_feed_0)]`).
    let mut feed_exprs: HashMap<String, Expr> = HashMap::new();
    let agg_node = match aggregate {
        PhysicalPlan::AggregateOverInput {
            input: feed_in,
            aggregate: inner_agg,
            ..
        } => {
            if let PhysicalPlan::Project { exprs, .. } = feed_in.as_ref() {
                for e in exprs {
                    if let Expr::Alias(inner, alias) = e {
                        feed_exprs.insert(alias.clone(), (**inner).clone());
                    }
                }
            }
            inner_agg.as_ref()
        }
        other => other,
    };
    let PhysicalPlan::Aggregate {
        pre,
        aggregate: agg_spec,
        ..
    } = agg_node
    else {
        return Ok(None);
    };
    let Some((group_cols, mut val_expr, _out_dtype)) = extract_sum_agg(pre.as_ref(), agg_spec)
    else {
        return Ok(None);
    };
    // Resolve `__bolt_feed_*` alias from nested materialized feed Project.
    if let AggValueExpr::Column(ref col_name) = val_expr {
        if let Some(feed_e) = feed_exprs.get(col_name) {
            val_expr = match feed_e {
                Expr::Column(c) => AggValueExpr::Column(c.clone()),
                Expr::Binary { left, op, right }
                    if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) =>
                {
                    match (left.as_ref(), right.as_ref()) {
                        (Expr::Column(l), Expr::Column(r)) => AggValueExpr::Binary {
                            op: *op,
                            lhs: l.clone(),
                            rhs: r.clone(),
                        },
                        _ => return Ok(None),
                    }
                }
                _ => return Ok(None),
            };
        }
    }
    if group_cols.len() > 3 {
        return Ok(None);
    }

    // 2. Flatten star join tree.
    let mut leaves = Vec::new();
    let mut edges = Vec::new();
    if !flatten_star_input(input, &mut leaves, &mut edges) || leaves.len() < 2 {
        return Ok(None);
    }
    if edges.len() != leaves.len() - 1 {
        return Ok(None);
    }

    // 3. Require all leaves to be eagerly registered tables with single RecordBatch.
    let mut leaf_batches: Vec<&RecordBatch> = Vec::with_capacity(leaves.len());
    let mut leaf_col_sets: Vec<HashSet<String>> = Vec::with_capacity(leaves.len());
    for leaf in &leaves {
        let Some(batches) = engine.tables.get(&leaf.table) else {
            return Ok(None);
        };
        if batches.len() != 1 {
            return Ok(None);
        }
        let b = &batches[0];
        let set: HashSet<String> = b
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        leaf_batches.push(b);
        leaf_col_sets.push(set);
    }

    // Pick largest leaf as the fact table.
    let Some(fact_idx) = (0..leaves.len()).max_by_key(|&i| leaf_batches[i].num_rows()) else {
        return Ok(None);
    };
    let fact_rows = leaf_batches[fact_idx].num_rows();
    if fact_rows < 10_000 {
        return Ok(None);
    }
    let fact_leaf = &leaves[fact_idx];
    let fact_cols_set = &leaf_col_sets[fact_idx];

    // 4. Verify star topology: every edge connects fact_idx to a distinct dim leaf.
    let mut dim_edges: HashMap<usize, (String, String)> = HashMap::new();
    for (a, b) in &edges {
        let a_fact = fact_cols_set.contains(a);
        let b_fact = fact_cols_set.contains(b);
        if a_fact == b_fact {
            return Ok(None);
        }
        let (fact_key, dim_key) = if a_fact { (a, b) } else { (b, a) };
        let dim_idx = (0..leaves.len())
            .filter(|&i| i != fact_idx && leaf_col_sets[i].contains(dim_key))
            .collect::<Vec<_>>();
        if dim_idx.len() != 1 {
            return Ok(None);
        }
        let di = dim_idx[0];
        if dim_edges
            .insert(di, (fact_key.clone(), dim_key.clone()))
            .is_some()
        {
            return Ok(None);
        }
    }
    if dim_edges.len() != leaves.len() - 1 {
        return Ok(None);
    }

    // 5. Verify aggregate value columns belong to the fact table.
    let mut needed_fact_cols: Vec<String> = Vec::new();
    let mut fact_col_map: HashMap<String, usize> = HashMap::new();
    let agg_expr_indices = match &val_expr {
        AggValueExpr::Column(c) => {
            if !fact_cols_set.contains(c) {
                return Ok(None);
            }
            let idx = intern_col(c, &mut needed_fact_cols, &mut fact_col_map);
            (idx, None)
        }
        AggValueExpr::Binary { op, lhs, rhs } => {
            if !fact_cols_set.contains(lhs) || !fact_cols_set.contains(rhs) {
                return Ok(None);
            }
            let l = intern_col(lhs, &mut needed_fact_cols, &mut fact_col_map);
            let r = intern_col(rhs, &mut needed_fact_cols, &mut fact_col_map);
            (l, Some((*op, r)))
        }
    };

    // Lower fact predicates.
    let mut fact_preds = Vec::with_capacity(fact_leaf.predicates.len());
    for p in &fact_leaf.predicates {
        let Some(node) = lower_fact_pred(p, &mut needed_fact_cols, &mut fact_col_map) else {
            return Ok(None);
        };
        fact_preds.push(node);
    }

    // 6. Map each group-by column to its owning dimension leaf (at most 1 payload per dim).
    let mut dim_payload_col: HashMap<usize, (usize, String)> = HashMap::new();
    for (g_idx, g_col) in group_cols.iter().enumerate() {
        let owners: Vec<usize> = (0..leaves.len())
            .filter(|&i| i != fact_idx && leaf_col_sets[i].contains(g_col))
            .collect();
        if owners.len() != 1 {
            return Ok(None);
        }
        if dim_payload_col
            .insert(owners[0], (g_idx, g_col.clone()))
            .is_some()
        {
            // Two group-by columns from the same dim: fall back for now.
            return Ok(None);
        }
    }

    // 7. Filter each dimension table on host, build compact direct-indexed lookup, upload to VRAM.
    let mut group_decoders: Vec<Option<PayloadDecoder>> =
        (0..group_cols.len()).map(|_| None).collect();
    let mut group_cards: Vec<usize> = vec![1; group_cols.len()];
    let mut built_dims: Vec<BuiltDim> = Vec::with_capacity(dim_edges.len());

    for (&di, (fact_key_col, dim_key_col)) in &dim_edges {
        let leaf = &leaves[di];
        let batch = leaf_batches[di];
        let n_dim = batch.num_rows();
        if n_dim == 0 {
            return Ok(Some(empty_agg_result(agg_spec)?));
        }

        // Evaluate dimension predicates.
        let mut mask: Option<Vec<bool>> = None;
        for pred in &leaf.predicates {
            let Some(m) = eval_dim_predicate(engine, &leaf.table, batch, pred) else {
                return Ok(None);
            };
            match &mut mask {
                None => mask = Some(m),
                Some(prev) => {
                    for (a, b) in prev.iter_mut().zip(m) {
                        *a &= b;
                    }
                }
            }
        }

        // Extract Int32 dimension key column.
        let key_col_idx = match batch.schema().index_of(dim_key_col) {
            Ok(i) => i,
            Err(_) => return Ok(None),
        };
        let Some(key_arr) = batch
            .column(key_col_idx)
            .as_any()
            .downcast_ref::<Int32Array>()
        else {
            return Ok(None);
        };
        if key_arr.null_count() > 0 {
            return Ok(None);
        }

        // Collect surviving row indices and min/max key.
        let mut surviving: Vec<usize> = Vec::new();
        let mut min_k = i32::MAX;
        let mut max_k = i32::MIN;
        match &mask {
            None => {
                surviving.reserve(n_dim);
                for r in 0..n_dim {
                    let k = key_arr.value(r);
                    if k < min_k {
                        min_k = k;
                    }
                    if k > max_k {
                        max_k = k;
                    }
                    surviving.push(r);
                }
            }
            Some(m) => {
                for (r, &keep) in m.iter().enumerate() {
                    if keep {
                        let k = key_arr.value(r);
                        if k < min_k {
                            min_k = k;
                        }
                        if k > max_k {
                            max_k = k;
                        }
                        surviving.push(r);
                    }
                }
            }
        }

        if surviving.is_empty() {
            return Ok(Some(empty_agg_result(agg_spec)?));
        }
        let span_i64 = i64::from(max_k) - i64::from(min_k) + 1;
        if span_i64 <= 0 || span_i64 > MAX_DIRECT_SPAN {
            return Ok(None);
        }
        let span = span_i64 as usize;
        let selectivity = surviving.len() as f64 / n_dim as f64;

        let (payload_group_idx, dev_u8, dev_i32) =
            if let Some((g_idx, payload_col)) = dim_payload_col.get(&di) {
                let p_col_idx = match batch.schema().index_of(payload_col) {
                    Ok(i) => i,
                    Err(_) => return Ok(None),
                };
                let p_arr = batch.column(p_col_idx);
                if p_arr.null_count() > 0 {
                    return Ok(None);
                }
                let mut table = vec![-1i32; span];
                match p_arr.data_type() {
                    ArrowDataType::Int32 => {
                        let pa = p_arr.as_any().downcast_ref::<Int32Array>().unwrap();
                        let mut val_to_code: HashMap<i32, i32> = HashMap::new();
                        let mut code_to_val: Vec<i32> = Vec::new();
                        for &r in &surviving {
                            let slot = (key_arr.value(r) - min_k) as usize;
                            if table[slot] != -1 {
                                return Ok(None); // non-unique dim key
                            }
                            let v = pa.value(r);
                            let code = *val_to_code.entry(v).or_insert_with(|| {
                                let c = code_to_val.len() as i32;
                                code_to_val.push(v);
                                c
                            });
                            table[slot] = code;
                        }
                        group_cards[*g_idx] = code_to_val.len();
                        group_decoders[*g_idx] = Some(PayloadDecoder::I32(code_to_val));
                    }
                    ArrowDataType::Utf8 => {
                        let pa = p_arr.as_any().downcast_ref::<StringArray>().unwrap();
                        let mut val_to_code: HashMap<&str, i32> = HashMap::new();
                        let mut code_to_val: Vec<String> = Vec::new();
                        for &r in &surviving {
                            let slot = (key_arr.value(r) - min_k) as usize;
                            if table[slot] != -1 {
                                return Ok(None); // non-unique dim key
                            }
                            let s = pa.value(r);
                            let code = *val_to_code.entry(s).or_insert_with(|| {
                                let c = code_to_val.len() as i32;
                                code_to_val.push(s.to_string());
                                c
                            });
                            table[slot] = code;
                        }
                        group_cards[*g_idx] = code_to_val.len();
                        group_decoders[*g_idx] = Some(PayloadDecoder::Utf8(code_to_val));
                    }
                    _ => return Ok(None),
                }
                (Some(*g_idx), None, Some(GpuVec::from_slice(&table)?))
            } else {
                let mut table = vec![0u8; span];
                for &r in &surviving {
                    let slot = (key_arr.value(r) - min_k) as usize;
                    if table[slot] != 0 {
                        return Ok(None); // non-unique dim key
                    }
                    table[slot] = 1;
                }
                (None, Some(GpuVec::from_slice(&table)?), None)
            };

        intern_col(fact_key_col, &mut needed_fact_cols, &mut fact_col_map);
        built_dims.push(BuiltDim {
            fact_key_col: fact_key_col.clone(),
            min_key: min_k,
            span: span as i32,
            selectivity,
            payload_group_idx,
            dev_u8,
            dev_i32,
        });
    }

    // Order dimensions most-selective first so the kernel short-circuits early.
    built_dims.sort_by(|a, b| a.selectivity.total_cmp(&b.selectivity));

    // Check total dense group slots.
    let mut total_slots: usize = 1;
    for &c in &group_cards {
        total_slots = match total_slots.checked_mul(c) {
            Some(v) if v <= MAX_GLOBAL_SLOTS => v,
            _ => return Ok(None),
        };
    }

    // 8. Bind resident GPU columns of the fact table (ZERO HtoD copy on warm runs).
    let fact_gt = match engine.ensure_gpu_table(&fact_leaf.table) {
        Ok(gt) => gt,
        Err(BoltError::GpuCapacity(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut fact_ptrs: Vec<CUdeviceptr> = Vec::with_capacity(needed_fact_cols.len());
    let mut fact_layouts: Vec<FactColLayout> = Vec::with_capacity(needed_fact_cols.len());
    for col_name in &needed_fact_cols {
        let Some(gcol) = fact_gt.column(col_name) else {
            return Ok(None);
        };
        let Some((ptr, layout)) = fact_col_ptr_and_layout(&gcol.data) else {
            return Ok(None);
        };
        fact_ptrs.push(ptr);
        fact_layouts.push(layout);
    }

    // 9. Build / fetch cached fused PTX kernel and launch.
    let use_shmem = !group_cols.is_empty() && total_slots <= MAX_SHMEM_SLOTS;
    let dim_specs: Vec<(usize, bool, Option<usize>)> = built_dims
        .iter()
        .map(|d| {
            (
                fact_col_map[&d.fact_key_col],
                d.payload_group_idx.is_some(),
                d.payload_group_idx,
            )
        })
        .collect();

    let cache_key = format!(
        "v1|fl={fact_layouts:?}|fp={fact_preds:?}|d={dim_specs:?}|ae={agg_expr_indices:?}|gc={group_cards:?}|sh={use_shmem}"
    );
    let module =
        crate::exec::module_cache::get_or_build_module("star_join_agg", cache_key, None, || {
            Ok(emit_star_join_agg_ptx(
                &fact_layouts,
                &fact_preds,
                &dim_specs,
                agg_expr_indices,
                &group_cards,
                total_slots,
                use_shmem,
            ))
        })?;
    let func = module.function("bolt_star_join_agg")?;

    let g_sum = GpuVec::<i64>::zeros(total_slots)?;
    let g_cnt = GpuVec::<u64>::zeros(total_slots)?;
    let stream = CudaStream::null_or_default();

    // Kernel parameter layout:
    //   [p_n: u32, p_fact_0..p_fact_{F-1}: u64,
    //    (p_dim_tbl_k: u64, p_dim_min_k: s32, p_dim_span_k: s32) for each dim,
    //    p_out_sum: u64, p_out_cnt: u64]
    let mut n_u32 = u32::try_from(fact_rows)
        .map_err(|_| BoltError::GpuCapacity(format!("star_join_agg: {fact_rows} rows > u32")))?;
    let mut dim_ptrs: Vec<CUdeviceptr> = built_dims
        .iter()
        .map(|d| {
            if let Some(ref v) = d.dev_i32 {
                v.device_ptr()
            } else {
                d.dev_u8.as_ref().unwrap().device_ptr()
            }
        })
        .collect();
    let mut dim_mins: Vec<i32> = built_dims.iter().map(|d| d.min_key).collect();
    let mut dim_spans: Vec<i32> = built_dims.iter().map(|d| d.span).collect();
    let mut out_sum_ptr = g_sum.device_ptr();
    let mut out_cnt_ptr = g_cnt.device_ptr();

    let mut params: Vec<*mut c_void> =
        Vec::with_capacity(3 + fact_ptrs.len() + built_dims.len() * 3);
    params.push(&mut n_u32 as *mut u32 as *mut c_void);
    for p in &mut fact_ptrs {
        params.push(p as *mut CUdeviceptr as *mut c_void);
    }
    for k in 0..built_dims.len() {
        params.push(&mut dim_ptrs[k] as *mut CUdeviceptr as *mut c_void);
        params.push(&mut dim_mins[k] as *mut i32 as *mut c_void);
        params.push(&mut dim_spans[k] as *mut i32 as *mut c_void);
    }
    params.push(&mut out_sum_ptr as *mut CUdeviceptr as *mut c_void);
    params.push(&mut out_cnt_ptr as *mut CUdeviceptr as *mut c_void);

    let grid = n_u32.div_ceil(BLOCK).clamp(1, MAX_GRID);
    cuda_sys::ensure_ctx_current()?;
    unsafe {
        cuda_sys::check(cuda_sys::cuLaunchKernel(
            func.raw(),
            grid,
            1,
            1,
            BLOCK,
            1,
            1,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        ))?;
    }
    stream.synchronize()?;
    crate::metrics::metrics().inc(crate::metrics::Counter::GpuLaunchesTotal);

    // 10. Download only the tiny aggregated result (1..800 rows) and decode.
    let sums = g_sum.to_vec()?;
    let cnts = g_cnt.to_vec()?;

    let batch = build_output_batch(agg_spec, &group_cards, &group_decoders, &sums, &cnts)?;
    Ok(Some(QueryHandle::from_record_batch(batch)))
}

#[cfg(not(feature = "cuda-stub"))]
fn empty_agg_result(agg_spec: &AggregateSpec) -> BoltResult<QueryHandle> {
    let mut fields = Vec::with_capacity(agg_spec.output_schema.fields.len());
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(agg_spec.output_schema.fields.len());
    if agg_spec.group_by.is_empty() {
        // Scalar SUM over 0 rows returns 1 row with NULL.
        let f = &agg_spec.output_schema.fields[0];
        fields.push(ArrowField::new(f.name.clone(), ArrowDataType::Int64, true));
        cols.push(Arc::new(Int64Array::from(vec![None])) as ArrayRef);
    } else {
        for f in &agg_spec.output_schema.fields {
            let dt = crate::exec::schema_convert::plan_dtype_to_arrow(f.dtype)?;
            fields.push(ArrowField::new(f.name.clone(), dt.clone(), true));
            let empty: ArrayRef = match dt {
                ArrowDataType::Int32 => Arc::new(Int32Array::from(Vec::<i32>::new())),
                ArrowDataType::Int64 => Arc::new(Int64Array::from(Vec::<i64>::new())),
                ArrowDataType::Utf8 => Arc::new(StringArray::from(Vec::<&str>::new())),
                _ => arrow_array::new_empty_array(&dt),
            };
            cols.push(empty);
        }
    }
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
        .map_err(|e| BoltError::Other(format!("star_join_agg empty batch: {e}")))?;
    Ok(QueryHandle::from_record_batch(batch))
}

#[cfg(not(feature = "cuda-stub"))]
fn build_output_batch(
    agg_spec: &AggregateSpec,
    group_cards: &[usize],
    decoders: &[Option<PayloadDecoder>],
    sums: &[i64],
    cnts: &[u64],
) -> BoltResult<RecordBatch> {
    let mut fields = Vec::with_capacity(agg_spec.output_schema.fields.len());
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(agg_spec.output_schema.fields.len());

    if group_cards.is_empty() {
        let f = &agg_spec.output_schema.fields[0];
        fields.push(ArrowField::new(f.name.clone(), ArrowDataType::Int64, true));
        let val = if cnts[0] == 0 { None } else { Some(sums[0]) };
        cols.push(Arc::new(Int64Array::from(vec![val])) as ArrayRef);
    } else {
        let n_groups = group_cards.len();
        let active: Vec<usize> = (0..cnts.len()).filter(|&s| cnts[s] > 0).collect();

        // Compute strides for unpacking `slot` into (k0, k1, ...).
        let mut strides = vec![1usize; n_groups];
        for i in (0..n_groups.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * group_cards[i + 1];
        }

        for g in 0..n_groups {
            let f = &agg_spec.output_schema.fields[g];
            let dec = decoders[g].as_ref().unwrap();
            match dec {
                PayloadDecoder::I32(vals) => {
                    let mut v = Vec::with_capacity(active.len());
                    for &s in &active {
                        let code = (s / strides[g]) % group_cards[g];
                        v.push(vals[code]);
                    }
                    fields.push(ArrowField::new(f.name.clone(), ArrowDataType::Int32, true));
                    cols.push(Arc::new(Int32Array::from(v)) as ArrayRef);
                }
                PayloadDecoder::Utf8(vals) => {
                    let mut v: Vec<&str> = Vec::with_capacity(active.len());
                    for &s in &active {
                        let code = (s / strides[g]) % group_cards[g];
                        v.push(vals[code].as_str());
                    }
                    fields.push(ArrowField::new(f.name.clone(), ArrowDataType::Utf8, true));
                    cols.push(Arc::new(StringArray::from(v)) as ArrayRef);
                }
            }
        }

        let agg_f = &agg_spec.output_schema.fields[n_groups];
        fields.push(ArrowField::new(
            agg_f.name.clone(),
            ArrowDataType::Int64,
            true,
        ));
        let out_sums: Vec<i64> = active.iter().map(|&s| sums[s]).collect();
        cols.push(Arc::new(Int64Array::from(out_sums)) as ArrayRef);
    }

    RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
        .map_err(|e| BoltError::Other(format!("star_join_agg output batch: {e}")))
}

/// Emit a single fused PTX kernel for star-join + filter + dense aggregate.
#[cfg(not(feature = "cuda-stub"))]
fn emit_star_join_agg_ptx(
    fact_layouts: &[FactColLayout],
    fact_preds: &[FactPredNode],
    dim_specs: &[(usize, bool, Option<usize>)],
    agg_expr: (usize, Option<(BinaryOp, usize)>),
    group_cards: &[usize],
    total_slots: usize,
    use_shmem: bool,
) -> String {
    let mut p = String::with_capacity(4096);
    p.push_str(".version 7.5\n.target sm_70\n.address_size 64\n\n");
    p.push_str(".visible .entry bolt_star_join_agg(\n    .param .u32 p_n");
    for i in 0..fact_layouts.len() {
        let _ = write!(p, ",\n    .param .u64 p_fact_{i}");
    }
    for k in 0..dim_specs.len() {
        let _ = write!(
            p,
            ",\n    .param .u64 p_dim_tbl_{k},\n    .param .s32 p_dim_min_{k},\n    .param .s32 p_dim_span_{k}"
        );
    }
    p.push_str(",\n    .param .u64 p_out_sum,\n    .param .u64 p_out_cnt\n)\n{\n");

    let n_groups = group_cards.len();
    let is_scalar = n_groups == 0;

    if use_shmem {
        let _ = writeln!(p, "    .shared .align 8 .b64 smem_sum[{total_slots}];");
        let _ = writeln!(p, "    .shared .align 4 .b32 smem_cnt[{total_slots}];");
    } else if is_scalar {
        p.push_str("    .shared .align 8 .b64 smem_sum[256];\n");
        p.push_str("    .shared .align 8 .b64 smem_cnt[256];\n");
    }

    p.push_str("    .reg .pred %p<32>;\n");
    p.push_str("    .reg .b32 %r<64>;\n");
    p.push_str("    .reg .b64 %rd<64>;\n\n");

    // Thread coordinates: %r0 = tid_in_block, %r1 = global_idx, %r2 = stride, %r3 = n
    p.push_str("    mov.u32 %r0, %tid.x;\n");
    p.push_str("    mov.u32 %r4, %ctaid.x;\n");
    p.push_str("    mov.u32 %r5, %ntid.x;\n");
    p.push_str("    mov.u32 %r6, %nctaid.x;\n");
    p.push_str("    mad.lo.u32 %r1, %r4, %r5, %r0;\n");
    p.push_str("    mul.lo.u32 %r2, %r6, %r5;\n");
    p.push_str("    ld.param.u32 %r3, [p_n];\n");

    // Load fact base pointers into %rd10.. and dim pointers into %rd30..
    for i in 0..fact_layouts.len() {
        let r = 10 + i;
        let _ = writeln!(p, "    ld.param.u64 %rd{r}, [p_fact_{i}];");
        let _ = writeln!(p, "    cvta.to.global.u64 %rd{r}, %rd{r};");
    }
    for k in 0..dim_specs.len() {
        let rp = 30 + k;
        let rm = 30 + k * 2;
        let rs = 31 + k * 2;
        let _ = writeln!(p, "    ld.param.u64 %rd{rp}, [p_dim_tbl_{k}];");
        let _ = writeln!(p, "    cvta.to.global.u64 %rd{rp}, %rd{rp};");
        let _ = writeln!(p, "    ld.param.s32 %r{rm}, [p_dim_min_{k}];");
        let _ = writeln!(p, "    ld.param.s32 %r{rs}, [p_dim_span_{k}];");
    }
    p.push_str("    ld.param.u64 %rd50, [p_out_sum];\n");
    p.push_str("    cvta.to.global.u64 %rd50, %rd50;\n");
    p.push_str("    ld.param.u64 %rd51, [p_out_cnt];\n");
    p.push_str("    cvta.to.global.u64 %rd51, %rd51;\n\n");

    // Initialize shared memory or scalar thread-local accumulators.
    if use_shmem {
        p.push_str("    mov.u32 %r7, %r0;\n");
        p.push_str("L_INIT_SH:\n");
        let _ = writeln!(p, "    setp.ge.u32 %p0, %r7, {total_slots};");
        p.push_str("    @%p0 bra L_INIT_DONE;\n");
        p.push_str("    mul.wide.u32 %rd52, %r7, 8;\n");
        p.push_str("    mov.u64 %rd53, smem_sum;\n");
        p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
        p.push_str("    st.shared.u64 [%rd53], 0;\n");
        p.push_str("    mul.wide.u32 %rd52, %r7, 4;\n");
        p.push_str("    mov.u64 %rd53, smem_cnt;\n");
        p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
        p.push_str("    st.shared.u32 [%rd53], 0;\n");
        p.push_str("    add.u32 %r7, %r7, 256;\n");
        p.push_str("    bra L_INIT_SH;\n");
        p.push_str("L_INIT_DONE:\n    bar.sync 0;\n\n");
    } else if is_scalar {
        // %rd56 = local_sum, %rd57 = local_cnt
        p.push_str("    mov.s64 %rd56, 0;\n");
        p.push_str("    mov.u64 %rd57, 0;\n\n");
    }

    // Grid-stride main loop.
    p.push_str("L_LOOP:\n");
    p.push_str("    setp.ge.u32 %p0, %r1, %r3;\n");
    p.push_str("    @%p0 bra L_DONE;\n");

    // 1. Fact predicates (short-circuit to L_NEXT on false).
    let mut next_pred_reg = 2u32;
    for fp in fact_preds {
        emit_fact_pred(
            &mut p,
            fp,
            fact_layouts,
            &mut next_pred_reg,
            1, // destination pred %p1
        );
        p.push_str("    @!%p1 bra L_NEXT;\n");
    }

    // 2. Dimension probes (ordered most-selective first).
    // Group key codes stored in %r50, %r51, %r52.
    for (k, &(fact_col_idx, has_payload, group_idx)) in dim_specs.iter().enumerate() {
        let rm = 30 + k * 2;
        let rs = 31 + k * 2;
        let rp = 30 + k;
        emit_load_fact_i32(&mut p, fact_col_idx, fact_layouts[fact_col_idx], 8); // %r8 = key
        let _ = writeln!(p, "    sub.s32 %r8, %r8, %r{rm};");
        let _ = writeln!(p, "    setp.ge.u32 %p1, %r8, %r{rs};");
        p.push_str("    @%p1 bra L_NEXT;\n");
        if has_payload {
            let g_reg = 50 + group_idx.unwrap();
            p.push_str("    mul.wide.u32 %rd52, %r8, 4;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{rp}, %rd52;");
            let _ = writeln!(p, "    ld.global.s32 %r{g_reg}, [%rd53];");
            let _ = writeln!(p, "    setp.lt.s32 %p1, %r{g_reg}, 0;");
            p.push_str("    @%p1 bra L_NEXT;\n");
        } else {
            p.push_str("    cvt.u64.u32 %rd52, %r8;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{rp}, %rd52;");
            p.push_str("    ld.global.u8 %r9, [%rd53];\n");
            p.push_str("    setp.eq.u32 %p1, %r9, 0;\n");
            p.push_str("    @%p1 bra L_NEXT;\n");
        }
    }

    // 3. Compute aggregate value into %rd54 (i64).
    emit_load_fact_i64(&mut p, agg_expr.0, fact_layouts[agg_expr.0], 54);
    if let Some((op, rhs_idx)) = agg_expr.1 {
        emit_load_fact_i64(&mut p, rhs_idx, fact_layouts[rhs_idx], 55);
        match op {
            BinaryOp::Add => p.push_str("    add.s64 %rd54, %rd54, %rd55;\n"),
            BinaryOp::Sub => p.push_str("    sub.s64 %rd54, %rd54, %rd55;\n"),
            BinaryOp::Mul => p.push_str("    mul.lo.s64 %rd54, %rd54, %rd55;\n"),
            _ => unreachable!(),
        }
    }

    // 4. Accumulate.
    if is_scalar {
        p.push_str("    add.s64 %rd56, %rd56, %rd54;\n");
        p.push_str("    add.u64 %rd57, %rd57, 1;\n");
    } else {
        // Compute dense slot into %r55:
        // slot = k0; for g in 1..n_groups { slot = slot * card[g] + k_g; }
        p.push_str("    mov.u32 %r55, %r50;\n");
        for g in 1..n_groups {
            let card = group_cards[g];
            let g_reg = 50 + g;
            let _ = writeln!(p, "    mad.lo.u32 %r55, %r55, {card}, %r{g_reg};");
        }
        if use_shmem {
            p.push_str("    mul.wide.u32 %rd52, %r55, 8;\n");
            p.push_str("    mov.u64 %rd53, smem_sum;\n");
            p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
            p.push_str("    atom.shared.add.u64 %rd58, [%rd53], %rd54;\n");
            p.push_str("    mul.wide.u32 %rd52, %r55, 4;\n");
            p.push_str("    mov.u64 %rd53, smem_cnt;\n");
            p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
            p.push_str("    atom.shared.add.u32 %r58, [%rd53], 1;\n");
        } else {
            p.push_str("    mul.wide.u32 %rd52, %r55, 8;\n");
            p.push_str("    add.u64 %rd53, %rd50, %rd52;\n");
            p.push_str("    atom.global.add.u64 %rd58, [%rd53], %rd54;\n");
            p.push_str("    add.u64 %rd53, %rd51, %rd52;\n");
            p.push_str("    atom.global.add.u64 %rd58, [%rd53], 1;\n");
        }
    }

    p.push_str("L_NEXT:\n");
    p.push_str("    add.u32 %r1, %r1, %r2;\n");
    p.push_str("    bra L_LOOP;\n\n");

    // 5. Epilogue: reduce / flush shared memory to global output.
    p.push_str("L_DONE:\n");
    if is_scalar {
        // Tree reduction in smem_sum[256] / smem_cnt[256], then 1 global atomic per block.
        p.push_str("    mul.wide.u32 %rd52, %r0, 8;\n");
        p.push_str("    mov.u64 %rd53, smem_sum;\n");
        p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
        p.push_str("    st.shared.u64 [%rd53], %rd56;\n");
        p.push_str("    mov.u64 %rd58, smem_cnt;\n");
        p.push_str("    add.u64 %rd58, %rd58, %rd52;\n");
        p.push_str("    st.shared.u64 [%rd58], %rd57;\n");
        p.push_str("    bar.sync 0;\n");
        for step in [128u32, 64, 32, 16, 8, 4, 2, 1] {
            let _ = writeln!(p, "    setp.lt.u32 %p1, %r0, {step};");
            let _ = writeln!(p, "    @!%p1 bra L_RED_{step};");
            let _ = writeln!(p, "    add.u32 %r7, %r0, {step};");
            p.push_str("    mul.wide.u32 %rd52, %r7, 8;\n");
            p.push_str("    mov.u64 %rd59, smem_sum;\n");
            p.push_str("    add.u64 %rd59, %rd59, %rd52;\n");
            p.push_str("    ld.shared.u64 %rd60, [%rd59];\n");
            p.push_str("    add.s64 %rd56, %rd56, %rd60;\n");
            p.push_str("    st.shared.u64 [%rd53], %rd56;\n");
            p.push_str("    mov.u64 %rd59, smem_cnt;\n");
            p.push_str("    add.u64 %rd59, %rd59, %rd52;\n");
            p.push_str("    ld.shared.u64 %rd60, [%rd59];\n");
            p.push_str("    add.u64 %rd57, %rd57, %rd60;\n");
            p.push_str("    st.shared.u64 [%rd58], %rd57;\n");
            let _ = writeln!(p, "L_RED_{step}:\n    bar.sync 0;");
        }
        p.push_str("    setp.eq.u32 %p1, %r0, 0;\n");
        p.push_str("    @!%p1 ret;\n");
        p.push_str("    setp.eq.u64 %p2, %rd57, 0;\n");
        p.push_str("    @%p2 ret;\n");
        p.push_str("    atom.global.add.u64 %rd60, [%rd50], %rd56;\n");
        p.push_str("    atom.global.add.u64 %rd60, [%rd51], %rd57;\n");
    } else if use_shmem {
        p.push_str("    bar.sync 0;\n");
        p.push_str("    mov.u32 %r7, %r0;\n");
        p.push_str("L_FLUSH:\n");
        let _ = writeln!(p, "    setp.ge.u32 %p0, %r7, {total_slots};");
        p.push_str("    @%p0 ret;\n");
        p.push_str("    mul.wide.u32 %rd52, %r7, 4;\n");
        p.push_str("    mov.u64 %rd53, smem_cnt;\n");
        p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
        p.push_str("    ld.shared.u32 %r8, [%rd53];\n");
        p.push_str("    setp.eq.u32 %p1, %r8, 0;\n");
        p.push_str("    @%p1 bra L_FLUSH_NEXT;\n");
        p.push_str("    mul.wide.u32 %rd52, %r7, 8;\n");
        p.push_str("    mov.u64 %rd53, smem_sum;\n");
        p.push_str("    add.u64 %rd53, %rd53, %rd52;\n");
        p.push_str("    ld.shared.u64 %rd54, [%rd53];\n");
        p.push_str("    add.u64 %rd58, %rd50, %rd52;\n");
        p.push_str("    atom.global.add.u64 %rd60, [%rd58], %rd54;\n");
        p.push_str("    cvt.u64.u32 %rd55, %r8;\n");
        p.push_str("    add.u64 %rd58, %rd51, %rd52;\n");
        p.push_str("    atom.global.add.u64 %rd60, [%rd58], %rd55;\n");
        p.push_str("L_FLUSH_NEXT:\n");
        p.push_str("    add.u32 %r7, %r7, 256;\n");
        p.push_str("    bra L_FLUSH;\n");
    }

    p.push_str("    ret;\n}\n");
    p
}

#[cfg(not(feature = "cuda-stub"))]
fn emit_load_fact_i32(p: &mut String, col_idx: usize, layout: FactColLayout, dst_r: u32) {
    let base = 10 + col_idx;
    match layout {
        FactColLayout::I32 => {
            p.push_str("    mul.wide.u32 %rd52, %r1, 4;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{base}, %rd52;");
            let _ = writeln!(p, "    ld.global.s32 %r{dst_r}, [%rd53];");
        }
        FactColLayout::I32NarrowU8(_) => {
            p.push_str("    cvt.u64.u32 %rd52, %r1;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{base}, %rd52;");
            let _ = writeln!(p, "    ld.global.u8 %r{dst_r}, [%rd53];");
        }
        FactColLayout::I32NarrowU16(_) => {
            p.push_str("    mul.wide.u32 %rd52, %r1, 2;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{base}, %rd52;");
            let _ = writeln!(p, "    ld.global.u16 %r{dst_r}, [%rd53];");
        }
        FactColLayout::I64 => {
            p.push_str("    mul.wide.u32 %rd52, %r1, 8;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{base}, %rd52;");
            p.push_str("    ld.global.s64 %rd59, [%rd53];\n");
            let _ = writeln!(p, "    cvt.s32.s64 %r{dst_r}, %rd59;");
        }
    }
}

#[cfg(not(feature = "cuda-stub"))]
fn emit_load_fact_i64(p: &mut String, col_idx: usize, layout: FactColLayout, dst_rd: u32) {
    let base = 10 + col_idx;
    match layout {
        FactColLayout::I64 => {
            p.push_str("    mul.wide.u32 %rd52, %r1, 8;\n");
            let _ = writeln!(p, "    add.u64 %rd53, %rd{base}, %rd52;");
            let _ = writeln!(p, "    ld.global.s64 %rd{dst_rd}, [%rd53];");
        }
        _ => {
            emit_load_fact_i32(p, col_idx, layout, 8);
            let _ = writeln!(p, "    cvt.s64.s32 %rd{dst_rd}, %r8;");
        }
    }
}

#[cfg(not(feature = "cuda-stub"))]
fn emit_fact_pred(
    p: &mut String,
    node: &FactPredNode,
    fact_layouts: &[FactColLayout],
    next_p: &mut u32,
    dst_p: u32,
) {
    match node {
        FactPredNode::And(l, r) => {
            let pl = *next_p;
            let pr = *next_p + 1;
            *next_p += 2;
            emit_fact_pred(p, l, fact_layouts, next_p, pl);
            emit_fact_pred(p, r, fact_layouts, next_p, pr);
            let _ = writeln!(p, "    and.pred %p{dst_p}, %p{pl}, %p{pr};");
        }
        FactPredNode::Or(l, r) => {
            let pl = *next_p;
            let pr = *next_p + 1;
            *next_p += 2;
            emit_fact_pred(p, l, fact_layouts, next_p, pl);
            emit_fact_pred(p, r, fact_layouts, next_p, pr);
            let _ = writeln!(p, "    or.pred %p{dst_p}, %p{pl}, %p{pr};");
        }
        FactPredNode::Cmp { col_idx, op, lit } => {
            let cmp = match op {
                BinaryOp::Eq => "eq",
                BinaryOp::NotEq => "ne",
                BinaryOp::Lt => "lt",
                BinaryOp::LtEq => "le",
                BinaryOp::Gt => "gt",
                BinaryOp::GtEq => "ge",
                _ => unreachable!(),
            };
            if fact_layouts[*col_idx] == FactColLayout::I64 {
                emit_load_fact_i64(p, *col_idx, FactColLayout::I64, 59);
                let _ = writeln!(p, "    setp.{cmp}.s64 %p{dst_p}, %rd59, {lit};");
            } else {
                emit_load_fact_i32(p, *col_idx, fact_layouts[*col_idx], 8);
                let _ = writeln!(p, "    setp.{cmp}.s32 %p{dst_p}, %r8, {lit};");
            }
        }
    }
}
