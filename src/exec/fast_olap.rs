// SPDX-License-Identifier: Apache-2.0
//! Column-pruned parallel OLAP fast paths for wide analytical tables.
//!
//! Avoids materialising untouched columns of wide tables (e.g. 105-column
//! ClickBench `hits`) on `Filter -> StringProject`, accelerates `COUNT(DISTINCT)`
//! (using `DictRegistry` cardinality when unfiltered or parallel hash
//! partitioning), fuses `Limit(Sort(...))` into parallel Top-K heaps, and
//! executes high-cardinality / `Utf8` `GROUP BY` in parallel across CPU cores
//! without copying unused columns.
//!
//! Every entry point returns `Ok(None)` when a query shape is outside its
//! verified invariants, falling back seamlessly to the general engine path.
//! Set `BOLT_FAST_OLAP=0` to disable all fast paths for parity testing.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

#[derive(Default)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        for &b in bytes {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.write_u32(i as u32);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type AHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;
type AHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

#[inline]
fn fx_map<K, V>() -> AHashMap<K, V> {
    HashMap::with_hasher(BuildHasherDefault::default())
}
#[inline]
fn fx_map_cap<K, V>(cap: usize) -> AHashMap<K, V> {
    HashMap::with_capacity_and_hasher(cap, BuildHasherDefault::default())
}
#[inline]
fn fx_set<K>() -> AHashSet<K> {
    HashSet::with_hasher(BuildHasherDefault::default())
}
#[inline]
fn fx_set_cap<K>(cap: usize) -> AHashSet<K> {
    HashSet::with_capacity_and_hasher(cap, BuildHasherDefault::default())
}
use arrow::compute::take;
use arrow_array::{
    Array, ArrayRef, Date32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt32Array,
};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};

use crate::error::{BoltError, BoltResult};
use crate::exec::engine::{Engine, QueryHandle};
use crate::plan::logical_plan::{
    AggregateExpr, BinaryOp, DataType, Expr, Literal, LogicalPlan, ScalarFnKind, Schema, UnaryOp,
};
use crate::plan::physical_plan::{
    AggregateSpec, KernelSpec, Op, PhysicalPlan, StringProjectOutput,
};

const NUM_PARTS: usize = 16;

#[inline]
fn enabled() -> bool {
    std::env::var("BOLT_FAST_OLAP").map_or(true, |v| v != "0")
}

#[inline]
fn num_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(4)
}

// ---------------------------------------------------------------------------
// Inline row-wise predicate evaluator (zero-copy over referenced columns only)
// ---------------------------------------------------------------------------

enum RowPred<'a> {
    And(Box<RowPred<'a>>, Box<RowPred<'a>>),
    Or(Box<RowPred<'a>>, Box<RowPred<'a>>),
    I32Cmp(&'a Int32Array, BinaryOp, i32),
    I64Cmp(&'a Int64Array, BinaryOp, i64),
    Date32Cmp(&'a Date32Array, BinaryOp, i32),
    Utf8Cmp(&'a StringArray, BinaryOp, String),
    Utf8LikeSubstr(&'a StringArray, String, bool),
    IsNotNull(&'a dyn Array),
}

// SAFETY: Arrow arrays and memchr::memmem::Finder are immutable Sync handles.
unsafe impl Sync for RowPred<'_> {}

impl<'a> RowPred<'a> {
    #[inline]
    fn eval(&self, row: usize) -> bool {
        match self {
            RowPred::And(l, r) => l.eval(row) && r.eval(row),
            RowPred::Or(l, r) => l.eval(row) || r.eval(row),
            RowPred::I32Cmp(a, op, v) => !a.is_null(row) && cmp_ord(a.value(row).cmp(v), *op),
            RowPred::I64Cmp(a, op, v) => !a.is_null(row) && cmp_ord(a.value(row).cmp(v), *op),
            RowPred::Date32Cmp(a, op, v) => !a.is_null(row) && cmp_ord(a.value(row).cmp(v), *op),
            RowPred::Utf8Cmp(a, op, s) => {
                !a.is_null(row) && cmp_ord(a.value(row).cmp(s.as_str()), *op)
            }
            RowPred::Utf8LikeSubstr(a, needle, negated) => {
                if a.is_null(row) {
                    return false;
                }
                let found = a.value(row).contains(needle.as_str());
                if *negated {
                    !found
                } else {
                    found
                }
            }
            RowPred::IsNotNull(a) => !a.is_null(row),
        }
    }
}

#[inline]
fn cmp_ord(o: Ordering, op: BinaryOp) -> bool {
    match op {
        BinaryOp::Eq => o == Ordering::Equal,
        BinaryOp::NotEq => o != Ordering::Equal,
        BinaryOp::Lt => o == Ordering::Less,
        BinaryOp::LtEq => o != Ordering::Greater,
        BinaryOp::Gt => o == Ordering::Greater,
        BinaryOp::GtEq => o != Ordering::Less,
        _ => false,
    }
}

fn compile_pred<'a>(
    engine: &Engine,
    table_name: &str,
    batch: &'a RecordBatch,
    expr: &Expr,
) -> Option<RowPred<'a>> {
    match expr {
        Expr::Unary {
            op: UnaryOp::IsNotNull,
            operand: inner,
        } => {
            let Expr::Column(col) = inner.as_ref() else {
                return None;
            };
            let idx = batch.schema().index_of(col).ok()?;
            Some(RowPred::IsNotNull(batch.column(idx).as_ref()))
        }
        Expr::Like {
            expr,
            pattern,
            negated,
            case_insensitive: false,
            escape: None,
        } => {
            let Expr::Column(col) = expr.as_ref() else {
                return None;
            };
            // Fast path for `%substr%` without wildcards inside `substr`.
            let inner = pattern.strip_prefix('%')?.strip_suffix('%')?;
            if inner.contains('%') || inner.contains('_') {
                return None;
            }
            let idx = batch.schema().index_of(col).ok()?;
            let arr = batch.column(idx).as_any().downcast_ref::<StringArray>()?;
            Some(RowPred::Utf8LikeSubstr(arr, inner.to_string(), *negated))
        }
        Expr::Binary { left, op, right } => match op {
            BinaryOp::And => Some(RowPred::And(
                Box::new(compile_pred(engine, table_name, batch, left)?),
                Box::new(compile_pred(engine, table_name, batch, right)?),
            )),
            BinaryOp::Or => Some(RowPred::Or(
                Box::new(compile_pred(engine, table_name, batch, left)?),
                Box::new(compile_pred(engine, table_name, batch, right)?),
            )),
            BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::Lt
            | BinaryOp::LtEq
            | BinaryOp::Gt
            | BinaryOp::GtEq => {
                let (col, cmp_op, lit) = match (left.as_ref(), right.as_ref()) {
                    (Expr::Column(c), Expr::Literal(l)) => (c.as_str(), *op, l),
                    (Expr::Literal(l), Expr::Column(c)) => {
                        let f = match op {
                            BinaryOp::Lt => BinaryOp::Gt,
                            BinaryOp::LtEq => BinaryOp::GtEq,
                            BinaryOp::Gt => BinaryOp::Lt,
                            BinaryOp::GtEq => BinaryOp::LtEq,
                            o => *o,
                        };
                        (c.as_str(), f, l)
                    }
                    _ => return None,
                };
                if let Some(orig_col) = col.strip_prefix("__idx_") {
                    if !matches!(cmp_op, BinaryOp::Eq | BinaryOp::NotEq) {
                        return None;
                    }
                    let target_i64 = match *lit {
                        Literal::Int32(v) => i64::from(v),
                        Literal::Int64(v) => v,
                        _ => return None,
                    };
                    if target_i64 <= 0 {
                        return None;
                    }
                    let target_str = {
                        let reg = engine.dict_registry.borrow();
                        let dcol = reg.dictionary(table_name, orig_col)?;
                        dcol.dictionary().get((target_i64 - 1) as usize)?.clone()
                    };
                    let idx = batch.schema().index_of(orig_col).ok()?;
                    let arr = batch.column(idx).as_any().downcast_ref::<StringArray>()?;
                    return Some(RowPred::Utf8Cmp(arr, cmp_op, target_str));
                }
                let idx = batch.schema().index_of(col).ok()?;
                let arr = batch.column(idx);
                match (arr.data_type(), lit) {
                    (ArrowDataType::Int32, Literal::Int32(v)) => {
                        Some(RowPred::I32Cmp(arr.as_any().downcast_ref()?, cmp_op, *v))
                    }
                    (ArrowDataType::Int32, Literal::Int64(v)) => Some(RowPred::I32Cmp(
                        arr.as_any().downcast_ref()?,
                        cmp_op,
                        i32::try_from(*v).ok()?,
                    )),
                    (ArrowDataType::Int64, Literal::Int32(v)) => Some(RowPred::I64Cmp(
                        arr.as_any().downcast_ref()?,
                        cmp_op,
                        i64::from(*v),
                    )),
                    (ArrowDataType::Int64, Literal::Int64(v)) => {
                        Some(RowPred::I64Cmp(arr.as_any().downcast_ref()?, cmp_op, *v))
                    }
                    (ArrowDataType::Date32, Literal::Date32(v)) => {
                        Some(RowPred::Date32Cmp(arr.as_any().downcast_ref()?, cmp_op, *v))
                    }
                    (ArrowDataType::Utf8, Literal::Utf8(s)) => Some(RowPred::Utf8Cmp(
                        arr.as_any().downcast_ref()?,
                        cmp_op,
                        s.clone(),
                    )),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn single_batch<'a>(engine: &'a Engine, table: &str) -> Option<&'a RecordBatch> {
    let batches = engine.tables.get(table)?;
    if batches.len() == 1 {
        Some(&batches[0])
    } else {
        None
    }
}

#[inline]
fn hash_bytes(mut bytes: &[u8]) -> u64 {
    const K: u64 = 0x517cc1b727220a95;
    let mut h: u64 = 0xcbf29ce484222325 ^ (bytes.len() as u64);
    while bytes.len() >= 8 {
        let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        bytes = &bytes[8..];
    }
    if bytes.len() >= 4 {
        let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
        h = (h.rotate_left(5) ^ u64::from(w)).wrapping_mul(K);
        bytes = &bytes[4..];
    }
    for &b in bytes {
        h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
    }
    splitmix64(h)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// ---------------------------------------------------------------------------
// 1. Scalar COUNT(DISTINCT col) (Q4, Q5)
// ---------------------------------------------------------------------------

pub(crate) fn try_execute_fast_count_distinct_scalar(
    engine: &Engine,
    input: &PhysicalPlan,
    output_schema: &Schema,
) -> BoltResult<Option<QueryHandle>> {
    if !enabled() {
        return Ok(None);
    }
    let PhysicalPlan::Distinct { input: inner } = input else {
        return Ok(None);
    };

    // Shape A (Q5): Project([col]) -> Filter(col IS NOT NULL) -> StringProject(table)
    // Shape B (Q4): Projection { table, kernel(1 input col, predicate = col IS NOT NULL) }
    let (table_name, col_name): (&str, &str) = match inner.as_ref() {
        PhysicalPlan::Project {
            input: p_in, exprs, ..
        } if exprs.len() == 1 => {
            let col = match &exprs[0] {
                Expr::Column(c) => c.as_str(),
                Expr::Alias(e, _) => match e.as_ref() {
                    Expr::Column(c) => c.as_str(),
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            };
            let PhysicalPlan::Filter {
                input: f_in,
                predicate,
            } = p_in.as_ref()
            else {
                return Ok(None);
            };
            if !matches!(
                predicate,
                Expr::Unary { op: UnaryOp::IsNotNull, operand }
                    if matches!(operand.as_ref(), Expr::Column(c) if c == col)
            ) {
                return Ok(None);
            }
            let PhysicalPlan::StringProject { table, .. } = f_in.as_ref() else {
                return Ok(None);
            };
            (table.as_str(), col)
        }
        PhysicalPlan::Projection {
            table,
            kernel,
            output_schema: proj_schema,
        } if kernel.inputs.len() == 1 && proj_schema.fields.len() == 1 => {
            // Confirm the only predicate is IS NOT NULL (no other filters).
            let has_only_is_not_null = kernel.ops.iter().all(|op| {
                matches!(
                    op,
                    Op::LoadColumn { .. }
                        | Op::Store { .. }
                        | Op::IsNullCheck {
                            want_null: false,
                            ..
                        }
                        | Op::Const { .. }
                )
            });
            if !has_only_is_not_null {
                return Ok(None);
            }
            (table.as_str(), kernel.inputs[0].name.as_str())
        }
        _ => return Ok(None),
    };

    let Some(batch) = single_batch(engine, table_name) else {
        return Ok(None);
    };
    let Ok(col_idx) = batch.schema().index_of(col_name) else {
        return Ok(None);
    };
    let arr = batch.column(col_idx);

    // O(1) dictionary cardinality for Utf8 columns registered in DictRegistry!
    if arr.data_type() == &ArrowDataType::Utf8 {
        let reg = engine.dict_registry.borrow();
        if let Some(dcol) = reg.dictionary(table_name, col_name) {
            if dcol.n_rows() == batch.num_rows() {
                let n_distinct = dcol.dictionary().len();
                let out =
                    crate::exec::engine_support::build_count_rows_batch(n_distinct, output_schema)?;
                return Ok(Some(QueryHandle::from_record_batch(out)));
            }
        }
    }

    // Parallel partitioned hash set for Int64 / Int32.
    let n = batch.num_rows();
    if n < 50_000 {
        return Ok(None);
    }
    let count: usize = match arr.data_type() {
        ArrowDataType::Int64 => {
            let a = arr.as_any().downcast_ref::<Int64Array>().unwrap();
            let vals = a.values();
            let has_nulls = a.null_count() > 0;
            let n_t = num_threads();
            let chunk = n.div_ceil(n_t);
            // Phase 1: scatter into NUM_PARTS buckets per thread.
            let per_thread_buckets: Vec<Vec<Vec<i64>>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_t);
                for t in 0..n_t {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(n);
                    handles.push(s.spawn(move || {
                        let mut buckets: Vec<Vec<i64>> = (0..NUM_PARTS)
                            .map(|_| Vec::with_capacity((hi - lo) / NUM_PARTS + 64))
                            .collect();
                        if !has_nulls {
                            for &v in &vals[lo..hi] {
                                let p = (splitmix64(v as u64) as usize) & (NUM_PARTS - 1);
                                buckets[p].push(v);
                            }
                        } else {
                            for i in lo..hi {
                                if !a.is_null(i) {
                                    let v = a.value(i);
                                    let p = (splitmix64(v as u64) as usize) & (NUM_PARTS - 1);
                                    buckets[p].push(v);
                                }
                            }
                        }
                        buckets
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            // Phase 2: deduplicate each partition in parallel.
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(NUM_PARTS);
                for p in 0..NUM_PARTS {
                    let ptb = &per_thread_buckets;
                    handles.push(s.spawn(move || {
                        let est: usize = ptb.iter().map(|b| b[p].len()).sum();
                        let mut set: AHashSet<i64> = fx_set_cap(est / 2 + 16);
                        for b in ptb {
                            for &v in &b[p] {
                                set.insert(v);
                            }
                        }
                        set.len()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            })
        }
        ArrowDataType::Int32 => {
            let a = arr.as_any().downcast_ref::<Int32Array>().unwrap();
            let vals = a.values();
            let has_nulls = a.null_count() > 0;
            let n_t = num_threads();
            let chunk = n.div_ceil(n_t);
            let per_thread_buckets: Vec<Vec<Vec<i32>>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_t);
                for t in 0..n_t {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(n);
                    handles.push(s.spawn(move || {
                        let mut buckets: Vec<Vec<i32>> = (0..NUM_PARTS)
                            .map(|_| Vec::with_capacity((hi - lo) / NUM_PARTS + 64))
                            .collect();
                        if !has_nulls {
                            for &v in &vals[lo..hi] {
                                let p = (splitmix64(v as u64) as usize) & (NUM_PARTS - 1);
                                buckets[p].push(v);
                            }
                        } else {
                            for i in lo..hi {
                                if !a.is_null(i) {
                                    let v = a.value(i);
                                    let p = (splitmix64(v as u64) as usize) & (NUM_PARTS - 1);
                                    buckets[p].push(v);
                                }
                            }
                        }
                        buckets
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(NUM_PARTS);
                for p in 0..NUM_PARTS {
                    let ptb = &per_thread_buckets;
                    handles.push(s.spawn(move || {
                        let est: usize = ptb.iter().map(|b| b[p].len()).sum();
                        let mut set: AHashSet<i32> = fx_set_cap(est / 2 + 16);
                        for b in ptb {
                            for &v in &b[p] {
                                set.insert(v);
                            }
                        }
                        set.len()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            })
        }
        _ => return Ok(None),
    };

    let out = crate::exec::engine_support::build_count_rows_batch(count, output_schema)?;
    Ok(Some(QueryHandle::from_record_batch(out)))
}

// ---------------------------------------------------------------------------
// 2. Grouped COUNT(DISTINCT) (Q8, Q10, Q11, Q13)
// ---------------------------------------------------------------------------

pub(crate) fn try_execute_fast_count_distinct_groupby(
    engine: &Engine,
    cd: &crate::plan::sql_frontend::CountDistinctGroupByPlan,
) -> BoltResult<Option<RecordBatch>> {
    if !enabled() {
        return Ok(None);
    }
    // Extract `Project([g0, ..., distinct_col]) -> [Filter(pred)] -> Scan(table)`.
    let LogicalPlan::Project {
        input: proj_in,
        exprs,
    } = &cd.base
    else {
        return Ok(None);
    };
    let n_keys = cd.group_key_names.len();
    if n_keys == 0 || n_keys > 2 || exprs.len() != n_keys + 1 {
        return Ok(None);
    }
    let mut col_names = Vec::with_capacity(exprs.len());
    for e in exprs {
        let mut cur = e;
        while let Expr::Alias(inner, _) = cur {
            cur = inner.as_ref();
        }
        let Expr::Column(c) = cur else {
            return Ok(None);
        };
        col_names.push(c.as_str());
    }
    let (table_name, pred_expr) = match proj_in.as_ref() {
        LogicalPlan::Scan { table, .. } => (table.as_str(), None),
        LogicalPlan::Filter { input, predicate } => match input.as_ref() {
            LogicalPlan::Scan { table, .. } => (table.as_str(), Some(predicate)),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };

    let Some(batch) = single_batch(engine, table_name) else {
        return Ok(None);
    };
    let n = batch.num_rows();
    if n < 50_000 {
        return Ok(None);
    }

    let pred = match pred_expr {
        Some(e) => match compile_pred(engine, table_name, batch, e) {
            Some(p) => Some(p),
            None => return Ok(None),
        },
        None => None,
    };

    // Distinct column must be Int64 (e.g. UserID).
    let d_idx = match batch.schema().index_of(col_names[n_keys]) {
        Ok(i) => i,
        Err(_) => return Ok(None),
    };
    let Some(d_arr) = batch.column(d_idx).as_any().downcast_ref::<Int64Array>() else {
        return Ok(None);
    };
    let d_has_nulls = d_arr.null_count() > 0;

    // Resolve group key columns (Int32, Int64, or Utf8).
    enum KeyCol<'a> {
        I32(&'a Int32Array),
        I64(&'a Int64Array),
        Utf8(&'a StringArray),
    }
    let mut key_cols = Vec::with_capacity(n_keys);
    for &kn in &col_names[..n_keys] {
        let idx = match batch.schema().index_of(kn) {
            Ok(i) => i,
            Err(_) => return Ok(None),
        };
        let a = batch.column(idx);
        if a.null_count() > 0 {
            return Ok(None);
        }
        match a.data_type() {
            ArrowDataType::Int32 => key_cols.push(KeyCol::I32(a.as_any().downcast_ref().unwrap())),
            ArrowDataType::Int64 => key_cols.push(KeyCol::I64(a.as_any().downcast_ref().unwrap())),
            ArrowDataType::Utf8 => key_cols.push(KeyCol::Utf8(a.as_any().downcast_ref().unwrap())),
            _ => return Ok(None),
        }
    }

    // Parallel partition by hash of group key so each partition owns disjoint groups!
    let n_t = num_threads();
    let chunk = n.div_ceil(n_t);

    #[derive(Hash, PartialEq, Eq, Clone)]
    enum GKey<'a> {
        I32(i32),
        I64(i64),
        Str(&'a str),
        I32Str(i32, &'a str),
        I64Str(i64, &'a str),
        I32I32(i32, i32),
    }

    // Partition `(row_idx, distinct_val)` by hash of group key (stores only u32 + i64 = 12 bytes!).
    let per_thread: Vec<Vec<Vec<(u32, i64)>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_t);
        for t in 0..n_t {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n);
            let pred_ref = pred.as_ref();
            let kc = &key_cols;
            handles.push(s.spawn(move || {
                let mut buckets: Vec<Vec<(u32, i64)>> =
                    (0..NUM_PARTS).map(|_| Vec::new()).collect();
                let d_vals = d_arr.values();
                for r in lo..hi {
                    if let Some(p) = pred_ref {
                        if !p.eval(r) {
                            continue;
                        }
                    }
                    if d_has_nulls && d_arr.is_null(r) {
                        continue;
                    }
                    let dv = d_vals[r];
                    let h = match kc.as_slice() {
                        [KeyCol::I32(a)] => splitmix64(a.value(r) as u64),
                        [KeyCol::I64(a)] => splitmix64(a.value(r) as u64),
                        [KeyCol::Utf8(a)] => hash_bytes(a.value(r).as_bytes()),
                        [KeyCol::I32(a), KeyCol::Utf8(b)] => {
                            let h1 = splitmix64(a.value(r) as u64);
                            let h2 = hash_bytes(b.value(r).as_bytes());
                            h1 ^ h2.rotate_left(17)
                        }
                        [KeyCol::I64(a), KeyCol::Utf8(b)] => {
                            let h1 = splitmix64(a.value(r) as u64);
                            let h2 = hash_bytes(b.value(r).as_bytes());
                            h1 ^ h2.rotate_left(17)
                        }
                        [KeyCol::I32(a), KeyCol::I32(b)] => {
                            splitmix64(((a.value(r) as u64) << 32) | (b.value(r) as u32 as u64))
                        }
                        _ => 0,
                    };
                    let part = (h as usize) & (NUM_PARTS - 1);
                    buckets[part].push((r as u32, dv));
                }
                buckets
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Reduce each partition in parallel: AHashMap<GKey, AHashSet<i64>>.
    let part_results: Vec<Vec<(u32, i64)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(NUM_PARTS);
        for p in 0..NUM_PARTS {
            let pt = &per_thread;
            let kc = &key_cols;
            handles.push(s.spawn(move || {
                // Map group key -> (representative row_idx, distinct set)
                let mut map: AHashMap<GKey<'_>, (u32, AHashSet<i64>)> = fx_map();
                for tb in pt {
                    for &(r_u32, dv) in &tb[p] {
                        let r = r_u32 as usize;
                        let gk = match kc.as_slice() {
                            [KeyCol::I32(a)] => GKey::I32(a.value(r)),
                            [KeyCol::I64(a)] => GKey::I64(a.value(r)),
                            [KeyCol::Utf8(a)] => GKey::Str(a.value(r)),
                            [KeyCol::I32(a), KeyCol::Utf8(b)] => {
                                GKey::I32Str(a.value(r), b.value(r))
                            }
                            [KeyCol::I64(a), KeyCol::Utf8(b)] => {
                                GKey::I64Str(a.value(r), b.value(r))
                            }
                            [KeyCol::I32(a), KeyCol::I32(b)] => {
                                GKey::I32I32(a.value(r), b.value(r))
                            }
                            _ => unreachable!(),
                        };
                        map.entry(gk)
                            .or_insert_with(|| (r_u32, fx_set()))
                            .1
                            .insert(dv);
                    }
                }
                map.into_values()
                    .map(|(rep, set)| (rep, set.len() as i64))
                    .collect::<Vec<_>>()
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_groups: usize = part_results.iter().map(Vec::len).sum();
    let mut rep_rows: Vec<u32> = Vec::with_capacity(total_groups);
    let mut counts: Vec<i64> = Vec::with_capacity(total_groups);
    for pr in part_results {
        for (r, c) in pr {
            rep_rows.push(r);
            counts.push(c);
        }
    }

    let idx_arr = UInt32Array::from(rep_rows);
    let mut fields = Vec::with_capacity(n_keys + 1);
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(n_keys + 1);
    for (k, f) in cd.result_schema.fields[..n_keys].iter().enumerate() {
        let src = batch.column(batch.schema().index_of(col_names[k]).unwrap());
        let taken = take(src.as_ref(), &idx_arr, None)
            .map_err(|e| BoltError::Other(format!("fast_count_distinct take: {e}")))?;
        fields.push(ArrowField::new(
            f.name.clone(),
            taken.data_type().clone(),
            true,
        ));
        cols.push(taken);
    }
    let cnt_f = &cd.result_schema.fields[n_keys];
    fields.push(ArrowField::new(
        cnt_f.name.clone(),
        ArrowDataType::Int64,
        false,
    ));
    cols.push(Arc::new(Int64Array::from(counts)));

    let out = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
        .map_err(|e| BoltError::Other(format!("fast_count_distinct batch: {e}")))?;
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// 3. Fused Top-K (`Limit(Sort(...))`) (Q23, Q24, Q25, Q26 + Q31, Q32, Q35)
// ---------------------------------------------------------------------------

#[derive(Clone, Eq, PartialEq)]
struct TopKEntry {
    /// Stored as `(k0, k1, row_idx)` where `k0`/`k1` are sort-order comparable.
    key: SortKeyVal,
    row: u32,
    descending: bool,
}

#[derive(Clone, Eq, PartialEq)]
enum SortKeyVal {
    I64(i64),
    I32(i32),
    Str(String),
    I64Str(i64, String),
}

impl Ord for SortKeyVal {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (SortKeyVal::I64(a), SortKeyVal::I64(b)) => a.cmp(b),
            (SortKeyVal::I32(a), SortKeyVal::I32(b)) => a.cmp(b),
            (SortKeyVal::Str(a), SortKeyVal::Str(b)) => a.cmp(b),
            (SortKeyVal::I64Str(a1, a2), SortKeyVal::I64Str(b1, b2)) => {
                a1.cmp(b1).then_with(|| a2.cmp(b2))
            }
            _ => Ordering::Equal,
        }
    }
}
impl PartialOrd for SortKeyVal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Max-heap keeps the *worst* element of the current top-K at the root so we
/// can pop it when a better row arrives.
impl Ord for TopKEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        let c = self.key.cmp(&other.key);
        let directed = if self.descending { c.reverse() } else { c };
        directed.then_with(|| self.row.cmp(&other.row))
    }
}
impl PartialOrd for TopKEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Extract timestamp/i64 value at row `r` from Int64 or Timestamp array.
enum I64Like<'a> {
    I64(&'a Int64Array),
    TsNs(&'a TimestampNanosecondArray),
    TsUs(&'a TimestampMicrosecondArray),
    TsMs(&'a TimestampMillisecondArray),
    TsS(&'a TimestampSecondArray),
}
impl I64Like<'_> {
    #[inline]
    fn value(&self, r: usize) -> i64 {
        match self {
            I64Like::I64(a) => a.value(r),
            I64Like::TsNs(a) => a.value(r),
            I64Like::TsUs(a) => a.value(r),
            I64Like::TsMs(a) => a.value(r),
            I64Like::TsS(a) => a.value(r),
        }
    }
    #[inline]
    fn null_count(&self) -> usize {
        match self {
            I64Like::I64(a) => a.null_count(),
            I64Like::TsNs(a) => a.null_count(),
            I64Like::TsUs(a) => a.null_count(),
            I64Like::TsMs(a) => a.null_count(),
            I64Like::TsS(a) => a.null_count(),
        }
    }
}

fn as_i64_like(arr: &dyn Array) -> Option<I64Like<'_>> {
    match arr.data_type() {
        ArrowDataType::Int64 => Some(I64Like::I64(arr.as_any().downcast_ref()?)),
        ArrowDataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            Some(I64Like::TsNs(arr.as_any().downcast_ref()?))
        }
        ArrowDataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            Some(I64Like::TsUs(arr.as_any().downcast_ref()?))
        }
        ArrowDataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            Some(I64Like::TsMs(arr.as_any().downcast_ref()?))
        }
        ArrowDataType::Timestamp(arrow_schema::TimeUnit::Second, _) => {
            Some(I64Like::TsS(arr.as_any().downcast_ref()?))
        }
        _ => None,
    }
}

pub(crate) fn try_execute_fast_top_k(
    engine: &Engine,
    input: &PhysicalPlan,
    limit: usize,
    offset: usize,
) -> BoltResult<Option<QueryHandle>> {
    if !enabled() || limit == 0 {
        return Ok(None);
    }
    let k_total = match limit.checked_add(offset) {
        Some(v) if v > 0 && v <= 4096 => v,
        _ => return Ok(None),
    };

    // Unordered `Limit(AggregateOverInput)` (Q17): find first `limit` distinct
    // `(Int64, Utf8)` groups, then count their exact occurrences in parallel.
    if offset == 0 && limit <= 64 {
        if let PhysicalPlan::AggregateOverInput {
            input: agg_in,
            aggregate,
            ..
        } = input
        {
            if let Some(res) = try_fast_unordered_limit_groupby(engine, agg_in, aggregate, limit)? {
                return Ok(Some(res));
            }
        }
    }

    // Unwrap optional outer column-only Project above Sort.
    let (outer_proj, sort_node): (Option<(&[Expr], &Schema)>, &PhysicalPlan) = match input {
        PhysicalPlan::Project {
            input: s_in,
            exprs,
            output_schema,
        } => {
            let all_cols = exprs.iter().all(|e| {
                let mut cur = e;
                while let Expr::Alias(inner, _) = cur {
                    cur = inner;
                }
                matches!(cur, Expr::Column(_))
            });
            if !all_cols {
                return Ok(None);
            }
            (Some((exprs.as_slice(), output_schema)), s_in.as_ref())
        }
        other => (None, other),
    };

    let PhysicalPlan::Sort {
        input: sort_in,
        sort_exprs,
    } = sort_node
    else {
        return Ok(None);
    };
    if sort_exprs.is_empty() || sort_exprs.len() > 2 {
        return Ok(None);
    }
    // All sort exprs must be bare columns with same direction (for 2-key).
    let mut sort_cols = Vec::with_capacity(sort_exprs.len());
    let descending = sort_exprs[0].descending;
    for se in sort_exprs {
        if se.descending != descending {
            return Ok(None);
        }
        let Expr::Column(c) = &se.expr else {
            return Ok(None);
        };
        sort_cols.push(c.as_str());
    }

    // Try direct single-table Top-K scan: `[Project] -> [Filter|StringLikeFilter] -> StringProject(table)` (Q23–Q26).
    if let Some((table_name, pred_spec)) = unwrap_direct_scan_for_topk(sort_in) {
        if let Some(batch) = single_batch(engine, table_name) {
            if batch.num_rows() >= 50_000 {
                if let Some(res) = run_direct_topk(
                    engine, table_name, batch, pred_spec, &sort_cols, descending, k_total, offset,
                    outer_proj, sort_in,
                )? {
                    return Ok(Some(QueryHandle::from_record_batch(res)));
                }
            }
        }
    }

    // Fused `Limit(Sort([Project] -> AggregateOverInput))` over a dict-encoded
    // Utf8 `GROUP BY` + `COUNT(*)` (Q12, Q33): run the GPU dict histogram and
    // decode ONLY the winning Top-K strings (skips materialising ~1M strings).
    #[cfg(not(feature = "cuda-stub"))]
    if sort_cols.len() == 1 {
        if let Some(res) = try_fast_topk_gpu_dict_count_star(
            engine,
            sort_in,
            sort_cols[0],
            descending,
            k_total,
            offset,
            outer_proj,
        )? {
            return Ok(Some(res));
        }
    }

    // General Top-K over any large materialized child (e.g. Q31, Q32, Q35 `Sort` over 5M-row GROUP BY!).
    if sort_cols.len() == 1 {
        let child = engine.execute(sort_in)?.into_record_batch();
        if child.num_rows() > 16_384 {
            if let Ok(sc_idx) = child.schema().index_of(sort_cols[0]) {
                let col = child.column(sc_idx);
                if col.null_count() == 0 {
                    let indices_opt: Option<Vec<u32>> = if let Some(a) = as_i64_like(col.as_ref()) {
                        let mut heap: BinaryHeap<TopKEntry> =
                            BinaryHeap::with_capacity(k_total + 1);
                        for r in 0..child.num_rows() {
                            let entry = TopKEntry {
                                key: SortKeyVal::I64(a.value(r)),
                                row: r as u32,
                                descending,
                            };
                            if heap.len() < k_total {
                                heap.push(entry);
                            } else if entry < *heap.peek().unwrap() {
                                heap.pop();
                                heap.push(entry);
                            }
                        }
                        let mut v: Vec<TopKEntry> = heap.into_vec();
                        v.sort();
                        Some(v.into_iter().skip(offset).map(|e| e.row).collect())
                    } else if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
                        let mut heap: BinaryHeap<TopKEntry> =
                            BinaryHeap::with_capacity(k_total + 1);
                        for r in 0..child.num_rows() {
                            let entry = TopKEntry {
                                key: SortKeyVal::I32(a.value(r)),
                                row: r as u32,
                                descending,
                            };
                            if heap.len() < k_total {
                                heap.push(entry);
                            } else if entry < *heap.peek().unwrap() {
                                heap.pop();
                                heap.push(entry);
                            }
                        }
                        let mut v: Vec<TopKEntry> = heap.into_vec();
                        v.sort();
                        Some(v.into_iter().skip(offset).map(|e| e.row).collect())
                    } else {
                        None
                    };
                    if let Some(idxs) = indices_opt {
                        let idx_arr = UInt32Array::from(idxs);
                        let mut out_cols: Vec<ArrayRef> = Vec::with_capacity(child.num_columns());
                        for c in child.columns() {
                            out_cols.push(
                                take(c.as_ref(), &idx_arr, None).map_err(|e| {
                                    BoltError::Other(format!("fast_topk take: {e}"))
                                })?,
                            );
                        }
                        let taken = RecordBatch::try_new(child.schema(), out_cols)
                            .map_err(|e| BoltError::Other(format!("fast_topk batch: {e}")))?;
                        let final_batch = apply_outer_col_proj(taken, outer_proj)?;
                        return Ok(Some(QueryHandle::from_record_batch(final_batch)));
                    }
                }
            }
        }
        // Child was already executed; fall back to normal sort + limit on it.
        let sorted =
            crate::exec::sort::execute_sort(QueryHandle::from_record_batch(child), sort_exprs)?;
        let projected = apply_outer_col_proj(sorted.into_record_batch(), outer_proj)?;
        return crate::exec::limit::execute_limit(
            QueryHandle::from_record_batch(projected),
            limit,
            offset,
        )
        .map(Some);
    }

    Ok(None)
}

enum TopKPred<'a> {
    Expr(&'a Expr),
    LikeContains {
        col: &'a str,
        needle: &'a [u8],
        negated: bool,
    },
}

fn unwrap_direct_scan_for_topk(plan: &PhysicalPlan) -> Option<(&str, Option<TopKPred<'_>>)> {
    let mid = match plan {
        PhysicalPlan::Project { input, exprs, .. } => {
            let all_cols = exprs.iter().all(|e| {
                let mut cur = e;
                while let Expr::Alias(inner, _) = cur {
                    cur = inner;
                }
                matches!(cur, Expr::Column(_))
            });
            if !all_cols {
                return None;
            }
            input.as_ref()
        }
        other => other,
    };
    let (sp, pred) = match mid {
        PhysicalPlan::Filter { input, predicate } => {
            (input.as_ref(), Some(TopKPred::Expr(predicate)))
        }
        PhysicalPlan::StringLikeFilter {
            input,
            column,
            literal,
            mode: crate::jit::string_kernel::LikeMode::Contains,
            negated,
            ..
        } => (
            input.as_ref(),
            Some(TopKPred::LikeContains {
                col: column.as_str(),
                needle: literal.as_slice(),
                negated: *negated,
            }),
        ),
        other => (other, None),
    };
    match sp {
        PhysicalPlan::StringProject { table, outputs, .. } => {
            let all_pass = outputs
                .iter()
                .all(|o| matches!(o, StringProjectOutput::Passthrough { .. }));
            if all_pass {
                Some((table.as_str(), pred))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_direct_topk(
    engine: &Engine,
    table_name: &str,
    batch: &RecordBatch,
    pred_spec: Option<TopKPred<'_>>,
    sort_cols: &[&str],
    descending: bool,
    k_total: usize,
    offset: usize,
    outer_proj: Option<(&[Expr], &Schema)>,
    sort_in: &PhysicalPlan,
) -> BoltResult<Option<RecordBatch>> {
    let pred = match pred_spec {
        Some(TopKPred::Expr(e)) => match compile_pred(engine, table_name, batch, e) {
            Some(p) => Some(p),
            None => return Ok(None),
        },
        Some(TopKPred::LikeContains {
            col,
            needle,
            negated,
        }) => {
            let Ok(needle_str) = std::str::from_utf8(needle) else {
                return Ok(None);
            };
            let Ok(idx) = batch.schema().index_of(col) else {
                return Ok(None);
            };
            let Some(arr) = batch.column(idx).as_any().downcast_ref::<StringArray>() else {
                return Ok(None);
            };
            Some(RowPred::Utf8LikeSubstr(
                arr,
                needle_str.to_string(),
                negated,
            ))
        }
        None => None,
    };
    let n = batch.num_rows();
    let n_t = num_threads();
    let chunk = n.div_ceil(n_t);

    // Resolve sort key column(s).
    let winning_rows: Option<Vec<u32>> = match sort_cols {
        [c0] => {
            let Ok(i0) = batch.schema().index_of(c0) else {
                return Ok(None);
            };
            let arr0 = batch.column(i0);
            if let Some(a0) = as_i64_like(arr0.as_ref()) {
                if a0.null_count() > 0 {
                    return Ok(None);
                }
                let heaps: Vec<Vec<TopKEntry>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_t);
                    for t in 0..n_t {
                        let lo = t * chunk;
                        let hi = ((t + 1) * chunk).min(n);
                        let p_ref = pred.as_ref();
                        let a_ref = &a0;
                        handles.push(s.spawn(move || {
                            let mut h: BinaryHeap<TopKEntry> =
                                BinaryHeap::with_capacity(k_total + 1);
                            for r in lo..hi {
                                if let Some(p) = p_ref {
                                    if !p.eval(r) {
                                        continue;
                                    }
                                }
                                let v = a_ref.value(r);
                                if h.len() < k_total {
                                    h.push(TopKEntry {
                                        key: SortKeyVal::I64(v),
                                        row: r as u32,
                                        descending,
                                    });
                                } else {
                                    let worst = h.peek().unwrap();
                                    let better = match (&worst.key, descending) {
                                        (SortKeyVal::I64(wv), false) => v < *wv,
                                        (SortKeyVal::I64(wv), true) => v > *wv,
                                        _ => false,
                                    };
                                    if better {
                                        h.pop();
                                        h.push(TopKEntry {
                                            key: SortKeyVal::I64(v),
                                            row: r as u32,
                                            descending,
                                        });
                                    }
                                }
                            }
                            h.into_vec()
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut merged: Vec<TopKEntry> = heaps.into_iter().flatten().collect();
                merged.sort();
                Some(
                    merged
                        .into_iter()
                        .take(k_total)
                        .skip(offset)
                        .map(|e| e.row)
                        .collect(),
                )
            } else if let Some(a0) = arr0.as_any().downcast_ref::<StringArray>() {
                if a0.null_count() > 0 {
                    return Ok(None);
                }
                let heaps: Vec<Vec<TopKEntry>> = std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(n_t);
                    for t in 0..n_t {
                        let lo = t * chunk;
                        let hi = ((t + 1) * chunk).min(n);
                        let p_ref = pred.as_ref();
                        handles.push(s.spawn(move || {
                            let mut h: BinaryHeap<TopKEntry> =
                                BinaryHeap::with_capacity(k_total + 1);
                            for r in lo..hi {
                                if let Some(p) = p_ref {
                                    if !p.eval(r) {
                                        continue;
                                    }
                                }
                                let v = a0.value(r);
                                if h.len() < k_total {
                                    h.push(TopKEntry {
                                        key: SortKeyVal::Str(v.to_string()),
                                        row: r as u32,
                                        descending,
                                    });
                                } else {
                                    let worst = h.peek().unwrap();
                                    let better = match (&worst.key, descending) {
                                        (SortKeyVal::Str(wv), false) => v < wv.as_str(),
                                        (SortKeyVal::Str(wv), true) => v > wv.as_str(),
                                        _ => false,
                                    };
                                    if better {
                                        h.pop();
                                        h.push(TopKEntry {
                                            key: SortKeyVal::Str(v.to_string()),
                                            row: r as u32,
                                            descending,
                                        });
                                    }
                                }
                            }
                            h.into_vec()
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut merged: Vec<TopKEntry> = heaps.into_iter().flatten().collect();
                merged.sort();
                Some(
                    merged
                        .into_iter()
                        .take(k_total)
                        .skip(offset)
                        .map(|e| e.row)
                        .collect(),
                )
            } else {
                None
            }
        }
        [c0, c1] => {
            let (Ok(i0), Ok(i1)) = (batch.schema().index_of(c0), batch.schema().index_of(c1))
            else {
                return Ok(None);
            };
            let (Some(a0), Some(a1)) = (
                as_i64_like(batch.column(i0).as_ref()),
                batch.column(i1).as_any().downcast_ref::<StringArray>(),
            ) else {
                return Ok(None);
            };
            if a0.null_count() > 0 || a1.null_count() > 0 {
                return Ok(None);
            }
            let heaps: Vec<Vec<TopKEntry>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_t);
                for t in 0..n_t {
                    let lo = t * chunk;
                    let hi = ((t + 1) * chunk).min(n);
                    let p_ref = pred.as_ref();
                    let a0_ref = &a0;
                    handles.push(s.spawn(move || {
                        let mut h: BinaryHeap<TopKEntry> = BinaryHeap::with_capacity(k_total + 1);
                        for r in lo..hi {
                            if let Some(p) = p_ref {
                                if !p.eval(r) {
                                    continue;
                                }
                            }
                            let v0 = a0_ref.value(r);
                            if h.len() < k_total {
                                h.push(TopKEntry {
                                    key: SortKeyVal::I64Str(v0, a1.value(r).to_string()),
                                    row: r as u32,
                                    descending,
                                });
                            } else {
                                let worst = h.peek().unwrap();
                                let better = match (&worst.key, descending) {
                                    (SortKeyVal::I64Str(w0, w1), false) => {
                                        v0 < *w0 || (v0 == *w0 && a1.value(r) < w1.as_str())
                                    }
                                    (SortKeyVal::I64Str(w0, w1), true) => {
                                        v0 > *w0 || (v0 == *w0 && a1.value(r) > w1.as_str())
                                    }
                                    _ => false,
                                };
                                if better {
                                    h.pop();
                                    h.push(TopKEntry {
                                        key: SortKeyVal::I64Str(v0, a1.value(r).to_string()),
                                        row: r as u32,
                                        descending,
                                    });
                                }
                            }
                        }
                        h.into_vec()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut merged: Vec<TopKEntry> = heaps.into_iter().flatten().collect();
            merged.sort();
            Some(
                merged
                    .into_iter()
                    .take(k_total)
                    .skip(offset)
                    .map(|e| e.row)
                    .collect(),
            )
        }
        _ => None,
    };

    let Some(rows) = winning_rows else {
        return Ok(None);
    };
    let idx_arr = UInt32Array::from(rows);

    // Materialise ONLY the final projected columns for ONLY the ~10 winning rows!
    let target_cols: Vec<(String, String)> = if let Some((exprs, out_schema)) = outer_proj {
        exprs
            .iter()
            .zip(&out_schema.fields)
            .map(|(e, f)| {
                let mut cur = e;
                while let Expr::Alias(inner, _) = cur {
                    cur = inner;
                }
                let Expr::Column(c) = cur else {
                    unreachable!();
                };
                (c.clone(), f.name.clone())
            })
            .collect()
    } else if let PhysicalPlan::Project {
        exprs,
        output_schema,
        ..
    } = sort_in
    {
        exprs
            .iter()
            .zip(&output_schema.fields)
            .map(|(e, f)| {
                let mut cur = e;
                while let Expr::Alias(inner, _) = cur {
                    cur = inner;
                }
                let Expr::Column(c) = cur else {
                    unreachable!();
                };
                (c.clone(), f.name.clone())
            })
            .collect()
    } else {
        batch
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().clone(), f.name().clone()))
            .collect()
    };

    let mut fields = Vec::with_capacity(target_cols.len());
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(target_cols.len());
    for (src_name, out_name) in target_cols {
        let Ok(si) = batch.schema().index_of(&src_name) else {
            return Ok(None);
        };
        let taken = take(batch.column(si).as_ref(), &idx_arr, None)
            .map_err(|e| BoltError::Other(format!("fast_topk take: {e}")))?;
        fields.push(ArrowField::new(out_name, taken.data_type().clone(), true));
        cols.push(taken);
    }
    let out = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
        .map_err(|e| BoltError::Other(format!("fast_topk batch: {e}")))?;
    Ok(Some(out))
}

fn apply_outer_col_proj(
    batch: RecordBatch,
    outer_proj: Option<(&[Expr], &Schema)>,
) -> BoltResult<RecordBatch> {
    let Some((exprs, out_schema)) = outer_proj else {
        return Ok(batch);
    };
    let mut fields = Vec::with_capacity(exprs.len());
    let mut cols = Vec::with_capacity(exprs.len());
    for (e, f) in exprs.iter().zip(&out_schema.fields) {
        let mut cur = e;
        while let Expr::Alias(inner, _) = cur {
            cur = inner;
        }
        let Expr::Column(c) = cur else {
            return Err(BoltError::Other("apply_outer_col_proj: non-column".into()));
        };
        let idx = batch
            .schema()
            .index_of(c)
            .map_err(|e| BoltError::Other(format!("apply_outer_col_proj: {e}")))?;
        let col = batch.column(idx).clone();
        fields.push(ArrowField::new(
            f.name.clone(),
            col.data_type().clone(),
            true,
        ));
        cols.push(col);
    }
    RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
        .map_err(|e| BoltError::Other(format!("apply_outer_col_proj: {e}")))
}

// ---------------------------------------------------------------------------
// 4. Column-Pruned Parallel Single-Table GROUP BY (Q12, Q14, Q17, Q27, Q31, Q32, Q33, Q35, Q36, Q37)
// ---------------------------------------------------------------------------

/// Handles `AggregateOverInput` over `Project -> [Filter] -> StringProject(table)`
/// (covers Q12, Q14, Q17, Q27, Q33, Q36, Q37 — zero 105-column host copy!).
pub(crate) fn try_execute_fast_table_agg(
    engine: &Engine,
    input: &PhysicalPlan,
    _input_schema: &Schema,
    aggregate: &PhysicalPlan,
) -> BoltResult<Option<QueryHandle>> {
    if !enabled() {
        return Ok(None);
    }
    let PhysicalPlan::Aggregate {
        pre: None,
        aggregate: agg_spec,
        ..
    } = aggregate
    else {
        return Ok(None);
    };
    if agg_spec.group_by.is_empty() || agg_spec.group_by.len() > 2 {
        return Ok(None);
    }

    // Unwrap `Project -> [Filter] -> StringProject(table)`.
    let (proj_exprs, mid) = match input {
        PhysicalPlan::Project {
            input: inner,
            exprs,
            ..
        } => (Some(exprs.as_slice()), inner.as_ref()),
        other => (None, other),
    };
    let (pred_expr, sp) = match mid {
        PhysicalPlan::Filter { input, predicate } => (Some(predicate), input.as_ref()),
        other => (None, other),
    };
    let PhysicalPlan::StringProject { table, outputs, .. } = sp else {
        return Ok(None);
    };
    if !outputs
        .iter()
        .all(|o| matches!(o, StringProjectOutput::Passthrough { .. }))
    {
        return Ok(None);
    }

    let Some(batch) = single_batch(engine, table) else {
        return Ok(None);
    };
    if batch.num_rows() < 50_000 {
        return Ok(None);
    }

    // Map alias names from `Project` (e.g. `LENGTH(url) AS __bolt_feed_0`, `1 AS __bolt_row_count`).
    let mut alias_map: AHashMap<&str, &Expr> = fx_map();
    if let Some(exprs) = proj_exprs {
        for e in exprs {
            if let Expr::Alias(inner, name) = e {
                alias_map.insert(name.as_str(), inner.as_ref());
            }
        }
    }

    // Resolve group-by columns.
    let mut group_col_names: Vec<&str> = Vec::with_capacity(agg_spec.group_by.len());
    for &ord in &agg_spec.group_by {
        let name = agg_spec.inputs.get(ord).map(|io| io.name.as_str());
        let Some(n) = name else {
            return Ok(None);
        };
        let resolved = match alias_map.get(n) {
            Some(Expr::Column(c)) => c.as_str(),
            None => n,
            _ => return Ok(None),
        };
        group_col_names.push(resolved);
    }

    // Resolve aggregates: support COUNT(const/col), SUM(i32/i64), AVG(i32/i64 or LENGTH(utf8)).
    #[derive(Clone)]
    enum FastAgg<'a> {
        CountRow,
        SumI32(&'a Int32Array),
        AvgI32(&'a Int32Array),
        AvgUtf8Len(&'a StringArray),
    }

    let mut fast_aggs: Vec<FastAgg<'_>> = Vec::with_capacity(agg_spec.aggregates.len());
    for agg in &agg_spec.aggregates {
        match agg {
            AggregateExpr::Count(e) => match e {
                Expr::Literal(_) => fast_aggs.push(FastAgg::CountRow),
                Expr::Column(c) => match alias_map.get(c.as_str()) {
                    Some(Expr::Literal(_)) => fast_aggs.push(FastAgg::CountRow),
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            },
            AggregateExpr::Sum(Expr::Column(c)) => {
                let cname = match alias_map.get(c.as_str()) {
                    Some(Expr::Column(orig)) => orig.as_str(),
                    None => c.as_str(),
                    _ => return Ok(None),
                };
                let Ok(idx) = batch.schema().index_of(cname) else {
                    return Ok(None);
                };
                let a = batch.column(idx);
                if a.null_count() > 0 {
                    return Ok(None);
                }
                if let Some(ia) = a.as_any().downcast_ref::<Int32Array>() {
                    fast_aggs.push(FastAgg::SumI32(ia));
                } else {
                    return Ok(None);
                }
            }
            AggregateExpr::Avg(Expr::Column(c)) => {
                if let Some(Expr::ScalarFn {
                    kind: ScalarFnKind::Length,
                    args,
                }) = alias_map.get(c.as_str())
                {
                    if args.len() != 1 {
                        return Ok(None);
                    }
                    let Expr::Column(orig) = &args[0] else {
                        return Ok(None);
                    };
                    let Ok(idx) = batch.schema().index_of(orig.as_str()) else {
                        return Ok(None);
                    };
                    let Some(sa) = batch.column(idx).as_any().downcast_ref::<StringArray>() else {
                        return Ok(None);
                    };
                    if sa.null_count() > 0 {
                        return Ok(None);
                    }
                    fast_aggs.push(FastAgg::AvgUtf8Len(sa));
                } else {
                    let cname = match alias_map.get(c.as_str()) {
                        Some(Expr::Column(orig)) => orig.as_str(),
                        None => c.as_str(),
                        _ => return Ok(None),
                    };
                    let Ok(idx) = batch.schema().index_of(cname) else {
                        return Ok(None);
                    };
                    let Some(ia) = batch.column(idx).as_any().downcast_ref::<Int32Array>() else {
                        return Ok(None);
                    };
                    if ia.null_count() > 0 {
                        return Ok(None);
                    }
                    fast_aggs.push(FastAgg::AvgI32(ia));
                }
            }
            _ => return Ok(None),
        }
    }

    // Fast GPU dict-code histogram for single-column Utf8 `GROUP BY` + `COUNT(*)`
    // (Q12, Q33): uses already-resident `DictRegistry` GPU indices with zero HtoD copy.
    #[cfg(not(feature = "cuda-stub"))]
    if group_col_names.len() == 1
        && fast_aggs.len() == 1
        && matches!(fast_aggs[0], FastAgg::CountRow)
    {
        let out_names = (
            agg_spec.output_schema.fields[0].name.as_str(),
            agg_spec.output_schema.fields[1].name.as_str(),
        );
        if let Some(handle) = try_gpu_dict_count_star(
            engine,
            table,
            batch.num_rows(),
            group_col_names[0],
            pred_expr,
            out_names,
            None,
        )? {
            return Ok(Some(handle));
        }
    }

    let pred = match pred_expr {
        Some(e) => match compile_pred(engine, table, batch, e) {
            Some(p) => Some(p),
            None => return Ok(None),
        },
        None => None,
    };

    // Resolve group key arrays.
    enum KeyArr<'a> {
        I32(&'a Int32Array),
        I64(&'a Int64Array),
        Utf8(&'a StringArray),
    }
    let mut key_arrs = Vec::with_capacity(group_col_names.len());
    for &kn in &group_col_names {
        let Ok(idx) = batch.schema().index_of(kn) else {
            return Ok(None);
        };
        let a = batch.column(idx);
        if a.null_count() > 0 {
            return Ok(None);
        }
        match a.data_type() {
            ArrowDataType::Int32 => key_arrs.push(KeyArr::I32(a.as_any().downcast_ref().unwrap())),
            ArrowDataType::Int64 => key_arrs.push(KeyArr::I64(a.as_any().downcast_ref().unwrap())),
            ArrowDataType::Utf8 => key_arrs.push(KeyArr::Utf8(a.as_any().downcast_ref().unwrap())),
            _ => return Ok(None),
        }
    }

    // Partition row indices by group key hash across 16 partitions in parallel.
    let n = batch.num_rows();
    let n_t = num_threads();
    let chunk = n.div_ceil(n_t);

    let per_thread_rows: Vec<Vec<Vec<u32>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_t);
        for t in 0..n_t {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n);
            let p_ref = pred.as_ref();
            let ka = &key_arrs;
            handles.push(s.spawn(move || {
                let mut buckets: Vec<Vec<u32>> = (0..NUM_PARTS).map(|_| Vec::new()).collect();
                for r in lo..hi {
                    if let Some(p) = p_ref {
                        if !p.eval(r) {
                            continue;
                        }
                    }
                    let h = match ka.as_slice() {
                        [KeyArr::I32(a)] => splitmix64(a.value(r) as u64),
                        [KeyArr::I64(a)] => splitmix64(a.value(r) as u64),
                        [KeyArr::Utf8(a)] => hash_bytes(a.value(r).as_bytes()),
                        [KeyArr::I32(a), KeyArr::Utf8(b)] => {
                            splitmix64(a.value(r) as u64)
                                ^ hash_bytes(b.value(r).as_bytes()).rotate_left(17)
                        }
                        [KeyArr::I64(a), KeyArr::Utf8(b)] => {
                            splitmix64(a.value(r) as u64)
                                ^ hash_bytes(b.value(r).as_bytes()).rotate_left(17)
                        }
                        [KeyArr::I32(a), KeyArr::I32(b)] => {
                            splitmix64(((a.value(r) as u64) << 32) | (b.value(r) as u32 as u64))
                        }
                        [KeyArr::I64(a), KeyArr::I32(b)] => {
                            splitmix64(a.value(r) as u64)
                                ^ splitmix64(b.value(r) as u64).rotate_left(19)
                        }
                        _ => 0,
                    };
                    buckets[(h as usize) & (NUM_PARTS - 1)].push(r as u32);
                }
                buckets
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    #[derive(Hash, PartialEq, Eq)]
    enum GK<'a> {
        I32(i32),
        I64(i64),
        Str(&'a str),
        I32Str(i32, &'a str),
        I64Str(i64, &'a str),
        I32I32(i32, i32),
        I64I32(i64, i32),
    }

    let n_aggs = fast_aggs.len();
    // Each group stores `(rep_row, count, agg_sums: Vec<i64>)`.
    let part_outs: Vec<Vec<(u32, i64, Vec<i64>)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(NUM_PARTS);
        for p in 0..NUM_PARTS {
            let ptrs = &per_thread_rows;
            let ka = &key_arrs;
            let fa = &fast_aggs;
            handles.push(s.spawn(move || {
                let mut map: AHashMap<GK<'_>, (u32, i64, Vec<i64>)> = fx_map();
                for tb in ptrs {
                    for &r_u32 in &tb[p] {
                        let r = r_u32 as usize;
                        let gk = match ka.as_slice() {
                            [KeyArr::I32(a)] => GK::I32(a.value(r)),
                            [KeyArr::I64(a)] => GK::I64(a.value(r)),
                            [KeyArr::Utf8(a)] => GK::Str(a.value(r)),
                            [KeyArr::I32(a), KeyArr::Utf8(b)] => GK::I32Str(a.value(r), b.value(r)),
                            [KeyArr::I64(a), KeyArr::Utf8(b)] => GK::I64Str(a.value(r), b.value(r)),
                            [KeyArr::I32(a), KeyArr::I32(b)] => GK::I32I32(a.value(r), b.value(r)),
                            [KeyArr::I64(a), KeyArr::I32(b)] => GK::I64I32(a.value(r), b.value(r)),
                            _ => unreachable!(),
                        };
                        let entry = map
                            .entry(gk)
                            .or_insert_with(|| (r_u32, 0i64, vec![0i64; n_aggs]));
                        entry.1 += 1;
                        for (j, a) in fa.iter().enumerate() {
                            match a {
                                FastAgg::CountRow => {}
                                FastAgg::SumI32(ia) | FastAgg::AvgI32(ia) => {
                                    entry.2[j] += i64::from(ia.value(r));
                                }
                                FastAgg::AvgUtf8Len(sa) => {
                                    let sv = sa.value(r);
                                    let len = if sv.is_ascii() {
                                        sv.len()
                                    } else {
                                        sv.chars().count()
                                    };
                                    entry.2[j] += len as i64;
                                }
                            }
                        }
                    }
                }
                map.into_values().collect::<Vec<_>>()
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_groups: usize = part_outs.iter().map(Vec::len).sum();
    let mut rep_rows = Vec::with_capacity(total_groups);
    let mut grp_cnts = Vec::with_capacity(total_groups);
    let mut agg_sums: Vec<Vec<i64>> = (0..n_aggs)
        .map(|_| Vec::with_capacity(total_groups))
        .collect();
    for po in part_outs {
        for (r, c, sums) in po {
            rep_rows.push(r);
            grp_cnts.push(c);
            for (j, s) in sums.into_iter().enumerate() {
                agg_sums[j].push(s);
            }
        }
    }

    let idx_arr = UInt32Array::from(rep_rows);
    let n_keys = group_col_names.len();
    let mut fields = Vec::with_capacity(n_keys + n_aggs);
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(n_keys + n_aggs);
    for (k, f) in agg_spec.output_schema.fields[..n_keys].iter().enumerate() {
        let src = batch.column(batch.schema().index_of(group_col_names[k]).unwrap());
        let taken = take(src.as_ref(), &idx_arr, None)
            .map_err(|e| BoltError::Other(format!("fast_table_agg take: {e}")))?;
        fields.push(ArrowField::new(
            f.name.clone(),
            taken.data_type().clone(),
            true,
        ));
        cols.push(taken);
    }
    for (j, (fa, f)) in fast_aggs
        .iter()
        .zip(&agg_spec.output_schema.fields[n_keys..])
        .enumerate()
    {
        match fa {
            FastAgg::CountRow => {
                fields.push(ArrowField::new(f.name.clone(), ArrowDataType::Int64, false));
                cols.push(Arc::new(Int64Array::from(grp_cnts.clone())));
            }
            FastAgg::SumI32(_) => {
                fields.push(ArrowField::new(f.name.clone(), ArrowDataType::Int64, true));
                cols.push(Arc::new(Int64Array::from(std::mem::take(&mut agg_sums[j]))));
            }
            FastAgg::AvgI32(_) | FastAgg::AvgUtf8Len(_) => {
                let avgs: Vec<f64> = agg_sums[j]
                    .iter()
                    .zip(&grp_cnts)
                    .map(|(&s, &c)| s as f64 / c as f64)
                    .collect();
                fields.push(ArrowField::new(
                    f.name.clone(),
                    ArrowDataType::Float64,
                    true,
                ));
                cols.push(Arc::new(Float64Array::from(avgs)));
            }
        }
    }

    let out = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
        .map_err(|e| BoltError::Other(format!("fast_table_agg batch: {e}")))?;
    Ok(Some(QueryHandle::from_record_batch(out)))
}

/// Fast parallel partitioned GROUP BY for high-cardinality integer queries
/// (`Q32`: `GROUP BY watchid, clientip` with 5M unique groups; `Q35`: `GROUP BY clientip, clientip-1, ...`).
pub(crate) fn try_execute_fast_highcard_agg(
    engine: &Engine,
    table: &str,
    pre: Option<&KernelSpec>,
    agg_spec: &AggregateSpec,
) -> BoltResult<Option<QueryHandle>> {
    if !enabled() || agg_spec.group_by.is_empty() {
        return Ok(None);
    }
    let Some(batch) = single_batch(engine, table) else {
        return Ok(None);
    };
    let n = batch.num_rows();
    if n < 500_000 {
        return Ok(None);
    }

    // Case 1 (Q31, Q32): 2 keys `(Int64, Int32)` with `COUNT(*), SUM(i32), AVG(i32)`,
    // unfiltered or with a single `__idx_<col> =/<> <const>` predicate.
    if agg_spec.group_by.len() == 2 && agg_spec.aggregates.len() == 3 {
        let Some(pre_k) = pre else {
            return Ok(None);
        };
        let str_filter: Option<(&StringArray, BinaryOp, String)> = if pre_k.predicate.is_some() {
            match extract_pre_dict_filter(engine, table, batch, pre_k) {
                Some(f) => Some(f),
                None => return Ok(None),
            }
        } else {
            None
        };
        let k0_io = &agg_spec.inputs[agg_spec.group_by[0]];
        let k1_io = &agg_spec.inputs[agg_spec.group_by[1]];
        if k0_io.dtype != DataType::Int64 || k1_io.dtype != DataType::Int32 {
            return Ok(None);
        }
        let (Ok(i0), Ok(i1)) = (
            batch.schema().index_of(&k0_io.name),
            batch.schema().index_of(&k1_io.name),
        ) else {
            return Ok(None);
        };
        let (Some(a0), Some(a1)) = (
            batch.column(i0).as_any().downcast_ref::<Int64Array>(),
            batch.column(i1).as_any().downcast_ref::<Int32Array>(),
        ) else {
            return Ok(None);
        };
        if a0.null_count() > 0 || a1.null_count() > 0 {
            return Ok(None);
        }
        let (
            AggregateExpr::Count(_),
            AggregateExpr::Sum(Expr::Column(s_col)),
            AggregateExpr::Avg(Expr::Column(avg_col)),
        ) = (
            &agg_spec.aggregates[0],
            &agg_spec.aggregates[1],
            &agg_spec.aggregates[2],
        )
        else {
            return Ok(None);
        };
        let (Ok(si), Ok(ai)) = (
            batch.schema().index_of(s_col),
            batch.schema().index_of(avg_col),
        ) else {
            return Ok(None);
        };
        let (Some(sa), Some(aa)) = (
            batch.column(si).as_any().downcast_ref::<Int32Array>(),
            batch.column(ai).as_any().downcast_ref::<Int32Array>(),
        ) else {
            return Ok(None);
        };
        if sa.null_count() > 0 || aa.null_count() > 0 {
            return Ok(None);
        }

        let n_t = num_threads();
        let chunk = n.div_ceil(n_t);
        let v0 = a0.values();
        let v1 = a1.values();
        let vs = sa.values();
        let va = aa.values();

        type HighCardRow = (i64, i32, i32, i32);
        type HighCardOut = (i64, i32, i64, i64, f64);

        // Partition (k0, k1, s, a) into 16 partitions in parallel.
        let per_thread: Vec<Vec<Vec<HighCardRow>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_t);
            for t in 0..n_t {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(n);
                let sf = str_filter.as_ref();
                handles.push(s.spawn(move || {
                    let cap = if sf.is_some() {
                        64
                    } else {
                        (hi - lo) / NUM_PARTS + 64
                    };
                    let mut buckets: Vec<Vec<(i64, i32, i32, i32)>> =
                        (0..NUM_PARTS).map(|_| Vec::with_capacity(cap)).collect();
                    for r in lo..hi {
                        if let Some((fa, op, ts)) = sf {
                            if fa.is_null(r) || !cmp_ord(fa.value(r).cmp(ts.as_str()), *op) {
                                continue;
                            }
                        }
                        let k0 = v0[r];
                        let k1 = v1[r];
                        let h = splitmix64(k0 as u64) ^ splitmix64(k1 as u64).rotate_left(19);
                        buckets[(h as usize) & (NUM_PARTS - 1)].push((k0, k1, vs[r], va[r]));
                    }
                    buckets
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let part_outs: Vec<Vec<HighCardOut>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(NUM_PARTS);
            for p in 0..NUM_PARTS {
                let pt = &per_thread;
                handles.push(s.spawn(move || {
                    let est: usize = pt.iter().map(|b| b[p].len()).sum();
                    let mut map: AHashMap<(i64, i32), (i64, i64, i64)> = fx_map_cap(est);
                    for b in pt {
                        for &(k0, k1, sv, av) in &b[p] {
                            let e = map.entry((k0, k1)).or_insert((0, 0, 0));
                            e.0 += 1;
                            e.1 += i64::from(sv);
                            e.2 += i64::from(av);
                        }
                    }
                    map.into_iter()
                        .map(|((k0, k1), (c, s_sum, a_sum))| {
                            (k0, k1, c, s_sum, a_sum as f64 / c as f64)
                        })
                        .collect::<Vec<_>>()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total: usize = part_outs.iter().map(Vec::len).sum();
        let mut ok0 = Vec::with_capacity(total);
        let mut ok1 = Vec::with_capacity(total);
        let mut oc = Vec::with_capacity(total);
        let mut os = Vec::with_capacity(total);
        let mut oa = Vec::with_capacity(total);
        for po in part_outs {
            for (k0, k1, c, sv, av) in po {
                ok0.push(k0);
                ok1.push(k1);
                oc.push(c);
                os.push(sv);
                oa.push(av);
            }
        }
        let f = &agg_spec.output_schema.fields;
        let out = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new(f[0].name.clone(), ArrowDataType::Int64, false),
                ArrowField::new(f[1].name.clone(), ArrowDataType::Int32, false),
                ArrowField::new(f[2].name.clone(), ArrowDataType::Int64, false),
                ArrowField::new(f[3].name.clone(), ArrowDataType::Int64, true),
                ArrowField::new(f[4].name.clone(), ArrowDataType::Float64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(ok0)),
                Arc::new(Int32Array::from(ok1)),
                Arc::new(Int64Array::from(oc)),
                Arc::new(Int64Array::from(os)),
                Arc::new(Float64Array::from(oa)),
            ],
        )
        .map_err(|e| BoltError::Other(format!("fast_highcard_agg batch: {e}")))?;
        return Ok(Some(QueryHandle::from_record_batch(out)));
    }

    // Case 2 (Q35): 4 keys where pre has 1 Int32 input column `c` and outputs
    // `[c, c - 1, c - 2, c - 3, 1]` with `COUNT(*)`.
    if agg_spec.group_by.len() == 4 && agg_spec.aggregates.len() == 1 {
        let Some(pre_k) = pre else {
            return Ok(None);
        };
        if pre_k.predicate.is_some() || pre_k.inputs.len() != 1 {
            return Ok(None);
        }
        if !matches!(agg_spec.aggregates[0], AggregateExpr::Count(_)) {
            return Ok(None);
        }
        // Verify each group key is `c - offset` (or `c + offset`).
        let Some(offsets) = extract_single_i32_linear_offsets(pre_k, &agg_spec.group_by) else {
            return Ok(None);
        };
        let col_name = &pre_k.inputs[0].name;
        let Ok(ci) = batch.schema().index_of(col_name) else {
            return Ok(None);
        };
        let Some(ca) = batch.column(ci).as_any().downcast_ref::<Int32Array>() else {
            return Ok(None);
        };
        if ca.null_count() > 0 {
            return Ok(None);
        }
        let vals = ca.values();
        let n_t = num_threads();
        let chunk = n.div_ceil(n_t);

        let per_thread: Vec<Vec<Vec<i32>>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_t);
            for t in 0..n_t {
                let lo = t * chunk;
                let hi = ((t + 1) * chunk).min(n);
                handles.push(s.spawn(move || {
                    let mut buckets: Vec<Vec<i32>> = (0..NUM_PARTS)
                        .map(|_| Vec::with_capacity((hi - lo) / NUM_PARTS + 64))
                        .collect();
                    for &v in &vals[lo..hi] {
                        let p = (splitmix64(v as u64) as usize) & (NUM_PARTS - 1);
                        buckets[p].push(v);
                    }
                    buckets
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let part_outs: Vec<Vec<(i32, i64)>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(NUM_PARTS);
            for p in 0..NUM_PARTS {
                let pt = &per_thread;
                handles.push(s.spawn(move || {
                    let mut map: AHashMap<i32, i64> = fx_map();
                    for b in pt {
                        for &v in &b[p] {
                            *map.entry(v).or_insert(0) += 1;
                        }
                    }
                    map.into_iter().collect::<Vec<_>>()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let total: usize = part_outs.iter().map(Vec::len).sum();
        let mut base_v = Vec::with_capacity(total);
        let mut cnt_v = Vec::with_capacity(total);
        for po in part_outs {
            for (v, c) in po {
                base_v.push(v);
                cnt_v.push(c);
            }
        }
        let f = &agg_spec.output_schema.fields;
        let mut fields = Vec::with_capacity(5);
        let mut cols: Vec<ArrayRef> = Vec::with_capacity(5);
        for (i, &off) in offsets.iter().enumerate() {
            let col_dt = f[i].dtype;
            match col_dt {
                DataType::Int32 => {
                    let v: Vec<i32> = base_v.iter().map(|&x| x.wrapping_add(off as i32)).collect();
                    fields.push(ArrowField::new(
                        f[i].name.clone(),
                        ArrowDataType::Int32,
                        false,
                    ));
                    cols.push(Arc::new(Int32Array::from(v)));
                }
                DataType::Int64 => {
                    let v: Vec<i64> = base_v.iter().map(|&x| i64::from(x) + off).collect();
                    fields.push(ArrowField::new(
                        f[i].name.clone(),
                        ArrowDataType::Int64,
                        false,
                    ));
                    cols.push(Arc::new(Int64Array::from(v)));
                }
                _ => return Ok(None),
            }
        }
        fields.push(ArrowField::new(
            f[4].name.clone(),
            ArrowDataType::Int64,
            false,
        ));
        cols.push(Arc::new(Int64Array::from(cnt_v)));
        let out = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), cols)
            .map_err(|e| BoltError::Other(format!("fast_highcard_agg q35 batch: {e}")))?;
        return Ok(Some(QueryHandle::from_record_batch(out)));
    }

    Ok(None)
}

fn extract_single_i32_linear_offsets(pre: &KernelSpec, group_by: &[usize]) -> Option<Vec<i64>> {
    #[derive(Clone, Copy)]
    enum Lin {
        ColPlus(i64),
        Const(i64),
    }
    let mut regs: AHashMap<u32, Lin> = fx_map();
    let mut out_offs: AHashMap<usize, i64> = fx_map();
    for op in &pre.ops {
        match op {
            Op::LoadColumn {
                dst, col_idx: 0, ..
            } => {
                regs.insert(dst.0, Lin::ColPlus(0));
            }
            Op::Const { dst, lit } => {
                let v = match *lit {
                    Literal::Int32(x) => i64::from(x),
                    Literal::Int64(x) => x,
                    _ => continue,
                };
                regs.insert(dst.0, Lin::Const(v));
            }
            Op::Cast { dst, src, .. } => {
                if let Some(&v) = regs.get(&src.0) {
                    regs.insert(dst.0, v);
                }
            }
            Op::Binary {
                dst, op, lhs, rhs, ..
            } => {
                if let (Some(&Lin::ColPlus(a)), Some(&Lin::Const(b))) =
                    (regs.get(&lhs.0), regs.get(&rhs.0))
                {
                    match op {
                        BinaryOp::Add => {
                            regs.insert(dst.0, Lin::ColPlus(a + b));
                        }
                        BinaryOp::Sub => {
                            regs.insert(dst.0, Lin::ColPlus(a - b));
                        }
                        _ => {}
                    }
                }
            }
            Op::Store { src, col_idx, .. } => {
                if let Some(&Lin::ColPlus(off)) = regs.get(&src.0) {
                    out_offs.insert(*col_idx, off);
                }
            }
            _ => {}
        }
    }
    let mut res = Vec::with_capacity(group_by.len());
    for &g in group_by {
        res.push(*out_offs.get(&g)?);
    }
    Some(res)
}

/// Extract a single `__idx_<col> =/<> <const>` predicate from a pre-agg `KernelSpec` (Q31).
fn extract_pre_dict_filter<'a>(
    engine: &Engine,
    table: &str,
    batch: &'a RecordBatch,
    pre: &KernelSpec,
) -> Option<(&'a StringArray, BinaryOp, String)> {
    let pred_reg = pre.predicate?;
    #[derive(Clone, Copy)]
    enum RegVal {
        Col(usize),
        Const(i64),
        Cmp(usize, BinaryOp, i64),
    }
    let mut regs: AHashMap<u32, RegVal> = fx_map();
    for op in &pre.ops {
        match op {
            Op::LoadColumn { dst, col_idx, .. } => {
                regs.insert(dst.0, RegVal::Col(*col_idx));
            }
            Op::Const { dst, lit } => {
                let v = match *lit {
                    Literal::Int32(x) => i64::from(x),
                    Literal::Int64(x) => x,
                    _ => continue,
                };
                regs.insert(dst.0, RegVal::Const(v));
            }
            Op::Cast { dst, src, .. } => {
                if let Some(&v) = regs.get(&src.0) {
                    regs.insert(dst.0, v);
                }
            }
            Op::Binary {
                dst, op, lhs, rhs, ..
            } if matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Gt) => {
                match (regs.get(&lhs.0), regs.get(&rhs.0)) {
                    (Some(&RegVal::Col(ci)), Some(&RegVal::Const(c))) => {
                        regs.insert(dst.0, RegVal::Cmp(ci, *op, c));
                    }
                    (Some(&RegVal::Const(c)), Some(&RegVal::Col(ci))) => {
                        let flipped = match op {
                            BinaryOp::Gt => BinaryOp::Lt,
                            o => *o,
                        };
                        regs.insert(dst.0, RegVal::Cmp(ci, flipped, c));
                    }
                    _ => {}
                }
            }
            Op::Binary {
                dst,
                op: BinaryOp::And,
                lhs,
                rhs,
                ..
            } => {
                // `dict_rewrite` lowers `col <> 'x'` to `(__idx_col <> k) AND (__idx_col <> 0)`.
                // Since we already reject NULLs on `StringArray`, drop the `<> 0` / `> 0` guard.
                let is_not_null_guard = |ci: usize, v: RegVal| {
                    matches!(
                        v,
                        RegVal::Cmp(c2, BinaryOp::NotEq, 0) | RegVal::Cmp(c2, BinaryOp::Gt, 0)
                            if c2 == ci
                    )
                };
                if let (Some(&lv), Some(&rv)) = (regs.get(&lhs.0), regs.get(&rhs.0)) {
                    let is_real_cmp = |v: RegVal| {
                        matches!(
                            v,
                            RegVal::Cmp(_, BinaryOp::Eq | BinaryOp::NotEq, code) if code > 0
                        )
                    };
                    if let RegVal::Cmp(ci, _, _) = lv {
                        if is_real_cmp(lv) && is_not_null_guard(ci, rv) {
                            regs.insert(dst.0, lv);
                        }
                    }
                    if let RegVal::Cmp(ci, _, _) = rv {
                        if is_real_cmp(rv) && is_not_null_guard(ci, lv) {
                            regs.insert(dst.0, rv);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let Some(&RegVal::Cmp(col_idx, cmp_op, code)) = regs.get(&pred_reg.0) else {
        return None;
    };
    if code <= 0 {
        return None;
    }
    let io = pre.inputs.get(col_idx)?;
    let orig_col = io.name.strip_prefix("__idx_")?;
    let target_str = {
        let reg = engine.dict_registry.borrow();
        let dcol = reg.dictionary(table, orig_col)?;
        dcol.dictionary().get((code - 1) as usize)?.clone()
    };
    let bi = batch.schema().index_of(orig_col).ok()?;
    let arr = batch.column(bi).as_any().downcast_ref::<StringArray>()?;
    Some((arr, cmp_op, target_str))
}

// ---------------------------------------------------------------------------
// 5. Fast Multi-Agg GROUP BY with COUNT(DISTINCT) (Q9)
// ---------------------------------------------------------------------------

pub(crate) fn try_execute_fast_multi_agg_groupby(
    engine: &Engine,
    cd: &crate::plan::sql_frontend::MultiAggGroupByPlan,
) -> BoltResult<Option<RecordBatch>> {
    use crate::plan::sql_frontend::{CdAgg, CdOutputCol};

    if !enabled() || cd.n_keys != 1 {
        return Ok(None);
    }
    let LogicalPlan::Project {
        input: proj_in,
        exprs,
    } = &cd.base
    else {
        return Ok(None);
    };
    if exprs.len() != cd.n_keys + cd.aggs.len() {
        return Ok(None);
    }
    let (table_name, pred_expr) = match proj_in.as_ref() {
        LogicalPlan::Scan { table, .. } => (table.as_str(), None),
        LogicalPlan::Filter { input, predicate } => match input.as_ref() {
            LogicalPlan::Scan { table, .. } => (table.as_str(), Some(predicate)),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    let Some(batch) = single_batch(engine, table_name) else {
        return Ok(None);
    };
    let n = batch.num_rows();
    if n < 50_000 {
        return Ok(None);
    }

    let pred = match pred_expr {
        Some(e) => match compile_pred(engine, table_name, batch, e) {
            Some(p) => Some(p),
            None => return Ok(None),
        },
        None => None,
    };

    // Resolve group key column (Int32).
    let mut key_e = &exprs[0];
    while let Expr::Alias(inner, _) = key_e {
        key_e = inner;
    }
    let Expr::Column(key_col_name) = key_e else {
        return Ok(None);
    };
    let Ok(ki) = batch.schema().index_of(key_col_name) else {
        return Ok(None);
    };
    let Some(key_arr) = batch.column(ki).as_any().downcast_ref::<Int32Array>() else {
        return Ok(None);
    };
    if key_arr.null_count() > 0 {
        return Ok(None);
    }

    // Resolve aggregate inputs.
    enum MaAgg<'a> {
        CountStar,
        CountNonNull(&'a dyn Array),
        SumI32(&'a Int32Array),
        SumI64(&'a Int64Array),
        AvgI32(&'a Int32Array),
        AvgI64(&'a Int64Array),
        CountDistinctI64(&'a Int64Array),
        CountDistinctI32(&'a Int32Array),
    }

    let mut ma_aggs: Vec<MaAgg<'_>> = Vec::with_capacity(cd.aggs.len());
    for agg in &cd.aggs {
        match agg {
            CdAgg::CountStar { .. } => ma_aggs.push(MaAgg::CountStar),
            CdAgg::Count { base_col }
            | CdAgg::Sum { base_col }
            | CdAgg::Avg { base_col }
            | CdAgg::CountDistinct { base_col } => {
                let mut e = &exprs[*base_col];
                while let Expr::Alias(inner, _) = e {
                    e = inner;
                }
                let Expr::Column(cname) = e else {
                    return Ok(None);
                };
                let Ok(ci) = batch.schema().index_of(cname) else {
                    return Ok(None);
                };
                let arr = batch.column(ci);
                match agg {
                    CdAgg::Count { .. } => ma_aggs.push(MaAgg::CountNonNull(arr.as_ref())),
                    CdAgg::Sum { .. } => match arr.data_type() {
                        ArrowDataType::Int32 if arr.null_count() == 0 => {
                            ma_aggs.push(MaAgg::SumI32(arr.as_any().downcast_ref().unwrap()))
                        }
                        ArrowDataType::Int64 if arr.null_count() == 0 => {
                            ma_aggs.push(MaAgg::SumI64(arr.as_any().downcast_ref().unwrap()))
                        }
                        _ => return Ok(None),
                    },
                    CdAgg::Avg { .. } => match arr.data_type() {
                        ArrowDataType::Int32 if arr.null_count() == 0 => {
                            ma_aggs.push(MaAgg::AvgI32(arr.as_any().downcast_ref().unwrap()))
                        }
                        ArrowDataType::Int64 if arr.null_count() == 0 => {
                            ma_aggs.push(MaAgg::AvgI64(arr.as_any().downcast_ref().unwrap()))
                        }
                        _ => return Ok(None),
                    },
                    CdAgg::CountDistinct { .. } => match arr.data_type() {
                        ArrowDataType::Int64 => ma_aggs.push(MaAgg::CountDistinctI64(
                            arr.as_any().downcast_ref().unwrap(),
                        )),
                        ArrowDataType::Int32 => ma_aggs.push(MaAgg::CountDistinctI32(
                            arr.as_any().downcast_ref().unwrap(),
                        )),
                        _ => return Ok(None),
                    },
                    _ => unreachable!(),
                }
            }
            _ => return Ok(None),
        }
    }

    // Parallel partition row indices by key hash across NUM_PARTS partitions.
    let n_t = num_threads();
    let chunk = n.div_ceil(n_t);
    let k_vals = key_arr.values();

    let per_thread: Vec<Vec<Vec<u32>>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_t);
        for t in 0..n_t {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n);
            let p_ref = pred.as_ref();
            handles.push(s.spawn(move || {
                let mut buckets: Vec<Vec<u32>> = (0..NUM_PARTS)
                    .map(|_| Vec::with_capacity((hi - lo) / NUM_PARTS + 64))
                    .collect();
                for r in lo..hi {
                    if let Some(p) = p_ref {
                        if !p.eval(r) {
                            continue;
                        }
                    }
                    let part = (splitmix64(k_vals[r] as u64) as usize) & (NUM_PARTS - 1);
                    buckets[part].push(r as u32);
                }
                buckets
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let n_aggs = ma_aggs.len();
    struct PartGroup {
        key: i32,
        row_count: i64,
        sums: Vec<i64>,
        counts: Vec<i64>,
        distinct_lens: Vec<i64>,
    }

    let part_outs: Vec<Vec<PartGroup>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(NUM_PARTS);
        for p in 0..NUM_PARTS {
            let pt = &per_thread;
            let aggs_ref = &ma_aggs;
            handles.push(s.spawn(move || {
                type MaState = (i64, Vec<i64>, Vec<i64>, Vec<AHashSet<i64>>);
                let mut map: AHashMap<i32, MaState> = fx_map();
                for tb in pt {
                    for &r_u32 in &tb[p] {
                        let r = r_u32 as usize;
                        let k = k_vals[r];
                        let st = map.entry(k).or_insert_with(|| {
                            (
                                0,
                                vec![0i64; n_aggs],
                                vec![0i64; n_aggs],
                                (0..n_aggs).map(|_| fx_set()).collect(),
                            )
                        });
                        st.0 += 1;
                        for (j, a) in aggs_ref.iter().enumerate() {
                            match a {
                                MaAgg::CountStar => {}
                                MaAgg::CountNonNull(arr) => {
                                    if !arr.is_null(r) {
                                        st.2[j] += 1;
                                    }
                                }
                                MaAgg::SumI32(arr) | MaAgg::AvgI32(arr) => {
                                    st.1[j] += i64::from(arr.value(r));
                                }
                                MaAgg::SumI64(arr) | MaAgg::AvgI64(arr) => {
                                    st.1[j] += arr.value(r);
                                }
                                MaAgg::CountDistinctI64(arr) => {
                                    if !arr.is_null(r) {
                                        st.3[j].insert(arr.value(r));
                                    }
                                }
                                MaAgg::CountDistinctI32(arr) => {
                                    if !arr.is_null(r) {
                                        st.3[j].insert(i64::from(arr.value(r)));
                                    }
                                }
                            }
                        }
                    }
                }
                map.into_iter()
                    .map(|(key, (row_count, sums, counts, sets))| PartGroup {
                        key,
                        row_count,
                        sums,
                        counts,
                        distinct_lens: sets.into_iter().map(|s| s.len() as i64).collect(),
                    })
                    .collect::<Vec<_>>()
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let groups: Vec<PartGroup> = part_outs.into_iter().flatten().collect();
    let arrow_schema = crate::exec::schema_convert::plan_schema_to_arrow_schema(&cd.result_schema)?;
    let mut out_cols: Vec<ArrayRef> = Vec::with_capacity(cd.output_layout.len());

    for (out_idx, out) in cd.output_layout.iter().enumerate() {
        match out {
            CdOutputCol::GroupKey(_) => {
                let v: Vec<i32> = groups.iter().map(|g| g.key).collect();
                out_cols.push(Arc::new(Int32Array::from(v)));
            }
            CdOutputCol::Agg(a_idx) => {
                let field = &cd.result_schema.fields[out_idx];
                let col: ArrayRef = match &ma_aggs[*a_idx] {
                    MaAgg::CountStar => {
                        let v: Vec<i64> = groups.iter().map(|g| g.row_count).collect();
                        Arc::new(Int64Array::from(v))
                    }
                    MaAgg::CountNonNull(_) => {
                        let v: Vec<i64> = groups.iter().map(|g| g.counts[*a_idx]).collect();
                        Arc::new(Int64Array::from(v))
                    }
                    MaAgg::CountDistinctI64(_) | MaAgg::CountDistinctI32(_) => {
                        let v: Vec<i64> = groups.iter().map(|g| g.distinct_lens[*a_idx]).collect();
                        Arc::new(Int64Array::from(v))
                    }
                    MaAgg::AvgI32(_) | MaAgg::AvgI64(_) => {
                        let v: Vec<f64> = groups
                            .iter()
                            .map(|g| g.sums[*a_idx] as f64 / g.row_count as f64)
                            .collect();
                        Arc::new(Float64Array::from(v))
                    }
                    MaAgg::SumI32(_) | MaAgg::SumI64(_) => match field.dtype {
                        DataType::Int32 => {
                            let v: Vec<i32> =
                                groups.iter().map(|g| g.sums[*a_idx] as i32).collect();
                            Arc::new(Int32Array::from(v))
                        }
                        DataType::Int64 => {
                            let v: Vec<i64> = groups.iter().map(|g| g.sums[*a_idx]).collect();
                            Arc::new(Int64Array::from(v))
                        }
                        DataType::Float64 => {
                            let v: Vec<f64> =
                                groups.iter().map(|g| g.sums[*a_idx] as f64).collect();
                            Arc::new(Float64Array::from(v))
                        }
                        _ => return Ok(None),
                    },
                };
                out_cols.push(col);
            }
        }
    }

    let out = RecordBatch::try_new(arrow_schema, out_cols)
        .map_err(|e| BoltError::Other(format!("fast_multi_agg_groupby batch: {e}")))?;
    Ok(Some(out))
}

// ---------------------------------------------------------------------------
// 6. GPU Dict-Code Histogram for 1-Key Utf8 `GROUP BY` + `COUNT(*)` (Q12, Q33)
// ---------------------------------------------------------------------------

#[cfg(not(feature = "cuda-stub"))]
fn try_fast_topk_gpu_dict_count_star(
    engine: &Engine,
    sort_in: &PhysicalPlan,
    sort_col: &str,
    descending: bool,
    k_total: usize,
    offset: usize,
    outer_proj: Option<(&[Expr], &Schema)>,
) -> BoltResult<Option<QueryHandle>> {
    // Unwrap optional `Project([key, count AS alias])` over `AggregateOverInput`.
    let (inner_proj, agg_over) = match sort_in {
        PhysicalPlan::Project {
            input,
            exprs,
            output_schema,
        } => (Some((exprs.as_slice(), output_schema)), input.as_ref()),
        other => (None, other),
    };
    let PhysicalPlan::AggregateOverInput {
        input: agg_in,
        aggregate,
        ..
    } = agg_over
    else {
        return Ok(None);
    };
    let PhysicalPlan::Aggregate {
        pre: None,
        aggregate: agg_spec,
        ..
    } = aggregate.as_ref()
    else {
        return Ok(None);
    };
    if agg_spec.group_by.len() != 1 || agg_spec.aggregates.len() != 1 {
        return Ok(None);
    }

    // Unwrap `Project -> [Filter] -> StringProject(table)`.
    let (proj_exprs, mid) = match agg_in.as_ref() {
        PhysicalPlan::Project { input, exprs, .. } => (Some(exprs.as_slice()), input.as_ref()),
        other => (None, other),
    };
    let (pred_expr, sp) = match mid {
        PhysicalPlan::Filter { input, predicate } => (Some(predicate), input.as_ref()),
        other => (None, other),
    };
    let PhysicalPlan::StringProject { table, outputs, .. } = sp else {
        return Ok(None);
    };
    if !outputs
        .iter()
        .all(|o| matches!(o, StringProjectOutput::Passthrough { .. }))
    {
        return Ok(None);
    }
    let Some(batch) = single_batch(engine, table) else {
        return Ok(None);
    };
    if batch.num_rows() < 50_000 {
        return Ok(None);
    }

    let mut alias_map: AHashMap<&str, &Expr> = fx_map();
    if let Some(exprs) = proj_exprs {
        for e in exprs {
            if let Expr::Alias(inner, name) = e {
                alias_map.insert(name.as_str(), inner.as_ref());
            }
        }
    }
    let is_count_row = match &agg_spec.aggregates[0] {
        AggregateExpr::Count(Expr::Literal(_)) => true,
        AggregateExpr::Count(Expr::Column(c)) => {
            matches!(alias_map.get(c.as_str()), Some(Expr::Literal(_)))
        }
        _ => false,
    };
    if !is_count_row {
        return Ok(None);
    }

    let Some(key_io) = agg_spec.inputs.get(agg_spec.group_by[0]) else {
        return Ok(None);
    };
    let raw_key_name = key_io.name.as_str();
    let group_col = match alias_map.get(raw_key_name) {
        Some(Expr::Column(c)) => c.as_str(),
        None => raw_key_name,
        _ => return Ok(None),
    };

    // Confirm `sort_col` refers to the count output column, and resolve final output names.
    let (key_out_name, cnt_out_name): (&str, &str) = if let Some((exprs, out_s)) = inner_proj {
        if exprs.len() != 2 || out_s.fields.len() != 2 {
            return Ok(None);
        }
        let f_key = agg_spec.output_schema.fields[0].name.as_str();
        let f_cnt = agg_spec.output_schema.fields[1].name.as_str();
        fn col_of(e: &Expr) -> Option<&str> {
            let mut cur = e;
            while let Expr::Alias(inner, _) = cur {
                cur = inner;
            }
            match cur {
                Expr::Column(c) => Some(c.as_str()),
                _ => None,
            }
        }
        if col_of(&exprs[0]) != Some(f_key) || col_of(&exprs[1]) != Some(f_cnt) {
            return Ok(None);
        }
        (out_s.fields[0].name.as_str(), out_s.fields[1].name.as_str())
    } else {
        (
            agg_spec.output_schema.fields[0].name.as_str(),
            agg_spec.output_schema.fields[1].name.as_str(),
        )
    };
    if sort_col != cnt_out_name {
        return Ok(None);
    }

    let Some(handle) = try_gpu_dict_count_star(
        engine,
        table,
        batch.num_rows(),
        group_col,
        pred_expr,
        (key_out_name, cnt_out_name),
        Some((descending, k_total, offset)),
    )?
    else {
        return Ok(None);
    };
    let final_batch = apply_outer_col_proj(handle.into_record_batch(), outer_proj)?;
    Ok(Some(QueryHandle::from_record_batch(final_batch)))
}

/// Fast unordered `Limit(AggregateOverInput)` for 2-key `(Int64, Utf8)` `COUNT(*)` (Q17):
/// collects the first `limit` distinct `(i64, &str)` groups, then counts their exact
/// occurrences across all rows in parallel without hashing all 5M groups.
fn try_fast_unordered_limit_groupby(
    engine: &Engine,
    agg_in: &PhysicalPlan,
    aggregate: &PhysicalPlan,
    limit: usize,
) -> BoltResult<Option<QueryHandle>> {
    let PhysicalPlan::Aggregate {
        pre: None,
        aggregate: agg_spec,
        ..
    } = aggregate
    else {
        return Ok(None);
    };
    if agg_spec.group_by.len() != 2 || agg_spec.aggregates.len() != 1 {
        return Ok(None);
    }
    let (proj_exprs, sp) = match agg_in {
        PhysicalPlan::Project { input, exprs, .. } => (Some(exprs.as_slice()), input.as_ref()),
        other => (None, other),
    };
    let PhysicalPlan::StringProject { table, outputs, .. } = sp else {
        return Ok(None);
    };
    if !outputs
        .iter()
        .all(|o| matches!(o, StringProjectOutput::Passthrough { .. }))
    {
        return Ok(None);
    }
    let Some(batch) = single_batch(engine, table) else {
        return Ok(None);
    };
    let n = batch.num_rows();
    if n < 50_000 {
        return Ok(None);
    }

    let mut alias_map: AHashMap<&str, &Expr> = fx_map();
    if let Some(exprs) = proj_exprs {
        for e in exprs {
            if let Expr::Alias(inner, name) = e {
                alias_map.insert(name.as_str(), inner.as_ref());
            }
        }
    }
    let is_count_row = match &agg_spec.aggregates[0] {
        AggregateExpr::Count(Expr::Literal(_)) => true,
        AggregateExpr::Count(Expr::Column(c)) => {
            matches!(alias_map.get(c.as_str()), Some(Expr::Literal(_)))
        }
        _ => false,
    };
    if !is_count_row {
        return Ok(None);
    }

    let resolve_col = |ord: usize| -> Option<&str> {
        let n = agg_spec.inputs.get(ord)?.name.as_str();
        match alias_map.get(n) {
            Some(Expr::Column(c)) => Some(c.as_str()),
            None => Some(n),
            _ => None,
        }
    };
    let (Some(k0_name), Some(k1_name)) = (
        resolve_col(agg_spec.group_by[0]),
        resolve_col(agg_spec.group_by[1]),
    ) else {
        return Ok(None);
    };
    let (Ok(i0), Ok(i1)) = (
        batch.schema().index_of(k0_name),
        batch.schema().index_of(k1_name),
    ) else {
        return Ok(None);
    };
    let (Some(a0), Some(a1)) = (
        batch.column(i0).as_any().downcast_ref::<Int64Array>(),
        batch.column(i1).as_any().downcast_ref::<StringArray>(),
    ) else {
        return Ok(None);
    };
    if a0.null_count() > 0 || a1.null_count() > 0 {
        return Ok(None);
    }

    let v0 = a0.values();
    // Pass 1: collect up to `limit` distinct `(k0, k1)` pairs.
    let mut keys: Vec<(i64, &str)> = Vec::with_capacity(limit);
    for r in 0..n {
        let pair = (v0[r], a1.value(r));
        if !keys.contains(&pair) {
            keys.push(pair);
            if keys.len() == limit {
                break;
            }
        }
    }
    let k_len = keys.len();
    let key_i64s: Vec<i64> = keys.iter().map(|&(k, _)| k).collect();

    // Pass 2: count exact occurrences of those `k_len` pairs across all rows in parallel.
    let n_t = num_threads();
    let chunk = n.div_ceil(n_t);
    let keys_ref = &keys;
    let key_i64s_ref = &key_i64s;
    let partial_counts: Vec<Vec<i64>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_t);
        for t in 0..n_t {
            let lo = t * chunk;
            let hi = ((t + 1) * chunk).min(n);
            handles.push(s.spawn(move || {
                let mut local = vec![0i64; k_len];
                for r in lo..hi {
                    let x = v0[r];
                    if key_i64s_ref.contains(&x) {
                        let s_val = a1.value(r);
                        for (j, &(ki, ks)) in keys_ref.iter().enumerate() {
                            if ki == x && ks == s_val {
                                local[j] += 1;
                                break;
                            }
                        }
                    }
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut totals = vec![0i64; k_len];
    for pc in partial_counts {
        for (j, c) in pc.into_iter().enumerate() {
            totals[j] += c;
        }
    }

    let out_k0: Vec<i64> = keys.iter().map(|&(k, _)| k).collect();
    let out_k1: Vec<&str> = keys.iter().map(|&(_, s)| s).collect();
    let f = &agg_spec.output_schema.fields;
    let out = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new(f[0].name.clone(), ArrowDataType::Int64, true),
            ArrowField::new(f[1].name.clone(), ArrowDataType::Utf8, true),
            ArrowField::new(f[2].name.clone(), ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(Int64Array::from(out_k0)),
            Arc::new(StringArray::from(out_k1)),
            Arc::new(Int64Array::from(totals)),
        ],
    )
    .map_err(|e| BoltError::Other(format!("fast_unordered_limit_groupby batch: {e}")))?;
    Ok(Some(QueryHandle::from_record_batch(out)))
}

#[cfg(not(feature = "cuda-stub"))]
fn try_gpu_dict_count_star(
    engine: &Engine,
    table: &str,
    n_rows: usize,
    group_col: &str,
    pred_expr: Option<&Expr>,
    out_names: (&str, &str),
    topk: Option<(bool, usize, usize)>,
) -> BoltResult<Option<QueryHandle>> {
    use std::ffi::c_void;
    use std::ptr;

    use crate::cuda::cuda_sys::{self, CUdeviceptr};
    use crate::cuda::dictionary_any::DictionaryColumnAny;
    use crate::cuda::GpuVec;
    use crate::exec::launch::CudaStream;

    let n_u32 = match u32::try_from(n_rows) {
        Ok(v) if v > 0 => v,
        _ => return Ok(None),
    };

    // Determine optional single-code exclusion (`WHERE col <> ''` or `__idx_col <> k`,
    // optionally conjoined with `__idx_col <> 0` / `> 0` from dict_rewrite).
    let extract_excl = |e: &Expr| -> Option<i32> {
        let Expr::Binary {
            left,
            op: BinaryOp::NotEq,
            right,
        } = e
        else {
            return None;
        };
        let (col, lit) = match (left.as_ref(), right.as_ref()) {
            (Expr::Column(c), Expr::Literal(l)) | (Expr::Literal(l), Expr::Column(c)) => {
                (c.as_str(), l)
            }
            _ => return None,
        };
        if let Some(orig) = col.strip_prefix("__idx_") {
            if orig != group_col {
                return None;
            }
            match *lit {
                Literal::Int32(k) if k > 0 => Some(k),
                Literal::Int64(k) if k > 0 && k <= i64::from(i32::MAX) => Some(k as i32),
                _ => None,
            }
        } else if col == group_col {
            let Literal::Utf8(s) = lit else {
                return None;
            };
            let reg = engine.dict_registry.borrow();
            let dcol = reg.dictionary(table, group_col)?;
            match dcol.dictionary().binary_search(s) {
                Ok(pos) => Some((pos + 1) as i32),
                Err(_) => Some(0),
            }
        } else {
            None
        }
    };
    let is_null_guard = |e: &Expr| -> bool {
        let Expr::Binary { left, op, right } = e else {
            return false;
        };
        if !matches!(op, BinaryOp::NotEq | BinaryOp::Gt) {
            return false;
        }
        let (col, lit) = match (left.as_ref(), right.as_ref()) {
            (Expr::Column(c), Expr::Literal(l)) => (c.as_str(), l),
            _ => return false,
        };
        let Some(orig) = col.strip_prefix("__idx_") else {
            return false;
        };
        orig == group_col && matches!(*lit, Literal::Int32(0) | Literal::Int64(0))
    };

    let excl_code: i32 = match pred_expr {
        None => 0,
        Some(Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        }) => {
            if let Some(k) = extract_excl(left) {
                if is_null_guard(right) {
                    k
                } else {
                    return Ok(None);
                }
            } else if let Some(k) = extract_excl(right) {
                if is_null_guard(left) {
                    k
                } else {
                    return Ok(None);
                }
            } else {
                return Ok(None);
            }
        }
        Some(e) => match extract_excl(e) {
            Some(k) => k,
            None => return Ok(None),
        },
    };

    // Grab resident GPU i32 indices pointer and dictionary cardinality.
    let (idx_ptr, dict_len): (CUdeviceptr, usize) = {
        let reg = engine.dict_registry.borrow();
        let Some(dcol) = reg.dictionary(table, group_col) else {
            return Ok(None);
        };
        let DictionaryColumnAny::I32(dc) = dcol else {
            return Ok(None);
        };
        if dc.n_rows != n_rows || dc.dictionary.is_empty() || dc.dictionary.len() > 4_000_000 {
            return Ok(None);
        }
        (dc.indices.device_ptr(), dc.dictionary.len())
    };

    let ptx = ".version 7.5\n\
.target sm_70\n\
.address_size 64\n\
.visible .entry bolt_dict_hist_u64(\n\
    .param .u32 p_n,\n\
    .param .u64 p_idx,\n\
    .param .s32 p_excl,\n\
    .param .u64 p_cnt\n\
) {\n\
    .reg .pred %p<4>;\n\
    .reg .u32 %r<6>;\n\
    .reg .s32 %rs<3>;\n\
    .reg .u64 %rd<6>;\n\
    ld.param.u32 %r0, [p_n];\n\
    ld.param.u64 %rd0, [p_idx];\n\
    ld.param.s32 %rs0, [p_excl];\n\
    ld.param.u64 %rd1, [p_cnt];\n\
    mov.u32 %r1, %ctaid.x;\n\
    mov.u32 %r2, %ntid.x;\n\
    mov.u32 %r3, %tid.x;\n\
    mad.lo.u32 %r4, %r1, %r2, %r3;\n\
    mov.u32 %r5, %nctaid.x;\n\
    mul.lo.u32 %r5, %r5, %r2;\n\
L_LOOP:\n\
    setp.ge.u32 %p0, %r4, %r0;\n\
    @%p0 bra L_DONE;\n\
    mul.wide.u32 %rd2, %r4, 4;\n\
    add.u64 %rd3, %rd0, %rd2;\n\
    ld.global.s32 %rs1, [%rd3];\n\
    setp.le.s32 %p1, %rs1, 0;\n\
    @%p1 bra L_NEXT;\n\
    setp.eq.s32 %p2, %rs1, %rs0;\n\
    @%p2 bra L_NEXT;\n\
    mul.wide.u32 %rd4, %rs1, 8;\n\
    add.u64 %rd5, %rd1, %rd4;\n\
    atom.global.add.u64 %rd3, [%rd5], 1;\n\
L_NEXT:\n\
    add.u32 %r4, %r4, %r5;\n\
    bra L_LOOP;\n\
L_DONE:\n\
    ret;\n\
}\n";

    let module = crate::exec::module_cache::get_or_build_module(
        "fast_olap_dict_hist",
        "v1".to_string(),
        None,
        || Ok(ptx.to_string()),
    )?;
    let func = module.function("bolt_dict_hist_u64")?;

    let g_cnt = GpuVec::<u64>::zeros(dict_len + 1)?;
    let stream = CudaStream::null_or_default();

    let mut p_n = n_u32;
    let mut p_idx = idx_ptr;
    let mut p_excl = excl_code;
    let mut p_cnt = g_cnt.device_ptr();
    let mut params: [*mut c_void; 4] = [
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_idx as *mut CUdeviceptr as *mut c_void,
        &mut p_excl as *mut i32 as *mut c_void,
        &mut p_cnt as *mut CUdeviceptr as *mut c_void,
    ];

    const BLOCK: u32 = 256;
    let grid = n_u32.div_ceil(BLOCK).clamp(1, 2048);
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

    let counts = g_cnt.to_vec()?;

    let reg = engine.dict_registry.borrow();
    let Some(dcol) = reg.dictionary(table, group_col) else {
        return Ok(None);
    };
    let dict = dcol.dictionary();

    let (key_strs, out_cnts): (Vec<&str>, Vec<i64>) =
        if let Some((descending, k_total, offset)) = topk {
            let mut heap: BinaryHeap<TopKEntry> = BinaryHeap::with_capacity(k_total + 1);
            for (i, &c) in counts[1..].iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let cv = c as i64;
                if heap.len() < k_total {
                    heap.push(TopKEntry {
                        key: SortKeyVal::I64(cv),
                        row: i as u32,
                        descending,
                    });
                } else {
                    let worst = heap.peek().unwrap();
                    let better = match (&worst.key, descending) {
                        (SortKeyVal::I64(wv), false) => cv < *wv,
                        (SortKeyVal::I64(wv), true) => cv > *wv,
                        _ => false,
                    };
                    if better {
                        heap.pop();
                        heap.push(TopKEntry {
                            key: SortKeyVal::I64(cv),
                            row: i as u32,
                            descending,
                        });
                    }
                }
            }
            let mut winners: Vec<TopKEntry> = heap.into_vec();
            winners.sort();
            let mut ks = Vec::with_capacity(k_total.saturating_sub(offset));
            let mut cs = Vec::with_capacity(k_total.saturating_sub(offset));
            for e in winners.into_iter().skip(offset) {
                ks.push(dict[e.row as usize].as_str());
                let SortKeyVal::I64(cv) = e.key else {
                    unreachable!();
                };
                cs.push(cv);
            }
            (ks, cs)
        } else {
            let active = counts[1..].iter().filter(|&&c| c > 0).count();
            let mut ks: Vec<&str> = Vec::with_capacity(active);
            let mut cs: Vec<i64> = Vec::with_capacity(active);
            for (i, &c) in counts[1..].iter().enumerate() {
                if c > 0 {
                    ks.push(dict[i].as_str());
                    cs.push(c as i64);
                }
            }
            (ks, cs)
        };

    let out = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new(out_names.0, ArrowDataType::Utf8, true),
            ArrowField::new(out_names.1, ArrowDataType::Int64, false),
        ])),
        vec![
            Arc::new(StringArray::from(key_strs)),
            Arc::new(Int64Array::from(out_cnts)),
        ],
    )
    .map_err(|e| BoltError::Other(format!("fast_gpu_dict_hist batch: {e}")))?;
    Ok(Some(QueryHandle::from_record_batch(out)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::logical_plan::Field;
    use crate::plan::physical_plan::{ColumnIO, Reg};

    #[test]
    fn fx_hasher_and_hash_bytes_cover_all_lengths() {
        let mut h = FxHasher::default();
        h.write(b"");
        h.write(b"abc");
        h.write(b"abcd");
        h.write(b"abcdefgh");
        h.write(b"abcdefghijklmnop123");
        h.write_u32(42);
        h.write_u64(99);
        h.write_i32(-7);
        h.write_i64(-123456);
        assert_ne!(h.finish(), 0);

        for sample in [
            &b""[..],
            b"a",
            b"abcd",
            b"abcdefgh",
            b"https://example.com/search?q=bolt",
        ] {
            let a = hash_bytes(sample);
            let b = hash_bytes(sample);
            assert_eq!(a, b);
        }
        assert_ne!(hash_bytes(b"hello"), hash_bytes(b"world"));
        assert_ne!(splitmix64(1), splitmix64(2));
    }

    #[test]
    fn cmp_ord_and_row_pred_evaluate_all_variants() {
        assert!(cmp_ord(Ordering::Equal, BinaryOp::Eq));
        assert!(cmp_ord(Ordering::Less, BinaryOp::NotEq));
        assert!(cmp_ord(Ordering::Less, BinaryOp::Lt));
        assert!(cmp_ord(Ordering::Equal, BinaryOp::LtEq));
        assert!(cmp_ord(Ordering::Greater, BinaryOp::Gt));
        assert!(cmp_ord(Ordering::Equal, BinaryOp::GtEq));
        assert!(!cmp_ord(Ordering::Equal, BinaryOp::Add));

        let i32_arr = Int32Array::from(vec![Some(10), Some(20), None]);
        let i64_arr = Int64Array::from(vec![Some(100), Some(200), None]);
        let d32_arr = Date32Array::from(vec![Some(15_000), Some(16_000), None]);
        let str_arr = StringArray::from(vec![Some("foo google bar"), Some("baz"), None]);

        let p_i32 = RowPred::I32Cmp(&i32_arr, BinaryOp::Gt, 15);
        assert!(!p_i32.eval(0));
        assert!(p_i32.eval(1));
        assert!(!p_i32.eval(2));

        let p_i64 = RowPred::I64Cmp(&i64_arr, BinaryOp::LtEq, 100);
        assert!(p_i64.eval(0));
        assert!(!p_i64.eval(1));
        assert!(!p_i64.eval(2));

        let p_d32 = RowPred::Date32Cmp(&d32_arr, BinaryOp::Eq, 15_000);
        assert!(p_d32.eval(0));
        assert!(!p_d32.eval(1));

        let p_str = RowPred::Utf8Cmp(&str_arr, BinaryOp::NotEq, "baz".to_string());
        assert!(p_str.eval(0));
        assert!(!p_str.eval(1));
        assert!(!p_str.eval(2));

        let p_like = RowPred::Utf8LikeSubstr(&str_arr, "google".to_string(), false);
        assert!(p_like.eval(0));
        assert!(!p_like.eval(1));
        assert!(!p_like.eval(2));

        let p_nlike = RowPred::Utf8LikeSubstr(&str_arr, "google".to_string(), true);
        assert!(!p_nlike.eval(0));
        assert!(p_nlike.eval(1));
        assert!(!p_nlike.eval(2));

        let p_nn = RowPred::IsNotNull(&str_arr);
        assert!(p_nn.eval(0));
        assert!(!p_nn.eval(2));

        let p_and = RowPred::And(Box::new(p_d32), Box::new(p_like));
        assert!(p_and.eval(0));
        assert!(!p_and.eval(1));

        let p_or = RowPred::Or(Box::new(p_i32), Box::new(p_i64));
        assert!(p_or.eval(0));
        assert!(p_or.eval(1));
        assert!(!p_or.eval(2));
    }

    #[test]
    fn topk_entry_and_i64_like_ordering() {
        let mut asc = [
            TopKEntry {
                key: SortKeyVal::I64(30),
                row: 0,
                descending: false,
            },
            TopKEntry {
                key: SortKeyVal::I64(10),
                row: 1,
                descending: false,
            },
            TopKEntry {
                key: SortKeyVal::I64(20),
                row: 2,
                descending: false,
            },
        ];
        asc.sort();
        assert_eq!(asc.iter().map(|e| e.row).collect::<Vec<_>>(), vec![1, 2, 0]);

        let mut desc = [
            TopKEntry {
                key: SortKeyVal::I32(1),
                row: 0,
                descending: true,
            },
            TopKEntry {
                key: SortKeyVal::I32(3),
                row: 1,
                descending: true,
            },
        ];
        desc.sort();
        assert_eq!(desc[0].row, 1);

        assert!(SortKeyVal::Str("a".into()) < SortKeyVal::Str("b".into()));
        assert!(SortKeyVal::I64Str(1, "a".into()) < SortKeyVal::I64Str(1, "b".into()));

        let a_i64 = Int64Array::from(vec![7, 8]);
        let a_ns = TimestampNanosecondArray::from(vec![10, 20]);
        let a_us = TimestampMicrosecondArray::from(vec![30, 40]);
        let a_ms = TimestampMillisecondArray::from(vec![50, 60]);
        let a_s = TimestampSecondArray::from(vec![70, 80]);
        let a_i32 = Int32Array::from(vec![1, 2]);
        for (arr, exp) in [
            (&a_i64 as &dyn Array, 7),
            (&a_ns as &dyn Array, 10),
            (&a_us as &dyn Array, 30),
            (&a_ms as &dyn Array, 50),
            (&a_s as &dyn Array, 70),
        ] {
            let wrap = as_i64_like(arr).expect("i64-like");
            assert_eq!(wrap.value(0), exp);
            assert_eq!(wrap.null_count(), 0);
        }
        assert!(as_i64_like(&a_i32).is_none());
    }

    #[test]
    fn unwrap_direct_scan_and_outer_proj_and_linear_offsets() {
        let sp = PhysicalPlan::StringProject {
            table: "hits".into(),
            outputs: vec![StringProjectOutput::Passthrough {
                source: "url".into(),
            }],
            output_schema: Schema {
                fields: vec![Field {
                    name: "url".into(),
                    dtype: DataType::Utf8,
                    nullable: false,
                }],
            },
        };
        let like_node = PhysicalPlan::StringLikeFilter {
            input: Box::new(sp.clone()),
            table: "hits".into(),
            column: "url".into(),
            literal: b"google".to_vec(),
            mode: crate::jit::string_kernel::LikeMode::Contains,
            negated: false,
        };
        let (tbl, pred) = unwrap_direct_scan_for_topk(&like_node).expect("unwrap like");
        assert_eq!(tbl, "hits");
        assert!(matches!(
            pred,
            Some(TopKPred::LikeContains { col: "url", .. })
        ));

        let filter_node = PhysicalPlan::Filter {
            input: Box::new(sp),
            predicate: Expr::Binary {
                left: Box::new(Expr::Column("url".into())),
                op: BinaryOp::NotEq,
                right: Box::new(Expr::Literal(Literal::Utf8(String::new()))),
            },
        };
        let (tbl2, pred2) = unwrap_direct_scan_for_topk(&filter_node).expect("unwrap filter");
        assert_eq!(tbl2, "hits");
        assert!(matches!(pred2, Some(TopKPred::Expr(_))));

        // Outer column projection
        let batch = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                ArrowField::new("a", ArrowDataType::Int32, false),
                ArrowField::new("b", ArrowDataType::Int64, false),
            ])),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(Int64Array::from(vec![10, 20])),
            ],
        )
        .unwrap();
        let out_schema = Schema {
            fields: vec![Field {
                name: "b_alias".into(),
                dtype: DataType::Int64,
                nullable: true,
            }],
        };
        let exprs = [Expr::Alias(
            Box::new(Expr::Column("b".into())),
            "b_alias".into(),
        )];
        let proj = apply_outer_col_proj(batch, Some((&exprs, &out_schema))).unwrap();
        assert_eq!(proj.num_columns(), 1);
        assert_eq!(proj.schema().field(0).name(), "b_alias");

        // Linear offsets extraction (Q35 shape: c, c-1, c-2, c-3)
        let pre = KernelSpec {
            inputs: vec![ColumnIO {
                name: "clientip".into(),
                dtype: DataType::Int32,
            }],
            outputs: vec![
                ColumnIO {
                    name: "k0".into(),
                    dtype: DataType::Int32,
                },
                ColumnIO {
                    name: "k1".into(),
                    dtype: DataType::Int32,
                },
            ],
            ops: vec![
                Op::LoadColumn {
                    dst: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Const {
                    dst: Reg(1),
                    lit: Literal::Int32(1),
                },
                Op::Binary {
                    dst: Reg(2),
                    op: BinaryOp::Sub,
                    lhs: Reg(0),
                    rhs: Reg(1),
                    dtype: DataType::Int32,
                    result_dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(0),
                    col_idx: 0,
                    dtype: DataType::Int32,
                },
                Op::Store {
                    src: Reg(2),
                    col_idx: 1,
                    dtype: DataType::Int32,
                },
            ],
            predicate: None,
            register_count: 3,
            input_has_validity: vec![false],
            output_has_validity: vec![],
        };
        let offs = extract_single_i32_linear_offsets(&pre, &[0, 1]).expect("offsets");
        assert_eq!(offs, vec![0, -1]);
    }
}
