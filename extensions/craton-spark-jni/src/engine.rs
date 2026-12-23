// SPDX-License-Identifier: Apache-2.0

//! Executor-wide `craton_bolt::Database` runtime, CUDA Primary Context / stream
//! pool / VRAM semaphore coordination, broadcast table lifecycle, and task-scoped
//! execution.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use craton_bolt::plan::ExecutionTier;
use craton_bolt::{metrics_snapshot, Counter, Database, Engine, MetricsSnapshot, Phase};
use parking_lot::Mutex;

use crate::arrow_ffi::{coalesce_batches, estimate_batch_bytes};
use crate::context::{
    CudaPrimaryContextGuard, OwnedVramLease, StreamPool, VramLease, VramSemaphore,
    DEFAULT_STREAM_POOL_SIZE,
};
use crate::error::{SparkJniError, SparkJniResult};
use crate::gpu4j_interop::DeviceColumnRegistry;
use crate::plan_bridge;

/// Minimum row count per slice when splitting stateless batches under VRAM pressure.
pub const MIN_VRAM_CHUNK_ROWS: usize = 16_384;

/// Maximum backoff attempts when `VramSemaphore` is temporarily contended by peers.
const VRAM_ACQUIRE_MAX_RETRIES: u32 = 4;

/// Process-wide executor runtime singleton (Spark launches one Executor JVM per process).
static RUNTIME: Mutex<Option<Arc<BoltExecutorRuntime>>> = Mutex::new(None);

/// Per-execution telemetry returned to Spark SQL UI metrics.
///
/// `vram_pressure_fallbacks` and `unreserved_fallback_bytes` are tracked for
/// Rust callers; [`Self::to_jni_array`] stays fixed at 8 elements to preserve
/// the existing `BoltJniBridge.executePlanFfi` JNI ABI.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExecutionStats {
    pub gpu_compile_time_ns: i64,
    pub gpu_kernel_time_ns: i64,
    pub pcie_transfer_bytes: i64,
    pub kernel_cache_hits: i64,
    pub host_fallback_count: i64,
    pub rows_in: i64,
    pub rows_out: i64,
    pub tier_ordinal: i64,
    /// Number of times `VramSemaphore` reservation failed after bounded backoff.
    pub vram_pressure_fallbacks: i64,
    /// Reservation bytes (`batch_bytes * 2`) bypassed on unreserved fallback.
    pub unreserved_fallback_bytes: i64,
}

/// Snapshot of executor VRAM reservation and pressure-fallback telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramStats {
    pub reserved_bytes: u64,
    pub max_vram_bytes: u64,
    pub total_device_bytes: u64,
    pub vram_pressure_fallbacks: u64,
    pub unreserved_fallback_bytes: u64,
}

impl ExecutionStats {
    /// Pack statistics into the fixed 8-element `jlong[]` ABI returned by `executePlanFfi`.
    pub fn to_jni_array(&self) -> [i64; 8] {
        [
            self.gpu_compile_time_ns,
            self.gpu_kernel_time_ns,
            self.pcie_transfer_bytes,
            self.kernel_cache_hits,
            self.host_fallback_count,
            self.rows_in,
            self.rows_out,
            self.tier_ordinal,
        ]
    }

    fn accumulate(&mut self, other: &Self) {
        self.gpu_compile_time_ns = self
            .gpu_compile_time_ns
            .saturating_add(other.gpu_compile_time_ns);
        self.gpu_kernel_time_ns = self
            .gpu_kernel_time_ns
            .saturating_add(other.gpu_kernel_time_ns);
        self.pcie_transfer_bytes = self
            .pcie_transfer_bytes
            .saturating_add(other.pcie_transfer_bytes);
        self.kernel_cache_hits = self
            .kernel_cache_hits
            .saturating_add(other.kernel_cache_hits);
        self.host_fallback_count = self
            .host_fallback_count
            .saturating_add(other.host_fallback_count);
        self.rows_in = self.rows_in.saturating_add(other.rows_in);
        self.rows_out = self.rows_out.saturating_add(other.rows_out);
        self.tier_ordinal = self.tier_ordinal.max(other.tier_ordinal);
        self.vram_pressure_fallbacks = self
            .vram_pressure_fallbacks
            .saturating_add(other.vram_pressure_fallbacks);
        self.unreserved_fallback_bytes = self
            .unreserved_fallback_bytes
            .saturating_add(other.unreserved_fallback_bytes);
    }
}

/// Executor-wide Bolt runtime coordinating concurrent Spark task threads over a
/// single `craton_bolt::Database` worker.
pub struct BoltExecutorRuntime {
    gpu_device_id: i32,
    allow_hybrid: AtomicBool,
    ptx_cache_dir: Option<PathBuf>,
    ptx_cache_enabled: bool,
    broadcast_ids: Mutex<HashSet<i64>>,
    broadcast_leases: Mutex<HashMap<i64, OwnedVramLease>>,
    resident_leases: Mutex<HashMap<String, OwnedVramLease>>,
    vram_pressure_fallbacks: AtomicU64,
    unreserved_fallback_bytes: AtomicU64,
    next_task_seq: AtomicU64,
    db: Option<Database>,
    stream_pool: StreamPool,
    vram_semaphore: Arc<VramSemaphore>,
    // Must remain last: Rust drops fields in declaration order, so Bolt's
    // Database and StreamPool tear down before releasing the primary context.
    context_guard: CudaPrimaryContextGuard,
}

impl BoltExecutorRuntime {
    /// CUDA device ordinal bound by this runtime.
    pub fn gpu_device_id(&self) -> i32 {
        self.gpu_device_id
    }

    /// True when compiled/running in `cuda-stub` mode without a live `Database`.
    pub fn is_stub(&self) -> bool {
        self.context_guard.is_stub()
    }

    /// Whether `ExecutionTier::Hybrid` plans are enabled by executor configuration.
    pub fn allow_hybrid(&self) -> bool {
        self.allow_hybrid.load(Ordering::Acquire)
    }

    /// Configured on-disk PTX cache directory, if any.
    pub fn ptx_cache_dir(&self) -> Option<&PathBuf> {
        self.ptx_cache_dir.as_ref()
    }

    /// Whether persistent on-disk PTX caching was enabled.
    pub fn ptx_cache_enabled(&self) -> bool {
        self.ptx_cache_enabled
    }

    /// Borrow the executor-wide CUDA stream pool.
    pub fn stream_pool(&self) -> &StreamPool {
        &self.stream_pool
    }

    /// Borrow the executor-wide atomic VRAM semaphore.
    pub fn vram_semaphore(&self) -> &VramSemaphore {
        &self.vram_semaphore
    }

    /// Current `(reserved_bytes, max_vram_bytes, total_device_bytes)` snapshot.
    pub fn vram_stats(&self) -> (u64, u64, u64) {
        self.vram_semaphore.stats()
    }

    /// Extended VRAM reservation and pressure-fallback telemetry snapshot.
    pub fn detailed_vram_stats(&self) -> VramStats {
        let (reserved_bytes, max_vram_bytes, total_device_bytes) = self.vram_semaphore.stats();
        VramStats {
            reserved_bytes,
            max_vram_bytes,
            total_device_bytes,
            vram_pressure_fallbacks: self.vram_pressure_fallbacks.load(Ordering::Acquire),
            unreserved_fallback_bytes: self.unreserved_fallback_bytes.load(Ordering::Acquire),
        }
    }

    fn record_unreserved_fallback(&self, req_bytes: u64, stats: &mut ExecutionStats) {
        self.vram_pressure_fallbacks.fetch_add(1, Ordering::AcqRel);
        self.unreserved_fallback_bytes
            .fetch_add(req_bytes, Ordering::AcqRel);
        stats.host_fallback_count = stats.host_fallback_count.saturating_add(1);
        stats.vram_pressure_fallbacks = stats.vram_pressure_fallbacks.saturating_add(1);
        stats.unreserved_fallback_bytes = stats
            .unreserved_fallback_bytes
            .saturating_add(clamp_u64_to_i64(req_bytes));
    }

    /// Allocate a unique, process-wide task-scoped table name.
    pub fn next_task_table_name(&self, prefix: Option<&str>) -> String {
        let seq = self.next_task_seq.fetch_add(1, Ordering::Relaxed);
        let base = prefix
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("__input");
        format!("{base}_{seq}")
    }
}

/// RAII guard inside `db.with_engine` that removes a task-scoped input table
/// on scope exit, preventing table-registry leaks on query error or unwind.
struct EngineTableGuard<'a> {
    engine: &'a mut Engine,
    table_name: String,
}

impl Drop for EngineTableGuard<'_> {
    fn drop(&mut self) {
        if !self.table_name.is_empty() {
            let _ = self.engine.deregister_table(&self.table_name);
        }
    }
}

fn compute_max_vram_bytes(
    total_vram: u64,
    vram_limit_bytes: i64,
    vram_fraction: f64,
) -> SparkJniResult<u64> {
    if vram_limit_bytes < 0 {
        return Err(SparkJniError::Validation(format!(
            "vram_limit_bytes must be non-negative, got {vram_limit_bytes}"
        )));
    }
    if !vram_fraction.is_finite() || vram_fraction <= 0.0 || vram_fraction > 1.0 {
        return Err(SparkJniError::Validation(format!(
            "vram_fraction must be in (0.0, 1.0], got {vram_fraction}"
        )));
    }
    if vram_limit_bytes > 0 {
        let requested = vram_limit_bytes as u64;
        Ok(if total_vram > 0 {
            requested.min(total_vram)
        } else {
            requested
        })
    } else {
        let scaled = ((total_vram as f64) * vram_fraction).floor();
        let bytes = if scaled.is_finite() && scaled >= 0.0 {
            scaled as u64
        } else {
            0
        };
        Ok(bytes.min(total_vram))
    }
}

/// Initialize (or idempotently update) the executor-wide [`BoltExecutorRuntime`].
pub fn init_executor(
    gpu_device_id: i32,
    vram_limit_bytes: i64,
    vram_fraction: f64,
    ptx_cache_dir: Option<PathBuf>,
    ptx_cache_enabled: bool,
    allow_hybrid: bool,
) -> SparkJniResult<()> {
    if gpu_device_id < 0 {
        return Err(SparkJniError::Validation(format!(
            "gpu_device_id must be non-negative, got {gpu_device_id}"
        )));
    }

    let mut slot = RUNTIME.lock();
    if let Some(existing) = slot.as_ref() {
        if existing.gpu_device_id == gpu_device_id {
            let max_vram = compute_max_vram_bytes(
                existing.context_guard.total_vram_bytes(),
                vram_limit_bytes,
                vram_fraction,
            )?;
            existing.vram_semaphore.update_limit(max_vram);
            existing.allow_hybrid.store(allow_hybrid, Ordering::Release);
            return Ok(());
        }
        // Device changed: close and drop the old Bolt Database before opening a
        // new one so Bolt's single-Engine-per-process permit is released first.
        DeviceColumnRegistry::global().clear_all();
        DeviceColumnRegistry::global().detach_vram_semaphore();
        if let Some(old) = slot.take() {
            if let Some(db) = &old.db {
                db.close();
            }
        }
    }

    let context_guard = CudaPrimaryContextGuard::retain(gpu_device_id)?;
    let is_stub = context_guard.is_stub();
    let total_vram = context_guard.total_vram_bytes();
    let max_vram_bytes = compute_max_vram_bytes(total_vram, vram_limit_bytes, vram_fraction)?;
    let stream_pool = StreamPool::for_context(DEFAULT_STREAM_POOL_SIZE, &context_guard)?;
    let vram_semaphore = Arc::new(VramSemaphore::new(total_vram, max_vram_bytes));

    let db = if is_stub {
        None
    } else {
        let mut builder = Engine::builder().device(gpu_device_id);
        if max_vram_bytes > 0 {
            builder = builder.memory_budget(max_vram_bytes as usize);
        }
        if ptx_cache_enabled {
            if let Some(ref dir) = ptx_cache_dir {
                builder = builder.persistent_cache(dir.clone());
            }
        }
        Some(Database::open(builder)?)
    };

    DeviceColumnRegistry::global().attach_vram_semaphore(Arc::clone(&vram_semaphore));

    *slot = Some(Arc::new(BoltExecutorRuntime {
        gpu_device_id,
        allow_hybrid: AtomicBool::new(allow_hybrid),
        ptx_cache_dir,
        ptx_cache_enabled,
        broadcast_ids: Mutex::new(HashSet::new()),
        broadcast_leases: Mutex::new(HashMap::new()),
        resident_leases: Mutex::new(HashMap::new()),
        vram_pressure_fallbacks: AtomicU64::new(0),
        unreserved_fallback_bytes: AtomicU64::new(0),
        next_task_seq: AtomicU64::new(1),
        db,
        stream_pool,
        vram_semaphore,
        context_guard,
    }));
    Ok(())
}

/// Shut down the executor runtime, releasing `gpu4j` handles, Bolt's worker
/// thread, and the retained CUDA Primary Context. Idempotent.
pub fn shutdown_executor() {
    DeviceColumnRegistry::global().clear_all();
    DeviceColumnRegistry::global().detach_vram_semaphore();
    let old = RUNTIME.lock().take();
    if let Some(rt) = old {
        if let Some(db) = &rt.db {
            db.close();
        }
    }
}

/// Clone an `Arc` handle to the active [`BoltExecutorRuntime`].
pub fn active_runtime() -> SparkJniResult<Arc<BoltExecutorRuntime>> {
    RUNTIME.lock().clone().ok_or_else(|| {
        SparkJniError::Validation(
            "Bolt executor runtime is not initialized; call initExecutor() first".to_owned(),
        )
    })
}

/// Return `[reserved_bytes, max_vram_bytes, total_device_bytes]`.
pub fn vram_stats() -> SparkJniResult<[i64; 3]> {
    let rt = active_runtime()?;
    let (reserved, max_vram, total) = rt.vram_stats();
    Ok([
        clamp_u64_to_i64(reserved),
        clamp_u64_to_i64(max_vram),
        clamp_u64_to_i64(total),
    ])
}

#[inline]
fn clamp_u64_to_i64(v: u64) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

#[inline]
fn clamp_usize_to_i64(v: usize) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn broadcast_table_name(broadcast_id: i64) -> SparkJniResult<String> {
    if broadcast_id < 0 {
        return Err(SparkJniError::Validation(format!(
            "broadcast_id must be non-negative, got {broadcast_id}"
        )));
    }
    Ok(format!("__broadcast_{broadcast_id}"))
}

/// Register or replace a Spark broadcast-side batch under `__broadcast_<id>`.
pub fn register_broadcast_batch(broadcast_id: i64, batch: RecordBatch) -> SparkJniResult<()> {
    let table_name = broadcast_table_name(broadcast_id)?;
    let rt = active_runtime()?;
    let db = rt.db.as_ref().ok_or_else(|| {
        SparkJniError::Unsupported(
            "cuda-stub mode: broadcast registration requires a live CUDA Bolt runtime".to_owned(),
        )
    })?;

    let batch_bytes = estimate_batch_bytes(&batch) as u64;
    // Acquire the new lease before replacing so pressure cannot drop the old entry's lease.
    let lease = acquire_table_vram_lease(&rt, batch_bytes, &table_name)?;
    let tname = table_name.clone();
    db.with_engine(move |engine| engine.replace_table(tname, batch))??;
    rt.broadcast_ids.lock().insert(broadcast_id);
    replace_vram_lease(&rt.broadcast_leases, broadcast_id, batch_bytes, lease);
    Ok(())
}

/// Unregister a previously registered Spark broadcast batch (idempotent).
pub fn unregister_broadcast_batch(broadcast_id: i64) -> SparkJniResult<()> {
    let table_name = broadcast_table_name(broadcast_id)?;
    let rt = active_runtime()?;
    rt.broadcast_ids.lock().remove(&broadcast_id);
    rt.broadcast_leases.lock().remove(&broadcast_id);
    if let Some(db) = rt.db.as_ref() {
        db.with_engine(move |engine| {
            let _ = engine.deregister_table(&table_name);
        })?;
    }
    Ok(())
}

fn validate_resident_table_name(table_name: &str) -> SparkJniResult<String> {
    let trimmed = table_name.trim();
    if trimmed.is_empty() {
        return Err(SparkJniError::Validation(
            "resident table_name cannot be empty".to_owned(),
        ));
    }
    if trimmed.starts_with("__broadcast_") || trimmed.starts_with("__input_") {
        return Err(SparkJniError::Validation(format!(
            "resident table_name cannot use reserved prefix: {trimmed}"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Upload an Arrow batch into GPU VRAM once as a persistent resident `GpuTable`.
/// Subsequent queries targeting `table_name` run directly on device memory with zero H2D copy.
pub fn register_resident_table(table_name: &str, batch: RecordBatch) -> SparkJniResult<i64> {
    let clean_name = validate_resident_table_name(table_name)?;
    let rows = clamp_usize_to_i64(batch.num_rows());
    // Materialize into Rust-owned Arrow buffers so the caller's FFI release
    // callback runs immediately and JVM off-heap allocators are not pinned.
    let owned_batch = if batch.num_rows() == 0 {
        RecordBatch::new_empty(batch.schema())
    } else {
        let empty = batch.slice(0, 0);
        arrow_select::concat::concat_batches(&batch.schema(), &[empty, batch])?
    };
    let rt = active_runtime()?;
    let db = rt.db.as_ref().ok_or_else(|| {
        SparkJniError::Unsupported(
            "cuda-stub mode: resident GPU table caching requires a live CUDA Bolt runtime"
                .to_owned(),
        )
    })?;
    let batch_bytes = estimate_batch_bytes(&owned_batch) as u64;
    // Acquire the new lease before replacing so pressure cannot drop the old entry's lease.
    let lease = acquire_table_vram_lease(&rt, batch_bytes, &clean_name)?;
    let reg_name = clean_name.clone();
    db.with_engine(move |engine| engine.replace_table(reg_name, owned_batch))??;
    replace_vram_lease(&rt.resident_leases, clean_name, batch_bytes, lease);
    Ok(rows)
}

/// Remove a previously cached resident GPU table (idempotent).
pub fn unregister_resident_table(table_name: &str) -> SparkJniResult<()> {
    let clean_name = validate_resident_table_name(table_name)?;
    let rt = active_runtime()?;
    rt.resident_leases.lock().remove(&clean_name);
    if let Some(db) = rt.db.as_ref() {
        db.with_engine(move |engine| {
            let _ = engine.deregister_table(&clean_name);
        })?;
    }
    Ok(())
}

fn tier_to_ordinal(tier: ExecutionTier) -> i64 {
    match tier {
        ExecutionTier::Gpu => 0,
        ExecutionTier::Hybrid => 1,
        ExecutionTier::Host => 2,
    }
}

fn compile_micros_sum(snap: &MetricsSnapshot) -> u64 {
    snap.histogram(Phase::Parse).sum_micros
        + snap.histogram(Phase::Plan).sum_micros
        + snap.histogram(Phase::Lower).sum_micros
        + snap.histogram(Phase::Codegen).sum_micros
        + snap.histogram(Phase::PtxLoad).sum_micros
}

/// Estimate PCIe H2D+D2H transfer bytes (`0` when Bolt planned `Host` execution
/// or triggered a runtime host fallback).
pub fn estimate_pcie_transfer_bytes(
    tier: ExecutionTier,
    host_fallbacks: u64,
    in_bytes: usize,
    out_bytes: usize,
) -> usize {
    if matches!(tier, ExecutionTier::Host) || host_fallbacks > 0 {
        0
    } else {
        in_bytes.saturating_add(out_bytes)
    }
}

fn retry_vram_acquire<T>(
    sem: &VramSemaphore,
    bytes: u64,
    mut try_once: impl FnMut() -> Option<T>,
) -> Option<T> {
    if let Some(lease) = try_once() {
        return Some(lease);
    }
    let (_, max_vram, _) = sem.stats();
    if bytes > max_vram {
        return None;
    }
    for attempt in 0..VRAM_ACQUIRE_MAX_RETRIES {
        thread::yield_now();
        thread::sleep(Duration::from_micros(250 << attempt));
        if let Some(lease) = try_once() {
            return Some(lease);
        }
    }
    None
}

fn try_acquire_vram_with_backoff(sem: &VramSemaphore, bytes: u64) -> Option<VramLease<'_>> {
    retry_vram_acquire(sem, bytes, || sem.try_acquire(bytes))
}

fn acquire_table_vram_lease(
    rt: &BoltExecutorRuntime,
    batch_bytes: u64,
    label: &str,
) -> SparkJniResult<Option<OwnedVramLease>> {
    if batch_bytes == 0 {
        return Ok(None);
    }
    retry_vram_acquire(&rt.vram_semaphore, batch_bytes, || {
        rt.vram_semaphore.try_acquire_owned(batch_bytes)
    })
    .map(Some)
    .ok_or_else(|| {
        let (reserved, limit, total) = rt.vram_stats();
        SparkJniError::VramExhausted(format!(
            "{label} requires {batch_bytes} bytes, exceeding VRAM semaphore \
             (reserved={reserved}, limit={limit}, total={total})"
        ))
    })
}

fn replace_vram_lease<K: Eq + std::hash::Hash>(
    leases: &Mutex<HashMap<K, OwnedVramLease>>,
    key: K,
    batch_bytes: u64,
    lease: Option<OwnedVramLease>,
) {
    let mut map = leases.lock();
    match lease {
        Some(l) => {
            map.insert(key, l);
        }
        None => {
            debug_assert_eq!(batch_bytes, 0);
            map.remove(&key);
        }
    }
}

struct EngineCallMetrics {
    out_batch: RecordBatch,
    tier: ExecutionTier,
    compile_ns: u64,
    kernel_ns: u64,
    cache_hits: u64,
    host_fallbacks: u64,
}

fn execute_single_slice_on_bolt(
    db: &Database,
    input_batch: RecordBatch,
    table_name: &str,
    sql_exec: &str,
) -> SparkJniResult<(RecordBatch, ExecutionStats)> {
    let rows_in = input_batch.num_rows();
    let in_bytes = estimate_batch_bytes(&input_batch);
    let reg_name = table_name.to_owned();
    let sql_owned = sql_exec.to_owned();

    let call = db.with_engine(move |engine| {
        engine.replace_table(reg_name.clone(), input_batch)?;
        let guard = EngineTableGuard {
            engine,
            table_name: reg_name,
        };
        run_sql_on_engine(guard.engine, &sql_owned)
    })??;

    let stats = build_execution_stats(&call, rows_in, in_bytes);
    Ok((call.out_batch, stats))
}

/// Execute a Track A SQL or Track B JSON subplan directly against an in-VRAM
/// resident GPU table (`register_resident_table`), with zero PCIe H2D transfer.
pub fn execute_plan_on_resident_table(
    table_name: &str,
    plan_json_or_sql: &str,
    broadcast_ids: &[i64],
) -> SparkJniResult<(RecordBatch, ExecutionStats)> {
    let clean_name = validate_resident_table_name(table_name)?;
    let rt = active_runtime()?;
    let db = rt.db.as_ref().ok_or_else(|| {
        SparkJniError::Unsupported(
            "cuda-stub mode: resident GPU table execution requires a live CUDA Bolt runtime"
                .to_owned(),
        )
    })?;
    let sql = plan_bridge::compile_plan_to_sql(
        plan_json_or_sql,
        plan_bridge::DEFAULT_INPUT_TABLE,
        &clean_name,
        broadcast_ids,
    )?;
    run_sql_on_db(db, sql, 0, 0)
}

fn run_sql_on_engine(
    engine: &Engine,
    sql_exec: &str,
) -> craton_bolt::BoltResult<EngineCallMetrics> {
    measure_engine_call(|| engine.sql(sql_exec))
}

fn measure_engine_call(
    f: impl FnOnce() -> craton_bolt::BoltResult<craton_bolt::QueryHandle>,
) -> craton_bolt::BoltResult<EngineCallMetrics> {
    let before = metrics_snapshot();
    let t0 = Instant::now();
    let handle = f()?;
    let elapsed_ns = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let after = metrics_snapshot();

    let tier = handle.planned_execution_tier();
    let out_batch = handle.into_record_batch();

    let compile_us = compile_micros_sum(&after).saturating_sub(compile_micros_sum(&before));
    let compile_ns = compile_us.saturating_mul(1_000);
    let exec_us = after
        .histogram(Phase::Execute)
        .sum_micros
        .saturating_sub(before.histogram(Phase::Execute).sum_micros);
    let kernel_ns = if exec_us > 0 {
        exec_us.saturating_mul(1_000)
    } else {
        elapsed_ns.saturating_sub(compile_ns)
    };

    let cache_hits = after
        .counter(Counter::PtxCacheHits)
        .saturating_sub(before.counter(Counter::PtxCacheHits));
    let host_fallbacks = after
        .counter(Counter::HostFallbacksTotal)
        .saturating_sub(before.counter(Counter::HostFallbacksTotal));

    Ok(EngineCallMetrics {
        out_batch,
        tier,
        compile_ns,
        kernel_ns,
        cache_hits,
        host_fallbacks,
    })
}

fn build_execution_stats(
    call: &EngineCallMetrics,
    rows_in: usize,
    in_bytes: usize,
) -> ExecutionStats {
    let rows_out = call.out_batch.num_rows();
    let out_bytes = estimate_batch_bytes(&call.out_batch);
    let pcie_bytes =
        estimate_pcie_transfer_bytes(call.tier, call.host_fallbacks, in_bytes, out_bytes);

    ExecutionStats {
        gpu_compile_time_ns: clamp_u64_to_i64(call.compile_ns),
        gpu_kernel_time_ns: clamp_u64_to_i64(call.kernel_ns),
        pcie_transfer_bytes: clamp_usize_to_i64(pcie_bytes),
        kernel_cache_hits: clamp_u64_to_i64(call.cache_hits),
        host_fallback_count: clamp_u64_to_i64(call.host_fallbacks),
        rows_in: clamp_usize_to_i64(rows_in),
        rows_out: clamp_usize_to_i64(rows_out),
        tier_ordinal: tier_to_ordinal(call.tier),
        ..Default::default()
    }
}

fn run_sql_on_db(
    db: &Database,
    sql_exec: String,
    rows_in: usize,
    in_bytes: usize,
) -> SparkJniResult<(RecordBatch, ExecutionStats)> {
    let call = db.with_engine(move |engine| run_sql_on_engine(engine, &sql_exec))??;
    let stats = build_execution_stats(&call, rows_in, in_bytes);
    Ok((call.out_batch, stats))
}

/// Generic VRAM-aware execution driver used by [`execute_plan`] (and directly
/// testable in concurrency/VRAM stress tests without requiring CUDA hardware).
///
/// Reserves `batch_bytes * 2` on `rt.vram_semaphore()`. If the reservation
/// exceeds available VRAM:
/// - For stateless `Filter`/`Project` pipelines with `num_rows() > MIN_VRAM_CHUNK_ROWS`,
///   splits into sequential slices of `max(num_rows / 4, MIN_VRAM_CHUNK_ROWS)` rows.
/// - For stateful queries (or small batches), runs directly with clean fallback.
pub fn execute_with_vram_control<F>(
    rt: &BoltExecutorRuntime,
    input_batch: RecordBatch,
    plan_json_or_sql: &str,
    mut run_slice: F,
) -> SparkJniResult<(RecordBatch, ExecutionStats)>
where
    F: FnMut(RecordBatch) -> SparkJniResult<(RecordBatch, ExecutionStats)>,
{
    let batch_bytes = estimate_batch_bytes(&input_batch) as u64;
    let required_vram = batch_bytes.saturating_mul(2);

    if let Some(_vram_lease) = try_acquire_vram_with_backoff(&rt.vram_semaphore, required_vram) {
        // Note (W1-B-001): `craton_bolt::Database::with_engine` still serializes SQL
        // execution internally until upstream exposes `Engine::sql_on_stream`.
        let _stream_lease = rt.stream_pool.checkout()?;
        return run_slice(input_batch);
    }

    let num_rows = input_batch.num_rows();
    let stateless = plan_bridge::is_stateless_pipeline(plan_json_or_sql);
    if !stateless || num_rows <= MIN_VRAM_CHUNK_ROWS {
        log::debug!(
            "VRAM semaphore tight after backoff (required={required_vram}); running stateful/small batch via unreserved fallback"
        );
        let _stream_lease = rt.stream_pool.checkout()?;
        let (out, mut stats) = run_slice(input_batch)?;
        rt.record_unreserved_fallback(required_vram, &mut stats);
        return Ok((out, stats));
    }

    // Stateless Filter/Project pipeline: split into sequential slices (`row_count / 4`, min 16384).
    let chunk_rows = (num_rows / 4).max(MIN_VRAM_CHUNK_ROWS);
    let mut outputs = Vec::with_capacity(num_rows.div_ceil(chunk_rows));
    let mut total_stats = ExecutionStats::default();

    let mut offset = 0usize;
    while offset < num_rows {
        let len = chunk_rows.min(num_rows - offset);
        let slice = input_batch.slice(offset, len);
        let slice_req = (estimate_batch_bytes(&slice) as u64).saturating_mul(2);

        let lease: Option<VramLease<'_>> =
            try_acquire_vram_with_backoff(&rt.vram_semaphore, slice_req);
        if lease.is_none() && len > MIN_VRAM_CHUNK_ROWS {
            // Subdivide once more down to MIN_VRAM_CHUNK_ROWS when concurrent pressure is high.
            let mut sub_off = 0usize;
            while sub_off < len {
                let sub_len = MIN_VRAM_CHUNK_ROWS.min(len - sub_off);
                let sub_slice = slice.slice(sub_off, sub_len);
                let sub_req = (estimate_batch_bytes(&sub_slice) as u64).saturating_mul(2);
                let sub_lease = try_acquire_vram_with_backoff(&rt.vram_semaphore, sub_req);
                let _stream_lease = rt.stream_pool.checkout()?;
                let (out, mut stats) = run_slice(sub_slice)?;
                if sub_lease.is_none() {
                    rt.record_unreserved_fallback(sub_req, &mut stats);
                }
                outputs.push(out);
                total_stats.accumulate(&stats);
                drop(sub_lease);
                sub_off += sub_len;
            }
        } else {
            let _stream_lease = rt.stream_pool.checkout()?;
            let (out, mut stats) = run_slice(slice)?;
            if lease.is_none() {
                rt.record_unreserved_fallback(slice_req, &mut stats);
            }
            outputs.push(out);
            total_stats.accumulate(&stats);
            drop(lease);
        }
        offset += len;
    }

    let merged = coalesce_batches(&outputs)?;
    Ok((merged, total_stats))
}

/// Execute a Track A SQL query or Track B JSON Subplan against `input_batch`
/// (and optional executor-cached `broadcast_ids`), returning the output
/// `RecordBatch` and per-execution telemetry.
pub fn execute_plan(
    input_batch: RecordBatch,
    plan_json_or_sql: &str,
    input_table_name: Option<&str>,
    broadcast_ids: &[i64],
) -> SparkJniResult<(RecordBatch, ExecutionStats)> {
    if plan_json_or_sql.trim().is_empty() {
        return Err(SparkJniError::Validation(
            "plan payload cannot be empty".to_owned(),
        ));
    }
    let rt = active_runtime()?;
    let db = rt.db.as_ref().ok_or_else(|| {
        SparkJniError::Unsupported(
            "cuda-stub mode: plan execution requires a live CUDA Bolt runtime".to_owned(),
        )
    })?;

    if !broadcast_ids.is_empty() {
        let active_broadcasts = rt.broadcast_ids.lock();
        for &bid in broadcast_ids {
            if bid < 0 {
                return Err(SparkJniError::Validation(format!(
                    "broadcast_id must be non-negative, got {bid}"
                )));
            }
            if !active_broadcasts.contains(&bid) {
                return Err(SparkJniError::Validation(format!(
                    "broadcast_id {bid} is not registered on this executor"
                )));
            }
        }
    }

    let source_table = input_table_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(plan_bridge::DEFAULT_INPUT_TABLE);
    let task_table = rt.next_task_table_name(Some(source_table));
    let sql = plan_bridge::compile_plan_to_sql(
        plan_json_or_sql,
        source_table,
        &task_table,
        broadcast_ids,
    )?;

    execute_with_vram_control(&rt, input_batch, plan_json_or_sql, |slice| {
        execute_single_slice_on_bolt(db, slice, &task_table, &sql)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_and_metrics_helpers_work_without_gpu() {
        assert_eq!(tier_to_ordinal(ExecutionTier::Gpu), 0);
        assert_eq!(tier_to_ordinal(ExecutionTier::Hybrid), 1);
        assert_eq!(tier_to_ordinal(ExecutionTier::Host), 2);

        let snap = metrics_snapshot();
        let _ = compile_micros_sum(&snap);

        let err =
            measure_engine_call(|| Err(craton_bolt::BoltError::Unsupported("stub".to_owned())));
        assert!(err.is_err());
    }

    #[test]
    fn replace_table_lease_preserves_old_entry_under_pressure() {
        let rt = BoltExecutorRuntime {
            gpu_device_id: 0,
            allow_hybrid: AtomicBool::new(true),
            ptx_cache_dir: None,
            ptx_cache_enabled: false,
            broadcast_ids: Mutex::new(HashSet::new()),
            broadcast_leases: Mutex::new(HashMap::new()),
            resident_leases: Mutex::new(HashMap::new()),
            vram_pressure_fallbacks: AtomicU64::new(0),
            unreserved_fallback_bytes: AtomicU64::new(0),
            next_task_seq: AtomicU64::new(1),
            db: None,
            stream_pool: StreamPool::new(1, true).unwrap(),
            vram_semaphore: Arc::new(VramSemaphore::new(4_096, 1_024)),
            context_guard: CudaPrimaryContextGuard::retain(0).unwrap(),
        };

        let first = acquire_table_vram_lease(&rt, 600, "tbl").unwrap();
        assert!(first.is_some());
        replace_vram_lease(&rt.resident_leases, "tbl".to_owned(), 600, first);
        assert_eq!(rt.vram_stats().0, 600);

        // Replacement needing 700 bytes exceeds remaining 424 bytes: returns VramExhausted
        // and leaves the old 600-byte lease intact.
        let err = acquire_table_vram_lease(&rt, 700, "tbl").err().unwrap();
        assert!(matches!(err, SparkJniError::VramExhausted(_)));
        assert_eq!(rt.vram_stats().0, 600);
        assert!(rt.resident_leases.lock().contains_key("tbl"));

        // Replacing with an empty (0-byte) batch releases the old lease.
        let empty = acquire_table_vram_lease(&rt, 0, "tbl").unwrap();
        assert!(empty.is_none());
        replace_vram_lease(&rt.resident_leases, "tbl".to_owned(), 0, empty);
        assert_eq!(rt.vram_stats().0, 0);
        assert!(!rt.resident_leases.lock().contains_key("tbl"));
    }
}
