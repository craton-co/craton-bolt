// SPDX-License-Identifier: Apache-2.0

//! Integration tests for `BoltExecutorRuntime` lifecycle, idempotent re-init,
//! argument validation, and clean shutdown.

use craton_spark_jni::engine::{active_runtime, init_executor, shutdown_executor, vram_stats};
use craton_spark_jni::error::SparkJniError;
use parking_lot::Mutex;

static LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

fn can_skip_without_cuda(err: &SparkJniError) -> bool {
    !cfg!(feature = "cuda-stub")
        && matches!(
            err,
            SparkJniError::Cuda(_) | SparkJniError::Unsupported(_) | SparkJniError::Bolt(_)
        )
}

#[test]
fn validation_rejects_bad_init_params_and_uninitialized_access() {
    let _g = LIFECYCLE_LOCK.lock();
    shutdown_executor();

    assert!(matches!(vram_stats(), Err(SparkJniError::Validation(_))));
    assert!(matches!(
        active_runtime(),
        Err(SparkJniError::Validation(_))
    ));

    assert!(matches!(
        init_executor(-1, 0, 0.65, None, false, true),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        init_executor(0, -1024, 0.65, None, false, true),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        init_executor(0, 0, 0.0, None, false, true),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        init_executor(0, 0, 1.5, None, false, true),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        init_executor(0, 0, f64::NAN, None, false, true),
        Err(SparkJniError::Validation(_))
    ));
}

#[test]
fn init_reinit_and_idempotent_shutdown_lifecycle() {
    let _g = LIFECYCLE_LOCK.lock();
    shutdown_executor();

    let res = init_executor(0, 64 * 1024 * 1024, 0.65, None, true, true);
    if let Err(err) = res {
        if can_skip_without_cuda(&err) {
            eprintln!("skipping CUDA lifecycle test (no driver/GPU): {err}");
            return;
        }
        panic!("unexpected init_executor failure: {err}");
    }

    let rt = active_runtime().expect("runtime active after init");
    assert_eq!(rt.gpu_device_id(), 0);
    assert!(rt.allow_hybrid());

    let stats1 = vram_stats().expect("vram_stats succeeds");
    assert_eq!(stats1[0], 0);
    assert!(stats1[1] > 0);

    // Idempotent re-init updates VRAM limit and allow_hybrid without reopening Engine.
    init_executor(0, 32 * 1024 * 1024, 0.50, None, true, false)
        .expect("idempotent re-init succeeds");
    assert!(!rt.allow_hybrid());
    let stats2 = vram_stats().expect("vram_stats after re-init");
    assert_eq!(stats2[1], 32 * 1024 * 1024);

    // Shutdown is idempotent.
    shutdown_executor();
    shutdown_executor();
    assert!(active_runtime().is_err());
}

#[test]
fn engine_stub_and_validation_paths_behave_cleanly() {
    use arrow_array::{Int32Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use craton_spark_jni::engine::{
        execute_plan, execute_plan_on_resident_table, register_broadcast_batch,
        register_resident_table, unregister_broadcast_batch, unregister_resident_table,
        ExecutionStats,
    };
    use std::path::PathBuf;
    use std::sync::Arc;

    let _g = LIFECYCLE_LOCK.lock();
    shutdown_executor();

    let res = init_executor(0, 0, 0.5, Some(PathBuf::from("ptx_cache")), true, true);
    if let Err(err) = res {
        if can_skip_without_cuda(&err) {
            return;
        }
        panic!("unexpected init_executor failure: {err}");
    }

    let rt = active_runtime().unwrap();
    assert_eq!(rt.ptx_cache_dir(), Some(&PathBuf::from("ptx_cache")));
    assert!(rt.ptx_cache_enabled());
    assert!(rt.next_task_table_name(None).starts_with("__input_"));
    assert!(rt
        .next_task_table_name(Some("custom"))
        .starts_with("custom_"));

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1, 2]))]).unwrap();

    // Empty plan rejected.
    assert!(matches!(
        execute_plan(batch.clone(), "   ", None, &[]),
        Err(SparkJniError::Validation(_))
    ));
    // Reserved resident table names rejected.
    assert!(matches!(
        register_resident_table("", batch.clone()),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        register_resident_table("__broadcast_1", batch.clone()),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        register_resident_table("__input_1", batch.clone()),
        Err(SparkJniError::Validation(_))
    ));
    // Negative broadcast ID rejected.
    assert!(matches!(
        register_broadcast_batch(-1, batch.clone()),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        unregister_broadcast_batch(-1),
        Err(SparkJniError::Validation(_))
    ));

    if rt.is_stub() {
        assert!(matches!(
            register_broadcast_batch(1, batch.clone()),
            Err(SparkJniError::Unsupported(_))
        ));
        assert!(unregister_broadcast_batch(1).is_ok());
        assert!(matches!(
            register_resident_table("tbl", batch.clone()),
            Err(SparkJniError::Unsupported(_))
        ));
        assert!(unregister_resident_table("tbl").is_ok());
        assert!(matches!(
            execute_plan_on_resident_table("tbl", "SELECT * FROM __input_0", &[]),
            Err(SparkJniError::Unsupported(_))
        ));
        assert!(matches!(
            execute_plan(batch, "SELECT * FROM __input_0", None, &[]),
            Err(SparkJniError::Unsupported(_))
        ));
    }

    let stats = ExecutionStats {
        gpu_compile_time_ns: 10,
        gpu_kernel_time_ns: 20,
        pcie_transfer_bytes: 30,
        kernel_cache_hits: 1,
        host_fallback_count: 0,
        rows_in: 5,
        rows_out: 4,
        tier_ordinal: 0,
        ..Default::default()
    };
    assert_eq!(stats.to_jni_array(), [10, 20, 30, 1, 0, 5, 4, 0]);

    // Device switch path.
    let _ = init_executor(1, 1024, 0.5, None, false, false);
    shutdown_executor();
}
