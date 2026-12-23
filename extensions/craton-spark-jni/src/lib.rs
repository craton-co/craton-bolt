// SPDX-License-Identifier: Apache-2.0

//! JNI native bridge between Apache Spark / CratonVM and the Craton Bolt GPU SQL engine.

pub mod arrow_ffi;
pub mod context;
pub mod engine;
pub mod error;
pub mod gpu4j_interop;
pub mod plan_bridge;

use std::path::PathBuf;
use std::ptr;

use jni::objects::{JClass, JLongArray, JString};
use jni::sys::{jboolean, jdouble, jint, jlong, jlongArray, jsize, jstring, JNI_FALSE};
use jni::JNIEnv;

use crate::error::{jni_catch_unwind, SparkJniError, SparkJniResult};
use crate::gpu4j_interop::DeviceColumnRegistry;

// Must track the `craton-bolt` version in Cargo.toml.
const PING_READY_STRING: &str = "craton-bolt-0.16.0-ready";

fn read_required_jstring(
    env: &mut JNIEnv<'_>,
    s: &JString<'_>,
    name: &str,
) -> SparkJniResult<String> {
    if s.is_null() {
        return Err(SparkJniError::Validation(format!(
            "{name} string argument cannot be null"
        )));
    }
    let jstr = env.get_string(s)?;
    Ok(String::from(jstr))
}

fn read_optional_jstring(env: &mut JNIEnv<'_>, s: &JString<'_>) -> SparkJniResult<Option<String>> {
    if s.is_null() {
        return Ok(None);
    }
    let jstr = env.get_string(s)?;
    let owned = String::from(jstr);
    if owned.trim().is_empty() {
        Ok(None)
    } else {
        Ok(Some(owned))
    }
}

fn read_jlong_array(env: &mut JNIEnv<'_>, arr: &JLongArray<'_>) -> SparkJniResult<Vec<i64>> {
    if arr.is_null() {
        return Ok(Vec::new());
    }
    let len = env.get_array_length(arr)?;
    if len <= 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0_i64; len as usize];
    env.get_long_array_region(arr, 0, &mut out)?;
    Ok(out)
}

fn new_jlong_array(env: &mut JNIEnv<'_>, values: &[i64]) -> SparkJniResult<jlongArray> {
    let len = jsize::try_from(values.len()).map_err(|_| {
        SparkJniError::Validation("result jlongArray length exceeds jsize".to_owned())
    })?;
    let out = env.new_long_array(len)?;
    env.set_long_array_region(&out, 0, values)?;
    Ok(out.into_raw())
}

fn new_jstring(env: &mut JNIEnv<'_>, text: &str) -> SparkJniResult<jstring> {
    Ok(env.new_string(text)?.into_raw())
}

/// Smoke-test entrypoint returning the loaded Bolt bridge version banner.
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_ping(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jstring {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        new_jstring(env, PING_READY_STRING)
    })
}

/// Initialize (or idempotently update) the executor-wide Bolt runtime.
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_initExecutor(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    gpu_device_id: jint,
    vram_limit_bytes: jlong,
    vram_fraction: jdouble,
    ptx_cache_dir: JString<'_>,
    ptx_cache_enabled: jboolean,
    allow_hybrid: jboolean,
) {
    jni_catch_unwind(&mut env, (), |env| {
        let cache_dir = read_optional_jstring(env, &ptx_cache_dir)?.map(PathBuf::from);
        engine::init_executor(
            gpu_device_id,
            vram_limit_bytes,
            vram_fraction,
            cache_dir,
            ptx_cache_enabled != JNI_FALSE,
            allow_hybrid != JNI_FALSE,
        )
    });
}

/// Shut down the executor-wide Bolt runtime and free GPU / `gpu4j` handles.
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_shutdownExecutor(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) {
    jni_catch_unwind(&mut env, (), |_env| {
        engine::shutdown_executor();
        Ok(())
    });
}

/// Zero-copy Arrow C Data Interface round-trip test hook returning
/// `[num_rows, num_columns]`.
///
/// # Safety
/// Caller must provide valid `FFI_ArrowArray` / `FFI_ArrowSchema` addresses for
/// import (`in_*`) and empty writable `FFI_ArrowArray` / `FFI_ArrowSchema`
/// addresses for export (`out_*`).
#[no_mangle]
pub unsafe extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_roundTripArrowFfi(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    in_array_ptr: jlong,
    in_schema_ptr: jlong,
    out_array_ptr: jlong,
    out_schema_ptr: jlong,
) -> jlongArray {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        let batch =
            unsafe { arrow_ffi::import_record_batch_from_raw(in_array_ptr, in_schema_ptr)? };
        let summary = [
            i64::try_from(batch.num_rows()).unwrap_or(i64::MAX),
            i64::try_from(batch.num_columns()).unwrap_or(i64::MAX),
        ];
        unsafe { arrow_ffi::export_record_batch_to_raw(&batch, out_array_ptr, out_schema_ptr)? };
        new_jlong_array(env, &summary)
    })
}

/// Evaluate Bolt's deterministic execution tier (`Gpu` / `Hybrid` / `Host`) and
/// return a JSON-serialized [`plan_bridge::TierCheckResult`].
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_checkExecutionTier(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    schema_json: JString<'_>,
    plan_json_or_sql: JString<'_>,
    allow_hybrid: jboolean,
) -> jstring {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        let schema_str = read_required_jstring(env, &schema_json, "schema_json")?;
        let plan_str = read_required_jstring(env, &plan_json_or_sql, "plan_json_or_sql")?;
        let result =
            plan_bridge::check_execution_tier(&schema_str, &plan_str, allow_hybrid != JNI_FALSE)?;
        let payload = serde_json::to_string(&result)?;
        new_jstring(env, &payload)
    })
}

/// Register (or replace) a broadcast-side Arrow batch on this executor under
/// `__broadcast_<broadcast_id>`.
///
/// # Safety
/// Caller must pass valid `FFI_ArrowArray` and `FFI_ArrowSchema` addresses.
#[no_mangle]
pub unsafe extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_registerBroadcastBatchFfi(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    broadcast_id: jlong,
    array_ptr: jlong,
    schema_ptr: jlong,
) {
    jni_catch_unwind(&mut env, (), |_env| {
        let batch = unsafe { arrow_ffi::import_record_batch_from_raw(array_ptr, schema_ptr)? };
        engine::register_broadcast_batch(broadcast_id, batch)
    });
}

/// Unregister a previously registered broadcast batch from this executor.
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_unregisterBroadcastBatch(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    broadcast_id: jlong,
) {
    jni_catch_unwind(&mut env, (), |_env| {
        engine::unregister_broadcast_batch(broadcast_id)
    });
}

/// Execute a Track A SQL or Track B JSON subplan against an input Arrow batch,
/// writing the result batch to `out_array_ptr` / `out_schema_ptr` and returning
/// an 8-element `long[]` of [`engine::ExecutionStats`].
///
/// # Safety
/// Caller must provide valid initialized `in_*` Arrow FFI structs and writable
/// empty `out_*` Arrow FFI structs.
#[no_mangle]
pub unsafe extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_executePlanFfi(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    in_array_ptr: jlong,
    in_schema_ptr: jlong,
    plan_json_or_sql: JString<'_>,
    input_table_name: JString<'_>,
    broadcast_ids: JLongArray<'_>,
    out_array_ptr: jlong,
    out_schema_ptr: jlong,
) -> jlongArray {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        let input_batch =
            unsafe { arrow_ffi::import_record_batch_from_raw(in_array_ptr, in_schema_ptr)? };
        let plan_str = read_required_jstring(env, &plan_json_or_sql, "plan_json_or_sql")?;
        let source_table = read_optional_jstring(env, &input_table_name)?;
        let broadcasts = read_jlong_array(env, &broadcast_ids)?;
        let (out_batch, stats) =
            engine::execute_plan(input_batch, &plan_str, source_table.as_deref(), &broadcasts)?;
        unsafe {
            arrow_ffi::export_record_batch_to_raw(&out_batch, out_array_ptr, out_schema_ptr)?;
        }
        new_jlong_array(env, &stats.to_jni_array())
    })
}

/// Upload an Arrow FFI batch into GPU VRAM once as a persistent resident `GpuTable`.
///
/// # Safety
/// Caller must pass valid `FFI_ArrowArray` and `FFI_ArrowSchema` addresses.
#[no_mangle]
pub unsafe extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_registerResidentTableFfi(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    table_name: JString<'_>,
    array_ptr: jlong,
    schema_ptr: jlong,
) -> jlong {
    jni_catch_unwind(&mut env, -1, |env| {
        let name = read_required_jstring(env, &table_name, "table_name")?;
        let batch = unsafe { arrow_ffi::import_record_batch_from_raw(array_ptr, schema_ptr)? };
        engine::register_resident_table(&name, batch)
    })
}

/// Unregister a previously cached resident GPU table (idempotent).
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_unregisterResidentTable(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    table_name: JString<'_>,
) {
    jni_catch_unwind(&mut env, (), |env| {
        let name = read_required_jstring(env, &table_name, "table_name")?;
        engine::unregister_resident_table(&name)
    });
}

/// Execute a Track A SQL or Track B JSON subplan directly against an in-VRAM
/// resident GPU table (`registerResidentTableFfi`) with zero PCIe H2D upload.
///
/// # Safety
/// Caller must provide writable empty `out_*` Arrow FFI structs.
#[no_mangle]
pub unsafe extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_executeResidentPlanFfi(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    table_name: JString<'_>,
    plan_json_or_sql: JString<'_>,
    broadcast_ids: JLongArray<'_>,
    out_array_ptr: jlong,
    out_schema_ptr: jlong,
) -> jlongArray {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        let name = read_required_jstring(env, &table_name, "table_name")?;
        let plan_str = read_required_jstring(env, &plan_json_or_sql, "plan_json_or_sql")?;
        let broadcasts = read_jlong_array(env, &broadcast_ids)?;
        let (out_batch, stats) =
            engine::execute_plan_on_resident_table(&name, &plan_str, &broadcasts)?;
        unsafe {
            arrow_ffi::export_record_batch_to_raw(&out_batch, out_array_ptr, out_schema_ptr)?;
        }
        new_jlong_array(env, &stats.to_jni_array())
    })
}

/// Export column `col_idx` from an Arrow FFI batch into GPU VRAM for CratonVM
/// `gpu4j` zero-copy handover, returning `[handle_id, device_ptr, byte_len, row_count, dtype_code]`.
///
/// # Safety
/// Caller must provide valid `FFI_ArrowArray` and `FFI_ArrowSchema` addresses.
#[no_mangle]
pub unsafe extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_exportDeviceColumnFfi(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    array_ptr: jlong,
    schema_ptr: jlong,
    col_idx: jint,
) -> jlongArray {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        if col_idx < 0 {
            return Err(SparkJniError::Validation(format!(
                "col_idx must be non-negative, got {col_idx}"
            )));
        }
        let batch = unsafe { arrow_ffi::import_record_batch_from_raw(array_ptr, schema_ptr)? };
        let tuple = DeviceColumnRegistry::global().export_array_column(&batch, col_idx as usize)?;
        new_jlong_array(env, &tuple)
    })
}

/// Release a previously exported `gpu4j` device column handle.
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_releaseDeviceColumnHandle(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle_id: jlong,
) {
    jni_catch_unwind(&mut env, (), |_env| {
        DeviceColumnRegistry::global().release_handle(handle_id)
    });
}

/// Return `[reserved_bytes, max_vram_bytes, total_device_bytes]` from the
/// active executor's VRAM semaphore.
#[no_mangle]
pub extern "system" fn Java_ar_com_craton_spark_jni_BoltJniBridge_vramStats(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jlongArray {
    jni_catch_unwind(&mut env, ptr::null_mut(), |env| {
        let stats = engine::vram_stats()?;
        new_jlong_array(env, &stats)
    })
}
