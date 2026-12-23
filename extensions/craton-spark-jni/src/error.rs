// SPDX-License-Identifier: Apache-2.0

//! Error handling and JNI FFI panic safety boundary.

use std::any::Any;
use std::panic::{self, AssertUnwindSafe, UnwindSafe};

use jni::JNIEnv;
use thiserror::Error;

const BOLT_NATIVE_EXCEPTION_CLASS: &str = "ar/com/craton/spark/jni/BoltNativeException";
const FALLBACK_EXCEPTION_CLASS: &str = "java/lang/RuntimeException";

/// Crate-wide error type for `craton-spark-jni`.
#[derive(Debug, Error)]
pub enum SparkJniError {
    #[error("Bolt engine error: {0}")]
    Bolt(#[from] craton_bolt::BoltError),

    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    #[error("JNI error: {0}")]
    Jni(#[from] jni::errors::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("CUDA error: {0}")]
    Cuda(String),

    #[error("Validation error: {0}")]
    Validation(String),

    #[error("Unsupported operation: {0}")]
    Unsupported(String),

    #[error("VRAM exhausted: {0}")]
    VramExhausted(String),

    #[error("Native panic: {0}")]
    Panic(String),
}

/// Result alias for `craton-spark-jni`.
pub type SparkJniResult<T> = Result<T, SparkJniError>;

/// Format a caught panic payload into a readable message.
pub(crate) fn format_panic_payload(payload: Box<dyn Any + Send>) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_owned()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "unknown native panic".to_owned()
    }
}

/// Sanitize a message string so JNI `CString` conversion cannot panic on interior NULs.
fn sanitize_jni_message(msg: &str) -> String {
    if msg.contains('\0') {
        msg.replace('\0', "\\0")
    } else {
        msg.to_owned()
    }
}

/// Clear any pending JNI exception and throw `BoltNativeException` (or `RuntimeException`
/// if the custom exception class cannot be resolved).
pub fn throw_native_exception(env: &mut JNIEnv<'_>, err: &SparkJniError) {
    if let Ok(true) = env.exception_check() {
        let _ = env.exception_clear();
    }

    let message = sanitize_jni_message(&err.to_string());
    if env
        .throw_new(BOLT_NATIVE_EXCEPTION_CLASS, &message)
        .is_err()
    {
        // Clear any NoClassDefFoundError left by FindClass before throwing fallback.
        if let Ok(true) = env.exception_check() {
            let _ = env.exception_clear();
        }
        if let Err(fallback_err) = env.throw_new(FALLBACK_EXCEPTION_CLASS, &message) {
            log::error!(
                "failed to throw fallback JNI exception ({fallback_err}) for error: {message}"
            );
        }
    }
}

/// Execute a JNI entry point inside `catch_unwind`, translating errors and panics
/// into Java exceptions so a Rust panic never aborts the JVM across FFI.
pub fn jni_catch_unwind<F, R>(env: &mut JNIEnv<'_>, default: R, f: F) -> R
where
    F: FnOnce(&mut JNIEnv<'_>) -> SparkJniResult<R> + UnwindSafe,
{
    match panic::catch_unwind(AssertUnwindSafe(|| f(env))) {
        Ok(Ok(value)) => value,
        Ok(Err(err)) => {
            throw_native_exception(env, &err);
            default
        }
        Err(payload) => {
            let err = SparkJniError::Panic(format_panic_payload(payload));
            throw_native_exception(env, &err);
            default
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_panic_payload_handles_str_string_and_unknown() {
        let s_ref = format_panic_payload(Box::new("boom str"));
        assert_eq!(s_ref, "boom str");

        let s_owned = format_panic_payload(Box::new(String::from("boom owned")));
        assert_eq!(s_owned, "boom owned");

        let unknown = format_panic_payload(Box::new(42_u64));
        assert_eq!(unknown, "unknown native panic");
    }

    #[test]
    fn sanitize_jni_message_strips_interior_nuls() {
        assert_eq!(sanitize_jni_message("clean message"), "clean message");
        assert_eq!(sanitize_jni_message("a\0b\0c"), "a\\0b\\0c");
    }

    #[test]
    fn error_variants_display_cleanly() {
        let cuda = SparkJniError::Cuda("driver failed".to_owned());
        assert_eq!(cuda.to_string(), "CUDA error: driver failed");

        let vram = SparkJniError::VramExhausted("need 1024".to_owned());
        assert_eq!(vram.to_string(), "VRAM exhausted: need 1024");

        let panic_err = SparkJniError::Panic("unexpected".to_owned());
        assert_eq!(panic_err.to_string(), "Native panic: unexpected");
    }
}
