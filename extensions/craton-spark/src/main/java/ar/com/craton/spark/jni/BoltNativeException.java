// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.jni;

/**
 * Unchecked exception thrown when a native {@code craton-spark-jni} or Craton Bolt
 * operation fails or catches a Rust panic across the JNI boundary.
 */
public class BoltNativeException extends RuntimeException {
    private static final long serialVersionUID = 1L;

    /**
     * Creates a new exception with the specified detail message.
     *
     * @param message detail message from the native bridge or loader
     */
    public BoltNativeException(String message) {
        super(message);
    }

    /**
     * Creates a new exception with the specified detail message and cause.
     *
     * @param message detail message from the native bridge or loader
     * @param cause underlying exception or linkage error
     */
    public BoltNativeException(String message, Throwable cause) {
        super(message, cause);
    }
}
