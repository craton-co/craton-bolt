// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.jni;

/**
 * JNI declarations matching {@code craton-spark-jni} native entrypoints.
 */
public final class BoltJniBridge {

    static {
        NativeLoader.load();
    }

    private BoltJniBridge() {
    }

    /**
     * Ensures the native library is loaded before invoking any native methods.
     */
    public static void ensureLoaded() {
        NativeLoader.load();
    }

    public static native String ping();

    public static native void initExecutor(
        int gpuDeviceId,
        long vramLimitBytes,
        double vramFraction,
        String ptxCacheDir,
        boolean ptxCacheEnabled,
        boolean allowHybrid
    );

    public static native void shutdownExecutor();

    public static native long[] roundTripArrowFfi(
        long inArrayPtr,
        long inSchemaPtr,
        long outArrayPtr,
        long outSchemaPtr
    );

    public static native String checkExecutionTier(
        String schemaJson,
        String planJsonOrSql,
        boolean allowHybrid
    );

    public static native void registerBroadcastBatchFfi(
        long broadcastId,
        long inArrayPtr,
        long inSchemaPtr
    );

    public static native void unregisterBroadcastBatch(long broadcastId);

    public static native long[] executePlanFfi(
        long inArrayPtr,
        long inSchemaPtr,
        String planJsonOrSql,
        String inputTableName,
        long[] broadcastIds,
        long outArrayPtr,
        long outSchemaPtr
    );

    public static native long registerResidentTableFfi(
        String tableName,
        long inArrayPtr,
        long inSchemaPtr
    );

    public static native void unregisterResidentTable(String tableName);

    public static native long[] executeResidentPlanFfi(
        String tableName,
        String planJsonOrSql,
        long[] broadcastIds,
        long outArrayPtr,
        long outSchemaPtr
    );

    public static native long[] exportDeviceColumnFfi(
        long inArrayPtr,
        long inSchemaPtr,
        int colIndex
    );

    public static native void releaseDeviceColumnHandle(long handleId);

    public static native long[] vramStats();
}
