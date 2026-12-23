// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.gpu4j;

import ar.com.craton.spark.jni.BoltJniBridge;
import ar.com.craton.spark.jni.BoltNativeException;

import java.util.concurrent.atomic.AtomicBoolean;

/**
 * AutoCloseable handle to a single column buffer resident in GPU VRAM.
 *
 * <p>Closing releases the native device allocation handle via
 * {@link BoltJniBridge#releaseDeviceColumnHandle(long)} idempotently.
 */
public final class GpuDeviceColumn implements AutoCloseable {

    private final long handleId;
    private final long devicePtr;
    private final long byteLen;
    private final long rowCount;
    private final int dtypeCode;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public GpuDeviceColumn(
        long handleId,
        long devicePtr,
        long byteLen,
        long rowCount,
        int dtypeCode
    ) {
        if (handleId <= 0L) {
            throw new BoltNativeException("Invalid native device column handleId: " + handleId);
        }
        if (byteLen < 0L || rowCount < 0L) {
            throw new IllegalArgumentException(
                "byteLen and rowCount must be non-negative, got byteLen=" + byteLen + ", rowCount=" + rowCount
            );
        }
        this.handleId = handleId;
        this.devicePtr = devicePtr;
        this.byteLen = byteLen;
        this.rowCount = rowCount;
        this.dtypeCode = dtypeCode;
    }

    /**
     * Returns the native handle id, failing if already closed.
     */
    public long handleId() {
        ensureOpen();
        return handleId;
    }

    /**
     * Returns the raw {@code CUdeviceptr} address in the shared CUDA primary context
     * (may be {@code 0} when {@code rowCount == 0} and {@code byteLen == 0}).
     */
    public long devicePtr() {
        ensureOpen();
        return devicePtr;
    }

    public long byteLen() {
        return byteLen;
    }

    public long rowCount() {
        return rowCount;
    }

    public int dtypeCode() {
        return dtypeCode;
    }

    public boolean isClosed() {
        return closed.get();
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("GpuDeviceColumn handle " + handleId + " is closed");
        }
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            BoltJniBridge.releaseDeviceColumnHandle(handleId);
        }
    }
}
