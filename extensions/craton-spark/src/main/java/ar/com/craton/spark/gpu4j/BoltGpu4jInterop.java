// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.gpu4j;

import ar.com.craton.spark.BoltSparkPlugin;
import ar.com.craton.spark.jni.ArrowFfi;
import ar.com.craton.spark.jni.BoltJniBridge;
import ar.com.craton.spark.jni.BoltNativeException;
import org.apache.arrow.c.ArrowArray;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.ValueVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.vectorized.ArrowColumnVector;
import org.apache.spark.sql.vectorized.ColumnVector;
import org.apache.spark.sql.vectorized.ColumnarBatch;

import java.util.Collections;
import java.util.Objects;

/**
 * Handover bridge from Spark {@link ColumnarBatch} columns to GPU VRAM handles
 * consumable by CratonVM {@code gpu4j} kernels in the shared CUDA primary context.
 *
 * <p>Wire contract with {@code craton-spark-jni} {@code gpu4j_interop.rs}: only non-null
 * {@code int32}/{@code int64}/{@code float32}/{@code float64} columns are exported, and
 * {@code exportDeviceColumnFfi} returns {@code [handleId, devicePtr, byteLen, rowCount, dtypeCode]}
 * with the {@code DTYPE_*} codes below.
 */
public final class BoltGpu4jInterop {

    public static final int DTYPE_INT32 = 1;
    public static final int DTYPE_INT64 = 2;
    public static final int DTYPE_FLOAT32 = 3;
    public static final int DTYPE_FLOAT64 = 4;

    private static final int EXPORT_META_LEN = 5;

    private BoltGpu4jInterop() {
    }

    /**
     * Metadata descriptor exposing a resident {@link GpuDeviceColumn}'s raw {@code CUdeviceptr}
     * and layout to CratonVM {@code gpu4j} callers.
     */
    public static final class GpuArrayInfo {
        private final long devicePtr;
        private final long byteLen;
        private final long rowCount;
        private final int dtypeCode;
        private final String elementTypeName;

        public GpuArrayInfo(long devicePtr, long byteLen, long rowCount, int dtypeCode, String elementTypeName) {
            this.devicePtr = devicePtr;
            this.byteLen = byteLen;
            this.rowCount = rowCount;
            this.dtypeCode = dtypeCode;
            this.elementTypeName = elementTypeName;
        }

        public long devicePtr() {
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

        public String elementTypeName() {
            return elementTypeName;
        }

        @Override
        public String toString() {
            return "GpuArrayInfo{devicePtr=0x" + Long.toHexString(devicePtr)
                + ", byteLen=" + byteLen
                + ", rowCount=" + rowCount
                + ", dtype=" + elementTypeName + "}";
        }
    }

    /**
     * Exports column {@code colIndex} of {@code batch} to GPU VRAM. An Arrow-backed column
     * (for example a {@code BoltFusedExec} result) is handed to native code without any CPU
     * copy; other column vectors are staged into Arrow once.
     *
     * <p>The caller owns the returned {@link GpuDeviceColumn} and must close it.
     *
     * @throws BoltNativeException for a nullable-with-nulls or non-primitive column
     */
    public static GpuDeviceColumn exportColumn(ColumnarBatch batch, int colIndex) {
        Objects.requireNonNull(batch, "batch must not be null");
        if (colIndex < 0 || colIndex >= batch.numCols()) {
            throw new IndexOutOfBoundsException(
                "colIndex " + colIndex + " out of bounds for batch with " + batch.numCols() + " columns");
        }
        ColumnVector column = batch.column(colIndex);
        int rowCount = batch.numRows();
        checkExportable(column, colIndex);
        BoltSparkPlugin.ensureExecutorInitialized();

        FieldVector arrow = arrowVectorOf(column, rowCount);
        if (arrow != null) {
            // The wrapper root only borrows the producer's vector: export retains its buffers.
            VectorSchemaRoot borrowed = new VectorSchemaRoot(
                Collections.singletonList(arrow.getField()), Collections.singletonList(arrow), rowCount);
            return export(arrow.getAllocator(), borrowed);
        }
        try (BufferAllocator allocator = new RootAllocator(Long.MAX_VALUE);
             FieldVector staged = stage(column, rowCount, allocator);
             VectorSchemaRoot root = new VectorSchemaRoot(
                 Collections.singletonList(staged.getField()), Collections.singletonList(staged), rowCount)) {
            return export(allocator, root);
        }
    }

    /** Exports every column of {@code batch}; on failure already exported columns are closed. */
    public static GpuDeviceColumn[] exportBatch(ColumnarBatch batch) {
        Objects.requireNonNull(batch, "batch must not be null");
        GpuDeviceColumn[] out = new GpuDeviceColumn[batch.numCols()];
        try {
            for (int i = 0; i < out.length; i++) {
                out[i] = exportColumn(batch, i);
            }
            return out;
        } catch (RuntimeException e) {
            for (GpuDeviceColumn c : out) {
                if (c != null) {
                    c.close();
                }
            }
            throw e;
        }
    }

    /** Builds an immutable {@link GpuArrayInfo} descriptor from an open {@link GpuDeviceColumn}. */
    public static GpuArrayInfo toGpuArrayInfo(GpuDeviceColumn column) {
        Objects.requireNonNull(column, "column must not be null");
        int dtype = column.dtypeCode();
        return new GpuArrayInfo(column.devicePtr(), column.byteLen(), column.rowCount(), dtype, dtypeName(dtype));
    }

    private static void checkExportable(ColumnVector column, int colIndex) {
        DataType dt = column.dataType();
        boolean primitive = dt.equals(DataTypes.IntegerType) || dt.equals(DataTypes.LongType)
            || dt.equals(DataTypes.FloatType) || dt.equals(DataTypes.DoubleType);
        if (!primitive) {
            throw new BoltNativeException(
                "gpu4j handover supports int/long/float/double columns only, column " + colIndex
                    + " is " + dt.simpleString());
        }
        if (column.hasNull()) {
            throw new BoltNativeException("gpu4j handover cannot export column " + colIndex + " with NULLs");
        }
    }

    /** The column's own Arrow vector when it already holds exactly {@code rowCount} values. */
    private static FieldVector arrowVectorOf(ColumnVector column, int rowCount) {
        if (column instanceof ArrowColumnVector) {
            ValueVector v = ((ArrowColumnVector) column).getValueVector();
            if (v instanceof FieldVector && v.getValueCount() == rowCount) {
                return (FieldVector) v;
            }
        }
        return null;
    }

    private static GpuDeviceColumn export(BufferAllocator allocator, VectorSchemaRoot root) {
        ArrowArray array = ArrowArray.allocateNew(allocator);
        ArrowSchema schema = ArrowSchema.allocateNew(allocator);
        try {
            Data.exportVectorSchemaRoot(allocator, root, null, array, schema);
            long[] meta = BoltJniBridge.exportDeviceColumnFfi(array.memoryAddress(), schema.memoryAddress(), 0);
            if (meta == null || meta.length < EXPORT_META_LEN) {
                throw new BoltNativeException(
                    "exportDeviceColumnFfi returned invalid metadata length: " + (meta == null ? -1 : meta.length));
            }
            return new GpuDeviceColumn(meta[0], meta[1], meta[2], meta[3], (int) meta[4]);
        } finally {
            schema.close();
            ArrowFfi.closeExported(array);
        }
    }

    private static FieldVector stage(ColumnVector col, int rowCount, BufferAllocator allocator) {
        DataType dt = col.dataType();
        if (dt.equals(DataTypes.IntegerType)) {
            IntVector v = new IntVector("col_0", allocator);
            v.allocateNew(rowCount);
            for (int i = 0; i < rowCount; i++) {
                v.set(i, col.getInt(i));
            }
            v.setValueCount(rowCount);
            return v;
        }
        if (dt.equals(DataTypes.LongType)) {
            BigIntVector v = new BigIntVector("col_0", allocator);
            v.allocateNew(rowCount);
            for (int i = 0; i < rowCount; i++) {
                v.set(i, col.getLong(i));
            }
            v.setValueCount(rowCount);
            return v;
        }
        if (dt.equals(DataTypes.FloatType)) {
            Float4Vector v = new Float4Vector("col_0", allocator);
            v.allocateNew(rowCount);
            for (int i = 0; i < rowCount; i++) {
                v.set(i, col.getFloat(i));
            }
            v.setValueCount(rowCount);
            return v;
        }
        Float8Vector v = new Float8Vector("col_0", allocator);
        v.allocateNew(rowCount);
        for (int i = 0; i < rowCount; i++) {
            v.set(i, col.getDouble(i));
        }
        v.setValueCount(rowCount);
        return v;
    }

    private static String dtypeName(int dtypeCode) {
        switch (dtypeCode) {
            case DTYPE_INT32: return "int32";
            case DTYPE_INT64: return "int64";
            case DTYPE_FLOAT32: return "float32";
            case DTYPE_FLOAT64: return "float64";
            default: return "code_" + dtypeCode;
        }
    }
}
