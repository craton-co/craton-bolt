// SPDX-License-Identifier: Apache-2.0
package org.apache.arrow.memory.util;

import sun.misc.Unsafe;

import java.lang.reflect.Constructor;
import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * JDK 17/21/25-compatible override of Arrow 12.0.1's {@code MemoryUtil}.
 *
 * <p>Preserves exact binary API compatibility with {@code arrow-memory-core:12.0.1}
 * while supporting both {@code DirectByteBuffer(long, int)} (JDK &lt;= 20) and
 * {@code DirectByteBuffer(long, long)} (JDK 21+).
 */
public final class MemoryUtil {

    public static final Unsafe UNSAFE;
    public static final long BYTE_ARRAY_BASE_OFFSET;
    static final long BYTE_BUFFER_ADDRESS_OFFSET;
    public static final boolean LITTLE_ENDIAN = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN;

    private static final Constructor<?> DIRECT_BUFFER_CONSTRUCTOR;
    private static final boolean DIRECT_BUFFER_LONG_CAPACITY;

    static {
        try {
            Field unsafeField = Unsafe.class.getDeclaredField("theUnsafe");
            unsafeField.setAccessible(true);
            UNSAFE = (Unsafe) unsafeField.get(null);
            if (UNSAFE == null) {
                throw new IllegalStateException("sun.misc.Unsafe.theUnsafe is null");
            }

            BYTE_ARRAY_BASE_OFFSET = UNSAFE.arrayBaseOffset(byte[].class);
            Field addressField = Buffer.class.getDeclaredField("address");
            BYTE_BUFFER_ADDRESS_OFFSET = UNSAFE.objectFieldOffset(addressField);
        } catch (ReflectiveOperationException e) {
            throw new ExceptionInInitializerError(e);
        }

        Constructor<?> resolvedCtor = null;
        boolean longCapacity = false;
        long testAddr = 0L;
        try {
            testAddr = UNSAFE.allocateMemory(1L);
            Class<?> directClass = ByteBuffer.allocateDirect(1).getClass();
            resolvedCtor = probeDirectBufferConstructor(directClass, testAddr, false);
            if (resolvedCtor == null) {
                resolvedCtor = probeDirectBufferConstructor(directClass, testAddr, true);
                if (resolvedCtor != null) {
                    longCapacity = true;
                }
            }
        } catch (Throwable ignored) {
            resolvedCtor = null;
            longCapacity = false;
        } finally {
            if (testAddr != 0L) {
                UNSAFE.freeMemory(testAddr);
            }
        }

        DIRECT_BUFFER_CONSTRUCTOR = resolvedCtor;
        DIRECT_BUFFER_LONG_CAPACITY = longCapacity;
    }

    private MemoryUtil() {
    }

    private static Constructor<?> probeDirectBufferConstructor(
        Class<?> directClass,
        long testAddr,
        boolean longCapacity
    ) {
        try {
            Class<?> capType = longCapacity ? long.class : int.class;
            Constructor<?> ctor = directClass.getDeclaredConstructor(long.class, capType);
            ctor.setAccessible(true);
            Object instance = longCapacity
                ? ctor.newInstance(testAddr, 1L)
                : ctor.newInstance(testAddr, 1);
            return (instance instanceof ByteBuffer) ? ctor : null;
        } catch (NoSuchMethodException e) {
            return null;
        } catch (Throwable ignored) {
            return null;
        }
    }

    /**
     * Returns the native memory address of the given {@link ByteBuffer}.
     */
    public static long getByteBufferAddress(ByteBuffer buf) {
        Objects.requireNonNull(buf, "buf must not be null");
        return UNSAFE.getLong(buf, BYTE_BUFFER_ADDRESS_OFFSET);
    }

    /**
     * Wraps a native memory address and byte capacity in a {@link ByteBuffer}.
     */
    public static ByteBuffer directBuffer(long address, int capacity) {
        if (capacity < 0) {
            throw new IllegalArgumentException("capacity must be non-negative, got " + capacity);
        }
        if (DIRECT_BUFFER_CONSTRUCTOR == null) {
            throw new UnsupportedOperationException(
                "sun.misc.Unsafe or java.nio.DirectByteBuffer.<init>(long, int)/(long, long) not available"
            );
        }
        try {
            if (DIRECT_BUFFER_LONG_CAPACITY) {
                return (ByteBuffer) DIRECT_BUFFER_CONSTRUCTOR.newInstance(address, (long) capacity);
            }
            return (ByteBuffer) DIRECT_BUFFER_CONSTRUCTOR.newInstance(address, capacity);
        } catch (InstantiationException | IllegalAccessException | InvocationTargetException e) {
            throw new RuntimeException("Failed to instantiate DirectByteBuffer", e);
        }
    }
}
