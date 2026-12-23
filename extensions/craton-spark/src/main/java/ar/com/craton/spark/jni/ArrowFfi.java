// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.jni;

import org.apache.arrow.c.ArrowArray;

/**
 * Ownership helpers for Arrow C Data Interface structs handed to native code.
 */
public final class ArrowFfi {

    private ArrowFfi() {
    }

    /**
     * Closes an exported {@link ArrowArray} struct. Native code that imported it has
     * already moved it out (its {@code release} callback is {@code NULL}); if native
     * code never got that far (an exception before import), the producer's release
     * callback runs here so the exported Arrow buffers return to their allocator.
     */
    public static void closeExported(ArrowArray array) {
        if (array == null) {
            return;
        }
        try {
            if (array.snapshot().release != 0L) {
                array.release();
            }
        } finally {
            array.close();
        }
    }
}
