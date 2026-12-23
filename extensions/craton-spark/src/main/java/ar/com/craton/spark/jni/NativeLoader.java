// SPDX-License-Identifier: Apache-2.0
package ar.com.craton.spark.jni;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Thread-safe, idempotent loader for the {@code craton_spark_jni} native library.
 *
 * <p>Resolution order:
 * <ol>
 *   <li>Explicit path via system property {@code craton.spark.jni.path} or
 *       environment variable {@code CRATON_SPARK_JNI_LIB_PATH}.</li>
 *   <li>Bundled resource at {@code /NATIVE/&lt;os&gt;-&lt;arch&gt;/&lt;libName&gt;}
 *       extracted to a temporary directory.</li>
 *   <li>System library path fallback via {@link System#loadLibrary(String)}.</li>
 * </ol>
 */
public final class NativeLoader {

    private static final String LIB_BASE_NAME = "craton_spark_jni";
    private static final String PROP_LIB_PATH = "craton.spark.jni.path";
    private static final String ENV_LIB_PATH = "CRATON_SPARK_JNI_LIB_PATH";
    private static final String EXTRACT_PREFIX = "craton-spark-jni-";
    private static final AtomicBoolean LOADED = new AtomicBoolean(false);

    private NativeLoader() {
    }

    /**
     * Returns whether the native library has already been loaded in this JVM.
     */
    public static boolean isLoaded() {
        return LOADED.get();
    }

    /**
     * Loads {@code craton_spark_jni} if not already loaded. Safe to invoke concurrently.
     * An explicitly configured path must load; otherwise the bundled copy is tried and,
     * if it is missing or cannot be extracted (e.g. a read-only or {@code noexec} temp
     * dir), {@code java.library.path}.
     *
     * @throws BoltNativeException if the native library cannot be found or loaded
     */
    public static void load() {
        if (LOADED.get()) {
            return;
        }
        synchronized (NativeLoader.class) {
            if (LOADED.get()) {
                return;
            }
            if (tryLoadExplicitPath()) {
                LOADED.set(true);
                return;
            }
            Throwable bundledFailure = null;
            try {
                if (tryLoadBundledResource()) {
                    LOADED.set(true);
                    return;
                }
            } catch (IOException | UnsatisfiedLinkError e) {
                bundledFailure = e;
            }
            try {
                System.loadLibrary(LIB_BASE_NAME);
                LOADED.set(true);
            } catch (UnsatisfiedLinkError e) {
                String platform = detectOs() + "-" + detectArch();
                BoltNativeException failure = new BoltNativeException(
                    "Failed to load native library '" + LIB_BASE_NAME + "' for platform " + platform
                        + ". Checked property '" + PROP_LIB_PATH + "', env '" + ENV_LIB_PATH
                        + "', classpath resource '" + bundledResourcePath() + "', and java.library.path ("
                        + System.getProperty("java.library.path", "") + ").",
                    e
                );
                if (bundledFailure != null) {
                    failure.addSuppressed(bundledFailure);
                }
                throw failure;
            }
        }
    }

    private static boolean tryLoadExplicitPath() {
        String configured = System.getProperty(PROP_LIB_PATH);
        if (configured == null || configured.trim().isEmpty()) {
            configured = System.getenv(ENV_LIB_PATH);
        }
        if (configured == null || configured.trim().isEmpty()) {
            return false;
        }
        Path path = Paths.get(configured.trim()).toAbsolutePath();
        if (!Files.isRegularFile(path)) {
            throw new BoltNativeException(
                "Configured native library path does not exist or is not a regular file: " + path
            );
        }
        try {
            System.load(path.toString());
            return true;
        } catch (UnsatisfiedLinkError e) {
            throw new BoltNativeException("Failed to load native library from explicit path: " + path, e);
        }
    }

    /**
     * Extracts and loads the copy bundled in the jar; {@code false} when the jar has none.
     * Each JVM extracts into its own private temp dir (no shared path another user could
     * plant a library in). Windows cannot delete a loaded DLL at exit, so earlier extractions
     * that are no longer loaded are swept first.
     */
    private static boolean tryLoadBundledResource() throws IOException {
        try (InputStream in = NativeLoader.class.getResourceAsStream(bundledResourcePath())) {
            if (in == null) {
                return false;
            }
            sweepStaleExtractions();
            Path tempDir = Files.createTempDirectory(EXTRACT_PREFIX);
            Path target = tempDir.resolve(mapLibraryFileName());
            Files.copy(in, target, StandardCopyOption.REPLACE_EXISTING);
            target.toFile().deleteOnExit();
            tempDir.toFile().deleteOnExit();
            System.load(target.toAbsolutePath().toString());
            return true;
        }
    }

    /** Best effort: files still loaded by a live JVM (Windows) or owned by another user stay put. */
    private static void sweepStaleExtractions() {
        Path tmp = Paths.get(System.getProperty("java.io.tmpdir"));
        try (DirectoryStream<Path> dirs = Files.newDirectoryStream(tmp, EXTRACT_PREFIX + "*")) {
            for (Path dir : dirs) {
                try (DirectoryStream<Path> files = Files.newDirectoryStream(dir)) {
                    for (Path f : files) {
                        Files.deleteIfExists(f);
                    }
                    Files.deleteIfExists(dir);
                } catch (IOException ignored) {
                    // In use or not ours.
                }
            }
        } catch (IOException ignored) {
            // Temp dir not listable; nothing to sweep.
        }
    }

    private static String bundledResourcePath() {
        return "/NATIVE/" + detectOs() + "-" + detectArch() + "/" + mapLibraryFileName();
    }

    private static String detectOs() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) {
            return "windows";
        }
        if (os.contains("mac") || os.contains("darwin")) {
            return "osx";
        }
        if (os.contains("nux") || os.contains("nix") || os.contains("aix")) {
            return "linux";
        }
        return os.replaceAll("[^a-z0-9_]", "");
    }

    private static String detectArch() {
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        if ("amd64".equals(arch) || "x86_64".equals(arch)) {
            return "x86_64";
        }
        if ("aarch64".equals(arch) || "arm64".equals(arch)) {
            return "aarch64";
        }
        return arch.replaceAll("[^a-z0-9_]", "");
    }

    private static String mapLibraryFileName() {
        String os = detectOs();
        if ("windows".equals(os)) {
            return LIB_BASE_NAME + ".dll";
        }
        if ("osx".equals(os)) {
            return "lib" + LIB_BASE_NAME + ".dylib";
        }
        return "lib" + LIB_BASE_NAME + ".so";
    }
}
