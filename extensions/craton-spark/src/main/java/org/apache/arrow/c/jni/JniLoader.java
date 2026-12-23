// SPDX-License-Identifier: Apache-2.0
package org.apache.arrow.c.jni;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Windows-safe override of {@code arrow-c-data:12.0.1}'s {@code JniLoader}.
 *
 * <p>Uses forward-slash resource paths ({@code &lt;arch&gt;/&lt;lib&gt;}) instead of
 * {@link File#separator}, which breaks JAR resource lookups on Windows.
 */
public class JniLoader {

    private static final JniLoader INSTANCE =
        new JniLoader(Collections.singletonList("arrow_cdata_jni"));

    private final Set<String> librariesToLoad;
    private volatile boolean allLoaded;

    private JniLoader(List<String> libraryNames) {
        this.librariesToLoad = new HashSet<>(libraryNames);
        this.allLoaded = this.librariesToLoad.isEmpty();
    }

    public static JniLoader get() {
        return INSTANCE;
    }

    private boolean finished() {
        return allLoaded;
    }

    public void ensureLoaded() {
        if (!finished()) {
            loadRemaining();
        }
    }

    private synchronized void loadRemaining() {
        if (allLoaded) {
            return;
        }
        for (String lib : new ArrayList<>(librariesToLoad)) {
            load(lib);
            librariesToLoad.remove(lib);
        }
        allLoaded = librariesToLoad.isEmpty();
    }

    private void load(String name) {
        String arch = getNormalizedArch();
        String mappedName = System.mapLibraryName(name);
        String libraryToLoad = arch + "/" + mappedName;

        try (InputStream in = openNativeResource(arch, mappedName, libraryToLoad)) {
            if (in == null) {
                throw new IllegalStateException(
                    "error loading native libraries: ",
                    new FileNotFoundException(libraryToLoad)
                );
            }
            Path tempDir = Files.createTempDirectory("arrow-cdata-jni-");
            Path temp = tempDir.resolve(mappedName);
            temp.toFile().deleteOnExit();
            tempDir.toFile().deleteOnExit();
            Files.copy(in, temp, StandardCopyOption.REPLACE_EXISTING);
            System.load(temp.toAbsolutePath().toString());
        } catch (IOException e) {
            throw new IllegalStateException("error loading native libraries: " + e, e);
        }
    }

    private static InputStream openNativeResource(String arch, String mappedName, String forwardPath) {
        ClassLoader cl = JniWrapper.class.getClassLoader();
        String[] candidates = new String[] {
            forwardPath,
            "/" + forwardPath,
            arch + File.separator + mappedName
        };
        for (String candidate : candidates) {
            InputStream stream = cl != null
                ? cl.getResourceAsStream(candidate)
                : JniLoader.class.getResourceAsStream(candidate.startsWith("/") ? candidate : "/" + candidate);
            if (stream != null) {
                return stream;
            }
        }
        return JniLoader.class.getResourceAsStream("/" + forwardPath);
    }

    private String getNormalizedArch() {
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.US);
        if ("amd64".equals(arch) || "x86_64".equals(arch)) {
            return "x86_64";
        }
        if ("aarch64".equals(arch) || "arm64".equals(arch)) {
            return "aarch_64";
        }
        return arch;
    }
}
