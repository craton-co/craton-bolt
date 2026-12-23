<!-- SPDX-License-Identifier: Apache-2.0 -->

# Benchmarks & Harness

Benchmarks are tagged `ar.com.craton.spark.Benchmark` and skipped by `mvn test`. Run them with the
`bench` profile:

```bash
# Micro (100,000 rows by default) and scaled (10M / 50M / 100M rows) Filter+Project
mvn -Pbench test -Dsuites=ar.com.craton.spark.BoltBenchmarkSuite

# Change the micro-benchmark row count
mvn -Pbench test -Dsuites=ar.com.craton.spark.BoltBenchmarkSuite -Dcraton.bench.rows=10000000

# OLAP suites (10M–50M rows; include resident-table variants)
mvn -Pbench test -Dsuites=ar.com.craton.spark.H2OOlapBenchmarkSuite
mvn -Pbench test -Dsuites=ar.com.craton.spark.BoltPgBoltBenchSuite
```

Each benchmark checks that Bolt and Spark CPU return the same results and prints wall-clock times.

---

## Observed Local Results

`BoltBenchmarkSuite` on Windows 11, RTX 2060 (sm_75), JDK 25, `local[2]`, data cached in Spark
memory, one timed run after one warm-up (2026-12-12):

| Workload | Spark CPU | Bolt |
| :--- | ---: | ---: |
| Filter + Project, 100,000 rows | 94 ms | 101 ms |
| GroupBy `SUM`/`COUNT`, 100,000 rows | 123 ms | 127 ms |
| Filter + Project, 10M rows | 115 ms | 148 ms |
| Filter + Project, 50M rows | 320 ms | 461 ms |
| Filter + Project, 100M rows | 476 ms | 791 ms |

For these trivially cheap operators over data already in JVM memory, Spark CPU is faster: the cost is
dominated by copying data across PCIe and the Arrow boundary, not by compute. Gains are expected
for compute-heavy stages (wide aggregations, heavy arithmetic) and resident GPU tables; measure them
with the OLAP suites on your hardware. Single runs on a desktop GPU are indicative only.
