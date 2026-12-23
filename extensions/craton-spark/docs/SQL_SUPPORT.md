<!-- SPDX-License-Identifier: Apache-2.0 -->

# SQL, Operator, Expression & Type Support

`BoltPlanEmitter` decides support: a stage is offloaded only if every operator, expression and
type lowers to Bolt SQL with Spark's semantics, Bolt plans it on an allowed tier, and Bolt's output
types equal Spark's. Everything else stays on Spark CPU with the same results.

---

## 1. Data Types

| Spark `DataType` | Bolt type | Status |
| :--- | :--- | :--- |
| `BooleanType` | `Bool` | Supported |
| `IntegerType` | `Int32` | Supported |
| `LongType` | `Int64` | Supported |
| `FloatType` | `Float32` | Supported |
| `DoubleType` | `Float64` | Supported |
| `StringType` | `Utf8` | Supported |
| `DateType` | `Date32` | Supported |
| `TimestampType` | `Timestamp(Microsecond, UTC)` | Supported |
| `DecimalType(p, s)` (`p <= 38`) | `Decimal128(p, s)` | Supported (see aggregates) |
| `ByteType`, `ShortType`, `BinaryType`, `StructType`, `MapType`, `ArrayType`, `DecimalType(p > 38)` | — | Spark CPU |

---

## 2. Operators

1. **`FilterExec` / `ProjectExec`** chains fuse into one stage (`PipelineStage`). Filters with
   decimal-typed predicates stay on CPU.
2. **`HashAggregateExec`** (optionally over a fused Filter/Project chain; `AggregateStage`):
   - `COUNT` (one argument), `SUM` (not over date/timestamp), `MIN`, `MAX`, `AVG` (int/long/float/double
     input), `STDDEV_POP`/`STDDEV_SAMP`/`VAR_POP`/`VAR_SAMP` (`Complete` mode, primitive numeric input).
   - Modes: `Partial` (streams per batch, emits Spark's exact buffer columns), `Final`, `Complete`.
     A `Partial` directly followed by its `Final` collapses into one `Complete` aggregate.
   - Stay on CPU: `FILTER (WHERE ...)`, `DISTINCT` aggregates, `PartialMerge` stages (multi-distinct
     plans), mixed modes, non-zero `initialInputBufferOffset`, decimal `AVG` (Bolt averages in
     `DOUBLE`), scalar partial `AVG` (an empty partition would emit a NULL sum buffer), `SUM` into
     `Decimal(38, _)` in non-ANSI mode (Spark returns NULL on overflow, Bolt errors).
   - An aggregate over a single-partition fused `GROUP BY` runs as one statement over the whole
     partition (`SubqueryAggregateStage`).
3. **`SortExec`** (optionally over a fused Filter/Project chain; `SortStage`): bare output columns as
   keys, explicit `NULLS FIRST/LAST`; NaN sorts above `+Infinity` as in Spark.
4. **`BroadcastHashJoinExec`** (`BroadcastJoinStage`): `Inner`, `LeftOuter`, `RightOuter`, `FullOuter`;
   equi-join keys over bare columns of identical type; no extra `condition`; not null-aware anti
   joins. Build side: Spark's `BroadcastExchangeExec` / `ReusedExchangeExec` / AQE
   `BroadcastQueryStageExec`, registered once per executor.

Sort and non-partial aggregates buffer the whole partition (bounded by Spark execution memory and by
Arrow's 2^31-row / 2 GiB-per-buffer limits).

---

## 3. Expressions

Supported: column references, literals (finite floats, no NUL bytes in strings), `Alias`,
`+ - *` (numeric; decimal with decimal/int/long), `/` (float/double; NULL on zero divisor like
Spark), unary minus, `= < <= > >=`, `IS [NOT] NULL`, `AND`/`OR`/`NOT`, `IN` / `InSet` (≤ 64
literal values), `CAST` (numeric/boolean/decimal pairs, string → numeric/boolean as `TRY_CAST` in
non-ANSI mode), `CASE WHEN`, `COALESCE`, `LIKE` (literal pattern), `startsWith`/`endsWith`/`contains`
(literal), `UPPER`, `LOWER`, `LENGTH`, `SUBSTRING` (literal start ≥ 1 and length ≥ 0), `CheckOverflow`.

Semantics notes:

- Float comparisons follow Spark's total order (NaN = NaN, NaN above every value); the emitter adds
  `NOT (x = x)` NaN tests because Bolt's default comparisons are IEEE.
- String literals are emitted without backslash escaping (Bolt's SQL dialect does not interpret
  backslashes); `startsWith`/`endsWith`/`contains` escape `%`, `_` and `\` with `ESCAPE '\'`.

Stay on CPU: non-deterministic expressions (`rand()`, ...), UDFs (Scala, Python, Hive), subqueries,
window expressions, `isnan`, decimal division, ANSI `/`, ANSI integer `+ - *` and ANSI narrowing
casts (Bolt wraps instead of raising), float → integer casts (unspecified in Bolt for NaN/±inf/out of
range), `TRY_CAST` between float and decimal, `CheckOverflow(nullOnOverflow = true)` at precision 38
or over a cast, and every expression not listed above.

## 4. Known Differences

- Integer `SUM` overflow in non-ANSI mode: Spark wraps silently, Bolt raises an error, so the query
  fails instead of returning a wrapped value.
