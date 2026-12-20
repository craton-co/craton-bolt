// SPDX-License-Identifier: Apache-2.0

//! Environment knobs shared by the cross-engine benches: scale, measurement
//! window, sample count and engine selection.
//!
//! The defaults reproduce the published `docs/BENCHMARKS.md` protocol
//! (h2o "small" scale, 20 s window, all three engines). The knobs exist so the
//! same harness can be pointed at a large-memory GPU — 100 M or 1 B rows — and
//! so each engine can run in its own process (`BOLT_BENCH_ENGINES=duckdb`),
//! keeping a 1 B-row run from holding three copies of the data at once.

#![allow(dead_code)] // reason: each bench binary uses a subset

/// Parse a row count: `10000000`, `10_000_000`, `1e8`, `100M`, `1G`/`1B`.
pub fn parse_count(raw: &str) -> Option<usize> {
    let s = raw.trim().replace('_', "");
    if s.is_empty() {
        return None;
    }
    let (num, mult) = match s.chars().last()? {
        'k' | 'K' => (&s[..s.len() - 1], 1_000f64),
        'm' | 'M' => (&s[..s.len() - 1], 1_000_000f64),
        'g' | 'G' | 'b' | 'B' => (&s[..s.len() - 1], 1_000_000_000f64),
        _ => (s.as_str(), 1f64),
    };
    let v: f64 = num.parse().ok()?;
    let n = v * mult;
    (n >= 1.0 && n.is_finite()).then_some(n.round() as usize)
}

/// Row count from `var`, else `default`.
pub fn rows(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| parse_count(&v))
        .unwrap_or(default)
}

/// Criterion measurement window: `BOLT_BENCH_SECS` (default 20).
pub fn measurement_secs() -> u64 {
    std::env::var("BOLT_BENCH_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&s: &u64| s > 0)
        .unwrap_or(20)
}

/// Criterion sample count: `BOLT_BENCH_SAMPLES` (default 100, minimum 10).
/// Large-scale runs, where one CPU-engine iteration takes seconds, use 10.
pub fn sample_size() -> usize {
    std::env::var("BOLT_BENCH_SAMPLES")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .map(|s: usize| s.max(10))
        .unwrap_or(100)
}

/// Whether engine `name` (`polars`, `duckdb`, `bolt`) runs in this process:
/// `BOLT_BENCH_ENGINES` is a comma list; unset means all of them.
pub fn engine_on(name: &str) -> bool {
    match std::env::var("BOLT_BENCH_ENGINES") {
        Ok(v) if !v.trim().is_empty() => v.split(',').any(|e| {
            e.trim().eq_ignore_ascii_case(name)
                || (name == "bolt" && e.trim().eq_ignore_ascii_case("craton-bolt"))
        }),
        _ => true,
    }
}

/// SQL expression for `((i as u64).wrapping_mul(mult) as u32)` over DuckDB's
/// `range()` column `i`, exact for any `i < 2^63` (HUGEINT arithmetic).
pub fn duck_low32(mult: u64) -> String {
    format!("((i::HUGEINT * {mult}::HUGEINT) % 4294967296)")
}

/// SQL for `((i.wrapping_mul(mult)) as i32).rem_euclid(card)` over `range()`'s
/// `i` — the low 32 bits reinterpreted as `i32`, then a Euclidean remainder.
pub fn duck_rem_euclid_i32(mult: u64, card: i64) -> String {
    let lo = duck_low32(mult);
    format!(
        "(((CASE WHEN {lo} >= 2147483648 THEN {lo} - 4294967296 ELSE {lo} END) % {card} + {card}) % {card})"
    )
}
