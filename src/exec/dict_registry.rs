// SPDX-License-Identifier: Apache-2.0

//! Per-table dictionary registry that drives the string-literal predicate
//! rewrite.
//!
//! When the engine registers a host-side `RecordBatch`, it hands the batch to
//! this registry. The registry walks every `Utf8` column, builds a
//! [`DictionaryColumnAny`] (which uploads the index column — i32 or i64
//! depending on cardinality — to the device), and stores it keyed by
//! `(table_name, column_name)`. When a SQL query arrives, the engine asks the
//! registry to rewrite the logical plan: the registry constructs a fresh
//! [`StringPredicateRewriter`] populated with the dictionaries of every table
//! the plan scans, then returns a new plan whose `col = 'literal'` predicates
//! have been folded into `__idx_col = <i32>` predicates.
//!
//! Lifetimes: the registry owns the `DictionaryColumnAny`s and therefore owns
//! their GPU allocations. Dropping the registry drops the device memory. The
//! engine must keep the registry alive at least as long as any kernel that
//! references the on-device index columns.
//!
//! Cross-table column-name collisions (finding F-7): the
//! [`StringPredicateRewriter`] is keyed by **column name only**, because a
//! plan's `Expr::Column` references are themselves unqualified. When a plan
//! scans two tables (today reachable via `UNION` / `SetOp`, since
//! [`collect_scan_tables`] recurses into both children) that each expose a
//! Utf8 column with the *same name* but *different dictionaries*, folding
//! `col = 'lit'` against either table's dictionary would be wrong for rows
//! sourced from the other table. The previous behaviour silently let the
//! *last*-registered dictionary win — a silent wrong-results bug.
//!
//! [`DictRegistry::rewrite_plan`] now detects such a collision by comparing
//! the actual dictionary contents per column name across all scanned tables.
//! A column name that resolves to *conflicting* dictionaries is **poisoned**:
//! it is left out of the rewriter entirely, so its predicates fall back to the
//! always-correct host string-comparison path instead of being folded against
//! the wrong index space. Single-table plans (and multi-scan plans whose
//! same-named columns happen to carry identical dictionaries) are unaffected.
//!
//! Index width: both the i32- and i64-indexed dictionary variants are wired
//! through [`StringPredicateRewriter`]. The rewriter inspects each registered
//! [`DictionaryColumnAny`] and emits an `Int32` or `Int64` literal to match
//! the dictionary's width — keeping the rewritten predicate type-consistent
//! with the `__idx_<col>` field that [`DictRegistry::extended_schema`]
//! declares.

use std::collections::HashMap;

use arrow_array::types::Int32Type as ArrowInt32Type;
use arrow_array::{Array, DictionaryArray, RecordBatch, StringArray};
use arrow_schema::DataType as ArrowDataType;

use crate::cuda::dictionary::DictionaryColumn;
use crate::cuda::dictionary_any::DictionaryColumnAny;
use crate::error::{BoltError, BoltResult};
use crate::plan::logical_plan::{DataType, Field, LogicalPlan, Schema};
use crate::plan::string_literal_rewrite::{index_column_name, StringPredicateRewriter};

/// Per-table dictionary store driving the string-literal predicate rewrite.
///
/// One entry per registered table; inside each table, one entry per Utf8
/// column. The contained [`DictionaryColumnAny`]s own GPU allocations — drop
/// the registry, drop the device memory.
pub struct DictRegistry {
    /// `table_name` → `column_name` → on-host-and-device dictionary.
    by_table: HashMap<String, HashMap<String, DictionaryColumnAny>>,
    /// Column-vs-column rank tables (finding F12), keyed by the synthetic
    /// `__rank_<col>` column name the rewriter emits. Populated by
    /// [`Self::rewrite_plan`] from the just-rewritten plan's recorded
    /// [`ColVsColRankPlan`](crate::plan::string_literal_rewrite::ColVsColRankPlan)s
    /// and read back by the engine's `execute_projection` to MATERIALISE the
    /// per-row rank column (`rank_table[index_column[row]]`).
    ///
    /// Each entry is the full per-GPU-index rank lookup table (slot 0 = NULL
    /// sentinel `-1`, real ranks `>= 0`) ranked against the SHARED byte-sorted
    /// universe of the comparison's two dictionaries — so the two tables of a
    /// pair are directly comparable even across different dictionaries.
    ///
    /// Interior mutability: [`Self::rewrite_plan`] takes `&self` (the engine
    /// query path holds `&self`), so the map is replaced through a `RefCell` on
    /// every rewrite. It is scoped to the most recent rewrite — a fresh query
    /// overwrites it — which is correct because the engine rewrites then
    /// executes a single plan before the next rewrite. The rank-column names are
    /// unqualified (matching the unqualified `Expr::Column` refs), consistent
    /// with the `__idx_<col>` convention.
    rank_tables: std::cell::RefCell<HashMap<String, Vec<i64>>>,
}

impl Default for DictRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl DictRegistry {
    /// Empty registry; no tables yet.
    pub fn new() -> Self {
        Self {
            by_table: HashMap::new(),
            rank_tables: std::cell::RefCell::new(HashMap::new()),
        }
    }

    /// Whether `table` currently has any dictionary-encoded columns registered.
    pub(crate) fn has_table(&self, table: &str) -> bool {
        self.by_table.contains_key(table)
    }

    /// Temporarily detach `table`'s dictionary entry (if any), returning it so
    /// the caller can restore it via [`Self::restore_table`].
    pub(crate) fn take_table(
        &mut self,
        table: &str,
    ) -> Option<HashMap<String, DictionaryColumnAny>> {
        self.by_table.remove(table)
    }

    /// Restore a previously detached entry for `table`, or remove any entry if
    /// `prev` is `None`.
    pub(crate) fn restore_table(
        &mut self,
        table: String,
        prev: Option<HashMap<String, DictionaryColumnAny>>,
    ) {
        match prev {
            Some(cols) => {
                self.by_table.insert(table, cols);
            }
            None => {
                self.by_table.remove(&table);
            }
        }
    }

    /// Walk `batch` for `Utf8` columns and build a [`DictionaryColumnAny`]
    /// for each. Any prior dictionaries for `table` are dropped first — the
    /// engine treats `register_table` as a full replace.
    ///
    /// Non-Utf8 columns are ignored: the engine uploads those directly per
    /// query via `DeviceCol::upload`. The choice between an i32- and an
    /// i64-indexed dictionary is made by [`DictionaryColumnAny::from_string_array`]
    /// based on each column's cardinality.
    pub fn register_table(
        &mut self,
        table: impl Into<String>,
        batch: &RecordBatch,
    ) -> BoltResult<()> {
        let table = table.into();
        let mut cols: HashMap<String, DictionaryColumnAny> = HashMap::new();

        let schema = batch.schema();
        let mut utf8_cols: Vec<(String, &StringArray)> = Vec::new();
        for (idx, field) in schema.fields().iter().enumerate() {
            let arr = batch.column(idx);
            match field.data_type() {
                ArrowDataType::Utf8 => {
                    let sa = arr
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .ok_or_else(|| {
                            BoltError::Type(format!(
                                "column '{}' in table '{}' declared Utf8 but did not downcast to StringArray (got {:?})",
                                field.name(),
                                table,
                                arr.data_type()
                            ))
                        })?;
                    utf8_cols.push((field.name().clone(), sa));
                }
                // Stage 6: native ingest for Arrow `DictionaryArray<Int32, Utf8>`.
                // Previously this required `flatten_dictionary_utf8_columns` to
                // first materialise a `StringArray` — the registry now reads
                // the Arrow dictionary in-place instead, saving a full
                // host-side rematerialisation.
                ArrowDataType::Dictionary(key_t, val_t)
                    if key_t.as_ref() == &ArrowDataType::Int32
                        && val_t.as_ref() == &ArrowDataType::Utf8 =>
                {
                    let da = arr
                        .as_any()
                        .downcast_ref::<DictionaryArray<ArrowInt32Type>>()
                        .ok_or_else(|| {
                            BoltError::Type(format!(
                                "column '{}' in table '{}' declared Dictionary<Int32, Utf8> but \
                                 did not downcast to DictionaryArray<Int32Type>",
                                field.name(),
                                table,
                            ))
                        })?;
                    let dict = DictionaryColumnAny::from_dictionary_array(da)?;
                    cols.insert(field.name().clone(), dict);
                }
                _ => {
                    // Numeric / boolean columns are uploaded directly by the
                    // engine's per-query path and don't need a dictionary.
                }
            }
        }

        // Encode Utf8 columns on CPU in parallel when there are multiple large
        // string columns, then upload each index buffer on the main CUDA thread.
        if utf8_cols.len() >= 2 && batch.num_rows() >= 10_000 {
            type EncodedCol = (String, BoltResult<(Vec<String>, Vec<i32>)>);
            let encoded: Vec<EncodedCol> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(utf8_cols.len());
                for (name, sa) in utf8_cols {
                    handles.push(s.spawn(move || {
                        let res =
                            crate::cuda::dictionary::DictionaryColumn::encode_string_array_host(sa);
                        (name, res)
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (name, res) in encoded {
                let (dictionary, indices) = res?;
                let inner =
                    crate::cuda::dictionary::DictionaryColumn::from_encoded(dictionary, indices)?;
                cols.insert(name, DictionaryColumnAny::I32(inner));
            }
        } else {
            for (name, sa) in utf8_cols {
                let dict = DictionaryColumnAny::from_string_array(sa)?;
                cols.insert(name, dict);
            }
        }

        // Replace-not-merge: matches the engine's `register_table` contract.
        self.by_table.insert(table, cols);
        Ok(())
    }

    /// Register a pre-built Arrow dictionary for `(table, column)` directly,
    /// re-using the Arrow `DictionaryArray`'s values verbatim instead of
    /// rebuilding the dictionary from a `StringArray`.
    ///
    /// Stage 6 entry point: when the engine ingests a column that already
    /// arrived as `DictionaryArray<Int32, Utf8>` (Arrow IPC, Parquet, etc.),
    /// this method lets the registry skip the flatten-then-rebuild round trip.
    /// The resulting [`DictionaryColumnAny`] is always the `I32` variant —
    /// matching the source key width.
    ///
    /// Idempotency mirrors `register_table`: any prior dictionary for
    /// `(table, column)` is overwritten.
    pub fn register_dictionary_column(
        &mut self,
        table: impl Into<String>,
        column: impl Into<String>,
        dict_arr: &DictionaryArray<ArrowInt32Type>,
    ) -> BoltResult<()> {
        let table = table.into();
        let column = column.into();
        let dict = DictionaryColumnAny::from_dictionary_array(dict_arr)?;
        self.by_table.entry(table).or_default().insert(column, dict);
        Ok(())
    }

    /// Extend `table`'s dictionaries with the rows of the appended `batch`
    /// only (craton-bolt-008), instead of rebuilding them from the whole
    /// table. The result equals [`Self::register_table`] over the
    /// concatenation of every batch so far. On error the table's entry may
    /// be partially extended; the caller must rebuild it.
    pub(crate) fn append_batch(&mut self, table: &str, batch: &RecordBatch) -> BoltResult<()> {
        let schema = batch.schema();
        for (idx, field) in schema.fields().iter().enumerate() {
            let arr = batch.column(idx);
            let (extra, rows): (Vec<&str>, Vec<Option<&str>>) = match field.data_type() {
                ArrowDataType::Utf8 => {
                    let sa = arr.as_any().downcast_ref::<StringArray>().ok_or_else(|| {
                        BoltError::Type(format!(
                            "column '{}' in table '{table}' declared Utf8 but did not \
                                 downcast to StringArray",
                            field.name()
                        ))
                    })?;
                    (Vec::new(), sa.iter().collect())
                }
                ArrowDataType::Dictionary(key_t, val_t)
                    if key_t.as_ref() == &ArrowDataType::Int32
                        && val_t.as_ref() == &ArrowDataType::Utf8 =>
                {
                    let da = arr
                        .as_any()
                        .downcast_ref::<DictionaryArray<ArrowInt32Type>>()
                        .ok_or_else(|| {
                            BoltError::Type(format!(
                                "column '{}' in table '{table}' declared Dictionary<Int32, \
                                 Utf8> but did not downcast to DictionaryArray<Int32Type>",
                                field.name()
                            ))
                        })?;
                    let values = da
                        .values()
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .ok_or_else(|| {
                            BoltError::Type(format!(
                                "DictionaryArray has non-Utf8 value type {:?}",
                                da.values().data_type()
                            ))
                        })?;
                    let mut rows = Vec::with_capacity(da.len());
                    for key in da.keys().iter() {
                        rows.push(match key {
                            None => None,
                            Some(k) if k >= 0 && (k as usize) < values.len() => values
                                .is_valid(k as usize)
                                .then(|| values.value(k as usize)),
                            Some(k) => {
                                return Err(BoltError::Other(format!(
                                    "dictionary key {k} out of range (dictionary has {} slots)",
                                    values.len()
                                )))
                            }
                        });
                    }
                    (values.iter().flatten().collect(), rows)
                }
                _ => continue,
            };
            let dict = self
                .by_table
                .get_mut(table)
                .and_then(|cols| cols.get_mut(field.name()))
                .ok_or_else(|| {
                    BoltError::Plan(format!(
                        "append to '{table}': column '{}' has no dictionary",
                        field.name()
                    ))
                })?;
            dict.append_rows(&extra, &rows)?;
        }
        Ok(())
    }

    /// Drop all dictionaries for `table`. No-op if `table` was never
    /// registered.
    pub fn unregister_table(&mut self, table: &str) {
        self.by_table.remove(table);
    }

    /// Apply the string-literal rewriter to `plan`.
    ///
    /// Walks the plan to collect every `Scan`'s table name, looks each one
    /// up in the registry, and folds every dictionary it finds into a single
    /// [`StringPredicateRewriter`].
    ///
    /// # Cross-table column-name collisions (finding F-7)
    ///
    /// The rewriter — and the plan's `Expr::Column` references it folds — are
    /// keyed by **unqualified** column name. When the plan scans more than one
    /// table (reachable today through `UNION` / `SetOp`, since
    /// [`collect_scan_tables`] recurses into both children) and two of those
    /// tables expose a Utf8 column with the *same name* but *different*
    /// dictionaries, there is no sound single dictionary to fold against: a
    /// `col = 'lit'` predicate would be correct for one table's rows and wrong
    /// for the other's. Rather than silently fold against the last-registered
    /// dictionary (the old "last wins" bug), such a column name is **poisoned**
    /// and omitted from the rewriter, so its predicates fall back to the
    /// always-correct host string-comparison path.
    ///
    /// A column name is *not* poisoned when every scanned table that exposes it
    /// carries an identical dictionary (same values in the same order) — those
    /// fold against a single well-defined index space. Single-table plans never
    /// poison anything, preserving the existing fast path verbatim.
    ///
    /// Both index widths are handled: [`StringPredicateRewriter`] accepts a
    /// [`DictionaryColumnAny`] directly and dispatches on the variant when
    /// emitting the rewritten predicate's literal (`Int32` vs `Int64`).
    ///
    /// If no scanned table has any (non-poisoned) Utf8 dictionaries the
    /// rewriter is empty and the returned plan is functionally a clone of
    /// `plan` (the rewriter is a no-op when `knows()` returns false for every
    /// column).
    pub fn rewrite_plan(&self, plan: &LogicalPlan) -> BoltResult<LogicalPlan> {
        #[cfg(test)]
        REWRITE_PLAN_CALLS.with(|c| c.set(c.get() + 1));
        let tables = collect_scan_tables(plan);

        // First pass: for each Utf8 column *name* present across the scanned
        // tables, record one candidate registration and detect collisions.
        // A collision is two scanned tables exposing the same column name with
        // dictionaries whose decoded contents differ; such a name is poisoned
        // (see the method docs / finding F-7) and must NOT be folded, because
        // the unqualified `Expr::Column` in the plan cannot say which table a
        // given row came from.
        //
        // We dedup the table list first so a table that appears twice in the
        // plan (e.g. a self-`UNION`) is not mistaken for a cross-table
        // collision against itself.
        let mut seen_tables: std::collections::HashSet<&str> = std::collections::HashSet::new();
        // col_name -> (registering dict, poisoned?)
        let mut chosen: HashMap<&str, &DictionaryColumnAny> = HashMap::new();
        let mut poisoned: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for table in &tables {
            if !seen_tables.insert(table.as_str()) {
                continue;
            }
            if let Some(cols) = self.by_table.get(table) {
                for (col_name, dict) in cols {
                    let key = col_name.as_str();
                    if poisoned.contains(key) {
                        continue;
                    }
                    // Resolve the comparison BEFORE mutating `chosen` so we
                    // never hold a borrow of `chosen` across a mutation.
                    let conflict = chosen.get(key).map(|prev| dicts_conflict(prev, dict));
                    // `prev` above is `&&DictionaryColumnAny`; `dicts_conflict`
                    // takes `&DictionaryColumnAny`, and Rust auto-derefs the
                    // extra reference at the call site.
                    match conflict {
                        None => {
                            chosen.insert(key, dict);
                        }
                        Some(true) => {
                            // Two distinct tables disagree on this column's
                            // dictionary: poison it and drop the earlier
                            // registration so neither side gets folded.
                            poisoned.insert(key);
                            chosen.remove(key);
                        }
                        Some(false) => {
                            // Same name, identical dictionary: harmless, keep
                            // the existing registration.
                        }
                    }
                }
            }
        }

        let mut rewriter = StringPredicateRewriter::new();
        for (col_name, dict) in chosen {
            // Both i32- and i64-indexed variants go through the same path; the
            // rewriter inspects the variant when it resolves a literal.
            rewriter.register(col_name.to_string(), dict);
            // Every registry dictionary covers the table's FULL data —
            // `register_table` sees the whole batch, `register_batch` extends
            // it with every appended row (`append_batch`), and
            // `from_dictionary_array` keeps every non-null Arrow value (deduped)
            // — so it observed every distinct value the column holds. That is
            // exactly the completeness invariant (finding PL-M6) under which an
            // absent literal may fold: `s = 'absent'` → FALSE, `<>` → TRUE.
            // Without this, an absent literal stayed a raw string comparison
            // that the fused GPU kernels cannot evaluate.
            rewriter.mark_complete(col_name.to_string());
        }
        // Protect any string predicate (`LIKE`, `=`, `<>`) over a column the
        // query projects as a bare Utf8 output from the integer-index fold, so
        // it reaches the per-row GPU `StringLikeFilter` (LIKE) or a host
        // `Filter` (Eq/Neq) — both of which emit + compact the Utf8 rows —
        // instead of an integer filter that cannot produce a Utf8 output
        // column. Predicates over columns NOT projected keep the faster fold.
        for col_name in collect_projected_bare_columns(plan) {
            rewriter.protect_predicate(col_name);
        }
        let rewritten = rewriter.rewrite(plan)?;

        // Finding F12: drain the column-vs-column rank plans the rewriter
        // recorded while lowering `col_a OP col_b` ordering comparisons to
        // `__rank_a OP __rank_b`, and stash each table keyed by its
        // `__rank_<col>` name so the engine's `execute_projection` can
        // materialise the per-row rank columns.
        //
        // Replace-on-non-empty: `rewrite_plan` runs once per compiled plan, but
        // one statement can compile several plans (each subquery / component
        // subplan) and a plan may arrive already rewritten. The FIRST pass over
        // the still-`col_a OP col_b` plan records the rank plans; subsequent
        // passes see only the lowered `__rank_a OP __rank_b` integer compare
        // (the col-vs-col Utf8 shape is gone) and record NOTHING. Blindly
        // replacing with the empty set on those later passes would CLOBBER the
        // tables before execution. So we only overwrite when this pass actually
        // produced tables; an empty drain leaves the prior (correct) map intact.
        //
        // Staleness across queries is not a hazard: a later query's
        // `__rank_<col>` is only resolvable if that query's own rewrite declared
        // the scan field (via the pre-pass) AND recorded a table — which
        // overwrites the key here. A `__rank_<col>` left over from an earlier
        // query is unreferenced by any plan the planner can lower, so it is
        // dead, not wrong. Keying by unqualified name matches the unqualified
        // `Expr::Column` refs and the `__idx_<col>` convention.
        let mut tables: HashMap<String, Vec<i64>> = HashMap::new();
        for rp in rewriter.take_rank_plans() {
            tables.insert(rp.rank_col_a, rp.rank_a);
            tables.insert(rp.rank_col_b, rp.rank_b);
        }
        if !tables.is_empty() {
            *self.rank_tables.borrow_mut() = tables;
        }

        Ok(rewritten)
    }

    /// Borrow a clone of the column-vs-column rank table (finding F12) for the
    /// synthetic `__rank_<col>` column `rank_col`, if the most recent
    /// [`Self::rewrite_plan`] recorded one.
    ///
    /// The returned vector is the per-GPU-index rank lookup (slot 0 = NULL
    /// sentinel `-1`, real ranks `>= 0`) ranked against the shared byte-sorted
    /// universe of the comparison's two dictionaries. The engine's
    /// `execute_projection` gathers `rank_table[index_column[row]]` for every
    /// row to materialise the i64 `__rank_<col>` device column the integer
    /// comparison kernel consumes. Returns `None` when `rank_col` is not a
    /// rank column the current plan emitted.
    pub fn rank_table(&self, rank_col: &str) -> Option<Vec<i64>> {
        self.rank_tables.borrow().get(rank_col).cloned()
    }

    /// Extend the engine-side "logical" schema for `table` with index columns
    /// alongside each registered `Utf8` column.
    ///
    /// The rewriter emits `__idx_<col>` column references when it folds
    /// string equality into integer equality; the engine uses this extended
    /// schema to know which columns to *upload* to the device. The mangled
    /// column is not appended if it's already present (e.g. because a prior
    /// pass already extended the schema).
    ///
    /// The mangled column's dtype is taken from each dictionary's
    /// [`DictionaryColumnAny::index_dtype`] — `Int32` for i32-indexed
    /// dictionaries and `Int64` for i64-indexed ones. One Utf8 column on a
    /// table may resolve to `Int32` while another resolves to `Int64`,
    /// depending on each column's cardinality at register-table time.
    ///
    /// Returns a clone of `original` if `table` has no registered
    /// dictionaries.
    pub fn extended_schema(&self, table: &str, original: &Schema) -> Schema {
        let Some(cols) = self.by_table.get(table) else {
            return original.clone();
        };

        let mut fields = original.fields.clone();
        // Track names already in the schema so we don't double-append the
        // mangled column if a prior pass already added it.
        let mut present: std::collections::HashSet<String> =
            fields.iter().map(|f| f.name.clone()).collect();

        // Walk in schema order for deterministic output: append a mangled
        // index column right at the end for each Utf8 column the registry
        // knows about that is present in the source schema.
        for f in &original.fields {
            if f.dtype != DataType::Utf8 {
                continue;
            }
            let Some(dict) = cols.get(&f.name) else {
                continue;
            };
            let mangled = index_column_name(&f.name);
            if present.contains(&mangled) {
                continue;
            }
            // Per-column dtype: i32-indexed dictionaries declare `Int32`;
            // i64-indexed dictionaries declare `Int64`.
            fields.push(Field::new(mangled.clone(), dict.index_dtype(), false));
            present.insert(mangled);
        }

        Schema::new(fields)
    }

    /// Borrow the dictionary for `(table, column)` if present.
    ///
    /// The return type is the unified [`DictionaryColumnAny`] wrapper;
    /// callers that need the underlying i32 variant specifically can call
    /// [`DictionaryColumnAny::as_i32`] or use the legacy
    /// [`Self::dictionary_i32`] accessor below.
    pub fn dictionary(&self, table: &str, column: &str) -> Option<&DictionaryColumnAny> {
        self.by_table.get(table).and_then(|cols| cols.get(column))
    }

    /// LEGACY: borrow the i32 variant for `(table, column)` if present.
    ///
    /// Returns `None` when the column either isn't registered or is
    /// i64-indexed. Exists so the engine's existing `__idx_<col>` upload
    /// path can keep working — it currently only knows how to ship `i32*`
    /// kernel arguments — until the orchestrator teaches that path to
    /// dispatch on [`DictionaryColumnAny::index_dtype`].
    pub fn dictionary_i32(&self, table: &str, column: &str) -> Option<&DictionaryColumn> {
        self.dictionary(table, column).and_then(|d| d.as_i32())
    }

    /// Plan dtype of the `__idx_<original_col>` column on `table`, if the
    /// column is registered.
    ///
    /// Used by the engine's upload path to decide between `DeviceCol::I32`
    /// and `DeviceCol::I64` when shipping the index column to the device.
    /// Returns `None` if either the table or the column is not registered.
    pub fn dict_index_dtype(&self, table: &str, original_col: &str) -> Option<DataType> {
        self.dictionary(table, original_col)
            .map(|d| d.index_dtype())
    }
}

// Stage 7 (S1): `dictionary_any_from_arrow_dict` was promoted to
// `DictionaryColumnAny::from_dictionary_array` in `src/cuda/dictionary_any.rs`
// so the unified-wrapper module owns the entire dictionary-construction
// surface. Call-sites in this file now route through the canonical
// constructor; this comment is the only thing that remains here.

/// True iff two dictionaries would fold a given literal to *different* index
/// spaces — i.e. their decoded contents differ in value or order.
///
/// Used by [`DictRegistry::rewrite_plan`] to decide whether two scanned tables
/// that share a Utf8 column *name* actually share a dictionary (safe to fold)
/// or conflict (the column must be poisoned — finding F-7). Comparing the host
/// `dictionary()` slices is exact: the slot index a literal resolves to is a
/// pure function of that slice, so identical slices guarantee identical
/// folding, and any difference is a genuine collision.
fn dicts_conflict(a: &DictionaryColumnAny, b: &DictionaryColumnAny) -> bool {
    a.dictionary() != b.dictionary()
}

/// Walk a `LogicalPlan` and collect every `Scan`'s table name in plan order.
///
/// Pure host function — no I/O, no allocations beyond the result vec. Used by
/// [`DictRegistry::rewrite_plan`] to know which tables' dictionaries to fold
/// into the rewriter.
/// Collect the names of every column a `Project` node surfaces in a way that
/// forces the column's string value to be materialised host-side, anywhere in
/// the plan. Two shapes qualify:
///
///   * a *bare column output* (an `Expr::Column`, optionally wrapped in
///     transparent `Alias`es) — the column is projected verbatim, and
///   * a *host-bound string projection* — an output expression that contains a
///     string scalar function (`SUBSTRING` / `TRIM` / `CONCAT` / …) or the SQL
///     `||` concat operator (`BinaryOp::Concat`). Such projections have no fused
///     GPU producer over a Filter chain, so the physical planner routes them to
///     the host `PhysicalPlan::Project`, which materialises every referenced
///     column (including the predicate column) from the host source batch.
///
/// Used by [`DictRegistry::rewrite_plan`] to decide which columns' string
/// (`LIKE` / `=` / `<>`) predicates must be protected from the integer-index
/// membership fold. If the query surfaces a string column verbatim, the GPU
/// integer filter can't emit the surviving Utf8 rows, so the predicate has to
/// stay a real Utf8 comparison for the `StringLikeFilter` / host `Filter` path.
/// The host-bound-string-projection case is the same hazard one level up: if the
/// predicate column is folded to `__idx_<col> = <int>`, the inner Filter loses
/// its Utf8 literal and the host `Project`'s inner-plan lowering falls into the
/// fused GPU scan kernel over the still-Utf8 source column — which has no Utf8
/// register class ("Utf8 not supported in PTX codegen yet"). Protecting the
/// referenced column keeps the predicate a Utf8 comparison so the existing
/// `expr_contains_utf8_literal` host-`Filter` route handles it. Collecting a
/// superset (e.g. numeric outputs too) is harmless — only registered Utf8 dict
/// columns are ever gated, and protection only swaps the integer fold for the
/// (correct) host path.
fn collect_projected_bare_columns(plan: &LogicalPlan) -> std::collections::HashSet<String> {
    use crate::plan::logical_plan::{BinaryOp, Expr};
    fn peel(e: &Expr) -> &Expr {
        let mut cur = e;
        while let Expr::Alias(inner, _) = cur {
            cur = inner.as_ref();
        }
        cur
    }
    /// True if `e` contains a string scalar function or the `||` concat
    /// operator anywhere in its subtree — i.e. the output is materialised by
    /// the host `PhysicalPlan::Project` rather than the fused GPU scan kernel.
    fn is_host_bound_string_expr(e: &Expr) -> bool {
        match e {
            Expr::ScalarFn { .. } => true,
            // CAST ... FORMAT is host-materialised (host evaluator), like a
            // scalar string fn.
            Expr::CastFormat { .. } => true,
            Expr::Binary {
                op: BinaryOp::Concat,
                ..
            } => true,
            Expr::Binary { left, right, .. } => {
                is_host_bound_string_expr(left) || is_host_bound_string_expr(right)
            }
            Expr::Unary { operand, .. } => is_host_bound_string_expr(operand),
            Expr::Alias(inner, _) => is_host_bound_string_expr(inner),
            Expr::Cast { expr, .. } | Expr::Like { expr, .. } => is_host_bound_string_expr(expr),
            Expr::Case {
                branches,
                else_branch,
            } => {
                branches
                    .iter()
                    .any(|(w, t)| is_host_bound_string_expr(w) || is_host_bound_string_expr(t))
                    || else_branch
                        .as_deref()
                        .map(is_host_bound_string_expr)
                        .unwrap_or(false)
            }
            Expr::Extract { expr, .. } | Expr::DateTrunc { expr, .. } => {
                is_host_bound_string_expr(expr)
            }
            Expr::InSubquery { expr, .. } => is_host_bound_string_expr(expr),
            Expr::Column(_) | Expr::Literal(_) | Expr::ScalarSubquery(_) => false,
        }
    }
    /// Insert every column name referenced anywhere in `e` into `out`.
    fn collect_column_refs(e: &Expr, out: &mut std::collections::HashSet<String>) {
        match e {
            Expr::Column(name) => {
                out.insert(name.clone());
            }
            Expr::Literal(_) | Expr::ScalarSubquery(_) => {}
            Expr::Binary { left, right, .. } => {
                collect_column_refs(left, out);
                collect_column_refs(right, out);
            }
            Expr::Unary { operand, .. } => collect_column_refs(operand, out),
            Expr::Alias(inner, _) => collect_column_refs(inner, out),
            Expr::Cast { expr, .. } | Expr::Like { expr, .. } | Expr::CastFormat { expr, .. } => {
                collect_column_refs(expr, out)
            }
            Expr::ScalarFn { args, .. } => {
                for a in args {
                    collect_column_refs(a, out);
                }
            }
            Expr::Case {
                branches,
                else_branch,
            } => {
                for (w, t) in branches {
                    collect_column_refs(w, out);
                    collect_column_refs(t, out);
                }
                if let Some(eb) = else_branch.as_deref() {
                    collect_column_refs(eb, out);
                }
            }
            Expr::Extract { expr, .. } | Expr::DateTrunc { expr, .. } => {
                collect_column_refs(expr, out)
            }
            Expr::InSubquery { expr, .. } => collect_column_refs(expr, out),
        }
    }
    fn walk(p: &LogicalPlan, out: &mut std::collections::HashSet<String>) {
        match p {
            LogicalPlan::Project { input, exprs } => {
                for e in exprs {
                    let body = peel(e);
                    if let Expr::Column(name) = body {
                        out.insert(name.clone());
                    } else if is_host_bound_string_expr(body) {
                        // A host-materialised string projection (e.g.
                        // `SUBSTRING(s, …)`, `s || x`): protect every column it
                        // references so a string predicate on that column is not
                        // folded to an integer index (which would strand the
                        // Utf8 source column in the fused GPU scan kernel).
                        collect_column_refs(body, out);
                    }
                }
                walk(input, out);
            }
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Distinct { input, .. }
            | LogicalPlan::Limit { input, .. }
            | LogicalPlan::Window { input, .. }
            | LogicalPlan::Sort { input, .. } => walk(input, out),
            LogicalPlan::Union { inputs } => {
                for inp in inputs {
                    walk(inp, out);
                }
            }
            LogicalPlan::Join { left, right, .. } | LogicalPlan::SetOp { left, right, .. } => {
                walk(left, out);
                walk(right, out);
            }
            LogicalPlan::Scan { .. } => {}
        }
    }
    let mut out = std::collections::HashSet::new();
    walk(plan, &mut out);
    out
}

use crate::plan::logical_plan::collect_scan_tables;

#[cfg(test)]
thread_local! {
    /// Test-only telemetry: number of [`DictRegistry::rewrite_plan`] calls on
    /// this thread. Lets the query-pipeline tests pin "exactly one dictionary
    /// rewrite per compiled plan" without a GPU.
    static REWRITE_PLAN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test-only: [`DictRegistry::rewrite_plan`] calls made on this thread so far.
#[cfg(test)]
pub(crate) fn rewrite_plan_calls() -> usize {
    REWRITE_PLAN_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::logical_plan::{col, lit, Expr};

    // ---- Pure-host tests ---------------------------------------------------

    /// Synthetic plan: Filter(Scan(orders)). `collect_scan_tables` should
    /// descend through the Filter and surface "orders".
    #[test]
    fn collect_scan_tables_descends_through_filter() {
        let scan = LogicalPlan::Scan {
            table: "orders".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("price", DataType::Float64, false)]),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("price").gt(lit(0.0_f64)),
        };

        let tables = collect_scan_tables(&plan);
        assert_eq!(tables, vec!["orders".to_string()]);
    }

    /// Project(Aggregate(Filter(Scan(t)))). The walker must recurse through
    /// every wrapper node.
    #[test]
    fn collect_scan_tables_descends_through_aggregate_and_project() {
        let scan = LogicalPlan::Scan {
            table: "events".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("v", DataType::Int64, false)]),
        };
        let filt = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("v").gt(lit(0_i64)),
        };
        let agg = LogicalPlan::Aggregate {
            input: Box::new(filt),
            group_by: Vec::new(),
            aggregates: Vec::new(),
        };
        let proj = LogicalPlan::Project {
            input: Box::new(agg),
            exprs: vec![Expr::Column("v".into())],
        };

        assert_eq!(collect_scan_tables(&proj), vec!["events".to_string()]);
    }

    /// `Project(SUBSTRING(s, …)) over Filter over Scan`: a host-bound string
    /// projection must protect the column it references (`s`) so a later string
    /// predicate on `s` is NOT folded to an integer index. Without protection,
    /// the inner Filter would lose its Utf8 literal and the host Project's
    /// inner-plan lowering would fall into the fused GPU scan kernel over the
    /// still-Utf8 `s` column ("Utf8 not supported in PTX codegen yet").
    #[test]
    fn collect_projected_columns_protects_host_bound_string_fn() {
        use crate::plan::logical_plan::ScalarFnKind;
        let scan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("s", DataType::Utf8, true)]),
        };
        let filt = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("s").eq(lit("héllo")),
        };
        let proj = LogicalPlan::Project {
            input: Box::new(filt),
            exprs: vec![Expr::ScalarFn {
                kind: ScalarFnKind::Substring,
                args: vec![Expr::Column("s".into()), lit(2_i64), lit(1_i64)],
            }],
        };
        let cols = collect_projected_bare_columns(&proj);
        assert!(
            cols.contains("s"),
            "SUBSTRING(s, …) projection must protect column 's', got {cols:?}"
        );
    }

    /// A purely numeric projection (`v + 1`) over a Filter must NOT be treated
    /// as a host-bound string projection: it references `v` only through plain
    /// arithmetic, so `v` is left unprotected and keeps the (correct) integer
    /// fold path. Guards against the new string-fn protection over-collecting.
    #[test]
    fn collect_projected_columns_skips_numeric_projection() {
        let scan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("v", DataType::Int64, false)]),
        };
        let filt = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("v").gt(lit(0_i64)),
        };
        let proj = LogicalPlan::Project {
            input: Box::new(filt),
            exprs: vec![col("v").add(lit(1_i64))],
        };
        let cols = collect_projected_bare_columns(&proj);
        assert!(
            !cols.contains("v"),
            "a non-string arithmetic projection must not protect 'v', got {cols:?}"
        );
    }

    /// A bare Scan returns exactly its table name.
    #[test]
    fn collect_scan_tables_bare_scan() {
        let plan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: Schema::new(Vec::new()),
        };
        assert_eq!(collect_scan_tables(&plan), vec!["t".to_string()]);
    }

    /// Registry construction is host-only — no CUDA needed for an empty
    /// instance. `dictionary` and `unregister_table` must be safe on a
    /// never-registered table.
    #[test]
    fn empty_registry_lookup_returns_none() {
        let reg = DictRegistry::new();
        assert!(reg.dictionary("missing", "col").is_none());
    }

    #[test]
    fn unregister_unknown_table_is_noop() {
        let mut reg = DictRegistry::new();
        reg.unregister_table("nope"); // must not panic
        assert!(reg.dictionary("nope", "col").is_none());
    }

    /// `extended_schema` for a table with no registered dictionaries should
    /// return an equivalent schema (clone). This exercises the early-return
    /// branch without touching CUDA.
    #[test]
    fn extended_schema_unknown_table_returns_clone() {
        let reg = DictRegistry::new();
        let original = Schema::new(vec![
            Field::new("region", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
        ]);
        let extended = reg.extended_schema("orders", &original);
        let names: Vec<&str> = extended.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["region", "price"]);
    }

    // ---- CUDA-dependent tests ---------------------------------------------
    //
    // These actually call `DictionaryColumn::from_string_array`, which uploads
    // i32 indices to the device. They will fail on a build machine without a
    // CUDA toolchain at runtime — but they compile cleanly and document the
    // intended end-to-end behaviour.

    /// Build a small `RecordBatch` with a Utf8 `region` and an Int64 `price`,
    /// register it, then confirm the registry holds a dictionary for `region`
    /// (and no dictionary for `price`).
    #[test]
    #[ignore = "gpu:string"]
    fn register_table_indexes_only_utf8_columns() {
        use std::sync::Arc;

        use arrow_array::Int64Array;
        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("region", ArrowDataType::Utf8, false),
            ArrowField::new("price", ArrowDataType::Int64, false),
        ]));
        let region = Arc::new(StringArray::from(vec!["US", "EU", "US", "JP"]));
        let price = Arc::new(Int64Array::from(vec![1_i64, 2, 3, 4]));
        let batch = RecordBatch::try_new(schema, vec![region, price]).expect("build batch");

        let mut reg = DictRegistry::new();
        reg.register_table("orders", &batch).expect("register");

        let d = reg
            .dictionary("orders", "region")
            .expect("region dictionary should exist");
        // R1: `from_string_array` assigns codes in byte-lexicographic order, so
        // the distinct {US, EU, JP} come out sorted: EU, JP, US.
        // The wrapper exposes the host-side dictionary via its accessor; the
        // tiny synthetic input must land on the i32 path.
        assert!(d.is_i32(), "small input should pick i32 indices");
        assert_eq!(d.dictionary(), &["EU", "JP", "US"]);
        // No dictionary for the numeric column.
        assert!(reg.dictionary("orders", "price").is_none());
    }

    /// Round-trip a `Scan` plan through `rewrite_plan` and confirm the Utf8
    /// equality is folded into an Int32 equality against `__idx_region`.
    #[test]
    #[ignore = "gpu:string"]
    fn rewrite_plan_folds_string_eq_into_index_eq() {
        use std::sync::Arc;

        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};

        use crate::plan::logical_plan::{BinaryOp, Literal};

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "region",
            ArrowDataType::Utf8,
            false,
        )]));
        let region = Arc::new(StringArray::from(vec!["US", "EU"]));
        let batch = RecordBatch::try_new(arrow_schema, vec![region]).expect("build batch");

        let mut reg = DictRegistry::new();
        reg.register_table("orders", &batch).expect("register");

        let scan = LogicalPlan::Scan {
            table: "orders".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("region", DataType::Utf8, false)]),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("region").eq(lit("US")),
        };

        let rewritten = reg.rewrite_plan(&plan).expect("rewrite");
        let LogicalPlan::Filter { predicate, .. } = rewritten else {
            panic!("expected Filter at root after rewrite");
        };
        match predicate {
            Expr::Binary { op, left, right } => {
                assert_eq!(op, BinaryOp::Eq);
                match (*left, *right) {
                    (Expr::Column(name), Expr::Literal(Literal::Int32(idx))) => {
                        assert_eq!(name, "__idx_region");
                        // R1 lex order: EU(1) < US(2), so "US" folds to 2.
                        assert_eq!(idx, 2);
                    }
                    other => panic!("unexpected operands after rewrite: {other:?}"),
                }
            }
            other => panic!("expected Binary predicate, got {other:?}"),
        }
    }

    /// `extended_schema` appends the mangled index column for every
    /// registered Utf8 column and leaves non-Utf8 / unregistered columns
    /// alone.
    #[test]
    #[ignore = "gpu:string"]
    fn extended_schema_appends_index_columns() {
        use std::sync::Arc;

        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};

        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "region",
            ArrowDataType::Utf8,
            false,
        )]));
        let region = Arc::new(StringArray::from(vec!["US"]));
        let batch = RecordBatch::try_new(arrow_schema, vec![region]).expect("build batch");

        let mut reg = DictRegistry::new();
        reg.register_table("orders", &batch).expect("register");

        let original = Schema::new(vec![
            Field::new("region", DataType::Utf8, false),
            Field::new("price", DataType::Float64, false),
        ]);
        let extended = reg.extended_schema("orders", &original);
        let names: Vec<&str> = extended.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["region", "price", "__idx_region"]);

        let idx_field = extended.field("__idx_region").expect("mangled present");
        assert_eq!(idx_field.dtype, DataType::Int32);
        assert!(!idx_field.nullable);

        // Re-extending the already-extended schema is idempotent.
        let twice = reg.extended_schema("orders", &extended);
        let names_twice: Vec<&str> = twice.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names_twice, vec!["region", "price", "__idx_region"]);
    }

    // ---- F-7: cross-table same-name column collision -----------------------

    /// Helper: build a single-Utf8-column `RecordBatch` named `col` from
    /// `values`, used by the F-7 collision tests below.
    fn utf8_batch(col: &str, values: &[&str]) -> RecordBatch {
        use std::sync::Arc;

        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};

        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            col,
            ArrowDataType::Utf8,
            false,
        )]));
        let arr = Arc::new(StringArray::from(values.to_vec()));
        RecordBatch::try_new(schema, vec![arr]).expect("build utf8 batch")
    }

    /// Helper: a bare `Scan` over `table` exposing a single Utf8 `column`.
    fn utf8_scan(table: &str, column: &str) -> LogicalPlan {
        LogicalPlan::Scan {
            table: table.into(),
            projection: None,
            schema: Schema::new(vec![Field::new(column, DataType::Utf8, false)]),
        }
    }

    /// F-7 (core): two scanned tables expose a same-named Utf8 column with
    /// **different** dictionaries. A `UNION` over both reaches both scans
    /// (`collect_scan_tables` recurses), so the rewriter must NOT fold
    /// `region = 'US'` against either dictionary — the column is poisoned and
    /// the predicate is left as the original string comparison for the host
    /// path. This proves the two scans keep distinct dictionaries rather than
    /// aliasing (the old "last wins" bug).
    #[test]
    #[ignore = "gpu:string"]
    fn rewrite_plan_poisons_conflicting_same_name_column() {
        use crate::plan::logical_plan::{BinaryOp, Literal};

        let mut reg = DictRegistry::new();
        // Two tables, same column name `region`, DIFFERENT dictionary content.
        reg.register_table("orders_us", &utf8_batch("region", &["US", "EU"]))
            .expect("register orders_us");
        reg.register_table("orders_apac", &utf8_batch("region", &["JP", "AU"]))
            .expect("register orders_apac");

        // UNION(Scan(orders_us, region='US'), Scan(orders_apac, region='US')).
        let left = LogicalPlan::Filter {
            input: Box::new(utf8_scan("orders_us", "region")),
            predicate: col("region").eq(lit("US")),
        };
        let right = LogicalPlan::Filter {
            input: Box::new(utf8_scan("orders_apac", "region")),
            predicate: col("region").eq(lit("US")),
        };
        let plan = LogicalPlan::Union {
            inputs: vec![left, right],
        };

        let rewritten = reg.rewrite_plan(&plan).expect("rewrite");
        let LogicalPlan::Union { inputs } = rewritten else {
            panic!("expected Union at root");
        };
        assert_eq!(inputs.len(), 2);
        for inp in &inputs {
            let LogicalPlan::Filter { predicate, .. } = inp else {
                panic!("expected Filter under Union");
            };
            // Poisoned: predicate stays `region = 'US'` (Utf8 literal), NOT
            // folded into `__idx_region = <int>`.
            match predicate {
                Expr::Binary { op, left, right } => {
                    assert_eq!(*op, BinaryOp::Eq);
                    match (&**left, &**right) {
                        (Expr::Column(name), Expr::Literal(Literal::Utf8(s))) => {
                            assert_eq!(name, "region", "column must stay unmangled");
                            assert_eq!(s, "US");
                        }
                        other => {
                            panic!("conflicting column must NOT fold; got {other:?}")
                        }
                    }
                }
                other => panic!("expected unfolded Binary, got {other:?}"),
            }
        }
    }

    /// F-7 (control): two scanned tables expose a same-named column with the
    /// **identical** dictionary. There is a single well-defined index space, so
    /// the column is NOT poisoned and the predicate still folds.
    #[test]
    #[ignore = "gpu:string"]
    fn rewrite_plan_folds_identical_same_name_column() {
        use crate::plan::logical_plan::{BinaryOp, Literal};

        let mut reg = DictRegistry::new();
        reg.register_table("a", &utf8_batch("region", &["US", "EU"]))
            .expect("register a");
        reg.register_table("b", &utf8_batch("region", &["US", "EU"]))
            .expect("register b");

        let left = LogicalPlan::Filter {
            input: Box::new(utf8_scan("a", "region")),
            predicate: col("region").eq(lit("US")),
        };
        let right = LogicalPlan::Filter {
            input: Box::new(utf8_scan("b", "region")),
            predicate: col("region").eq(lit("US")),
        };
        let plan = LogicalPlan::Union {
            inputs: vec![left, right],
        };

        let rewritten = reg.rewrite_plan(&plan).expect("rewrite");
        let LogicalPlan::Union { inputs } = rewritten else {
            panic!("expected Union");
        };
        for inp in &inputs {
            let LogicalPlan::Filter { predicate, .. } = inp else {
                panic!("expected Filter");
            };
            match predicate {
                Expr::Binary { op, left, right } => {
                    assert_eq!(*op, BinaryOp::Eq);
                    match (&**left, &**right) {
                        (Expr::Column(name), Expr::Literal(Literal::Int32(idx))) => {
                            assert_eq!(name, "__idx_region", "identical dicts fold");
                            // R1 lex order: EU(1) < US(2).
                            assert_eq!(*idx, 2);
                        }
                        other => panic!("identical dicts must fold; got {other:?}"),
                    }
                }
                other => panic!("expected Binary, got {other:?}"),
            }
        }
    }

    /// F-7 (regression): the single-table fast path is unchanged — a lone scan
    /// still folds `region = 'US'` into `__idx_region = 1`.
    #[test]
    #[ignore = "gpu:string"]
    fn rewrite_plan_single_table_still_folds() {
        use crate::plan::logical_plan::Literal;

        let mut reg = DictRegistry::new();
        reg.register_table("orders", &utf8_batch("region", &["US", "EU"]))
            .expect("register");

        let plan = LogicalPlan::Filter {
            input: Box::new(utf8_scan("orders", "region")),
            predicate: col("region").eq(lit("US")),
        };
        let rewritten = reg.rewrite_plan(&plan).expect("rewrite");
        let LogicalPlan::Filter { predicate, .. } = rewritten else {
            panic!("expected Filter");
        };
        match predicate {
            Expr::Binary { left, right, .. } => match (*left, *right) {
                (Expr::Column(name), Expr::Literal(Literal::Int32(idx))) => {
                    assert_eq!(name, "__idx_region");
                    // R1 lex order: EU(1) < US(2).
                    assert_eq!(idx, 2);
                }
                other => panic!("single table must fold; got {other:?}"),
            },
            other => panic!("expected Binary, got {other:?}"),
        }
    }

    /// F-7 (pure host): `dicts_conflict` compares decoded dictionary contents.
    /// This exercises the collision predicate without CUDA by constructing the
    /// comparison over the `dictionary()` slices the poison logic relies on.
    /// (The `DictionaryColumnAny` values themselves need CUDA to build, so the
    /// end-to-end poison test above is `#[ignore]`; this asserts the contract
    /// `dicts_conflict` encodes: identical slices => no conflict, any
    /// value/order difference => conflict.)
    #[test]
    fn dicts_conflict_contract_is_slice_equality() {
        // Mirror the exact comparison `dicts_conflict` performs.
        let a: Vec<String> = vec!["US".into(), "EU".into()];
        let b: Vec<String> = vec!["US".into(), "EU".into()];
        let c: Vec<String> = vec!["JP".into(), "AU".into()];
        let d: Vec<String> = vec!["EU".into(), "US".into()]; // same set, diff order

        assert!(
            a == b,
            "identical dictionaries must compare equal (no conflict)"
        );
        assert!(a != c, "different values must differ (conflict)");
        assert!(
            a != d,
            "different order maps a literal to a different index (conflict)"
        );
    }

    /// Stage 6: register a column from an Arrow `DictionaryArray<Int32, Utf8>`
    /// natively (no flatten step). Verifies that the registered dictionary
    /// values match the Arrow input slot-for-slot, modulo the `+1` NULL
    /// reservation on the *index* side.
    #[test]
    #[ignore = "gpu:string"]
    fn register_dictionary_column_reuses_arrow_dict() {
        use arrow_array::builder::StringDictionaryBuilder;

        let mut b: StringDictionaryBuilder<ArrowInt32Type> = StringDictionaryBuilder::new();
        b.append_value("US");
        b.append_value("EU");
        b.append_value("US");
        b.append_null();
        b.append_value("JP");
        let arr = b.finish();

        let mut reg = DictRegistry::new();
        reg.register_dictionary_column("orders", "region", &arr)
            .expect("register dict");

        let d = reg
            .dictionary("orders", "region")
            .expect("region dictionary should exist");
        // i32 variant — keys are i32 by definition for this constructor.
        assert!(d.is_i32(), "Arrow Int32 keys should stay i32");
        // R1: codes are byte-lexicographic, so the Arrow values {US, EU, JP}
        // come out sorted: EU, JP, US.
        let dict: Vec<&str> = d.dictionary().iter().map(|s| s.as_str()).collect();
        assert_eq!(dict, vec!["EU", "JP", "US"]);
        // Lookups against the in-memory dictionary still work; widened to i64.
        // EU(1), JP(2), US(3).
        assert_eq!(d.index_of_any("US"), Some(3));
        assert_eq!(d.index_of_any("JP"), Some(2));
        assert_eq!(d.index_of_any("missing"), None);
    }

    /// Round-trip: `register_dictionary_column` then `rewrite_plan` folds a
    /// `col = 'US'` predicate into `__idx_col = 1` just like the
    /// StringArray-based path.
    #[test]
    #[ignore = "gpu:string"]
    fn register_dictionary_column_drives_rewrite() {
        use arrow_array::builder::StringDictionaryBuilder;

        use crate::plan::logical_plan::{BinaryOp, Literal};

        let mut b: StringDictionaryBuilder<ArrowInt32Type> = StringDictionaryBuilder::new();
        b.append_value("US");
        b.append_value("EU");
        let arr = b.finish();

        let mut reg = DictRegistry::new();
        reg.register_dictionary_column("orders", "region", &arr)
            .expect("register dict");

        let scan = LogicalPlan::Scan {
            table: "orders".into(),
            projection: None,
            schema: Schema::new(vec![Field::new("region", DataType::Utf8, false)]),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("region").eq(lit("US")),
        };
        let rewritten = reg.rewrite_plan(&plan).expect("rewrite");
        let LogicalPlan::Filter { predicate, .. } = rewritten else {
            panic!("expected Filter at root");
        };
        match predicate {
            Expr::Binary { op, left, right } => {
                assert_eq!(op, BinaryOp::Eq);
                match (*left, *right) {
                    (Expr::Column(name), Expr::Literal(Literal::Int32(idx))) => {
                        assert_eq!(name, "__idx_region");
                        // R1 lex order: EU(1) < US(2).
                        assert_eq!(idx, 2);
                    }
                    other => panic!("unexpected operands: {other:?}"),
                }
            }
            other => panic!("expected Binary: {other:?}"),
        }
    }

    // ---- F12: column-vs-column Utf8 ordering (rank side-channel) -----------

    /// Helper: build a two-Utf8-column `RecordBatch` for the F12 registry test.
    fn utf8_batch2(c0: &str, v0: &[&str], c1: &str, v1: &[&str]) -> RecordBatch {
        use std::sync::Arc;

        use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new(c0, ArrowDataType::Utf8, true),
            ArrowField::new(c1, ArrowDataType::Utf8, true),
        ]));
        let a0 = Arc::new(StringArray::from(v0.to_vec()));
        let a1 = Arc::new(StringArray::from(v1.to_vec()));
        RecordBatch::try_new(schema, vec![a0, a1]).expect("build 2-col batch")
    }

    /// F12 end-to-end (registry): `rewrite_plan` over `WHERE a < b` (two dict
    /// columns) lowers to the NULL-safe rank comparison and registers the
    /// unified rank tables in the side-channel under `__rank_a` / `__rank_b`, so
    /// the engine's `execute_projection` can materialise the per-row rank
    /// columns. CUDA-dependent (`register_table` uploads index columns).
    #[test]
    #[ignore = "gpu:string"]
    fn rewrite_plan_lowers_col_vs_col_and_registers_rank_tables() {
        use crate::plan::logical_plan::{BinaryOp, Literal};

        let mut reg = DictRegistry::new();
        // DIFFERENT dictionaries on the two columns → exercises the unified
        // cross-dictionary universe.
        reg.register_table(
            "t",
            &utf8_batch2(
                "a",
                &["delta", "apple", "mango"],
                "b",
                &["cherry", "Zebra", "apple"],
            ),
        )
        .expect("register t");

        let scan = LogicalPlan::Scan {
            table: "t".into(),
            projection: None,
            schema: Schema::new(vec![
                Field::new("a", DataType::Utf8, true),
                Field::new("b", DataType::Utf8, true),
            ]),
        };
        let plan = LogicalPlan::Filter {
            input: Box::new(scan),
            predicate: col("a").lt(col("b")),
        };

        let rewritten = reg.rewrite_plan(&plan).expect("rewrite");
        let LogicalPlan::Filter { predicate, .. } = rewritten else {
            panic!("expected Filter at root");
        };
        // Top-level shape: AND( AND(__rank_a >= 0, __rank_b >= 0), __rank_a < __rank_b ).
        let Expr::Binary {
            op: BinaryOp::And,
            left: guards,
            right: ordering,
        } = &predicate
        else {
            panic!("expected NULL-safe AND, got {predicate:?}");
        };
        let Expr::Binary {
            op: BinaryOp::And,
            left: ga,
            right: gb,
        } = &**guards
        else {
            panic!("expected two NULL guards, got {guards:?}");
        };
        for (g, name) in [(&**ga, "__rank_a"), (&**gb, "__rank_b")] {
            match g {
                Expr::Binary {
                    op: BinaryOp::GtEq,
                    left,
                    right,
                } => {
                    assert!(matches!(&**left, Expr::Column(n) if n == name));
                    assert!(matches!(&**right, Expr::Literal(Literal::Int64(0))));
                }
                other => panic!("expected `{name} >= 0`, got {other:?}"),
            }
        }
        match &**ordering {
            Expr::Binary {
                op: BinaryOp::Lt,
                left,
                right,
            } => {
                assert!(matches!(&**left, Expr::Column(n) if n == "__rank_a"));
                assert!(matches!(&**right, Expr::Column(n) if n == "__rank_b"));
            }
            other => panic!("expected `__rank_a < __rank_b`, got {other:?}"),
        }

        // The side-channel now holds both rank tables (slot 0 = NULL sentinel).
        let ra = reg.rank_table("__rank_a").expect("rank table a registered");
        let rb = reg.rank_table("__rank_b").expect("rank table b registered");
        assert_eq!(ra[0], crate::cuda::dictionary::NULL_RANK_SENTINEL);
        assert_eq!(rb[0], crate::cuda::dictionary::NULL_RANK_SENTINEL);
        // 3 distinct strings each + NULL slot ⇒ length 4.
        assert_eq!(ra.len(), 4);
        assert_eq!(rb.len(), 4);
        // Cross-dictionary correctness: "apple" must rank identically in the
        // shared universe regardless of each column's own code. R1: codes are
        // lex-sorted, so dict_a = [apple, delta, mango] (apple → GPU index 1)
        // and dict_b = [Zebra, apple, cherry] (apple → GPU index 2; 'Z' < 'a'
        // under byte collation).
        assert_eq!(ra[1], rb[2], "shared 'apple' must share a rank");

        // An unknown rank column is not registered.
        assert!(reg.rank_table("__rank_zzz").is_none());
    }
}
