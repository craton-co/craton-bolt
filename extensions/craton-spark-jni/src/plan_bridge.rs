// SPDX-License-Identifier: Apache-2.0

//! Plan lowering and deterministic execution-tier gatekeeping between Spark
//! Catalyst subtrees (Track A canonical SQL and Track B JSON Subplan IR) and
//! `craton_bolt::plan`.

use std::borrow::Cow;
use std::collections::HashMap;

use craton_bolt::plan::logical_plan::intern_timezone;
use craton_bolt::plan::optimizer::run_to_fixpoint;
use craton_bolt::plan::{
    default_passes, lower_physical, parse_sql, DataType, ExecutionTier, Field, MemTableProvider,
    Schema, TimeUnit,
};
use serde::{Deserialize, Serialize};

use crate::error::{SparkJniError, SparkJniResult};

/// Default input table placeholder used during Catalyst planning and Track A SQL.
pub const DEFAULT_INPUT_TABLE: &str = "__input_0";

fn default_true() -> bool {
    true
}

fn default_join_type() -> String {
    "INNER".to_owned()
}

/// JSON schema descriptor passed from Spark (`BoltValidator` / `BoltFusedExec`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SparkSchemaJson {
    pub fields: Vec<SparkFieldJson>,
    #[serde(default)]
    pub broadcasts: HashMap<String, Vec<SparkFieldJson>>,
}

/// Single column descriptor in [`SparkSchemaJson`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SparkFieldJson {
    pub name: String,
    pub data_type: String,
    #[serde(default = "default_true")]
    pub nullable: bool,
}

/// Projection or aggregate expression in Track B [`SubplanNode`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ProjectExpr {
    Named {
        expr: String,
        #[serde(default)]
        alias: Option<String>,
    },
    Sql(String),
}

impl ProjectExpr {
    fn to_sql(&self) -> SparkJniResult<String> {
        match self {
            Self::Named { expr, alias } => {
                let expr = expr.trim();
                if expr.is_empty() {
                    return Err(SparkJniError::Validation(
                        "projection expression cannot be empty".to_owned(),
                    ));
                }
                validate_sql_fragment(expr, "projection expression", false)?;
                match alias.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
                    Some(alias) => Ok(format!("{expr} AS {}", quote_ident(alias)?)),
                    None => Ok(expr.to_owned()),
                }
            }
            Self::Sql(raw) => {
                let raw = raw.trim();
                if raw.is_empty() {
                    return Err(SparkJniError::Validation(
                        "projection SQL expression cannot be empty".to_owned(),
                    ));
                }
                validate_sql_fragment(raw, "projection SQL expression", false)?;
                Ok(raw.to_owned())
            }
        }
    }
}

/// Sort key descriptor for [`SubplanNode::Sort`].
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SortKey {
    pub expr: String,
    #[serde(default = "default_true")]
    pub ascending: bool,
    #[serde(default)]
    pub nulls_first: Option<bool>,
}

impl SortKey {
    fn to_sql(&self) -> SparkJniResult<String> {
        let expr = self.expr.trim();
        if expr.is_empty() {
            return Err(SparkJniError::Validation(
                "sort key expression cannot be empty".to_owned(),
            ));
        }
        validate_sql_fragment(expr, "sort key expression", false)?;
        let dir = if self.ascending { "ASC" } else { "DESC" };
        let nulls = match self.nulls_first {
            Some(true) => " NULLS FIRST",
            Some(false) => " NULLS LAST",
            None => "",
        };
        Ok(format!("{expr} {dir}{nulls}"))
    }
}

/// Track B compact JSON Subplan IR representing a fused Spark Catalyst subtree.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "kind")]
pub enum SubplanNode {
    Scan {
        #[serde(default)]
        table: Option<String>,
        #[serde(default)]
        columns: Vec<String>,
    },
    Filter {
        input: Box<SubplanNode>,
        predicate: String,
    },
    Project {
        input: Box<SubplanNode>,
        expressions: Vec<ProjectExpr>,
    },
    Aggregate {
        input: Box<SubplanNode>,
        #[serde(default)]
        group_by: Vec<String>,
        aggregates: Vec<ProjectExpr>,
    },
    Sort {
        input: Box<SubplanNode>,
        order_by: Vec<SortKey>,
        #[serde(default)]
        limit: Option<usize>,
    },
    BroadcastHashJoin {
        left: Box<SubplanNode>,
        right_table: String,
        #[serde(default = "default_join_type")]
        join_type: String,
        condition: String,
        #[serde(default)]
        output_columns: Vec<String>,
    },
    RawSql {
        sql: String,
    },
}

/// JSON subplan envelope emitted by Scala `BoltPlanEmitter.emitSubplanJson`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EmitterSubplanJson {
    #[serde(default)]
    pub version: Option<u32>,
    #[serde(default)]
    pub input_table: Option<String>,
    pub sql: String,
    #[serde(default)]
    pub broadcast_tables: Vec<String>,
    #[serde(default)]
    pub stage_kind: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum PlanPayload {
    Subplan(SubplanNode),
    Emitter(EmitterSubplanJson),
}

/// Result returned to Spark Catalyst planning by [`check_execution_tier`].
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct TierCheckResult {
    pub tier: String,
    pub eligible: bool,
    pub sql: String,
    pub reason: String,
    /// Bolt output column types, in order, using the same names Spark sends in
    /// [`SparkFieldJson::data_type`] so the caller can compare them 1:1.
    #[serde(default)]
    pub output_types: Vec<String>,
}

/// Bolt type name matching the Scala `BoltSchema.boltTypeName` spelling.
pub fn bolt_type_name(dt: &DataType) -> String {
    match dt {
        DataType::Bool => "Bool".to_owned(),
        DataType::Int32 => "Int32".to_owned(),
        DataType::Int64 => "Int64".to_owned(),
        DataType::Float32 => "Float32".to_owned(),
        DataType::Float64 => "Float64".to_owned(),
        DataType::Utf8 => "Utf8".to_owned(),
        DataType::Date32 => "Date32".to_owned(),
        DataType::Decimal128(p, s) => format!("Decimal128({p}, {s})"),
        DataType::Timestamp(unit, tz) => format!("Timestamp({unit:?}, {})", tz.unwrap_or("None")),
        DataType::Extended(arrow) => format!("{arrow}"),
        other => format!("{other:?}"),
    }
}

/// Quote a SQL identifier using ANSI double-quotes, rejecting empty or NUL-bearing names.
pub fn quote_ident(ident: &str) -> SparkJniResult<String> {
    if ident.is_empty() {
        return Err(SparkJniError::Validation(
            "SQL identifier cannot be empty".to_owned(),
        ));
    }
    if ident.contains('\0') {
        return Err(SparkJniError::Validation(
            "SQL identifier cannot contain NUL bytes".to_owned(),
        ));
    }
    Ok(format!("\"{}\"", ident.replace('"', "\"\"")))
}

/// Map a Spark/Arrow type name string to [`craton_bolt::plan::DataType`].
pub fn spark_type_to_bolt(raw: &str) -> SparkJniResult<DataType> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SparkJniError::Validation(
            "field data_type cannot be empty".to_owned(),
        ));
    }
    let lower = trimmed.to_ascii_lowercase();

    match lower.as_str() {
        "boolean" | "bool" | "booleantype" => return Ok(DataType::Bool),
        "int" | "int32" | "integer" | "integertype" => return Ok(DataType::Int32),
        "long" | "int64" | "bigint" | "longtype" => return Ok(DataType::Int64),
        "float" | "float32" | "floattype" => return Ok(DataType::Float32),
        "double" | "float64" | "doubletype" => return Ok(DataType::Float64),
        "string" | "utf8" | "stringtype" | "varchar" => return Ok(DataType::Utf8),
        "date" | "date32" | "datetype" => return Ok(DataType::Date32),
        "timestamp" | "timestamptype" | "timestamp_ntz" => {
            return Ok(DataType::Timestamp(TimeUnit::Microsecond, None));
        }
        "timestamp_ltz" => {
            return Ok(DataType::Timestamp(
                TimeUnit::Microsecond,
                Some(intern_timezone("UTC")),
            ));
        }
        _ => {}
    }

    if let Some(inner) = strip_type_args(&lower, &["timestamp(", "timestamptype("]) {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.is_empty() || parts.len() > 2 {
            return Err(SparkJniError::Validation(format!(
                "invalid Timestamp type specification '{trimmed}'"
            )));
        }
        let unit = match parts[0] {
            "s" | "sec" | "second" => TimeUnit::Second,
            "ms" | "milli" | "millisecond" => TimeUnit::Millisecond,
            "us" | "micro" | "microsecond" => TimeUnit::Microsecond,
            "ns" | "nano" | "nanosecond" => TimeUnit::Nanosecond,
            _ => {
                return Err(SparkJniError::Unsupported(format!(
                    "unsupported Timestamp unit '{}' in '{trimmed}'",
                    parts[0]
                )));
            }
        };
        let tz = match parts.get(1).copied() {
            None | Some("") | Some("none") | Some("null") => None,
            Some(_) => {
                // Slice original casing from `trimmed` so "UTC" / IANA zone names stay canonical.
                let orig_inner = trimmed
                    .split_once('(')
                    .and_then(|(_, rest)| rest.strip_suffix(')'))
                    .unwrap_or("");
                let raw_tz = orig_inner
                    .split_once(',')
                    .map(|(_, t)| t.trim())
                    .unwrap_or("");
                if raw_tz.is_empty() {
                    None
                } else {
                    Some(intern_timezone(raw_tz))
                }
            }
        };
        return Ok(DataType::Timestamp(unit, tz));
    }

    if let Some(inner) = strip_type_args(&lower, &["decimaltype(", "decimal128(", "decimal("]) {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() != 2 {
            return Err(SparkJniError::Validation(format!(
                "invalid Decimal type specification '{trimmed}', expected Decimal(precision, scale)"
            )));
        }
        let precision: u8 = parts[0].parse().map_err(|_| {
            SparkJniError::Validation(format!("invalid Decimal precision in '{trimmed}'"))
        })?;
        let scale: i8 = parts[1].parse().map_err(|_| {
            SparkJniError::Validation(format!("invalid Decimal scale in '{trimmed}'"))
        })?;
        if !(1..=38).contains(&precision) {
            return Err(SparkJniError::Unsupported(format!(
                "Decimal precision {precision} out of supported range 1..=38"
            )));
        }
        if scale < 0 || i16::from(scale) > i16::from(precision) {
            return Err(SparkJniError::Unsupported(format!(
                "Decimal({precision}, {scale}) scale must satisfy 0 <= scale <= precision"
            )));
        }
        return Ok(DataType::Decimal128(precision, scale));
    }

    Err(SparkJniError::Unsupported(format!(
        "Spark data type '{trimmed}' is not supported by Craton Bolt"
    )))
}

fn strip_type_args<'a>(lower: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    if !lower.ends_with(')') {
        return None;
    }
    for prefix in prefixes {
        if let Some(rest) = lower.strip_prefix(prefix) {
            return rest.strip_suffix(')');
        }
    }
    None
}

fn build_bolt_schema(fields: &[SparkFieldJson]) -> SparkJniResult<Schema> {
    if fields.is_empty() {
        return Err(SparkJniError::Validation(
            "schema must declare at least one field".to_owned(),
        ));
    }
    let mut bolt_fields = Vec::with_capacity(fields.len());
    for field in fields {
        if field.name.is_empty() {
            return Err(SparkJniError::Validation(
                "schema field name cannot be empty".to_owned(),
            ));
        }
        let dtype = spark_type_to_bolt(&field.data_type)?;
        bolt_fields.push(Field::new(field.name.clone(), dtype, field.nullable));
    }
    Ok(Schema::new(bolt_fields))
}

fn validate_join_type(raw: &str) -> SparkJniResult<&'static str> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "INNER" => Ok("INNER"),
        "LEFT" | "LEFT OUTER" => Ok("LEFT OUTER"),
        "RIGHT" | "RIGHT OUTER" => Ok("RIGHT OUTER"),
        "FULL" | "FULL OUTER" => Ok("FULL OUTER"),
        "CROSS" => Ok("CROSS"),
        other => Err(SparkJniError::Unsupported(format!(
            "unsupported BroadcastHashJoin join_type '{other}'"
        ))),
    }
}

fn unescape_double_quoted(raw_quoted: &str) -> Cow<'_, str> {
    let inner = &raw_quoted[1..raw_quoted.len() - 1];
    if inner.contains("\"\"") {
        Cow::Owned(inner.replace("\"\"", "\""))
    } else {
        Cow::Borrowed(inner)
    }
}

/// Skip a `--` line comment or `/* ... */` block comment starting at `bytes[i]`,
/// returning the index immediately after the comment if one matched.
#[inline]
fn skip_sql_comment(bytes: &[u8], i: usize) -> Option<usize> {
    if i + 1 >= bytes.len() {
        return None;
    }
    if bytes[i] == b'-' && bytes[i + 1] == b'-' {
        let mut j = i + 2;
        while j < bytes.len() && bytes[j] != b'\n' {
            j += 1;
        }
        if j < bytes.len() {
            j += 1;
        }
        return Some(j);
    }
    if bytes[i] == b'/' && bytes[i + 1] == b'*' {
        let mut j = i + 2;
        while j + 1 < bytes.len() {
            if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                return Some(j + 2);
            }
            j += 1;
        }
        return Some(bytes.len());
    }
    None
}

/// Skip a single- or double-quoted SQL token starting at `bytes[i]`, returning
/// `(next_index, closed)`.
#[inline]
fn skip_quoted_token(bytes: &[u8], i: usize, quote: u8) -> (usize, bool) {
    let mut j = i + 1;
    while j < bytes.len() {
        if bytes[j] == quote {
            j += 1;
            if j < bytes.len() && bytes[j] == quote {
                j += 1;
            } else {
                return (j, true);
            }
        } else {
            j += 1;
        }
    }
    (j, false)
}

/// Reject SQL statement separators (`;`) and comment tokens outside quoted
/// literals/identifiers so Catalyst expression fragments cannot inject extra statements.
fn validate_sql_fragment(sql: &str, role: &str, allow_trailing_semi: bool) -> SparkJniResult<()> {
    let bytes = sql.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let (next, _) = skip_quoted_token(bytes, i, b);
            i = next;
            continue;
        }
        if skip_sql_comment(bytes, i).is_some() {
            return Err(SparkJniError::Validation(format!(
                "{role} cannot contain SQL comments"
            )));
        }
        if b == b';' {
            let rest = sql[i + 1..].trim();
            if !(allow_trailing_semi && rest.is_empty()) {
                return Err(SparkJniError::Validation(format!(
                    "{role} cannot contain ';' statement separators"
                )));
            }
        }
        i += 1;
    }
    Ok(())
}

/// Rewrite unquoted or double-quoted table identifiers outside single-quoted
/// SQL literals and comments in a single pass. Skips tokens immediately preceded
/// by `.` so qualified column names are not mistaken for table identifiers.
fn rewrite_table_tokens(sql: &str, replacements: &[(&str, &str)]) -> String {
    if replacements.is_empty() {
        return sql.to_owned();
    }
    let lookup = |ident: &str| -> Option<&str> {
        replacements
            .iter()
            .find(|(from, _)| *from == ident)
            .map(|(_, to)| *to)
    };

    let bytes = sql.as_bytes();
    let mut out = String::with_capacity(sql.len() + 32);
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        // Preserve single-quoted string literals verbatim.
        if b == b'\'' {
            let (next, _) = skip_quoted_token(bytes, i, b'\'');
            out.push_str(&sql[i..next]);
            i = next;
            continue;
        }
        // Preserve SQL comments verbatim without rewriting tokens inside them.
        if let Some(next) = skip_sql_comment(bytes, i) {
            out.push_str(&sql[i..next]);
            i = next;
            continue;
        }

        let preceded_by_dot = out.trim_end().ends_with('.');

        // Preserve double-quoted identifiers, rewriting matching table names.
        if b == b'"' {
            let (next, closed) = skip_quoted_token(bytes, i, b'"');
            let quoted = &sql[i..next];
            i = next;
            if closed && !preceded_by_dot {
                let unquoted = unescape_double_quoted(quoted);
                if let Some(rep) = lookup(unquoted.as_ref()) {
                    out.push_str(rep);
                    continue;
                }
            }
            out.push_str(quoted);
            continue;
        }

        if is_ident_char(b) {
            let start = i;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            let token = &sql[start..i];
            if !preceded_by_dot {
                if let Some(rep) = lookup(token) {
                    out.push_str(rep);
                    continue;
                }
            }
            out.push_str(token);
            continue;
        }

        let ch = sql[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn rewrite_input_table_token(sql: &str, replacement_ident: &str) -> String {
    rewrite_table_tokens(sql, &[(DEFAULT_INPUT_TABLE, replacement_ident)])
}

#[inline]
fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn lower_subplan_node(
    node: &SubplanNode,
    input_table_name: &str,
    sub_seq: &mut usize,
) -> SparkJniResult<String> {
    let input_ident = quote_ident(input_table_name)?;
    let rewrite_expr = |s: &str| -> String {
        if input_table_name == DEFAULT_INPUT_TABLE {
            s.to_owned()
        } else {
            rewrite_input_table_token(s, &input_ident)
        }
    };

    match node {
        SubplanNode::RawSql { sql } => {
            let trimmed = sql.trim();
            if trimmed.is_empty() {
                return Err(SparkJniError::Validation(
                    "RawSql subplan sql cannot be empty".to_owned(),
                ));
            }
            validate_sql_fragment(trimmed, "RawSql", true)?;
            Ok(rewrite_expr(trimmed))
        }
        SubplanNode::Scan { table, columns } => {
            let target = match table.as_deref() {
                None | Some(DEFAULT_INPUT_TABLE) => input_ident,
                Some(explicit) => quote_ident(explicit)?,
            };
            let proj = format_column_list(columns, false)?;
            Ok(format!("SELECT {proj} FROM {target}"))
        }
        SubplanNode::Filter { input, predicate } => {
            let pred = predicate.trim();
            if pred.is_empty() {
                return Err(SparkJniError::Validation(
                    "Filter predicate cannot be empty".to_owned(),
                ));
            }
            validate_sql_fragment(pred, "Filter predicate", false)?;
            let pred = rewrite_expr(pred);
            // Flatten Filter(Scan) directly so Bolt sees a single-level query.
            if let SubplanNode::Scan { table, columns } = input.as_ref() {
                let target = match table.as_deref() {
                    None | Some(DEFAULT_INPUT_TABLE) => input_ident,
                    Some(explicit) => quote_ident(explicit)?,
                };
                let proj = format_column_list(columns, false)?;
                return Ok(format!("SELECT {proj} FROM {target} WHERE {pred}"));
            }
            let child_sql = lower_subplan_node(input, input_table_name, sub_seq)?;
            let alias = next_subquery_alias(sub_seq);
            Ok(format!(
                "SELECT * FROM ({child_sql}) AS {alias} WHERE {pred}"
            ))
        }
        SubplanNode::Project { input, expressions } => {
            if expressions.is_empty() {
                return Err(SparkJniError::Validation(
                    "Project expressions cannot be empty".to_owned(),
                ));
            }
            let exprs = expressions
                .iter()
                .map(|e| e.to_sql().map(|s| rewrite_expr(&s)))
                .collect::<SparkJniResult<Vec<_>>>()?
                .join(", ");

            match input.as_ref() {
                SubplanNode::Scan { table, columns } if columns.is_empty() => {
                    let target = match table.as_deref() {
                        None | Some(DEFAULT_INPUT_TABLE) => input_ident.clone(),
                        Some(explicit) => quote_ident(explicit)?,
                    };
                    Ok(format!("SELECT {exprs} FROM {target}"))
                }
                SubplanNode::Filter {
                    input: inner,
                    predicate,
                } => {
                    if let SubplanNode::Scan { table, columns } = inner.as_ref() {
                        if columns.is_empty() {
                            let pred = predicate.trim();
                            if pred.is_empty() {
                                return Err(SparkJniError::Validation(
                                    "Filter predicate cannot be empty".to_owned(),
                                ));
                            }
                            let pred = rewrite_expr(pred);
                            let target = match table.as_deref() {
                                None | Some(DEFAULT_INPUT_TABLE) => input_ident.clone(),
                                Some(explicit) => quote_ident(explicit)?,
                            };
                            return Ok(format!("SELECT {exprs} FROM {target} WHERE {pred}"));
                        }
                    }
                    let child_sql = lower_subplan_node(input, input_table_name, sub_seq)?;
                    let alias = next_subquery_alias(sub_seq);
                    Ok(format!("SELECT {exprs} FROM ({child_sql}) AS {alias}"))
                }
                _ => {
                    let child_sql = lower_subplan_node(input, input_table_name, sub_seq)?;
                    let alias = next_subquery_alias(sub_seq);
                    Ok(format!("SELECT {exprs} FROM ({child_sql}) AS {alias}"))
                }
            }
        }
        SubplanNode::Aggregate {
            input,
            group_by,
            aggregates,
        } => {
            if group_by.is_empty() && aggregates.is_empty() {
                return Err(SparkJniError::Validation(
                    "Aggregate must specify group_by keys or aggregate expressions".to_owned(),
                ));
            }
            let mut select_items = Vec::with_capacity(group_by.len() + aggregates.len());
            let mut group_exprs = Vec::with_capacity(group_by.len());
            for g in group_by {
                let g = g.trim();
                if g.is_empty() {
                    return Err(SparkJniError::Validation(
                        "Aggregate group_by expression cannot be empty".to_owned(),
                    ));
                }
                validate_sql_fragment(g, "Aggregate group_by expression", false)?;
                let g = rewrite_expr(g);
                select_items.push(g.clone());
                group_exprs.push(g);
            }
            for agg in aggregates {
                select_items.push(rewrite_expr(&agg.to_sql()?));
            }
            let select_clause = select_items.join(", ");
            let group_clause = if group_exprs.is_empty() {
                String::new()
            } else {
                format!(" GROUP BY {}", group_exprs.join(", "))
            };

            match input.as_ref() {
                SubplanNode::Scan { table, columns } if columns.is_empty() => {
                    let target = match table.as_deref() {
                        None | Some(DEFAULT_INPUT_TABLE) => input_ident.clone(),
                        Some(explicit) => quote_ident(explicit)?,
                    };
                    Ok(format!(
                        "SELECT {select_clause} FROM {target}{group_clause}"
                    ))
                }
                SubplanNode::Filter {
                    input: inner,
                    predicate,
                } => {
                    if let SubplanNode::Scan { table, columns } = inner.as_ref() {
                        if columns.is_empty() {
                            let pred = predicate.trim();
                            if pred.is_empty() {
                                return Err(SparkJniError::Validation(
                                    "Filter predicate cannot be empty".to_owned(),
                                ));
                            }
                            let pred = rewrite_expr(pred);
                            let target = match table.as_deref() {
                                None | Some(DEFAULT_INPUT_TABLE) => input_ident.clone(),
                                Some(explicit) => quote_ident(explicit)?,
                            };
                            return Ok(format!(
                                "SELECT {select_clause} FROM {target} WHERE {pred}{group_clause}"
                            ));
                        }
                    }
                    let child_sql = lower_subplan_node(input, input_table_name, sub_seq)?;
                    let alias = next_subquery_alias(sub_seq);
                    Ok(format!(
                        "SELECT {select_clause} FROM ({child_sql}) AS {alias}{group_clause}"
                    ))
                }
                _ => {
                    let child_sql = lower_subplan_node(input, input_table_name, sub_seq)?;
                    let alias = next_subquery_alias(sub_seq);
                    Ok(format!(
                        "SELECT {select_clause} FROM ({child_sql}) AS {alias}{group_clause}"
                    ))
                }
            }
        }
        SubplanNode::Sort {
            input,
            order_by,
            limit,
        } => {
            if order_by.is_empty() {
                return Err(SparkJniError::Validation(
                    "Sort order_by keys cannot be empty".to_owned(),
                ));
            }
            let keys = order_by
                .iter()
                .map(|k| k.to_sql().map(|s| rewrite_expr(&s)))
                .collect::<SparkJniResult<Vec<_>>>()?
                .join(", ");
            let limit_clause = limit.map(|n| format!(" LIMIT {n}")).unwrap_or_default();

            match input.as_ref() {
                SubplanNode::Scan { table, columns } => {
                    let target = match table.as_deref() {
                        None | Some(DEFAULT_INPUT_TABLE) => input_ident.clone(),
                        Some(explicit) => quote_ident(explicit)?,
                    };
                    let proj = format_column_list(columns, false)?;
                    Ok(format!(
                        "SELECT {proj} FROM {target} ORDER BY {keys}{limit_clause}"
                    ))
                }
                _ => {
                    let child_sql = lower_subplan_node(input, input_table_name, sub_seq)?;
                    let alias = next_subquery_alias(sub_seq);
                    Ok(format!(
                        "SELECT * FROM ({child_sql}) AS {alias} ORDER BY {keys}{limit_clause}"
                    ))
                }
            }
        }
        SubplanNode::BroadcastHashJoin {
            left,
            right_table,
            join_type,
            condition,
            output_columns,
        } => {
            let jtype = validate_join_type(join_type)?;
            let right_trimmed = right_table.trim();
            let right_ident = quote_ident(right_trimmed)?;
            let proj = format_column_list(output_columns, true)?;

            let left_from = match left.as_ref() {
                SubplanNode::Scan { table, columns } if columns.is_empty() => {
                    match table.as_deref() {
                        None | Some(DEFAULT_INPUT_TABLE) => input_ident.clone(),
                        Some(explicit) => quote_ident(explicit)?,
                    }
                }
                _ => {
                    let left_sql = lower_subplan_node(left, input_table_name, sub_seq)?;
                    // Alias the probe subquery as `input_ident` so qualified predicates
                    // (`__input_0.k = ...`) keep resolving after task table rewriting.
                    let left_alias = if right_trimmed != input_table_name {
                        input_ident.clone()
                    } else {
                        next_subquery_alias(sub_seq)
                    };
                    format!("({left_sql}) AS {left_alias}")
                }
            };

            if jtype == "CROSS" {
                Ok(format!(
                    "SELECT {proj} FROM {left_from} CROSS JOIN {right_ident}"
                ))
            } else {
                let cond = condition.trim();
                if cond.is_empty() {
                    return Err(SparkJniError::Validation(
                        "BroadcastHashJoin condition cannot be empty for non-CROSS joins"
                            .to_owned(),
                    ));
                }
                validate_sql_fragment(cond, "BroadcastHashJoin condition", false)?;
                let cond = rewrite_expr(cond);
                Ok(format!(
                    "SELECT {proj} FROM {left_from} {jtype} JOIN {right_ident} ON {cond}"
                ))
            }
        }
    }
}

fn format_column_list(columns: &[String], allow_qualified: bool) -> SparkJniResult<String> {
    if columns.is_empty() {
        return Ok("*".to_owned());
    }
    let quoted = columns
        .iter()
        .map(|c| {
            let trimmed = c.trim();
            if trimmed == "*" {
                return Ok("*".to_owned());
            }
            if allow_qualified && !trimmed.starts_with('"') {
                if let Some((tbl, col)) = trimmed.split_once('.') {
                    let tbl = tbl.trim();
                    let col = col.trim();
                    if !col.contains('.') && !tbl.is_empty() && !col.is_empty() {
                        let qtbl = quote_ident(tbl)?;
                        return if col == "*" {
                            Ok(format!("{qtbl}.*"))
                        } else {
                            Ok(format!("{qtbl}.{}", quote_ident(col)?))
                        };
                    }
                }
            }
            quote_ident(trimmed)
        })
        .collect::<SparkJniResult<Vec<_>>>()?;
    Ok(quoted.join(", "))
}

fn next_subquery_alias(sub_seq: &mut usize) -> String {
    let idx = *sub_seq;
    *sub_seq += 1;
    format!("_sub_{idx}")
}

/// Lower Track A canonical SQL, Track B JSON [`SubplanNode`], or Scala
/// [`EmitterSubplanJson`] into Bolt ANSI SQL bound to `target_input_table` and
/// positional broadcast tables (`__build_<i>` -> `__broadcast_<broadcast_ids[i]>`).
pub fn compile_plan_to_sql(
    plan_json_or_sql: &str,
    source_input_table: &str,
    target_input_table: &str,
    broadcast_ids: &[i64],
) -> SparkJniResult<String> {
    let trimmed = plan_json_or_sql.trim();
    if trimmed.is_empty() {
        return Err(SparkJniError::Validation(
            "plan payload cannot be empty".to_owned(),
        ));
    }
    let source = source_input_table.trim();
    let source_table = if source.is_empty() {
        DEFAULT_INPUT_TABLE
    } else {
        source
    };
    quote_ident(source_table)?;
    let target_ident = quote_ident(target_input_table)?;

    let mut owned_replacements: Vec<(String, String)> = Vec::new();
    if source_table != target_input_table {
        owned_replacements.push((source_table.to_owned(), target_ident.clone()));
    }
    for (idx, &bid) in broadcast_ids.iter().enumerate() {
        if bid < 0 {
            return Err(SparkJniError::Validation(format!(
                "broadcast_id must be non-negative, got {bid}"
            )));
        }
        owned_replacements.push((
            format!("__build_{idx}"),
            quote_ident(&format!("__broadcast_{bid}"))?,
        ));
    }

    let raw_sql = if trimmed.starts_with('{') {
        match serde_json::from_str::<PlanPayload>(trimmed)? {
            PlanPayload::Subplan(node) => {
                let mut sub_seq = 0;
                lower_subplan_node(&node, target_input_table, &mut sub_seq)?
            }
            PlanPayload::Emitter(env) => {
                let sql = env.sql.trim();
                if sql.is_empty() {
                    return Err(SparkJniError::Validation(
                        "EmitterSubplanJson sql cannot be empty".to_owned(),
                    ));
                }
                if let Some(ref env_tbl) = env.input_table {
                    let env_tbl = env_tbl.trim();
                    if !env_tbl.is_empty()
                        && env_tbl != target_input_table
                        && env_tbl != source_table
                    {
                        quote_ident(env_tbl)?;
                        owned_replacements.push((env_tbl.to_owned(), target_ident));
                    }
                }
                sql.to_owned()
            }
        }
    } else {
        validate_sql_fragment(trimmed, "SQL plan", true)?;
        trimmed.to_owned()
    };

    if owned_replacements.is_empty() {
        return Ok(raw_sql);
    }
    let borrowed: Vec<(&str, &str)> = owned_replacements
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    Ok(rewrite_table_tokens(&raw_sql, &borrowed))
}

/// Lower Track A canonical SQL or Track B JSON [`SubplanNode`] into Bolt ANSI SQL
/// bound to `input_table_name`.
pub fn lower_to_sql(plan_json_or_sql: &str, input_table_name: &str) -> SparkJniResult<String> {
    compile_plan_to_sql(plan_json_or_sql, DEFAULT_INPUT_TABLE, input_table_name, &[])
}

/// Return `true` when `plan_json_or_sql` is a stateless row-wise pipeline
/// (`Scan` / `Filter` / `Project`) that can be safely split into smaller input
/// batch slices under VRAM pressure.
pub fn is_stateless_pipeline(plan_json_or_sql: &str) -> bool {
    let trimmed = plan_json_or_sql.trim();
    if trimmed.starts_with('{') {
        match serde_json::from_str::<PlanPayload>(trimmed) {
            Ok(PlanPayload::Subplan(node)) => is_stateless_node(&node),
            Ok(PlanPayload::Emitter(env)) => match env.stage_kind.as_deref() {
                Some("hash_aggregate" | "sort" | "broadcast_hash_join") => false,
                _ => is_stateless_sql(&env.sql),
            },
            Err(_) => false,
        }
    } else {
        is_stateless_sql(trimmed)
    }
}

fn is_stateless_node(node: &SubplanNode) -> bool {
    match node {
        SubplanNode::Scan { .. } => true,
        SubplanNode::Filter { input, .. } | SubplanNode::Project { input, .. } => {
            is_stateless_node(input)
        }
        SubplanNode::RawSql { sql } => is_stateless_sql(sql),
        SubplanNode::Aggregate { .. }
        | SubplanNode::Sort { .. }
        | SubplanNode::BroadcastHashJoin { .. } => false,
    }
}

fn is_stateless_sql(sql: &str) -> bool {
    // Strip quoted literals/identifiers before keyword scanning so column or string
    // values like `'group'` do not falsely classify a filter as stateful.
    let mut unquoted = String::with_capacity(sql.len());
    let bytes = sql.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let (next, _) = skip_quoted_token(bytes, i, bytes[i]);
            i = next;
            unquoted.push(' ');
        } else if let Some(next) = skip_sql_comment(bytes, i) {
            i = next;
            unquoted.push(' ');
        } else {
            let ch = sql[i..].chars().next().unwrap();
            unquoted.push(ch.to_ascii_uppercase());
            i += ch.len_utf8();
        }
    }

    let tokens: Vec<&str> = unquoted
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .collect();

    const STATEFUL_KEYWORDS: &[&str] = &[
        "GROUP",
        "ORDER",
        "JOIN",
        "DISTINCT",
        "LIMIT",
        "OFFSET",
        "UNION",
        "INTERSECT",
        "EXCEPT",
        "OVER",
        "HAVING",
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "STDDEV",
        "STDDEV_SAMP",
        "STDDEV_POP",
        "VARIANCE",
        "VAR_SAMP",
        "VAR_POP",
    ];
    !tokens.iter().any(|tok| STATEFUL_KEYWORDS.contains(tok))
}

/// Evaluate Bolt's deterministic execution tier (`Gpu`, `Hybrid`, `Host`) for a
/// Spark schema and Track A SQL / Track B JSON subplan.
pub fn check_execution_tier(
    schema_json: &str,
    plan_json_or_sql: &str,
    allow_hybrid: bool,
) -> SparkJniResult<TierCheckResult> {
    let parsed_schema: SparkSchemaJson = serde_json::from_str(schema_json)?;
    let input_schema = build_bolt_schema(&parsed_schema.fields)?;

    let mut provider = MemTableProvider::new();
    provider.register(DEFAULT_INPUT_TABLE, input_schema);
    for (bname, bfields) in &parsed_schema.broadcasts {
        if bname.is_empty() {
            return Err(SparkJniError::Validation(
                "broadcast schema table name cannot be empty".to_owned(),
            ));
        }
        let bschema = build_bolt_schema(bfields)?;
        provider.register(bname.clone(), bschema);
    }

    let sql = lower_to_sql(plan_json_or_sql, DEFAULT_INPUT_TABLE)?;
    let logical = parse_sql(&sql, &provider)?;
    let passes = default_passes();
    let optimized = run_to_fixpoint(&passes, logical)?;
    let physical = lower_physical(&optimized)?;

    let tier = physical.planned_execution_tier();
    let output_types = physical
        .output_schema()
        .fields
        .iter()
        .map(|f| bolt_type_name(&f.dtype))
        .collect();
    let (tier_name, eligible, reason) = match tier {
        ExecutionTier::Gpu => (
            "Gpu",
            true,
            "Bolt plans pure GPU execution for this subplan".to_owned(),
        ),
        ExecutionTier::Hybrid => (
            "Hybrid",
            allow_hybrid,
            if allow_hybrid {
                "Bolt plans Hybrid GPU/Host execution and allowHybrid=true".to_owned()
            } else {
                "Bolt plans Hybrid GPU/Host execution but allowHybrid=false".to_owned()
            },
        ),
        ExecutionTier::Host => (
            "Host",
            false,
            "Bolt plans Host-only execution; Spark CPU JIT avoids Arrow FFI overhead".to_owned(),
        ),
    };

    Ok(TierCheckResult {
        tier: tier_name.to_owned(),
        eligible,
        sql,
        reason,
        output_types,
    })
}
