// SPDX-License-Identifier: Apache-2.0

//! Integration tests for Track A SQL + Track B JSON Subplan lowering,
//! Spark-to-Bolt type mapping, and deterministic `planned_execution_tier()` gating.

use craton_bolt::plan::{parse_sql, DataType, Field, MemTableProvider, Schema, TimeUnit};
use craton_spark_jni::error::SparkJniError;
use craton_spark_jni::plan_bridge::{
    check_execution_tier, compile_plan_to_sql, is_stateless_pipeline, lower_to_sql,
    spark_type_to_bolt,
};

const SAMPLE_SCHEMA_JSON: &str = r#"{
  "fields": [
    {"name": "id", "data_type": "Int64", "nullable": false},
    {"name": "k", "data_type": "Int32", "nullable": false},
    {"name": "v", "data_type": "Float64", "nullable": true},
    {"name": "tag", "data_type": "String", "nullable": true}
  ],
  "broadcasts": {
    "__broadcast_7": [
      {"name": "k", "data_type": "Int32", "nullable": false},
      {"name": "weight", "data_type": "Float64", "nullable": false}
    ]
  }
}"#;

#[test]
fn spark_type_mapping_covers_supported_and_rejects_unsupported() {
    assert_eq!(spark_type_to_bolt("Boolean").unwrap(), DataType::Bool);
    assert_eq!(spark_type_to_bolt("IntegerType").unwrap(), DataType::Int32);
    assert_eq!(spark_type_to_bolt("Int32").unwrap(), DataType::Int32);
    assert_eq!(spark_type_to_bolt("LongType").unwrap(), DataType::Int64);
    assert_eq!(spark_type_to_bolt("Int64").unwrap(), DataType::Int64);
    assert_eq!(spark_type_to_bolt("FloatType").unwrap(), DataType::Float32);
    assert_eq!(spark_type_to_bolt("DoubleType").unwrap(), DataType::Float64);
    assert_eq!(spark_type_to_bolt("Utf8").unwrap(), DataType::Utf8);
    assert_eq!(spark_type_to_bolt("Date32").unwrap(), DataType::Date32);
    assert_eq!(
        spark_type_to_bolt("Timestamp").unwrap(),
        DataType::Timestamp(TimeUnit::Microsecond, None)
    );
    assert_eq!(
        spark_type_to_bolt("Timestamp(Microsecond, UTC)").unwrap(),
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC"))
    );
    assert_eq!(
        spark_type_to_bolt("Decimal(12, 3)").unwrap(),
        DataType::Decimal128(12, 3)
    );

    assert!(matches!(
        spark_type_to_bolt("MapType(String, Int32)"),
        Err(SparkJniError::Unsupported(_))
    ));
    assert!(matches!(
        spark_type_to_bolt("Decimal(40, 2)"),
        Err(SparkJniError::Unsupported(_))
    ));
}

#[test]
fn track_a_sql_tier_decisions_and_token_rewriting() {
    let proj = check_execution_tier(
        SAMPLE_SCHEMA_JSON,
        "SELECT id, v * 1.21 AS taxed FROM __input_0 WHERE k > 10",
        false,
    )
    .expect("projection tier check succeeds");
    assert_eq!(proj.tier, "Gpu");
    assert!(proj.eligible);

    let agg_sql = "SELECT k, SUM(v) AS total FROM __input_0 WHERE id > 0 GROUP BY k";
    let agg_hybrid_on = check_execution_tier(SAMPLE_SCHEMA_JSON, agg_sql, true)
        .expect("aggregate tier check succeeds");
    assert_eq!(agg_hybrid_on.tier, "Hybrid");
    assert!(agg_hybrid_on.eligible);

    let agg_hybrid_off = check_execution_tier(SAMPLE_SCHEMA_JSON, agg_sql, false)
        .expect("aggregate tier check with allow_hybrid=false succeeds");
    assert_eq!(agg_hybrid_off.tier, "Hybrid");
    assert!(!agg_hybrid_off.eligible);

    // Ensure token rewriting replaces table identifiers without corrupting string literals.
    let rewritten = lower_to_sql(
        "SELECT id FROM __input_0 WHERE tag = '__input_0'",
        "__input_42",
    )
    .expect("sql rewrite succeeds");
    assert_eq!(
        rewritten,
        "SELECT id FROM \"__input_42\" WHERE tag = '__input_0'"
    );
}

#[test]
fn track_b_subplan_ir_lowering_and_tier_decisions() {
    let stateless_plan = r#"{
      "kind": "Project",
      "input": {
        "kind": "Filter",
        "input": {"kind": "Scan"},
        "predicate": "k >= 5"
      },
      "expressions": [
        {"expr": "id", "alias": "id"},
        {"expr": "v * 2.0", "alias": "v2"}
      ]
    }"#;
    assert!(is_stateless_pipeline(stateless_plan));

    let gpu_res = check_execution_tier(SAMPLE_SCHEMA_JSON, stateless_plan, false)
        .expect("Track B filter+project tier check succeeds");
    assert_eq!(gpu_res.tier, "Gpu");
    assert!(gpu_res.eligible);

    let lowered_task =
        lower_to_sql(stateless_plan, "__input_99").expect("Track B lowering succeeds");
    assert!(lowered_task.contains("\"_input_99\"") || lowered_task.contains("\"__input_99\""));
    assert!(lowered_task.contains("WHERE k >= 5"));

    let agg_plan = r#"{
      "kind": "Aggregate",
      "input": {
        "kind": "Filter",
        "input": {"kind": "Scan"},
        "predicate": "k > 0"
      },
      "group_by": ["k"],
      "aggregates": [{"expr": "SUM(v)", "alias": "sum_v"}]
    }"#;
    assert!(!is_stateless_pipeline(agg_plan));
    let agg_res = check_execution_tier(SAMPLE_SCHEMA_JSON, agg_plan, true)
        .expect("Track B aggregate tier check succeeds");
    assert_eq!(agg_res.tier, "Hybrid");
    assert!(agg_res.eligible);

    let sort_plan = r#"{
      "kind": "Sort",
      "input": {"kind": "Scan", "columns": ["id", "k"]},
      "order_by": [{"expr": "k", "ascending": false, "nulls_first": false}],
      "limit": 100
    }"#;
    assert!(!is_stateless_pipeline(sort_plan));
    let sort_res = check_execution_tier(SAMPLE_SCHEMA_JSON, sort_plan, true)
        .expect("Track B sort tier check succeeds");
    assert_eq!(sort_res.tier, "Hybrid");
    assert!(sort_res.eligible);

    let join_plan = r#"{
      "kind": "BroadcastHashJoin",
      "left": {"kind": "Scan"},
      "right_table": "__broadcast_7",
      "join_type": "INNER",
      "condition": "__input_0.k = __broadcast_7.k",
      "output_columns": ["id", "weight"]
    }"#;
    assert!(!is_stateless_pipeline(join_plan));
    let join_res = check_execution_tier(SAMPLE_SCHEMA_JSON, join_plan, true)
        .expect("Track B broadcast join tier check succeeds");
    assert_eq!(join_res.tier, "Hybrid");
    assert!(join_res.eligible);
}

#[test]
fn emitter_subplan_json_broadcast_aliasing_and_qualified_subquery_join() {
    // 1. Scala BoltPlanEmitter pipeline envelope + custom input_table_name rewriting.
    let emitter_pipeline = r#"{
      "version": 1,
      "input_table": "probe_custom",
      "sql": "SELECT \"id\", \"v\" * 2.0 AS \"v2\" FROM \"probe_custom\" WHERE \"k\" >= 5",
      "broadcast_tables": [],
      "stage_kind": "pipeline"
    }"#;
    assert!(is_stateless_pipeline(emitter_pipeline));
    let tier = check_execution_tier(SAMPLE_SCHEMA_JSON, emitter_pipeline, false)
        .expect("EmitterSubplanJson pipeline tier check succeeds");
    assert_eq!(tier.tier, "Gpu");
    assert!(tier.eligible);

    let compiled_pipeline =
        compile_plan_to_sql(emitter_pipeline, "probe_custom", "__input_0_7", &[])
            .expect("custom input_table_name compile succeeds");
    assert!(compiled_pipeline.contains("\"__input_0_7\""));
    assert!(!compiled_pipeline.contains("\"probe_custom\""));

    // 2. Scala BoltPlanEmitter BroadcastHashJoin with positional __build_0 alias.
    let build_schema_json = r#"{
      "fields": [
        {"name": "id", "data_type": "Int64", "nullable": false},
        {"name": "k", "data_type": "Int32", "nullable": false},
        {"name": "v", "data_type": "Timestamp(Microsecond, UTC)", "nullable": true}
      ],
      "broadcasts": {
        "__build_0": [
          {"name": "k", "data_type": "Int32", "nullable": false},
          {"name": "weight", "data_type": "Float64", "nullable": false}
        ]
      }
    }"#;
    let emitter_join = r#"{
      "version": 1,
      "input_table": "__input_0",
      "sql": "SELECT \"__input_0\".\"id\" AS \"id\", \"__build_0\".\"weight\" AS \"weight\" FROM \"__input_0\" INNER JOIN \"__build_0\" ON \"__input_0\".\"k\" = \"__build_0\".\"k\"",
      "broadcast_tables": ["__build_0"],
      "stage_kind": "broadcast_hash_join"
    }"#;
    assert!(!is_stateless_pipeline(emitter_join));
    let join_tier = check_execution_tier(build_schema_json, emitter_join, true)
        .expect("EmitterSubplanJson broadcast join tier check succeeds");
    assert_eq!(join_tier.tier, "Hybrid");
    assert!(join_tier.eligible);

    let compiled_join = compile_plan_to_sql(emitter_join, "__input_0", "__input_0_8", &[42])
        .expect("__build_0 -> __broadcast_42 compile succeeds");
    assert!(compiled_join.contains("\"__input_0_8\""));
    assert!(compiled_join.contains("\"__broadcast_42\""));
    assert!(!compiled_join.contains("__build_0"));

    // 3. W1-B-002: composite left subquery in Track B BroadcastHashJoin preserves
    //    probe table qualifiers in ON condition and qualified output_columns.
    let nested_join = r#"{
      "kind": "BroadcastHashJoin",
      "left": {
        "kind": "Filter",
        "input": {"kind": "Scan"},
        "predicate": "k > 0"
      },
      "right_table": "__build_0",
      "join_type": "INNER",
      "condition": "__input_0.k = __build_0.k",
      "output_columns": ["__input_0.id", "__build_0.weight"]
    }"#;
    let nested_sql = compile_plan_to_sql(nested_join, "__input_0", "__input_0_9", &[7])
        .expect("nested subquery BroadcastHashJoin lowers cleanly");
    assert!(nested_sql.contains("AS \"__input_0_9\""));
    assert!(nested_sql.contains("\"__input_0_9\".\"id\""));
    assert!(nested_sql.contains("\"__broadcast_7\".\"weight\""));

    let mut provider = MemTableProvider::new();
    provider.register(
        "__input_0_9",
        Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("k", DataType::Int32, false),
        ]),
    );
    provider.register(
        "__broadcast_7",
        Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("weight", DataType::Float64, false),
        ]),
    );
    parse_sql(&nested_sql, &provider)
        .expect("lowered subquery BroadcastHashJoin parses cleanly in Bolt");

    // Verify default `__input_0` composite join also parses via `check_execution_tier`.
    let default_nested_join = r#"{
      "kind": "BroadcastHashJoin",
      "left": {
        "kind": "Filter",
        "input": {"kind": "Scan"},
        "predicate": "k > 0"
      },
      "right_table": "__broadcast_7",
      "join_type": "INNER",
      "condition": "__input_0.k = __broadcast_7.k",
      "output_columns": ["__input_0.id", "__broadcast_7.weight"]
    }"#;
    let default_nested_tier = check_execution_tier(SAMPLE_SCHEMA_JSON, default_nested_join, true)
        .expect("composite BroadcastHashJoin with __input_0 qualifiers checks cleanly");
    assert_eq!(default_nested_tier.tier, "Hybrid");
    assert!(default_nested_tier.sql.contains("AS \"__input_0\""));
}

#[test]
fn tier_check_reports_output_types_in_spark_spelling() {
    let result = check_execution_tier(
        SAMPLE_SCHEMA_JSON,
        r#"SELECT "k", "v" * 2.0 AS d, "id" FROM "__input_0" WHERE "k" > 1"#,
        true,
    )
    .expect("tier check succeeds");
    assert_eq!(result.output_types, vec!["Int32", "Float64", "Int64"]);
    // Every name must round-trip through the Spark -> Bolt type parser.
    for name in &result.output_types {
        spark_type_to_bolt(name).expect("output type name parses back");
    }
}

#[test]
fn plan_bridge_covers_types_comments_injection_and_join_variants() {
    use craton_spark_jni::plan_bridge::{bolt_type_name, quote_ident};

    // Parameterized Timestamp & Decimal variants + error cases.
    assert_eq!(
        spark_type_to_bolt("Timestamp(Second, America/New_York)").unwrap(),
        DataType::Timestamp(TimeUnit::Second, Some("America/New_York"))
    );
    assert_eq!(
        spark_type_to_bolt("Timestamp(Millisecond, None)").unwrap(),
        DataType::Timestamp(TimeUnit::Millisecond, None)
    );
    assert_eq!(
        spark_type_to_bolt("Timestamp(Nanosecond)").unwrap(),
        DataType::Timestamp(TimeUnit::Nanosecond, None)
    );
    assert_eq!(
        spark_type_to_bolt("timestamp_ltz").unwrap(),
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC"))
    );
    assert!(spark_type_to_bolt("").is_err());
    assert!(spark_type_to_bolt("Timestamp(Bogus)").is_err());
    assert!(spark_type_to_bolt("Timestamp(s, UTC, extra)").is_err());
    assert!(spark_type_to_bolt("Decimal(10)").is_err());
    assert!(spark_type_to_bolt("Decimal(0, 0)").is_err());
    assert!(spark_type_to_bolt("Decimal(5, 6)").is_err());

    assert_eq!(bolt_type_name(&DataType::Bool), "Bool");
    assert_eq!(bolt_type_name(&DataType::Date32), "Date32");
    assert_eq!(
        bolt_type_name(&DataType::Decimal128(10, 2)),
        "Decimal128(10, 2)"
    );
    assert_eq!(
        bolt_type_name(&DataType::Timestamp(TimeUnit::Microsecond, Some("UTC"))),
        "Timestamp(Microsecond, UTC)"
    );

    // quote_ident escaping & validation.
    assert_eq!(quote_ident("a\"b").unwrap(), "\"a\"\"b\"");
    assert!(quote_ident("").is_err());
    assert!(quote_ident("bad\0name").is_err());

    // Comments and quoted keywords in is_stateless_pipeline.
    assert!(is_stateless_pipeline(
        "SELECT 'group' AS g FROM __input_0 -- COUNT(*)"
    ));
    assert!(is_stateless_pipeline(
        "SELECT id /* SUM(v) */ FROM __input_0"
    ));
    assert!(!is_stateless_pipeline("SELECT COUNT(*) FROM __input_0"));

    // Reject SQL comments and mid-statement semicolons in expression fragments.
    let bad_filter =
        r#"{"kind":"Filter","input":{"kind":"Scan"},"predicate":"k > 1; DROP TABLE t"}"#;
    assert!(matches!(
        lower_to_sql(bad_filter, "__input_1"),
        Err(SparkJniError::Validation(_))
    ));
    let bad_comment = r#"{"kind":"Filter","input":{"kind":"Scan"},"predicate":"k > 1 -- bypass"}"#;
    assert!(matches!(
        lower_to_sql(bad_comment, "__input_1"),
        Err(SparkJniError::Validation(_))
    ));
    assert!(matches!(
        lower_to_sql("SELECT id FROM __input_0; SELECT 1", "__input_1"),
        Err(SparkJniError::Validation(_))
    ));

    // CROSS / LEFT / RIGHT / FULL BroadcastHashJoin lowering + RawSql.
    let cross_join = r#"{
      "kind": "BroadcastHashJoin",
      "left": {"kind": "Scan"},
      "right_table": "__build_0",
      "join_type": "CROSS",
      "condition": "",
      "output_columns": ["*"]
    }"#;
    let cross_sql = compile_plan_to_sql(cross_join, "__input_0", "__input_5", &[9]).unwrap();
    assert!(cross_sql.contains("CROSS JOIN \"__broadcast_9\""));

    let raw_sql =
        r#"{"kind":"RawSql","sql":"SELECT k FROM __input_0 WHERE tag = '--not-a-comment'"}"#;
    let lowered_raw = lower_to_sql(raw_sql, "__input_3").unwrap();
    assert!(
        lowered_raw.contains("\"--not-a-comment\"") || lowered_raw.contains("'--not-a-comment'")
    );

    // Additional SubplanNode nesting, validation errors, and EmitterSubplanJson branches.
    let nested_sort = r#"{
      "kind": "Sort",
      "input": {"kind": "Filter", "input": {"kind": "Scan"}, "predicate": "k > 0"},
      "order_by": [{"expr": "k", "ascending": true, "nulls_first": true}]
    }"#;
    assert!(lower_to_sql(nested_sort, "__input_2")
        .unwrap()
        .contains("NULLS FIRST"));

    let nested_proj = r#"{
      "kind": "Project",
      "input": {"kind": "Filter", "input": {"kind": "Scan", "columns": ["k", "v"]}, "predicate": "k > 0"},
      "expressions": ["k", {"expr": "v", "alias": "val"}]
    }"#;
    assert!(lower_to_sql(nested_proj, "__input_2")
        .unwrap()
        .contains("AS \"val\""));

    let nested_agg = r#"{
      "kind": "Aggregate",
      "input": {"kind": "Project", "input": {"kind": "Scan"}, "expressions": ["k", "v"]},
      "group_by": ["k"],
      "aggregates": [{"expr": "SUM(v)", "alias": "s"}]
    }"#;
    assert!(lower_to_sql(nested_agg, "__input_2")
        .unwrap()
        .contains("GROUP BY k"));

    for bad_plan in [
        r#"{"kind":"RawSql","sql":"  "}"#,
        r#"{"kind":"Filter","input":{"kind":"Scan"},"predicate":"  "}"#,
        r#"{"kind":"Project","input":{"kind":"Scan"},"expressions":[]}"#,
        r#"{"kind":"Project","input":{"kind":"Scan"},"expressions":[""]}"#,
        r#"{"kind":"Project","input":{"kind":"Scan"},"expressions":[{"expr":"  "}]}"#,
        r#"{"kind":"Aggregate","input":{"kind":"Scan"},"group_by":[],"aggregates":[]}"#,
        r#"{"kind":"Aggregate","input":{"kind":"Scan"},"group_by":[" "],"aggregates":["COUNT(*)"]}"#,
        r#"{"kind":"Sort","input":{"kind":"Scan"},"order_by":[]}"#,
        r#"{"kind":"Sort","input":{"kind":"Scan"},"order_by":[{"expr":" "}]}"#,
        r#"{"kind":"BroadcastHashJoin","left":{"kind":"Scan"},"right_table":"__build_0","join_type":"BOGUS","condition":"k=k"}"#,
        r#"{"kind":"BroadcastHashJoin","left":{"kind":"Scan"},"right_table":"__build_0","join_type":"LEFT","condition":"  "}"#,
        r#"{"version":1,"sql":"  "}"#,
    ] {
        assert!(
            lower_to_sql(bad_plan, "__input_1").is_err(),
            "expected error for {bad_plan}"
        );
    }

    assert!(check_execution_tier(r#"{"fields":[]}"#, "SELECT 1", false).is_err());
    assert!(check_execution_tier(
        r#"{"fields":[{"name":"","data_type":"Int32"}]}"#,
        "SELECT 1",
        false
    )
    .is_err());
    assert!(check_execution_tier(
        r#"{"fields":[{"name":"x","data_type":"Int32"}],"broadcasts":{"":[{"name":"y","data_type":"Int32"}]}}"#,
        "SELECT 1",
        false
    ).is_err());
}
