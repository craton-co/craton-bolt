// SPDX-License-Identifier: Apache-2.0

//! Integration tests for zero-copy Arrow C Data Interface import/export across
//! Spark-supported data types, dictionary encoding, null bitmaps, and empty batches.

use std::mem::MaybeUninit;
use std::sync::Arc;

use arrow::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::types::Int32Type;
use arrow_array::{
    Array, ArrayRef, Date32Array, Decimal128Array, DictionaryArray, Float64Array, Int32Array,
    Int64Array, RecordBatch, StructArray,
};
use arrow_schema::{DataType, Field, Schema};
use craton_spark_jni::arrow_ffi::{
    coalesce_batches, estimate_batch_bytes, export_record_batch_to_raw,
    import_record_batch_from_raw,
};
use craton_spark_jni::error::SparkJniError;

unsafe fn roundtrip_via_raw_ffi(batch: &RecordBatch) -> RecordBatch {
    let struct_array = StructArray::from(batch.clone());
    let (mut in_array, mut in_schema) =
        to_ffi(&struct_array.into_data()).expect("export to C Data Interface");

    let in_array_ptr = (&mut in_array as *mut FFI_ArrowArray) as usize as i64;
    let in_schema_ptr = (&mut in_schema as *mut FFI_ArrowSchema) as usize as i64;

    let imported = unsafe { import_record_batch_from_raw(in_array_ptr, in_schema_ptr) }
        .expect("import_record_batch_from_raw succeeds");

    // Producer structs must now be marked released so dropping `in_array`/`in_schema`
    // does not double-free buffers owned by `imported`.
    assert!(in_array.is_released());

    let mut out_array = MaybeUninit::<FFI_ArrowArray>::uninit();
    let mut out_schema = MaybeUninit::<FFI_ArrowSchema>::uninit();
    let out_array_ptr = out_array.as_mut_ptr() as usize as i64;
    let out_schema_ptr = out_schema.as_mut_ptr() as usize as i64;

    unsafe { export_record_batch_to_raw(&imported, out_array_ptr, out_schema_ptr) }
        .expect("export_record_batch_to_raw succeeds");

    let out_array_val = unsafe { out_array.assume_init() };
    let out_schema_val = unsafe { out_schema.assume_init() };
    assert!(!out_array_val.is_released());

    let mut boxed_arr = out_array_val;
    let mut boxed_sch = out_schema_val;
    let roundtripped = unsafe {
        import_record_batch_from_raw(
            (&mut boxed_arr as *mut FFI_ArrowArray) as usize as i64,
            (&mut boxed_sch as *mut FFI_ArrowSchema) as usize as i64,
        )
    }
    .expect("re-import succeeds");

    drop(in_array);
    drop(in_schema);
    drop(boxed_arr);
    drop(boxed_sch);
    roundtripped
}

#[test]
fn roundtrip_all_supported_types_with_nulls_and_dictionary() {
    let dict = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(0), None, Some(1), Some(0)]),
        Arc::new(arrow_array::StringArray::from(vec!["alpha", "beta"])) as ArrayRef,
    )
    .expect("valid dictionary array");

    let dec = Decimal128Array::from(vec![Some(123_450), None, Some(-99_999), Some(0)])
        .with_precision_and_scale(10, 2)
        .expect("valid decimal128");

    let schema = Arc::new(Schema::new(vec![
        Field::new("i32", DataType::Int32, true),
        Field::new("i64", DataType::Int64, true),
        Field::new("f64", DataType::Float64, true),
        Field::new("dec", DataType::Decimal128(10, 2), true),
        Field::new("dt", DataType::Date32, true),
        Field::new(
            "dict_str",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
    ]));

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![Some(1), None, Some(3), Some(-4)])),
            Arc::new(Int64Array::from(vec![
                Some(100),
                Some(200),
                None,
                Some(400),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1.5),
                Some(-0.0),
                Some(2.25),
                None,
            ])),
            Arc::new(dec),
            Arc::new(Date32Array::from(vec![
                Some(19_000),
                Some(19_001),
                None,
                Some(0),
            ])),
            Arc::new(dict),
        ],
    )
    .expect("valid batch");

    assert!(estimate_batch_bytes(&batch) > 0);

    let out = unsafe { roundtrip_via_raw_ffi(&batch) };
    assert_eq!(out.num_rows(), 4);
    assert_eq!(out.num_columns(), 6);
    assert_eq!(out.schema(), batch.schema());
    for col_idx in 0..batch.num_columns() {
        assert_eq!(out.column(col_idx).as_ref(), batch.column(col_idx).as_ref());
    }
}

#[test]
fn roundtrip_empty_batch_and_coalesce() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Float64, true),
    ]));
    let empty = RecordBatch::new_empty(Arc::clone(&schema));
    let out = unsafe { roundtrip_via_raw_ffi(&empty) };
    assert_eq!(out.num_rows(), 0);
    assert_eq!(out.schema(), schema);

    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Float64Array::from(vec![Some(1.0), None])),
        ],
    )
    .unwrap();
    let b2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![3])),
            Arc::new(Float64Array::from(vec![Some(3.5)])),
        ],
    )
    .unwrap();
    let merged = coalesce_batches(&[b1, b2]).expect("coalesce succeeds");
    assert_eq!(merged.num_rows(), 3);
}

#[test]
fn import_export_rejects_null_unaligned_and_released_pointers() {
    unsafe {
        assert!(matches!(
            import_record_batch_from_raw(0, 16),
            Err(SparkJniError::Validation(_))
        ));
        assert!(matches!(
            import_record_batch_from_raw(16, 0),
            Err(SparkJniError::Validation(_))
        ));
        assert!(matches!(
            import_record_batch_from_raw(1, 16),
            Err(SparkJniError::Validation(_))
        ));

        let mut empty_arr = FFI_ArrowArray::empty();
        let mut empty_sch = FFI_ArrowSchema::empty();
        let res = import_record_batch_from_raw(
            (&mut empty_arr as *mut FFI_ArrowArray) as usize as i64,
            (&mut empty_sch as *mut FFI_ArrowSchema) as usize as i64,
        );
        assert!(matches!(res, Err(SparkJniError::Validation(_))));

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
        let batch = RecordBatch::new_empty(schema);
        assert!(matches!(
            export_record_batch_to_raw(&batch, 0, 16),
            Err(SparkJniError::Validation(_))
        ));
        assert!(matches!(
            export_record_batch_to_raw(&batch, 16, 16),
            Err(SparkJniError::Validation(_))
        ));
    }
}

#[test]
fn roundtrip_preserves_schema_metadata_and_handles_coalesce_edge_cases() {
    let mut metadata = std::collections::HashMap::new();
    metadata.insert("spark.sql.test".to_owned(), "true".to_owned());
    let schema = Arc::new(Schema::new_with_metadata(
        vec![Field::new("a", DataType::Int32, false)],
        metadata,
    ));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![7, 8]))],
    )
    .unwrap();

    let mut out_array = MaybeUninit::<FFI_ArrowArray>::uninit();
    let mut out_schema = MaybeUninit::<FFI_ArrowSchema>::uninit();
    unsafe {
        export_record_batch_to_raw(
            &batch,
            out_array.as_mut_ptr() as usize as i64,
            out_schema.as_mut_ptr() as usize as i64,
        )
        .expect("export with metadata succeeds");
        let out_array_val = out_array.assume_init();
        let out_schema_val = out_schema.assume_init();
        let exported_schema = Schema::try_from(&out_schema_val).expect("valid exported schema");
        assert_eq!(
            exported_schema.metadata().get("spark.sql.test"),
            Some(&"true".to_owned())
        );
        drop(out_array_val);
        drop(out_schema_val);
    }

    let single = coalesce_batches(std::slice::from_ref(&batch)).expect("single coalesce succeeds");
    assert_eq!(single.num_rows(), 2);

    assert!(matches!(
        coalesce_batches(&[]),
        Err(SparkJniError::Validation(_))
    ));

    // Reject non-Struct Arrow FFI import.
    let arr = Int32Array::from(vec![1, 2, 3]);
    let (mut ffi_arr, mut ffi_sch) = to_ffi(&arr.into_data()).unwrap();
    let res = unsafe {
        import_record_batch_from_raw(
            (&mut ffi_arr as *mut FFI_ArrowArray) as usize as i64,
            (&mut ffi_sch as *mut FFI_ArrowSchema) as usize as i64,
        )
    };
    assert!(matches!(res, Err(SparkJniError::Validation(_))));
}
