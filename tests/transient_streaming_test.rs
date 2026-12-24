// SPDX-License-Identifier: AGPL-3.0-only
//! Integration tests for transient streaming execution, projected H2D uploads,
//! pinned async H2D transfers, and parallel H2D preparation outside `Database::with_engine`.

use std::sync::Arc;

use arrow_array::{Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow_schema::{DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema};
use craton_bolt::exec::gpu_table::GpuTable;
use craton_bolt::Engine;

#[test]
fn projected_upload_uploads_only_requested_columns() {
    let _engine = Engine::new().expect("Engine::new");
    let schema = Arc::new(ArrowSchema::new(vec![
        ArrowField::new("a", ArrowDataType::Int32, false),
        ArrowField::new("b", ArrowDataType::Int64, false),
        ArrowField::new("c", ArrowDataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Int64Array::from(vec![10, 20, 30])),
            Arc::new(Float64Array::from(vec![1.5, 2.5, 3.5])),
        ],
    )
    .unwrap();

    let gt = GpuTable::from_record_batch_projected(&batch, &["c", "a", "__idx_ignored"])
        .expect("projected upload");
    assert_eq!(gt.n_rows, 3);
    assert_eq!(gt.columns.len(), 2);
    assert_eq!(gt.columns[0].name, "a");
    assert_eq!(gt.columns[1].name, "c");
    assert!(gt.column("b").is_none());

    // Empty projection (e.g., COUNT(*)) still preserves n_rows.
    let empty_gt = GpuTable::from_record_batch_projected(&batch, &[]).expect("empty proj");
    assert_eq!(empty_gt.n_rows, 3);
    assert!(empty_gt.columns.is_empty());
}
