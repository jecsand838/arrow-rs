// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Write an Avro file to object storage with a Tokio-compatible sink.
//!
//! Run with `cargo run -p arrow-avro --example async_object_store --features async`.

use arrow_array::record_batch;
use arrow_avro::reader::AsyncAvroFileReader;
use arrow_avro::writer::AsyncAvroWriter;
use futures::TryStreamExt;
use object_store::buffered::{BufReader, BufWriter};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let path = Path::from("example.avro");
    let batch = record_batch!(("id", Int64, [1, 2, 3]))?;

    // A small buffer forces a multipart upload even for this tiny file.
    let sink = BufWriter::with_capacity(Arc::clone(&store), path.clone(), 64);
    let mut writer = AsyncAvroWriter::new(sink, batch.schema_ref().as_ref().clone()).await?;
    writer.write(&batch).await?;
    writer.finish().await?;

    let meta = store.head(&path).await?;
    let source = BufReader::new(store, &meta);
    let reader = AsyncAvroFileReader::builder(source, meta.size, 1024)
        .try_build()
        .await?;
    assert_eq!(reader.try_collect::<Vec<_>>().await?, [batch]);
    println!("Wrote {} bytes to {path}", meta.size);
    Ok(())
}
