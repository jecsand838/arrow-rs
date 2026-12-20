// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Write an Avro file through a custom async sink backed by Apache OpenDAL.
//!
//! Run with `cargo run -p arrow-avro --example async_opendal --features async`.

use arrow_array::record_batch;
use arrow_avro::errors::AvroError;
use arrow_avro::reader::ReaderBuilder;
use arrow_avro::writer::{AsyncAvroWriter, AsyncFileWriter};
use bytes::Bytes;
use opendal::{Operator, Writer, services::Memory};

struct OpenDalWriter(Writer);

impl AsyncFileWriter for OpenDalWriter {
    async fn write(&mut self, bytes: Bytes) -> Result<(), AvroError> {
        self.0.write(bytes).await.map_err(to_avro_err)
    }

    async fn complete(&mut self) -> Result<(), AvroError> {
        self.0.close().await.map_err(to_avro_err)?;
        Ok(())
    }
}

fn to_avro_err(error: opendal::Error) -> AvroError {
    AvroError::External(Box::new(error))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let operator = Operator::new(Memory::default())?;
    let path = "example.avro";
    let batch = record_batch!(("id", Int64, [Some(1), None, Some(3)]))?;

    let sink = OpenDalWriter(operator.writer(path).await?);
    let mut writer = AsyncAvroWriter::new(sink, batch.schema_ref().as_ref().clone()).await?;
    writer.write(&batch).await?;
    writer.finish().await?;

    let bytes = operator.read(path).await?.to_bytes();
    let reader = ReaderBuilder::new().build(bytes.as_ref())?;
    assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, [batch]);
    println!("Wrote {} bytes to {path}", bytes.len());
    Ok(())
}
