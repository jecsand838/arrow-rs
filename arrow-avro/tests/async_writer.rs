// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(feature = "async")]

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StructArray, create_array, record_batch};
use arrow_avro::compression::CompressionCodec;
use arrow_avro::errors::AvroError;
use arrow_avro::reader::{AsyncAvroFileReader, ReaderBuilder, read_header_info};
use arrow_avro::schema::{
    AvroSchema, FingerprintStrategy, SCHEMA_METADATA_KEY, SINGLE_OBJECT_MAGIC, SchemaStore,
};
use arrow_avro::writer::format::{AvroBinaryFormat, AvroOcfFormat, AvroSoeFormat};
use arrow_avro::writer::{AsyncAvroStreamWriter, AsyncAvroWriter, AsyncFileWriter, WriterBuilder};
use bytes::Bytes;
use futures::{FutureExt, TryStreamExt};
use object_store::buffered::{BufReader, BufWriter};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};
use std::future::ready;
use std::io::Cursor;
use std::sync::Arc;
use tokio::io::AsyncReadExt;

#[tokio::test]
async fn ocf_round_trip_with_sync_and_async_readers() -> Result<(), AvroError> {
    let batch = record_batch!(
        ("id", Int64, [1, -2, 300]),
        ("name", Utf8, [Some("alice"), None, Some("bob")])
    )?;
    let expected = [batch.slice(0, 2), batch.slice(2, 1)];
    for codec in [
        None::<CompressionCodec>,
        #[cfg(feature = "deflate")]
        Some(CompressionCodec::Deflate),
        #[cfg(feature = "snappy")]
        Some(CompressionCodec::Snappy),
        #[cfg(all(feature = "zstd", not(miri)))]
        Some(CompressionCodec::ZStandard),
        #[cfg(all(feature = "bzip2", not(miri)))]
        Some(CompressionCodec::Bzip2),
        #[cfg(all(feature = "xz", not(miri)))]
        Some(CompressionCodec::Xz),
    ] {
        let builder = WriterBuilder::new(batch.schema().as_ref().clone()).with_compression(codec);
        let mut writer = builder
            .clone()
            .build_async::<_, AvroOcfFormat>(Vec::new())
            .await?;
        let marker = *writer.sync_marker().unwrap();
        writer.write_batches(&[&expected[0], &expected[1]]).await?;
        writer.finish().await?;
        let bytes = writer.into_inner();

        // Each file has a random sync marker. Compare the rest of each block byte for byte.
        let header = read_header_info(bytes.as_slice())?;
        assert_eq!(header.sync(), marker);
        let header_len = header.header_len() as usize;
        let mut blocks = &bytes[header_len..];
        for batch in &expected {
            let mut sync = builder.clone().build::<_, AvroOcfFormat>(Vec::new())?;
            sync.write(batch)?;
            let marker = *sync.sync_marker().unwrap();
            let data = sync.into_inner();
            let block = data[header_len..].strip_suffix(&marker).unwrap();
            blocks = blocks.strip_prefix(block).unwrap();
            blocks = blocks.strip_prefix(&header.sync()).unwrap();
        }
        assert!(blocks.is_empty());

        let reader = ReaderBuilder::new()
            .with_batch_size(2)
            .build(bytes.as_slice())?;
        assert_eq!(reader.avro_header().compression()?, codec);
        assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, expected);

        let size = bytes.len() as u64;
        let reader = AsyncAvroFileReader::builder(Cursor::new(bytes), size, 2)
            .try_build()
            .await?;
        assert_eq!(reader.try_collect::<Vec<_>>().await?, expected);
    }
    Ok(())
}

#[tokio::test]
async fn single_object_round_trip() -> Result<(), AvroError> {
    let batch = record_batch!(("id", Int32, [Some(10), None, Some(30)]))?;
    let schema = batch.schema();
    let mut store = SchemaStore::new();
    store.register(AvroSchema::try_from(schema.as_ref())?)?;
    let sink = tokio::io::BufWriter::new(Vec::new());
    let mut writer = AsyncAvroStreamWriter::new(sink, schema.as_ref().clone()).await?;
    writer.write(&batch).await?;
    writer.finish().await?;
    let bytes = writer.into_inner().into_inner();

    assert!(bytes.starts_with(&SINGLE_OBJECT_MAGIC));
    let mut decoder = ReaderBuilder::new()
        .with_writer_schema_store(store)
        .build_decoder()?;
    assert_eq!(decoder.decode(&bytes)?, bytes.len());
    assert_eq!(decoder.flush()?, Some(batch));
    Ok(())
}

#[tokio::test]
async fn soe_ignores_capacity_hints_and_flush_leaves_sink_buffered() -> Result<(), AvroError> {
    let batch = record_batch!(("id", Int32, [1]))?;
    let mut writer = WriterBuilder::new(batch.schema().as_ref().clone())
        .with_capacity(usize::MAX)
        .with_row_capacity(usize::MAX)
        .build_async::<_, AvroSoeFormat>(tokio::io::BufWriter::new(Vec::new()))
        .await?;
    writer.write(&batch).await?;
    writer.flush().await?;
    let sink = writer.into_inner();
    assert!(sink.buffer().starts_with(&SINGLE_OBJECT_MAGIC));
    assert!(sink.get_ref().is_empty());
    Ok(())
}

#[tokio::test]
async fn projected_soe_matches_sync_writer() -> Result<(), AvroError> {
    let batch = record_batch!(("unused", Int32, [3, 4]), ("id", Int32, [1, -1]))?;
    let mut schema = batch.schema_ref().as_ref().clone();
    schema.metadata.insert(
        SCHEMA_METADATA_KEY,
        r#"{"type":"record","name":"Row","fields":[{"name":"id","type":"int"}]}"#,
    );
    let builder =
        WriterBuilder::new(schema).with_fingerprint_strategy(FingerprintStrategy::Id64(42));
    let mut sync = builder.clone().build::<_, AvroSoeFormat>(Vec::new())?;
    sync.write(&batch)?;
    let mut writer = builder.build_async::<_, AvroSoeFormat>(Vec::new()).await?;
    writer.write(&batch).await?;
    writer.finish().await?;
    assert_eq!(writer.into_inner(), sync.into_inner());
    Ok(())
}

#[tokio::test]
async fn confluent_schema_id_prefixes_each_record() -> Result<(), AvroError> {
    let batch = RecordBatch::try_from_iter([("id", create_array!(Int32, [1, -1]) as ArrayRef)])?;
    let mut writer = WriterBuilder::new(batch.schema().as_ref().clone())
        .with_fingerprint_strategy(FingerprintStrategy::Id(0x0102_0304))
        .build_async::<_, AvroSoeFormat>(Vec::new())
        .await?;
    writer.write(&batch).await?;
    writer.finish().await?;
    // Each big-endian schema ID is followed by a zigzag-encoded integer.
    assert_eq!(writer.into_inner(), [0, 1, 2, 3, 4, 2, 0, 1, 2, 3, 4, 1]);
    Ok(())
}

#[tokio::test]
async fn multipart_upload_commits_on_finish() -> Result<(), Box<dyn std::error::Error>> {
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let path = Path::from("multipart.avro");
    // A small part size forces multipart upload even for the OCF header.
    let sink = BufWriter::with_capacity(Arc::clone(&store), path.clone(), 64);
    let ids = Arc::new(Int64Array::from_iter_values(0..256)) as ArrayRef;
    let batch = RecordBatch::try_from_iter([("id", ids)])?;
    let mut writer = AsyncAvroWriter::new(sink, batch.schema().as_ref().clone()).await?;
    writer.write(&batch).await?;
    writer.flush().await?;
    assert!(matches!(
        store.head(&path).await,
        Err(object_store::Error::NotFound { .. })
    ));
    writer.finish().await?;

    let meta = store.head(&path).await?;
    let source = BufReader::new(store, &meta);
    let reader = AsyncAvroFileReader::builder(source, meta.size, batch.num_rows())
        .try_build()
        .await?;
    assert_eq!(reader.try_collect::<Vec<_>>().await?, vec![batch]);
    Ok(())
}

fn assert_ocf_blocks(data: &[u8], expected: &[&[u8]]) -> Result<(), AvroError> {
    let header = read_header_info(data)?;
    let mut blocks = &data[header.header_len() as usize..];
    for &block in expected {
        blocks = blocks.strip_prefix(block).unwrap();
        blocks = blocks.strip_prefix(&header.sync()).unwrap();
    }
    assert!(blocks.is_empty());
    Ok(())
}

#[tokio::test]
async fn ocf_writes_one_block_per_batch() -> Result<(), AvroError> {
    let batch =
        RecordBatch::try_from_iter([("id", create_array!(Int32, [1, 2, 3, 4]) as ArrayRef)])?;
    let mut writer = WriterBuilder::new(batch.schema().as_ref().clone())
        .with_capacity(64 * 1024)
        .with_row_capacity(usize::MAX)
        .build_async::<_, AvroOcfFormat>(Vec::new())
        .await?;
    writer.write(&batch.slice(0, 1)).await?;
    let renamed = RecordBatch::try_from_iter([("other", Arc::clone(batch.column(0)))])?;
    for invalid in [renamed.slice(0, 0), renamed] {
        assert!(matches!(
            writer.write(&invalid).await,
            Err(AvroError::SchemaError(_))
        ));
    }
    let mut second = batch.slice(1, 1);
    second.schema_metadata_mut().insert("source", "test");
    writer.write(&second).await?;
    writer.flush().await?;
    writer.write(&batch.slice(2, 2)).await?;
    writer.finish().await?;
    writer.finish().await?;
    assert!(writer.write(&batch).await.is_err());

    // Each block starts with zigzag-encoded row and byte counts.
    assert_ocf_blocks(
        &writer.into_inner(),
        &[&[2, 2, 2], &[2, 2, 4], &[4, 4, 6, 8]],
    )
}

#[tokio::test]
async fn ocf_writes_empty_batches_and_zero_byte_records() -> Result<(), AvroError> {
    let empty = Arc::new(StructArray::new_empty_fields(64, None)) as ArrayRef;
    let batch = RecordBatch::try_from_iter([("empty", empty)])?;
    let mut writer = WriterBuilder::new(batch.schema().as_ref().clone())
        .with_capacity(0)
        .build_async::<_, AvroOcfFormat>(Vec::new())
        .await?;
    writer.write_batches(&[&batch.slice(0, 0), &batch]).await?;
    writer.finish().await?;
    // Both payloads are empty, but the second block has 64 records.
    assert_ocf_blocks(&writer.into_inner(), &[&[0, 0], &[128, 1, 0]])
}

#[tokio::test]
async fn invalid_configuration_leaves_sink_untouched() -> Result<(), AvroError> {
    let mut sink = Vec::new();
    let mut schema = record_batch!(("id", Int32, [1]))?.schema().as_ref().clone();
    #[cfg(not(feature = "deflate"))]
    assert!(matches!(
        WriterBuilder::new(schema.clone())
            .with_compression(Some(CompressionCodec::Deflate))
            .build_async::<_, AvroOcfFormat>(&mut sink)
            .await,
        Err(AvroError::InvalidArgument(_))
    ));
    assert!(
        WriterBuilder::new(schema.clone())
            .build_async::<_, AvroBinaryFormat>(&mut sink)
            .await
            .is_err()
    );
    assert!(
        WriterBuilder::new(schema.clone())
            .with_compression(Some(CompressionCodec::Deflate))
            .build_async::<_, AvroSoeFormat>(&mut sink)
            .await
            .is_err()
    );
    schema.metadata.insert(
        SCHEMA_METADATA_KEY,
        r#"{"type":"record","name":"row","fields":[{"name":"missing","type":"int"}]}"#,
    );
    assert!(matches!(
        AsyncAvroWriter::new(&mut sink, schema).await,
        Err(AvroError::SchemaError(_))
    ));
    assert!(sink.is_empty());
    Ok(())
}

#[tokio::test]
async fn encoding_error_discards_only_the_failed_batch() -> Result<(), AvroError> {
    let batch = record_batch!(("t", Second32, [0, 2, i32::MAX]))?;
    let mut schema = batch.schema().as_ref().clone();
    // Force conversion to milliseconds even when avro_custom_types supports seconds.
    schema.metadata.insert(
        SCHEMA_METADATA_KEY,
        r#"{"type":"record","name":"Row","fields":[{"name":"t","type":{"type":"int","logicalType":"time-millis"}}]}"#,
    );
    let good = batch.slice(0, 1);
    let bad = batch.slice(1, 2);
    let mut writer = AsyncAvroWriter::new(Vec::new(), schema.clone()).await?;
    writer.write(&good).await?;
    assert!(matches!(
        writer.write(&bad).await,
        Err(AvroError::InvalidArgument(_))
    ));
    writer.write(&good).await?;
    writer.finish().await?;
    assert_ocf_blocks(&writer.into_inner(), &[&[2, 2, 0], &[2, 2, 0]])?;

    let mut writer = AsyncAvroStreamWriter::new(Vec::new(), schema.clone()).await?;
    writer.write(&good).await?;
    assert!(matches!(
        writer.write(&bad).await,
        Err(AvroError::InvalidArgument(_))
    ));
    writer.write(&good).await?;
    writer.finish().await?;
    let mut sync = WriterBuilder::new(schema).build::<_, AvroSoeFormat>(Vec::new())?;
    sync.write_batches(&[&good, &good])?;
    assert_eq!(writer.into_inner(), sync.into_inner());
    Ok(())
}

#[tokio::test]
async fn cancelled_partial_soe_write_cannot_be_replayed() -> Result<(), AvroError> {
    let batch = record_batch!(("id", Int32, [1]))?;
    let (sink, _reader) = tokio::io::duplex(1);
    let mut writer = AsyncAvroStreamWriter::new(sink, batch.schema().as_ref().clone()).await?;
    assert!(writer.write(&batch).now_or_never().is_none());
    assert!(matches!(writer.write(&batch).now_or_never(), Some(Err(_))));
    assert!(matches!(writer.finish().now_or_never(), Some(Err(_))));
    Ok(())
}

#[tokio::test]
async fn cancelled_or_failed_ocf_block_cannot_be_replayed() -> Result<(), AvroError> {
    let batch = RecordBatch::try_from_iter([("id", create_array!(Int32, [1]) as ArrayRef)])?;
    let schema = batch.schema().as_ref().clone();
    let header_len = AsyncAvroWriter::new(Vec::new(), schema.clone())
        .await?
        .into_inner()
        .len();

    // Fill the stream just before the block header, payload, or sync marker.
    for prefix in [&[][..], &[2, 2], &[2, 2, 2]] {
        for cancel in [true, false] {
            let (sink, mut reader) = tokio::io::duplex(header_len + prefix.len());
            let mut writer = AsyncAvroWriter::new(sink, schema.clone()).await?;
            let mut sent = vec![0; header_len + prefix.len()];
            let reader = {
                let mut write = std::pin::pin!(writer.write(&batch));
                assert!(write.as_mut().now_or_never().is_none());
                assert_eq!(reader.read(&mut sent).await?, sent.len());
                assert_eq!(&sent[header_len..], prefix);
                if cancel {
                    Some(reader)
                } else {
                    drop(reader);
                    assert!(matches!(write.await, Err(AvroError::IoError(_, _))));
                    None
                }
            };

            assert!(matches!(writer.write(&batch).now_or_never(), Some(Err(_))));
            assert!(matches!(writer.flush().now_or_never(), Some(Err(_))));
            assert!(matches!(writer.finish().now_or_never(), Some(Err(_))));
            drop(writer);
            if let Some(mut reader) = reader {
                assert_eq!(reader.read(&mut sent).await?, 0);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn cancelled_completion_cannot_be_retried() -> Result<(), AvroError> {
    struct PendingCommit {
        attempts: usize,
    }

    impl AsyncFileWriter for PendingCommit {
        fn write(&mut self, _: Bytes) -> impl Future<Output = Result<(), AvroError>> {
            assert_eq!(self.attempts, 0);
            ready(Ok(()))
        }

        async fn complete(&mut self) -> Result<(), AvroError> {
            self.attempts += 1;
            std::future::pending().await
        }
    }

    let batch = record_batch!(("id", Int32, [1]))?;
    let sink = PendingCommit { attempts: 0 };
    let mut writer = AsyncAvroWriter::new(sink, batch.schema().as_ref().clone()).await?;
    writer.write(&batch).await?;
    assert!(writer.finish().now_or_never().is_none());
    assert!(matches!(writer.finish().now_or_never(), Some(Err(_))));
    assert!(writer.write(&batch).await.is_err());
    assert!(writer.flush().await.is_err());
    assert_eq!(writer.into_inner().attempts, 1);
    Ok(())
}

#[test]
fn sink_futures_are_send() {
    fn assert_send(_: impl Send) {}
    fn check(sink: &mut impl AsyncFileWriter) {
        assert_send(sink.write(Bytes::new()));
        assert_send(sink.complete());
    }
    check(&mut Vec::new());
}

#[tokio::test]
async fn completion_error_is_terminal() -> Result<(), AvroError> {
    let batch = record_batch!(("id", Int32, [1]))?;
    let schema = batch.schema().as_ref().clone();

    struct FailingSink;
    impl AsyncFileWriter for FailingSink {
        fn write(&mut self, _: Bytes) -> impl Future<Output = Result<(), AvroError>> {
            ready(Err(AvroError::General("unexpected write".into())))
        }

        fn complete(&mut self) -> impl Future<Output = Result<(), AvroError>> {
            ready(Err(AvroError::General("commit failed".into())))
        }
    }
    let mut writer = AsyncAvroStreamWriter::new(FailingSink, schema).await?;
    writer.write(&batch.slice(0, 0)).await?;
    assert!(matches!(writer.finish().await, Err(AvroError::General(e)) if e == "commit failed"));
    assert!(writer.write(&batch).await.is_err());
    Ok(())
}
