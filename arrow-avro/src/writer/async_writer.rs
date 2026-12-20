// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::encoder::write_long;
use super::format::{AvroFormat, AvroOcfFormat, AvroSoeFormat};
use super::{Writer, WriterBuilder};
use crate::compression::CompressionCodec;
use crate::errors::AvroError;
use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::{Buf, Bytes};
use std::mem;
use tokio::io::{AsyncWrite, AsyncWriteExt};

// The OCF row and byte counts each take at most ten bytes as Avro longs.
const MAX_BLOCK_HEADER_LEN: usize = 20;
// Keep small compression buffers reusable even when block sizes fluctuate.
const MIN_SCRATCH_LIMIT: usize = 64 * 1024;

fn block_header(
    buf: &mut [u8; MAX_BLOCK_HEADER_LEN],
    rows: i64,
    payload_len: usize,
) -> Result<&[u8], AvroError> {
    let mut remaining = &mut buf[..];
    write_long(&mut remaining, rows)?;
    write_long(&mut remaining, payload_len.try_into()?)?;
    let len = MAX_BLOCK_HEADER_LEN - remaining.len();
    Ok(&buf[..len])
}

/// An asynchronous sink for Avro files and record streams.
///
/// Tokio [`AsyncWrite`] sinks such as files, sockets and
/// `object_store::buffered::BufWriter` implement this trait automatically.
/// Custom sinks may buffer chunks or retry writes internally.
/// Both methods can be implemented as `async fn` if their futures are [`Send`].
pub trait AsyncFileWriter: Send {
    /// Append all bytes in order or return an error.
    fn write(&mut self, bytes: Bytes) -> impl Future<Output = Result<(), AvroError>> + Send;

    /// Flush buffered bytes and finalize the output, for example by committing an upload.
    fn complete(&mut self) -> impl Future<Output = Result<(), AvroError>> + Send;
}

impl<T: AsyncWrite + Unpin + Send> AsyncFileWriter for T {
    async fn write(&mut self, bytes: Bytes) -> Result<(), AvroError> {
        self.write_all(&bytes)
            .await
            .map_err(|e| AvroError::IoError("Error writing Avro data".into(), e))
    }

    async fn complete(&mut self) -> Result<(), AvroError> {
        self.shutdown()
            .await
            .map_err(|e| AvroError::IoError("Error closing Avro writer".into(), e))
    }
}

impl WriterBuilder {
    /// Build an async writer, validating the encoder and codec before sending header bytes.
    ///
    /// Use [`AvroOcfFormat`] for files or [`AvroSoeFormat`] for record streams.
    pub async fn build_async<W, F>(self, mut sink: W) -> Result<AsyncWriter<W, F>, AvroError>
    where
        W: AsyncFileWriter,
        F: AvroFormat,
    {
        let hint = self.row_capacity;
        let mut inner = self.build::<_, F>(Vec::new())?;
        let sync = inner.format.sync_marker().copied();
        if let Some(codec) = inner.compression
            && sync.is_some()
        {
            let enabled = match codec {
                CompressionCodec::Deflate => cfg!(feature = "deflate"),
                CompressionCodec::Snappy => cfg!(feature = "snappy"),
                CompressionCodec::ZStandard => cfg!(feature = "zstd"),
                CompressionCodec::Bzip2 => cfg!(feature = "bzip2"),
                CompressionCodec::Xz => cfg!(feature = "xz"),
            };
            if !enabled {
                return Err(AvroError::InvalidArgument(format!(
                    "Support for the {codec:?} codec is disabled"
                )));
            }
        }
        let row_capacity = inner.encoder.async_row_capacity(&inner.schema, hint);
        if !inner.writer.is_empty() {
            sink.write(mem::take(&mut inner.writer).into()).await?;
        }
        Ok(AsyncWriter {
            sink,
            inner,
            sync: sync.map(Bytes::from_owner),
            row_capacity,
            max_reservation: 0,
            buffered_rows: 0,
            state: State::Open,
        })
    }
}

#[derive(Debug)]
enum State {
    Open,
    Failed,
    Finished,
}

/// Encodes Arrow batches and writes them to an [`AsyncFileWriter`].
///
/// [`AsyncAvroWriter`] groups whole batches into OCF blocks until they reach
/// the target set by [`WriterBuilder::with_capacity`]. A single batch can
/// exceed the target. [`AsyncAvroStreamWriter`] sends each batch immediately.
/// Encoding and compression run on the calling thread.
///
/// Call [`finish`](Self::finish) to send the last block and complete the sink.
/// Dropping the writer cannot flush it. If a sink operation fails or is
/// cancelled, discard the output as it may contain a partial block.
#[derive(Debug)]
pub struct AsyncWriter<W, F: AvroFormat> {
    sink: W,
    inner: Writer<Vec<u8>, F>,
    sync: Option<Bytes>,
    row_capacity: usize,
    max_reservation: usize,
    buffered_rows: i64,
    state: State,
}

/// An asynchronous Avro Object Container File (OCF) writer.
///
/// ```
/// use arrow_array::record_batch;
/// use arrow_avro::writer::AsyncAvroWriter;
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), arrow_avro::errors::AvroError> {
/// let batch = record_batch!(("id", Int64, [1, 2, 3]))?;
/// let mut writer = AsyncAvroWriter::new(Vec::new(), batch.schema().as_ref().clone()).await?;
/// writer.write(&batch).await?;
/// writer.finish().await?;
/// assert!(writer.into_inner().starts_with(b"Obj\x01"));
/// # Ok(())
/// # }
/// ```
pub type AsyncAvroWriter<W> = AsyncWriter<W, AvroOcfFormat>;

/// An asynchronous Avro Single Object Encoding (SOE) stream writer.
pub type AsyncAvroStreamWriter<W> = AsyncWriter<W, AvroSoeFormat>;

impl<W: AsyncFileWriter> AsyncAvroWriter<W> {
    /// Create a writer and send its OCF header to the sink.
    pub async fn new(sink: W, schema: Schema) -> Result<Self, AvroError> {
        WriterBuilder::new(schema).build_async(sink).await
    }

    /// Return the 16-byte sync marker generated for this file.
    pub fn sync_marker(&self) -> Option<&[u8; 16]> {
        self.inner.sync_marker()
    }
}

impl<W: AsyncFileWriter> AsyncAvroStreamWriter<W> {
    /// Create a stream writer with the default Rabin fingerprint prefix.
    pub async fn new(sink: W, schema: Schema) -> Result<Self, AvroError> {
        WriterBuilder::new(schema).build_async(sink).await
    }
}

impl<W: AsyncFileWriter, F: AvroFormat> AsyncWriter<W, F> {
    fn ensure_open(&self) -> Result<(), AvroError> {
        match self.state {
            State::Open => Ok(()),
            State::Failed => Err(AvroError::General("Avro writer has failed".into())),
            State::Finished => Err(AvroError::General("Avro writer is finished".into())),
        }
    }

    /// Encode one batch and send any complete block to the sink.
    ///
    /// A schema or encoding error leaves previously buffered records intact.
    pub async fn write(&mut self, batch: &RecordBatch) -> Result<(), AvroError> {
        self.ensure_open()?;
        self.inner.validate_batch(batch)?;
        if batch.num_rows() == 0 {
            return Ok(());
        }

        let rows = self
            .buffered_rows
            .checked_add(batch.num_rows().try_into()?)
            .ok_or_else(|| AvroError::InvalidArgument("Too many rows in Avro block".into()))?;
        let start = self.inner.writer.len();
        let capacity = self.inner.writer.capacity();
        let (headroom, marker_len) = match (&self.sync, self.inner.compression) {
            (Some(marker), None) => (MAX_BLOCK_HEADER_LEN, marker.len()),
            _ => (0, 0),
        };
        let mut reserve = self.row_capacity.saturating_mul(batch.num_rows());
        if start == 0 {
            // Later batches can use the marker space without growing the block.
            reserve = reserve.saturating_add(headroom + marker_len);
        }
        self.inner
            .writer
            .try_reserve(reserve)
            .map_err(|e| AvroError::External(Box::new(e)))?;
        if start == 0 {
            self.inner.writer.resize(headroom, 0);
        }
        if let Err(e) = self.inner.write_stream(batch) {
            // Discard partial records and any excess capacity from the failed batch.
            self.inner.writer.truncate(start);
            self.inner.writer.shrink_to(capacity);
            return Err(e);
        }
        self.buffered_rows = rows;
        if self.inner.compression.is_some() {
            // The hint applies only to the incoming batch. Earlier batches are already encoded.
            self.max_reservation = self.max_reservation.max(start + reserve);
        }
        if self.sync.is_none() || self.inner.writer.len() - headroom >= self.inner.capacity {
            self.flush().await?;
        }
        Ok(())
    }

    /// Write the batches in order, stopping at the first error.
    pub async fn write_batches(&mut self, batches: &[&RecordBatch]) -> Result<(), AvroError> {
        self.ensure_open()?;
        for batch in batches {
            self.write(batch).await?;
        }
        Ok(())
    }

    /// Send any pending OCF block to the sink.
    ///
    /// SOE writers send each batch immediately, so this is a no-op for them.
    /// This does not flush the sink's own buffers or finalize an upload.
    /// Call [`finish`](Self::finish) to complete the sink.
    pub async fn flush(&mut self) -> Result<(), AvroError> {
        self.flush_pending(false).await
    }

    async fn flush_pending(&mut self, finishing: bool) -> Result<(), AvroError> {
        self.ensure_open()?;
        if self.buffered_rows == 0 {
            if finishing {
                self.inner.writer = Vec::new();
            }
            return Ok(());
        }

        // A cancelled write may have reached the sink. Never replay a partial block.
        self.state = State::Failed;
        if let Some(sync) = &self.sync {
            let mut buf = [0; MAX_BLOCK_HEADER_LEN];
            let mut scratch = Vec::new();
            let (mut data, start) = match self.inner.compression {
                Some(codec) => {
                    scratch = mem::take(&mut self.inner.writer);
                    let data = codec.compress(&scratch)?;
                    // Allow for Vec doubling and a twofold change in block size.
                    let limit = self.max_reservation.max(scratch.len()).saturating_mul(4);
                    if finishing || scratch.capacity() > limit.max(MIN_SCRATCH_LIMIT) {
                        scratch = Vec::new();
                    } else {
                        scratch.clear();
                    }
                    let header = block_header(&mut buf, self.buffered_rows, data.len())?;
                    self.sink.write(Bytes::copy_from_slice(header)).await?;
                    (data, 0)
                }
                None => {
                    let mut data = mem::take(&mut self.inner.writer);
                    let payload_len = data.len() - MAX_BLOCK_HEADER_LEN;
                    let header = block_header(&mut buf, self.buffered_rows, payload_len)?;
                    let start = MAX_BLOCK_HEADER_LEN - header.len();
                    data[start..MAX_BLOCK_HEADER_LEN].copy_from_slice(header);
                    (data, start)
                }
            };
            // Appending the marker must never reallocate the encoded payload.
            let marker_fits = data.capacity() - data.len() >= sync.len();
            if marker_fits {
                data.extend_from_slice(sync);
            }
            let mut data = Bytes::from(data);
            data.advance(start);
            if !data.is_empty() {
                self.sink.write(data).await?;
            }
            if !marker_fits {
                self.sink.write(sync.clone()).await?;
            }
            self.inner.writer = scratch;
        } else if !self.inner.writer.is_empty() {
            self.sink
                .write(mem::take(&mut self.inner.writer).into())
                .await?;
        }
        self.buffered_rows = 0;
        self.max_reservation = 0;
        self.state = State::Open;
        Ok(())
    }

    /// Send any remaining records and complete the sink once, shutting down Tokio writers.
    ///
    /// Subsequent calls to `finish` succeed without repeating the operation.
    /// Further writes return an error.
    pub async fn finish(&mut self) -> Result<(), AvroError> {
        if matches!(self.state, State::Finished) {
            return Ok(());
        }
        self.flush_pending(true).await?;
        self.state = State::Failed;
        self.sink.complete().await?;
        self.state = State::Finished;
        Ok(())
    }

    /// Return the underlying sink, discarding buffered records unless [`Self::finish`] was called.
    pub fn into_inner(self) -> W {
        self.sink
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{FingerprintStrategy, SCHEMA_METADATA_KEY};
    use arrow_array::{ArrayRef, FixedSizeBinaryArray, Int32Array, StructArray, record_batch};
    use arrow_schema::{DataType, Field};
    use std::future::ready;
    use std::sync::Arc;

    #[tokio::test]
    async fn ocf_flush_keeps_payload_in_place() -> Result<(), AvroError> {
        struct Chunks(Vec<Bytes>);
        impl AsyncFileWriter for Chunks {
            fn write(&mut self, bytes: Bytes) -> impl Future<Output = Result<(), AvroError>> {
                self.0.push(bytes);
                ready(Ok(()))
            }

            fn complete(&mut self) -> impl Future<Output = Result<(), AvroError>> {
                ready(Ok(()))
            }
        }

        let ids = Arc::new(Int32Array::from(vec![1; 64])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)])?;
        let mut writer = WriterBuilder::new(batch.schema_ref().as_ref().clone())
            .with_capacity(64 * 1024)
            .build_async::<_, AvroOcfFormat>(Chunks(Vec::new()))
            .await?;
        let sync = *writer.sync_marker().unwrap();
        for split_marker in [false, true] {
            if split_marker {
                writer.write(&batch.slice(0, 48)).await?;
                let capacity = writer.inner.writer.capacity();
                // The last 16 rows use the space reserved for the marker.
                writer.write(&batch.slice(48, 16)).await?;
                assert_eq!(writer.inner.writer.capacity(), capacity);
            } else {
                writer.write(&batch).await?;
            }
            let buf = &writer.inner.writer;
            assert!(buf.capacity() < 64 * 1024);
            let payload = buf[MAX_BLOCK_HEADER_LEN..].as_ptr();
            let start = writer.sink.0.len();
            writer.flush().await?;
            let chunks = &writer.sink.0[start..];
            assert_eq!(chunks.len(), if split_marker { 2 } else { 1 });
            // Both counts are 64, each encoded as a two-byte Avro long.
            assert_eq!(&chunks[0][..4], &[128, 1, 128, 1]);
            assert_eq!(chunks[0][4..].as_ptr(), payload);
            assert!(chunks.last().unwrap().ends_with(&sync));
        }
        Ok(())
    }

    #[tokio::test]
    async fn row_hint_counts_only_encoded_fields_and_prefix() -> Result<(), AvroError> {
        let mut schema = Schema::new(vec![
            Field::new("unused", DataType::Int32, false),
            Field::new("id", DataType::Int32, false),
            Field::new("empty", DataType::Null, true),
        ]);
        schema.metadata.insert(
            SCHEMA_METADATA_KEY,
            r#"{"type":"record","name":"Row","fields":[{"name":"empty","type":"null"},{"name":"id","type":"int"}]}"#,
        );
        let writer = AsyncAvroWriter::new(Vec::new(), schema.clone()).await?;
        assert_eq!(writer.row_capacity, 1);
        for (strategy, hint, expected) in [
            (FingerprintStrategy::Rabin, None, 11),
            (FingerprintStrategy::Id(42), None, 6),
            (FingerprintStrategy::Id64(42), None, 10),
            (FingerprintStrategy::Rabin, Some(0), 10),
            (FingerprintStrategy::Id(42), Some(1), 5),
            (FingerprintStrategy::Id64(42), Some(16), 16),
        ] {
            let mut builder =
                WriterBuilder::new(schema.clone()).with_fingerprint_strategy(strategy);
            if let Some(hint) = hint {
                builder = builder.with_row_capacity(hint);
            }
            let writer = builder.build_async::<_, AvroSoeFormat>(Vec::new()).await?;
            assert_eq!(writer.row_capacity, expected);
        }
        Ok(())
    }

    #[tokio::test]
    async fn zero_width_fields_reserve_only_their_union_tags() -> Result<(), AvroError> {
        for nullable in [false, true] {
            let fixed = FixedSizeBinaryArray::try_new_with_len(0, Default::default(), None, 64)?;
            let empty = Arc::new(StructArray::new_empty_fields(64, None)) as ArrayRef;
            let child = Arc::new(Field::new("child", empty.data_type().clone(), nullable));
            let nested = Arc::new(StructArray::from(vec![(child, empty.clone())])) as ArrayRef;
            let batch = RecordBatch::try_from_iter_with_nullable([
                ("direct", empty, nullable),
                ("nested", nested, false),
                ("fixed", Arc::new(fixed), nullable),
            ])?;
            let schema = batch.schema_ref().as_ref().clone();
            let mut writer = AsyncAvroWriter::new(Vec::new(), schema).await?;
            writer.write(&batch).await?;
            let row_bytes = 3 * usize::from(nullable);
            assert_eq!(writer.row_capacity, row_bytes);
            assert_eq!(
                writer.inner.writer.len(),
                MAX_BLOCK_HEADER_LEN + 64 * row_bytes
            );
            writer.finish().await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn run_end_encoded_nulls_reserve_no_payload() -> Result<(), AvroError> {
        use arrow_array::{NullArray, RunArray, types::Int32Type};

        let run = RunArray::<Int32Type>::try_new(&Int32Array::from(vec![64]), &NullArray::new(1))?;
        let batch = RecordBatch::try_from_iter([("run", Arc::new(run) as ArrayRef)])?;
        let mut schema = batch.schema_ref().as_ref().clone();
        schema.metadata.insert(
            SCHEMA_METADATA_KEY,
            r#"{"type":"record","name":"Row","fields":[{"name":"run","type":{
                "type":"null","logicalType":"arrow.run-end-encoded","arrow.runEndIndexBits":32
            }}]}"#,
        );
        let mut writer = AsyncAvroWriter::new(Vec::new(), schema).await?;
        writer.write(&batch).await?;
        assert_eq!(writer.row_capacity, 0);
        assert_eq!(writer.inner.writer.len(), MAX_BLOCK_HEADER_LEN);
        writer.finish().await
    }

    #[cfg(feature = "deflate")]
    #[tokio::test]
    async fn compressed_blocks_reuse_scratch_across_size_changes() -> Result<(), AvroError> {
        let ids = Arc::new(Int32Array::from(vec![1; 65_537])) as ArrayRef;
        let batch = RecordBatch::try_from_iter([("id", ids)])?;
        for hint in [1, 8] {
            let mut writer = WriterBuilder::new(batch.schema_ref().as_ref().clone())
                .with_compression(Some(CompressionCodec::Deflate))
                .with_capacity(0)
                .with_row_capacity(hint)
                .build_async::<_, AvroOcfFormat>(tokio::io::sink())
                .await?;
            writer.write(&batch.slice(0, 65_536)).await?;
            writer.write(&batch).await?;
            let scratch = writer.inner.writer.as_ptr();
            assert!(writer.inner.writer.capacity() >= batch.num_rows());
            for rows in [65_535, 65_537] {
                writer.write(&batch.slice(0, rows)).await?;
                assert_eq!(writer.inner.writer.as_ptr(), scratch);
            }
            writer.finish().await?;
            assert_eq!(writer.inner.writer.capacity(), 0);
        }
        Ok(())
    }

    #[cfg(feature = "deflate")]
    #[tokio::test]
    async fn compressed_blocks_reuse_and_release_scratch() -> Result<(), AvroError> {
        let wide = "x".repeat(256 * 1024);
        let large = record_batch!(("s", Utf8, [wide.as_str()]))?;
        let narrow = record_batch!(("s", Utf8, vec![""; 4096]))?;
        let small = narrow.slice(0, 256);
        let mut writer = WriterBuilder::new(large.schema_ref().as_ref().clone())
            .with_compression(Some(CompressionCodec::Deflate))
            .with_capacity(64 * 1024)
            .with_row_capacity(64)
            .build_async::<_, AvroOcfFormat>(tokio::io::sink())
            .await?;
        writer.write(&large).await?;
        let capacity = writer.inner.writer.capacity();
        assert!(capacity >= wide.len());
        writer.write(&large).await?;
        assert_eq!(writer.inner.writer.capacity(), capacity);
        // Only the first batch requests enough space to justify keeping the buffer.
        writer.write_batches(&[&narrow, &small]).await?;
        writer.flush().await?;
        assert_eq!(writer.inner.writer.capacity(), capacity);
        writer.write_batches(&[&small; 8]).await?;
        writer.flush().await?;
        assert!(writer.inner.writer.capacity() < wide.len());
        writer.write(&small).await?;
        assert_eq!(writer.buffered_rows, 256);
        assert!(writer.inner.writer.capacity() > 0);
        writer.finish().await?;
        assert_eq!(writer.inner.writer.capacity(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn failed_wide_row_releases_excess_capacity() -> Result<(), AvroError> {
        let wide = "x".repeat(64 * 1024);
        let batch = record_batch!(
            ("s", Utf8, ["a", wide.as_str()]),
            ("t", Second32, [0, i32::MAX])
        )?;
        let mut schema = batch.schema().as_ref().clone();
        // Scaling the time to milliseconds fails after the string has been written.
        schema.metadata.insert(
            SCHEMA_METADATA_KEY,
            r#"{"type":"record","name":"Row","fields":[{"name":"s","type":"string"},{"name":"t","type":{"type":"int","logicalType":"time-millis"}}]}"#,
        );
        let mut writer = AsyncAvroWriter::new(Vec::new(), schema).await?;
        for pending in 0..=1 {
            let capacity = writer.inner.writer.capacity();
            assert!(matches!(
                writer.write(&batch.slice(1, 1)).await,
                Err(AvroError::InvalidArgument(_))
            ));
            assert_eq!(writer.inner.writer.capacity(), capacity);
            assert_eq!(writer.buffered_rows, pending);
            writer.write(&batch.slice(0, 1)).await?;
        }
        writer.finish().await
    }
}
