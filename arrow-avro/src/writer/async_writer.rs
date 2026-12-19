// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::encoder::write_long;
use super::format::{AvroFormat, AvroOcfFormat, AvroSoeFormat};
use super::{Writer, WriterBuilder};
use crate::errors::AvroError;
use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::{Buf, Bytes};
use std::mem;
use tokio::io::{AsyncWrite, AsyncWriteExt};

// The OCF row and byte counts each take at most ten bytes as Avro longs.
const MAX_BLOCK_HEADER_LEN: usize = 20;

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
        let row_capacity = self.row_capacity.unwrap_or_else(|| {
            self.schema
                .fields()
                .iter()
                .filter(|f| !f.data_type().is_null())
                .count()
        });
        let mut inner = self.build::<_, F>(Vec::new())?;
        let row_capacity = inner.encoder.row_capacity_hint(row_capacity);
        let sync = inner.format.sync_marker().copied().map(Bytes::from_owner);
        if let Some(codec) = inner.compression
            && sync.is_some()
            && !codec.is_enabled()
        {
            return Err(AvroError::InvalidArgument(format!(
                "Support for the {codec:?} codec is disabled"
            )));
        }
        if !inner.writer.is_empty() {
            sink.write(mem::take(&mut inner.writer).into()).await?;
        }
        Ok(AsyncWriter {
            sink,
            inner,
            sync,
            row_capacity,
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
        // Leave room to frame uncompressed blocks in place, even on early flush.
        let (headroom, marker_len) = match (&self.sync, self.inner.compression) {
            (Some(marker), None) => (MAX_BLOCK_HEADER_LEN, marker.len()),
            _ => (0, 0),
        };
        let reserve = self
            .row_capacity
            .saturating_mul(batch.num_rows())
            .saturating_add(headroom.saturating_sub(start) + marker_len);
        self.inner
            .writer
            .try_reserve(reserve)
            .map_err(|e| AvroError::External(Box::new(e)))?;
        if start == 0 {
            self.inner.writer.resize(headroom, 0);
        }
        if let Err(e) = self.inner.write_records(batch) {
            // A failed batch may have appended part of a record to a pending block.
            self.inner.writer.truncate(start);
            return Err(e);
        }
        self.buffered_rows = rows;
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

    /// Send any pending OCF block to the sink, which may buffer it internally.
    pub async fn flush(&mut self) -> Result<(), AvroError> {
        self.ensure_open()?;
        if self.buffered_rows == 0 {
            return Ok(());
        }

        // A cancelled write may have reached the sink. Never replay a partial block.
        self.state = State::Failed;
        if let Some(sync) = &self.sync {
            let (mut data, headroom) = match self.inner.compression {
                Some(codec) => {
                    let compressed = codec.compress(&self.inner.writer)?;
                    self.inner.writer.clear();
                    (compressed, 0)
                }
                None => (mem::take(&mut self.inner.writer), MAX_BLOCK_HEADER_LEN),
            };
            let mut header = [0; MAX_BLOCK_HEADER_LEN];
            let mut remaining = &mut header[..];
            write_long(&mut remaining, self.buffered_rows)?;
            write_long(&mut remaining, (data.len() - headroom).try_into()?)?;
            let len = MAX_BLOCK_HEADER_LEN - remaining.len();
            let start = if headroom == 0 {
                self.sink
                    .write(Bytes::copy_from_slice(&header[..len]))
                    .await?;
                0
            } else {
                let start = headroom - len;
                data[start..headroom].copy_from_slice(&header[..len]);
                start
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
        } else if !self.inner.writer.is_empty() {
            self.sink
                .write(mem::take(&mut self.inner.writer).into())
                .await?;
        }
        self.buffered_rows = 0;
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
        self.flush().await?;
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
    use crate::schema::FingerprintStrategy;
    use arrow_array::{ArrayRef, Int32Array};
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
            writer.write(&batch).await?;
            let buf = &mut writer.inner.writer;
            assert!(buf.capacity() < 64 * 1024);
            if split_marker {
                // Force the fallback for blocks with no spare capacity.
                *buf = mem::take(buf).into_boxed_slice().into_vec();
            }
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
    async fn soe_row_hint_covers_the_prefix() -> Result<(), AvroError> {
        for (strategy, hint, expected) in [
            (FingerprintStrategy::Rabin, 0, 10),
            (FingerprintStrategy::Id(42), 1, 5),
            (FingerprintStrategy::Id64(42), 0, 9),
            (FingerprintStrategy::Id64(42), 16, 16),
        ] {
            let writer = WriterBuilder::new(Schema::empty())
                .with_fingerprint_strategy(strategy)
                .with_row_capacity(hint)
                .build_async::<_, AvroSoeFormat>(Vec::new())
                .await?;
            assert_eq!(writer.row_capacity, expected);
        }
        Ok(())
    }
}
