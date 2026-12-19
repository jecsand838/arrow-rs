// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::encoder::write_long;
use super::format::{AvroFormat, AvroOcfFormat, AvroSoeFormat};
use super::{Writer, WriterBuilder};
use crate::errors::AvroError;
use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::Bytes;
use futures::future::{BoxFuture, FutureExt};
use std::mem;
use tokio::io::{AsyncWrite, AsyncWriteExt};

/// An asynchronous sink for Avro files and record streams.
///
/// Tokio [`AsyncWrite`] sinks such as files, sockets and
/// `object_store::buffered::BufWriter` implement this trait automatically.
/// Custom sinks may buffer chunks or retry writes internally.
pub trait AsyncFileWriter: Send {
    /// Append all bytes in order or return an error.
    fn write(&mut self, bytes: Bytes) -> BoxFuture<'_, Result<(), AvroError>>;

    /// Flush buffered bytes and finalize the output, for example by committing an upload.
    fn complete(&mut self) -> BoxFuture<'_, Result<(), AvroError>>;
}

impl AsyncFileWriter for Box<dyn AsyncFileWriter + '_> {
    fn write(&mut self, bytes: Bytes) -> BoxFuture<'_, Result<(), AvroError>> {
        self.as_mut().write(bytes)
    }

    fn complete(&mut self) -> BoxFuture<'_, Result<(), AvroError>> {
        self.as_mut().complete()
    }
}

impl<T: AsyncWrite + Unpin + Send> AsyncFileWriter for T {
    fn write(&mut self, bytes: Bytes) -> BoxFuture<'_, Result<(), AvroError>> {
        async move {
            self.write_all(&bytes)
                .await
                .map_err(|e| AvroError::IoError("Error writing Avro data".into(), e))
        }
        .boxed()
    }

    fn complete(&mut self) -> BoxFuture<'_, Result<(), AvroError>> {
        async move {
            self.flush()
                .await
                .map_err(|e| AvroError::IoError("Error flushing Avro writer".into(), e))?;
            self.shutdown()
                .await
                .map_err(|e| AvroError::IoError("Error closing Avro writer".into(), e))
        }
        .boxed()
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
        let row_capacity = self.row_capacity.unwrap_or(0);
        let mut inner = self.build::<_, F>(Vec::new())?;
        if let Some(codec) = inner.compression
            && inner.format.sync_marker().is_some()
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
        let block_target = if self.inner.format.sync_marker().is_some() {
            self.inner.capacity
        } else {
            0
        };
        let reserve = self
            .row_capacity
            .saturating_mul(batch.num_rows())
            .max(block_target.saturating_sub(start));
        self.inner
            .writer
            .try_reserve(reserve)
            .map_err(|e| AvroError::External(Box::new(e)))?;
        if let Err(e) = self.inner.write_records(batch) {
            // A failed batch may have appended part of a record to a pending block.
            self.inner.writer.truncate(start);
            return Err(e);
        }
        self.buffered_rows = rows;
        if self.inner.writer.len() >= block_target {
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
        if let Some(sync) = self.inner.format.sync_marker() {
            let data = match self.inner.compression {
                Some(codec) => {
                    let compressed = codec.compress(&self.inner.writer)?;
                    self.inner.writer.clear();
                    compressed
                }
                None => mem::take(&mut self.inner.writer),
            };
            let mut header = Vec::with_capacity(20);
            write_long(&mut header, self.buffered_rows)?;
            write_long(&mut header, data.len().try_into()?)?;
            self.sink.write(header.into()).await?;
            if !data.is_empty() {
                self.sink.write(data.into()).await?;
            }
            self.sink.write(Bytes::copy_from_slice(sync)).await?;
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
