// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::format::{AvroFormat, AvroOcfFormat, AvroSoeFormat};
use super::{Writer, WriterBuilder};
use crate::compression::CompressionCodec;
use crate::errors::AvroError;
use arrow_array::RecordBatch;
use arrow_schema::Schema;
use bytes::Bytes;
use std::mem;
use tokio::io::{AsyncWrite, AsyncWriteExt};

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
    /// As with [`Self::build`], [`Self::with_capacity`] sets the initial capacity
    /// of the OCF encoding buffer. [`Self::with_row_capacity`] only applies to
    /// [`Self::build_encoder`].
    pub async fn build_async<W, F>(self, sink: W) -> Result<AsyncWriter<W, F>, AvroError>
    where
        W: AsyncFileWriter,
        F: AvroFormat,
    {
        let inner = self.build::<_, F>(Vec::new())?;
        if let Some(codec) = inner.compression
            && inner.format.sync_marker().is_some()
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
        let mut writer = AsyncWriter {
            sink,
            inner,
            state: State::Open,
        };
        writer.flush().await?;
        Ok(writer)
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
/// Each write sends one OCF block or a batch of SOE records to the sink.
/// Encoding and compression run on the calling thread.
///
/// Call [`finish`](Self::finish) to complete the sink. If a sink operation
/// fails or is cancelled, discard the output as it may be incomplete.
#[derive(Debug)]
pub struct AsyncWriter<W, F: AvroFormat> {
    sink: W,
    inner: Writer<Vec<u8>, F>,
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

    /// Encode one batch and send it to the sink.
    ///
    /// A schema or encoding error leaves the writer ready for another batch.
    pub async fn write(&mut self, batch: &RecordBatch) -> Result<(), AvroError> {
        self.ensure_open()?;
        if let Err(err) = self.inner.write(batch) {
            // SOE encoding can fail after writing part of a record.
            self.inner.writer = Vec::new();
            return Err(err);
        }
        self.flush().await
    }

    /// Write the batches in order, stopping at the first error.
    pub async fn write_batches(&mut self, batches: &[&RecordBatch]) -> Result<(), AvroError> {
        self.ensure_open()?;
        for batch in batches {
            self.write(batch).await?;
        }
        Ok(())
    }

    /// Send any staged bytes to the sink.
    ///
    /// Each [`write`](Self::write) sends its batch immediately, so there is no
    /// pending data to flush. Call [`finish`](Self::finish) to complete the sink.
    pub async fn flush(&mut self) -> Result<(), AvroError> {
        self.ensure_open()?;
        if !self.inner.writer.is_empty() {
            // A cancelled write may have already sent part of the batch.
            self.state = State::Failed;
            self.sink
                .write(mem::take(&mut self.inner.writer).into())
                .await?;
            self.state = State::Open;
        }
        Ok(())
    }

    /// Complete the sink once, shutting down Tokio writers.
    ///
    /// Subsequent calls to `finish` succeed without repeating the operation.
    /// Further writes return an error.
    pub async fn finish(&mut self) -> Result<(), AvroError> {
        if matches!(self.state, State::Finished) {
            return Ok(());
        }
        self.ensure_open()?;
        self.state = State::Failed;
        self.sink.complete().await?;
        self.state = State::Finished;
        Ok(())
    }

    /// Return the underlying sink without calling [`Self::finish`].
    pub fn into_inner(self) -> W {
        self.sink
    }
}
