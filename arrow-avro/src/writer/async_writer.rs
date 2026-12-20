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
/// With the `async` feature enabled, any Tokio [`AsyncWrite`] sink that is
/// [`Unpin`] and [`Send`] implements this trait. Examples include files,
/// sockets and `object_store::buffered::BufWriter`.
///
/// Implement this trait for a custom sink to take ownership of [`Bytes`]
/// or to control how [`AsyncWriter::finish`] completes the output.
///
/// Both methods can be implemented as `async fn` if their futures are [`Send`].
///
/// [`AsyncWrite`]: https://docs.rs/tokio/latest/tokio/io/trait.AsyncWrite.html
/// [`Bytes`]: https://docs.rs/bytes/latest/bytes/struct.Bytes.html
///
/// # Examples
///
/// Pass owned chunks to `BufWriter::put` and commit the upload on completion.
/// This example uses an in-memory store. Enable the `tokio` feature of
/// [`object_store`](https://docs.rs/object_store/) if you disable its default
/// features.
///
/// ```
/// use arrow_array::record_batch;
/// use arrow_avro::errors::AvroError;
/// use arrow_avro::writer::{AsyncAvroWriter, AsyncFileWriter};
/// use bytes::Bytes;
/// use object_store::buffered::BufWriter;
/// use object_store::memory::InMemory;
/// use object_store::path::Path;
/// use object_store::{ObjectStore, ObjectStoreExt};
/// use std::sync::Arc;
/// use tokio::io::AsyncWriteExt;
///
/// struct Upload(BufWriter);
///
/// impl AsyncFileWriter for Upload {
///     async fn write(&mut self, bytes: Bytes) -> Result<(), AvroError> {
///         self.0
///             .put(bytes)
///             .await
///             .map_err(|e| AvroError::External(Box::new(e)))
///     }
///
///     async fn complete(&mut self) -> Result<(), AvroError> {
///         self.0.shutdown().await?;
///         Ok(())
///     }
/// }
///
/// #[tokio::main(flavor = "current_thread")]
/// async fn main() -> Result<(), Box<dyn std::error::Error>> {
///     let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
///     let path = Path::from("events.avro");
///     let sink = Upload(BufWriter::new(Arc::clone(&store), path.clone()));
///     let batch = record_batch!(("id", Int64, [1, 2, 3]))?;
///     let schema = batch.schema_ref().as_ref().clone();
///     let mut writer = AsyncAvroWriter::new(sink, schema).await?;
///     writer.write(&batch).await?;
///     writer.flush().await?;
///     assert!(matches!(
///         store.head(&path).await,
///         Err(object_store::Error::NotFound { .. })
///     ));
///
///     writer.finish().await?;
///     assert!(store.head(&path).await?.size > 0);
///     Ok(())
/// }
/// ```
pub trait AsyncFileWriter: Send {
    /// Append the entire chunk to the output in the order received.
    ///
    /// The sink may buffer the bytes until [`complete`](Self::complete).
    /// Chunk boundaries need not coincide with Avro record or block boundaries.
    ///
    /// # Errors
    ///
    /// Return an error if the sink cannot accept the entire chunk. The writer
    /// will not retry the write, even if the sink accepted only part of it.
    fn write(&mut self, bytes: Bytes) -> impl Future<Output = Result<(), AvroError>> + Send;

    /// Flush buffered bytes and finalize the output.
    ///
    /// [`AsyncWriter::finish`] calls this method at most once. For Tokio
    /// writers it calls [`AsyncWriteExt::shutdown`].
    ///
    /// [`AsyncWriteExt::shutdown`]: https://docs.rs/tokio/latest/tokio/io/trait.AsyncWriteExt.html#method.shutdown
    ///
    /// # Errors
    ///
    /// Return an error if flushing or finalizing the output fails.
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
    /// Build an [`AsyncWriter`] for the given sink and Avro format.
    ///
    /// With the `async` feature enabled, choose [`AvroOcfFormat`] for an
    /// [`AsyncAvroWriter`] or [`AvroSoeFormat`] for an [`AsyncAvroStreamWriter`].
    /// Construction writes the file header for OCF. SOE has no file header.
    ///
    /// As with [`build`](Self::build), [`with_capacity`](Self::with_capacity)
    /// sets the initial buffer capacity for each OCF block. Each batch produces
    /// one block regardless of this setting. [`with_row_capacity`](Self::with_row_capacity)
    /// only affects [`build_encoder`](Self::build_encoder).
    ///
    /// # Errors
    ///
    /// Returns an error if the schema or format is invalid, the selected codec
    /// is disabled, compression is requested for SOE, or the header write fails.
    /// Use [`build_encoder`](Self::build_encoder) for raw Avro binary records.
    ///
    /// The writer validates the configuration before sending the header.
    /// If the header write fails or is cancelled, the sink may contain a
    /// partial header.
    ///
    /// # Examples
    ///
    /// Use a Confluent schema ID in place of the default Rabin fingerprint.
    ///
    /// ```
    /// use arrow_array::record_batch;
    /// use arrow_avro::schema::FingerprintStrategy;
    /// use arrow_avro::writer::{AsyncAvroStreamWriter, WriterBuilder};
    ///
    /// #[tokio::main(flavor = "current_thread")]
    /// async fn main() -> Result<(), arrow_avro::errors::AvroError> {
    ///     let batch = record_batch!(("id", Int32, [7]))?;
    ///     let schema = batch.schema_ref().as_ref().clone();
    ///     let mut writer: AsyncAvroStreamWriter<_> = WriterBuilder::new(schema)
    ///         .with_fingerprint_strategy(FingerprintStrategy::Id(42))
    ///         .build_async(Vec::new())
    ///         .await?;
    ///     writer.write(&batch).await?;
    ///     writer.finish().await?;
    ///
    ///     // A magic byte followed by the four-byte schema ID in big-endian order.
    ///     assert!(writer.into_inner().starts_with(&[0, 0, 0, 0, 42]));
    ///     Ok(())
    /// }
    /// ```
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

/// Writes Arrow record batches to an [`AsyncFileWriter`].
///
/// Enable the `async` feature and use [`AsyncAvroWriter`] for Object Container
/// Files (OCF) or [`AsyncAvroStreamWriter`] for Single Object Encoding (SOE).
/// Use [`WriterBuilder::build_async`] to configure the writer.
///
/// Encoding and compression run on the calling thread. Each [`write`](Self::write)
/// waits for the sink to accept the batch. Call [`finish`](Self::finish)
/// before dropping the writer or retrieving the sink with
/// [`into_inner`](Self::into_inner).
///
/// # Errors and cancellation
///
/// A schema or encoding error leaves the writer ready for another batch.
/// If a sink write or completion fails or is cancelled, the sink may have
/// received partial output. Discard that output. The writer rejects further
/// writes, flushes and attempts to finish.
///
/// # Examples
///
/// Write two batches through a buffered Tokio sink and retrieve the completed file.
///
/// ```
/// use arrow_array::record_batch;
/// use arrow_avro::writer::{AsyncAvroWriter, WriterBuilder};
/// use tokio::io::BufWriter;
///
/// #[tokio::main(flavor = "current_thread")]
/// async fn main() -> Result<(), arrow_avro::errors::AvroError> {
///     let first = record_batch!(("id", Int64, [1, 2]))?;
///     let second = record_batch!(("id", Int64, [3, 4]))?;
///     let sink = BufWriter::new(Vec::new());
///     let schema = first.schema_ref().as_ref().clone();
///     let mut writer: AsyncAvroWriter<_> = WriterBuilder::new(schema)
///         .with_capacity(64 * 1024)
///         .build_async(sink)
///         .await?;
///
///     writer.write_batches(&[&first, &second]).await?;
///     writer.finish().await?;
///     let sink = writer.into_inner();
///     assert!(sink.buffer().is_empty());
///     assert!(sink.get_ref().starts_with(b"Obj\x01"));
///     Ok(())
/// }
/// ```
#[derive(Debug)]
pub struct AsyncWriter<W, F: AvroFormat> {
    sink: W,
    inner: Writer<Vec<u8>, F>,
    state: State,
}

/// Writes an Avro Object Container File (OCF) to an asynchronous sink.
///
/// The file header contains the schema, compression codec and sync marker.
/// Each [`AsyncWriter::write`] appends one block ending with that marker.
/// Call [`AsyncWriter::finish`] to complete the sink.
///
/// # Examples
///
/// Write an uncompressed file in memory and read the batch back.
///
/// ```
/// use arrow_array::record_batch;
/// use arrow_avro::reader::ReaderBuilder;
/// use arrow_avro::writer::AsyncAvroWriter;
///
/// #[tokio::main(flavor = "current_thread")]
/// async fn main() -> Result<(), arrow_avro::errors::AvroError> {
///     let batch = record_batch!(("id", Int64, [1, 2, 3]))?;
///     let schema = batch.schema_ref().as_ref().clone();
///     let mut writer = AsyncAvroWriter::new(Vec::new(), schema).await?;
///     let marker = *writer.sync_marker().unwrap();
///     writer.write(&batch).await?;
///     writer.finish().await?;
///
///     let bytes = writer.into_inner();
///     assert!(bytes.ends_with(&marker));
///     let reader = ReaderBuilder::new().build(bytes.as_slice())?;
///     assert_eq!(reader.collect::<Result<Vec<_>, _>>()?, [batch]);
///     Ok(())
/// }
/// ```
pub type AsyncAvroWriter<W> = AsyncWriter<W, AvroOcfFormat>;

/// Writes Avro Single Object Encoding (SOE) records to an asynchronous sink.
///
/// Each record starts with a prefix that identifies its schema. The default
/// prefix contains the SOE magic bytes and the 64-bit Rabin fingerprint.
/// Use [`WriterBuilder::with_fingerprint_strategy`] and [`WriterBuilder::build_async`]
/// to select a different prefix. The reader needs the corresponding schema.
/// Call [`AsyncWriter::finish`] after writing the last batch.
///
/// # Examples
///
/// Register the writer schema and use it to decode the stream.
///
/// ```
/// use arrow_array::record_batch;
/// use arrow_avro::reader::ReaderBuilder;
/// use arrow_avro::schema::{AvroSchema, SchemaStore};
/// use arrow_avro::writer::AsyncAvroStreamWriter;
///
/// #[tokio::main(flavor = "current_thread")]
/// async fn main() -> Result<(), arrow_avro::errors::AvroError> {
///     let batch = record_batch!(("id", Int32, [Some(1), None, Some(3)]))?;
///     let schema = batch.schema_ref().as_ref().clone();
///     let mut store = SchemaStore::new();
///     store.register(AvroSchema::try_from(&schema)?)?;
///
///     let mut writer = AsyncAvroStreamWriter::new(Vec::new(), schema).await?;
///     writer.write(&batch).await?;
///     writer.finish().await?;
///     let bytes = writer.into_inner();
///
///     let mut decoder = ReaderBuilder::new()
///         .with_writer_schema_store(store)
///         .build_decoder()?;
///     assert_eq!(decoder.decode(&bytes)?, bytes.len());
///     assert_eq!(decoder.flush()?, Some(batch));
///     Ok(())
/// }
/// ```
pub type AsyncAvroStreamWriter<W> = AsyncWriter<W, AvroSoeFormat>;

impl<W: AsyncFileWriter> AsyncAvroWriter<W> {
    /// Create an uncompressed [`AsyncAvroWriter`] and send the file header to the sink.
    ///
    /// To compress blocks, use [`WriterBuilder::with_compression`] followed by
    /// [`WriterBuilder::build_async`].
    ///
    /// # Errors
    ///
    /// Returns an error if the schema is invalid or the sink rejects the header.
    pub async fn new(sink: W, schema: Schema) -> Result<Self, AvroError> {
        WriterBuilder::new(schema).build_async(sink).await
    }

    /// Return the 16-byte sync marker generated for this file.
    ///
    /// For OCF this is always `Some`. The same marker appears at the end of
    /// the header and after every data block.
    pub fn sync_marker(&self) -> Option<&[u8; 16]> {
        self.inner.sync_marker()
    }
}

impl<W: AsyncFileWriter> AsyncAvroStreamWriter<W> {
    /// Create an [`AsyncAvroStreamWriter`] with the default Rabin fingerprint prefix.
    ///
    /// Construction sends no bytes. Each [`AsyncWriter::write`] sends the
    /// prefixed records in that batch.
    ///
    /// # Errors
    ///
    /// Returns an error if the schema cannot be encoded or fingerprinted.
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

    /// Encode one record batch and send it to the sink.
    ///
    /// The batch fields must match the writer's schema. Top-level schema
    /// metadata may differ. An empty batch produces an OCF block with zero
    /// records. For SOE, an empty batch sends no bytes.
    ///
    /// # Errors
    ///
    /// Returns [`AvroError::SchemaError`] if the fields differ. A schema or
    /// encoding error sends no bytes from this batch, so you can correct the
    /// batch and try again.
    ///
    /// Returns an error if the writer is no longer open or the sink fails.
    /// A failed or cancelled sink write leaves the writer unusable.
    pub async fn write(&mut self, batch: &RecordBatch) -> Result<(), AvroError> {
        self.ensure_open()?;
        if let Err(err) = self.inner.write(batch) {
            // SOE encoding can fail after writing part of a record.
            self.inner.writer = Vec::new();
            return Err(err);
        }
        self.flush().await
    }

    /// Write each batch in order using [`write`](Self::write).
    ///
    /// # Errors
    ///
    /// Returns an error if the writer is no longer open or a write fails.
    /// Stops at the first error and leaves earlier batches in the sink.
    pub async fn write_batches(&mut self, batches: &[&RecordBatch]) -> Result<(), AvroError> {
        self.ensure_open()?;
        for batch in batches {
            self.write(batch).await?;
        }
        Ok(())
    }

    /// Send any staged bytes to the sink.
    ///
    /// Each successful [`write`](Self::write) already sends its entire batch.
    /// Calling `flush` afterwards leaves the sink's own buffers untouched.
    /// Call [`finish`](Self::finish) to flush the sink and finalize the output.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer has finished or a sink operation failed
    /// or was cancelled.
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

    /// Finalize the output by calling [`AsyncFileWriter::complete`].
    ///
    /// This shuts down Tokio writers and can commit a multipart upload.
    /// After success, repeated calls return `Ok(())` without completing the
    /// sink again. Further writes and flushes return an error.
    ///
    /// # Errors
    ///
    /// Returns an error if completion fails or a previous sink operation
    /// failed or was cancelled. Failed or cancelled completion cannot be retried.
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

    /// Consume the writer and return the underlying sink.
    ///
    /// Call [`finish`](Self::finish) first to ensure the sink has finalized the output.
    /// Neither `into_inner` nor dropping the writer calls [`AsyncFileWriter::complete`].
    pub fn into_inner(self) -> W {
        self.sink
    }
}
