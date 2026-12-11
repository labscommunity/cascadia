//! Byte-stream (TCP or Unix domain socket) activation tensor relay between
//! pipeline stages.
//!
//! Wire format (big-endian, identical to `cascadia/worker/transport.py`):
//!
//! ```text
//! [4B payload_len] [4B dtype_code] [4B dim0] [4B dim1] [4B dim2]
//! [payload_len bytes raw row-major data]
//! ```
//!
//! dtype codes: `0=f32`, `1=f16`, `2=i8`, `3=i32`, `4=i64`.
//!
//! Tensors up to 3D supported. Lower-rank tensors are wire-padded with
//! leading-1 dimensions; receiver returns the wire-encoded shape.
//!
//! This is intentionally simple — raw byte streams, point-to-point. It is
//! the data plane between adjacent pipeline stages. Two stream flavors
//! carry the identical wire format:
//!
//! * **TCP** (the default) — cross-host pipeline stages.
//! * **Unix domain sockets** (`unix:/path/to.sock`, Unix only, #17) —
//!   in-host stages (e.g. iGPU stage 0 → dGPU stage 1 on one box), which
//!   skip the loopback TCP stack on every Forward/Reset/Token frame.

use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, Instant};

use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
#[cfg(unix)]
use tokio::net::{UnixListener, UnixStream};
use tracing::{info, warn};

mod activation_codec;
pub use activation_codec::{
    activation_compression, set_activation_compression, ActivationCompression, HAD128_BLOCK,
    HAD128_BLOCK_BYTES, MIN_PREFILL_SEQ_LEN,
};

/// Tune an inter-rank pipeline socket: TCP_NODELAY (activations are latency-
/// sensitive) plus TCP keepalive. These sockets sit idle between requests and,
/// on a relayed tailnet, are carried over DERP — whose idle timeout drops quiet
/// connections, surfaced as WSAECONNABORTED (os error 10053) on the next send,
/// which breaks the whole pipeline until a restart. Keepalive emits probe
/// traffic during idle so the relay path stays warm. Best-effort: option
/// failures are ignored, never fatal.
fn tune_pipeline_socket(sock: &TcpStream) {
    sock.set_nodelay(true).ok();
    let ka = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(15));
    let _ = socket2::SockRef::from(sock).set_tcp_keepalive(&ka);
}

/// Issue #76: a byte stream supplied by an embedder instead of a socket this
/// crate dialed or accepted (encrypted p2p stream, in-process pipe, ...).
/// Implemented automatically for every `AsyncRead + AsyncWrite + Send + Unpin`
/// type.
///
/// # Contract for injected streams
///
/// A stream handed to [`ActivationServer::from_stream`],
/// [`ActivationClient::from_stream`] or `attach` must:
///
/// 1. arrive connected and ready (no readiness wait or retry is done);
/// 2. be cancel-safe for reads: dropping a pending `read` must not lose
///    bytes - anything read from the underlying transport stays in the
///    stream object, not in the dropped future (true for tokio
///    `TcpStream`/`UnixStream`, `BufReader`, `duplex`, tokio-rustls and
///    `tokio_util::compat` adapters; recombined `tokio::io::split` halves are
///    fine because a handle is never read and written concurrently);
/// 3. surface death promptly on every operation - `read`, `write`, `flush`
///    and `shutdown` return EOF or an error when the outer transport dies.
///    The transport waits at most 2 s for `shutdown`, then drops the stream;
/// 4. be byte-transparent and in order;
/// 5. be fresh: never a stream that already carried frames for this engine;
/// 6. avoid Nagle-style coalescing: token frames are small and
///    latency-bound. For a `TcpStream` call `set_nodelay(true)` before
///    handing it over.
///
/// The embedder must:
///
/// 1. tune and supervise the stream itself. The transport applies NO tuning
///    and NO keepalive to an injected stream (unlike its own TCP sockets), so
///    a peer that dies silently is caught only by the frame-start idle
///    ceiling ([`DEFAULT_FRAME_IDLE_CEILING`], 900 s, unless configured)
///    unless the embedder detects it first;
/// 2. watch its own end of every stream: there is no link-death callback.
///    If the engine drops or shuts down its end (the embedder's end sees EOF
///    or a write error), treat that link as dead and re-attach it; a
///    dist_spec worker drops both of its links together;
/// 3. close or drop its own end of every stream being replaced before
///    re-attaching, so any engine operation still blocked on the old stream
///    returns promptly.
///
/// An I/O error of a kind the transport does not recognise as a dead link
/// (an opaque p2p stream may report peer death as `Other` or a custom kind)
/// surfaces as [`TransportError::StreamFailed`], which is always
/// connection-fatal.
///
/// # Adapting other stream types
///
/// * `futures-io` `AsyncRead`/`AsyncWrite` (e.g. libp2p, async-std): wrap
///   with `tokio_util::compat` (`.compat()`).
/// * Separate send/recv halves (e.g. a QUIC bidirectional stream): combine
///   them with `tokio::io::join(recv, send)`.
/// * `!Unpin` streams: `Box::pin(stream)`.
/// * Message-oriented transports (WebSocket, datagram channels): wrap in an
///   adapter that exposes the messages as one byte-ordered
///   `AsyncRead`/`AsyncWrite`, or bridge through a `tokio::io::duplex` pair
///   with a pump task.
///
/// # `Sync`
///
/// The trait does not require `Sync`, so that embedder stream types which are
/// `Send` but not `Sync` qualify. Consequently [`ByteStream`], and every
/// [`ActivationServer`]/[`ActivationClient`] (they may hold one), is `!Sync`:
/// share a handle across tasks through an `Arc<tokio::sync::Mutex<..>>`, not
/// a bare `Arc`.
pub trait InjectedStream: AsyncRead + AsyncWrite + Send + Unpin {}
impl<T: AsyncRead + AsyncWrite + Send + Unpin> InjectedStream for T {}

/// A boxed [`InjectedStream`], as passed to `from_stream` / `attach`.
/// `!Sync` (see [`InjectedStream`]).
pub type ByteStream = Box<dyn InjectedStream>;

/// Issue #76: swap a fresh stream into a server shared as
/// `Arc<tokio::sync::Mutex<ActivationServer>>`, in place.
///
/// This locks the EXISTING mutex and calls [`ActivationServer::attach`]; it
/// never replaces the `Arc`. Engines hand clones of that `Arc` to request
/// state, detached send tasks and the KV plane; a fresh `Arc` would leave
/// those clones on the dead stream while the engine used the new one, so the
/// swap must happen inside the one mutex every holder shares. `lock().await`
/// waits for any in-flight operation on the old stream; because the embedder
/// closed its end of that stream before re-attaching (see [`InjectedStream`]),
/// that operation fails and releases the lock promptly.
pub async fn attach_server(
    handle: &std::sync::Arc<tokio::sync::Mutex<ActivationServer>>,
    stream: ByteStream,
) {
    handle.lock().await.attach(stream);
}

/// Issue #76: the [`ActivationClient`] counterpart of [`attach_server`] (same
/// in-place, never-replace-the-`Arc` semantics).
pub async fn attach_client(
    handle: &std::sync::Arc<tokio::sync::Mutex<ActivationClient>>,
    stream: ByteStream,
) {
    handle.lock().await.attach(stream);
}

/// A connected pipeline byte stream: TCP (cross-host), a Unix domain
/// socket (in-host, #17), or an embedder-supplied stream (#76). All carry
/// the identical length-prefixed wire format; every frame helper in this
/// crate is generic over `AsyncRead`/`AsyncWrite`, so the arms share one
/// code path.
///
/// `#[non_exhaustive]`: more stream flavors may be added.
#[non_exhaustive]
pub enum ActivationStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
    /// Issue #76: see [`InjectedStream`] for the contract.
    Injected(ByteStream),
}

impl std::fmt::Debug for ActivationStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ActivationStream::Tcp(s) => f.debug_tuple("Tcp").field(s).finish(),
            #[cfg(unix)]
            ActivationStream::Unix(s) => f.debug_tuple("Unix").field(s).finish(),
            ActivationStream::Injected(_) => f.write_str("Injected(..)"),
        }
    }
}

impl ActivationStream {
    /// Apply the per-flavor socket tuning: TCP gets NODELAY + keepalive
    /// (see [`tune_pipeline_socket`]); UDS gets enlarged kernel buffers —
    /// AF_UNIX defaults are tiny on macOS (~8 KiB) which throttles MB-class
    /// prefill/logits frames well below loopback TCP. Nagle/keepalive don't
    /// apply to UDS (no coalescing, and the kernel never drops an idle
    /// local socket). Best-effort: option failures are ignored, never
    /// fatal.
    fn tune(&self) {
        match self {
            ActivationStream::Tcp(s) => tune_pipeline_socket(s),
            #[cfg(unix)]
            ActivationStream::Unix(s) => {
                let sock = socket2::SockRef::from(s);
                let _ = sock.set_send_buffer_size(1024 * 1024);
                let _ = sock.set_recv_buffer_size(1024 * 1024);
            }
            // An injected stream is the embedder's to tune.
            ActivationStream::Injected(_) => {}
        }
    }

    /// Graceful write-side shutdown (best-effort, all flavors). Only an injected
    /// stream is bounded ([`INJECTED_SHUTDOWN_TIMEOUT`]): a socket shutdown
    /// does not wait for the peer.
    async fn shutdown(&mut self) -> io::Result<()> {
        match self {
            ActivationStream::Tcp(s) => s.shutdown().await,
            #[cfg(unix)]
            ActivationStream::Unix(s) => s.shutdown().await,
            // Callers hold the transport and engine locks, and drop the stream next.
            ActivationStream::Injected(s) => {
                tokio::time::timeout(INJECTED_SHUTDOWN_TIMEOUT, s.shutdown())
                    .await
                    .unwrap_or_else(|_| Err(io::ErrorKind::TimedOut.into()))
            }
        }
    }

    /// Wait until at least one byte of the next frame is readable, without
    /// consuming it (`Err(SocketClosed)` on EOF). Cancel-safe — a relay can
    /// `select!` this against another socket's readiness and then read the
    /// frame under the normal calls. TCP peeks through tokio; a Unix socket
    /// has no async peek in tokio, so it waits for readiness and peeks under
    /// `try_io` (socket2 `MSG_PEEK`), which also clears a spurious wake-up.
    pub async fn wait_readable(&mut self) -> TransportResult<()> {
        match self {
            ActivationStream::Tcp(s) => {
                let mut b = [0u8; 1];
                loop {
                    match s.peek(&mut b).await {
                        Ok(0) => return Err(TransportError::SocketClosed),
                        Ok(_) => return Ok(()),
                        Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
            #[cfg(unix)]
            ActivationStream::Unix(s) => loop {
                s.readable().await?;
                let peeked = s.try_io(tokio::io::Interest::READABLE, || {
                    let mut b = [std::mem::MaybeUninit::<u8>::uninit(); 1];
                    socket2::SockRef::from(&*s).peek(&mut b)
                });
                match peeked {
                    Ok(0) => return Err(TransportError::SocketClosed),
                    Ok(_) => return Ok(()),
                    Err(e) if e.kind() == io::ErrorKind::WouldBlock => continue,
                    Err(e) => return Err(e.into()),
                }
            },
            // A plain `AsyncRead` cannot be peeked without consuming a byte.
            ActivationStream::Injected(_) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "readiness wait is not supported on an injected stream",
            )
            .into()),
        }
    }
}

impl AsyncRead for ActivationStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            ActivationStream::Tcp(s) => Pin::new(s).poll_read(cx, buf),
            #[cfg(unix)]
            ActivationStream::Unix(s) => Pin::new(s).poll_read(cx, buf),
            ActivationStream::Injected(s) => Pin::new(s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for ActivationStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            ActivationStream::Tcp(s) => Pin::new(s).poll_write(cx, buf),
            #[cfg(unix)]
            ActivationStream::Unix(s) => Pin::new(s).poll_write(cx, buf),
            ActivationStream::Injected(s) => Pin::new(s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            ActivationStream::Tcp(s) => Pin::new(s).poll_flush(cx),
            #[cfg(unix)]
            ActivationStream::Unix(s) => Pin::new(s).poll_flush(cx),
            ActivationStream::Injected(s) => Pin::new(s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            ActivationStream::Tcp(s) => Pin::new(s).poll_shutdown(cx),
            #[cfg(unix)]
            ActivationStream::Unix(s) => Pin::new(s).poll_shutdown(cx),
            ActivationStream::Injected(s) => Pin::new(s).poll_shutdown(cx),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            ActivationStream::Tcp(s) => Pin::new(s).poll_write_vectored(cx, bufs),
            #[cfg(unix)]
            ActivationStream::Unix(s) => Pin::new(s).poll_write_vectored(cx, bufs),
            ActivationStream::Injected(s) => Pin::new(s).poll_write_vectored(cx, bufs),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            ActivationStream::Tcp(s) => s.is_write_vectored(),
            #[cfg(unix)]
            ActivationStream::Unix(s) => s.is_write_vectored(),
            ActivationStream::Injected(s) => s.is_write_vectored(),
        }
    }
}

/// The listening side of [`ActivationStream`].
#[derive(Debug)]
enum ActivationListener {
    Tcp(TcpListener),
    #[cfg(unix)]
    Unix(UnixListener),
}

pub const HEADER_SIZE: usize = 20;
pub const MAX_RANK: usize = 3;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Limit for the `shutdown` of an injected stream. Such a stream may have to
/// write pending bytes first, which never completes if the peer does not read.
const INJECTED_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum tensor payload accepted on the wire. Caps the worst-case
/// allocation when reading a length-prefixed tensor from an untrusted
/// peer. 256 MiB is far above any legitimate hidden-state shard for
/// the model sizes we run (Llama 3.1 8B INT4 ⇒ logits f16
/// `4 * 128k * 2 = 1 MiB`; 70B-class hidden states even at very long
/// sequence lengths fit well under 256 MiB).
pub const MAX_TENSOR_BYTES: usize = 256 * 1024 * 1024;

/// Maximum bytes accepted by [`ActivationServer::recv_raw`] /
/// [`ActivationClient::recv_raw`] in a single call. The dist-spec
/// frame protocol uses recv_raw for control bytes (4 or 8 bytes); a
/// generous cap here defends against a peer claiming to send a
/// gigabyte of "control bytes".
pub const MAX_RAW_BYTES: usize = 64 * 1024;

/// Where a pipeline endpoint lives: a TCP `host:port`, or a Unix domain
/// socket path (in-host stages, #17). The wire format on top is identical.
///
/// Recognized string forms (see [`FromStr`]):
/// * `unix:/tmp/cascadia-stage-1.sock` — explicit UDS
/// * `/tmp/cascadia-stage-1.sock` — absolute path (UDS)
/// * `stage-1.sock` — `.sock` suffix (UDS)
/// * `127.0.0.1:9100` / `cascadia-matias-03:9100` — TCP (existing)
///
/// At the `(host, port)` seams the codebase already has everywhere
/// (`PeerEndpoint`, `configure_listen`, the transport constructors), a UDS
/// address travels as `host = "unix:/path"` (or a bare path) with the port
/// ignored — see [`TransportAddr::from_host_port`]. No struct or wire
/// schema changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransportAddr {
    Tcp { host: String, port: u16 },
    Unix(PathBuf),
}

impl TransportAddr {
    /// Classify the `(host, port)` pair the existing plumbing carries.
    /// `unix:`-prefixed, absolute-path, or `.sock`-suffixed hosts are UDS
    /// (the port is ignored); anything else is TCP, byte-for-byte the
    /// historical behavior.
    ///
    /// Infallible for the existing constructor seams: a bare `unix:` yields
    /// an empty path that [`check`](Self::check) rejects at bind/connect.
    pub fn from_host_port(host: &str, port: u16) -> Self {
        match unix_path(host) {
            Some(path) => TransportAddr::Unix(PathBuf::from(path)),
            None => TransportAddr::Tcp {
                host: host.to_string(),
                port,
            },
        }
    }

    pub fn is_unix(&self) -> bool {
        matches!(self, TransportAddr::Unix(_))
    }

    /// True when the address never leaves this host: a Unix socket, or TCP to `localhost` or a
    /// loopback IP. Prefill activation compression is skipped on such links (no bandwidth to save).
    pub fn is_in_host(&self) -> bool {
        match self {
            TransportAddr::Unix(_) => true,
            TransportAddr::Tcp { host, .. } => is_loopback_host(host),
        }
    }

    /// Reject an address [`from_host_port`](Self::from_host_port) accepts
    /// but no socket can use: an empty unix path (`unix:`). Without this a
    /// client would retry the ENOENT for its whole connect timeout.
    pub fn check(&self) -> TransportResult<()> {
        match self {
            TransportAddr::Unix(path) if path.as_os_str().is_empty() => {
                Err(TransportError::InvalidAddr(self.to_string()))
            }
            _ => Ok(()),
        }
    }
}

/// `localhost` or a loopback IP literal (`127.0.0.0/8`, `::1`, optionally `[::1]`).
fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// The single unix-vs-TCP classification rule (#17): `unix:`-prefixed,
/// absolute-path, or `.sock`-suffixed strings are UDS. Returns the path
/// (empty for a bare `unix:`), or `None` for TCP.
fn unix_path(s: &str) -> Option<&str> {
    if let Some(path) = s.strip_prefix("unix:") {
        Some(path)
    } else if s.starts_with('/') || s.ends_with(".sock") {
        Some(s)
    } else {
        None
    }
}

impl std::str::FromStr for TransportAddr {
    type Err = TransportError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(path) = unix_path(s) {
            if path.is_empty() {
                return Err(TransportError::InvalidAddr(s.to_string()));
            }
            return Ok(TransportAddr::Unix(PathBuf::from(path)));
        }
        let (host, port) = s
            .rsplit_once(':')
            .ok_or_else(|| TransportError::InvalidAddr(s.to_string()))?;
        let port = port
            .parse::<u16>()
            .map_err(|_| TransportError::InvalidAddr(s.to_string()))?;
        Ok(TransportAddr::Tcp {
            host: host.to_string(),
            port,
        })
    }
}

impl std::fmt::Display for TransportAddr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransportAddr::Tcp { host, port } => write!(f, "{host}:{port}"),
            TransportAddr::Unix(path) => write!(f, "unix:{}", path.display()),
        }
    }
}

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TransportError {
    #[error("socket closed during recv")]
    SocketClosed,

    #[error("invalid transport address: {0:?} (expected host:port or unix:/path.sock)")]
    InvalidAddr(String),

    #[error("unix domain sockets are not supported on this platform: {0}")]
    UnixUnsupported(String),

    #[error("refusing to unlink non-socket file at unix socket path: {0}")]
    NotASocketFile(String),

    #[error("tensor rank > {MAX_RANK} not supported (got {0} dims)")]
    RankTooHigh(usize),

    #[error("payload size {0} exceeds MAX_TENSOR_BYTES ({})", MAX_TENSOR_BYTES)]
    PayloadTooLarge(u64),

    #[error("recv_raw size {0} exceeds MAX_RAW_BYTES ({})", MAX_RAW_BYTES)]
    RawSizeTooLarge(usize),

    #[error(
        "malformed frame header: payload {payload_len} bytes, shape {shape:?}, dtype {dtype_code}"
    )]
    MalformedFrame {
        payload_len: u32,
        shape: [u32; 3],
        dtype_code: u32,
    },

    #[error("io error: {0}")]
    Io(#[from] io::Error),

    #[error("connect timed out after {0:?}")]
    ConnectTimeout(Duration),

    #[error("server not started; call start() before accept()")]
    NotStarted,

    #[error("not connected; call connect()/accept() first")]
    NotConnected,

    /// Frame-start idle ceiling fired: the peer is connected but silent
    /// (black-holed). Connection-fatal — the server/client wrappers drop
    /// the socket so a frame the peer sends later can never be read into
    /// a different request; subsequent calls fail fast with
    /// [`Self::NotConnected`].
    #[error("frame-start idle ceiling hit after {0:?}; connection dropped (black-holed peer?)")]
    FrameIdleCeiling(Duration),

    /// A BOUNDED frame-start wait elapsed with ZERO bytes consumed (used by the
    /// active-response recv, e.g. the head/middle awaiting a generation's token).
    /// Unlike [`Self::FrameIdleCeiling`] this is NON-fatal and retryable: no
    /// partial frame was read, so the socket stays aligned + usable — the caller
    /// re-issues the recv on the next step. Lets an ORPHANED token-wait (its
    /// chain re-formed under it) release the engine lock without dropping the
    /// once-dialed downstream socket the engine cannot re-dial. See
    /// [`ActivationClient::recv_token`].
    ///
    /// The late frame this admits is handled a layer up: the ov-runtime stamps
    /// a per-hop sequence number on each activation and the neighbour echoes it
    /// on the token, so a token belonging to an abandoned generation is
    /// discarded rather than read as the next one's. That guard is what makes
    /// keeping the socket safe here — see `recv_error_is_connection_fatal`.
    #[error("frame-start wait timed out after {0:?} with no bytes (retryable)")]
    FrameStartTimeout(Duration),

    /// An injected stream failed with an I/O error kind outside the set the
    /// transport recognises as a dead link (an opaque p2p stream may report
    /// peer death as `Other` or a custom kind). Always connection-fatal. The
    /// message deliberately contains "connection aborted" so engines that
    /// flatten transport errors to strings classify it as fatal too.
    #[error("connection aborted (injected stream): {0}")]
    StreamFailed(io::Error),
}

pub type TransportResult<T> = Result<T, TransportError>;

/// dtype codes — wire-compatible with the Python `DTYPE_MAP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    I8 = 2,
    I32 = 3,
    I64 = 4,
}

impl DType {
    pub fn from_code(code: u32) -> Self {
        match code {
            1 => Self::F16,
            2 => Self::I8,
            3 => Self::I32,
            4 => Self::I64,
            _ => Self::F32,
        }
    }
    pub fn bytes_per_element(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 => 2,
            Self::I8 => 1,
            Self::I64 => 8,
        }
    }
}

/// A 3-D tensor (lower ranks are padded with leading-1 dims on the wire).
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: [u32; MAX_RANK],
    /// Row-major raw bytes; length = product(shape) * dtype.bytes_per_element().
    pub data: Vec<u8>,
}

impl Tensor {
    pub fn new(dtype: DType, shape: [u32; MAX_RANK], data: Vec<u8>) -> Self {
        Self { dtype, shape, data }
    }

    pub fn from_2d(dtype: DType, rows: u32, cols: u32, data: Vec<u8>) -> Self {
        Self::new(dtype, [1, rows, cols], data)
    }

    /// Element count using checked multiplication. Returns `None` if
    /// the shape product would overflow `u64` (defense against
    /// adversarially-large shape headers).
    pub fn elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |acc, d| acc.checked_mul(*d as u64))
    }
}

/// Timing + bytes for a single send or recv.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransferStats {
    pub elapsed_ms: f64,
    pub bytes: usize,
}

/// Slowest transfer tolerated, so a peer moving a byte per wait can't hold a stage forever.
const MIN_TRANSFER_BYTES_PER_SEC: u64 = 64 * 1024;

/// Bounds one transfer by progress and by total time: it fails after `idle` without a byte, or once
/// it has taken longer than its size needs at [`MIN_TRANSFER_BYTES_PER_SEC`] (at least `idle`),
/// capped at `idle * PREFILL_REPLY_TIMEOUT_FACTOR` so a large declared size can't hold a stage.
struct TransferDeadline {
    idle: Duration,
    started: Instant,
    ceiling: Duration,
    len: usize,
}

impl TransferDeadline {
    fn new(len: usize, idle: Duration) -> Self {
        Self {
            idle,
            started: Instant::now(),
            ceiling: idle
                .max(Duration::from_secs(len as u64 / MIN_TRANSFER_BYTES_PER_SEC))
                .min(idle.saturating_mul(PREFILL_REPLY_TIMEOUT_FACTOR)),
            len,
        }
    }

    fn next_wait(&self) -> Duration {
        self.idle
            .min(self.ceiling.saturating_sub(self.started.elapsed()))
    }

    fn timed_out(&self, what: &str, done: usize) -> TransportError {
        TransportError::Io(io::Error::new(
            io::ErrorKind::TimedOut,
            format!(
                "{what} timed out: {done} of {} bytes after {:?} (idle limit {:?})",
                self.len,
                self.started.elapsed(),
                self.idle
            ),
        ))
    }
}

/// How long a send may make no progress. A peer computing a prefill isn't reading, so a healthy
/// peer can stall a large frame as long as a prefill reply may take: the same budget applies.
fn send_idle_timeout() -> Duration {
    recv_timeout().saturating_mul(PREFILL_REPLY_TIMEOUT_FACTOR)
}

async fn write_with_progress<W: AsyncWrite + Unpin>(
    sock: &mut W,
    data: &[u8],
    deadline: &TransferDeadline,
) -> TransportResult<()> {
    let mut written = 0;
    while written < data.len() {
        match tokio::time::timeout(deadline.next_wait(), sock.write(&data[written..])).await {
            Ok(Ok(0)) => return Err(TransportError::Io(io::ErrorKind::WriteZero.into())),
            Ok(Ok(n)) => written += n,
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => return Err(deadline.timed_out("send", written)),
        }
    }
    Ok(())
}

async fn flush_with_progress<W: AsyncWrite + Unpin>(
    sock: &mut W,
    deadline: &TransferDeadline,
) -> TransportResult<()> {
    match tokio::time::timeout(deadline.next_wait(), sock.flush()).await {
        Ok(res) => Ok(res?),
        Err(_) => Err(deadline.timed_out("flush", deadline.len)),
    }
}

async fn send_raw_bytes<W: AsyncWrite + Unpin>(sock: &mut W, bytes: &[u8]) -> TransportResult<()> {
    let deadline = TransferDeadline::new(bytes.len(), send_idle_timeout());
    write_with_progress(sock, bytes, &deadline).await?;
    flush_with_progress(sock, &deadline).await?;
    cascadia_metrics::TRANSPORT_SENT_BYTES_TOTAL
        .with_label_values(&["raw"])
        .inc_by(bytes.len() as u64);
    Ok(())
}

/// Send a tensor raw over a connected stream (never lossily compressed).
pub async fn send_tensor<W: AsyncWrite + Unpin>(
    sock: &mut W,
    tensor: &Tensor,
) -> TransportResult<TransferStats> {
    send_tensor_within(sock, tensor, send_idle_timeout(), false).await
}

/// Send an inter-stage hidden-state tensor, applying opt-in prefill-only `int8_rot_had128`
/// compression when `activation_compression() == Int8RotHad128` and the tensor is an eligible
/// prefill hidden state (`[1, S >= 64, H % 128 == 0]`, `F16` or `F32`). Decode (`S = 1`) and
/// ineligible tensors travel raw without touching env/codec state.
///
/// Only call this for hidden-state activations — never for KV frames, logits, or control tensors.
pub async fn send_prefill_hidden<W: AsyncWrite + Unpin>(
    sock: &mut W,
    tensor: &Tensor,
) -> TransportResult<TransferStats> {
    send_tensor_within(sock, tensor, send_idle_timeout(), true).await
}

async fn send_tensor_within<W: AsyncWrite + Unpin>(
    sock: &mut W,
    tensor: &Tensor,
    idle: Duration,
    allow_prefill_compression: bool,
) -> TransportResult<TransferStats> {
    send_tensor_within_capped(
        sock,
        tensor,
        idle,
        allow_prefill_compression,
        MAX_TENSOR_BYTES,
    )
    .await
}

/// [`send_tensor`] with the payload cap as a parameter, so tests can exercise
/// the refusal without a 256 MiB allocation.
async fn send_tensor_capped<W: AsyncWrite + Unpin>(
    sock: &mut W,
    tensor: &Tensor,
    max_payload: usize,
) -> TransportResult<TransferStats> {
    send_tensor_within_capped(sock, tensor, send_idle_timeout(), false, max_payload).await
}

async fn send_tensor_within_capped<W: AsyncWrite + Unpin>(
    sock: &mut W,
    tensor: &Tensor,
    idle: Duration,
    allow_prefill_compression: bool,
    max_payload: usize,
) -> TransportResult<TransferStats> {
    let start = Instant::now();
    // Check shape/dtype eligibility BEFORE reading compression mode so decode (S=1) and
    // non-prefill sends skip immediately without touching env/atomics.
    let encoded: Option<(u32, Vec<u8>)> = if allow_prefill_compression
        && activation_codec::expected_compressed_lengths(tensor.dtype, tensor.shape).is_some()
        && activation_compression() == ActivationCompression::Int8RotHad128
    {
        let dtype = tensor.dtype;
        let shape = tensor.shape;
        let raw = tensor.data.clone();
        tokio::task::spawn_blocking(move || activation_codec::try_encode(dtype, shape, &raw))
            .await
            .ok()
            .flatten()
    } else {
        None
    };
    let (wire_dtype_code, wire_payload): (u32, &[u8]) = match &encoded {
        Some((code, bytes)) => (*code, bytes.as_slice()),
        None => (tensor.dtype as u32, tensor.data.as_slice()),
    };
    // Refuse before writing anything. The receiver checks the same cap once
    // it has read the header and then drops the connection, so without this
    // check the link would be lost and the body (over the cap, so over
    // 256 MiB on a real link) written into it for nothing. Refusing first
    // writes nothing, so a bare-tensor message's link stays usable for the
    // caller's fallback. (Past `u32::MAX` the length prefix would wrap; the
    // receiver catches that as a malformed frame, since the length no
    // longer matches the shape.)
    if wire_payload.len() > max_payload {
        return Err(TransportError::PayloadTooLarge(wire_payload.len() as u64));
    }

    let deadline = TransferDeadline::new(HEADER_SIZE + wire_payload.len(), idle);
    let mut header = [0u8; HEADER_SIZE];
    header[0..4].copy_from_slice(&(wire_payload.len() as u32).to_be_bytes());
    header[4..8].copy_from_slice(&wire_dtype_code.to_be_bytes());
    header[8..12].copy_from_slice(&tensor.shape[0].to_be_bytes());
    header[12..16].copy_from_slice(&tensor.shape[1].to_be_bytes());
    header[16..20].copy_from_slice(&tensor.shape[2].to_be_bytes());

    write_with_progress(sock, &header, &deadline).await?;
    // Large single bursts (~750 KB hidden frames at 70B scale) were observed
    // to intermittently vanish inside DERP-relayed tailscale paths while the
    // 20-byte header and ≤500 KB frames always arrived (2026-07-19 fleet
    // debugging, hop-by-hop traced). Pace big payloads into bounded bursts
    // with explicit flushes; harmless on healthy paths (same total bytes,
    // one extra flush per 256 KB). Opt out with CASCADIA_SEND_BURST_BYTES=0.
    let burst = send_burst_bytes();
    if burst == 0 || wire_payload.len() <= burst {
        write_with_progress(sock, wire_payload, &deadline).await?;
    } else {
        // No sleep after the FINAL part, and the receiver's minimum-rate
        // limit still applies: total pacing delay must stay far
        // below recv_timeout (burst is clamped >= 64 KiB so a 256 MiB
        // frame adds at most ~8 s of sleeps).
        let mut parts = wire_payload.chunks(burst).peekable();
        while let Some(part) = parts.next() {
            write_with_progress(sock, part, &deadline).await?;
            flush_with_progress(sock, &deadline).await?;
            if parts.peek().is_some() {
                tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            }
        }
    }
    flush_with_progress(sock, &deadline).await?;

    let elapsed = start.elapsed();
    cascadia_metrics::TRANSPORT_SEND_SECONDS.observe(elapsed.as_secs_f64());
    cascadia_metrics::TRANSPORT_SENT_BYTES_TOTAL
        .with_label_values(&["tensor"])
        .inc_by((HEADER_SIZE + wire_payload.len()) as u64);

    Ok(TransferStats {
        elapsed_ms: elapsed.as_secs_f64() * 1000.0,
        bytes: HEADER_SIZE + wire_payload.len(),
    })
}

/// Payload burst size for paced sends (bytes). Env-tunable via
/// CASCADIA_SEND_BURST_BYTES; default 0 = pacing OFF (it did not resolve the
/// observed DERP frame loss — kept as an experiment knob). The knob is
/// process-wide: if set, it also paces Unix-socket links, so leave it unset
/// for in-host UDS chains (it is a DERP/relay-path workaround).
fn send_burst_bytes() -> usize {
    use std::sync::OnceLock;
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| parse_send_burst(std::env::var("CASCADIA_SEND_BURST_BYTES").ok().as_deref()))
}

/// Parse the CASCADIA_SEND_BURST_BYTES knob. Unset or `0` → pacing OFF; a value
/// below the 64 KiB floor is clamped UP to 64 KiB (so a 256 MiB frame can't turn
/// into millions of 2 ms sleeps and blow the receiver's minimum-rate limit);
/// anything at/above the floor is used verbatim. Both a set-but-unparseable
/// value (`256k`, a trailing space, …) AND a silently-clamped small value are
/// warned about — otherwise the operator fat-fingering the one knob they reach
/// for *while chasing an intermittent wedge* gets silence: "off because default"
/// vs "off because I mistyped it", or "I set 4 KiB" vs "it actually ran 64 KiB".
fn parse_send_burst(raw: Option<&str>) -> usize {
    const FLOOR: usize = 64 * 1024;
    match raw {
        None => 0,
        Some(s) => match s.parse::<usize>() {
            Ok(0) => 0,
            Ok(v) if v < FLOOR => {
                tracing::warn!(
                    value = v,
                    floor = FLOOR,
                    "CASCADIA_SEND_BURST_BYTES is below the 64 KiB floor; clamped \
                     up to 65536 (a sub-64 KiB burst wasn't actually tested)"
                );
                FLOOR
            }
            Ok(v) => v,
            Err(_) => {
                tracing::warn!(
                    value = %s,
                    "CASCADIA_SEND_BURST_BYTES is not a byte count (e.g. 262144); \
                     send pacing stays OFF"
                );
                0
            }
        },
    }
}

/// Receive a tensor from a connected stream.
///
/// Bounds the per-call allocation at [`MAX_TENSOR_BYTES`] to defend
/// against a malicious or malformed peer claiming a multi-GB payload.
/// Also cross-checks the per-element count against the declared
/// payload length so a peer can't claim `shape=[u32::MAX, ...]` to
/// trigger overflow downstream.
pub async fn recv_tensor<R: AsyncRead + Unpin>(
    sock: &mut R,
) -> TransportResult<(Tensor, TransferStats)> {
    recv_tensor_inner(sock, None).await
}

/// Like [`recv_tensor`] but for a MID-TASK reply: the peer owes us a prompt
/// response to a frame we just sent (e.g. the pipeline tail returning the
/// sampled token for a hidden state), so the header's FIRST byte is read
/// under the strict recv timeout instead of the idle-tolerant wait (bounded
/// only by the much larger `frame_idle_ceiling`). Call-site rule: a stage
/// waiting for the NEXT task idles on `recv` (idle-ceiling bound only —
/// "no work yet" is not a failure); a stage waiting for a reply to
/// in-flight work uses `recv_reply` — otherwise a single frame lost
/// mid-task (e.g. a pipeline-leg reset between stages) stalls the engine's
/// step loop for the whole idle ceiling with the task slot held
/// (overload-backlog Item 5: forwarded-to head wedges, task never
/// finalizes).
pub async fn recv_tensor_reply<R: AsyncRead + Unpin>(
    sock: &mut R,
) -> TransportResult<(Tensor, TransferStats)> {
    recv_tensor_inner(sock, Some(recv_timeout())).await
}

/// A PREFILL reply is owed only after every remaining downstream stage has
/// run multi-token inference sequentially — a stateful stage's whole prompt,
/// or one prefill CHUNK on the static chunked path (≤ the export's
/// `--static-prefill-seq` tokens per wait, several waits per long prompt) —
/// so the wait scales with tokens-per-frame × pipeline depth, not with a
/// single frame transfer (which is what the base recv timeout was sized
/// for). Budget: this factor × the base recv timeout, sized to comfortably
/// cover the WORST case (whole-prompt stateful compute across the deepest
/// pipelines we run; per-chunk static waits are strictly smaller — do not
/// shrink this factor to a per-chunk bound, the stateful path still needs
/// it). Decode replies (sub-second when healthy) keep the strict
/// [`recv_tensor_reply`] deadline so wedge eviction stays fast where it
/// matters.
pub const PREFILL_REPLY_TIMEOUT_FACTOR: u32 = 10;

/// [`recv_tensor_reply`] with the widened prefill budget. Use for the token
/// reply to a multi-token (prefill) hidden state; everything else uses
/// `recv_tensor_reply`.
pub async fn recv_tensor_reply_prefill<R: AsyncRead + Unpin>(
    sock: &mut R,
) -> TransportResult<(Tensor, TransferStats)> {
    // saturating_mul: an absurdly large configured base must clamp, not
    // panic the engine thread (Duration's Mul panics on overflow).
    recv_tensor_inner(
        sock,
        Some(recv_timeout().saturating_mul(PREFILL_REPLY_TIMEOUT_FACTOR)),
    )
    .await
}

async fn recv_tensor_inner<R: AsyncRead + Unpin>(
    sock: &mut R,
    deadline_first_byte: Option<Duration>,
) -> TransportResult<(Tensor, TransferStats)> {
    let start = Instant::now();
    let mut header = [0u8; HEADER_SIZE];
    match deadline_first_byte {
        Some(to) => recv_exact_within(sock, &mut header, to).await?,
        None => recv_exact_frame_start(sock, &mut header).await?,
    }
    decode_header_and_recv_body(sock, &header, start, None).await
}

/// Decode a validated tensor header + read the body. Shared by every recv
/// entry point — the lenient [`recv_tensor`], the deadlined
/// [`recv_tensor_reply`] / [`recv_tensor_reply_prefill`], and the bounded
/// [`recv_tensor_token`] — so the header validation and the body read can't
/// diverge between them. It is also where PR #112's payload metrics are
/// booked, so every caller feeds the same histograms.
///
/// `body_timeout` bounds the payload read: `None` limits progress, not total
/// time (see [`recv_exact`]; the three frame-start-only callers), `Some(d)` charges the
/// body against a caller-owned overall deadline — see [`recv_tensor_token`].
async fn decode_header_and_recv_body<R: AsyncRead + Unpin>(
    sock: &mut R,
    header: &[u8; HEADER_SIZE],
    start: Instant,
    body_timeout: Option<Duration>,
) -> TransportResult<(Tensor, TransferStats)> {
    let payload_len = u32::from_be_bytes(header[0..4].try_into().unwrap());
    let dtype_code = u32::from_be_bytes(header[4..8].try_into().unwrap());
    let d0 = u32::from_be_bytes(header[8..12].try_into().unwrap());
    let d1 = u32::from_be_bytes(header[12..16].try_into().unwrap());
    let d2 = u32::from_be_bytes(header[16..20].try_into().unwrap());

    if (payload_len as usize) > MAX_TENSOR_BYTES {
        return Err(TransportError::PayloadTooLarge(payload_len as u64));
    }

    let malformed = || TransportError::MalformedFrame {
        payload_len,
        shape: [d0, d1, d2],
        dtype_code,
    };
    let compressed_dtype = activation_codec::decoded_dtype_for_wire_code(dtype_code);
    let dtype = if let Some(target_dtype) = compressed_dtype {
        let Some((expected_wire_len, _raw_len)) =
            activation_codec::expected_compressed_lengths(target_dtype, [d0, d1, d2])
        else {
            return Err(malformed());
        };
        if expected_wire_len != payload_len as usize {
            return Err(malformed());
        }
        target_dtype
    } else {
        // Sanity check shape × dtype.bytes_per_element against payload_len
        // to catch malformed/forged headers before we allocate. Use
        // checked_mul to avoid silent u64 wrap on adversarial shapes.
        let dtype = DType::from_code(dtype_code);
        let elems = (d0 as u64)
            .checked_mul(d1 as u64)
            .and_then(|x| x.checked_mul(d2 as u64));
        if let Some(e) = elems {
            let expected = e.checked_mul(dtype.bytes_per_element() as u64);
            if expected != Some(payload_len as u64) {
                return Err(malformed());
            }
        } else {
            return Err(malformed());
        }
        dtype
    };

    let mut data = vec![0u8; payload_len as usize];
    // Time only the payload phase. The header wait happens in the CALLER, and
    // for the lenient entry point it legitimately includes idle time between
    // requests (the frame-start exemption), which would swamp a latency
    // histogram with idle gaps. The deadlined callers do bound their header
    // wait, but the histogram stays payload-only across all of them so the
    // series measures one thing.
    let payload_started = Instant::now();
    match body_timeout {
        Some(to) => recv_exact_within(sock, &mut data, to).await?,
        None => recv_exact(sock, &mut data).await?,
    }
    cascadia_metrics::TRANSPORT_RECV_PAYLOAD_SECONDS
        .observe(payload_started.elapsed().as_secs_f64());
    cascadia_metrics::TRANSPORT_RECV_BYTES_TOTAL
        .with_label_values(&["tensor"])
        .inc_by((HEADER_SIZE + payload_len as usize) as u64);

    let data = if let Some(target_dtype) = compressed_dtype {
        let shape = [d0, d1, d2];
        tokio::task::spawn_blocking(move || activation_codec::decode(target_dtype, shape, &data))
            .await
            .map_err(|_| malformed())?
            .ok_or_else(malformed)?
    } else {
        data
    };

    let tensor = Tensor::new(dtype, [d0, d1, d2], data);
    let stats = TransferStats {
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        bytes: HEADER_SIZE + payload_len as usize,
    };
    Ok((tensor, stats))
}

/// Grace floor for the post-frame-start phases of [`recv_tensor_token`].
///
/// Once the first header byte lands, the header remainder and the body are
/// charged against the SAME overall deadline — but a first byte that arrives at
/// `deadline - epsilon` would otherwise leave an epsilon budget for the rest of
/// the frame. That read would time out as `Io(TimedOut)`, which is
/// connection-FATAL (alignment is genuinely lost mid-frame), and dropping the
/// socket is precisely the outcome the bounded recv exists to avoid: the engine
/// dialed its downstream once and cannot re-dial. So the tail phases get at
/// least this long. On a live link a 20-byte header plus an 8-byte token body
/// completes in microseconds, so this only ever absorbs scheduler jitter — the
/// honest overall bound is `deadline + FRAME_PHASE_GRACE`, not `deadline`.
pub const FRAME_PHASE_GRACE: Duration = Duration::from_secs(3);

/// Budget left until `deadline_at`, floored at [`FRAME_PHASE_GRACE`].
fn remaining_with_grace(deadline_at: Instant) -> Duration {
    deadline_at
        .saturating_duration_since(Instant::now())
        .max(FRAME_PHASE_GRACE)
}

/// Active-response tensor recv: EVERY phase — the header frame-start, the
/// header remainder, and the body — is charged against ONE overall deadline
/// derived from `frame_start_deadline`, floored per-phase by
/// [`FRAME_PHASE_GRACE`] once the frame has started.
///
/// Elapsing at the frame START (zero bytes consumed) yields the NON-fatal
/// [`TransportError::FrameStartTimeout`], so an ORPHANED wait releases the
/// caller's engine lock without dropping the once-dialed socket it can't
/// re-dial. Elapsing MID-FRAME stays connection-fatal — alignment is lost, so
/// the socket must go.
///
/// Bounding all three phases is the point: charging only the frame start let a
/// peer that dribbled a partial header then wedged hold the caller's engine
/// mutex for `deadline + 2 × recv_timeout` (measured: a 200ms deadline took
/// 3.0s at `recv_timeout = 3s`), which is the opposite of what a bounded token
/// wait is for.
pub(crate) async fn recv_tensor_token(
    sock: &mut ActivationStream,
    frame_start_deadline: Duration,
) -> TransportResult<(Tensor, TransferStats)> {
    let start = Instant::now();
    let deadline_at = start + frame_start_deadline;
    let mut header = [0u8; HEADER_SIZE];
    recv_exact_frame_start_strict(sock, &mut header, deadline_at).await?;
    decode_header_and_recv_body(
        sock,
        &header,
        start,
        Some(remaining_with_grace(deadline_at)),
    )
    .await
}

/// Config override (seconds) for the activation recv timeout; 0 = unset.
static ACTIVATION_TIMEOUT_SECS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set the activation recv timeout from node config; takes precedence over the env var.
/// Process-global, last writer wins — one value per process, not per shard.
pub fn set_activation_timeout_secs(secs: u64) {
    ACTIVATION_TIMEOUT_SECS.store(secs, std::sync::atomic::Ordering::Relaxed);
}

/// Precedence: config override > env > default. Pure, for testing.
fn resolve_recv_timeout(explicit_secs: u64, env_secs: Option<u64>) -> Duration {
    if explicit_secs > 0 {
        Duration::from_secs(explicit_secs)
    } else {
        env_secs.map(Duration::from_secs).unwrap_or(DEFAULT_TIMEOUT)
    }
}

/// Per-hop activation recv timeout: config > `CASCADIA_ACTIVATION_TIMEOUT_SECS` > 60s.
/// Public so a driver awaiting an owed reply can bound the frame-start wait
/// that [`recv_raw`] intentionally exempts for idle relays.
pub fn recv_timeout() -> Duration {
    use std::sync::OnceLock;
    static ENV: OnceLock<Option<u64>> = OnceLock::new(); // env read once
    let env = *ENV.get_or_init(|| {
        std::env::var("CASCADIA_ACTIVATION_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
    });
    resolve_recv_timeout(
        ACTIVATION_TIMEOUT_SECS.load(std::sync::atomic::Ordering::Relaxed),
        env,
    )
}

/// Default frame-start idle ceiling. Generous enough for legitimate long
/// gaps between frames (cold compiles between stages, idle chains between
/// requests) which the strict per-frame recv timeout must not kill; small
/// enough that a black-holed peer — connected but silent, no FIN/RST —
/// eventually surfaces as an error instead of pinning the stage forever.
pub const DEFAULT_FRAME_IDLE_CEILING: Duration = Duration::from_secs(900);

/// Config override for the frame-start idle ceiling, stored as secs+1 so
/// 0 can mean "unset" while a configured 0 ("no ceiling") stays expressible.
static FRAME_IDLE_CEILING_SECS_PLUS_ONE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Set the frame-start idle ceiling from node config (seconds); takes
/// precedence over the env var. `0` disables the ceiling entirely (the
/// historical unbounded idle wait).
pub fn set_frame_idle_ceiling_secs(secs: u64) {
    FRAME_IDLE_CEILING_SECS_PLUS_ONE
        .store(secs.saturating_add(1), std::sync::atomic::Ordering::Relaxed);
}

/// Precedence: config override > env > default; 0 at any level = no ceiling.
/// Pure, for testing.
fn resolve_frame_idle_ceiling(stored_plus_one: u64, env_secs: Option<u64>) -> Option<Duration> {
    let secs = if stored_plus_one > 0 {
        stored_plus_one - 1
    } else {
        match env_secs {
            Some(s) => s,
            None => return Some(DEFAULT_FRAME_IDLE_CEILING),
        }
    };
    (secs > 0).then(|| Duration::from_secs(secs))
}

/// An enabled ceiling below the strict per-frame recv timeout would make
/// frame-START stricter than mid-frame (design inversion) and silently
/// re-create the premature idle-kill the ceiling exists to avoid — floor
/// the effective value at the recv timeout. `None` (no ceiling) passes
/// through. Pure, for testing.
fn clamp_frame_idle_ceiling(
    configured: Option<Duration>,
    recv_timeout: Duration,
) -> Option<Duration> {
    configured.map(|c| c.max(recv_timeout))
}

/// The I/O error kinds that mean the link is dead. Shared by the recv-fatal
/// classifier and [`normalize_injected`].
fn io_kind_is_fatal(kind: io::ErrorKind) -> bool {
    matches!(
        kind,
        io::ErrorKind::TimedOut
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof
    )
}

/// On an injected handle, turn an I/O error of an unrecognised kind into
/// [`TransportError::StreamFailed`] so it is connection-fatal. Socket handles
/// (`injected == false`) and fatal-kind errors pass through unchanged.
fn normalize_injected(injected: bool, err: TransportError) -> TransportError {
    match err {
        TransportError::Io(e) if injected && !io_kind_is_fatal(e.kind()) => {
            TransportError::StreamFailed(e)
        }
        other => other,
    }
}

/// Whether a recv error leaves the socket unusable for subsequent reads, so
/// the owner must drop it. Cases, all leaving the link dead or frame
/// alignment lost:
///
/// * frame-START idle ceiling ([`TransportError::FrameIdleCeiling`]) — the
///   peer is connected but silent; a frame it sends later must never land in
///   the next request.
///
///   Note the BOUNDED frame-start wait ([`TransportError::FrameStartTimeout`])
///   is deliberately NOT in this list, even though it is the same event. The
///   difference is who is waiting and what protects them. The idle ceiling
///   fires on a wait with no request behind it, on a wire whose frames carry no
///   request identity, so the only safe move is to drop the socket. The bounded
///   wait fires on an ACTIVE generation whose caller stamps a per-hop sequence
///   number and rejects a token echoing the wrong one — the late frame is
///   identifiable there, so the socket can be kept. Keeping it is the point: it
///   is dialed once and cannot be re-dialed.
/// * MID-frame deadline — a frame began but stalled past the strict
///   [`recv_timeout`]; [`recv_exact`] surfaces this as `Io(TimedOut)`,
///   leaving a half-consumed frame on the wire that the next recv would read
///   as a corrupt header.
/// * peer crash — a process dying hard sends TCP RST (and a send/half-close
///   races as BrokenPipe/ConnectionAborted/UnexpectedEof; on a Unix socket
///   a crashed peer shows up as EOF/EPIPE/ECONNRESET, classified the
///   same way). These surface as
///   `Io(ConnectionReset | BrokenPipe | ConnectionAborted | UnexpectedEof)`;
///   the socket is dead, so drop it now and let the next call fail fast with
///   [`TransportError::NotConnected`] (the dominant dead-peer case).
///
/// A clean EOF is NOT fatal here: it surfaces as
/// [`TransportError::SocketClosed`], needs no drop, and the next call fails
/// cleanly on its own. Pure, for testing.
fn recv_error_is_connection_fatal(err: &TransportError) -> bool {
    // Exhaustive on purpose — no `_` arm. Whether a recv error drops the
    // once-dialed socket is the single most consequential classification in
    // this crate, and a wildcard silently answers "keep the socket" for every
    // variant added later. Adding a variant must be a compile error here until
    // its fatality is stated.
    match err {
        // The peer is connected but silent past the idle ceiling: a frame it
        // sends later must never land in a different request.
        TransportError::FrameIdleCeiling(_) => true,
        TransportError::StreamFailed(_) => true,
        TransportError::Io(e) => io_kind_is_fatal(e.kind()),
        // NOT fatal, deliberately: zero bytes were consumed (cancel-safe
        // `read`), so the socket stays frame-aligned and the caller retries on
        // it. The late frame this admits is handled a layer up by the engine's
        // per-hop seq echo, which discards a stale token instead of reading it
        // as the next request's. See `recv_tensor_token`.
        TransportError::FrameStartTimeout(_) => false,
        // A clean EOF needs no drop — the next call fails cleanly on its own.
        TransportError::SocketClosed => false,
        // The header was consumed and the body wasn't, so the next read would
        // parse tensor bytes as a header.
        TransportError::PayloadTooLarge(_) | TransportError::MalformedFrame { .. } => true,
        // Refused before reading anything: the stream is still aligned.
        TransportError::RankTooHigh(_) | TransportError::RawSizeTooLarge(_) => false,
        // Lifecycle states, not recv failures on a live socket.
        TransportError::ConnectTimeout(_)
        | TransportError::NotStarted
        | TransportError::NotConnected => false,
        // Address/bind-time failures: raised before any socket exists, never
        // by a recv on a live one.
        TransportError::InvalidAddr(_)
        | TransportError::UnixUnsupported(_)
        | TransportError::NotASocketFile(_) => false,
    }
}

/// Frame-start idle ceiling: config > `CASCADIA_FRAME_IDLE_CEILING_SECS` > 900s,
/// floored at [`recv_timeout`] when enabled (warns once when the floor engages).
/// `None` means the ceiling is disabled (`set_frame_idle_ceiling_secs(0)`).
///
/// Public so a caller building its OWN wider deadline on top of `recv_timeout`
/// (e.g. a prefill-reply budget) can clamp under this — any such deadline that
/// reaches or exceeds the ceiling lets [`recv_exact_frame_start`]'s internal
/// ceiling timeout fire FIRST, surfacing the connection-fatal
/// [`TransportError::FrameIdleCeiling`] instead of the caller's own bounded,
/// non-fatal timeout.
pub fn frame_idle_ceiling() -> Option<Duration> {
    use std::sync::OnceLock;
    static ENV: OnceLock<Option<u64>> = OnceLock::new(); // env read once
    let env = *ENV.get_or_init(|| {
        std::env::var("CASCADIA_FRAME_IDLE_CEILING_SECS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
    });
    let configured = resolve_frame_idle_ceiling(
        FRAME_IDLE_CEILING_SECS_PLUS_ONE.load(std::sync::atomic::Ordering::Relaxed),
        env,
    );
    let effective = clamp_frame_idle_ceiling(configured, recv_timeout());
    if effective != configured {
        static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            warn!(
                configured = ?configured,
                effective = ?effective,
                "frame idle ceiling below the activation recv timeout; clamping up"
            );
        }
    }
    effective
}

/// Wait for the first byte of a NEW frame exempt from the per-frame recv
/// timeout (but still bounded by the much larger [`frame_idle_ceiling`], not
/// unbounded), then read the remainder under the strict recv timeout. A
/// pipeline stage is idle between requests by design — "no next frame yet"
/// is not a failure, and treating it as one made every idle chain kill its
/// own sockets on a timer. A dead peer still fails fast here via EOF/reset;
/// a silent black-hole peer (connected, no FIN/RST) is bounded only by the
/// much larger [`frame_idle_ceiling`], surfaced as the dedicated
/// [`TransportError::FrameIdleCeiling`] — distinguishable from the
/// per-frame deadline's `Io(TimedOut)` so the wrappers can treat it as
/// connection-fatal.
async fn recv_exact_frame_start<R: AsyncRead + Unpin>(
    sock: &mut R,
    buf: &mut [u8],
) -> TransportResult<()> {
    let first_read = sock.read(buf);
    let n = match frame_idle_ceiling() {
        Some(ceiling) => match tokio::time::timeout(ceiling, first_read).await {
            Ok(res) => res?,
            Err(_) => return Err(TransportError::FrameIdleCeiling(ceiling)),
        },
        None => first_read.await?,
    };
    if n == 0 {
        return Err(TransportError::SocketClosed);
    }
    if n < buf.len() {
        recv_exact(sock, &mut buf[n..]).await?;
    }
    Ok(())
}

/// Active-response variant of [`recv_exact_frame_start`]: wait until
/// `deadline_at` for the FIRST byte, then read the remainder against that SAME
/// deadline (floored by [`FRAME_PHASE_GRACE`]).
///
/// On elapse with ZERO bytes read, returns the NON-fatal, retryable
/// [`TransportError::FrameStartTimeout`] — `tokio::io::AsyncReadExt::read` is
/// cancel-safe, so the dropped read consumed nothing and the socket stays frame-
/// aligned for the caller to retry on the next step. It takes the concrete
/// [`ActivationStream`] rather than any `AsyncRead` on purpose: the `Tcp` and
/// `Unix` flavors delegate straight to tokio's unbuffered `poll_read`, which
/// is cancel-safe, and the `Injected` flavor is cancel-safe by contract item 2
/// of [`InjectedStream`]. **Do not generify this over `AsyncRead` without
/// re-verifying cancel safety**: a buffering reader that consumed bytes into
/// its own buffer before being dropped would desync the stream silently, and
/// the failure mode is corrupted tokens, not an error.
///
/// Once `n > 0` the frame has STARTED, so a timeout on the remainder is a
/// mid-frame stall: alignment is lost and the resulting `Io(TimedOut)` is
/// correctly connection-fatal. Used by [`recv_tensor_token`] for recvs whose
/// response has a real deadline (token/logits coming back), as opposed to the
/// idle-between-requests frame-start exemption.
async fn recv_exact_frame_start_strict(
    sock: &mut ActivationStream,
    buf: &mut [u8],
    deadline_at: Instant,
) -> TransportResult<()> {
    let first_byte = deadline_at.saturating_duration_since(Instant::now());
    let n = match tokio::time::timeout(first_byte, sock.read(buf)).await {
        Ok(res) => res?,
        Err(_) => return Err(TransportError::FrameStartTimeout(first_byte)),
    };
    if n == 0 {
        return Err(TransportError::SocketClosed);
    }
    if n < buf.len() {
        recv_exact_within(sock, &mut buf[n..], remaining_with_grace(deadline_at)).await?;
    }
    Ok(())
}

async fn recv_exact<R: AsyncRead + Unpin>(sock: &mut R, buf: &mut [u8]) -> TransportResult<()> {
    // A peer that opens a connection and stops sending — or sends one
    // byte per second — must not be able to pin a worker thread forever.
    // Waiting for a frame to BEGIN is exempt — see recv_exact_frame_start.
    //
    // The bound is a TransferDeadline with idle = recv_timeout() (60 s by
    // default): the read fails after recv_timeout() without a byte, or once
    // the total time passes max(recv_timeout(), len / 64 KiB/s), capped at
    // recv_timeout() * PREFILL_REPLY_TIMEOUT_FACTOR (600 s by default).
    // Progress, not only total time, is bounded: gemma4 sends 23,552 bytes
    // per token, so a healthy slow link can need minutes for one frame.
    recv_exact_progress(sock, buf, recv_timeout()).await
}

async fn recv_exact_progress<R: AsyncRead + Unpin>(
    sock: &mut R,
    buf: &mut [u8],
    idle: Duration,
) -> TransportResult<()> {
    let deadline = TransferDeadline::new(buf.len(), idle);
    let mut read = 0;
    while read < buf.len() {
        match tokio::time::timeout(deadline.next_wait(), sock.read(&mut buf[read..])).await {
            Ok(Ok(0)) => return Err(TransportError::SocketClosed),
            Ok(Ok(n)) => read += n,
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => return Err(deadline.timed_out("recv_exact", read)),
        }
    }
    Ok(())
}

async fn recv_exact_within<R: AsyncRead + Unpin>(
    sock: &mut R,
    buf: &mut [u8],
    to: Duration,
) -> TransportResult<()> {
    let read_fut = async {
        let mut read = 0;
        while read < buf.len() {
            let n = sock.read(&mut buf[read..]).await?;
            if n == 0 {
                return Err(TransportError::SocketClosed);
            }
            read += n;
        }
        Ok(())
    };
    match tokio::time::timeout(to, read_fut).await {
        Ok(res) => res,
        Err(_) => Err(TransportError::Io(io::Error::new(
            io::ErrorKind::TimedOut,
            format!("recv_exact timed out after {to:?}"),
        ))),
    }
}

/// The upstream host a stage listening on `listen_host:listen_port` should accept from, given its
/// configured upstream `peer_host:peer_port` (brackets stripped from an IPv6 literal). `None`
/// when the endpoint carries no peer identity: it is the stage's own listen address (a command
/// line that knows only `--listen`), an unspecified address, or a unix socket.
pub fn upstream_identity(
    peer_host: &str,
    peer_port: u16,
    listen_host: &str,
    listen_port: u16,
) -> Option<String> {
    let own = peer_host == listen_host && peer_port == listen_port;
    let host = peer_host.trim_start_matches('[').trim_end_matches(']');
    let unspecified = host
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_unspecified());
    if own || unspecified || TransportAddr::from_host_port(peer_host, peer_port).is_unix() {
        return None;
    }
    Some(host.to_string())
}

/// How often a refused peer may trigger a fresh lookup of the configured upstream host.
const UPSTREAM_RESOLVE_EVERY: Duration = Duration::from_secs(5);
/// Bound on one lookup. It runs in its own task, so an `accept` cancelled by its caller doesn't lose it.
const UPSTREAM_RESOLVE_TIMEOUT: Duration = Duration::from_secs(2);
/// A refused address is logged at most once per this window (an upstream re-dials every few seconds).
const REFUSED_LOG_EVERY: Duration = Duration::from_secs(60);

type ResolveFut =
    Pin<Box<dyn std::future::Future<Output = io::Result<Vec<std::net::IpAddr>>> + Send>>;
type Resolver = std::sync::Arc<dyn Fn(String, u16) -> ResolveFut + Send + Sync>;
type LookupResult = Result<io::Result<Vec<std::net::IpAddr>>, tokio::time::error::Elapsed>;

/// Most refused addresses remembered for per-address logging; beyond it one summary line.
const REFUSED_LOG_CAP: usize = 256;

#[derive(Debug, PartialEq, Eq)]
enum RefusedLog {
    Address,
    /// The address table is full: this many refusals since the last summary.
    Others(u64),
    Quiet,
}

/// Which TCP peers an [`ActivationServer`] accepts. Empty (no host, no addresses) takes any.
#[derive(Default)]
struct PeerAllow {
    /// Configured upstream, looked up again when an unknown peer dials (its address may change
    /// in a process that never restarts).
    host: Option<(String, u16)>,
    /// Last good lookup, canonical. Empty with a host set means not resolved yet: refuse all,
    /// since an allowlist that failed to resolve must not fall back to accepting any host.
    ips: Vec<std::net::IpAddr>,
    resolved_at: Option<Instant>,
    /// The lookup in flight, at most one. It outlives a cancelled `accept`; the next one takes its result.
    lookup: Option<tokio::task::JoinHandle<LookupResult>>,
    refused_logged: std::collections::HashMap<std::net::IpAddr, Instant>,
    /// Refusals not logged by address since the last summary (the table was full).
    refused_unlogged: u64,
    refused_summary_at: Option<Instant>,
    #[cfg(test)]
    resolver: Option<Resolver>,
    #[cfg(test)]
    resolve_every: Option<Duration>,
}

impl PeerAllow {
    fn resolver(&self) -> Resolver {
        #[cfg(test)]
        if let Some(r) = &self.resolver {
            return r.clone();
        }
        std::sync::Arc::new(|host: String, port: u16| {
            Box::pin(async move {
                Ok(tokio::net::lookup_host((host.as_str(), port))
                    .await?
                    .map(|a| a.ip())
                    .collect())
            }) as ResolveFut
        })
    }

    fn resolve_every(&self) -> Duration {
        #[cfg(test)]
        if let Some(d) = self.resolve_every {
            return d;
        }
        UPSTREAM_RESOLVE_EVERY
    }

    /// Look the configured host up. A failure keeps the last good set (or none).
    async fn resolve_now(&mut self) {
        let Some((host, port)) = self.host.clone() else {
            return;
        };
        if self.lookup.is_none() {
            self.resolved_at = Some(Instant::now());
            let lookup = (self.resolver())(host.clone(), port);
            self.lookup = Some(tokio::spawn(tokio::time::timeout(
                UPSTREAM_RESOLVE_TIMEOUT,
                lookup,
            )));
        }
        // Awaiting the handle by reference is cancel safe: the lookup stays in `self.lookup`.
        let Some(handle) = self.lookup.as_mut() else {
            return;
        };
        let done = handle
            .await
            .unwrap_or_else(|e| Ok(Err(io::Error::other(e))));
        self.lookup = None;
        let kept = if self.ips.is_empty() {
            "the address set is empty, so every peer is refused"
        } else {
            "keeping the last address set"
        };
        match done {
            Ok(Ok(found)) if !found.is_empty() => {
                let mut ips: Vec<_> = found.into_iter().map(|ip| ip.to_canonical()).collect();
                ips.sort();
                ips.dedup();
                if ips != self.ips {
                    info!(upstream = %host, ?ips, "upstream address set");
                }
                self.ips = ips;
            }
            Ok(Ok(_)) => {
                warn!(upstream = %host, "upstream resolved to no address; refusing peers until it does")
            }
            Ok(Err(e)) => {
                warn!(upstream = %host, error = %e, "upstream lookup failed; {kept}")
            }
            Err(_) => {
                warn!(upstream = %host, "upstream lookup timed out; {kept}")
            }
        }
    }

    async fn admit(&mut self, ip: std::net::IpAddr) -> bool {
        if self.host.is_none() && self.ips.is_empty() {
            return true;
        }
        if self.ips.contains(&ip) {
            return true;
        }
        let due = self
            .resolved_at
            .is_none_or(|t| t.elapsed() >= self.resolve_every());
        if self.host.is_some() && (due || self.lookup.is_some()) {
            self.resolve_now().await;
            return self.ips.contains(&ip);
        }
        false
    }

    /// What to log for a refusal of `ip` at `now`: the address once per window, and once the
    /// per-address table is full (a flood of distinct sources) one summary per window instead.
    fn refused_log(&mut self, ip: std::net::IpAddr, now: Instant) -> RefusedLog {
        let fresh = |t: &Instant| now.duration_since(*t) < REFUSED_LOG_EVERY;
        if let Some(t) = self.refused_logged.get_mut(&ip) {
            if fresh(t) {
                return RefusedLog::Quiet;
            }
            *t = now;
            return RefusedLog::Address;
        }
        if self.refused_logged.len() >= REFUSED_LOG_CAP {
            self.refused_logged.retain(|_, t| fresh(t));
        }
        if self.refused_logged.len() < REFUSED_LOG_CAP {
            self.refused_logged.insert(ip, now);
            return RefusedLog::Address;
        }
        self.refused_unlogged += 1;
        if self.refused_summary_at.is_some_and(|t| fresh(&t)) {
            return RefusedLog::Quiet;
        }
        self.refused_summary_at = Some(now);
        RefusedLog::Others(std::mem::take(&mut self.refused_unlogged))
    }
}

/// Server side of an activation link: receives activations from upstream.
/// Binds TCP (`host:port`) or a Unix domain socket (`unix:/path.sock`,
/// in-host stages) — the frame protocol on top is identical.
///
/// `!Sync`: it may hold an injected [`ByteStream`] (see [`InjectedStream`]);
/// share it as `Arc<tokio::sync::Mutex<ActivationServer>>`.
pub struct ActivationServer {
    addr: TransportAddr,
    listener: Option<ActivationListener>,
    client: Option<ActivationStream>,
    accepted_peer: Option<String>,
    /// Part of an outbound message is on the wire: `send_raw` wrote a prefix
    /// the peer has read or will read, and has not yet answered. A send-cap
    /// refusal closes the link only while this is set (see `send_capped`).
    /// Cleared by any recv and on a new connection.
    frame_open: bool,
    actual_port: u16,
    /// TCP peers `accept` takes; see [`ActivationServer::allow_upstream`].
    peer_allow: PeerAllow,
    /// Unix socket this server bound and therefore OWNS — unlinked on
    /// [`close`](Self::close) and on `Drop` so a crash-restart can re-bind.
    #[cfg(unix)]
    owned_unix_path: Option<OwnedUnixSocket>,
    /// Built by `from_stream` (#76): no listener; `start`/`accept` refuse;
    /// unknown-kind I/O errors are normalized to `StreamFailed`.
    injected: bool,
    /// Issue #76: the peer closed an INJECTED stream (a recv saw a clean
    /// EOF). The stream is kept (the next recv fails cleanly on its own), but
    /// it can never deliver another frame, so [`is_connected`](Self::is_connected)
    /// reports false. Never set on a TCP/UDS socket, whose `is_connected` keeps
    /// main's meaning (a socket is held) for the #187 re-link paths. Cleared
    /// whenever a new stream is accepted, dialed or attached.
    peer_closed: bool,
}

/// A bound unix socket path plus the (dev, ino) of the file our bind
/// created. Unlink is by name, so without the identity check a server
/// whose file was replaced (another process unlinked it and re-bound the
/// same path) would delete that OTHER process's live socket on close.
/// Also holds the path's ownership lock (see [`lock_unix_socket_path`]),
/// released only after the unlink.
#[cfg(unix)]
struct OwnedUnixSocket {
    path: PathBuf,
    dev: u64,
    ino: u64,
    lock: std::fs::File,
}

#[cfg(unix)]
impl OwnedUnixSocket {
    fn record(path: &std::path::Path, lock: std::fs::File) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let md = std::fs::symlink_metadata(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            dev: md.dev(),
            ino: md.ino(),
            lock,
        })
    }

    /// Unlink the path, but only while it still holds OUR inode — a file
    /// another process re-bound at the same path is left alone.
    fn unlink(self) {
        use std::os::unix::fs::MetadataExt;
        match std::fs::symlink_metadata(&self.path) {
            Ok(md) if md.dev() == self.dev && md.ino() == self.ino => {
                if let Err(e) = std::fs::remove_file(&self.path) {
                    if e.kind() != io::ErrorKind::NotFound {
                        warn!(path = %self.path.display(), error = %e, "failed to unlink unix socket");
                    }
                }
            }
            Ok(_) => warn!(
                path = %self.path.display(),
                "unix socket path was replaced by another file; not unlinking"
            ),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                warn!(path = %self.path.display(), error = %e, "failed to stat unix socket for unlink")
            }
        }
        // Release ownership only once the socket file is gone, so a server
        // that takes the lock next never races our unlink.
        drop(self.lock);
    }
}

/// `sockaddr_un.sun_path` size, including the trailing NUL.
#[cfg(any(target_os = "linux", target_os = "android"))]
const SUN_PATH_LEN: usize = 108;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
const SUN_PATH_LEN: usize = 104;

/// Reject a unix socket path that cannot fit in `sun_path`, with an error
/// naming the limit (the raw OS error is a bare "invalid argument").
#[cfg(unix)]
fn check_unix_path_len(path: &std::path::Path) -> TransportResult<()> {
    let len = path.as_os_str().len();
    if len >= SUN_PATH_LEN {
        return Err(TransportError::InvalidAddr(format!(
            "unix:{} — path is {len} bytes, the limit on this platform is {} bytes",
            path.display(),
            SUN_PATH_LEN - 1
        )));
    }
    Ok(())
}

/// Take the exclusive ownership lock for a unix socket path: an flock on
/// `<path>.lock`, held for the server's lifetime and released by the kernel
/// when the process dies. A held lock means a live server owns the path
/// (fail AddrInUse); a free one means any socket file there is stale.
///
/// Liveness is decided by the lock rather than by a probe connect because
/// a probe that reaches a live server lands in its accept queue, and
/// engines accept their upstream exactly once — a server still waiting for
/// its upstream would take the (already-closed) probe as that upstream and
/// die on its first recv. The lock file is left in place on close; it is
/// empty and reused by the next server on the same path.
#[cfg(unix)]
fn lock_unix_socket_path(path: &std::path::Path) -> TransportResult<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut lock_path = path.as_os_str().to_owned();
    lock_path.push(".lock");
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(&lock_path)?;
    match lock.try_lock() {
        Ok(()) => Ok(lock),
        Err(std::fs::TryLockError::WouldBlock) => Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            format!(
                "unix socket {} is in use: another process holds {}",
                path.display(),
                std::path::Path::new(&lock_path).display()
            ),
        )
        .into()),
        Err(std::fs::TryLockError::Error(e)) => Err(e.into()),
    }
}

/// Bind an owner-only (0600) unix listener at `path`. bind, chmod, THEN
/// listen: until listen() every connect is refused, so there is no window
/// in which another local user can reach the socket under a permissive
/// umask. Any failure after bind unlinks the file it created.
#[cfg(unix)]
fn bind_unix_owner_only(
    path: &std::path::Path,
    lock: std::fs::File,
) -> io::Result<(UnixListener, OwnedUnixSocket)> {
    use socket2::{Domain, SockAddr, Socket, Type};
    use std::os::unix::fs::PermissionsExt;
    let sock = Socket::new(Domain::UNIX, Type::STREAM, None)?;
    sock.bind(&SockAddr::unix(path)?)?;
    let owned = match OwnedUnixSocket::record(path, lock) {
        Ok(owned) => owned,
        Err(e) => {
            let _ = std::fs::remove_file(path);
            return Err(e);
        }
    };
    let listen = move || -> io::Result<UnixListener> {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        sock.listen(1024)?; // tokio's UnixListener::bind backlog
        sock.set_nonblocking(true)?;
        UnixListener::from_std(std::os::fd::OwnedFd::from(sock).into())
    };
    match listen() {
        Ok(listener) => Ok((listener, owned)),
        Err(e) => {
            owned.unlink();
            Err(e)
        }
    }
}

impl ActivationServer {
    /// `host` may be a hostname/IP (TCP, with `port`) or a UDS form
    /// (`unix:/path.sock`, `/abs/path.sock` — `port` ignored). See
    /// [`TransportAddr::from_host_port`].
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self::for_addr(TransportAddr::from_host_port(&host.into(), port))
    }

    pub fn for_addr(addr: TransportAddr) -> Self {
        let actual_port = match &addr {
            TransportAddr::Tcp { port, .. } => *port,
            TransportAddr::Unix(_) => 0,
        };
        Self {
            addr,
            listener: None,
            client: None,
            accepted_peer: None,
            frame_open: false,
            actual_port,
            peer_allow: PeerAllow::default(),
            #[cfg(unix)]
            owned_unix_path: None,
            injected: false,
            peer_closed: false,
        }
    }

    /// Issue #76: a server over an already-connected stream. There is no
    /// listener; `start` and `accept` return [`TransportError::NotStarted`].
    pub fn from_stream(stream: ByteStream) -> Self {
        Self {
            // Placeholder: only `start`/`accept` read the address, and both
            // refuse on an injected server.
            addr: TransportAddr::Tcp {
                host: String::new(),
                port: 0,
            },
            listener: None,
            client: Some(ActivationStream::Injected(stream)),
            accepted_peer: Some("injected".into()),
            actual_port: 0,
            peer_allow: PeerAllow::default(),
            #[cfg(unix)]
            owned_unix_path: None,
            injected: true,
            peer_closed: false,
            frame_open: false,
        }
    }

    /// Issue #76: replace the current stream (dropping any old one) with a
    /// fresh injected one.
    ///
    /// This converts ANY server into an injected one, including one built by
    /// [`new`](Self::new): from here on `start`/`accept` refuse with
    /// [`TransportError::NotStarted`] (any listener is kept but unused) and
    /// unknown-kind I/O errors are normalized to
    /// [`TransportError::StreamFailed`]. To swap the stream inside a shared
    /// `Arc<tokio::sync::Mutex<..>>`, use [`attach_server`].
    pub fn attach(&mut self, stream: ByteStream) {
        self.client = Some(ActivationStream::Injected(stream));
        self.peer_closed = false;
        self.frame_open = false;
        self.accepted_peer = Some("injected".into());
        // An injected stream always gets injected-error normalization, even
        // on a handle first built by `new(..)`.
        self.injected = true;
    }

    /// Issue #76: true for a server built by [`from_stream`](Self::from_stream).
    pub fn is_injected(&self) -> bool {
        self.injected
    }

    /// Issue #76: whether this server holds a peer stream (accepted or
    /// attached) that can still deliver frames. False before `accept`, after
    /// [`close`](Self::close) or [`disconnect`](Self::disconnect), after the
    /// transport dropped a dead stream (a fatal recv or a failed send), and,
    /// for an injected stream only, after the peer closed it (a recv saw a
    /// clean EOF). A TCP/UDS socket whose peer closed it still counts, as on
    /// main: the socket is held until a later call drops it.
    pub fn is_connected(&self) -> bool {
        self.client.is_some() && !self.peer_closed
    }

    /// Issue #76: whether a stream is held at all, even one whose peer has
    /// closed it (unlike [`is_connected`](Self::is_connected)). Used to shut
    /// our own write half down so a half-closed peer still sees our EOF.
    pub fn holds_stream(&self) -> bool {
        self.client.is_some()
    }

    /// The connected stream plus the error mapper every frame op applies to
    /// its result (see [`normalize_injected`]).
    fn link(
        &mut self,
    ) -> TransportResult<(
        impl Fn(TransportError) -> TransportError + Copy,
        &mut ActivationStream,
    )> {
        let injected = self.injected;
        let sock = self.client.as_mut().ok_or(TransportError::NotConnected)?;
        Ok((move |e| normalize_injected(injected, e), sock))
    }

    pub async fn start(&mut self) -> TransportResult<()> {
        if self.injected {
            return Err(TransportError::NotStarted);
        }
        self.addr.check()?;
        match &self.addr {
            TransportAddr::Tcp { host, port } => {
                let listener = TcpListener::bind((host.as_str(), *port)).await?;
                self.actual_port = listener.local_addr()?.port();
                self.listener = Some(ActivationListener::Tcp(listener));
                info!(
                    host = %host,
                    port = self.actual_port,
                    "ActivationServer listening"
                );
            }
            #[cfg(unix)]
            TransportAddr::Unix(path) => {
                check_unix_path_len(path)?;
                // Only one live server may own the path: the lock decides
                // (see `lock_unix_socket_path` for why not a probe connect).
                let lock = lock_unix_socket_path(path)?;
                // Crash recovery: with the lock held, a socket file left by
                // a killed previous run is stale by construction — unlink
                // and re-bind. ONLY a socket file: refusing to delete a
                // regular file/dir at a mistyped path beats silently
                // destroying user data.
                match std::fs::symlink_metadata(path) {
                    Ok(md) => {
                        use std::os::unix::fs::FileTypeExt;
                        if md.file_type().is_socket() {
                            match std::fs::remove_file(path) {
                                Ok(()) => info!(
                                    path = %path.display(),
                                    "unlinked stale unix socket"
                                ),
                                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                Err(e) => return Err(e.into()),
                            }
                        } else {
                            return Err(TransportError::NotASocketFile(path.display().to_string()));
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e.into()),
                }
                // Owner-only: the socket is an unauthenticated pipeline
                // endpoint; other users on a shared box must not reach it.
                let (listener, owned) = bind_unix_owner_only(path, lock)?;
                self.actual_port = 0;
                self.owned_unix_path = Some(owned);
                self.listener = Some(ActivationListener::Unix(listener));
                info!(path = %path.display(), "ActivationServer listening (unix)");
            }
            #[cfg(not(unix))]
            TransportAddr::Unix(path) => {
                return Err(TransportError::UnixUnsupported(path.display().to_string()));
            }
        }
        Ok(())
    }

    /// Bound TCP port (resolves `:0` ephemeral binds); 0 for unix sockets.
    pub fn port(&self) -> u16 {
        self.actual_port
    }

    /// Take TCP connections only from `host` (see [`upstream_identity`]). The listener is
    /// unauthenticated, so a stage that knows its upstream refuses every other host. The host is
    /// looked up now and again when an unknown peer dials (at most every few seconds); until a
    /// lookup succeeds every peer is refused. Unix sockets are owner-only already and are not
    /// filtered. Only the ov-dist-spec and sparse-moe worker builders call this; the ov-runtime,
    /// qwen36 and gemma4 listeners take any peer. A no-op on an injected server (#76): it has no
    /// listener, and its link comes from the embedder, so no lookup is made.
    pub async fn allow_upstream(&mut self, host: &str, port: u16) {
        if self.injected {
            return;
        }
        let host = host.trim_start_matches('[').trim_end_matches(']');
        self.peer_allow.host = Some((host.to_string(), port));
        self.peer_allow.ips.clear();
        if let Some(old) = self.peer_allow.lookup.take() {
            old.abort();
        }
        self.peer_allow.resolve_now().await;
    }

    /// Accept the next connection. A TCP peer outside [`allow_upstream`](Self::allow_upstream) is
    /// closed with a warning and the wait goes on, so a caller's timeout bounds the whole wait.
    pub async fn accept(&mut self) -> TransportResult<()> {
        if self.injected {
            return Err(TransportError::NotStarted);
        }
        let listener = self.listener.as_ref().ok_or(TransportError::NotStarted)?;
        let (stream, peer) = match listener {
            ActivationListener::Tcp(l) => loop {
                let (sock, addr) = l.accept().await?;
                let ip = addr.ip().to_canonical();
                let allow = &mut self.peer_allow;
                if allow.admit(ip).await {
                    break (ActivationStream::Tcp(sock), addr.to_string());
                }
                match allow.refused_log(ip, Instant::now()) {
                    RefusedLog::Address => {
                        warn!(refused = %addr, upstream = ?allow.host.as_ref().map(|h| &h.0), allowed = ?allow.ips, "ActivationServer refused a connection from an unexpected peer")
                    }
                    RefusedLog::Others(n) => {
                        warn!(refused = n, upstream = ?allow.host.as_ref().map(|h| &h.0), "ActivationServer refused connections from other unexpected peers")
                    }
                    RefusedLog::Quiet => {}
                }
                drop(sock);
            },
            #[cfg(unix)]
            ActivationListener::Unix(l) => {
                let (sock, _addr) = l.accept().await?;
                // UDS peers are almost always unnamed; identify by our path.
                (ActivationStream::Unix(sock), format!("{}", self.addr))
            }
        };
        stream.tune();
        info!(peer = %peer, "ActivationServer accepted connection");
        self.client = Some(stream);
        self.peer_closed = false;
        self.accepted_peer = Some(peer);
        self.frame_open = false;
        Ok(())
    }

    pub async fn recv(&mut self) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor(sock).await.map_err(normalize);
        self.drop_connection_if_recv_fatal(res.as_ref().err());
        res
    }

    /// A recv timeout is connection-fatal: drop the socket here, at the
    /// transport layer, so a half-consumed or abandoned frame can never be
    /// read into a different request (token frames carry no task id). Covers
    /// both the frame-start idle ceiling and a mid-frame stall — see
    /// [`recv_error_is_connection_fatal`]. Subsequent calls fail fast with
    /// [`TransportError::NotConnected`].
    fn drop_connection_if_recv_fatal(&mut self, err: Option<&TransportError>) {
        if self.injected && matches!(err, Some(TransportError::SocketClosed)) {
            self.peer_closed = true; // kept, but see `is_connected`
        }
        if err.is_some_and(recv_error_is_connection_fatal) {
            self.client = None; // drop closes the fd
            self.accepted_peer = None;
        }
    }

    /// Mid-task reply recv — strict deadline on the first byte. See
    /// [`recv_tensor_reply`] for the call-site rule. A failed reply
    /// poisons the connection (see `poison`: the socket is dropped
    /// and later calls fail fast with `NotConnected`; recover with a
    /// fresh connection).
    pub async fn recv_reply(&mut self) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor_reply(sock).await.map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    /// Prefill-budget reply recv — see [`recv_tensor_reply_prefill`].
    /// A failed reply poisons the connection (see `poison`: the socket
    /// is dropped and later calls fail fast with `NotConnected`;
    /// recover with a fresh connection).
    pub async fn recv_reply_prefill(&mut self) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor_reply_prefill(sock).await.map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    /// A failed reply leaves the stream in an unknown framing state: a
    /// late-but-healthy reply may still arrive and would be consumed by the
    /// NEXT task as fresh data (silent cross-task token corruption), and a
    /// partially-read header misaligns every later frame. Drop + shutdown
    /// the connection so later calls fail fast with `NotConnected` instead
    /// of corrupting — recovery is a fresh connection, not reuse.
    async fn poison(&mut self) {
        if let Some(mut s) = self.client.take() {
            let _ = s.shutdown().await;
        }
        self.accepted_peer = None;
    }

    /// A failed send may have written part of a frame, so it poisons the connection.
    pub async fn send(&mut self, tensor: &Tensor) -> TransportResult<TransferStats> {
        self.send_capped(tensor, MAX_TENSOR_BYTES).await
    }

    /// [`send`](Self::send) with the cap as a parameter (tests). A refused
    /// tensor writes nothing. If a `send_raw` prefix of the same message is
    /// already out (`frame_open`), the peer would wait for the missing tensor
    /// for the frame-start idle ceiling, so the link is closed and it reads
    /// EOF now. With no `send_raw` prefix since the last recv (a bare-tensor
    /// message, e.g. the ov-runtime head's RESTORE) the link stays open and
    /// aligned and the caller gets `PayloadTooLarge` to fall back on. A
    /// message that starts with a tensor and carries more after it relies on
    /// its callers' size bounds instead (gemma4's `send_step`, the
    /// ov-runtime lead + hidden), since the flag isn't set for it. A tensor sent
    /// after a prefix does not clear the flag: frames such as FORWARD carry
    /// several tensors after one header. Any other failed send closes the
    /// link (see [`send`](Self::send)).
    async fn send_capped(
        &mut self,
        tensor: &Tensor,
        max_payload: usize,
    ) -> TransportResult<TransferStats> {
        let (normalize, sock) = self.link()?;
        let res = send_tensor_capped(sock, tensor, max_payload)
            .await
            .map_err(normalize);
        // A refusal writes nothing: with no prefix out, the link stays open.
        let refused_bare =
            !self.frame_open && matches!(res, Err(TransportError::PayloadTooLarge(_)));
        if res.is_err() && !refused_bare {
            self.poison().await;
        }
        res
    }

    /// Send raw bytes over the established connection. Used by the
    /// dist-spec engines to prefix tensor frames with control bytes
    /// (kind + logical_pos_start).
    pub async fn send_raw(&mut self, bytes: &[u8]) -> TransportResult<()> {
        // Set before the write: a partial write also leaves a prefix out.
        // Set before `link()` too, which borrows `self`: a NotConnected
        // leaves it set, harmlessly, as every new stream clears it.
        self.frame_open = true;
        let (normalize, sock) = self.link()?;
        let res = send_raw_bytes(sock, bytes).await.map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    /// Receive exactly `n` raw bytes from the established connection.
    /// Capped at [`MAX_RAW_BYTES`] to bound allocation when an
    /// untrusted caller picks `n`.
    pub async fn recv_raw(&mut self, n: usize) -> TransportResult<Vec<u8>> {
        if n > MAX_RAW_BYTES {
            return Err(TransportError::RawSizeTooLarge(n));
        }
        self.frame_open = false;
        if n == 0 {
            // Nothing to read: never touch the link, so an empty read cannot
            // look like a peer close (`peer_closed`) and mark a live link dead.
            return Ok(Vec::new());
        }
        let (normalize, sock) = self.link()?;
        let mut buf = vec![0u8; n];
        let res = recv_exact_frame_start(sock, &mut buf)
            .await
            .map_err(normalize);
        self.drop_connection_if_recv_fatal(res.as_ref().err());
        res?;
        cascadia_metrics::TRANSPORT_RECV_BYTES_TOTAL
            .with_label_values(&["raw"])
            .inc_by(n as u64);
        Ok(buf)
    }

    /// Drop the accepted peer but keep listening, so the next [`accept`](Self::accept)
    /// takes a re-dialed upstream. [`close`](Self::close) is for shutdown.
    pub async fn disconnect(&mut self) {
        self.poison().await;
    }

    pub async fn close(&mut self) {
        if let Some(mut sock) = self.client.take() {
            let _ = sock.shutdown().await;
        }
        self.listener = None;
        self.accepted_peer = None;
        self.unlink_owned_unix_socket();
    }

    /// Remove the unix socket file this server bound (no-op for TCP or if
    /// already unlinked). Idempotent; called from `close()` and `Drop`.
    /// Only unlinks if the path still holds OUR inode (see
    /// [`OwnedUnixSocket::unlink`]). A kill/Ctrl-C skips `Drop` (relay
    /// ranks install no signal handler), so the file can outlive the
    /// process; the next `start()` reclaims it.
    #[cfg(unix)]
    fn unlink_owned_unix_socket(&mut self) {
        if let Some(owned) = self.owned_unix_path.take() {
            owned.unlink();
        }
    }

    #[cfg(not(unix))]
    fn unlink_owned_unix_socket(&mut self) {}
}

impl ActivationServer {
    /// See [`ActivationStream::wait_readable`]: readiness of the accepted
    /// upstream link without consuming anything.
    pub async fn wait_readable(&mut self) -> TransportResult<()> {
        let sock = self.client.as_mut().ok_or(TransportError::NotConnected)?;
        sock.wait_readable().await
    }
}

impl Drop for ActivationServer {
    fn drop(&mut self) {
        self.unlink_owned_unix_socket();
    }
}

/// Client side of an activation link: sends activations to downstream.
/// Dials TCP (`host:port`) or a Unix domain socket (`unix:/path.sock`).
///
/// `!Sync`: it may hold an injected [`ByteStream`] (see [`InjectedStream`]);
/// share it as `Arc<tokio::sync::Mutex<ActivationClient>>`.
pub struct ActivationClient {
    target: TransportAddr,
    sock: Option<ActivationStream>,
    /// Built by `from_stream` (#76): `connect*` refuse; unknown-kind I/O
    /// errors are normalized to `StreamFailed`.
    injected: bool,
    /// Issue #76: the peer closed an INJECTED stream (a recv saw a clean
    /// EOF). The stream is kept (the next recv fails cleanly on its own), but
    /// it can never deliver another frame, so [`is_connected`](Self::is_connected)
    /// reports false. Never set on a TCP/UDS socket, whose `is_connected` keeps
    /// main's meaning (a socket is held) for the #187 re-link paths. Cleared
    /// whenever a new stream is accepted, dialed or attached.
    peer_closed: bool,
    /// Part of an outbound message is on the wire: `send_raw` wrote a prefix
    /// the peer has read or will read, and has not yet answered. A send-cap
    /// refusal closes the link only while this is set (see `send_capped`).
    /// Cleared by any recv and on a new connection.
    frame_open: bool,
}

impl ActivationClient {
    /// `host` may be a hostname/IP (TCP, with `port`) or a UDS form
    /// (`unix:/path.sock`, `/abs/path.sock` — `port` ignored). See
    /// [`TransportAddr::from_host_port`].
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            target: TransportAddr::from_host_port(&host.into(), port),
            sock: None,
            injected: false,
            peer_closed: false,
            frame_open: false,
        }
    }

    pub fn for_addr(target: TransportAddr) -> Self {
        Self {
            target,
            sock: None,
            injected: false,
            peer_closed: false,
            frame_open: false,
        }
    }

    /// Issue #76: a client over an already-connected stream. `connect*`
    /// return [`TransportError::NotStarted`].
    pub fn from_stream(stream: ByteStream) -> Self {
        Self {
            // Placeholder: only `dial`/`connect*` read the target, and
            // `connect_with_timeout` refuses on an injected client.
            target: TransportAddr::Tcp {
                host: String::new(),
                port: 0,
            },
            sock: Some(ActivationStream::Injected(stream)),
            injected: true,
            peer_closed: false,
            frame_open: false,
        }
    }

    /// Issue #76: replace the current stream (dropping any old one) with a
    /// fresh injected one.
    ///
    /// This converts ANY client into an injected one, including one built by
    /// [`new`](Self::new): from here on `connect*` refuse with
    /// [`TransportError::NotStarted`] and unknown-kind I/O errors are
    /// normalized to [`TransportError::StreamFailed`]. To swap the stream
    /// inside a shared `Arc<tokio::sync::Mutex<..>>`, use [`attach_client`].
    pub fn attach(&mut self, stream: ByteStream) {
        self.sock = Some(ActivationStream::Injected(stream));
        self.peer_closed = false;
        self.frame_open = false;
        // An injected stream always gets injected-error normalization, even
        // on a handle first built by `new(..)`.
        self.injected = true;
    }

    /// Issue #76: true for a client built by [`from_stream`](Self::from_stream).
    pub fn is_injected(&self) -> bool {
        self.injected
    }

    /// Issue #76: whether this client holds a stream (connected or attached)
    /// that can still deliver frames. False before `connect`, after
    /// [`close`](Self::close), after the transport dropped a dead stream (a
    /// fatal recv or a failed send), and, for an injected stream only, after
    /// the peer closed it (a recv saw a clean EOF); see
    /// [`ActivationServer::is_connected`].
    pub fn is_connected(&self) -> bool {
        self.sock.is_some() && !self.peer_closed
    }

    /// Issue #76: whether a stream is held at all, even one whose peer has
    /// closed it (unlike [`is_connected`](Self::is_connected)). Used to shut
    /// our own write half down so a half-closed peer still sees our EOF.
    pub fn holds_stream(&self) -> bool {
        self.sock.is_some()
    }

    /// See [`ActivationServer::link`].
    fn link(
        &mut self,
    ) -> TransportResult<(
        impl Fn(TransportError) -> TransportError + Copy,
        &mut ActivationStream,
    )> {
        let injected = self.injected;
        let sock = self.sock.as_mut().ok_or(TransportError::NotConnected)?;
        Ok((move |e| normalize_injected(injected, e), sock))
    }

    /// One connect attempt for the configured target flavor.
    /// Takes the target, not `&self`: a `&ActivationClient` held across an
    /// await would make the future `!Send` (a boxed injected stream is `Send`
    /// but not `Sync`).
    async fn dial(target: &TransportAddr) -> io::Result<ActivationStream> {
        match target {
            TransportAddr::Tcp { host, port } => Ok(ActivationStream::Tcp(
                TcpStream::connect((host.as_str(), *port)).await?,
            )),
            #[cfg(unix)]
            TransportAddr::Unix(path) => {
                Ok(ActivationStream::Unix(UnixStream::connect(path).await?))
            }
            #[cfg(not(unix))]
            TransportAddr::Unix(_) => unreachable!("guarded in connect_with_timeout"),
        }
    }

    /// Connect with retries until `timeout` elapses (mirrors the Python
    /// implementation's wait-for-peer behaviour during pipeline startup).
    /// A UDS downstream that hasn't bound its socket yet fails with
    /// NotFound/ConnectionRefused and is retried exactly like a TCP peer
    /// that isn't accepting yet; any other UDS error (overlong path,
    /// permission denied, a non-directory path component) is deterministic
    /// and fails fast instead of burning the whole timeout.
    pub async fn connect_with_timeout(&mut self, timeout: Duration) -> TransportResult<()> {
        if self.injected {
            return Err(TransportError::NotStarted);
        }
        self.target.check()?;
        // A unix target on a non-unix platform can never succeed — fail
        // fast instead of burning the whole connect timeout retrying.
        #[cfg(not(unix))]
        if let TransportAddr::Unix(path) = &self.target {
            return Err(TransportError::UnixUnsupported(path.display().to_string()));
        }
        #[cfg(unix)]
        if let TransportAddr::Unix(path) = &self.target {
            check_unix_path_len(path)?;
        }
        let start = Instant::now();
        let deadline = start + timeout;
        // Tell the operator up-front what we're waiting on. Without this
        // the worker looks hung for up to `timeout` with no output — the
        // single most-reported "is it broken?" moment in multi-node
        // bring-up. We log the target and the budget so the wait is
        // legible, then a progress line every few seconds.
        info!(
            target = %self.target,
            timeout_s = timeout.as_secs(),
            "waiting for downstream peer to accept (start the downstream worker first)"
        );
        let mut last_err: Option<io::Error> = None;
        let mut next_progress = start + Duration::from_secs(5);
        while Instant::now() < deadline {
            match Self::dial(&self.target).await {
                Ok(sock) => {
                    sock.tune();
                    info!(target = %self.target, "ActivationClient connected");
                    self.sock = Some(sock);
                    self.peer_closed = false;
                    self.frame_open = false;
                    return Ok(());
                }
                Err(err) => {
                    // WouldBlock: the listener's backlog is momentarily full.
                    if self.target.is_unix()
                        && !matches!(
                            err.kind(),
                            io::ErrorKind::NotFound
                                | io::ErrorKind::ConnectionRefused
                                | io::ErrorKind::WouldBlock
                        )
                    {
                        warn!(target = %self.target, error = %err, "unix connect failed (not retryable)");
                        return Err(err.into());
                    }
                    last_err = Some(err);
                    let now = Instant::now();
                    if now >= next_progress {
                        warn!(
                            target = %self.target,
                            waited_s = now.duration_since(start).as_secs(),
                            timeout_s = timeout.as_secs(),
                            "still waiting for downstream peer (not accepting yet)"
                        );
                        next_progress = now + Duration::from_secs(5);
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
        }
        // Actionable timeout: name the address and the usual causes so an
        // operator doesn't have to reverse-engineer a bare io::Error.
        warn!(
            target = %self.target,
            timeout_s = timeout.as_secs(),
            last_error = ?last_err.as_ref().map(|e| e.to_string()),
            "could not connect to downstream peer within timeout — check that the \
             downstream worker is running, that its --listen address matches this \
             --next, and that no firewall blocks the port (TCP) or that both \
             stages use the same socket path (unix)"
        );
        if let Some(err) = last_err {
            return Err(err.into());
        }
        Err(TransportError::ConnectTimeout(timeout))
    }

    pub async fn connect(&mut self) -> TransportResult<()> {
        self.connect_with_timeout(DEFAULT_CONNECT_TIMEOUT).await
    }

    /// One connection attempt, without the operator messages of
    /// [`Self::connect_with_timeout`]: for callers that poll (the driver's
    /// idle link keeper). The name is resolved again on every call. Bound it
    /// with a timeout: an unreachable host can hold a connect for a long time.
    pub async fn try_connect(&mut self) -> TransportResult<()> {
        // Same refusal as `connect_with_timeout`: an injected client has no
        // address, and a dial must never replace the embedder's stream.
        if self.injected {
            return Err(TransportError::NotStarted);
        }
        #[cfg(not(unix))]
        if let TransportAddr::Unix(path) = &self.target {
            return Err(TransportError::UnixUnsupported(path.display().to_string()));
        }
        let sock = Self::dial(&self.target).await?;
        sock.tune();
        self.sock = Some(sock);
        self.peer_closed = false;
        self.frame_open = false;
        Ok(())
    }

    /// A failed send may have written part of a frame, so it poisons the connection.
    pub async fn send(&mut self, tensor: &Tensor) -> TransportResult<TransferStats> {
        self.send_capped(tensor, MAX_TENSOR_BYTES).await
    }

    /// [`send`](Self::send) with the cap as a parameter (tests). A refused
    /// tensor writes nothing. If a `send_raw` prefix of the same message is
    /// already out (`frame_open`), the peer would wait for the missing tensor
    /// for the frame-start idle ceiling, so the link is closed and it reads
    /// EOF now. With no `send_raw` prefix since the last recv (a bare-tensor
    /// message, e.g. the ov-runtime head's RESTORE) the link stays open and
    /// aligned and the caller gets `PayloadTooLarge` to fall back on. A
    /// message that starts with a tensor and carries more after it relies on
    /// its callers' size bounds instead (gemma4's `send_step`, the
    /// ov-runtime lead + hidden), since the flag isn't set for it. A tensor sent
    /// after a prefix does not clear the flag: frames such as FORWARD carry
    /// several tensors after one header. Any other failed send closes the
    /// link (see [`send`](Self::send)).
    async fn send_capped(
        &mut self,
        tensor: &Tensor,
        max_payload: usize,
    ) -> TransportResult<TransferStats> {
        let (normalize, sock) = self.link()?;
        let res = send_tensor_capped(sock, tensor, max_payload)
            .await
            .map_err(normalize);
        // A refusal writes nothing: with no prefix out, the link stays open.
        let refused_bare =
            !self.frame_open && matches!(res, Err(TransportError::PayloadTooLarge(_)));
        if res.is_err() && !refused_bare {
            self.poison().await;
        }
        res
    }

    /// Send an inter-stage hidden-state activation, opting into prefill-only `int8_rot_had128`
    /// compression when enabled (`CASCADIA_ACTIVATION_COMPRESSION=int8_rot_had128`) and the
    /// target is off-host; Unix-socket and loopback targets always get the raw frame (same as
    /// [`send`](Self::send)). An injected link has no target address, so it counts as off-host.
    /// Never use for KV frames, logits, or control tensors.
    pub async fn send_prefill_hidden(&mut self, tensor: &Tensor) -> TransportResult<TransferStats> {
        let in_host = !self.injected && self.target.is_in_host();
        let (normalize, sock) = self.link()?;
        let res = if in_host {
            send_tensor(sock, tensor).await
        } else {
            send_prefill_hidden(sock, tensor).await
        }
        .map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    pub async fn recv(&mut self) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor(sock).await.map_err(normalize);
        self.drop_connection_if_recv_fatal(res.as_ref().err());
        res
    }

    /// Active-response recv (the token/logits coming back from downstream): the
    /// header frame-start is bounded by `frame_start_deadline`, and a timeout
    /// there is the NON-fatal [`TransportError::FrameStartTimeout`] — the socket
    /// is kept (no partial frame consumed) so the caller retries on its next
    /// step. Used by the ov-runtime head/middle `recv_token_from_downstream`:
    /// an orphaned token-wait (its chain re-formed under it) must release the
    /// engine lock WITHOUT dropping the once-dialed downstream socket it cannot
    /// re-dial.
    /// A mid-frame stall still surfaces fatally (alignment lost).
    pub async fn recv_token(
        &mut self,
        frame_start_deadline: Duration,
    ) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor_token(sock, frame_start_deadline)
            .await
            .map_err(normalize);
        self.drop_connection_if_recv_fatal(res.as_ref().err());
        res
    }

    /// See [`ActivationServer::drop_connection_if_recv_fatal`]: a recv
    /// timeout (frame-start ceiling or mid-frame stall) is connection-fatal
    /// at the transport layer.
    fn drop_connection_if_recv_fatal(&mut self, err: Option<&TransportError>) {
        if self.injected && matches!(err, Some(TransportError::SocketClosed)) {
            self.peer_closed = true; // kept, but see `is_connected`
        }
        if err.is_some_and(recv_error_is_connection_fatal) {
            self.sock = None; // drop closes the fd
        }
    }

    /// Mid-task reply recv — strict deadline on the first byte. See
    /// [`recv_tensor_reply`] for the call-site rule. A failed reply
    /// poisons the connection (see `poison`: the socket is dropped
    /// and later calls fail fast with `NotConnected`; recover with a
    /// fresh connection).
    pub async fn recv_reply(&mut self) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor_reply(sock).await.map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    /// Prefill-budget reply recv — see [`recv_tensor_reply_prefill`].
    /// A failed reply poisons the connection (see `poison`: the socket
    /// is dropped and later calls fail fast with `NotConnected`;
    /// recover with a fresh connection).
    pub async fn recv_reply_prefill(&mut self) -> TransportResult<(Tensor, TransferStats)> {
        self.frame_open = false;
        let (normalize, sock) = self.link()?;
        let res = recv_tensor_reply_prefill(sock).await.map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    /// See [`ActivationServer::poison`]: a failed reply means unknown
    /// framing state — fail fast on reuse instead of corrupting.
    async fn poison(&mut self) {
        if let Some(mut s) = self.sock.take() {
            let _ = s.shutdown().await;
        }
    }

    pub async fn send_raw(&mut self, bytes: &[u8]) -> TransportResult<()> {
        // Set before the write: a partial write also leaves a prefix out.
        // Set before `link()` too, which borrows `self`: a NotConnected
        // leaves it set, harmlessly, as every new stream clears it.
        self.frame_open = true;
        let (normalize, sock) = self.link()?;
        let res = send_raw_bytes(sock, bytes).await.map_err(normalize);
        if res.is_err() {
            self.poison().await;
        }
        res
    }

    pub async fn recv_raw(&mut self, n: usize) -> TransportResult<Vec<u8>> {
        if n > MAX_RAW_BYTES {
            return Err(TransportError::RawSizeTooLarge(n));
        }
        self.frame_open = false;
        if n == 0 {
            // Nothing to read: never touch the link, so an empty read cannot
            // look like a peer close (`peer_closed`) and mark a live link dead.
            return Ok(Vec::new());
        }
        let (normalize, sock) = self.link()?;
        let mut buf = vec![0u8; n];
        let res = recv_exact_frame_start(sock, &mut buf)
            .await
            .map_err(normalize);
        self.drop_connection_if_recv_fatal(res.as_ref().err());
        res?;
        cascadia_metrics::TRANSPORT_RECV_BYTES_TOTAL
            .with_label_values(&["raw"])
            .inc_by(n as u64);
        Ok(buf)
    }

    /// Bounded [`recv_raw`](Self::recv_raw), as [`recv_token`](Self::recv_token)
    /// is a bounded tensor recv: reads the first `n` bytes of a frame,
    /// waiting at most `frame_start_deadline` for the first byte. If none
    /// comes it returns the NON-fatal [`TransportError::FrameStartTimeout`],
    /// having consumed nothing, so the link stays frame-aligned. A zero
    /// deadline still reads bytes already buffered: it looks without waiting,
    /// and works on an injected stream, which can't be peeked
    /// ([`wait_readable`](Self::wait_readable)). Once a byte is read, the
    /// rest has the same deadline, floored at `FRAME_PHASE_GRACE`; a stall
    /// there is connection-fatal (alignment lost).
    ///
    /// Cancel safety: the method bounds the frame start itself. Dropping the
    /// future (an outer timeout, a `select!`) is safe only before the first
    /// byte is read; after it, the bytes already read are lost and the link
    /// is out of step.
    pub async fn recv_raw_token(
        &mut self,
        n: usize,
        frame_start_deadline: Duration,
    ) -> TransportResult<Vec<u8>> {
        if n > MAX_RAW_BYTES {
            return Err(TransportError::RawSizeTooLarge(n));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let deadline_at = Instant::now() + frame_start_deadline;
        let (normalize, sock) = self.link()?;
        let mut buf = vec![0u8; n];
        let res = recv_exact_frame_start_strict(sock, &mut buf, deadline_at)
            .await
            .map_err(normalize);
        self.drop_connection_if_recv_fatal(res.as_ref().err());
        res?;
        cascadia_metrics::TRANSPORT_RECV_BYTES_TOTAL
            .with_label_values(&["raw"])
            .inc_by(n as u64);
        Ok(buf)
    }

    /// See [`ActivationStream::wait_readable`]: readiness of the downstream
    /// link (a reply) without consuming anything.
    pub async fn wait_readable(&mut self) -> TransportResult<()> {
        let sock = self.sock.as_mut().ok_or(TransportError::NotConnected)?;
        sock.wait_readable().await
    }

    pub async fn close(&mut self) {
        if let Some(mut sock) = self.sock.take() {
            let _ = sock.shutdown().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An oversize payload is refused before a single byte goes on the wire:
    /// the receiver would reject its header and drop the connection, losing
    /// the link after the whole body had been sent for nothing.
    #[tokio::test]
    async fn send_refuses_an_oversize_payload_before_writing() {
        let t = Tensor::from_2d(DType::F16, 1, 9, vec![0u8; 18]);
        let mut wire: Vec<u8> = Vec::new();
        let err = send_tensor_capped(&mut wire, &t, 16).await.unwrap_err();
        assert!(
            matches!(err, TransportError::PayloadTooLarge(18)),
            "got {err:?}"
        );
        assert!(wire.is_empty(), "{} bytes written", wire.len());
        // At the cap it still goes out, header and body.
        let mut wire: Vec<u8> = Vec::new();
        send_tensor_capped(&mut wire, &t, 18).await.unwrap();
        assert_eq!(wire.len(), HEADER_SIZE + 18);
    }

    /// After a refused oversize send the link is still frame-aligned: the
    /// next frame is read whole, as sent, so a bare-tensor message's caller
    /// can fall back on the same link. (Before f4cb32d67 the receiver kept
    /// the connection after rejecting a header, and the hardware failure
    /// read the unread body of an oversize frame as later replies.) This pins the
    /// frame function writing nothing; `ActivationServer`/`ActivationClient`
    /// additionally close the link when a `send_raw` prefix of the refused
    /// message is already out (see the tests below), so the peer reads EOF
    /// instead of waiting for the rest of the frame.
    #[tokio::test]
    async fn a_refused_oversize_send_leaves_the_link_aligned() {
        let (mut tx, mut rx) = tokio::io::duplex(1 << 16);
        let big = Tensor::from_2d(DType::F16, 1, 9, vec![7u8; 18]);
        assert!(send_tensor_capped(&mut tx, &big, 16).await.is_err());
        let ok = Tensor::from_2d(DType::F16, 1, 2, vec![1, 2, 3, 4]);
        send_tensor_capped(&mut tx, &ok, 16).await.unwrap();
        let (got, _) = recv_tensor(&mut rx).await.unwrap();
        assert_eq!(got.shape, ok.shape);
        assert_eq!(got.data, ok.data);
    }

    /// A frame refused by the send cap after its prefix closes the link at once: the kind
    /// header the dist-spec engines write with `send_raw` is already on the
    /// wire, so a peer left waiting for the tensor that never comes would sit
    /// out the frame-start idle ceiling (900 s) before failing. Instead it
    /// reads EOF promptly, and the refused tensor never reaches the wire.
    #[tokio::test]
    async fn a_refused_server_send_closes_the_link_so_the_peer_fails_fast() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let mut client = ActivationClient::new("127.0.0.1", port);
        let (acc, conn) = tokio::join!(server.accept(), client.connect());
        acc.unwrap();
        conn.unwrap();

        server.send_raw(&[3u8]).await.unwrap(); // kind header, as the engines do
        let big = Tensor::from_2d(DType::F16, 1, 9, vec![7u8; 18]);
        let err = server.send_capped(&big, 16).await.unwrap_err();
        assert!(
            matches!(err, TransportError::PayloadTooLarge(18)),
            "got {err:?}"
        );

        assert_eq!(client.recv_raw(1).await.unwrap(), vec![3u8]);
        let next = tokio::time::timeout(Duration::from_secs(2), client.recv())
            .await
            .expect("peer must see the close within 2 s, not wait out the idle ceiling");
        assert!(
            matches!(next, Err(TransportError::SocketClosed)),
            "got {next:?}"
        );

        // The close is idempotent: later sends fail fast, close is harmless.
        assert!(matches!(
            server.send(&big).await,
            Err(TransportError::NotConnected)
        ));
        server.close().await;
        server.close().await;
    }

    /// Same on the dialing side: a refused `ActivationClient::send` closes
    /// the link and the accepting peer reads EOF promptly.
    #[tokio::test]
    async fn a_refused_client_send_closes_the_link_so_the_peer_fails_fast() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let mut client = ActivationClient::new("127.0.0.1", port);
        let (acc, conn) = tokio::join!(server.accept(), client.connect());
        acc.unwrap();
        conn.unwrap();

        client.send_raw(&[3u8]).await.unwrap();
        let big = Tensor::from_2d(DType::F16, 1, 9, vec![7u8; 18]);
        let err = client.send_capped(&big, 16).await.unwrap_err();
        assert!(
            matches!(err, TransportError::PayloadTooLarge(18)),
            "got {err:?}"
        );

        assert_eq!(server.recv_raw(1).await.unwrap(), vec![3u8]);
        let next = tokio::time::timeout(Duration::from_secs(2), server.recv())
            .await
            .expect("peer must see the close within 2 s, not wait out the idle ceiling");
        assert!(
            matches!(next, Err(TransportError::SocketClosed)),
            "got {next:?}"
        );

        assert!(matches!(
            client.send(&big).await,
            Err(TransportError::NotConnected)
        ));
        client.close().await;
        client.close().await;
    }

    /// A refusal with nothing of its message on the wire (the ov-runtime head's
    /// RESTORE: one tensor, no raw prefix) keeps the link: the head cannot
    /// redial, so closing here would fail every later request; it needs the
    /// link for its ABORT + cold-reprefill fallback.
    #[tokio::test]
    async fn a_refused_send_with_no_prefix_keeps_the_link_usable() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let mut client = ActivationClient::new("127.0.0.1", port);
        let (acc, conn) = tokio::join!(server.accept(), client.connect());
        acc.unwrap();
        conn.unwrap();

        let big = Tensor::from_2d(DType::I8, 1, 18, vec![7u8; 18]);
        let small = Tensor::from_2d(DType::I8, 1, 2, vec![1, 2]);
        // A completed exchange before it: a raw message then its reply.
        client.send_raw(&[9u8]).await.unwrap();
        assert_eq!(server.recv_raw(1).await.unwrap(), vec![9u8]);
        server.send(&small).await.unwrap();
        client.recv().await.unwrap();

        let err = client.send_capped(&big, 16).await.unwrap_err();
        assert!(
            matches!(err, TransportError::PayloadTooLarge(18)),
            "got {err:?}"
        );
        // Same link, both ways: the next frame round-trips whole.
        client.send(&small).await.unwrap();
        let (got, _) = server.recv().await.unwrap();
        assert_eq!(got.data, small.data);

        let err = server.send_capped(&big, 16).await.unwrap_err();
        assert!(
            matches!(err, TransportError::PayloadTooLarge(18)),
            "got {err:?}"
        );
        server.send(&small).await.unwrap();
        let (got, _) = client.recv().await.unwrap();
        assert_eq!(got.data, small.data);
    }

    /// A raw header then a first tensor that goes out, then a refused second
    /// tensor (the FORWARD frames send header + attn + hidden): the peer has
    /// part of the frame and waits for the rest, so the link still closes.
    #[tokio::test]
    async fn a_refusal_after_a_header_and_a_sent_tensor_still_closes() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let mut client = ActivationClient::new("127.0.0.1", port);
        let (acc, conn) = tokio::join!(server.accept(), client.connect());
        acc.unwrap();
        conn.unwrap();

        let small = Tensor::from_2d(DType::I8, 1, 2, vec![1, 2]);
        let big = Tensor::from_2d(DType::I8, 1, 18, vec![7u8; 18]);
        client.send_raw(&[3u8]).await.unwrap();
        client.send(&small).await.unwrap();
        assert!(matches!(
            client.send_capped(&big, 16).await,
            Err(TransportError::PayloadTooLarge(18))
        ));

        assert_eq!(server.recv_raw(1).await.unwrap(), vec![3u8]);
        server.recv().await.unwrap();
        let next = tokio::time::timeout(Duration::from_secs(2), server.recv())
            .await
            .expect("peer must see the close within 2 s");
        assert!(
            matches!(next, Err(TransportError::SocketClosed)),
            "got {next:?}"
        );
    }

    /// A payload past `u32::MAX` would wrap the 4-byte length prefix (the
    /// receiver would drop the link on it as a malformed frame); the public
    /// sender's cap is far below that.
    #[test]
    fn the_send_cap_fits_the_length_prefix() {
        assert!(MAX_TENSOR_BYTES <= u32::MAX as usize);
    }

    #[test]
    fn parse_send_burst_clamp_table() {
        assert_eq!(parse_send_burst(None), 0); // unset -> off
        assert_eq!(parse_send_burst(Some("0")), 0); // explicit off
        assert_eq!(parse_send_burst(Some("1000")), 64 * 1024); // clamped up to 64 KiB
        assert_eq!(parse_send_burst(Some("65536")), 65536); // at the floor
        assert_eq!(parse_send_burst(Some("1048576")), 1048576); // above the floor, verbatim
        assert_eq!(parse_send_burst(Some("256k")), 0); // unparseable -> off (warned)
        assert_eq!(parse_send_burst(Some("262144 ")), 0); // trailing space -> off (warned)
    }

    #[test]
    fn recv_timeout_precedence_config_over_env_over_default() {
        // explicit config override (node.toml) wins over env + default
        assert_eq!(
            resolve_recv_timeout(120, Some(30)),
            Duration::from_secs(120)
        );
        // no config -> env wins over default
        assert_eq!(resolve_recv_timeout(0, Some(90)), Duration::from_secs(90));
        // neither -> 60s default
        assert_eq!(resolve_recv_timeout(0, None), DEFAULT_TIMEOUT);
    }

    #[tokio::test]
    async fn roundtrip_f32_2d() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();

        let server_handle = tokio::spawn(async move {
            server.accept().await.unwrap();
            let (got, _) = server.recv().await.unwrap();
            got
        });

        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let payload = vec![0u8, 0, 128, 63, 0, 0, 0, 64]; // f32: 1.0, 2.0
        let tensor = Tensor::from_2d(DType::F32, 1, 2, payload.clone());
        client.send(&tensor).await.unwrap();
        let got = server_handle.await.unwrap();
        assert_eq!(got.dtype, DType::F32);
        assert_eq!(got.shape, [1, 1, 2]);
        assert_eq!(got.data, payload);
    }

    /// #16: a tensor roundtrip advances the transport byte counters by at
    /// least one frame in each direction. `>=` deltas — the registry is
    /// process-global and other tests in this binary send frames too.
    #[tokio::test]
    async fn roundtrip_advances_metric_byte_counters() {
        let sent_before = cascadia_metrics::TRANSPORT_SENT_BYTES_TOTAL
            .with_label_values(&["tensor"])
            .get();
        let recv_before = cascadia_metrics::TRANSPORT_RECV_BYTES_TOTAL
            .with_label_values(&["tensor"])
            .get();
        // Same before/after treatment for the histograms. These two are
        // process-global and UNLABELLED, so a bare `>= 1` would be satisfied
        // by any other roundtrip test in this binary — it would hold even
        // with both `observe` calls deleted.
        let send_samples_before = cascadia_metrics::TRANSPORT_SEND_SECONDS.get_sample_count();
        let recv_samples_before =
            cascadia_metrics::TRANSPORT_RECV_PAYLOAD_SECONDS.get_sample_count();
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv().await.unwrap()
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let payload = vec![0u8, 0, 128, 63, 0, 0, 0, 64];
        let tensor = Tensor::from_2d(DType::F32, 1, 2, payload);
        client.send(&tensor).await.unwrap();
        h.await.unwrap();

        let frame = (HEADER_SIZE + 8) as u64;
        let sent_after = cascadia_metrics::TRANSPORT_SENT_BYTES_TOTAL
            .with_label_values(&["tensor"])
            .get();
        let recv_after = cascadia_metrics::TRANSPORT_RECV_BYTES_TOTAL
            .with_label_values(&["tensor"])
            .get();
        assert!(
            sent_after >= sent_before + frame,
            "{sent_before}→{sent_after}"
        );
        assert!(
            recv_after >= recv_before + frame,
            "{recv_before}→{recv_after}"
        );
        let send_samples_after = cascadia_metrics::TRANSPORT_SEND_SECONDS.get_sample_count();
        let recv_samples_after =
            cascadia_metrics::TRANSPORT_RECV_PAYLOAD_SECONDS.get_sample_count();
        assert!(
            send_samples_after > send_samples_before,
            "send histogram took no sample ({send_samples_before}→{send_samples_after})"
        );
        assert!(
            recv_samples_after > recv_samples_before,
            "recv histogram took no sample ({recv_samples_before}→{recv_samples_after})"
        );
    }

    #[tokio::test]
    async fn roundtrip_i64_3d() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let (got, _) = server.recv().await.unwrap();
            got
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let payload: Vec<u8> = (0..2 * 3 * 4 * 8).map(|i| (i % 256) as u8).collect();
        let tensor = Tensor::new(DType::I64, [2, 3, 4], payload.clone());
        client.send(&tensor).await.unwrap();
        let got = h.await.unwrap();
        assert_eq!(got.shape, [2, 3, 4]);
        assert_eq!(got.data, payload);
    }

    #[tokio::test]
    async fn connect_timeout_to_unbound_port() {
        let mut client = ActivationClient::new("127.0.0.1", 1);
        let res = client
            .connect_with_timeout(Duration::from_millis(200))
            .await;
        assert!(res.is_err());
    }

    #[test]
    fn dtype_from_code() {
        assert_eq!(DType::from_code(0), DType::F32);
        assert_eq!(DType::from_code(1), DType::F16);
        assert_eq!(DType::from_code(2), DType::I8);
        assert_eq!(DType::from_code(3), DType::I32);
        assert_eq!(DType::from_code(4), DType::I64);
        assert_eq!(DType::from_code(99), DType::F32);
    }

    #[test]
    fn bytes_per_element() {
        assert_eq!(DType::F32.bytes_per_element(), 4);
        assert_eq!(DType::F16.bytes_per_element(), 2);
        assert_eq!(DType::I8.bytes_per_element(), 1);
        assert_eq!(DType::I32.bytes_per_element(), 4);
        assert_eq!(DType::I64.bytes_per_element(), 8);
    }

    /// Serializes tests that mutate the global activation timeout.
    static TIMEOUT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A pipeline tail is idle between requests by design; waiting for the
    /// NEXT frame longer than the recv timeout must not kill the socket.
    #[tokio::test]
    async fn idle_gap_longer_than_timeout_does_not_kill_recv() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv().await
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        tokio::time::sleep(Duration::from_millis(2500)).await; // idle > timeout
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        client.send(&tensor).await.unwrap();
        let got = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            got.is_ok(),
            "idle wait for the next frame must not time out: {:?}",
            got.err()
        );
    }

    /// A MID-TASK reply (`recv_reply`) is the opposite contract: the peer
    /// owes us a prompt response, so a silent peer must fail fast instead
    /// of blocking the engine's step loop forever with the task slot held
    /// (overload-backlog Item 5).
    #[tokio::test]
    async fn reply_wait_longer_than_timeout_fails_fast() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let started = std::time::Instant::now();
            let res = server.recv_reply().await;
            (res, started.elapsed())
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        // Send nothing: the "reply" never comes.
        let (got, waited) = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            got.is_err(),
            "a missing mid-task reply must time out, got {got:?}"
        );
        assert!(
            waited < Duration::from_secs(5),
            "must fail within ~the recv timeout, waited {waited:?}"
        );
    }

    /// Happy path: a reply arriving within the deadline is received normally.
    #[tokio::test]
    async fn reply_within_timeout_succeeds() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(2);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv_reply().await
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        client.send(&tensor).await.unwrap();
        let got = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            got.is_ok(),
            "in-deadline reply must succeed: {:?}",
            got.err()
        );
    }

    /// A timed-out reply leaves the stream in an unknown framing state — a
    /// late-but-healthy reply could otherwise be consumed by the NEXT task
    /// as fresh data (silent cross-task corruption). The connection must be
    /// poisoned: later recvs fail fast with NotConnected.
    #[tokio::test]
    async fn reply_timeout_poisons_connection() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let first = server.recv_reply().await;
            let second = server.recv().await;
            (first, second)
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        tokio::time::sleep(Duration::from_millis(2500)).await; // miss the 1s deadline
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        let _ = client.send(&tensor).await; // late reply — server may have hung up
        let (first, second) = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            first.is_err(),
            "the late reply must time out, got {first:?}"
        );
        assert!(
            matches!(second, Err(TransportError::NotConnected)),
            "a poisoned connection must fail fast, not serve the stale frame: {second:?}"
        );
    }

    /// A prefill reply legitimately includes the remaining stages'
    /// whole-prompt compute — it gets the widened budget, not the
    /// single-frame deadline.
    #[tokio::test]
    async fn prefill_reply_outlives_base_timeout() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv_reply_prefill().await
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        // > 1s base deadline, < the 10x prefill budget.
        tokio::time::sleep(Duration::from_millis(2500)).await;
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        client.send(&tensor).await.unwrap();
        let got = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            got.is_ok(),
            "a slow-but-in-budget prefill reply must succeed: {:?}",
            got.err()
        );
    }

    /// Client twin of `reply_wait_longer_than_timeout_fails_fast`: the
    /// engine's downstream leg is an `ActivationClient`, and its reply methods
    /// are separate near-verbatim copies of the server's — pin them
    ///
    /// (Production users of these client reply methods are `gemma4`'s
    /// `recv_token_from_downstream` and the ov-runtime PACKED exchange. The
    /// ov-runtime's non-packed token wait uses `recv_token` instead, which is
    /// covered by `recv_token_frame_start_timeout_is_nonfatal_then_retryable`.)
    /// independently so the twins can't drift apart.
    #[tokio::test]
    async fn client_reply_wait_longer_than_timeout_fails_fast() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            // Send nothing: the "reply" never comes. Outlive the 1s deadline
            // so the client hits the timeout path, not a clean EOF.
            tokio::time::sleep(Duration::from_secs(2)).await;
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let started = std::time::Instant::now();
        let got = client.recv_reply().await;
        let waited = started.elapsed();
        h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            got.is_err(),
            "a missing mid-task reply must time out, got {got:?}"
        );
        assert!(
            waited < Duration::from_secs(5),
            "must fail within ~the recv timeout, waited {waited:?}"
        );
    }

    /// Client twin of `reply_timeout_poisons_connection`: a timed-out reply
    /// on the downstream leg must poison the client's socket so a late
    /// reply can't be consumed by the NEXT task as fresh data.
    #[tokio::test]
    async fn client_reply_timeout_poisons_connection() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            tokio::time::sleep(Duration::from_millis(2500)).await; // miss the 1s deadline
            let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
            let _ = server.send(&tensor).await; // late reply — client may have hung up
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let first = client.recv_reply().await;
        let second = client.recv().await;
        h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            first.is_err(),
            "the late reply must time out, got {first:?}"
        );
        assert!(
            matches!(second, Err(TransportError::NotConnected)),
            "a poisoned connection must fail fast, not serve the stale frame: {second:?}"
        );
    }

    /// Once a frame has started, a stalled peer must still hit the timeout
    /// (slow-loris / wedged-peer bound is preserved).
    #[tokio::test]
    async fn mid_frame_stall_still_times_out() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv().await
        });
        let mut sock = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        sock.write_all(&[0u8; 4]).await.unwrap(); // partial header, then stall
        sock.flush().await.unwrap();
        let got = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(got.is_err(), "partial frame then stall must still time out");
    }

    /// #40: `recv_token` (active-response recv) on a connected-but-silent peer
    /// must return the NON-fatal `FrameStartTimeout` within the bounded deadline
    /// WITHOUT dropping the socket — so an orphaned token-wait releases the
    /// engine lock yet the once-dialed downstream socket survives, and a retry on the
    /// SAME socket reads the token once it arrives.
    #[tokio::test]
    async fn recv_token_frame_start_timeout_is_nonfatal_then_retryable() {
        recv_token_frame_start_timeout_case(None).await;
    }

    /// UDS twin of `recv_token_frame_start_timeout_is_nonfatal_then_retryable`.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_recv_token_frame_start_timeout_is_nonfatal_then_retryable() {
        recv_token_frame_start_timeout_case(Some("tokstart")).await;
    }

    async fn recv_token_frame_start_timeout_case(uds_tag: Option<&str>) {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1); // bounds the body read; frame-start uses the explicit arg
        let (mut server, mut client) = connected_pair(uds_tag).await;

        // 1) silent peer → bounded frame-start times out NON-fatally; socket kept.
        let t0 = Instant::now();
        let err = client
            .recv_token(Duration::from_millis(200))
            .await
            .unwrap_err();
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "the bounded wait must honour its deadline, took {:?}",
            t0.elapsed()
        );
        assert!(
            matches!(err, TransportError::FrameStartTimeout(_)),
            "expected non-fatal FrameStartTimeout, got {err:?}"
        );
        assert!(
            client.sock.is_some(),
            "a non-fatal frame-start timeout must NOT drop the socket"
        );

        // 2) peer now sends the token → retry on the SAME socket succeeds.
        // Shaped like the ov-runtime's real token frame (I32 [1,1,2] =
        // [token, seq]); the transport is format-agnostic, but a reader
        // cross-referencing the engine shouldn't trip over a stale shape here.
        let mut payload = 7i32.to_le_bytes().to_vec();
        payload.extend_from_slice(&3i32.to_le_bytes());
        let token = Tensor::new(DType::I32, [1, 1, 2], payload);
        server.send(&token).await.unwrap();
        let (got, _) = client.recv_token(Duration::from_secs(2)).await.unwrap();
        set_activation_timeout_secs(0);
        assert_eq!(
            got.data, token.data,
            "retry must read the whole frame on the surviving socket"
        );
    }

    /// #40: a peer that DRIBBLES a partial header and then wedges must not
    /// escape the caller's deadline. Charging only the frame start left the
    /// header remainder and the body each running under a fresh full
    /// `recv_timeout`, so the caller's engine mutex was held for
    /// `deadline + 2 × recv_timeout` — with `recv_timeout` at the rig's 120s
    /// that is 360s against a documented 120s ceiling, i.e. worse than the
    /// unbounded path this recv replaced.
    ///
    /// The bound is `deadline + FRAME_PHASE_GRACE`, not `deadline`: once the
    /// frame has started the tail phases get a floor so a first byte landing at
    /// the deadline edge can't be handed an epsilon budget and fatally drop a
    /// socket the engine cannot re-dial.
    #[tokio::test]
    async fn recv_token_partial_header_still_honors_the_overall_deadline() {
        recv_token_partial_header_case(None).await;
    }

    /// UDS twin of `recv_token_partial_header_still_honors_the_overall_deadline`.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_recv_token_partial_header_still_honors_the_overall_deadline() {
        recv_token_partial_header_case(Some("tokhdr")).await;
    }

    async fn recv_token_partial_header_case(uds_tag: Option<&str>) {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        // Deliberately LARGE relative to the deadline: if any phase escapes the
        // overall deadline it runs for this long instead, which the bound below
        // catches. Pre-fix this test observed ~recv_timeout, not ~deadline.
        set_activation_timeout_secs(30);
        let (mut server, mut client) = connected_pair(uds_tag).await;

        // 4 of the HEADER_SIZE bytes, then silence forever.
        server.send_raw(&[0u8; 4]).await.unwrap();

        let t0 = Instant::now();
        let err = client
            .recv_token(Duration::from_millis(200))
            .await
            .unwrap_err();
        let elapsed = t0.elapsed();
        set_activation_timeout_secs(0);

        // Mid-frame: alignment lost, so this is correctly FATAL and the socket
        // goes. What must hold is that it happened on OUR deadline's clock.
        assert!(
            matches!(err, TransportError::Io(_)),
            "a mid-frame stall must stay fatal, got {err:?}"
        );
        assert!(
            elapsed < Duration::from_millis(200) + FRAME_PHASE_GRACE + Duration::from_secs(2),
            "partial header escaped the overall deadline: {elapsed:?}"
        );
    }

    #[test]
    fn frame_idle_ceiling_precedence_config_over_env_over_default() {
        // unset everywhere -> generous default
        assert_eq!(
            resolve_frame_idle_ceiling(0, None),
            Some(DEFAULT_FRAME_IDLE_CEILING)
        );
        // no config -> env wins; env 0 = no ceiling
        assert_eq!(
            resolve_frame_idle_ceiling(0, Some(30)),
            Some(Duration::from_secs(30))
        );
        assert_eq!(resolve_frame_idle_ceiling(0, Some(0)), None);
        // config (stored as secs+1) wins over env; configured 0 = no ceiling
        assert_eq!(
            resolve_frame_idle_ceiling(6, Some(30)),
            Some(Duration::from_secs(5))
        );
        assert_eq!(resolve_frame_idle_ceiling(1, Some(30)), None);
    }

    #[test]
    fn ceiling_clamped_to_recv_timeout_when_enabled() {
        // ceiling below the recv timeout -> floored at the recv timeout
        assert_eq!(
            clamp_frame_idle_ceiling(Some(Duration::from_secs(5)), Duration::from_secs(60)),
            Some(Duration::from_secs(60))
        );
        // ceiling above the recv timeout -> unchanged
        assert_eq!(
            clamp_frame_idle_ceiling(Some(Duration::from_secs(900)), Duration::from_secs(60)),
            Some(Duration::from_secs(900))
        );
        // 0 = unbounded stays unbounded; the clamp never re-enables it
        assert_eq!(
            clamp_frame_idle_ceiling(None, Duration::from_secs(60)),
            None
        );
        // raised activation timeout drags the default ceiling up with it
        // (frame-start must never be stricter than mid-frame)
        assert_eq!(
            clamp_frame_idle_ceiling(Some(DEFAULT_FRAME_IDLE_CEILING), Duration::from_secs(1200)),
            Some(Duration::from_secs(1200))
        );
    }

    /// A black-holed peer (connected, silent, no FIN/RST) must hit the
    /// frame-start idle ceiling instead of blocking recv forever.
    #[tokio::test]
    async fn frame_start_idle_ceiling_fires_on_silent_peer() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_frame_idle_ceiling_secs(1);
        set_activation_timeout_secs(1); // keep the 1s ceiling under the clamp
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv().await
        });
        // Connect, then go silent — never send a byte.
        let _sock = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let got = h.await.unwrap();
        set_frame_idle_ceiling_secs(0);
        set_activation_timeout_secs(0);
        match got {
            Err(TransportError::FrameIdleCeiling(_)) => {}
            other => panic!("expected FrameIdleCeiling, got {other:?}"),
        }
    }

    /// A ceiling fire must kill the connection: the next recv on the same
    /// server fails fast with NotConnected, and a frame the black-holed
    /// peer sends late must never be readable as a valid frame (it would
    /// otherwise leak into the NEXT request — token frames carry no task
    /// id).
    #[tokio::test]
    async fn ceiling_fire_is_connection_fatal() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_frame_idle_ceiling_secs(1);
        set_activation_timeout_secs(1);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        // Connect, then go silent — never send a byte.
        let mut peer = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        server.accept().await.unwrap();
        let first = server.recv().await;
        assert!(
            matches!(first, Err(TransportError::FrameIdleCeiling(_))),
            "expected FrameIdleCeiling, got {first:?}"
        );
        // The abandoned frame arrives LATE, after the ceiling fired.
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        let _ = send_tensor(&mut peer, &tensor).await; // peer may already see RST
                                                       // Subsequent use must fail fast on a dead connection — the late
                                                       // frame must NOT come back as a valid frame.
        let start = Instant::now();
        let second = server.recv().await;
        set_frame_idle_ceiling_secs(0);
        set_activation_timeout_secs(0);
        assert!(
            matches!(second, Err(TransportError::NotConnected)),
            "recv after ceiling fire must fail NotConnected, got {second:?}"
        );
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "recv after ceiling fire must fail fast"
        );
    }

    #[test]
    fn recv_error_fatal_classification() {
        // Frame-start ceiling: fatal (black-holed peer).
        assert!(recv_error_is_connection_fatal(
            &TransportError::FrameIdleCeiling(Duration::from_secs(1))
        ));
        // Mid-frame deadline surfaces as Io(TimedOut): fatal (half frame
        // left on the wire would desync the next read).
        assert!(recv_error_is_connection_fatal(&TransportError::Io(
            io::Error::new(io::ErrorKind::TimedOut, "recv_exact timed out")
        )));
        // Clean EOF: NOT fatal — the next call fails cleanly on its own.
        assert!(!recv_error_is_connection_fatal(
            &TransportError::SocketClosed
        ));
        // Peer crash: RST / broken pipe / aborted / unexpected EOF all leave
        // the socket dead — fatal so the owner drops it (the dominant
        // dead-peer case).
        for kind in [
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::BrokenPipe,
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::UnexpectedEof,
        ] {
            assert!(
                recv_error_is_connection_fatal(&TransportError::Io(io::Error::new(kind, "peer"))),
                "expected fatal: {kind:?}"
            );
        }
        // An unrelated Io kind (e.g. would-block) is NOT fatal here.
        assert!(!recv_error_is_connection_fatal(&TransportError::Io(
            io::Error::new(io::ErrorKind::WouldBlock, "retryable")
        )));
        // #40: the bounded frame-start wait timing out is NON-fatal + retryable —
        // ZERO bytes were consumed (cancel-safe read), so the socket stays aligned
        // and the caller re-issues. Pin this so a future refactor can't silently
        // reclassify it as fatal (which would drop the once-dialed engine loopback).
        assert!(!recv_error_is_connection_fatal(
            &TransportError::FrameStartTimeout(Duration::from_secs(1))
        ));
    }

    /// A mid-frame stall (header arrives, payload never does, past the recv
    /// timeout) must be connection-fatal: the half-consumed frame leaves the
    /// wire desynced, so the next recv must fail fast with NotConnected, and
    /// a late completion of that frame must never be read back as valid.
    #[tokio::test]
    async fn mid_frame_stall_is_connection_fatal() {
        mid_frame_stall_case(None).await;
    }

    /// UDS twin of `mid_frame_stall_is_connection_fatal`.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_mid_frame_stall_is_connection_fatal() {
        mid_frame_stall_case(Some("stall")).await;
    }

    async fn mid_frame_stall_case(uds_tag: Option<&str>) {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        // Keep the frame-start ceiling well above the recv timeout so the
        // first read (the header) is NOT what fires — we want the mid-frame
        // deadline to be the trigger.
        set_frame_idle_ceiling_secs(60);
        let (mut server, mut peer) = server_with_raw_peer(uds_tag).await;

        // Send a complete, valid header for an 8-byte f32 [1,1,2] payload,
        // then stall — never send the payload. recv_exact_frame_start reads
        // the header, recv_tensor then blocks in recv_exact for the body.
        peer.write_all(&f32_1x2_header()).await.unwrap();
        peer.flush().await.unwrap();

        let first = server.recv().await;
        assert!(
            matches!(&first, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::TimedOut),
            "expected mid-frame Io(TimedOut), got {first:?}"
        );

        // The peer finally sends the rest of the abandoned frame, late.
        peer.write_all(&[0, 0, 128, 63, 0, 0, 0, 64]).await.ok();
        peer.flush().await.ok();

        // The socket must already be dead: the next recv fails fast with
        // NotConnected, NOT a corrupt frame read from the late payload.
        let start = Instant::now();
        let second = server.recv().await;
        set_activation_timeout_secs(0);
        set_frame_idle_ceiling_secs(0);
        assert!(
            matches!(second, Err(TransportError::NotConnected)),
            "recv after mid-frame stall must fail NotConnected, got {second:?}"
        );
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "recv after mid-frame stall must fail fast (socket already dropped)"
        );
    }

    /// A valid header for an 8-byte f32 [1,1,2] payload.
    fn f32_1x2_header() -> [u8; HEADER_SIZE] {
        let mut header = [0u8; HEADER_SIZE];
        header[0..4].copy_from_slice(&8u32.to_be_bytes()); // payload_len
        header[4..8].copy_from_slice(&(DType::F32 as u32).to_be_bytes());
        header[8..12].copy_from_slice(&1u32.to_be_bytes());
        header[12..16].copy_from_slice(&1u32.to_be_bytes());
        header[16..20].copy_from_slice(&2u32.to_be_bytes());
        header
    }

    /// Started server's address: a UDS temp path when `uds_tag` is set,
    /// else TCP loopback on an ephemeral port.
    async fn started_server(uds_tag: Option<&str>) -> (ActivationServer, TransportAddr) {
        let addr = match uds_tag {
            #[cfg(unix)]
            Some(tag) => {
                let path = test_sock_path(tag);
                let _ = std::fs::remove_file(&path);
                TransportAddr::Unix(path)
            }
            #[cfg(not(unix))]
            Some(_) => unreachable!("UDS tests are cfg(unix)"),
            None => TransportAddr::Tcp {
                host: "127.0.0.1".into(),
                port: 0,
            },
        };
        let mut server = ActivationServer::for_addr(addr.clone());
        server.start().await.unwrap();
        let addr = match addr {
            TransportAddr::Tcp { host, .. } => TransportAddr::Tcp {
                host,
                port: server.port(),
            },
            unix => unix,
        };
        (server, addr)
    }

    /// Server + connected `ActivationClient` over UDS or TCP (see
    /// [`started_server`]).
    async fn connected_pair(uds_tag: Option<&str>) -> (ActivationServer, ActivationClient) {
        let (mut server, addr) = started_server(uds_tag).await;
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server
        });
        let mut client = ActivationClient::for_addr(addr);
        client.connect().await.unwrap();
        (h.await.unwrap(), client)
    }

    /// Server + a raw (framing-free) peer stream over UDS or TCP, for tests
    /// that need to write partial frames.
    async fn server_with_raw_peer(uds_tag: Option<&str>) -> (ActivationServer, ActivationStream) {
        let (mut server, addr) = started_server(uds_tag).await;
        let peer = match &addr {
            TransportAddr::Tcp { host, port } => {
                ActivationStream::Tcp(TcpStream::connect((host.as_str(), *port)).await.unwrap())
            }
            #[cfg(unix)]
            TransportAddr::Unix(path) => {
                ActivationStream::Unix(UnixStream::connect(path).await.unwrap())
            }
            #[cfg(not(unix))]
            TransportAddr::Unix(_) => unreachable!("UDS tests are cfg(unix)"),
        };
        server.accept().await.unwrap();
        (server, peer)
    }

    /// `wait_readable` on one stream flavor: a wait cancelled by a timeout
    /// loses nothing, a ready byte is reported and left on the wire for the
    /// next receive, and EOF is `SocketClosed`.
    async fn wait_readable_contract(uds_tag: Option<&str>) {
        let (mut server, mut peer) = server_with_raw_peer(uds_tag).await;
        let wait = Duration::from_millis(100);
        assert!(
            tokio::time::timeout(wait, server.wait_readable())
                .await
                .is_err(),
            "nothing was sent, so the wait must not finish"
        );
        peer.write_all(&[7, 8, 9]).await.unwrap();
        peer.flush().await.unwrap();
        server.wait_readable().await.unwrap();
        // Readiness consumed nothing: a second wait sees the same bytes.
        server.wait_readable().await.unwrap();
        assert_eq!(server.recv_raw(3).await.unwrap(), vec![7, 8, 9]);
        drop(peer);
        assert!(matches!(
            server.wait_readable().await,
            Err(TransportError::SocketClosed)
        ));
    }

    #[tokio::test]
    async fn tcp_wait_readable_peeks_without_consuming() {
        wait_readable_contract(None).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn uds_wait_readable_peeks_without_consuming() {
        wait_readable_contract(Some("peek")).await;
    }

    /// Real peer death over UDS: the peer sends a header and half the body,
    /// then its socket is dropped. The server's recv must fail (not hang to
    /// the recv timeout, not yield a frame), and so must the next one.
    ///
    /// A clean mid-frame EOF surfaces as `SocketClosed`, which is classified
    /// non-fatal (the socket is kept) — safe, because an EOF'd stream can
    /// never deliver a late frame; the next recv just hits EOF again.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_peer_death_mid_frame_fails_fast() {
        let (mut server, mut peer) = server_with_raw_peer(Some("death")).await;
        peer.write_all(&f32_1x2_header()).await.unwrap();
        peer.write_all(&[0, 0, 128, 63]).await.unwrap(); // 4 of 8 body bytes
        peer.flush().await.unwrap();
        drop(peer);

        let t0 = Instant::now();
        let first = server.recv().await;
        let second = server.recv().await;
        let elapsed = t0.elapsed();
        assert!(
            matches!(first, Err(TransportError::SocketClosed)),
            "peer death mid-frame must fail SocketClosed, got {first:?}"
        );
        assert!(
            matches!(
                second,
                Err(TransportError::SocketClosed | TransportError::NotConnected)
            ),
            "recv after peer death must keep failing, got {second:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "peer death must fail fast, not wait out the recv timeout: {elapsed:?}"
        );
    }

    /// A peer process dying hard sends TCP RST, surfaced on the recv side as
    /// `Io(ConnectionReset)` (the dominant dead-peer case). The owner must
    /// treat that as connection-fatal and drop the socket, so the next recv
    /// fails fast with NotConnected instead of retrying a dead link. Drives
    /// the owner's drop path with the synthesized error a real RST produces
    /// (forcing a true RST portably needs the unstable `set_linger` or an
    /// extra socket crate). The kind→fatal mapping itself is proven by
    /// `recv_error_fatal_classification`.
    #[tokio::test]
    async fn peer_rst_drops_socket_fast_fail() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let _peer = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        server.accept().await.unwrap();
        assert!(server.client.is_some(), "precondition: connection accepted");

        // The recv read returned ConnectionReset (peer RST). The owner drops
        // the socket on this.
        server.drop_connection_if_recv_fatal(Some(&TransportError::Io(io::Error::new(
            io::ErrorKind::ConnectionReset,
            "connection reset by peer",
        ))));
        assert!(
            server.client.is_none(),
            "peer RST must drop the socket so the next call fails fast"
        );

        let start = Instant::now();
        let next = server.recv().await;
        assert!(
            matches!(next, Err(TransportError::NotConnected)),
            "recv after peer RST must fail NotConnected, got {next:?}"
        );
        assert!(
            start.elapsed() < Duration::from_millis(500),
            "recv after peer RST must fail fast"
        );
    }

    // --- TransportAddr parsing (#17 acceptance) ---------------------------

    #[test]
    fn transport_addr_recognizes_all_forms() {
        use std::str::FromStr;
        // Explicit unix: prefix.
        assert_eq!(
            TransportAddr::from_str("unix:/tmp/cascadia-1.sock").unwrap(),
            TransportAddr::Unix(PathBuf::from("/tmp/cascadia-1.sock"))
        );
        // Absolute path.
        assert_eq!(
            TransportAddr::from_str("/tmp/cascadia-1.sock").unwrap(),
            TransportAddr::Unix(PathBuf::from("/tmp/cascadia-1.sock"))
        );
        // Relative path with .sock suffix.
        assert_eq!(
            TransportAddr::from_str("stage-1.sock").unwrap(),
            TransportAddr::Unix(PathBuf::from("stage-1.sock"))
        );
        // IP:port.
        assert_eq!(
            TransportAddr::from_str("127.0.0.1:9100").unwrap(),
            TransportAddr::Tcp {
                host: "127.0.0.1".into(),
                port: 9100
            }
        );
        // hostname:port.
        assert_eq!(
            TransportAddr::from_str("cascadia-matias-03:9100").unwrap(),
            TransportAddr::Tcp {
                host: "cascadia-matias-03".into(),
                port: 9100
            }
        );
        // Rejects: empty unix path, missing port, junk port.
        assert!(TransportAddr::from_str("unix:").is_err());
        assert!(TransportAddr::from_str("justahost").is_err());
        assert!(TransportAddr::from_str("host:notaport").is_err());
    }

    #[test]
    fn transport_addr_is_in_host_only_for_unix_and_loopback() {
        let tcp = |h: &str| TransportAddr::from_host_port(h, 9100);
        assert!(TransportAddr::Unix(PathBuf::from("/tmp/stage-1.sock")).is_in_host());
        assert!(tcp("unix:/tmp/stage-1.sock").is_in_host());
        assert!(tcp("127.0.0.1").is_in_host());
        assert!(tcp("127.1.2.3").is_in_host());
        assert!(tcp("::1").is_in_host());
        assert!(tcp("[::1]").is_in_host());
        assert!(tcp("localhost").is_in_host());
        assert!(tcp("LOCALHOST").is_in_host());
        assert!(!tcp("192.168.1.20").is_in_host());
        assert!(!tcp("100.64.0.7").is_in_host());
        assert!(!tcp("0.0.0.0").is_in_host());
        assert!(!tcp("cascadia-matias-03").is_in_host());
    }

    #[test]
    fn from_host_port_matches_the_peer_endpoint_seam() {
        // The (host, port) forms the CLI/PeerEndpoint plumbing carries.
        assert_eq!(
            TransportAddr::from_host_port("unix:/tmp/x.sock", 0),
            TransportAddr::Unix(PathBuf::from("/tmp/x.sock"))
        );
        assert_eq!(
            TransportAddr::from_host_port("/tmp/x.sock", 9100),
            TransportAddr::Unix(PathBuf::from("/tmp/x.sock"))
        );
        assert_eq!(
            TransportAddr::from_host_port("10.0.0.2", 9100),
            TransportAddr::Tcp {
                host: "10.0.0.2".into(),
                port: 9100
            }
        );
        // A bare `unix:` classifies as unix (never as a TCP host named
        // "unix:") but fails check() before any bind/connect.
        let empty = TransportAddr::from_host_port("unix:", 0);
        assert!(empty.is_unix());
        assert!(matches!(empty.check(), Err(TransportError::InvalidAddr(_))));
        assert!(TransportAddr::from_host_port("/tmp/x.sock", 0)
            .check()
            .is_ok());
    }

    #[tokio::test]
    async fn empty_unix_path_fails_fast_at_start_and_connect() {
        let mut server = ActivationServer::new("unix:", 0);
        assert!(matches!(
            server.start().await,
            Err(TransportError::InvalidAddr(_))
        ));
        let mut client = ActivationClient::new("unix:", 0);
        let start = Instant::now();
        assert!(matches!(
            client.connect_with_timeout(Duration::from_secs(5)).await,
            Err(TransportError::InvalidAddr(_))
        ));
        assert!(start.elapsed() < Duration::from_secs(1), "must not retry");
    }

    // --- Unix-domain-socket transport (#17) --------------------------------

    /// Per-test socket path in a short tmp dir (macOS sun_path caps at 104
    /// bytes; the default TMPDIR + a long test name can exceed it).
    #[cfg(unix)]
    fn test_sock_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("cascadia-uds-tests");
        let _ = std::fs::create_dir_all(&dir);
        dir.join(format!("{tag}-{}.sock", std::process::id()))
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn uds_roundtrip_f32_2d() {
        let sock_path = test_sock_path("roundtrip");
        let _ = std::fs::remove_file(&sock_path);
        let mut server = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        server.start().await.unwrap();
        assert_eq!(server.port(), 0, "unix listeners have no TCP port");

        let addr = format!("unix:{}", sock_path.display());
        let server_handle = tokio::spawn(async move {
            server.accept().await.unwrap();
            let (got, _) = server.recv().await.unwrap();
            server.close().await;
            got
        });

        let mut client = ActivationClient::new(addr, 0);
        client.connect().await.unwrap();
        let payload = vec![0u8, 0, 128, 63, 0, 0, 0, 64]; // f32: 1.0, 2.0
        let tensor = Tensor::from_2d(DType::F32, 1, 2, payload.clone());
        client.send(&tensor).await.unwrap();
        let got = server_handle.await.unwrap();
        assert_eq!(got.dtype, DType::F32);
        assert_eq!(got.shape, [1, 1, 2]);
        assert_eq!(got.data, payload);
        assert!(
            !sock_path.exists(),
            "close() must unlink the socket file it bound"
        );
    }

    /// Raw control bytes (the dist-spec frame protocol) over UDS.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_raw_bytes_roundtrip() {
        let sock_path = test_sock_path("raw");
        let _ = std::fs::remove_file(&sock_path);
        let mut server = ActivationServer::new(sock_path.display().to_string(), 0);
        server.start().await.unwrap();
        let addr = sock_path.display().to_string();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let kind = server.recv_raw(4).await.unwrap();
            server.send_raw(&[9, 9]).await.unwrap();
            kind
        });
        let mut client = ActivationClient::new(addr, 0);
        client.connect().await.unwrap();
        client.send_raw(&[1, 2, 3, 4]).await.unwrap();
        let reply = client.recv_raw(2).await.unwrap();
        let kind = h.await.unwrap();
        assert_eq!(kind, vec![1, 2, 3, 4]);
        assert_eq!(reply, vec![9, 9]);
    }

    /// A stale socket file from a crashed prior run must be unlinked and
    /// re-bound automatically (#17 acceptance: crash recovery).
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_stale_socket_is_unlinked_and_rebound() {
        let sock_path = test_sock_path("stale");
        let _ = std::fs::remove_file(&sock_path);
        // Simulate the crash: bind a socket, then close the listening fd and
        // release the path lock (the kernel does both when a process dies)
        // while leaking the socket file (Drop would unlink it).
        let mut first = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        first.start().await.unwrap();
        drop(first.listener.take());
        drop(first.owned_unix_path.take().map(|owned| owned.lock));
        std::mem::forget(first);
        assert!(sock_path.exists(), "precondition: stale socket file left");

        let mut second = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        second
            .start()
            .await
            .expect("stale socket must be unlinked and re-bound");
        second.close().await;
        let _ = std::fs::remove_file(&sock_path);
    }

    /// A LIVE socket at the path (another stage still listening) must not
    /// be unlinked and hijacked: the second bind fails with AddrInUse and
    /// the first server keeps its socket.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_live_socket_is_not_hijacked() {
        let sock_path = test_sock_path("live");
        let _ = std::fs::remove_file(&sock_path);
        let addr = format!("unix:{}", sock_path.display());
        let mut first = ActivationServer::new(addr.clone(), 0);
        first.start().await.unwrap();

        let mut second = ActivationServer::new(addr.clone(), 0);
        let res = second.start().await;
        assert!(
            matches!(&res, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::AddrInUse),
            "binding over a live socket must fail AddrInUse, got {res:?}"
        );
        drop(second);
        assert!(sock_path.exists(), "the live socket file must survive");

        // The first server is still reachable, and the refused second bind
        // left nothing in its backlog: its single accept() — engines accept
        // their upstream exactly once — gets the real client, not a phantom
        // connection that would read as a dead upstream.
        let h = tokio::spawn(async move {
            first.accept().await.unwrap();
            let got = first.recv_raw(2).await.unwrap();
            first.close().await;
            got
        });
        let mut client = ActivationClient::new(addr, 0);
        client
            .connect_with_timeout(Duration::from_secs(2))
            .await
            .unwrap();
        client.send_raw(&[4, 2]).await.unwrap();
        assert_eq!(h.await.unwrap(), vec![4, 2]);
    }

    /// If the path is replaced behind our back (A's file unlinked, some
    /// other listener that bypasses the path lock re-binds it), dropping A
    /// must NOT delete that listener's file.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_drop_does_not_unlink_a_replaced_socket() {
        let sock_path = test_sock_path("replaced");
        let _ = std::fs::remove_file(&sock_path);
        let addr = format!("unix:{}", sock_path.display());
        let mut a = ActivationServer::new(addr, 0);
        a.start().await.unwrap();
        std::fs::remove_file(&sock_path).unwrap();
        let foreign = std::os::unix::net::UnixListener::bind(&sock_path).unwrap();

        drop(a);
        assert!(
            sock_path.exists(),
            "dropping A must not unlink a foreign socket at the same path"
        );
        drop(foreign);
        let _ = std::fs::remove_file(&sock_path);
    }

    /// The path lock is released on close: a new server can take over a
    /// path whose previous owner shut down cleanly.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_path_lock_released_on_close() {
        let sock_path = test_sock_path("relock");
        let _ = std::fs::remove_file(&sock_path);
        let addr = format!("unix:{}", sock_path.display());
        let mut a = ActivationServer::new(addr.clone(), 0);
        a.start().await.unwrap();
        a.close().await;
        let mut b = ActivationServer::new(addr, 0);
        b.start()
            .await
            .expect("a closed server must release the path lock");
        b.close().await;
    }

    /// A path too long for `sun_path` is a config error: both sides must
    /// fail fast with InvalidAddr naming the limit, not retry for the whole
    /// connect timeout.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_overlong_path_fails_fast() {
        let long = PathBuf::from(format!("/tmp/{}.sock", "x".repeat(SUN_PATH_LEN)));
        let addr = format!("unix:{}", long.display());

        let mut server = ActivationServer::new(addr.clone(), 0);
        let res = server.start().await;
        assert!(
            matches!(&res, Err(TransportError::InvalidAddr(m)) if m.contains("limit")),
            "overlong bind path must fail InvalidAddr, got {res:?}"
        );

        let mut client = ActivationClient::new(addr, 0);
        let t0 = Instant::now();
        let res = client.connect_with_timeout(Duration::from_secs(10)).await;
        assert!(
            matches!(&res, Err(TransportError::InvalidAddr(_))),
            "overlong connect path must fail InvalidAddr, got {res:?}"
        );
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "overlong path must fail fast, took {:?}",
            t0.elapsed()
        );
    }

    /// A permission-denied socket path is deterministic: the dialer must
    /// surface it immediately instead of retrying for the whole timeout.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_connect_permission_denied_fails_fast() {
        use std::os::unix::fs::PermissionsExt;
        let dir = test_sock_path("noperm").with_extension("d");
        let _ = std::fs::create_dir_all(&dir);
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o000)).unwrap();
        // root ignores directory permissions — nothing to test there.
        if std::fs::read_dir(&dir).is_ok() {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
            let _ = std::fs::remove_dir(&dir);
            return;
        }
        let mut client = ActivationClient::new(format!("unix:{}/s.sock", dir.display()), 0);
        let t0 = Instant::now();
        let res = client.connect_with_timeout(Duration::from_secs(10)).await;
        let elapsed = t0.elapsed();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let _ = std::fs::remove_dir(&dir);
        assert!(
            matches!(&res, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::PermissionDenied),
            "expected Io(PermissionDenied), got {res:?}"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "permission denied must fail fast, took {elapsed:?}"
        );
    }

    /// A REGULAR file at the socket path must NOT be deleted — fail loud.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_refuses_to_unlink_non_socket_file() {
        let sock_path = test_sock_path("nonsock");
        std::fs::write(&sock_path, b"precious data").unwrap();
        let mut server = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        let res = server.start().await;
        assert!(
            matches!(res, Err(TransportError::NotASocketFile(_))),
            "must refuse to clobber a regular file: {res:?}"
        );
        assert_eq!(
            std::fs::read(&sock_path).unwrap(),
            b"precious data",
            "the file must be untouched"
        );
        let _ = std::fs::remove_file(&sock_path);
    }

    /// The bound socket must be owner-only (0600) — it is an
    /// unauthenticated pipeline endpoint on a possibly-shared box.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_socket_mode_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let sock_path = test_sock_path("mode");
        let _ = std::fs::remove_file(&sock_path);
        let mut server = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        server.start().await.unwrap();
        let mode = std::fs::metadata(&sock_path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "socket mode {:o}", mode & 0o777);
        server.close().await;
    }

    /// The dialer's retry loop must wait out a not-yet-bound UDS peer the
    /// same way it waits for a not-yet-listening TCP peer (downstream-first
    /// startup contract).
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_connect_retries_until_server_binds() {
        let sock_path = test_sock_path("retry");
        let _ = std::fs::remove_file(&sock_path);
        let addr = format!("unix:{}", sock_path.display());
        let dial_addr = addr.clone();
        let dialer = tokio::spawn(async move {
            let mut client = ActivationClient::new(dial_addr, 0);
            client
                .connect_with_timeout(Duration::from_secs(10))
                .await
                .map(|_| client)
        });
        // Bind late: the client must be mid-retry by now.
        tokio::time::sleep(Duration::from_millis(1200)).await;
        let mut server = ActivationServer::new(addr, 0);
        server.start().await.unwrap();
        server.accept().await.unwrap();
        let mut client = dialer
            .await
            .unwrap()
            .expect("late-bound unix peer must be reachable via the retry loop");
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        client.send(&tensor).await.unwrap();
        let (got, _) = server.recv().await.unwrap();
        assert_eq!(got.data, tensor.data);
        server.close().await;
    }

    /// Reply-deadline semantics are flavor-independent: a silent UDS peer
    /// that owes a mid-task reply must fail fast and poison the connection,
    /// exactly like TCP.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_reply_timeout_fails_fast_and_poisons() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let sock_path = test_sock_path("reply");
        let _ = std::fs::remove_file(&sock_path);
        let mut server = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        server.start().await.unwrap();
        let addr = format!("unix:{}", sock_path.display());
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let first = server.recv_reply().await;
            let second = server.recv().await;
            (first, second)
        });
        let mut client = ActivationClient::new(addr, 0);
        client.connect().await.unwrap();
        // Send nothing: the reply never comes.
        let (first, second) = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(first.is_err(), "missing reply must time out, got {first:?}");
        assert!(
            matches!(second, Err(TransportError::NotConnected)),
            "poisoned unix connection must fail fast: {second:?}"
        );
    }

    /// Idle-tolerance parity: an idle gap longer than the strict recv
    /// timeout must not kill a UDS link waiting for its NEXT frame.
    #[cfg(unix)]
    #[tokio::test]
    async fn uds_idle_gap_longer_than_timeout_does_not_kill_recv() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        let sock_path = test_sock_path("idle");
        let _ = std::fs::remove_file(&sock_path);
        let mut server = ActivationServer::new(format!("unix:{}", sock_path.display()), 0);
        server.start().await.unwrap();
        let addr = format!("unix:{}", sock_path.display());
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv().await
        });
        let mut client = ActivationClient::new(addr, 0);
        client.connect().await.unwrap();
        tokio::time::sleep(Duration::from_millis(2500)).await; // idle > timeout
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        client.send(&tensor).await.unwrap();
        let got = h.await.unwrap();
        set_activation_timeout_secs(0);
        assert!(
            got.is_ok(),
            "idle unix link must not time out waiting for the next frame: {:?}",
            got.err()
        );
    }

    /// The ceiling must not erode the idle-tolerance guarantee: an idle
    /// gap longer than the strict recv timeout but under the (generous)
    /// ceiling still delivers the next frame intact.
    #[tokio::test]
    async fn generous_idle_ceiling_does_not_fire_on_idle_gap() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        set_frame_idle_ceiling_secs(60);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server.recv().await
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        tokio::time::sleep(Duration::from_millis(2500)).await; // idle > timeout
        let tensor = Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64]);
        client.send(&tensor).await.unwrap();
        let got = h.await.unwrap();
        set_activation_timeout_secs(0);
        set_frame_idle_ceiling_secs(0);
        assert!(
            got.is_ok(),
            "idle gap under the ceiling must not time out: {:?}",
            got.err()
        );
    }

    fn f32_header(elems: u32) -> [u8; HEADER_SIZE] {
        let mut h = [0u8; HEADER_SIZE];
        h[0..4].copy_from_slice(&(elems * 4).to_be_bytes());
        h[4..8].copy_from_slice(&(DType::F32 as u32).to_be_bytes());
        h[8..12].copy_from_slice(&1u32.to_be_bytes());
        h[12..16].copy_from_slice(&1u32.to_be_bytes());
        h[16..20].copy_from_slice(&elems.to_be_bytes());
        h
    }

    /// The body of a rejected frame is still on the wire, so the next read
    /// would parse tensor bytes as a header. The connection has to go.
    async fn rejected_frame_case(
        header: [u8; HEADER_SIZE],
        uds_tag: Option<&str>,
    ) -> TransportError {
        let (mut server, mut peer) = server_with_raw_peer(uds_tag).await;
        peer.write_all(&header).await.unwrap();
        peer.write_all(&[0xAB; 4096]).await.unwrap();
        peer.flush().await.unwrap();
        let first = server.recv().await.expect_err("frame must be rejected");
        let second = server.recv().await;
        assert!(
            matches!(second, Err(TransportError::NotConnected)),
            "the next recv must not read the rejected frame's body, got {second:?}"
        );
        first
    }

    #[tokio::test]
    async fn oversized_frame_drops_the_connection() {
        let elems = (MAX_TENSOR_BYTES / 4 + 1) as u32;
        let err = rejected_frame_case(f32_header(elems), None).await;
        assert!(
            matches!(err, TransportError::PayloadTooLarge(_)),
            "got {err:?}"
        );
    }

    #[tokio::test]
    async fn shape_mismatch_is_malformed_and_drops_the_connection() {
        let mut header = f32_header(4);
        header[16..20].copy_from_slice(&5u32.to_be_bytes());
        let err = rejected_frame_case(header, None).await;
        assert!(
            matches!(
                err,
                TransportError::MalformedFrame {
                    payload_len: 16,
                    shape: [1, 1, 5],
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[tokio::test]
    async fn overflowing_shape_is_malformed_and_drops_the_connection() {
        let mut header = f32_header(4);
        header[8..20].copy_from_slice(&[0xFF; 12]);
        let err = rejected_frame_case(header, None).await;
        assert!(
            matches!(err, TransportError::MalformedFrame { .. }),
            "got {err:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn uds_rejected_frame_drops_the_connection() {
        let elems = (MAX_TENSOR_BYTES / 4 + 1) as u32;
        let err = rejected_frame_case(f32_header(elems), Some("reject")).await;
        assert!(
            matches!(err, TransportError::PayloadTooLarge(_)),
            "got {err:?}"
        );
    }

    /// The chain recovers from an oversized reply: the client drops on the
    /// reject, re-dials, and the server, which kept its listener, accepts it.
    #[tokio::test]
    async fn oversized_reply_then_redial_round_trips_a_frame() {
        let (mut server, mut client) = connected_pair(None).await;
        let elems = (MAX_TENSOR_BYTES / 4 + 1) as u32;
        server.send_raw(&f32_header(elems)).await.unwrap();
        server.send_raw(&[0xAB; 4096]).await.unwrap();
        let err = client
            .recv()
            .await
            .expect_err("oversized frame must be rejected");
        assert!(
            matches!(err, TransportError::PayloadTooLarge(_)),
            "got {err:?}"
        );
        assert!(!client.is_connected(), "a rejected frame drops the client");
        server.disconnect().await;
        assert!(!server.is_connected());

        client.try_connect().await.unwrap();
        server.accept().await.unwrap();
        let t = Tensor::from_2d(DType::F32, 1, 2, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        client.send(&t).await.unwrap();
        let (got, _) = server.recv().await.unwrap();
        assert_eq!(got.data, t.data);
        server.send(&t).await.unwrap();
        let (back, _) = client.recv().await.unwrap();
        assert_eq!(back.data, t.data);
    }

    /// A resolver whose answer the test changes; `None` fails the lookup.
    fn scripted_resolver(
        answer: std::sync::Arc<std::sync::Mutex<Option<std::net::IpAddr>>>,
    ) -> Resolver {
        std::sync::Arc::new(move |_host: String, _port: u16| {
            let found = *answer.lock().unwrap();
            Box::pin(async move {
                found
                    .map(|ip| vec![ip])
                    .ok_or_else(|| io::Error::other("no such host"))
            }) as ResolveFut
        })
    }

    /// Dial `server` and report whether `accept` refused the dial.
    async fn refused(server: &mut ActivationServer, host: &str, port: u16) -> bool {
        let mut peer = TcpStream::connect((host, port)).await.unwrap();
        if tokio::time::timeout(Duration::from_millis(300), server.accept())
            .await
            .is_ok()
        {
            return false;
        }
        let mut buf = [0u8; 1];
        let n = tokio::time::timeout(Duration::from_secs(5), peer.read(&mut buf))
            .await
            .expect("the refused peer was left open")
            .unwrap_or(0);
        assert_eq!(n, 0, "a refused peer must read EOF");
        true
    }

    /// A stage that knows its upstream refuses every other host, and takes a
    /// peer once the configured host re-resolves to it (the upstream moved, in
    /// a process that never restarts).
    #[tokio::test]
    async fn accept_follows_the_upstream_host_as_it_re_resolves() {
        let (mut server, addr) = started_server(None).await;
        let TransportAddr::Tcp { host, port } = addr else {
            unreachable!("tcp server")
        };
        let answer = std::sync::Arc::new(std::sync::Mutex::new(Some("192.0.2.1".parse().unwrap())));
        server.peer_allow.resolver = Some(scripted_resolver(answer.clone()));
        server.peer_allow.resolve_every = Some(Duration::ZERO);
        server.allow_upstream("upstream.example", 9200).await;
        assert!(
            refused(&mut server, &host, port).await,
            "a stranger was accepted"
        );
        assert!(!server.is_connected());

        *answer.lock().unwrap() = Some("::ffff:127.0.0.1".parse().unwrap());
        assert!(
            !refused(&mut server, &host, port).await,
            "the re-resolved upstream was refused"
        );
        assert!(server.is_connected());
    }

    /// A lookup that fails at start leaves the stage refusing every peer (not
    /// accepting any) until the host resolves.
    #[tokio::test]
    async fn an_unresolved_upstream_refuses_all_until_it_resolves() {
        let (mut server, addr) = started_server(None).await;
        let TransportAddr::Tcp { host, port } = addr else {
            unreachable!("tcp server")
        };
        let answer = std::sync::Arc::new(std::sync::Mutex::new(None));
        server.peer_allow.resolver = Some(scripted_resolver(answer.clone()));
        server.peer_allow.resolve_every = Some(Duration::ZERO);
        server.allow_upstream("upstream.example", 9200).await;
        assert!(server.peer_allow.ips.is_empty());
        assert!(refused(&mut server, &host, port).await);

        *answer.lock().unwrap() = Some("127.0.0.1".parse().unwrap());
        assert!(!refused(&mut server, &host, port).await);
    }

    /// A caller's timeout can cancel `accept` while a slow lookup runs. The
    /// lookup's result must still be kept, so the next accept admits the
    /// upstream at its new address without a new lookup slot.
    #[tokio::test]
    async fn a_lookup_survives_a_cancelled_accept() {
        let (mut server, addr) = started_server(None).await;
        let TransportAddr::Tcp { host, port } = addr else {
            unreachable!("tcp server")
        };
        let answer = std::sync::Arc::new(std::sync::Mutex::new(Some("192.0.2.1".parse().unwrap())));
        server.peer_allow.resolver = Some(scripted_resolver(answer));
        server.peer_allow.resolve_every = Some(Duration::from_secs(2));
        server.allow_upstream("upstream.example", 9200).await;
        tokio::time::sleep(Duration::from_millis(2100)).await;

        // The upstream moved; its lookup now takes longer than the accept wait.
        server.peer_allow.resolver = Some(std::sync::Arc::new(|_host: String, _port: u16| {
            Box::pin(async {
                tokio::time::sleep(Duration::from_millis(500)).await;
                Ok(vec!["127.0.0.1".parse().unwrap()])
            }) as ResolveFut
        }));
        assert!(
            refused(&mut server, &host, port).await,
            "the accept wait must end before the slow lookup"
        );
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(
            !refused(&mut server, &host, port).await,
            "the lookup of the cancelled accept was lost"
        );
        assert!(server.is_connected());
    }

    #[tokio::test]
    async fn a_bracketed_ipv6_upstream_resolves() {
        assert_eq!(
            upstream_identity("[fd7a::1]", 9201, "0.0.0.0", 9100).as_deref(),
            Some("fd7a::1")
        );
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.allow_upstream("[::1]", 9201).await;
        assert_eq!(
            server.peer_allow.ips,
            vec!["::1".parse::<std::net::IpAddr>().unwrap()]
        );
    }

    #[test]
    fn a_refused_address_is_logged_once_per_window() {
        let mut allow = PeerAllow::default();
        let a: std::net::IpAddr = "192.0.2.7".parse().unwrap();
        let b: std::net::IpAddr = "192.0.2.8".parse().unwrap();
        let t0 = Instant::now();
        let at = |s| t0 + Duration::from_secs(s);
        assert_eq!(allow.refused_log(a, t0), RefusedLog::Address);
        assert_eq!(allow.refused_log(a, at(2)), RefusedLog::Quiet);
        assert_eq!(allow.refused_log(a, at(59)), RefusedLog::Quiet);
        assert_eq!(allow.refused_log(b, at(2)), RefusedLog::Address);
        assert_eq!(allow.refused_log(a, at(61)), RefusedLog::Address);
    }

    /// A flood of distinct sources inside one window keeps the table bounded
    /// and logs at most one line per remembered address plus one summary.
    #[test]
    fn a_refusal_flood_is_bounded() {
        let mut allow = PeerAllow::default();
        let t0 = Instant::now();
        let mut lines = 0;
        for i in 0..1000u32 {
            let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::from(0x0A00_0000 + i));
            let now = t0 + Duration::from_millis(u64::from(i));
            if allow.refused_log(ip, now) != RefusedLog::Quiet {
                lines += 1;
            }
            assert!(allow.refused_logged.len() <= REFUSED_LOG_CAP);
        }
        assert!(lines <= REFUSED_LOG_CAP + 1, "{lines} log lines");
        // The next window summarises the refusals the table had no room for.
        let ip = std::net::IpAddr::V4(std::net::Ipv4Addr::new(192, 0, 2, 99));
        assert!(matches!(
            allow.refused_log(ip, t0 + Duration::from_secs(61)),
            RefusedLog::Address
        ));
    }

    #[test]
    fn upstream_identity_only_for_a_real_upstream() {
        let id = |h: &str, p: u16| upstream_identity(h, p, "0.0.0.0", 9100);
        // No peer identity: the stage's own listen address, an unspecified
        // address, a unix socket.
        assert_eq!(id("0.0.0.0", 9100), None);
        assert_eq!(upstream_identity("10.0.0.5", 9100, "10.0.0.5", 9100), None);
        assert_eq!(id("::", 9200), None);
        assert_eq!(id("[::]", 9200), None);
        assert_eq!(id("unix:/tmp/x.sock", 0), None);
        assert_eq!(id("10.1.2.3", 9200).as_deref(), Some("10.1.2.3"));
        assert_eq!(id("node-a", 9200).as_deref(), Some("node-a"));
    }

    /// A fatal recv drops only the accepted peer; the listener stays bound
    /// until `close()`.
    #[tokio::test]
    async fn after_a_fatal_recv_the_server_still_accepts_until_close() {
        let (mut server, addr) = started_server(None).await;
        let TransportAddr::Tcp { host, port } = addr else {
            unreachable!("tcp server")
        };
        let mut peer = TcpStream::connect((host.as_str(), port)).await.unwrap();
        server.accept().await.unwrap();
        let elems = (MAX_TENSOR_BYTES / 4 + 1) as u32;
        peer.write_all(&f32_header(elems)).await.unwrap();
        peer.flush().await.unwrap();
        assert!(matches!(
            server.recv().await,
            Err(TransportError::PayloadTooLarge(_))
        ));
        assert!(!server.is_connected());

        let _peer2 = TcpStream::connect((host.as_str(), port)).await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), server.accept())
            .await
            .expect("accept must not hang")
            .unwrap();
        assert!(server.is_connected());

        server.close().await;
        assert!(matches!(
            server.accept().await,
            Err(TransportError::NotStarted)
        ));
    }

    #[test]
    fn rejections_are_fatal_only_when_a_frame_was_left_on_the_wire() {
        assert!(recv_error_is_connection_fatal(
            &TransportError::PayloadTooLarge(1)
        ));
        assert!(recv_error_is_connection_fatal(
            &TransportError::MalformedFrame {
                payload_len: 1,
                shape: [1, 1, 1],
                dtype_code: 0,
            }
        ));
        // Refused before reading anything: the stream is still aligned.
        assert!(!recv_error_is_connection_fatal(
            &TransportError::RawSizeTooLarge(1)
        ));
        assert!(!recv_error_is_connection_fatal(
            &TransportError::RankTooHigh(1)
        ));
    }

    /// Finding from a slow relay link: a frame that keeps moving must not be
    /// killed for taking longer than the recv timeout overall.
    #[tokio::test]
    async fn slow_but_progressing_body_outlives_the_recv_timeout() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        set_frame_idle_ceiling_secs(60);
        let (mut server, mut peer) = server_with_raw_peer(None).await;
        const ELEMS: u32 = 128 * 1024; // 512 KiB: 8 s at the minimum rate
        let writer = tokio::spawn(async move {
            peer.write_all(&f32_header(ELEMS)).await.unwrap();
            for chunk in vec![7u8; ELEMS as usize * 4].chunks(ELEMS as usize * 4 / 6) {
                peer.write_all(chunk).await.unwrap();
                peer.flush().await.unwrap();
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            peer
        });
        let t0 = Instant::now();
        let got = server.recv().await;
        let elapsed = t0.elapsed();
        set_activation_timeout_secs(0);
        set_frame_idle_ceiling_secs(0);
        let (tensor, _) = got.expect("a progressing frame must arrive");
        assert_eq!(tensor.data.len(), ELEMS as usize * 4);
        assert!(
            tensor.data.iter().all(|b| *b == 7),
            "body must arrive intact"
        );
        assert!(
            elapsed > Duration::from_secs(1),
            "must outlive the recv timeout: {elapsed:?}"
        );
        writer.await.unwrap();
    }

    /// A large declared size must not buy a stalled peer a long wait.
    #[tokio::test]
    async fn stalled_large_body_fails_after_the_idle_wait() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        set_frame_idle_ceiling_secs(60);
        let (mut server, mut peer) = server_with_raw_peer(None).await;
        peer.write_all(&f32_header(4 * 1024 * 1024)).await.unwrap(); // 16 MiB: 256 s at the minimum rate
        peer.write_all(&[1u8; 1024]).await.unwrap();
        peer.flush().await.unwrap();
        let t0 = Instant::now();
        let got = server.recv().await;
        let elapsed = t0.elapsed();
        set_activation_timeout_secs(0);
        set_frame_idle_ceiling_secs(0);
        assert!(
            matches!(&got, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::TimedOut),
            "got {got:?}"
        );
        assert!(
            elapsed < Duration::from_secs(3),
            "must fail on idle: {elapsed:?}"
        );
    }

    /// Bytes every so often reset the idle wait, so only the minimum rate can
    /// stop a peer dribbling forever.
    #[tokio::test]
    async fn dribbling_peer_fails_at_the_minimum_rate() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        set_activation_timeout_secs(1);
        set_frame_idle_ceiling_secs(60);
        let (mut server, mut peer) = server_with_raw_peer(None).await;
        let writer = tokio::spawn(async move {
            peer.write_all(&f32_header(32 * 1024)).await.unwrap(); // 128 KiB: 2 s at the minimum rate
            loop {
                if peer.write_all(&[1u8]).await.is_err() || peer.flush().await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        });
        let t0 = Instant::now();
        let got = server.recv().await;
        let elapsed = t0.elapsed();
        set_activation_timeout_secs(0);
        set_frame_idle_ceiling_secs(0);
        writer.abort();
        assert!(
            matches!(&got, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::TimedOut),
            "got {got:?}"
        );
        assert!(
            elapsed >= Duration::from_millis(1800) && elapsed < Duration::from_secs(4),
            "must stop at the minimum rate, not the idle wait: {elapsed:?}"
        );
    }

    /// A large declared size must not buy a peer above the minimum rate more
    /// than the total cap of `idle * PREFILL_REPLY_TIMEOUT_FACTOR`.
    #[tokio::test]
    async fn progressing_body_fails_at_the_total_cap() {
        let (mut sock, mut peer) = tokio::io::duplex(64 * 1024);
        let idle = Duration::from_millis(200); // total cap: 2 s
        const LEN: usize = 512 * 1024; // 8 s at the minimum rate, 3.2 s at the peer's rate
        let writer = tokio::spawn(async move {
            for chunk in vec![1u8; LEN].chunks(8 * 1024) {
                if peer.write_all(chunk).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        });
        let mut buf = vec![0u8; LEN];
        let t0 = Instant::now();
        let got = recv_exact_progress(&mut sock, &mut buf, idle).await;
        let elapsed = t0.elapsed();
        writer.abort();
        assert!(
            matches!(&got, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::TimedOut),
            "got {got:?}"
        );
        assert!(
            elapsed >= Duration::from_millis(1800) && elapsed < Duration::from_millis(3000),
            "must stop at the total cap: {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn send_to_a_peer_not_reading_fails_after_the_idle_wait() {
        let (mut sock, _peer) = tokio::io::duplex(1024);
        let tensor = Tensor::from_2d(DType::I8, 1, 64 * 1024, vec![0u8; 64 * 1024]);
        let t0 = Instant::now();
        let got = send_tensor_within(&mut sock, &tensor, Duration::from_millis(300), false).await;
        assert!(
            matches!(&got, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::TimedOut),
            "got {got:?}"
        );
        assert!(t0.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn send_to_a_slow_reader_outlives_the_idle_wait() {
        let (mut sock, mut peer) = tokio::io::duplex(16 * 1024);
        let reader = tokio::spawn(async move {
            let mut buf = vec![0u8; 16 * 1024];
            let mut total = 0;
            while total < HEADER_SIZE + 128 * 1024 {
                total += peer.read(&mut buf).await.unwrap();
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            total
        });
        let tensor = Tensor::from_2d(DType::I8, 1, 128 * 1024, vec![0u8; 128 * 1024]);
        let idle = Duration::from_millis(300);
        let t0 = Instant::now();
        send_tensor_within(&mut sock, &tensor, idle, false)
            .await
            .expect("progress must keep the send alive");
        assert!(
            t0.elapsed() > idle,
            "the transfer must have outlived the idle wait"
        );
        reader.await.unwrap();
    }

    /// A send that failed may have written part of a frame, so the stream
    /// can't carry another one.
    #[tokio::test]
    async fn failed_server_send_poisons_the_connection() {
        let (mut server, peer) = server_with_raw_peer(None).await;
        drop(peer);
        let tensor = Tensor::from_2d(DType::I8, 1, 1024 * 1024, vec![0u8; 1024 * 1024]);
        let mut sent = 0;
        while server.send(&tensor).await.is_ok() {
            sent += 1;
            assert!(sent < 100, "send to a closed peer must fail");
        }
        let next = server.send(&tensor).await;
        assert!(
            matches!(next, Err(TransportError::NotConnected)),
            "got {next:?}"
        );
    }

    #[tokio::test]
    async fn failed_client_send_poisons_the_connection() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let mut client = ActivationClient::new("127.0.0.1", server.port());
        let (accepted, connected) = tokio::join!(server.accept(), client.connect());
        accepted.unwrap();
        connected.unwrap();
        server.close().await;
        let tensor = Tensor::from_2d(DType::I8, 1, 1024 * 1024, vec![0u8; 1024 * 1024]);
        let mut sent = 0;
        while client.send(&tensor).await.is_ok() {
            sent += 1;
            assert!(sent < 100, "send to a closed peer must fail");
        }
        let next = client.send(&tensor).await;
        assert!(
            matches!(next, Err(TransportError::NotConnected)),
            "got {next:?}"
        );
    }

    // ---- injected streams (#76) ----

    fn sample_tensor() -> Tensor {
        Tensor::from_2d(DType::F32, 1, 2, vec![0, 0, 128, 63, 0, 0, 0, 64])
    }

    /// A stream whose every read/write fails with a non-standard error kind,
    /// as an opaque p2p transport might report peer death.
    struct OtherErrStream;

    impl tokio::io::AsyncRead for OtherErrStream {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Ready(Err(io::Error::other("peer gone")))
        }
    }

    impl tokio::io::AsyncWrite for OtherErrStream {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &[u8],
        ) -> std::task::Poll<io::Result<usize>> {
            std::task::Poll::Ready(Err(io::Error::other("peer gone")))
        }
        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn injected_stream_round_trips_tensor_raw_and_reply() {
        let (a, b) = tokio::io::duplex(1 << 20);
        let mut client = ActivationClient::from_stream(Box::new(a));
        let mut server = ActivationServer::from_stream(Box::new(b));
        assert!(client.is_injected() && server.is_injected());

        client.send(&sample_tensor()).await.unwrap();
        let (got, _) = server.recv().await.unwrap();
        assert_eq!(got.data, sample_tensor().data);

        server.send_raw(&[7, 8, 9, 10]).await.unwrap();
        assert_eq!(client.recv_raw(4).await.unwrap(), vec![7, 8, 9, 10]);

        server.send(&sample_tensor()).await.unwrap();
        let (reply, _) = client.recv_reply().await.unwrap();
        assert_eq!(reply.data, sample_tensor().data);
    }

    /// A peer EOF leaves the stream in place but the link can never deliver
    /// again: `is_connected` reports false until a fresh stream is attached.
    #[tokio::test]
    async fn a_peer_eof_marks_the_link_not_connected_until_reattached() {
        let (a, b) = tokio::io::duplex(1 << 16);
        let mut server = ActivationServer::from_stream(Box::new(a));
        assert!(server.is_connected());
        drop(b);
        assert!(matches!(
            server.recv_raw(4).await,
            Err(TransportError::SocketClosed)
        ));
        assert!(!server.is_connected(), "server: peer closed");
        assert!(server.holds_stream(), "the closed stream is still held");
        let (a2, _b2) = tokio::io::duplex(1 << 16);
        server.attach(Box::new(a2));
        assert!(server.is_connected());

        let (a, b) = tokio::io::duplex(1 << 16);
        let mut client = ActivationClient::from_stream(Box::new(a));
        drop(b);
        assert!(matches!(
            client.recv_raw(4).await,
            Err(TransportError::SocketClosed)
        ));
        assert!(!client.is_connected(), "client: peer closed");
        let (a2, _b2) = tokio::io::duplex(1 << 16);
        client.attach(Box::new(a2));
        assert!(client.is_connected());
    }

    /// A clean EOF on a TCP socket keeps `is_connected` true, exactly as on
    /// main (the #187 re-link paths time their re-accept and re-dial on it);
    /// only an injected stream reads as not connected after its peer closed it.
    #[tokio::test]
    async fn a_tcp_peer_eof_keeps_is_connected_as_on_main() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let mut client = ActivationClient::new("127.0.0.1", server.port());
        client.connect().await.unwrap();
        server.accept().await.unwrap();

        // The client closes: the server reads a clean EOF and keeps its socket.
        client.close().await;
        assert!(matches!(
            server.recv_raw(4).await,
            Err(TransportError::SocketClosed)
        ));
        assert!(
            server.is_connected(),
            "server: a TCP peer EOF is not injected"
        );
        assert!(server.holds_stream());

        // The server's peer goes: the client reads a clean EOF and keeps its socket.
        let mut client = ActivationClient::new("127.0.0.1", server.port());
        client.connect().await.unwrap();
        server.accept().await.unwrap();
        server.disconnect().await;
        assert!(matches!(
            client.recv_raw(4).await,
            Err(TransportError::SocketClosed)
        ));
        assert!(
            client.is_connected(),
            "client: a TCP peer EOF is not injected"
        );
        assert!(client.holds_stream());
    }

    /// A zero-length raw read has nothing to read: it must succeed without
    /// touching the link, never look like a peer close (which would mark a
    /// live link dead, or drop a TCP socket).
    #[tokio::test]
    async fn a_zero_length_raw_read_leaves_the_link_alone() {
        let (a, _b) = tokio::io::duplex(1 << 16);
        let mut server = ActivationServer::from_stream(Box::new(a));
        assert_eq!(server.recv_raw(0).await.unwrap(), Vec::<u8>::new());
        assert!(server.is_connected());

        let (a, _b) = tokio::io::duplex(1 << 16);
        let mut client = ActivationClient::from_stream(Box::new(a));
        assert_eq!(client.recv_raw(0).await.unwrap(), Vec::<u8>::new());
        assert!(client.is_connected());
    }

    #[tokio::test]
    async fn injected_recv_token_timeout_keeps_stream_aligned() {
        let _g = TIMEOUT_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let (a, mut b) = tokio::io::duplex(1 << 20);
        let mut client = ActivationClient::from_stream(Box::new(a));
        // Nothing sent: bounded frame-start wait elapses with zero bytes read.
        let first = client.recv_token(Duration::from_millis(100)).await;
        assert!(
            matches!(first, Err(TransportError::FrameStartTimeout(_))),
            "expected FrameStartTimeout, got {first:?}"
        );
        // Stream kept and still frame-aligned: a full frame now arrives intact.
        send_tensor(&mut b, &sample_tensor()).await.unwrap();
        let (got, _) = client.recv_token(Duration::from_secs(5)).await.unwrap();
        assert_eq!(got.data, sample_tensor().data);
    }

    #[tokio::test]
    async fn injected_peer_drop_is_connection_fatal_like_tcp() {
        let (a, b) = tokio::io::duplex(1 << 20);
        let mut server = ActivationServer::from_stream(Box::new(b));
        drop(a);
        let err = server.recv().await.unwrap_err();
        assert!(matches!(err, TransportError::SocketClosed), "got {err:?}");
        let err = server.send(&sample_tensor()).await.unwrap_err();
        assert!(recv_error_is_connection_fatal(&err) || matches!(err, TransportError::Io(_)));
    }

    #[tokio::test]
    async fn injected_unknown_io_error_becomes_stream_failed_on_every_method() {
        // recv
        let mut s = ActivationServer::from_stream(Box::new(OtherErrStream));
        let e = s.recv().await.unwrap_err();
        assert!(matches!(e, TransportError::StreamFailed(_)), "recv: {e:?}");
        assert!(
            matches!(s.recv().await, Err(TransportError::NotConnected)),
            "recv must drop the stream"
        );
        // recv_raw
        let mut s = ActivationServer::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            s.recv_raw(4).await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            s.recv_raw(4).await,
            Err(TransportError::NotConnected)
        ));
        // recv_reply (poisons)
        let mut s = ActivationServer::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            s.recv_reply().await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            s.recv_reply().await,
            Err(TransportError::NotConnected)
        ));
        // recv_reply_prefill (poisons)
        let mut s = ActivationServer::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            s.recv_reply_prefill().await,
            Err(TransportError::StreamFailed(_))
        ));
        // send / send_raw drop the stream
        let mut s = ActivationServer::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            s.send(&sample_tensor()).await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            s.send(&sample_tensor()).await,
            Err(TransportError::NotConnected)
        ));
        let mut s = ActivationServer::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            s.send_raw(&[1]).await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            s.send_raw(&[1]).await,
            Err(TransportError::NotConnected)
        ));

        // Same set on the client, plus recv_token.
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.recv().await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(c.recv().await, Err(TransportError::NotConnected)));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.recv_raw(4).await,
            Err(TransportError::StreamFailed(_))
        ));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.recv_token(Duration::from_secs(1)).await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            c.recv_token(Duration::from_secs(1)).await,
            Err(TransportError::NotConnected)
        ));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.recv_reply().await,
            Err(TransportError::StreamFailed(_))
        ));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.recv_reply_prefill().await,
            Err(TransportError::StreamFailed(_))
        ));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.send(&sample_tensor()).await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            c.send(&sample_tensor()).await,
            Err(TransportError::NotConnected)
        ));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.send_prefill_hidden(&sample_tensor()).await,
            Err(TransportError::StreamFailed(_))
        ));
        assert!(matches!(
            c.send_prefill_hidden(&sample_tensor()).await,
            Err(TransportError::NotConnected)
        ));
        let mut c = ActivationClient::from_stream(Box::new(OtherErrStream));
        assert!(matches!(
            c.send_raw(&[1]).await,
            Err(TransportError::StreamFailed(_))
        ));
    }

    /// A stream with undeliverable pending bytes: writes fail, and the shutdown
    /// never completes (as tokio-rustls behind a live peer that does not read).
    struct StuckShutdownStream;

    impl tokio::io::AsyncRead for StuckShutdownStream {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Pending
        }
    }

    impl tokio::io::AsyncWrite for StuckShutdownStream {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &[u8],
        ) -> std::task::Poll<io::Result<usize>> {
            std::task::Poll::Ready(Err(io::Error::from(io::ErrorKind::TimedOut)))
        }
        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Pending
        }
        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<io::Result<()>> {
            std::task::Poll::Pending
        }
    }

    /// A failed send, `disconnect` and `close` shut the stream down under the
    /// caller's locks, so a shutdown that never completes must not block them.
    /// The cases run at the same time: the test waits one shutdown limit.
    #[tokio::test]
    async fn injected_stuck_shutdown_does_not_block_send_or_close() {
        let server = || ActivationServer::from_stream(Box::new(StuckShutdownStream));
        let client = || ActivationClient::from_stream(Box::new(StuckShutdownStream));
        let tensor = sample_tensor();
        let bound = Duration::from_secs(10);
        let (server_send, server_disconnect, server_close, client_send, client_close) = tokio::join!(
            tokio::time::timeout(bound, async {
                let mut s = server();
                assert!(s.send(&tensor).await.is_err());
                s.send(&tensor).await
            }),
            tokio::time::timeout(bound, async {
                let mut s = server();
                s.disconnect().await;
                s.send(&tensor).await
            }),
            tokio::time::timeout(bound, async {
                let mut s = server();
                s.close().await;
                s.send(&tensor).await
            }),
            tokio::time::timeout(bound, async {
                let mut c = client();
                assert!(c.send(&tensor).await.is_err());
                c.send(&tensor).await
            }),
            tokio::time::timeout(bound, async {
                let mut c = client();
                c.close().await;
                c.send(&tensor).await
            }),
        );
        for (case, next) in [
            ("server send", server_send),
            ("server disconnect", server_disconnect),
            ("server close", server_close),
            ("client send", client_send),
            ("client close", client_close),
        ] {
            assert!(
                matches!(next, Ok(Err(TransportError::NotConnected))),
                "{case}: got {next:?}"
            );
        }
    }

    #[test]
    fn stream_failed_is_fatal_under_both_classifiers() {
        let e = TransportError::StreamFailed(io::Error::other("peer gone"));
        assert!(recv_error_is_connection_fatal(&e));
        // Engines flatten transport errors to strings; the engine-side
        // classifier matches the "connection aborted" substring.
        assert!(e
            .to_string()
            .to_ascii_lowercase()
            .contains("connection aborted"));
    }

    #[tokio::test]
    async fn tcp_unknown_io_error_is_not_normalized() {
        // normalize_injected must leave non-injected handles' errors alone.
        let e = normalize_injected(false, TransportError::Io(io::Error::other("x")));
        assert!(matches!(e, TransportError::Io(_)));
        let e = normalize_injected(true, TransportError::Io(io::Error::other("x")));
        assert!(matches!(e, TransportError::StreamFailed(_)));
        // Fatal kinds stay Io even when injected.
        let e = normalize_injected(
            true,
            TransportError::Io(io::Error::from(io::ErrorKind::ConnectionReset)),
        );
        assert!(matches!(e, TransportError::Io(_)));
    }

    #[tokio::test]
    async fn attach_replaces_a_dead_stream() {
        let (a, b) = tokio::io::duplex(1 << 20);
        let mut server = ActivationServer::from_stream(Box::new(b));
        drop(a);
        assert!(server.recv().await.is_err());
        let (a2, b2) = tokio::io::duplex(1 << 20);
        server.attach(Box::new(b2));
        let mut peer = ActivationClient::from_stream(Box::new(a2));
        peer.send(&sample_tensor()).await.unwrap();
        let (got, _) = server.recv().await.unwrap();
        assert_eq!(got.data, sample_tensor().data);

        // A handle first built by `new(..)` becomes injected once attached, so
        // injected-error normalization always applies to the attached stream.
        let (a3, b3) = tokio::io::duplex(64);
        let mut tcp_server = ActivationServer::new("127.0.0.1", 0);
        let mut tcp_client = ActivationClient::new("127.0.0.1", 0);
        assert!(!tcp_server.is_injected() && !tcp_client.is_injected());
        tcp_server.attach(Box::new(b3));
        tcp_client.attach(Box::new(a3));
        assert!(tcp_server.is_injected() && tcp_client.is_injected());
    }

    #[tokio::test]
    async fn injected_handle_refuses_tcp_lifecycle_calls() {
        let (a, b) = tokio::io::duplex(64);
        let mut server = ActivationServer::from_stream(Box::new(b));
        // No listener, so no upstream filter and no lookup; the stream stays.
        server.allow_upstream("upstream.invalid", 9100).await;
        assert!(server.peer_allow.host.is_none() && server.is_connected());
        assert!(matches!(
            server.start().await,
            Err(TransportError::NotStarted)
        ));
        assert!(matches!(
            server.accept().await,
            Err(TransportError::NotStarted)
        ));
        let mut client = ActivationClient::from_stream(Box::new(a));
        assert!(matches!(
            client.connect_with_timeout(Duration::from_millis(10)).await,
            Err(TransportError::NotStarted)
        ));
        // A re-dial must never replace the embedder's stream.
        assert!(matches!(
            client.try_connect().await,
            Err(TransportError::NotStarted)
        ));
        // A plain AsyncRead cannot be peeked for readiness.
        for r in [server.wait_readable().await, client.wait_readable().await] {
            assert!(
                matches!(&r, Err(TransportError::Io(e)) if e.kind() == io::ErrorKind::Unsupported),
                "{r:?}"
            );
        }
    }

    /// A zero-budget bounded raw read on an injected link: with nothing sent
    /// it times out at the frame start and consumes nothing, so a frame sent
    /// later reads intact; a frame already written is read whole.
    #[tokio::test]
    async fn recv_raw_token_with_zero_budget_reads_only_what_is_there() {
        use tokio::io::AsyncWriteExt;
        let (a, mut far) = tokio::io::duplex(1 << 16);
        let mut client = ActivationClient::from_stream(Box::new(a));
        let r = client.recv_raw_token(4, Duration::ZERO).await;
        assert!(
            matches!(r, Err(TransportError::FrameStartTimeout(_))),
            "{r:?}"
        );
        assert!(
            client.is_connected(),
            "a frame-start timeout keeps the link"
        );
        far.write_all(&[1, 2, 3, 4, 5, 6, 7, 8]).await.unwrap();
        assert_eq!(
            client.recv_raw_token(4, Duration::ZERO).await.unwrap(),
            [1, 2, 3, 4]
        );
        assert_eq!(client.recv_raw(4).await.unwrap(), [5, 6, 7, 8]);
        assert!(matches!(
            client.recv_raw_token(4, Duration::ZERO).await,
            Err(TransportError::FrameStartTimeout(_))
        ));
    }

    #[tokio::test]
    async fn attach_helpers_swap_inside_the_shared_arc() {
        use std::sync::Arc;
        // Handles first built for TCP: the helpers make them injected and the
        // swap is visible through every clone of the one Arc.
        let server = Arc::new(tokio::sync::Mutex::new(ActivationServer::new(
            "127.0.0.1",
            0,
        )));
        let client = Arc::new(tokio::sync::Mutex::new(ActivationClient::new(
            "127.0.0.1",
            0,
        )));
        let (server_clone, client_clone) = (Arc::clone(&server), Arc::clone(&client));
        let (a, b) = tokio::io::duplex(1 << 16);
        attach_client(&client, Box::new(a)).await;
        attach_server(&server, Box::new(b)).await;
        assert!(server_clone.lock().await.is_injected());
        assert!(client_clone.lock().await.is_injected());

        client_clone
            .lock()
            .await
            .send(&sample_tensor())
            .await
            .unwrap();
        let (got, _) = server_clone.lock().await.recv().await.unwrap();
        assert_eq!(got.data, sample_tensor().data);

        // A second attach replaces the stream in place: the new pair carries
        // frames, the old one is dropped.
        let (a2, b2) = tokio::io::duplex(1 << 16);
        attach_client(&client, Box::new(a2)).await;
        attach_server(&server, Box::new(b2)).await;
        client_clone
            .lock()
            .await
            .send(&sample_tensor())
            .await
            .unwrap();
        let (got, _) = server_clone.lock().await.recv().await.unwrap();
        assert_eq!(got.data, sample_tensor().data);
    }

    /// A re-dial is a new stream: after a peer close on the old TCP socket, which
    /// still reads as connected (as on main), the client re-dials and is
    /// connected on the fresh one.
    #[tokio::test]
    async fn a_tcp_redial_after_a_peer_close_is_connected() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.try_connect().await.unwrap();
        let (peer, _) = listener.accept().await.unwrap();
        drop(peer);
        assert!(client.recv_raw(4).await.is_err(), "the peer closed");
        // A clean EOF keeps a TCP socket counted as connected, as on main (only
        // an injected stream reads as not connected after its peer closed it).
        assert!(client.is_connected());
        client.try_connect().await.unwrap();
        let _peer = listener.accept().await.unwrap();
        assert!(client.is_connected());
    }
}
