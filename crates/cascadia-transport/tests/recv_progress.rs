//! The receive-progress stamp ([`last_recv_progress`]) is process-global, so
//! these tests live in their own binary, where no other test's reads can move
//! it, and take turns through a lock.

use cascadia_transport::{
    last_recv_progress, recv_tensor_reply, send_tensor, set_activation_timeout_secs,
    ActivationClient, ActivationServer, DType, Tensor,
};
use std::time::{Duration, Instant};

static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A read that returns bytes moves the stamp; a read that times out with no
/// bytes leaves it where it was.
#[tokio::test]
async fn bytes_move_the_recv_progress_stamp_and_timeouts_do_not() {
    let _g = LOCK.lock().await;
    set_activation_timeout_secs(1);
    let (mut near, mut far) = tokio::io::duplex(1 << 16);

    let start = last_recv_progress();
    let err = recv_tensor_reply(&mut near).await.unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    assert_eq!(
        last_recv_progress(),
        start,
        "a timed-out read is no progress"
    );

    let before = Instant::now();
    send_tensor(
        &mut far,
        &Tensor::new(DType::I8, [1, 1, 4], vec![1, 2, 3, 4]),
    )
    .await
    .unwrap();
    recv_tensor_reply(&mut near).await.unwrap();
    let after = Instant::now();
    let stamp = last_recv_progress().expect("a frame arrived");
    assert!(
        before <= stamp && stamp <= after,
        "{before:?} {stamp:?} {after:?}"
    );

    recv_tensor_reply(&mut near).await.unwrap_err();
    assert_eq!(
        last_recv_progress(),
        Some(stamp),
        "timed out again: unchanged"
    );
}

/// A token wait (`recv_token`) that gets only the first bytes of a header
/// moves the stamp, though the frame never completes: those bytes came in on
/// its first, deadlined read.
#[tokio::test]
async fn a_token_waits_first_header_bytes_move_the_stamp() {
    let _g = LOCK.lock().await;
    let mut server = ActivationServer::new("127.0.0.1", 0);
    server.start().await.unwrap();
    let port = server.port();
    let accept = tokio::spawn(async move {
        server.accept().await.unwrap();
        server
    });
    let mut client = ActivationClient::new("127.0.0.1", port);
    client.connect().await.unwrap();
    let mut server = accept.await.unwrap();

    let before = Instant::now();
    server.send_raw(&[0u8; 4]).await.unwrap();
    let err = client
        .recv_token(Duration::from_millis(200))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    let stamp = last_recv_progress().expect("header bytes arrived");
    assert!(before <= stamp, "{before:?} {stamp:?}");
}
