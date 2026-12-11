//! The receive-progress stamp ([`last_recv_progress`]) is process-global, so
//! this file holds one test in its own binary: no other test's reads can move
//! it underneath the assertions.

use cascadia_transport::{
    last_recv_progress, recv_tensor_reply, send_tensor, set_activation_timeout_secs, DType, Tensor,
};
use std::time::Instant;

/// A read that returns bytes moves the stamp; a read that times out with no
/// bytes leaves it where it was.
#[tokio::test]
async fn bytes_move_the_recv_progress_stamp_and_timeouts_do_not() {
    set_activation_timeout_secs(1);
    let (mut near, mut far) = tokio::io::duplex(1 << 16);

    assert_eq!(last_recv_progress(), None, "no read yet");
    let err = recv_tensor_reply(&mut near).await.unwrap_err();
    assert!(err.to_string().contains("timed out"), "{err}");
    assert_eq!(
        last_recv_progress(),
        None,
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
