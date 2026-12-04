//! Loom model checks for the edge protocol (Plan 30 S1).
//!
//! Run with:
//! `RUSTFLAGS="--cfg semafore_loom" cargo test -p semafore-core --test loom_edge --release`
//!
//! The edge's queue, sender count and stats use loom primitives under this cfg, so loom explores
//! every interleaving of them. Wakeups still go through tokio's `Notify`, which loom does not
//! instrument: its operations run as single steps between loom switch points. These tests
//! therefore check the edge's own protocol (enable-before-check, counting, close, last-sender
//! close) and treat `Notify` as a linearizable primitive.
//!
//! `loom::future::block_on` is not used: it models spurious wakeups, so a future that is never
//! woken gets re-polled anyway and a lost wakeup passes. The strict [`block_on`] below only
//! re-polls after a real wake, so a lost wakeup leaves every thread parked and loom reports a
//! deadlock. Checked by mutation on 2026-12-04: creating the `Notified` future after the empty
//! check in `EdgeRx::recv` (and dropping the `notify_one` permit in `send`) makes
//! `item_wakes_waiting_receiver_without_close` fail. loom 0.7.3 reports it as an abort
//! (exit 134) because its deadlock panic overflows the coroutine stack while unwinding.
//! Moving only `enable()` is not a bug: tokio's `Notified` already sees every
//! `notify_waiters` call made after it was created.
#![cfg(semafore_loom)]

use loom::sync::{Condvar, Mutex};
use loom::thread;
use semafore_core::edge::{Closed, Policy, Sent, TryRecv, edge};
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use tokio::sync::Notify;

fn wake() -> Arc<Notify> {
    Arc::new(Notify::new())
}

/// Parks until woken; never wakes spuriously.
struct Parker {
    woken: Mutex<bool>,
    cv: Condvar,
}

impl Wake for Parker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        *self.woken.lock().unwrap() = true;
        self.cv.notify_one();
    }
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let parker = Arc::new(Parker {
        woken: Mutex::new(false),
        cv: Condvar::new(),
    });
    let waker = Waker::from(parker.clone());
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        let mut woken = parker.woken.lock().unwrap();
        while !*woken {
            woken = parker.cv.wait(woken).unwrap();
        }
        *woken = false;
    }
}

/// Every accepted item is delivered, dropped or still queued, and no item is seen twice,
/// whatever the interleaving of two shedding senders and a polling receiver.
#[test]
fn shedding_senders_account_for_every_item() {
    loom::model(|| {
        let (tx, mut rx, h) = edge::<u32>(1, Policy::DropOldest, wake());
        let tx2 = tx.clone();
        let a = thread::spawn(move || block_on(tx.send(1)).is_ok());
        let b = thread::spawn(move || block_on(tx2.send(2)).is_ok());
        let mut seen = Vec::new();
        if let TryRecv::Item(v) = rx.try_recv() {
            seen.push(v);
        }
        assert!(a.join().unwrap() && b.join().unwrap());
        while let TryRecv::Item(v) = rx.try_recv() {
            seen.push(v);
        }
        let mut dedup = seen.clone();
        dedup.dedup();
        assert_eq!(dedup, seen, "an item was delivered twice");
        let s = h.stats();
        assert_eq!(s.accepted(), 2);
        assert_eq!(s.accepted(), s.delivered() + s.dropped() + h.len() as u64);
        assert_eq!(s.delivered(), seen.len() as u64);
        // Both senders are gone and the queue is drained.
        assert_eq!(rx.try_recv(), TryRecv::Closed);
    });
}

/// A send racing a consumer-side close is either refused with the item returned, or accepted
/// and then counted as delivered or dropped. Nothing is lost silently.
#[test]
fn close_racing_send_never_loses_an_item() {
    loom::model(|| {
        let (tx, mut rx, h) = edge::<u32>(4, Policy::Block, wake());
        let sender = thread::spawn(move || block_on(tx.send(7)));
        let closed_with = h.close();
        let outcome = sender.join().unwrap();
        let s = h.stats();
        match outcome {
            Err(Closed(v)) => {
                assert_eq!(v, 7);
                assert_eq!(s.accepted(), 0);
            }
            Ok(Sent::Queued) => {
                assert_eq!(s.accepted(), 1);
                assert_eq!(closed_with, 1, "the queued item must be counted by close");
                assert_eq!(s.dropped(), 1);
            }
            Ok(other) => panic!("unexpected send outcome {other:?}"),
        }
        assert!(h.is_empty());
        assert_eq!(rx.try_recv(), TryRecv::Closed);
    });
}

/// A receiver waiting in `recv` sees the item and then the close from the last sender's drop,
/// in every interleaving: no lost wakeup.
#[test]
fn receiver_sees_item_then_last_sender_close() {
    loom::model(|| {
        let (tx, mut rx, _h) = edge::<u32>(2, Policy::Block, wake());
        let sender = thread::spawn(move || {
            block_on(tx.send(1)).unwrap();
            drop(tx);
        });
        assert_eq!(block_on(rx.recv()), Some(1));
        assert_eq!(block_on(rx.recv()), None);
        sender.join().unwrap();
    });
}

/// The item alone wakes a waiting receiver: the sender stays alive until after the receive, so
/// no close notification can mask a lost wakeup.
#[test]
fn item_wakes_waiting_receiver_without_close() {
    loom::model(|| {
        let (tx, mut rx, _h) = edge::<u32>(2, Policy::Block, wake());
        let sender = thread::spawn(move || {
            block_on(tx.send(1)).unwrap();
            tx
        });
        assert_eq!(block_on(rx.recv()), Some(1));
        drop(sender.join().unwrap());
        assert_eq!(block_on(rx.recv()), None);
    });
}

/// A sender blocked on a full `Block` edge is woken when the receiver frees space, so both
/// items arrive in order.
#[test]
fn blocked_sender_is_woken_by_receive() {
    loom::model(|| {
        let (tx, mut rx, h) = edge::<u32>(1, Policy::Block, wake());
        let sender = thread::spawn(move || {
            block_on(tx.send(1)).unwrap();
            block_on(tx.send(2)).unwrap();
        });
        assert_eq!(block_on(rx.recv()), Some(1));
        assert_eq!(block_on(rx.recv()), Some(2));
        sender.join().unwrap();
        assert_eq!(block_on(rx.recv()), None);
        assert_eq!(h.stats().dropped(), 0);
    });
}
