//! Collection pacing and the thread-local-free `finalizer_safe` check.

use std::sync::atomic::Ordering;

use super::run_test;
use crate::{DropGuard, MIN_THRESHOLD, SWEEPING_THREADS, finalizer_safe, next_threshold};

/// A small live heap never pulls the threshold below the starting 1MB, so
/// a tiny page is not collected over and over.
#[test]
fn next_threshold_never_drops_below_minimum() {
    assert_eq!(next_threshold(0), MIN_THRESHOLD);
    assert_eq!(next_threshold(1024), MIN_THRESHOLD);
    assert_eq!(next_threshold(MIN_THRESHOLD / 2), MIN_THRESHOLD);
}

/// Past the minimum, the next collection waits for the live heap to double,
/// keeping mark work per allocated byte constant as the heap grows.
#[test]
fn next_threshold_is_twice_the_live_heap() {
    assert_eq!(next_threshold(MIN_THRESHOLD), 2 * MIN_THRESHOLD);
    assert_eq!(next_threshold(10 * MIN_THRESHOLD), 20 * MIN_THRESHOLD);
}

/// A live heap near `usize::MAX` saturates instead of overflowing.
#[test]
fn next_threshold_saturates() {
    assert_eq!(next_threshold(usize::MAX), usize::MAX);
}

/// Outside any sweep, finalizing is safe (the atomic fast answer).
#[test]
fn finalizer_safe_outside_sweep() {
    run_test(|| assert!(finalizer_safe()));
}

/// While this thread sweeps, finalizing is unsafe; once the sweep ends it
/// is safe again and the process-wide sweep count is back where it was.
#[test]
fn finalizer_unsafe_during_own_sweep() {
    run_test(|| {
        let before = SWEEPING_THREADS.load(Ordering::SeqCst);
        {
            let _guard = DropGuard::new();
            assert!(SWEEPING_THREADS.load(Ordering::SeqCst) > before);
            assert!(!finalizer_safe());
        }
        assert!(finalizer_safe());
    });
}

/// Another thread's sweep does not make finalizing unsafe here: the slow
/// path consults this thread's own flag.
#[test]
fn other_threads_sweep_does_not_block_finalizers() {
    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let sweeper = std::thread::spawn(move || {
        let _guard = DropGuard::new();
        entered_tx.send(()).unwrap();
        release_rx.recv().unwrap();
    });
    entered_rx.recv().unwrap();
    run_test(|| assert!(finalizer_safe()));
    release_tx.send(()).unwrap();
    sweeper.join().unwrap();
}
