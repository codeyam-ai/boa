mod miri {
    use boa_macros::{Finalize, Trace};

    use super::super::{Harness, run_test};
    use crate::{Gc, GcBox, GcRefCell, force_collect};

    #[test]
    fn gc_basic_cell_allocation() {
        run_test(|| {
            let gc_cell = Gc::new(GcRefCell::new(16_u16));

            force_collect();
            Harness::assert_collections(1);
            Harness::assert_bytes_allocated();
            assert_eq!(*gc_cell.borrow_mut(), 16);
        });
    }

    #[test]
    fn gc_basic_pointer_alloc() {
        run_test(|| {
            let gc = Gc::new(16_u8);

            force_collect();
            Harness::assert_collections(1);
            Harness::assert_bytes_allocated();
            assert_eq!(*gc, 16);

            drop(gc);
            force_collect();
            Harness::assert_collections(2);
            Harness::assert_empty_gc();
        });
    }

    #[test]
    // Takes too long to finish in miri
    #[cfg_attr(miri, ignore)]
    fn gc_recursion() {
        run_test(|| {
            #[derive(Debug, Finalize, Trace)]
            struct S {
                i: usize,
                next: Option<Gc<S>>,
            }

            const SIZE: usize = size_of::<GcBox<S>>();
            const COUNT: usize = 1_000_000;

            let mut root = Gc::new(S { i: 0, next: None });
            for i in 1..COUNT {
                root = Gc::new(S {
                    i,
                    next: Some(root),
                });
            }

            Harness::assert_bytes_allocated();
            Harness::assert_exact_bytes_allocated(SIZE * COUNT);

            drop(root);
            force_collect();
            Harness::assert_empty_gc();
        });
    }

    #[test]
    fn slab_reuses_dead_slots_under_sparse_survivors() {
        run_test(|| {
            #[derive(Debug, Finalize, Trace)]
            struct Node {
                a: u64,
                b: u64,
                c: u64,
                d: u64,
            }

            let mut kept = Vec::new();
            for round in 0..4 {
                for i in 0..4000u64 {
                    let g = Gc::new(Node {
                        a: i,
                        b: round,
                        c: i.wrapping_mul(3),
                        d: 0,
                    });
                    if i % 200 == 0 {
                        kept.push(g);
                    }
                }
                force_collect();
            }
            let after_four = crate::stats();

            for round in 4..12 {
                for i in 0..4000u64 {
                    let g = Gc::new(Node {
                        a: i,
                        b: round,
                        c: i.wrapping_mul(3),
                        d: 0,
                    });
                    if i % 200 == 0 {
                        let _ = g;
                    }
                }
                force_collect();
            }
            let after_twelve = crate::stats();

            // Dead slots in partially-live chunks must be reused rather than allocating
            // fresh tenured chunks on every churn round.
            assert!(
                after_twelve.arena_tenured_chunks <= after_four.arena_tenured_chunks + 4,
                "tenured chunks grew unboundedly: 4 rounds = {}, 12 rounds = {}",
                after_four.arena_tenured_chunks,
                after_twelve.arena_tenured_chunks
            );
            assert_eq!(kept.len(), 80);
            drop(kept);
            force_collect();
            Harness::assert_empty_gc();
        });
    }

    #[test]
    fn external_bytes_trigger_collection_and_shrink_threshold() {
        run_test(|| {
            #[derive(Debug, Finalize, Trace)]
            struct Holder {
                #[unsafe_ignore_trace]
                ext: crate::ExternalBytes,
            }

            crate::reset_peak_stats();
            let before = crate::stats();

            // Allocate 64 MiB of ephemeral external backing stores one at a time.
            for _ in 0..16 {
                let h = Gc::new(Holder {
                    ext: crate::ExternalBytes::new(4 * 1_048_576),
                });
                assert_eq!(h.ext.bytes(), 4 * 1_048_576);
                drop(h);
            }

            let mid = crate::stats();
            assert!(
                mid.major_collections > before.major_collections
                    || mid.minor_collections > before.minor_collections,
                "expected external allocations to trigger collection: {mid:?}"
            );

            force_collect();
            let after = crate::stats();
            assert_eq!(after.external_bytes, 0);
            assert_eq!(after.live_bytes_after_last_major, 0);
            // Major threshold must shrink back down to the minimum floor once live set empties.
            assert_eq!(after.major_threshold, crate::MIN_MAJOR_THRESHOLD);
        });
    }

    #[test]
    fn no_minor_gc_thrashing_near_major_threshold() {
        run_test(|| {
            #[derive(Trace, Finalize)]
            struct Payload {
                #[unsafe_ignore_trace]
                _buf: [u64; 16],
            }

            // Fill old generation close to MIN_MAJOR_THRESHOLD (~6 MiB) and promote it.
            let mut old_keep = Vec::new();
            let target_old = crate::MIN_MAJOR_THRESHOLD - 1_500_000;
            while crate::stats().bytes_allocated < target_old {
                old_keep.push(Gc::new(Payload { _buf: [1; 16] }));
            }
            force_collect();

            let before = crate::stats();
            // Churn ~6 MiB of short-lived young allocations. Without the thrashing guard,
            // minor GC would fire on every tiny increment above major_threshold (dozens of times).
            let obj_size = size_of::<Payload>() + 32;
            let churn_count = (6 * 1_048_576) / obj_size;
            for _ in 0..churn_count {
                let tmp = Gc::new(Payload { _buf: [2; 16] });
                std::hint::black_box(&tmp);
            }
            let after = crate::stats();
            let minors = after.minor_collections - before.minor_collections;
            assert!(
                minors <= 6,
                "expected at most 6 minor collections for 6 MiB churn near major threshold, got {minors} ({after:?})"
            );

            drop(old_keep);
            force_collect();
        });
    }
}
