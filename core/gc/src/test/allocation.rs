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
}
