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

    #[test]
    fn old_gen_referencing_young_survives_minor_collections() {
        run_test(|| {
            use crate::{Ephemeron, WeakGc};

            #[derive(Debug, Finalize, Trace)]
            struct Node {
                id: u64,
                child: Option<Gc<Node>>,
            }

            #[derive(Debug, Finalize, Trace)]
            struct OldHolder {
                young: GcRefCell<Option<Gc<Node>>>,
            }

            #[derive(Debug, Finalize, Trace)]
            struct DeadCycle {
                next: GcRefCell<Option<Gc<DeadCycle>>>,
                #[unsafe_ignore_trace]
                _pad: [u64; 12],
            }

            #[derive(Debug, Finalize, Trace)]
            struct ChurnSmall {
                #[unsafe_ignore_trace]
                _pad: [u64; 6],
            }

            #[derive(Debug, Finalize, Trace)]
            struct ChurnLarge {
                #[unsafe_ignore_trace]
                _pad: [u64; 24],
            }

            // 1. Allocate holder and promote it to old generation via a major GC.
            let old = Gc::new(OldHolder {
                young: GcRefCell::new(None),
            });
            force_collect();
            let base_stats = crate::stats();

            // 2. Allocate young objects reachable ONLY through `old`, plus weak/ephemeron
            //    handles covering both young-key and old-key cases.
            let (weak_young, eph_young_key, eph_old_key) = {
                let leaf = Gc::new(Node {
                    id: 0xDEAD_BEEF_1234_5678,
                    child: None,
                });
                let mid = Gc::new(Node {
                    id: 0xCAFE_BABE_0000_0042,
                    child: Some(leaf),
                });
                let weak_young = WeakGc::new(&mid);
                let eph_young_val = Gc::new(Node {
                    id: 0x1111_2222_3333_4444,
                    child: None,
                });
                let eph_young_key = Ephemeron::new(&mid, eph_young_val);
                let eph_old_val = Gc::new(Node {
                    id: 0x5555_6666_7777_8888,
                    child: None,
                });
                let eph_old_key = Ephemeron::new(&old, eph_old_val);

                // Write barrier records `old` in the remembered set; drop stack roots to `mid`/`leaf`.
                *old.young.borrow_mut() = Some(mid);
                (weak_young, eph_young_key, eph_old_key)
            };

            // 3. Churn multi-class dead young objects and dead young cycles until at least
            //    4 minor collections have run (spanning age 0 -> 1 -> 2 -> promotion).
            let mut minors_seen = 0usize;
            for round in 0..4000 {
                for _ in 0..256 {
                    let s = Gc::new(ChurnSmall { _pad: [round; 6] });
                    let l = Gc::new(ChurnLarge { _pad: [round; 24] });
                    std::hint::black_box((&s, &l));
                }
                // Dead young 2-cycle to exercise fused single-pass sweep on cyclic garbage.
                let a = Gc::new(DeadCycle {
                    next: GcRefCell::new(None),
                    _pad: [round; 12],
                });
                let b = Gc::new(DeadCycle {
                    next: GcRefCell::new(Some(a.clone())),
                    _pad: [round; 12],
                });
                *a.next.borrow_mut() = Some(b);
                drop(a);

                let now = crate::stats();
                assert_eq!(
                    now.major_collections, base_stats.major_collections,
                    "expected minor-only collections during young churn"
                );
                let delta = now.minor_collections - base_stats.minor_collections;
                if delta > minors_seen {
                    minors_seen = delta;

                    // Verify young graph reachable only from `old` survived minor GC intact.
                    let mid_ref = old.young.borrow();
                    let mid = mid_ref
                        .as_ref()
                        .expect("old->young edge must keep young root alive");
                    assert_eq!(mid.id, 0xCAFE_BABE_0000_0042);
                    let leaf = mid
                        .child
                        .as_ref()
                        .expect("young->young edge must keep young leaf alive");
                    assert_eq!(leaf.id, 0xDEAD_BEEF_1234_5678);

                    // Verify weak and ephemeron references survived minor GC intact.
                    let upgraded = weak_young
                        .upgrade()
                        .expect("WeakGc to retained young survivor must stay valid");
                    assert_eq!(upgraded.id, 0xCAFE_BABE_0000_0042);
                    assert_eq!(
                        eph_young_key
                            .value()
                            .expect("young-key ephemeron must stay live")
                            .id,
                        0x1111_2222_3333_4444
                    );
                    assert_eq!(
                        eph_old_key
                            .value()
                            .expect("old-key ephemeron must stay live")
                            .id,
                        0x5555_6666_7777_8888
                    );

                    if minors_seen >= 4 {
                        break;
                    }
                }
            }

            assert!(
                minors_seen >= 4,
                "expected at least 4 minor collections to exercise survivor aging and promotion, saw {minors_seen}"
            );

            // 4. Release everything and confirm full reclamation.
            *old.young.borrow_mut() = None;
            drop(eph_young_key);
            drop(eph_old_key);
            drop(weak_young);
            drop(old);
            force_collect();
            Harness::assert_empty_gc();
        });
    }
}
