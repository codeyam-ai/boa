use std::fmt::Debug;

use boa_gc::{Finalize, Gc, GcRefCell, Trace, WeakGc};
use rustc_hash::FxHashMap;

use crate::object::JsPrototype;

use super::{Inner as SharedShapeInner, TransitionKey};

/// Maps transition key type to a [`SharedShapeInner`] transition.
#[derive(Debug, Trace, Finalize)]
struct TransitionMap<T: Debug + Trace + Finalize> {
    map: FxHashMap<T, WeakGc<SharedShapeInner>>,

    /// This counts the number of insertions after a prune operation.
    insertion_count_since_prune: u8,
}

impl<T: Debug + Trace + Finalize> Default for TransitionMap<T> {
    fn default() -> Self {
        Self {
            map: FxHashMap::default(),
            insertion_count_since_prune: 0,
        }
    }
}

impl<T: Debug + Trace + Finalize> TransitionMap<T> {
    fn get_and_increment_count(&mut self) -> u8 {
        let result = self.insertion_count_since_prune;

        // NOTE(HalidOdat): This is done so it overflows to 0, on every 256 insertion
        // operations. Fulfills the prune condition every 256 insertions.
        self.insertion_count_since_prune = self.insertion_count_since_prune.wrapping_add(1);

        result
    }
}

/// The internal representation of [`ForwardTransition`].
#[derive(Default, Debug, Finalize)]
struct Inner {
    /// Inline single-entry property transition (and 1-entry MRU cache once `properties`
    /// spills to a hash map), avoiding `Box<TransitionMap>` allocation and hashing for
    /// linear shape chains that have only one outgoing property transition.
    single_property: Option<(TransitionKey, WeakGc<SharedShapeInner>)>,
    properties: Option<Box<TransitionMap<TransitionKey>>>,
    prototypes: Option<Box<TransitionMap<JsPrototype>>>,
    last_prototype: Option<WeakGc<SharedShapeInner>>,
}

unsafe impl Trace for Inner {
    #[inline]
    fn has_custom_finalizer() -> bool
    where
        Self: Sized,
    {
        false
    }
    #[inline]
    fn needs_finalize() -> bool
    where
        Self: Sized,
    {
        true
    }
    #[inline]
    fn value_has_custom_finalizer(&self) -> bool {
        false
    }
    #[inline]
    fn value_needs_finalize(&self) -> bool {
        true
    }

    boa_gc::custom_trace!(this, mark, {
        if let Some((_, ref weak)) = this.single_property {
            mark(weak);
        }
        mark(&this.properties);
        mark(&this.prototypes);
        mark(&this.last_prototype);
    });
}

/// Holds a forward reference to a previously created transition.
///
/// The reference is weak, therefore it can be garbage collected, if it's not in use.
#[derive(Default, Debug, Trace, Finalize)]
pub(super) struct ForwardTransition {
    inner: GcRefCell<Inner>,
}

impl ForwardTransition {
    /// Insert a property transition.
    pub(super) fn insert_property(&self, key: TransitionKey, value: &Gc<SharedShapeInner>) {
        let mut this = self.inner.borrow_mut();
        let weak = WeakGc::new(value);
        if this.properties.is_none() {
            match &mut this.single_property {
                None => {
                    this.single_property = Some((key, weak));
                    return;
                }
                Some((existing_key, existing_weak))
                    if *existing_key == key || !existing_weak.is_upgradable() =>
                {
                    *existing_key = key;
                    *existing_weak = weak;
                    return;
                }
                Some(_) => {
                    let prev = this.single_property.take().expect("matched Some");
                    let mut map = Box::<TransitionMap<TransitionKey>>::default();
                    map.map.insert(prev.0, prev.1);
                    let _ = map.get_and_increment_count();
                    this.properties = Some(map);
                }
            }
        }

        this.single_property = Some((key.clone(), weak.clone()));
        let properties = this.properties.get_or_insert_with(Box::default);

        if properties.get_and_increment_count() == u8::MAX {
            properties.map.retain(|_, v| v.is_upgradable());
        }

        properties.map.insert(key, weak);
    }

    /// Insert a prototype transition.
    pub(super) fn insert_prototype(&self, key: JsPrototype, value: &Gc<SharedShapeInner>) {
        let mut this = self.inner.borrow_mut();
        let weak = WeakGc::new(value);
        this.last_prototype = Some(weak.clone());
        let prototypes = this.prototypes.get_or_insert_with(Box::default);

        if prototypes.get_and_increment_count() == u8::MAX {
            prototypes.map.retain(|_, v| v.is_upgradable());
        }

        prototypes.map.insert(key, weak);
    }

    /// Get an upgraded property transition directly, checking the inline single/MRU
    /// entry first to avoid hashing and `WeakGc` ref-count churn.
    /// Returns `Some(Ok(shape))` on hit, `Some(Err(()))` if an expired weak entry
    /// needs pruning, or `None` if no entry exists.
    #[inline]
    pub(super) fn get_property_upgraded(
        &self,
        key: &TransitionKey,
    ) -> Option<Result<Gc<SharedShapeInner>, ()>> {
        let this = self.inner.borrow();
        if let Some((ref k, ref weak)) = this.single_property
            && k == key
        {
            return Some(weak.upgrade().ok_or(()));
        }
        let transitions = this.properties.as_ref()?;
        let weak = transitions.map.get(key)?;
        Some(weak.upgrade().ok_or(()))
    }

    /// Get an upgraded prototype transition directly (checking a 1-entry MRU slot first
    /// to avoid hashing and `WeakGc` ref-count churn on repeated allocations with the same prototype).
    /// Returns `Some(Ok(shape))` on hit, `Some(Err(()))` if an expired weak entry needs pruning,
    /// or `None` if no entry exists.
    #[inline]
    pub(super) fn get_prototype_upgraded(
        &self,
        key: &JsPrototype,
    ) -> Option<Result<Gc<SharedShapeInner>, ()>> {
        {
            let this = self.inner.borrow();
            if let Some(ref last) = this.last_prototype
                && let Some(upgraded) = last.upgrade()
                && upgraded.prototype == *key
            {
                return Some(Ok(upgraded));
            }
            let transitions = this.prototypes.as_ref()?;
            let weak = transitions.map.get(key)?;
            if let Some(upgraded) = weak.upgrade() {
                let weak_clone = weak.clone();
                drop(this);
                let mut this_mut = self.inner.borrow_mut();
                this_mut.last_prototype = Some(weak_clone);
                return Some(Ok(upgraded));
            }
        }
        Some(Err(()))
    }

    /// Prunes the [`WeakGc`]s that have been garbage collected.
    pub(super) fn prune_property_transitions(&self) {
        let mut this = self.inner.borrow_mut();
        if let Some((_, ref weak)) = this.single_property
            && !weak.is_upgradable()
        {
            this.single_property = None;
        }
        let Some(transitions) = this.properties.as_deref_mut() else {
            return;
        };

        transitions.insertion_count_since_prune = 0;
        transitions.map.retain(|_, v| v.is_upgradable());
    }

    /// Prunes the [`WeakGc`]s that have been garbage collected.
    pub(super) fn prune_prototype_transitions(&self) {
        let mut this = self.inner.borrow_mut();
        let Some(transitions) = this.prototypes.as_deref_mut() else {
            return;
        };

        transitions.insertion_count_since_prune = 0;
        transitions.map.retain(|_, v| v.is_upgradable());
    }

    #[cfg(test)]
    pub(crate) fn property_transitions_count(&self) -> (usize, u8) {
        let this = self.inner.borrow();
        if let Some(transitions) = this.properties.as_ref() {
            (
                transitions.map.len(),
                transitions.insertion_count_since_prune,
            )
        } else if this.single_property.is_some() {
            (1, 1)
        } else {
            (0, 0)
        }
    }

    #[cfg(test)]
    pub(crate) fn prototype_transitions_count(&self) -> (usize, u8) {
        let this = self.inner.borrow();
        this.prototypes.as_ref().map_or((0, 0), |transitions| {
            (
                transitions.map.len(),
                transitions.insertion_count_since_prune,
            )
        })
    }
}
