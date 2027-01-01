//! This module implements the `ArrayIterator` object.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!
//! [spec]: https://tc39.es/ecma262/#sec-array-iterator-objects

use crate::{
    Context, JsData, JsResult,
    builtins::{
        Array, BuiltInBuilder, IntrinsicObject, JsValue, iterable::create_iter_result_object,
        typed_array::TypedArray,
    },
    context::intrinsics::Intrinsics,
    error::JsNativeError,
    js_string,
    object::JsObject,
    property::{Attribute, PropertyNameKind},
    realm::Realm,
    symbol::JsSymbol,
};
use boa_gc::{Finalize, Trace};

/// The Array Iterator object represents an iteration over an array. It implements the iterator protocol.
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-array-iterator-objects
#[derive(Debug, Clone, Finalize, Trace, JsData)]
pub(crate) struct ArrayIterator {
    array: JsObject,
    next_index: u64,
    #[unsafe_ignore_trace]
    kind: PropertyNameKind,
    done: bool,
}

impl IntrinsicObject for ArrayIterator {
    fn init(realm: &Realm) {
        BuiltInBuilder::with_intrinsic::<Self>(realm)
            .prototype(realm.intrinsics().constructors().iterator().prototype())
            .static_method(Self::next, js_string!("next"), 0)
            .static_property(
                JsSymbol::to_string_tag(),
                js_string!("Array Iterator"),
                Attribute::CONFIGURABLE,
            )
            .build();
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        intrinsics.objects().iterator_prototypes().array()
    }
}

impl ArrayIterator {
    fn new(array: JsObject, kind: PropertyNameKind) -> Self {
        Self {
            array,
            kind,
            next_index: 0,
            done: false,
        }
    }

    /// `CreateArrayIterator( array, kind )`
    ///
    /// Creates a new iterator over the given array.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createarrayiterator
    pub(crate) fn create_array_iterator(
        array: JsObject,
        kind: PropertyNameKind,
        context: &Context,
    ) -> JsValue {
        let array_iterator = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().objects().iterator_prototypes().array(),
            Self::new(array, kind),
        );
        array_iterator.into()
    }

    /// Creates an `ArrayIterator` positioned at `(next_index, done)` for materializing
    /// an inline `FastArrayIter` on slow paths.
    pub(crate) fn create_array_iterator_at(
        array: JsObject,
        kind: PropertyNameKind,
        next_index: u64,
        done: bool,
        context: &Context,
    ) -> JsObject {
        JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            context.intrinsics().objects().iterator_prototypes().array(),
            Self {
                array,
                kind,
                next_index,
                done,
            },
        )
        .upcast()
    }

    /// Fast in-place step for a `PropertyNameKind::Value` `ArrayIterator` over a dense
    /// standard `Array`, avoiding `{ value, done }` object allocation and native call
    /// dispatch. Returns `Some(None)` when exhausted, `Some(Some(val))` on yield, or
    /// `None` when the general `ArrayIterator::next` path must run.
    #[inline]
    pub(crate) fn try_step_dense_value(&mut self, context: &Context) -> Option<Option<JsValue>> {
        if self.done {
            return Some(None);
        }
        if !matches!(self.kind, PropertyNameKind::Value) || !self.array.is_array() {
            return None;
        }
        let borrowed = self.array.borrow();
        let props = borrowed.properties();
        let len = props.storage[0]
            .as_i32()
            .and_then(|n| u32::try_from(n).ok())?;
        let index = self.next_index;
        if index >= u64::from(len) {
            self.done = true;
            return Some(None);
        }
        let idx = index as u32;
        if let Some(val) = props.get_dense_property(idx) {
            self.next_index = index + 1;
            return Some(Some(val));
        }
        if Array::array_proto_chain_has_no_indices(context)
            && let Some(val) = props.get_fast_indexed_property(idx, true)
        {
            self.next_index = index + 1;
            return Some(Some(val));
        }
        None
    }

    /// %ArrayIteratorPrototype%.next( )
    ///
    /// Gets the next result in the array.
    ///
    /// More information:
    ///  - [ECMA reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-%arrayiteratorprototype%.next
    pub(crate) fn next(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        let Some(object) = this.as_object() else {
            return Err(JsNativeError::typ()
                .with_message("`this` is not an ArrayIterator")
                .into());
        };
        // 3-6. Read internal slots and drop the borrow before invoking user code
        // (`LengthOfArrayLike` / `Get`) so re-entrant calls to `iterator.next()`
        // do not panic on a double borrow.
        let (array, index, kind) = {
            let array_iterator = object.downcast_ref::<Self>().ok_or_else(|| {
                JsNativeError::typ().with_message("`this` is not an ArrayIterator")
            })?;
            if array_iterator.done {
                return Ok(create_iter_result_object(
                    JsValue::undefined(),
                    true,
                    context,
                ));
            }
            (
                array_iterator.array.clone(),
                array_iterator.next_index,
                array_iterator.kind,
            )
        };

        let len = if let Some(f) = array.downcast_ref::<TypedArray>() {
            let buf = f.viewed_array_buffer().as_buffer();
            let Some(buf) = buf
                .bytes(std::sync::atomic::Ordering::SeqCst)
                .filter(|buf| !f.is_out_of_bounds(buf.len()))
            else {
                return Err(JsNativeError::typ()
                    .with_message("Cannot get value from out of bounds typed array")
                    .into());
            };

            f.array_length(buf.len())
        } else {
            array.length_of_array_like(context)?
        };

        if index >= len {
            if let Some(mut array_iterator) = object.downcast_mut::<Self>() {
                array_iterator.done = true;
            }
            return Ok(create_iter_result_object(
                JsValue::undefined(),
                true,
                context,
            ));
        }

        if let Some(mut array_iterator) = object.downcast_mut::<Self>() {
            array_iterator.next_index = index + 1;
        }

        match kind {
            PropertyNameKind::Key => Ok(create_iter_result_object(index.into(), false, context)),
            PropertyNameKind::Value => {
                let element_value = array.get(index, context)?;
                Ok(create_iter_result_object(element_value, false, context))
            }
            PropertyNameKind::KeyAndValue => {
                let element_value = array.get(index, context)?;
                let result = Array::create_array_from_list([index.into(), element_value], context);
                Ok(create_iter_result_object(result.into(), false, context))
            }
        }
    }
}
