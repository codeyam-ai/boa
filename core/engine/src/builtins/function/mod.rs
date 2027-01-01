//! Boa's implementation of ECMAScript's global `Function` object and Native Functions.
//!
//! Objects wrap `Function`s and expose them via call/construct slots.
//!
//! The `Function` object is used for matching text with a pattern.
//!
//! More information:
//!  - [ECMAScript reference][spec]
//!  - [MDN documentation][mdn]
//!
//! [spec]: https://tc39.es/ecma262/#sec-function-objects
//! [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function

use crate::{
    Context, JsArgs, JsExpect, JsResult, JsStr, JsString, JsValue, SpannedSourceText,
    builtins::{
        BuiltInBuilder, BuiltInConstructor, BuiltInObject, IntrinsicObject, OrdinaryObject,
    },
    bytecompiler::FunctionCompiler,
    context::intrinsics::{Intrinsics, StandardConstructor, StandardConstructors},
    environments::{EnvironmentStack, FunctionSlots, PrivateEnvironment, ThisBindingStatus},
    error::JsNativeError,
    js_error, js_string,
    native_function::NativeFunctionObject,
    object::{
        JsData, JsFunction, JsObject, PROTOTYPE, PrivateElement, PrivateName,
        internal_methods::{
            CallValue, InternalMethodCallContext, InternalMethodPropertyContext,
            InternalObjectMethods, ORDINARY_INTERNAL_METHODS, get_prototype_from_constructor,
        },
        shape::{Shape, WeakShape},
    },
    property::{Attribute, PropertyDescriptor, PropertyKey},
    realm::Realm,
    string::StaticJsStrings,
    symbol::JsSymbol,
    value::IntegerOrInfinity,
    vm::{ActiveRunnable, CallFrame, CallFrameFlags, CodeBlock},
};
use boa_ast::{
    Position, Span, Spanned, StatementList,
    function::{FormalParameterList, FunctionBody},
    operations::{
        ContainsSymbol, all_private_identifiers_valid, bound_names, contains,
        lexically_declared_names,
    },
    scope::BindingLocatorScope,
};
use boa_gc::{self, Finalize, Gc, GcRefCell, Trace, custom_trace};
use boa_interner::Sym;
use boa_macros::js_str;
use boa_parser::{Parser, Source};
use thin_vec::ThinVec;

use super::Proxy;

pub(crate) mod arguments;
mod bound;

pub use bound::BoundFunction;

#[cfg(test)]
mod tests;

/// Represents the `[[ThisMode]]` internal slot of function objects.
///
/// More information:
///  - [ECMAScript specification][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ecmascript-function-objects
#[derive(Debug, Trace, Finalize, PartialEq, Eq, Clone)]
pub enum ThisMode {
    /// The `this` value refers to the `this` value of a lexically enclosing function.
    Lexical,

    /// The `this` value is used exactly as provided by an invocation of the function.
    Strict,

    /// The `this` value of `undefined` or `null` is interpreted as a reference to the global object,
    /// and any other `this` value is first passed to `ToObject`.
    Global,
}

impl ThisMode {
    /// Returns `true` if the this mode is `Lexical`.
    #[must_use]
    pub const fn is_lexical(&self) -> bool {
        matches!(self, Self::Lexical)
    }

    /// Returns `true` if the this mode is `Strict`.
    #[must_use]
    pub const fn is_strict(&self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Returns `true` if the this mode is `Global`.
    #[must_use]
    pub const fn is_global(&self) -> bool {
        matches!(self, Self::Global)
    }
}

/// Represents the `[[ConstructorKind]]` internal slot of function objects.
///
/// More information:
///  - [ECMAScript specification][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-ecmascript-function-objects
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstructorKind {
    /// The class constructor is not derived.
    Base,

    /// The class constructor is a derived class constructor.
    Derived,
}

impl ConstructorKind {
    /// Returns `true` if the constructor kind is `Base`.
    #[must_use]
    pub const fn is_base(&self) -> bool {
        matches!(self, Self::Base)
    }

    /// Returns `true` if the constructor kind is `Derived`.
    #[must_use]
    pub const fn is_derived(&self) -> bool {
        matches!(self, Self::Derived)
    }
}

/// Record containing the field definition of classes.
///
/// More information:
///  - [ECMAScript specification][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-classfielddefinition-record-specification-type
#[derive(Clone, Debug, Finalize)]
pub enum ClassFieldDefinition {
    /// A class field definition with a `string` or `symbol` as a name.
    Public(PropertyKey, JsFunction, Option<PropertyKey>),

    /// A class field definition with a private name.
    Private(PrivateName, JsFunction),
}

unsafe impl Trace for ClassFieldDefinition {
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

    custom_trace! {this, mark, {
        match this {
            Self::Public(_key, func, _) => {
                mark(func);
            }
            Self::Private(_, func) => {
                mark(func);
            }
        }
    }}
}

/// Write-once, GC-traced cell holding the cached 1-slot binding-identifier
/// [`EnvironmentStack`] for a named function expression (`function f() { ... }`).
/// Once initialized, the inner `EnvironmentStack` lives at a fixed address inside
/// the GC-pinned `OrdinaryFunction`, so fast inline frames can borrow it by pointer
/// without cloning or RefCell borrow checks.
#[derive(Debug, Finalize)]
pub(crate) struct CachedBindingEnv(std::cell::OnceCell<EnvironmentStack>);

impl CachedBindingEnv {
    #[inline]
    const fn new() -> Self {
        Self(std::cell::OnceCell::new())
    }

    #[inline]
    pub(crate) fn get(&self) -> Option<&EnvironmentStack> {
        self.0.get()
    }

    #[inline]
    fn set(&self, env: EnvironmentStack) {
        drop(self.0.set(env));
    }
}

#[allow(unsafe_code)]
unsafe impl Trace for CachedBindingEnv {
    #[inline]
    fn has_custom_finalizer() -> bool {
        false
    }
    #[inline]
    fn needs_finalize() -> bool {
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

    custom_trace!(this, mark, {
        if let Some(env) = this.0.get() {
            mark(env);
        }
    });
}

/// Boa representation of a JavaScript Function Object.
///
/// `FunctionBody` is specific to this interpreter, it will either be Rust code or JavaScript code
/// (AST Node).
///
/// <https://tc39.es/ecma262/#sec-ecmascript-function-objects>
#[derive(Debug, Trace, Finalize)]
pub struct OrdinaryFunction {
    /// The code block containing the compiled function.
    pub(crate) code: Gc<CodeBlock>,

    /// The `[[Environment]]` internal slot.
    pub(crate) environments: EnvironmentStack,

    /// The `[[HomeObject]]` internal slot.
    pub(crate) home_object: Option<JsObject>,

    /// The `[[ScriptOrModule]]` internal slot.
    pub(crate) script_or_module: Option<ActiveRunnable>,

    /// The [`Realm`] the function is defined in.
    pub(crate) realm: Realm,

    /// The `[[Fields]]` internal slot.
    fields: ThinVec<ClassFieldDefinition>,

    /// The `[[PrivateMethods]]` internal slot.
    private_methods: ThinVec<(PrivateName, PrivateElement)>,

    /// Cached initial instance `SharedShape` for constructors whose own `prototype`
    /// data property is an object on a shared constructor shape (both ES6 `class` and ES5 `function`).
    cached_instance_shape: GcRefCell<Option<CachedInstanceShape>>,

    /// Cached 1-slot immutable binding-identifier environment stack for named function
    /// expressions (`function f() { ... }`), avoiding a fresh `DeclarativeEnvironment`
    /// GC allocation on every recursive invocation when outer scopes are unpoisoned.
    pub(crate) cached_binding_env: CachedBindingEnv,

    /// When `true`, the own `"prototype"` data property has been deferred and will be
    /// materialized on first property/keys/extensibility/construct access.
    has_lazy_prototype: std::cell::Cell<bool>,

    /// Observed maximum own-property count on constructed instances (`0..=32`) used to
    /// pre-size heap storage once for constructors that spill past `INLINE_STORAGE_CAPACITY`.
    pub(crate) expected_props: std::cell::Cell<u8>,
}

/// Cached initial (and optional leaf-constructor final) instance shape for an
/// [`OrdinaryFunction`] constructor, plus `instanceof` metadata.
///
/// Sound against mutations to `ctor.prototype` (checked via `ctor_shape_addr`,
/// `proto_slot_index`, and `proto_obj_addr`), against prototype-chain mutations
/// (every prototype on the chain is marked `is_prototype = true` so mutations bump
/// `collection_epoch()`), and against GC address reuse (checked via
/// `epoch == boa_gc::collection_epoch()`).
#[derive(Debug, Trace, Finalize)]
struct CachedInstanceShape {
    #[unsafe_ignore_trace]
    epoch: u64,
    #[unsafe_ignore_trace]
    ctor_shape_addr: usize,
    #[unsafe_ignore_trace]
    proto_slot_index: u32,
    #[unsafe_ignore_trace]
    proto_obj_addr: usize,
    #[cfg(not(feature = "jsvalue-enum"))]
    #[unsafe_ignore_trace]
    proto_bits: crate::value::RawJsValueBits,
    /// `true` when `ctor` has no own `@@hasInstance` property and its `[[Prototype]]` is
    /// its realm's `%Function.prototype%` (whose `@@hasInstance` is non-writable & non-configurable).
    #[unsafe_ignore_trace]
    has_default_has_instance: bool,
    instance_shape: Option<WeakShape>,
    /// Pre-transitioned final [`Shape`] for [`crate::vm::code_block::LeafCtorFastPath`]
    /// when none of the initialized keys exist on the instance prototype chain.
    leaf_ctor_shape: Option<Shape>,
}

#[inline]
fn maybe_materialize_prototype(obj: &JsObject, context: &mut Context) {
    let needs = obj
        .downcast_ref::<OrdinaryFunction>()
        .is_some_and(|f| f.has_lazy_prototype.get());
    if needs {
        materialize_prototype_cold(obj, context);
    }
}

#[cold]
#[inline(never)]
fn materialize_prototype_cold(obj: &JsObject, context: &mut Context) {
    let realm = {
        let Some(f) = obj.downcast_ref::<OrdinaryFunction>() else {
            return;
        };
        if !f.has_lazy_prototype.replace(false) {
            return;
        }
        f.realm().clone()
    };
    let prototype = realm
        .intrinsics()
        .templates()
        .function_prototype()
        .create(OrdinaryObject, vec![obj.clone().into()]);
    let _ = context;
    let mut borrowed = obj.borrow_mut();
    borrowed.insert(
        PropertyKey::from(PROTOTYPE),
        PropertyDescriptor::builder()
            .value(prototype)
            .writable(true)
            .enumerable(false)
            .configurable(false)
            .build(),
    );
}

fn constructor_prevent_extensions(obj: &JsObject, context: &mut Context) -> JsResult<bool> {
    maybe_materialize_prototype(obj, context);
    crate::object::internal_methods::ordinary_prevent_extensions(obj, context)
}

fn constructor_get_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<PropertyDescriptor>> {
    if matches!(key, PropertyKey::String(s) if *s == PROTOTYPE) {
        maybe_materialize_prototype(obj, context);
    }
    crate::object::internal_methods::ordinary_get_own_property(obj, key, context)
}

fn constructor_define_own_property(
    obj: &JsObject,
    key: &PropertyKey,
    desc: PropertyDescriptor,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    // Materialize before defining any property so `"prototype"` preserves spec key order
    // (`length`, `name`, `prototype`, ...).
    maybe_materialize_prototype(obj, context);
    crate::object::internal_methods::ordinary_define_own_property(obj, key, desc, context)
}

fn constructor_has_property(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    if matches!(key, PropertyKey::String(s) if *s == PROTOTYPE) {
        maybe_materialize_prototype(obj, context);
    }
    crate::object::internal_methods::ordinary_has_property(obj, key, context)
}

fn constructor_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<JsValue> {
    if matches!(key, PropertyKey::String(s) if *s == PROTOTYPE) {
        maybe_materialize_prototype(obj, context);
    }
    crate::object::internal_methods::ordinary_get(obj, key, receiver, context)
}

fn constructor_try_get(
    obj: &JsObject,
    key: &PropertyKey,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<Option<JsValue>> {
    if matches!(key, PropertyKey::String(s) if *s == PROTOTYPE) {
        maybe_materialize_prototype(obj, context);
    }
    crate::object::internal_methods::ordinary_try_get(obj, key, receiver, context)
}

fn constructor_set(
    obj: &JsObject,
    key: PropertyKey,
    value: JsValue,
    receiver: JsValue,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    maybe_materialize_prototype(obj, context);
    crate::object::internal_methods::ordinary_set(obj, key, value, receiver, context)
}

fn constructor_delete(
    obj: &JsObject,
    key: &PropertyKey,
    context: &mut InternalMethodPropertyContext<'_>,
) -> JsResult<bool> {
    if matches!(key, PropertyKey::String(s) if *s == PROTOTYPE) {
        maybe_materialize_prototype(obj, context);
    }
    crate::object::internal_methods::ordinary_delete(obj, key, context)
}

fn constructor_own_property_keys(
    obj: &JsObject,
    context: &mut Context,
) -> JsResult<Vec<PropertyKey>> {
    maybe_materialize_prototype(obj, context);
    crate::object::internal_methods::ordinary_own_property_keys(obj, context)
}

impl JsData for OrdinaryFunction {
    fn internal_methods(&self) -> &'static InternalObjectMethods {
        static FUNCTION_METHODS: InternalObjectMethods = InternalObjectMethods {
            __call__: function_call,
            ..ORDINARY_INTERNAL_METHODS
        };

        static CONSTRUCTOR_METHODS: InternalObjectMethods = InternalObjectMethods {
            __call__: function_call,
            __construct__: function_construct,
            ..ORDINARY_INTERNAL_METHODS
        };

        static LAZY_PROTO_CONSTRUCTOR_METHODS: InternalObjectMethods = InternalObjectMethods {
            __prevent_extensions__: constructor_prevent_extensions,
            __get_own_property__: constructor_get_own_property,
            __define_own_property__: constructor_define_own_property,
            __has_property__: constructor_has_property,
            __get__: constructor_get,
            __try_get__: constructor_try_get,
            __set__: constructor_set,
            __delete__: constructor_delete,
            __own_property_keys__: constructor_own_property_keys,
            __call__: function_call,
            __construct__: function_construct,
            ..ORDINARY_INTERNAL_METHODS
        };

        if self.has_lazy_prototype.get() {
            &LAZY_PROTO_CONSTRUCTOR_METHODS
        } else if self.code.has_prototype_property() {
            &CONSTRUCTOR_METHODS
        } else {
            &FUNCTION_METHODS
        }
    }
}

impl OrdinaryFunction {
    /// Returns `true` if this constructor has class fields or private methods to initialize.
    #[inline]
    pub(crate) fn has_instance_elements(&self) -> bool {
        !self.fields.is_empty() || !self.private_methods.is_empty()
    }

    /// Validates and upgrades the cached initial instance [`Shape`] for `ctor_obj`
    /// when `new.target === ctor_obj`.
    #[inline]
    pub(crate) fn cached_instance_shape_for(&self, ctor_obj: &JsObject) -> Option<Shape> {
        self.cached_instance_shape_for_at_epoch(ctor_obj, boa_gc::collection_epoch())
    }

    /// Validates and upgrades the cached initial instance [`Shape`] at a known `ic_epoch`.
    #[inline]
    pub(crate) fn cached_instance_shape_for_at_epoch(
        &self,
        ctor_obj: &JsObject,
        ic_epoch: u64,
    ) -> Option<Shape> {
        if self.has_lazy_prototype.get() {
            return None;
        }
        let guard = self.cached_instance_shape.borrow();
        let entry = guard.as_ref()?;
        if entry.epoch != ic_epoch {
            return None;
        }
        let ctor_borrowed = ctor_obj.borrow();
        if ctor_borrowed.shape().to_addr_usize() != entry.ctor_shape_addr {
            return None;
        }
        let proto_val = ctor_borrowed
            .properties()
            .storage
            .get(entry.proto_slot_index as usize)?;
        let proto_obj = proto_val.as_object_borrowed()?;
        if std::ptr::from_ref(&**proto_obj.inner()) as usize != entry.proto_obj_addr {
            return None;
        }
        entry.instance_shape.as_ref()?.upgrade()
    }

    /// Validates and returns the cached final [`Shape`] for a zero-frame leaf constructor
    /// (`LeafCtorFastPath`) at `ic_epoch`.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn cached_leaf_ctor_shape_for(
        &self,
        ctor_obj: &JsObject,
        ic_epoch: u64,
    ) -> Option<Shape> {
        if self.has_lazy_prototype.get() || self.code.leaf_ctor.count == 0 {
            return None;
        }
        let guard = self.cached_instance_shape.borrow();
        let entry = guard.as_ref()?;
        if entry.epoch != ic_epoch {
            return None;
        }
        let leaf_shape = entry.leaf_ctor_shape.as_ref()?;
        let ctor_borrowed = ctor_obj.borrow();
        if ctor_borrowed.shape().to_addr_usize() != entry.ctor_shape_addr {
            return None;
        }
        let proto_val = ctor_borrowed
            .properties()
            .storage
            .get(entry.proto_slot_index as usize)?;
        let proto_obj = proto_val.as_object_borrowed()?;
        if std::ptr::from_ref(&**proto_obj.inner()) as usize != entry.proto_obj_addr {
            return None;
        }
        Some(leaf_shape.clone())
    }

    /// Validates and upgrades the cached initial instance [`Shape`] at a known `ic_epoch`
    /// using an already-borrowed erased constructor object.
    #[inline]
    pub(crate) fn cached_instance_shape_for_erased(
        &self,
        ctor_erased: &crate::object::Object<crate::object::ErasedObjectData>,
        ic_epoch: u64,
    ) -> Option<Shape> {
        if self.has_lazy_prototype.get() {
            return None;
        }
        // SAFETY: `cached_instance_shape` is only mutated inside cold `refresh_*` methods,
        // never concurrently with this read-only lookup.
        let entry = unsafe { self.cached_instance_shape.as_ref_unchecked() }.as_ref()?;
        if entry.epoch != ic_epoch {
            return None;
        }
        if ctor_erased.shape().to_addr_usize() != entry.ctor_shape_addr {
            return None;
        }
        let proto_val = ctor_erased
            .properties()
            .storage
            .get(entry.proto_slot_index as usize)?;
        #[cfg(not(feature = "jsvalue-enum"))]
        if proto_val.to_raw_bits() != entry.proto_bits {
            return None;
        }
        #[cfg(feature = "jsvalue-enum")]
        {
            let proto_obj = proto_val.as_object_borrowed()?;
            if std::ptr::from_ref(&**proto_obj.inner()) as usize != entry.proto_obj_addr {
                return None;
            }
        }
        entry.instance_shape.as_ref()?.upgrade()
    }

    /// Validates and returns the cached final [`Shape`] for a zero-frame leaf constructor
    /// (`LeafCtorFastPath`) at `ic_epoch` using an already-borrowed erased constructor object.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    pub(crate) fn cached_leaf_ctor_shape_for_erased(
        &self,
        ctor_erased: &crate::object::Object<crate::object::ErasedObjectData>,
        ic_epoch: u64,
    ) -> Option<Shape> {
        if self.has_lazy_prototype.get() || self.code.leaf_ctor.count == 0 {
            return None;
        }
        // SAFETY: `cached_instance_shape` is only mutated inside cold `refresh_*` methods,
        // never concurrently with this read-only lookup.
        let entry = unsafe { self.cached_instance_shape.as_ref_unchecked() }.as_ref()?;
        if entry.epoch != ic_epoch {
            return None;
        }
        let leaf_shape = entry.leaf_ctor_shape.as_ref()?;
        if ctor_erased.shape().to_addr_usize() != entry.ctor_shape_addr {
            return None;
        }
        let proto_val = ctor_erased
            .properties()
            .storage
            .get(entry.proto_slot_index as usize)?;
        #[cfg(not(feature = "jsvalue-enum"))]
        if proto_val.to_raw_bits() != entry.proto_bits {
            return None;
        }
        #[cfg(feature = "jsvalue-enum")]
        {
            let proto_obj = proto_val.as_object_borrowed()?;
            if std::ptr::from_ref(&**proto_obj.inner()) as usize != entry.proto_obj_addr {
                return None;
            }
        }
        Some(leaf_shape.clone())
    }

    /// Validates and returns the cached `ctor.prototype` object pointer address for
    /// fast `x instanceof ctor` when `ctor` uses the default `Function.prototype[@@hasInstance]`.
    #[inline]
    pub(crate) fn cached_has_instance_proto(
        &self,
        ctor_erased: &crate::object::Object<crate::object::ErasedObjectData>,
        ic_epoch: u64,
    ) -> Option<usize> {
        if self.has_lazy_prototype.get() {
            return None;
        }
        // SAFETY: `cached_instance_shape` is only mutated inside cold `refresh_*` methods,
        // never concurrently with this read-only lookup.
        let entry = unsafe { self.cached_instance_shape.as_ref_unchecked() }.as_ref()?;
        if !entry.has_default_has_instance || entry.epoch != ic_epoch {
            return None;
        }
        if ctor_erased.shape().to_addr_usize() != entry.ctor_shape_addr {
            return None;
        }
        let proto_val = ctor_erased
            .properties()
            .storage
            .get(entry.proto_slot_index as usize)?;
        #[cfg(not(feature = "jsvalue-enum"))]
        if proto_val.to_raw_bits() != entry.proto_bits {
            return None;
        }
        #[cfg(feature = "jsvalue-enum")]
        {
            let proto_obj = proto_val.as_object_borrowed()?;
            if std::ptr::from_ref(&**proto_obj.inner()) as usize != entry.proto_obj_addr {
                return None;
            }
        }
        Some(entry.proto_obj_addr)
    }

    /// Returns `true` if `ctor_obj` uses ordinary property get semantics suitable for
    /// caching `ctor.prototype` and `@@hasInstance`.
    #[inline]
    pub(crate) fn has_ordinary_ctor_get(ctor_obj: &JsObject) -> bool {
        let ctor_get: fn(
            &JsObject,
            &PropertyKey,
            JsValue,
            &mut InternalMethodPropertyContext<'_>,
        ) -> JsResult<JsValue> = constructor_get;
        std::ptr::fn_addr_eq(ctor_obj.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__)
            || std::ptr::fn_addr_eq(ctor_obj.vtable().__get__, ctor_get)
    }

    /// Lightweight refresh of `instanceof` metadata (`proto_obj_addr` and
    /// `has_default_has_instance`) without creating or pruning `root_shape`
    /// prototype transitions, preserving any existing cached `instance_shape`.
    #[cold]
    #[inline(never)]
    pub(crate) fn refresh_has_instance_proto(&self, ctor_obj: &JsObject) -> Option<usize> {
        if self.has_lazy_prototype.get() || !Self::has_ordinary_ctor_get(ctor_obj) {
            return None;
        }
        let (ctor_shape_addr, proto_slot_index, proto_obj_addr, proto_bits, has_default_has_instance) = {
            let borrowed = ctor_obj.borrow();
            let shape = borrowed.shape();
            if shape.is_unique() {
                return None;
            }
            let proto_slot = shape.lookup(&PropertyKey::from(PROTOTYPE))?;
            if proto_slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let proto_val = &borrowed.properties().storage[proto_slot.index as usize];
            let proto_obj = proto_val.as_object_borrowed()?;
            let proto_obj_addr = std::ptr::from_ref(&**proto_obj.inner()) as usize;
            #[cfg(not(feature = "jsvalue-enum"))]
            let proto_bits = proto_val.to_raw_bits();
            #[cfg(feature = "jsvalue-enum")]
            let proto_bits = ();
            let fn_proto = self
                .realm
                .intrinsics()
                .constructors()
                .function()
                .prototype();
            let hi_key = PropertyKey::Symbol(JsSymbol::has_instance());
            let mut default_has_instance = false;
            if shape.lookup(&hi_key).is_none() {
                let mut cur_proto = shape.prototype();
                let mut hops = 0u8;
                while let Some(p) = cur_proto {
                    if JsObject::equals(&p, &fn_proto) {
                        default_has_instance = true;
                        break;
                    }
                    hops += 1;
                    if hops > 8
                        || !std::ptr::fn_addr_eq(
                            p.vtable().__get__,
                            ORDINARY_INTERNAL_METHODS.__get__,
                        )
                    {
                        break;
                    }
                    let pb = p.borrow();
                    pb.mark_as_prototype();
                    if pb.shape().lookup(&hi_key).is_some() {
                        break;
                    }
                    cur_proto = pb.shape().prototype();
                }
            }
            (
                shape.to_addr_usize(),
                proto_slot.index,
                proto_obj_addr,
                proto_bits,
                default_has_instance,
            )
        };
        #[cfg(feature = "jsvalue-enum")]
        let _ = proto_bits;
        let mut slot = self.cached_instance_shape.borrow_mut();
        let (prev_shape, prev_leaf) = match slot.as_ref() {
            Some(prev) if prev.proto_obj_addr == proto_obj_addr => {
                (prev.instance_shape.clone(), prev.leaf_ctor_shape.clone())
            }
            _ => (None, None),
        };
        *slot = Some(CachedInstanceShape {
            epoch: boa_gc::collection_epoch(),
            ctor_shape_addr,
            proto_slot_index,
            proto_obj_addr,
            #[cfg(not(feature = "jsvalue-enum"))]
            proto_bits,
            has_default_has_instance,
            instance_shape: prev_shape,
            leaf_ctor_shape: prev_leaf,
        });
        has_default_has_instance.then_some(proto_obj_addr)
    }

    /// Recomputes and stores `cached_instance_shape` (initial shape, optional leaf-ctor
    /// final shape, and `instanceof` metadata) from `ctor_obj`'s current own `"prototype"`
    /// data property without executing JS.
    #[cold]
    #[inline(never)]
    pub(crate) fn refresh_cached_instance_shape(
        &self,
        ctor_obj: &JsObject,
        root_shape: &crate::object::shape::RootShape,
    ) -> Option<(Shape, Option<Shape>, Option<usize>)> {
        if self.has_lazy_prototype.get() || !Self::has_ordinary_ctor_get(ctor_obj) {
            return None;
        }
        let (ctor_shape_addr, proto_slot_index, proto_obj, proto_bits, has_default_has_instance) = {
            let borrowed = ctor_obj.borrow();
            let shape = borrowed.shape();
            if shape.is_unique() {
                return None;
            }
            let proto_slot = shape.lookup(&PropertyKey::from(PROTOTYPE))?;
            if proto_slot.attributes.is_accessor_descriptor() {
                return None;
            }
            let proto_val = &borrowed.properties().storage[proto_slot.index as usize];
            #[cfg(not(feature = "jsvalue-enum"))]
            let proto_bits = proto_val.to_raw_bits();
            #[cfg(feature = "jsvalue-enum")]
            let proto_bits = ();
            let proto_obj = proto_val.as_object_borrowed()?.clone();
            let fn_proto = self
                .realm
                .intrinsics()
                .constructors()
                .function()
                .prototype();
            let hi_key = PropertyKey::Symbol(JsSymbol::has_instance());
            let mut default_has_instance = false;
            if shape.lookup(&hi_key).is_none() {
                let mut cur_proto = shape.prototype();
                let mut hops = 0u8;
                while let Some(p) = cur_proto {
                    if JsObject::equals(&p, &fn_proto) {
                        default_has_instance = true;
                        break;
                    }
                    hops += 1;
                    if hops > 8
                        || !std::ptr::fn_addr_eq(
                            p.vtable().__get__,
                            ORDINARY_INTERNAL_METHODS.__get__,
                        )
                    {
                        break;
                    }
                    let pb = p.borrow();
                    pb.mark_as_prototype();
                    if pb.shape().lookup(&hi_key).is_some() {
                        break;
                    }
                    cur_proto = pb.shape().prototype();
                }
            }
            (
                shape.to_addr_usize(),
                proto_slot.index,
                proto_obj,
                proto_bits,
                default_has_instance,
            )
        };
        #[cfg(feature = "jsvalue-enum")]
        let _ = proto_bits;
        let proto_obj_addr = std::ptr::from_ref(&**proto_obj.inner()) as usize;
        let mut slot = self.cached_instance_shape.borrow_mut();
        if let Some(prev) = slot.as_mut()
            && prev.proto_obj_addr == proto_obj_addr
            && let Some(initial_shape) = prev.instance_shape.as_ref().and_then(WeakShape::upgrade)
        {
            let leaf_ctor_shape = self.build_leaf_ctor_shape(&initial_shape, &proto_obj);
            prev.epoch = boa_gc::collection_epoch();
            prev.ctor_shape_addr = ctor_shape_addr;
            prev.proto_slot_index = proto_slot_index;
            #[cfg(not(feature = "jsvalue-enum"))]
            {
                prev.proto_bits = proto_bits;
            }
            prev.has_default_has_instance = has_default_has_instance;
            prev.leaf_ctor_shape = leaf_ctor_shape.clone();
            return Some((
                initial_shape,
                leaf_ctor_shape,
                has_default_has_instance.then_some(proto_obj_addr),
            ));
        }
        let initial_shape: Shape = root_shape
            .shape()
            .change_prototype_transition(Some(proto_obj.clone()))
            .into();
        let leaf_ctor_shape = self.build_leaf_ctor_shape(&initial_shape, &proto_obj);
        let weak_shape = WeakShape::from(&initial_shape);
        *slot = Some(CachedInstanceShape {
            epoch: boa_gc::collection_epoch(),
            ctor_shape_addr,
            proto_slot_index,
            proto_obj_addr,
            #[cfg(not(feature = "jsvalue-enum"))]
            proto_bits,
            has_default_has_instance,
            instance_shape: Some(weak_shape),
            leaf_ctor_shape: leaf_ctor_shape.clone(),
        });
        Some((
            initial_shape,
            leaf_ctor_shape,
            has_default_has_instance.then_some(proto_obj_addr),
        ))
    }

    /// Computes the pre-transitioned final [`Shape`] for a `LeafCtorFastPath` constructor
    /// after verifying none of its initialized keys exist anywhere on `proto_obj`'s
    /// prototype chain and marking every prototype on the chain with `is_prototype = true`.
    fn build_leaf_ctor_shape(&self, initial_shape: &Shape, proto_obj: &JsObject) -> Option<Shape> {
        let count = self.code.leaf_ctor.count as usize;
        if count == 0
            || self.has_instance_elements()
            || self.code.is_lazy()
            || self.code.is_derived_constructor()
            || !self.environments.is_empty()
        {
            return None;
        }
        let mut keys: arrayvec::ArrayVec<PropertyKey, 4> = arrayvec::ArrayVec::new();
        for i in 0..count {
            let ic_idx = self.code.leaf_ctor.ic_indices[i] as usize;
            let key = PropertyKey::from(self.code.ic.get(ic_idx)?.name.clone());
            if matches!(key, PropertyKey::Index(_)) {
                return None;
            }
            keys.push(key);
        }
        let mut cur = Some(proto_obj.clone());
        while let Some(p) = cur {
            if !crate::vm::inline_cache::has_ordinary_proto_lookup(&p) {
                return None;
            }
            let next = {
                let borrowed = p.borrow();
                borrowed.mark_as_prototype();
                let s = borrowed.shape();
                for k in &keys {
                    if s.lookup(k).is_some() {
                        return None;
                    }
                }
                s.prototype()
            };
            cur = next;
        }
        let attrs = crate::object::shape::slot::SlotAttributes::WRITABLE
            | crate::object::shape::slot::SlotAttributes::ENUMERABLE
            | crate::object::shape::slot::SlotAttributes::CONFIGURABLE;
        let mut final_shape = initial_shape.clone();
        for key in keys {
            final_shape = final_shape.insert_property_transition(
                crate::object::shape::shared_shape::TransitionKey {
                    property_key: key,
                    attributes: attrs,
                },
            );
            if final_shape.is_unique() {
                return None;
            }
        }
        Some(final_shape)
    }

    pub(crate) fn new(
        code: Gc<CodeBlock>,
        environments: EnvironmentStack,
        script_or_module: Option<ActiveRunnable>,
        realm: Realm,
    ) -> Self {
        Self {
            code,
            environments,
            home_object: None,
            script_or_module,
            realm,
            fields: ThinVec::default(),
            private_methods: ThinVec::default(),
            cached_instance_shape: GcRefCell::new(None),
            cached_binding_env: CachedBindingEnv::new(),
            has_lazy_prototype: std::cell::Cell::new(false),
            expected_props: std::cell::Cell::new(0),
        }
    }

    /// Marks this constructor function as having an unmaterialized lazy `prototype` property.
    #[inline]
    pub(crate) fn with_lazy_prototype(self) -> Self {
        self.has_lazy_prototype.set(true);
        self
    }

    /// Returns the codeblock of the function.
    #[must_use]
    pub fn codeblock(&self) -> &CodeBlock {
        &self.code
    }

    /// Push a private environment to the function.
    pub(crate) fn push_private_environment(&mut self, environment: Gc<PrivateEnvironment>) {
        self.environments.push_private(environment);
    }

    /// Returns true if the function object is a derived constructor.
    pub(crate) fn is_derived_constructor(&self) -> bool {
        self.code.is_derived_constructor()
    }

    /// Does this function have the `[[ClassFieldInitializerName]]` internal slot set to non-empty value.
    pub(crate) fn in_class_field_initializer(&self) -> bool {
        self.code.in_class_field_initializer()
    }

    /// Returns a reference to the function `[[HomeObject]]` slot if present.
    pub(crate) const fn get_home_object(&self) -> Option<&JsObject> {
        self.home_object.as_ref()
    }

    ///  Sets the `[[HomeObject]]` slot if present.
    pub(crate) fn set_home_object(&mut self, object: JsObject) {
        self.home_object = Some(object);
    }

    /// Returns the values of the `[[Fields]]` internal slot.
    pub(crate) fn get_fields(&self) -> &[ClassFieldDefinition] {
        &self.fields
    }

    /// Pushes a value to the `[[Fields]]` internal slot if present.
    pub(crate) fn push_field(
        &mut self,
        key: PropertyKey,
        value: JsFunction,
        function_name: Option<PropertyKey>,
    ) {
        self.fields
            .push(ClassFieldDefinition::Public(key, value, function_name));
    }

    /// Pushes a private value to the `[[Fields]]` internal slot if present.
    pub(crate) fn push_field_private(&mut self, name: PrivateName, value: JsFunction) {
        self.fields.push(ClassFieldDefinition::Private(name, value));
    }

    /// Returns the values of the `[[PrivateMethods]]` internal slot.
    pub(crate) fn get_private_methods(&self) -> &[(PrivateName, PrivateElement)] {
        &self.private_methods
    }

    /// Pushes a private method to the `[[PrivateMethods]]` internal slot if present.
    pub(crate) fn push_private_method(&mut self, name: PrivateName, method: PrivateElement) {
        self.private_methods.push((name, method));
    }

    /// Gets the `Realm` from where this function originates.
    #[must_use]
    pub const fn realm(&self) -> &Realm {
        &self.realm
    }

    /// Checks if this function is an ordinary function.
    pub(crate) fn is_ordinary(&self) -> bool {
        self.code.is_ordinary()
    }
}

/// The internal representation of a `Function` object.
#[derive(Debug, Clone, Copy)]
pub struct BuiltInFunctionObject;

impl IntrinsicObject for BuiltInFunctionObject {
    fn init(realm: &Realm) {
        let has_instance = BuiltInBuilder::callable(realm, Self::has_instance)
            .name(js_string!("[Symbol.hasInstance]"))
            .length(1)
            .build();

        let throw_type_error = realm.intrinsics().objects().throw_type_error();

        BuiltInBuilder::from_standard_constructor::<Self>(realm)
            .method(Self::apply, js_string!("apply"), 2)
            .method(Self::bind, js_string!("bind"), 1)
            .method(Self::call, js_string!("call"), 1)
            .method(Self::to_string, js_string!("toString"), 0)
            .property(JsSymbol::has_instance(), has_instance, Attribute::default())
            .accessor(
                js_string!("caller"),
                Some(throw_type_error.clone()),
                Some(throw_type_error.clone()),
                Attribute::CONFIGURABLE,
            )
            .accessor(
                js_string!("arguments"),
                Some(throw_type_error.clone()),
                Some(throw_type_error),
                Attribute::CONFIGURABLE,
            )
            .build();

        let prototype = realm.intrinsics().constructors().function().prototype();

        BuiltInBuilder::callable_with_object(realm, prototype.clone(), Self::prototype)
            .name(js_string!())
            .length(0)
            .build();

        prototype.set_prototype(Some(realm.intrinsics().constructors().object().prototype()));
    }

    fn get(intrinsics: &Intrinsics) -> JsObject {
        Self::STANDARD_CONSTRUCTOR(intrinsics.constructors()).constructor()
    }
}

impl BuiltInObject for BuiltInFunctionObject {
    const NAME: JsString = StaticJsStrings::FUNCTION;
}

impl BuiltInConstructor for BuiltInFunctionObject {
    const CONSTRUCTOR_ARGUMENTS: usize = 1;
    const PROTOTYPE_STORAGE_SLOTS: usize = 10;
    const CONSTRUCTOR_STORAGE_SLOTS: usize = 0;

    const STANDARD_CONSTRUCTOR: fn(&StandardConstructors) -> &StandardConstructor =
        StandardConstructors::function;

    /// `Function ( p1, p2, … , pn, body )`
    ///
    /// The `apply()` method invokes self with the first argument as the `this` value
    /// and the rest of the arguments provided as an array (or an array-like object).
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function-p1-p2-pn-body
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/Function
    fn constructor(
        new_target: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        let active_function = context
            .active_function_object()
            .unwrap_or_else(|| context.intrinsics().constructors().function().constructor());
        Self::create_dynamic_function(active_function, new_target, args, false, false, context)
            .map(Into::into)
    }
}

impl BuiltInFunctionObject {
    /// `CreateDynamicFunction ( constructor, newTarget, kind, args )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-createdynamicfunction
    pub(crate) fn create_dynamic_function(
        constructor: JsObject,
        new_target: &JsValue,
        args: &[JsValue],
        r#async: bool,
        generator: bool,
        context: &mut Context,
    ) -> JsResult<JsObject> {
        // 1. If newTarget is undefined, set newTarget to constructor.
        let new_target = if new_target.is_undefined() {
            constructor.into()
        } else {
            new_target.clone()
        };

        let strict = context.is_strict();

        let default = if r#async && generator {
            // 5. Else,
            //     a. Assert: kind is async-generator.
            //     b. Let prefix be "async function*".
            //     c. Let exprSym be the grammar symbol AsyncGeneratorExpression.
            //     d. Let bodySym be the grammar symbol AsyncGeneratorBody.
            //     e. Let parameterSym be the grammar symbol FormalParameters[+Yield, +Await].
            //     f. Let fallbackProto be "%AsyncGeneratorFunction.prototype%".
            StandardConstructors::async_generator_function
        } else if r#async {
            // 4. Else if kind is async, then
            //     a. Let prefix be "async function".
            //     b. Let exprSym be the grammar symbol AsyncFunctionExpression.
            //     c. Let bodySym be the grammar symbol AsyncFunctionBody.
            //     d. Let parameterSym be the grammar symbol FormalParameters[~Yield, +Await].
            //     e. Let fallbackProto be "%AsyncFunction.prototype%".
            StandardConstructors::async_function
        } else if generator {
            // 3. Else if kind is generator, then
            //     a. Let prefix be "function*".
            //     b. Let exprSym be the grammar symbol GeneratorExpression.
            //     c. Let bodySym be the grammar symbol GeneratorBody.
            //     d. Let parameterSym be the grammar symbol FormalParameters[+Yield, ~Await].
            //     e. Let fallbackProto be "%GeneratorFunction.prototype%".
            StandardConstructors::generator_function
        } else {
            // 2. If kind is normal, then
            //     a. Let prefix be "function".
            //     b. Let exprSym be the grammar symbol FunctionExpression.
            //     c. Let bodySym be the grammar symbol FunctionBody[~Yield, ~Await].
            //     d. Let parameterSym be the grammar symbol FormalParameters[~Yield, ~Await].
            //     e. Let fallbackProto be "%Function.prototype%".
            StandardConstructors::function
        };

        // 22. Let proto be ? GetPrototypeFromConstructor(newTarget, fallbackProto).
        let prototype = get_prototype_from_constructor(&new_target, default, context)?;

        // 6. Let argCount be the number of elements in parameterArgs.
        let (body, param_list) = if let Some((body, params)) = args.split_last() {
            // 7. Let parameterStrings be a new empty List.
            let mut parameters = Vec::with_capacity(args.len());

            // 8. For each element arg of parameterArgs, do
            for param in params {
                // a. Append ? ToString(arg) to parameterStrings.
                parameters.push(param.to_string(context)?);
            }

            // 9. Let bodyString be ? ToString(bodyArg).
            let body = body.to_string(context)?;

            (body, parameters)
        } else {
            (js_string!(), Vec::new())
        };
        let current_realm = context.realm().clone();

        context.host_hooks().ensure_can_compile_strings(
            current_realm,
            &param_list,
            &body,
            false,
            context,
        )?;

        let parameters = if param_list.is_empty() {
            FormalParameterList::default()
        } else {
            // 12. Let P be the empty String.
            // 13. If argCount > 0, then
            //     a. Set P to parameterStrings[0].
            //     b. Let k be 1.
            //     c. Repeat, while k < argCount,
            //         i. Let nextArgString be parameterStrings[k].
            //         ii. Set P to the string-concatenation of P, "," (a comma), and nextArgString.
            //         iii. Set k to k + 1.

            // TODO: Replace with standard `Iterator::intersperse` iterator method when it's stabilized.
            //       See: <https://github.com/rust-lang/rust/issues/79524>
            let parameters = itertools::Itertools::intersperse(
                param_list.iter().map(JsString::iter),
                js_str!(",").iter(),
            )
            .flatten()
            .collect::<Vec<_>>();
            let mut parser = Parser::new(Source::from_utf16(&parameters));
            parser.set_identifier(context.next_parser_identifier());

            // 17. Let parameters be ParseText(StringToCodePoints(P), parameterSym).
            // 18. If parameters is a List of errors, throw a SyntaxError exception.
            let parameters = parser
                .parse_formal_parameters(context.interner_mut(), generator, r#async)
                .map_err(|e| {
                    JsNativeError::syntax()
                        .with_message(format!("failed to parse function parameters: {e}"))
                })?;

            // It is a Syntax Error if FormalParameters Contains YieldExpression is true.
            if generator && contains(&parameters, ContainsSymbol::YieldExpression) {
                return Err(JsNativeError::syntax().with_message(
                    if r#async {
                        "yield expression is not allowed in formal parameter list of async generator"
                    } else {
                        "yield expression is not allowed in formal parameter list of generator"
                    }
                ).into());
            }

            // It is a Syntax Error if FormalParameters Contains AwaitExpression is true.
            if r#async && contains(&parameters, ContainsSymbol::AwaitExpression) {
                return Err(JsNativeError::syntax()
                    .with_message(
                        if generator {
                            "await expression is not allowed in formal parameter list of async function"
                        } else {
                            "await expression is not allowed in formal parameter list of async generator"
                        })
                    .into());
            }

            parameters
        };

        let body = if body.is_empty() {
            FunctionBody::new(StatementList::default(), Span::new((1, 1), (1, 1)))
        } else {
            // 14. Let bodyParseString be the string-concatenation of 0x000A (LINE FEED), bodyString, and 0x000A (LINE FEED).
            let mut body_parse = Vec::with_capacity(body.len());
            body_parse.push(u16::from(b'\n'));
            body_parse.extend(body.iter());
            body_parse.push(u16::from(b'\n'));

            // 19. Let body be ParseText(StringToCodePoints(bodyParseString), bodySym).
            // 20. If body is a List of errors, throw a SyntaxError exception.
            let mut parser = Parser::new(Source::from_utf16(&body_parse));
            parser.set_identifier(context.next_parser_identifier());

            // 19. Let body be ParseText(StringToCodePoints(bodyParseString), bodySym).
            // 20. If body is a List of errors, throw a SyntaxError exception.
            let body = parser
                .parse_function_body(context.interner_mut(), generator, r#async)
                .map_err(|e| {
                    JsNativeError::syntax()
                        .with_message(format!("failed to parse function body: {e}"))
                })?;

            // It is a Syntax Error if AllPrivateIdentifiersValid of StatementList with argument « »
            // is false unless the source text containing ScriptBody is eval code that is being
            // processed by a direct eval.
            // https://tc39.es/ecma262/#sec-scripts-static-semantics-early-errors
            if !all_private_identifiers_valid(&body, Vec::new()) {
                return Err(JsNativeError::syntax()
                    .with_message("invalid private identifier usage")
                    .into());
            }

            // 21. NOTE: The parameters and body are parsed separately to ensure that each is valid alone. For example, new Function("/*", "*/ ) {") does not evaluate to a function.
            // 22. NOTE: If this step is reached, sourceText must have the syntax of exprSym (although the reverse implication does not hold). The purpose of the next two steps is to enforce any Early Error rules which apply to exprSym directly.
            // 23. Let expr be ParseText(sourceText, exprSym).
            // 24. If expr is a List of errors, throw a SyntaxError exception.
            // Check for errors that apply for the combination of body and parameters.

            // Early Error: If BindingIdentifier is present and the source text matched by BindingIdentifier is strict mode code,
            // it is a Syntax Error if the StringValue of BindingIdentifier is "eval" or "arguments".
            if body.strict() {
                for name in bound_names(&parameters) {
                    if name == Sym::ARGUMENTS || name == Sym::EVAL {
                        return Err(JsNativeError::syntax()
                            .with_message("Unexpected 'eval' or 'arguments' in strict mode")
                            .into());
                    }
                }
            }

            // Early Error: If the source code matching FormalParameters is strict mode code,
            // the Early Error rules for UniqueFormalParameters : FormalParameters are applied.
            if (body.strict()) && parameters.has_duplicates() {
                return Err(JsNativeError::syntax()
                    .with_message("Duplicate parameter name not allowed in this context")
                    .into());
            }

            // Early Error: It is a Syntax Error if FunctionBodyContainsUseStrict of GeneratorBody is true
            // and IsSimpleParameterList of FormalParameters is false.
            if body.strict() && !parameters.is_simple() {
                return Err(JsNativeError::syntax()
                    .with_message(
                        "Illegal 'use strict' directive in function with non-simple parameter list",
                    )
                    .into());
            }

            // It is a Syntax Error if FunctionBody Contains SuperProperty is true.
            if contains(&body, ContainsSymbol::SuperProperty) {
                return Err(JsNativeError::syntax()
                    .with_message("invalid `super` reference")
                    .into());
            }

            // It is a Syntax Error if FunctionBody Contains SuperCall is true.
            if contains(&body, ContainsSymbol::SuperCall) {
                return Err(JsNativeError::syntax()
                    .with_message("invalid `super` call")
                    .into());
            }

            // It is a Syntax Error if any element of the BoundNames of FormalParameters
            // also occurs in the LexicallyDeclaredNames of FunctionBody.
            // https://tc39.es/ecma262/#sec-function-definitions-static-semantics-early-errors
            {
                let lexically_declared_names = lexically_declared_names(&body);
                for name in bound_names(&parameters) {
                    if lexically_declared_names.contains(&name) {
                        return Err(JsNativeError::syntax()
                            .with_message(format!(
                                "Redeclaration of formal parameter `{}`",
                                context.interner().resolve_expect(name)
                            ))
                            .into());
                    }
                }
            }

            body
        };

        // TODO: create SourceText : "anonymous(" parameters \n ") {" body_parse "}"

        let function_span_start = Position::new(1, 1);
        let function_span_end = body.span().end();
        let mut function = boa_ast::function::FunctionExpression::new(
            None,
            parameters,
            body,
            None,
            false,
            Span::new(function_span_start, function_span_end),
        );
        if let Err(reason) =
            function.analyze_scope(strict, context.realm().scope(), context.interner())
        {
            return Err(js_error!(SyntaxError: "failed to analyze function scope: {}", reason));
        }

        let in_with = context.vm.frame().environments.has_object_environment();
        let spanned_source_text = SpannedSourceText::new_empty();

        let code = FunctionCompiler::new(spanned_source_text)
            .name(js_string!("anonymous"))
            .generator(generator)
            .r#async(r#async)
            .in_with(in_with)
            .force_function_scope(true)
            .compile(
                function.parameters(),
                function.body(),
                context.realm().scope().clone(),
                context.realm().scope().clone(),
                function.scopes(),
                function.contains_direct_eval(),
                context.interner_mut(),
            );

        let saved = context.vm.frame_mut().environments.pop_to_global();
        let function_object = crate::vm::create_function_object(code, prototype, context);
        context
            .vm
            .frame_mut()
            .environments
            .restore_from_saved(saved);

        Ok(function_object)
    }

    /// `Function.prototype.apply ( thisArg, argArray )`
    ///
    /// The `apply()` method invokes self with the first argument as the `this` value
    /// and the rest of the arguments provided as an array (or an array-like object).
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.apply
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/apply
    pub(crate) fn apply(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let func be the this value.
        // 2. If IsCallable(func) is false, throw a TypeError exception.
        let func = this.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message(format!("{} is not a function", this.display()))
        })?;

        let this_arg = args.get_or_undefined(0);
        let arg_array = args.get_or_undefined(1);
        // 3. If argArray is undefined or null, then
        if arg_array.is_null_or_undefined() {
            // a. Perform PrepareForTailCall().
            // TODO?: 3.a. PrepareForTailCall

            // b. Return ? Call(func, thisArg).
            return func.call(this_arg, &[], context);
        }

        // 4. Let argList be ? CreateListFromArrayLike(argArray).
        let arg_list = arg_array.create_list_from_array_like(&[], context)?;

        // 5. Perform PrepareForTailCall().
        // TODO?: 5. PrepareForTailCall

        // 6. Return ? Call(func, thisArg, argList).
        func.call(this_arg, &arg_list, context)
    }

    /// `Function.prototype.bind ( thisArg, ...args )`
    ///
    /// The `bind()` method creates a new function that, when called, has its
    /// this keyword set to the provided value, with a given sequence of arguments
    /// preceding any provided when the new function is called.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.bind
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_objects/Function/bind
    fn bind(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let Target be the this value.
        // 2. If IsCallable(Target) is false, throw a TypeError exception.
        let target = this.as_callable().ok_or_else(|| {
            JsNativeError::typ()
                .with_message("cannot bind `this` without a `[[Call]]` internal method")
        })?;

        let this_arg = args.get_or_undefined(0).clone();
        let bound_args = args.get(1..).unwrap_or(&[]).to_vec();
        let arg_count = bound_args.len() as i64;

        // 3. Let F be ? BoundFunctionCreate(Target, thisArg, args).
        let f = BoundFunction::create(target.clone(), this_arg, bound_args, context)?;

        // 4. Let L be 0.
        let mut l = JsValue::new(0);

        // 5. Let targetHasLength be ? HasOwnProperty(Target, "length").
        // 6. If targetHasLength is true, then
        if target.has_own_property(StaticJsStrings::LENGTH, context)? {
            // a. Let targetLen be ? Get(Target, "length").
            let target_len = target.get(StaticJsStrings::LENGTH, context)?;
            // b. If Type(targetLen) is Number, then
            if target_len.is_number() {
                // 1. Let targetLenAsInt be ! ToIntegerOrInfinity(targetLen).
                match target_len
                    .to_integer_or_infinity(context)
                    .js_expect("to_integer_or_infinity cannot fail for a number")?
                {
                    // i. If targetLen is +∞𝔽, set L to +∞.
                    IntegerOrInfinity::PositiveInfinity => l = f64::INFINITY.into(),
                    // ii. Else if targetLen is -∞𝔽, set L to 0.
                    IntegerOrInfinity::NegativeInfinity => {}
                    // iii. Else,
                    IntegerOrInfinity::Integer(target_len) => {
                        // 2. Assert: targetLenAsInt is finite.
                        // 3. Let argCount be the number of elements in args.
                        // 4. Set L to max(targetLenAsInt - argCount, 0).
                        l = (target_len - arg_count).max(0).into();
                    }
                }
            }
        }

        // 7. Perform ! SetFunctionLength(F, L).
        f.define_property_or_throw(
            StaticJsStrings::LENGTH,
            PropertyDescriptor::builder()
                .value(l)
                .writable(false)
                .enumerable(false)
                .configurable(true),
            context,
        )
        .js_expect("defining the `length` property for a new object should not fail")?;

        // 8. Let targetName be ? Get(Target, "name").
        let target_name = target.get(js_string!("name"), context)?;

        // 9. If Type(targetName) is not String, set targetName to the empty String.
        let target_name = target_name.as_string().unwrap_or_default();

        // 10. Perform SetFunctionName(F, targetName, "bound").
        set_function_name(&f, &target_name.into(), Some(js_str!("bound")), context)?;

        // 11. Return F.
        Ok(f.into())
    }

    /// `Function.prototype.call ( thisArg, ...args )`
    ///
    /// The `call()` method calls a function with a given this value and arguments provided individually.
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.call
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/call
    pub(crate) fn call(
        this: &JsValue,
        args: &[JsValue],
        context: &mut Context,
    ) -> JsResult<JsValue> {
        // 1. Let func be the this value.
        // 2. If IsCallable(func) is false, throw a TypeError exception.
        let func = this.as_callable().ok_or_else(|| {
            JsNativeError::typ().with_message(format!("{} is not a function", this.display()))
        })?;
        let this_arg = args.get_or_undefined(0);

        // 3. Perform PrepareForTailCall().
        // TODO?: 3. Perform PrepareForTailCall

        // 4. Return ? Call(func, thisArg, args).
        func.call(this_arg, args.get(1..).unwrap_or(&[]), context)
    }

    /// `Function.prototype.toString()`
    ///
    /// More information:
    ///  - [MDN documentation][mdn]
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype.tostring
    /// [mdn]: https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/Function/toString
    #[allow(clippy::wrong_self_convention)]
    fn to_string(this: &JsValue, _: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let func be the this value.
        let func = this;

        // TODO:
        //    2. If func is an Object, func has a [[SourceText]] internal slot, func.[[SourceText]] is a sequence of Unicode code points,and HostHasSourceTextAvailable(func) is true, then
        //        a. Return CodePointsToString(func.[[SourceText]]).

        // 3. If func is a built-in function object, return an implementation-defined String source code representation of func.
        //    The representation must have the syntax of a NativeFunction. Additionally, if func has an [[InitialName]] internal slot and
        //    func.[[InitialName]] is a String, the portion of the returned String that would be matched by
        //    NativeFunctionAccessor_opt PropertyName must be the value of func.[[InitialName]].

        // 4. If func is an Object and IsCallable(func) is true, return an implementation-defined String source code representation of func.
        //    The representation must have the syntax of a NativeFunction.
        // 5. Throw a TypeError exception.
        let Some(object) = func.as_callable() else {
            return Err(JsNativeError::typ().with_message("not a function").into());
        };

        if object.is::<NativeFunctionObject>() {
            let name = {
                // Is there a case here where if there is no name field on a value
                // name should default to None? Do all functions have names set?
                let value = object.get(js_string!("name"), &mut *context)?;
                if value.is_null_or_undefined() {
                    js_string!()
                } else {
                    value.to_string(context)?
                }
            };
            if is_valid_native_function_name(&name) {
                return Ok(js_string!(
                    js_str!("function "),
                    &name,
                    js_str!("() { [native code] }")
                )
                .into());
            }
            return Ok(js_string!("function () { [native code] }").into());
        } else if object.is::<Proxy>() || object.is::<BoundFunction>() {
            return Ok(js_string!("function () { [native code] }").into());
        }

        let function = object
            .downcast_ref::<OrdinaryFunction>()
            .ok_or_else(|| JsNativeError::typ().with_message("not a function"))?;

        let code = function.codeblock();
        if let Some(src) = code.source_info().text_spanned().to_js_string() {
            return Ok(src.into());
        }

        Ok(js_string!(
            js_str!("function "),
            code.name(),
            js_str!("() { [native code] }")
        )
        .into())
    }

    /// `Function.prototype [ @@hasInstance ] ( V )`
    ///
    /// More information:
    ///  - [ECMAScript reference][spec]
    ///
    /// [spec]: https://tc39.es/ecma262/#sec-function.prototype-@@hasinstance
    fn has_instance(this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
        // 1. Let F be the this value.
        // 2. Return ? OrdinaryHasInstance(F, V).
        Ok(JsValue::ordinary_has_instance(this, args.get_or_undefined(0), context)?.into())
    }

    #[allow(clippy::unnecessary_wraps)]
    fn prototype(_: &JsValue, _: &[JsValue], _: &mut Context) -> JsResult<JsValue> {
        Ok(JsValue::undefined())
    }
}

/// Returns whether `name` conforms to `NativeFunctionAccessor_opt PropertyName_opt`
/// in ECMAScript's `NativeFunction` grammar for `Function.prototype.toString()`.
fn is_valid_native_function_name(name: &JsString) -> bool {
    let Ok(s) = name.to_std_string() else {
        return false;
    };
    if s.is_empty() {
        return true;
    }
    let prop = if let Some(rest) = s.strip_prefix("get ").or_else(|| s.strip_prefix("set ")) {
        if rest.is_empty() {
            return false;
        }
        rest
    } else {
        s.as_str()
    };

    if prop.starts_with('[') && prop.ends_with(']') {
        let mut depth = 0usize;
        for (idx, ch) in prop.char_indices() {
            match ch {
                '[' => depth += 1,
                ']' => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                    if depth == 0 && idx + 1 != prop.len() {
                        return false;
                    }
                }
                _ => {}
            }
        }
        return depth == 0;
    }

    let mut chars = prop.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    let valid_start = if first.is_ascii() {
        first.is_ascii_alphabetic() || matches!(first, '_' | '$')
    } else {
        first.is_alphabetic()
    };
    if !valid_start {
        return false;
    }
    chars.all(|ch| {
        if ch.is_ascii() {
            ch.is_ascii_alphanumeric() || matches!(ch, '_' | '$')
        } else {
            matches!(ch, '\u{200C}' | '\u{200D}') || ch.is_alphanumeric()
        }
    })
}

/// Abstract operation `SetFunctionName`
///
/// More information:
///  - [ECMAScript reference][spec]
///
/// [spec]: https://tc39.es/ecma262/#sec-setfunctionname
pub(crate) fn set_function_name(
    function: &JsObject,
    name: &PropertyKey,
    prefix: Option<JsStr<'_>>,
    context: &mut Context,
) -> JsResult<()> {
    // 1. Assert: F is an extensible object that does not have a "name" own property.
    // 2. If Type(name) is Symbol, then
    let mut name = match name {
        PropertyKey::Symbol(sym) => {
            // a. Let description be name's [[Description]] value.
            // b. If description is undefined, set name to the empty String.
            // c. Else, set name to the string-concatenation of "[", description, and "]".
            sym.description().map_or_else(
                || js_string!(),
                |desc| js_string!(js_str!("["), &desc, js_str!("]")),
            )
        }
        PropertyKey::String(string) => string.clone(),
        PropertyKey::Index(index) => js_string!(format!("{}", index.get())),
    };

    // 3. Else if name is a Private Name, then
    // a. Set name to name.[[Description]].
    // todo: implement Private Names

    // 4. If F has an [[InitialName]] internal slot, then
    // a. Set F.[[InitialName]] to name.
    // todo: implement [[InitialName]] for builtins

    // 5. If prefix is present, then
    if let Some(prefix) = prefix {
        name = js_string!(prefix, js_str!(" "), &name);
        // b. If F has an [[InitialName]] internal slot, then
        // i. Optionally, set F.[[InitialName]] to name.
        // todo: implement [[InitialName]] for builtins
    }

    // Fast path for freshly-created functions whose shape is still one of the built-in
    // function templates (`"length"` at slot 0, `"name"` at slot 1 with
    // `READONLY | NON_ENUMERABLE | CONFIGURABLE`): overwrite slot 1 directly.
    if std::ptr::fn_addr_eq(
        function.vtable().__define_own_property__,
        ORDINARY_INTERNAL_METHODS.__define_own_property__,
    ) {
        let templates = context.intrinsics().templates();
        let mut borrowed = function.borrow_mut();
        let shape_addr = borrowed.shape().to_addr_usize();
        if shape_addr == templates.function().shape().to_addr_usize()
            || shape_addr == templates.function_with_prototype().shape().to_addr_usize()
            || shape_addr == templates.async_function().shape().to_addr_usize()
            || shape_addr == templates.generator_function().shape().to_addr_usize()
            || shape_addr == templates.async_generator_function().shape().to_addr_usize()
        {
            borrowed.properties_mut().storage[1] = JsValue::new(name);
            return Ok(());
        }
    }

    // 6. Return ! DefinePropertyOrThrow(F, "name", PropertyDescriptor { [[Value]]: name,
    // [[Writable]]: false, [[Enumerable]]: false, [[Configurable]]: true }).
    function
        .define_property_or_throw(
            js_string!("name"),
            PropertyDescriptor::builder()
                .value(name)
                .writable(false)
                .enumerable(false)
                .configurable(true),
            context,
        )
        .js_expect("defining the `name` property must not fail per the spec")?;

    Ok(())
}

/// Call this object.
///
/// # Panics
///
/// Panics if the object is currently mutably borrowed.
// <https://tc39.es/ecma262/#sec-prepareforordinarycall>
// <https://tc39.es/ecma262/#sec-ecmascript-function-objects-call-thisargument-argumentslist>
pub(crate) fn function_call(
    function_object: &JsObject,
    argument_count: usize,
    #[allow(
        unused_variables,
        reason = "Only used if native-backtrace feature is enabled"
    )]
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    context.check_runtime_limits()?;

    let function = function_object
        .downcast_ref::<OrdinaryFunction>()
        .js_expect("not a function")?;
    let realm = function.realm().clone();

    if function.code.is_class_constructor() {
        debug_assert!(
            function.is_ordinary(),
            "only ordinary functions can be classes"
        );
        return Err(JsNativeError::typ()
            .with_message("class constructor cannot be invoked without 'new'")
            .with_realm(realm)
            .into());
    }

    let code = function.code.clone();
    let script_or_module = function.script_or_module.clone();
    let global_env = realm.environment();
    let can_cache_binding_env = !code.is_lazy()
        && code.has_binding_identifier()
        && !code.has_function_scope()
        && !global_env.poisoned()
        && !global_env.with()
        && !function.environments.has_object_environment()
        && function
            .environments
            .current_declarative_ref(global_env)
            .is_none_or(|e| !e.poisoned() && !e.with());
    let (environments, used_cached_binding_env) =
        if can_cache_binding_env && let Some(cached) = function.cached_binding_env.get() {
            (cached.clone(), true)
        } else {
            (function.environments.clone(), false)
        };

    drop(function);

    let code = if code.is_lazy() {
        let compiled = code.compile_lazy(context.interner_mut());
        if let Some(mut func_mut) = function_object.downcast_mut::<OrdinaryFunction>() {
            func_mut.code = compiled.clone();
        }
        compiled
    } else {
        code
    };

    if code
        .graph_walk
        .as_deref()
        .is_some_and(crate::vm::graph_walk::GraphWalkMeta::is_clone)
    {
        if context.vm.skip_graph_clone_once {
            context.vm.skip_graph_clone_once = false;
        } else {
            let stack_len = context.vm.stack.stack.len();
            let base = stack_len - argument_count - 2;
            let call_args: Vec<JsValue> = context.vm.stack.stack[base + 2..stack_len].to_vec();
            let clone_fn_val = JsValue::new(function_object.clone());
            let realm_addr = realm.addr() as usize;
            let ic_epoch = boa_gc::collection_epoch();
            if let Some(res) = crate::vm::graph_walk::try_exec_for_in_graph_clone(
                &code,
                &environments,
                &clone_fn_val,
                &call_args,
                realm_addr,
                ic_epoch,
                context.context(),
            ) {
                context.vm.stack.stack.truncate(base);
                let val = res?;
                context.vm.stack.push(val);
                return Ok(CallValue::Complete);
            }
        }
    }

    let env_fp = environments.len() as u32;

    let frame = CallFrame::new(code, script_or_module, environments, realm)
        .with_argument_count(argument_count as u32)
        .with_env_fp(env_fp);

    #[cfg(feature = "native-backtrace")]
    {
        let native_source_info = context.native_source_info();
        context
            .vm
            .shadow_stack
            .patch_last_native(native_source_info);
    }

    context.vm.push_frame(frame);
    context.vm.set_return_value(JsValue::undefined());

    let context = context.context();

    let lexical_this_mode = context.vm.frame().code_block.this_mode == ThisMode::Lexical;
    let has_binding_identifier = context.vm.frame().code_block().has_binding_identifier();
    let has_function_scope = context.vm.frame().code_block().has_function_scope();

    let this = if lexical_this_mode {
        ThisBindingStatus::Lexical
    } else if context.vm.frame().code_block.strict() {
        context.vm.frame_mut().flags |= CallFrameFlags::THIS_VALUE_CACHED;
        if has_function_scope {
            ThisBindingStatus::Initialized(context.vm.stack.get_this(context.vm.frame()))
        } else {
            ThisBindingStatus::Uninitialized
        }
    } else {
        let this = context.vm.stack.get_this(context.vm.frame());
        if this.is_null_or_undefined() {
            context.vm.frame_mut().flags |= CallFrameFlags::THIS_VALUE_CACHED;
            let this: JsValue = context.realm().global_this().clone().into();
            context.vm.stack.set_this(
                context.vm.frames.last().js_expect("frame must exist")?,
                this.clone(),
            );
            ThisBindingStatus::Initialized(this)
        } else {
            let this: JsValue = this
                .to_object(context)
                .js_expect("conversion cannot fail")?
                .into();
            context.vm.frame_mut().flags |= CallFrameFlags::THIS_VALUE_CACHED;
            context.vm.stack.set_this(
                context.vm.frames.last().js_expect("frame must exist")?,
                this.clone(),
            );
            ThisBindingStatus::Initialized(this)
        }
    };

    let mut last_env = 0;

    if has_binding_identifier {
        if !used_cached_binding_env {
            let frame = context.vm.frame_mut();
            let global = frame.realm.environment();
            let index = frame.environments.push_lexical(1, global);
            frame.environments.put_lexical_value(
                BindingLocatorScope::Stack(index),
                0,
                function_object.clone().into(),
                global,
            );
            if !has_function_scope
                && !global.poisoned()
                && !global.with()
                && !frame.environments.has_object_environment()
                && frame
                    .environments
                    .current_declarative_ref(global)
                    .is_some_and(|e| !e.poisoned() && !e.with())
                && let Some(func) = function_object.downcast_ref::<OrdinaryFunction>()
            {
                func.cached_binding_env.set(frame.environments.clone());
            }
        }
        last_env += 1;
    }

    if has_function_scope {
        let scope = context.vm.frame().code_block().constant_scope(last_env);
        let frame = context.vm.frame_mut();
        let global = frame.realm.environment();
        frame.environments.push_function(
            scope,
            FunctionSlots::new(this, function_object.clone(), None),
            global,
        );
    }

    Ok(CallValue::Ready)
}

/// Construct an instance of this object with the specified arguments.
///
/// # Panics
///
/// Panics if the object is currently mutably borrowed.
// <https://tc39.es/ecma262/#sec-ecmascript-function-objects-construct-argumentslist-newtarget>
pub(crate) fn function_construct(
    this_function_object: &JsObject,
    argument_count: usize,
    context: &mut InternalMethodCallContext<'_>,
) -> JsResult<CallValue> {
    context.check_runtime_limits()?;

    let new_target = context.vm.stack.pop();
    let same_new_target = new_target
        .as_object_borrowed()
        .is_some_and(|nt| JsObject::equals(this_function_object, &nt));

    let function = this_function_object
        .downcast_ref::<OrdinaryFunction>()
        .js_expect("not a function")?;
    let realm = function.realm().clone();

    debug_assert!(
        function.is_ordinary(),
        "only ordinary functions can be constructed"
    );

    let code = function.code.clone();
    let environments = function.environments.clone();
    let script_or_module = function.script_or_module.clone();
    let has_instance_elements = function.has_instance_elements();
    let cached_shape = if same_new_target && !code.is_derived_constructor() {
        function.cached_instance_shape_for(this_function_object)
    } else {
        None
    };
    drop(function);

    let code = if code.is_lazy() {
        let compiled = code.compile_lazy(context.interner_mut());
        if let Some(mut func_mut) = this_function_object.downcast_mut::<OrdinaryFunction>() {
            func_mut.code = compiled.clone();
        }
        compiled
    } else {
        code
    };

    let env_fp = environments.len() as u32;

    let this = if code.is_derived_constructor() {
        None
    } else if let Some(shape) = cached_shape {
        let this = JsObject::from_shape_and_data(shape, OrdinaryObject).upcast();
        if has_instance_elements {
            this.initialize_instance_elements(this_function_object, context)?;
        }
        Some(this)
    } else {
        // If the prototype of the constructor is not an object, then use the default object
        // prototype as prototype for the new object
        // see <https://tc39.es/ecma262/#sec-ordinarycreatefromconstructor>
        // see <https://tc39.es/ecma262/#sec-getprototypefromconstructor>
        let prototype =
            get_prototype_from_constructor(&new_target, StandardConstructors::object, context)?;
        let this = JsObject::from_proto_and_data_with_shared_shape(
            context.root_shape(),
            prototype,
            OrdinaryObject,
        )
        .upcast();

        if same_new_target && OrdinaryFunction::has_ordinary_ctor_get(this_function_object) {
            if let Some(func) = this_function_object.downcast_ref::<OrdinaryFunction>()
                && !func.has_lazy_prototype.get()
            {
                drop(
                    func.refresh_cached_instance_shape(this_function_object, context.root_shape()),
                );
            }
        }

        if has_instance_elements {
            this.initialize_instance_elements(this_function_object, context)?;
        }

        Some(this)
    };

    let mut frame = CallFrame::new(code, script_or_module, environments, realm)
        .with_argument_count(argument_count as u32)
        .with_env_fp(env_fp)
        .with_flags(CallFrameFlags::CONSTRUCT);

    // We push the `this` below so we can mark this function as having the this value
    // cached if it's initialized.
    frame
        .flags
        .set(CallFrameFlags::THIS_VALUE_CACHED, this.is_some());

    #[cfg(feature = "native-backtrace")]
    {
        let native_source_info = context.native_source_info();
        context
            .vm
            .shadow_stack
            .patch_last_native(native_source_info);
    }

    context.vm.push_frame(frame);
    context.vm.set_return_value(JsValue::undefined());

    let mut last_env = 0;

    let has_binding_identifier = context.vm.frame().code_block().has_binding_identifier();
    let has_function_scope = context.vm.frame().code_block().has_function_scope();

    if has_binding_identifier {
        let frame = context.vm.frame_mut();
        let global = frame.realm.environment();
        let index = frame.environments.push_lexical(1, global);
        frame.environments.put_lexical_value(
            BindingLocatorScope::Stack(index),
            0,
            this_function_object.clone().into(),
            global,
        );
        last_env += 1;
    }

    if has_function_scope {
        let scope = context.vm.frame().code_block().constant_scope(last_env);
        let frame = context.vm.frame_mut();
        let global = frame.realm.environment();
        frame.environments.push_function(
            scope,
            FunctionSlots::new(
                this.clone().map_or(ThisBindingStatus::Uninitialized, |o| {
                    ThisBindingStatus::Initialized(o.into())
                }),
                this_function_object.clone(),
                Some(
                    new_target
                        .as_object()
                        .js_expect("new.target should be an object")?
                        .clone(),
                ),
            ),
            global,
        );
    }

    let context = context.context();
    context.vm.stack.set_this(
        context.vm.frames.last().js_expect("frame must exist")?,
        this.map(JsValue::new).unwrap_or_default(),
    );

    Ok(CallValue::Ready)
}
