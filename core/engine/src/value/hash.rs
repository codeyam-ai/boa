use super::JsValue;
use crate::JsVariant;
use crate::builtins::Number;
use std::hash::{Hash, Hasher};

impl PartialEq for JsValue {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Self::same_value_zero(self, other)
    }
}

impl Eq for JsValue {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct UndefinedHashable;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NullHashable;

#[derive(Debug, Clone, Copy)]
struct RationalHashable(f64);

impl PartialEq for RationalHashable {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Number::same_value(self.0, other.0)
    }
}

impl Eq for RationalHashable {}

impl Hash for RationalHashable {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Mix the upper bits of IEEE-754 `f64` (where small integers store their
        // exponent and mantissa while low bits are zero) down into the low bits so
        // non-cryptographic hashers like `FxHasher` distribute keys uniformly.
        let mut bits = self.0.to_bits();
        bits ^= bits >> 33;
        bits = bits.wrapping_mul(0xff51_afd7_ed55_8ccd);
        bits ^= bits >> 33;
        state.write_u64(bits);
    }
}

impl Hash for JsValue {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let Some(integer) = self.as_i32() {
            RationalHashable(f64::from(integer)).hash(state);
            return;
        }
        self.hash_slow(state);
    }
}

impl JsValue {
    #[cold]
    #[inline(never)]
    fn hash_slow<H: Hasher>(&self, state: &mut H) {
        match self.variant() {
            JsVariant::Undefined => UndefinedHashable.hash(state),
            JsVariant::Null => NullHashable.hash(state),
            JsVariant::String(string) => string.hash(state),
            JsVariant::Boolean(boolean) => boolean.hash(state),
            JsVariant::Integer32(integer) => RationalHashable(f64::from(integer)).hash(state),
            JsVariant::BigInt(bigint) => bigint.hash(state),
            JsVariant::Float64(rational) => RationalHashable(rational).hash(state),
            JsVariant::Symbol(symbol) => Hash::hash(&symbol, state),
            JsVariant::Object(object) => object.hash(state),
        }
    }
}
