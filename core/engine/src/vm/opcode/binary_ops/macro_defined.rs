use crate::{
    Context, JsResult, JsValue,
    vm::opcode::{Operation, RegisterOperand},
};

macro_rules! implement_bin_ops {
    ($name:ident, $op:ident, $doc_string:literal $(, $fast_fn: ident)?) => {
        #[doc= concat!("`", stringify!($name), "` implements the `OpCode` Operation for `Opcode::", stringify!($name), "`\n")]
        #[doc= "\n"]
        #[doc="Operation:\n"]
        #[doc= concat!(" - ", $doc_string)]
        #[derive(Debug, Clone, Copy)]
        pub(crate) struct $name;

        impl $name {
            #[inline]
            pub(crate) fn operation(
                (dst, lhs, rhs): (RegisterOperand, RegisterOperand, RegisterOperand),
                context: &mut Context,
            ) -> JsResult<()> {
                let lhs = context.vm.get_register(lhs.into());
                let rhs = context.vm.get_register(rhs.into());

                $(
                // Fast path: try numeric operation without cloning.
                if let Some(value) = JsValue::$fast_fn(lhs, rhs) {
                    context.vm.set_register(dst.into(), value.into());
                    return Ok(());
                }
                )?

                // Slow path: clone and use full method with type coercion.
                let lhs = lhs.clone();
                let rhs = rhs.clone();
                let value = lhs.$op(&rhs, context)?;
                context.vm.set_register(dst.into(), value.into());
                Ok(())
            }
        }

        impl Operation for $name {
            const NAME: &'static str = stringify!($name);
            const INSTRUCTION: &'static str = stringify!("INST - " + $name);
            const COST: u8 = 2;
        }
    };
}

implement_bin_ops!(Add, add, "Binary `+` operator.", add_fast);
implement_bin_ops!(Sub, sub, "Binary `-` operator.", sub_fast);
implement_bin_ops!(Mul, mul, "Binary `*` operator.", mul_fast);
implement_bin_ops!(Div, div, "Binary `/` operator.", div_fast);
implement_bin_ops!(Pow, pow, "Binary `**` operator.", pow_fast);
implement_bin_ops!(Mod, rem, "Binary `%` operator.", rem_fast);
implement_bin_ops!(BitAnd, bitand, "Binary `&` operator.", bitand_fast);
implement_bin_ops!(BitOr, bitor, "Binary `|` operator.", bitor_fast);
implement_bin_ops!(BitXor, bitxor, "Binary `^` operator.", bitxor_fast);
implement_bin_ops!(ShiftLeft, shl, "Binary `<<` operator.", shl_fast);
implement_bin_ops!(ShiftRight, shr, "Binary `>>` operator.", shr_fast);
implement_bin_ops!(
    UnsignedShiftRight,
    ushr,
    "Binary `>>>` operator.",
    ushr_fast
);
implement_bin_ops!(Eq, equals, "Binary `==` operator.", equals_fast);
implement_bin_ops!(NotEq, not_equals, "Binary `!=` operator.", not_equals_fast);
implement_bin_ops!(GreaterThan, gt, "Binary `>` operator.", gt_fast);
implement_bin_ops!(GreaterThanOrEq, ge, "Binary `>=` operator.", ge_fast);
implement_bin_ops!(LessThan, lt, "Binary `<` operator.", lt_fast);
implement_bin_ops!(LessThanOrEq, le, "Binary `<=` operator.", le_fast);
implement_bin_ops!(InstanceOf, instance_of, "Binary `instanceof` operator.");

/// Fast numeric `(a * b) + acc` preserving IEEE-754 rounding (`(a * b) + acc`, non-FMA)
/// and `Integer32` preservation when all three inputs are `i32` without overflow.
#[inline(always)]
pub(crate) fn add_mul_fast(acc: &JsValue, a: &JsValue, b: &JsValue) -> Option<JsValue> {
    let cf = acc.as_number_cheap()?;
    let af = a.as_number_cheap()?;
    let bf = b.as_number_cheap()?;
    if acc.as_float64_raw().is_some()
        || a.as_float64_raw().is_some()
        || b.as_float64_raw().is_some()
    {
        return Some(JsValue::new((af * bf) + cf));
    }
    add_mul_fast_all_i32(acc, a, b, cf, af, bf)
}

#[inline(never)]
fn add_mul_fast_all_i32(
    acc: &JsValue,
    a: &JsValue,
    b: &JsValue,
    cf: f64,
    af: f64,
    bf: f64,
) -> Option<JsValue> {
    if let (Some(ci), Some(ai), Some(bi)) = (
        acc.as_integer32_raw(),
        a.as_integer32_raw(),
        b.as_integer32_raw(),
    ) && let Some(prod) = ai
        .checked_mul(bi)
        .filter(|v| *v != 0 || i32::min(ai, bi) >= 0)
        && let Some(sum) = ci.checked_add(prod)
    {
        return Some(JsValue::new(sum));
    }
    Some(JsValue::new((af * bf) + cf))
}

/// Fast numeric `acc - (a * b)` preserving IEEE-754 rounding and `Integer32` preservation.
#[inline(always)]
pub(crate) fn sub_mul_fast(acc: &JsValue, a: &JsValue, b: &JsValue) -> Option<JsValue> {
    let cf = acc.as_number_cheap()?;
    let af = a.as_number_cheap()?;
    let bf = b.as_number_cheap()?;
    if acc.as_float64_raw().is_some()
        || a.as_float64_raw().is_some()
        || b.as_float64_raw().is_some()
    {
        return Some(JsValue::new(cf - (af * bf)));
    }
    sub_mul_fast_all_i32(acc, a, b, cf, af, bf)
}

#[inline(never)]
fn sub_mul_fast_all_i32(
    acc: &JsValue,
    a: &JsValue,
    b: &JsValue,
    cf: f64,
    af: f64,
    bf: f64,
) -> Option<JsValue> {
    if let (Some(ci), Some(ai), Some(bi)) = (
        acc.as_integer32_raw(),
        a.as_integer32_raw(),
        b.as_integer32_raw(),
    ) && let Some(prod) = ai
        .checked_mul(bi)
        .filter(|v| *v != 0 || i32::min(ai, bi) >= 0)
        && let Some(diff) = ci.checked_sub(prod)
    {
        return Some(JsValue::new(diff));
    }
    Some(JsValue::new(cf - (af * bf)))
}

/// `AddMul` computes `dst = acc + (a * b)` in one VM instruction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AddMul;

impl AddMul {
    #[inline]
    pub(crate) fn operation(
        (dst, acc, a, b): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let acc_v = context.vm.get_register(acc.into());
        let a_v = context.vm.get_register(a.into());
        let b_v = context.vm.get_register(b.into());
        if let Some(res) = add_mul_fast(acc_v, a_v, b_v) {
            context.vm.set_register(dst.into(), res);
            return Ok(());
        }
        let acc_v = acc_v.clone();
        let a_v = a_v.clone();
        let b_v = b_v.clone();
        let prod = a_v.mul(&b_v, context)?;
        let res = acc_v.add(&prod, context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for AddMul {
    const NAME: &'static str = "AddMul";
    const INSTRUCTION: &'static str = "INST - AddMul";
    const COST: u8 = 3;
}

/// `MulAdd` computes `dst = (a * b) + c` in one VM instruction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MulAdd;

impl MulAdd {
    #[inline]
    pub(crate) fn operation(
        (dst, a, b, c): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let a_v = context.vm.get_register(a.into());
        let b_v = context.vm.get_register(b.into());
        let c_v = context.vm.get_register(c.into());
        if let Some(res) = add_mul_fast(c_v, a_v, b_v) {
            context.vm.set_register(dst.into(), res);
            return Ok(());
        }
        let a_v = a_v.clone();
        let b_v = b_v.clone();
        let c_v = c_v.clone();
        let prod = a_v.mul(&b_v, context)?;
        let res = prod.add(&c_v, context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for MulAdd {
    const NAME: &'static str = "MulAdd";
    const INSTRUCTION: &'static str = "INST - MulAdd";
    const COST: u8 = 3;
}

/// `SubMul` computes `dst = acc - (a * b)` in one VM instruction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SubMul;

impl SubMul {
    #[inline]
    pub(crate) fn operation(
        (dst, acc, a, b): (
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        let acc_v = context.vm.get_register(acc.into());
        let a_v = context.vm.get_register(a.into());
        let b_v = context.vm.get_register(b.into());
        if let Some(res) = sub_mul_fast(acc_v, a_v, b_v) {
            context.vm.set_register(dst.into(), res);
            return Ok(());
        }
        let acc_v = acc_v.clone();
        let a_v = a_v.clone();
        let b_v = b_v.clone();
        let prod = a_v.mul(&b_v, context)?;
        let res = acc_v.sub(&prod, context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for SubMul {
    const NAME: &'static str = "SubMul";
    const INSTRUCTION: &'static str = "INST - SubMul";
    const COST: u8 = 3;
}

/// `AddImm` computes `dst = lhs + rhs_i32` without a separate immediate store.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AddImm;

impl AddImm {
    #[inline]
    pub(crate) fn operation(
        (dst, lhs, rhs): (RegisterOperand, RegisterOperand, i32),
        context: &mut Context,
    ) -> JsResult<()> {
        let lhs_v = context.vm.get_register(lhs.into());
        if let Some(x) = lhs_v.as_i32() {
            let res = x
                .checked_add(rhs)
                .map_or_else(|| JsValue::new(f64::from(x) + f64::from(rhs)), JsValue::new);
            context.vm.set_register(dst.into(), res);
            return Ok(());
        }
        if let Some(x) = lhs_v.as_number_cheap() {
            context
                .vm
                .set_register(dst.into(), JsValue::new(x + f64::from(rhs)));
            return Ok(());
        }
        let lhs_v = lhs_v.clone();
        let res = lhs_v.add(&JsValue::new(rhs), context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for AddImm {
    const NAME: &'static str = "AddImm";
    const INSTRUCTION: &'static str = "INST - AddImm";
    const COST: u8 = 2;
}

/// `BitAndImm` computes `dst = lhs & rhs_i32` without a separate immediate store.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BitAndImm;

impl BitAndImm {
    #[inline]
    pub(crate) fn operation(
        (dst, lhs, rhs): (RegisterOperand, RegisterOperand, i32),
        context: &mut Context,
    ) -> JsResult<()> {
        let lhs_v = context.vm.get_register(lhs.into());
        if let Some(x) = lhs_v.as_int32_fast() {
            context.vm.set_register(dst.into(), JsValue::new(x & rhs));
            return Ok(());
        }
        let lhs_v = lhs_v.clone();
        let res = lhs_v.bitand(&JsValue::new(rhs), context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for BitAndImm {
    const NAME: &'static str = "BitAndImm";
    const INSTRUCTION: &'static str = "INST - BitAndImm";
    const COST: u8 = 2;
}

/// `ShiftRightImm` computes `dst = lhs >> rhs_u8` without a separate immediate store.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShiftRightImm;

impl ShiftRightImm {
    #[inline]
    pub(crate) fn operation(
        (dst, lhs, rhs): (RegisterOperand, RegisterOperand, u8),
        context: &mut Context,
    ) -> JsResult<()> {
        let lhs_v = context.vm.get_register(lhs.into());
        if let Some(x) = lhs_v.as_int32_fast() {
            context
                .vm
                .set_register(dst.into(), JsValue::new(x.wrapping_shr(u32::from(rhs))));
            return Ok(());
        }
        let lhs_v = lhs_v.clone();
        let res = lhs_v.shr(&JsValue::new(i32::from(rhs)), context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for ShiftRightImm {
    const NAME: &'static str = "ShiftRightImm";
    const INSTRUCTION: &'static str = "INST - ShiftRightImm";
    const COST: u8 = 2;
}

/// `ShiftLeftImm` computes `dst = lhs << rhs_u8` without a separate immediate store.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ShiftLeftImm;

impl ShiftLeftImm {
    #[inline]
    pub(crate) fn operation(
        (dst, lhs, rhs): (RegisterOperand, RegisterOperand, u8),
        context: &mut Context,
    ) -> JsResult<()> {
        let lhs_v = context.vm.get_register(lhs.into());
        if let Some(x) = lhs_v.as_int32_fast() {
            context
                .vm
                .set_register(dst.into(), JsValue::new(x.wrapping_shl(u32::from(rhs))));
            return Ok(());
        }
        let lhs_v = lhs_v.clone();
        let res = lhs_v.shl(&JsValue::new(i32::from(rhs)), context)?;
        context.vm.set_register(dst.into(), res);
        Ok(())
    }
}

impl Operation for ShiftLeftImm {
    const NAME: &'static str = "ShiftLeftImm";
    const INSTRUCTION: &'static str = "INST - ShiftLeftImm";
    const COST: u8 = 2;
}
