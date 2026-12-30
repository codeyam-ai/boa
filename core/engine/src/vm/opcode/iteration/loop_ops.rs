use crate::error::RuntimeLimitError;
use crate::{
    Context, JsResult, JsValue,
    vm::opcode::{
        Add, AddAssignBinding, Address, Dec, Inc, IndexOperand, Operation, RegisterOperand,
    },
};

/// `IncrementLoopIteration` implements the Opcode Operation for `Opcode::IncrementLoopIteration`.
///
/// Operation:
///  - Increment loop iteration count.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IncrementLoopIteration;

impl IncrementLoopIteration {
    #[inline(always)]
    pub(crate) fn operation((): (), context: &mut Context) -> JsResult<()> {
        let max = context.vm.runtime_limits.loop_iteration_limit();
        let frame = context.vm.frame_mut();
        let previous_iteration_count = frame.loop_iteration_count;

        if previous_iteration_count > max {
            return Err(RuntimeLimitError::LoopIteration.into());
        }

        frame.loop_iteration_count = previous_iteration_count.wrapping_add(1);
        Ok(())
    }
}

impl Operation for IncrementLoopIteration {
    const NAME: &'static str = "IncrementLoopIteration";
    const INSTRUCTION: &'static str = "INST - IncrementLoopIteration";
    const COST: u8 = 3;
}

macro_rules! impl_loop_inc_jump {
    ($name:ident, $doc:literal, $cmp_i32:tt, $fast_cmp:ident, $slow_cmp:ident) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy)]
        pub(crate) struct $name;

        impl $name {
            #[inline(always)]
            pub(crate) fn operation(
                (address, counter, limit): (Address, RegisterOperand, RegisterOperand),
                context: &mut Context,
            ) -> JsResult<()> {
                let max = context.vm.runtime_limits.loop_iteration_limit();
                let frame = context.vm.frame_mut();
                let prev = frame.loop_iteration_count;
                if prev > max {
                    return Err(RuntimeLimitError::LoopIteration.into());
                }
                frame.loop_iteration_count = prev.wrapping_add(1);

                let rp = frame.rp as usize;
                let c_idx = rp + usize::from(counter);
                let l_idx = rp + usize::from(limit);
                debug_assert!(c_idx < context.vm.stack.stack.len());
                debug_assert!(l_idx < context.vm.stack.stack.len());

                // SAFETY: register indices are validated by the bytecode compiler.
                let (c_i32, l_i32) = unsafe {
                    let stack = &context.vm.stack.stack;
                    (
                        stack.get_unchecked(c_idx).as_i32(),
                        stack.get_unchecked(l_idx).as_i32(),
                    )
                };
                if let (Some(c), Some(l)) = (c_i32, l_i32)
                    && c < i32::MAX
                {
                    let next = c + 1;
                    // SAFETY: `c_idx` is in-bounds for the current frame's register window.
                    unsafe {
                        *context.vm.stack.stack.get_unchecked_mut(c_idx) = JsValue::new(next);
                    }
                    if next $cmp_i32 l {
                        context.vm.frame_mut().pc = u32::from(address);
                    }
                    return Ok(());
                }

                Self::slow_path(address, counter, limit, context)
            }

            #[cold]
            #[inline(never)]
            fn slow_path(
                address: Address,
                counter: RegisterOperand,
                limit: RegisterOperand,
                context: &mut Context,
            ) -> JsResult<()> {
                Inc::operation((counter, counter), context)?;
                let lhs = context.vm.get_register(counter.into());
                let rhs = context.vm.get_register(limit.into());
                let cont = if let Some(r) = lhs.$fast_cmp(rhs) {
                    r
                } else {
                    let lhs = lhs.clone();
                    let rhs = rhs.clone();
                    lhs.$slow_cmp(&rhs, context)?
                };
                if cont {
                    context.vm.frame_mut().pc = u32::from(address);
                }
                Ok(())
            }
        }

        impl Operation for $name {
            const NAME: &'static str = stringify!($name);
            const INSTRUCTION: &'static str = concat!("INST - ", stringify!($name));
            const COST: u8 = 4;
        }
    };
}

macro_rules! impl_loop_dec_jump {
    ($name:ident, $doc:literal, $cmp_i32:tt, $fast_cmp:ident, $slow_cmp:ident) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy)]
        pub(crate) struct $name;

        impl $name {
            #[inline(always)]
            pub(crate) fn operation(
                (address, counter, limit): (Address, RegisterOperand, RegisterOperand),
                context: &mut Context,
            ) -> JsResult<()> {
                let max = context.vm.runtime_limits.loop_iteration_limit();
                let frame = context.vm.frame_mut();
                let prev = frame.loop_iteration_count;
                if prev > max {
                    return Err(RuntimeLimitError::LoopIteration.into());
                }
                frame.loop_iteration_count = prev.wrapping_add(1);

                let rp = frame.rp as usize;
                let c_idx = rp + usize::from(counter);
                let l_idx = rp + usize::from(limit);
                debug_assert!(c_idx < context.vm.stack.stack.len());
                debug_assert!(l_idx < context.vm.stack.stack.len());

                // SAFETY: register indices are validated by the bytecode compiler.
                let (c_i32, l_i32) = unsafe {
                    let stack = &context.vm.stack.stack;
                    (
                        stack.get_unchecked(c_idx).as_i32(),
                        stack.get_unchecked(l_idx).as_i32(),
                    )
                };
                if let (Some(c), Some(l)) = (c_i32, l_i32)
                    && c > i32::MIN
                {
                    let next = c - 1;
                    // SAFETY: `c_idx` is in-bounds for the current frame's register window.
                    unsafe {
                        *context.vm.stack.stack.get_unchecked_mut(c_idx) = JsValue::new(next);
                    }
                    if next $cmp_i32 l {
                        context.vm.frame_mut().pc = u32::from(address);
                    }
                    return Ok(());
                }

                Self::slow_path(address, counter, limit, context)
            }

            #[cold]
            #[inline(never)]
            fn slow_path(
                address: Address,
                counter: RegisterOperand,
                limit: RegisterOperand,
                context: &mut Context,
            ) -> JsResult<()> {
                Dec::operation((counter, counter), context)?;
                let lhs = context.vm.get_register(counter.into());
                let rhs = context.vm.get_register(limit.into());
                let cont = if let Some(r) = lhs.$fast_cmp(rhs) {
                    r
                } else {
                    let lhs = lhs.clone();
                    let rhs = rhs.clone();
                    lhs.$slow_cmp(&rhs, context)?
                };
                if cont {
                    context.vm.frame_mut().pc = u32::from(address);
                }
                Ok(())
            }
        }

        impl Operation for $name {
            const NAME: &'static str = stringify!($name);
            const INSTRUCTION: &'static str = concat!("INST - ", stringify!($name));
            const COST: u8 = 4;
        }
    };
}

impl_loop_inc_jump!(
    LoopIncJumpIfLessThan,
    "Fused `IncrementLoopIteration` + `++counter` + jump to `address` if `counter < limit`.",
    <,
    lt_fast,
    lt
);
impl_loop_inc_jump!(
    LoopIncJumpIfLessThanOrEqual,
    "Fused `IncrementLoopIteration` + `++counter` + jump to `address` if `counter <= limit`.",
    <=,
    le_fast,
    le
);
impl_loop_dec_jump!(
    LoopDecJumpIfGreaterThan,
    "Fused `IncrementLoopIteration` + `--counter` + jump to `address` if `counter > limit`.",
    >,
    gt_fast,
    gt
);
impl_loop_dec_jump!(
    LoopDecJumpIfGreaterThanOrEqual,
    "Fused `IncrementLoopIteration` + `--counter` + jump to `address` if `counter >= limit`.",
    >=,
    ge_fast,
    ge
);

macro_rules! impl_loop_inc_jump_binding {
    ($name:ident, $doc:literal, $cmp_op:tt, $fast_cmp:ident, $slow_cmp:ident) => {
        #[doc = $doc]
        #[derive(Debug, Clone, Copy)]
        pub(crate) struct $name;

        impl $name {
            #[inline(always)]
            pub(crate) fn operation(
                (address, counter, limit_binding): (Address, RegisterOperand, IndexOperand),
                context: &mut Context,
            ) -> JsResult<()> {
                let max = context.vm.runtime_limits.loop_iteration_limit();
                let frame = context.vm.frame_mut();
                let previous_iteration_count = frame.loop_iteration_count;
                if previous_iteration_count > max {
                    return Err(RuntimeLimitError::LoopIteration.into());
                }
                frame.loop_iteration_count = previous_iteration_count.wrapping_add(1);

                let c_val = context.vm.get_register(counter.into());
                let locator =
                    &context.vm.frame().code_block().bindings[usize::from(limit_binding)];
                if let Some(c) = c_val.as_i32()
                    && c < i32::MAX
                    && let Some(lim_val) = context.get_static_binding(locator)
                    && let Some(l) = lim_val.as_i32()
                {
                    let next = c + 1;
                    context.vm.set_register(counter.into(), JsValue::new(next));
                    if next $cmp_op l {
                        context.vm.frame_mut().pc = u32::from(address);
                    }
                    return Ok(());
                }

                Self::slow_path(address, counter, limit_binding, context)
            }

            #[cold]
            #[inline(never)]
            fn slow_path(
                address: Address,
                counter: RegisterOperand,
                limit_binding: IndexOperand,
                context: &mut Context,
            ) -> JsResult<()> {
                Inc::operation((counter, counter), context)?;
                let mut binding_locator =
                    context.vm.frame().code_block.bindings[usize::from(limit_binding)].clone();
                context.find_runtime_binding(&mut binding_locator)?;
                let lim_val = context.get_binding(&binding_locator)?.ok_or_else(|| {
                    let name = binding_locator.name().to_std_string_escaped();
                    crate::JsNativeError::reference().with_message(format!("{name} is not defined"))
                })?;
                let lhs = context.vm.get_register(counter.into());
                let cont = if let Some(r) = lhs.$fast_cmp(&lim_val) {
                    r
                } else {
                    let lhs = lhs.clone();
                    lhs.$slow_cmp(&lim_val, context)?
                };
                if cont {
                    context.vm.frame_mut().pc = u32::from(address);
                }
                Ok(())
            }
        }

        impl Operation for $name {
            const NAME: &'static str = stringify!($name);
            const INSTRUCTION: &'static str = concat!("INST - ", stringify!($name));
            const COST: u8 = 4;
        }
    };
}

impl_loop_inc_jump_binding!(
    LoopIncJumpIfLtBinding,
    "Fused `IncrementLoopIteration` + `++counter` + read `limit_binding` + jump to `address` if `counter < limit`.",
    <,
    lt_fast,
    lt
);
impl_loop_inc_jump_binding!(
    LoopIncJumpIfLeBinding,
    "Fused `IncrementLoopIteration` + `++counter` + read `limit_binding` + jump to `address` if `counter <= limit`.",
    <=,
    le_fast,
    le
);

/// Fused numeric accumulation loop superinstruction for
/// `for (let i = ...; i < limit; i++) { binding += i; }` (and `binding = binding + i`).
///
/// When `binding` is an initialized numeric static declarative binding and `counter`/`limit`
/// are `i32`, executes chunks of up to 1024 bit-exact IEEE-754 iterations per VM dispatch
/// (checking `loop_iteration_limit` before each chunk and returning to the VM loop between
/// chunks so interrupt hooks fire at normal cadence). Falls back to 1-step `AddAssignBinding`
/// + `LoopIncJumpIfLessThan` for non-numeric bindings (e.g. strings, BigInt) or slow paths.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopAddAssignBindingIncLt;

impl LoopAddAssignBindingIncLt {
    #[inline(always)]
    pub(crate) fn operation(
        (address, binding_index, counter, limit): (
            Address,
            IndexOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        const CHUNK_SIZE: u64 = 1024;

        let rp = context.vm.frame().rp as usize;
        let c_idx = rp + usize::from(counter);
        let l_idx = rp + usize::from(limit);
        debug_assert!(c_idx < context.vm.stack.stack.len());
        debug_assert!(l_idx < context.vm.stack.stack.len());

        // SAFETY: register indices are validated by the bytecode compiler.
        let (c_i32, l_i32) = unsafe {
            let stack = &context.vm.stack.stack;
            (
                stack.get_unchecked(c_idx).as_i32(),
                stack.get_unchecked(l_idx).as_i32(),
            )
        };

        if let (Some(c0), Some(l0)) = (c_i32, l_i32)
            && c0 < l0
        {
            let max = context.vm.runtime_limits.loop_iteration_limit();
            let prev = context.vm.frame().loop_iteration_count;
            let total_remaining = (i64::from(l0) - i64::from(c0)) as u64;
            let budget_remaining = if prev > max {
                0
            } else {
                (max - prev).saturating_add(1)
            };
            // Only enter the chunked numeric fast path if at least 1 iteration fits in the budget.
            let steps = total_remaining.min(CHUNK_SIZE).min(budget_remaining);
            if steps > 0 {
                let locator = &context.vm.frame().code_block().bindings[usize::from(binding_index)];
                let updated = context.update_static_binding_fast(locator, |lhs| {
                    let mut c = c0;
                    let end = (i64::from(c0) + steps as i64) as i32;
                    if let Some(mut acc_i32) = lhs.as_i32() {
                        while c < end {
                            if let Some(next_acc) = acc_i32.checked_add(c) {
                                acc_i32 = next_acc;
                                c += 1;
                            } else {
                                let mut acc_f64 = f64::from(acc_i32);
                                while c < end {
                                    acc_f64 += f64::from(c);
                                    c += 1;
                                }
                                return Some(JsValue::new(acc_f64));
                            }
                        }
                        return Some(JsValue::new(acc_i32));
                    }
                    if let Some(mut acc_f64) = lhs.as_number_cheap() {
                        while c < end {
                            acc_f64 += f64::from(c);
                            c += 1;
                        }
                        return Some(JsValue::new(acc_f64));
                    }
                    None
                });
                if updated {
                    let next_c = (i64::from(c0) + steps as i64) as i32;
                    // SAFETY: `c_idx` is in-bounds for the current frame's register window.
                    unsafe {
                        *context.vm.stack.stack.get_unchecked_mut(c_idx) = JsValue::new(next_c);
                    }
                    let frame = context.vm.frame_mut();
                    frame.loop_iteration_count = prev.wrapping_add(steps);
                    if next_c < l0 {
                        frame.pc = u32::from(address);
                    }
                    return Ok(());
                }
            }
        }

        // Non-numeric (e.g. string concatenation, BigInt), budget boundary, or slow path:
        // run one exact iteration.
        AddAssignBinding::operation((binding_index, counter), context)?;
        LoopIncJumpIfLessThan::operation((address, counter, limit), context)
    }
}

impl Operation for LoopAddAssignBindingIncLt {
    const NAME: &'static str = "LoopAddAssignBindingIncLt";
    const INSTRUCTION: &'static str = "INST - LoopAddAssignBindingIncLt";
    const COST: u8 = 4;
}

/// Fused numeric accumulation loop superinstruction for local register accumulators:
/// `for (let i = ...; i < limit; i++) { acc += i; }` (and `acc = acc + i`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoopAddAssignLocalIncLt;

impl LoopAddAssignLocalIncLt {
    #[inline(always)]
    pub(crate) fn operation(
        (address, acc, counter, limit): (
            Address,
            RegisterOperand,
            RegisterOperand,
            RegisterOperand,
        ),
        context: &mut Context,
    ) -> JsResult<()> {
        const CHUNK_SIZE: u64 = 1024;

        let rp = context.vm.frame().rp as usize;
        let a_idx = rp + usize::from(acc);
        let c_idx = rp + usize::from(counter);
        let l_idx = rp + usize::from(limit);
        debug_assert!(a_idx < context.vm.stack.stack.len());
        debug_assert!(c_idx < context.vm.stack.stack.len());
        debug_assert!(l_idx < context.vm.stack.stack.len());

        // SAFETY: register indices are validated by the bytecode compiler.
        let (a_i32, a_f64, c_i32, l_i32) = unsafe {
            let stack = &context.vm.stack.stack;
            let a_ref = stack.get_unchecked(a_idx);
            (
                a_ref.as_i32(),
                a_ref.as_number_cheap(),
                stack.get_unchecked(c_idx).as_i32(),
                stack.get_unchecked(l_idx).as_i32(),
            )
        };

        if let (Some(c0), Some(l0)) = (c_i32, l_i32)
            && c0 < l0
            && a_f64.is_some()
        {
            let max = context.vm.runtime_limits.loop_iteration_limit();
            let prev = context.vm.frame().loop_iteration_count;
            let total_remaining = (i64::from(l0) - i64::from(c0)) as u64;
            let budget_remaining = if prev > max {
                0
            } else {
                (max - prev).saturating_add(1)
            };
            let steps = total_remaining.min(CHUNK_SIZE).min(budget_remaining);
            if steps > 0 {
                let mut c = c0;
                let end = (i64::from(c0) + steps as i64) as i32;
                let new_acc = if let Some(mut acc_i32) = a_i32 {
                    let mut out = None;
                    while c < end {
                        if let Some(next_acc) = acc_i32.checked_add(c) {
                            acc_i32 = next_acc;
                            c += 1;
                        } else {
                            let mut acc_f64 = f64::from(acc_i32);
                            while c < end {
                                acc_f64 += f64::from(c);
                                c += 1;
                            }
                            out = Some(JsValue::new(acc_f64));
                            break;
                        }
                    }
                    out.unwrap_or_else(|| JsValue::new(acc_i32))
                } else {
                    let mut acc_f64 = a_f64.expect("checked Some");
                    while c < end {
                        acc_f64 += f64::from(c);
                        c += 1;
                    }
                    JsValue::new(acc_f64)
                };

                // SAFETY: `a_idx` and `c_idx` are in-bounds for the current frame's register window.
                unsafe {
                    *context.vm.stack.stack.get_unchecked_mut(a_idx) = new_acc;
                    *context.vm.stack.stack.get_unchecked_mut(c_idx) = JsValue::new(end);
                }
                let frame = context.vm.frame_mut();
                frame.loop_iteration_count = prev.wrapping_add(steps);
                if end < l0 {
                    frame.pc = u32::from(address);
                }
                return Ok(());
            }
        }

        Add::operation((acc, acc, counter), context)?;
        LoopIncJumpIfLessThan::operation((address, counter, limit), context)
    }
}

impl Operation for LoopAddAssignLocalIncLt {
    const NAME: &'static str = "LoopAddAssignLocalIncLt";
    const INSTRUCTION: &'static str = "INST - LoopAddAssignLocalIncLt";
    const COST: u8 = 4;
}
