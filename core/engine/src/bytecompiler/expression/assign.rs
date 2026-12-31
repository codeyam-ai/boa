use crate::{
    bytecompiler::{
        Access, BindingAccessOpcode, BindingKind, ByteCompiler, Label, Register, ToJsString,
    },
    vm::opcode::BindingOpcode,
};
use boa_ast::{
    Expression,
    expression::{
        access::{PropertyAccess, PropertyAccessField},
        operator::{
            Assign,
            assign::AssignOp,
            binary::{ArithmeticOp, BinaryOp},
        },
    },
    scope::BindingLocatorError,
};

impl ByteCompiler<'_> {
    /// Returns `true` if evaluating `expr` is guaranteed side-effect-free and cannot observe
    /// or mutate any variable binding (literals and already-initialized local registers).
    pub(crate) fn is_pure_local_or_literal(&self, expr: &Expression) -> bool {
        match expr.flatten() {
            Expression::Literal(_) => true,
            Expression::Unary(u)
                if u.op() == boa_ast::expression::operator::unary::UnaryOp::Minus
                    && matches!(
                        u.target().flatten(),
                        Expression::Literal(lit)
                            if matches!(
                                lit.kind(),
                                boa_ast::expression::literal::LiteralKind::Int(n) if *n > 0
                            )
                    ) =>
            {
                true
            }
            Expression::Identifier(ident) if !self.in_with => {
                let name = ident.to_js_string(self.interner());
                let binding = self.lexical_scope.get_identifier_reference(name);
                binding.local() && self.local_binding_registers.contains_key(&binding)
            }
            _ => false,
        }
    }

    /// Compiles an assignment expression whose result value is discarded (statement position),
    /// emitting fused `Add`/`Sub` on local registers or `AddAssignBinding`/`SubAssignBinding`
    /// on mutable lexical bindings when evaluation order is provably preserved.
    pub(crate) fn compile_assign_discard(&mut self, assign: &Assign) {
        if !self.in_with
            && let Ok(Access::Variable { name }) = Access::from_assign_target(assign.lhs())
        {
            let fused_op_and_rhs: Option<(bool, &Expression)> = match assign.op() {
                AssignOp::Add if self.is_pure_local_or_literal(assign.rhs()) => {
                    Some((true, assign.rhs()))
                }
                AssignOp::Sub if self.is_pure_local_or_literal(assign.rhs()) => {
                    Some((false, assign.rhs()))
                }
                AssignOp::Assign => {
                    if let Expression::Binary(binary) = assign.rhs().flatten()
                        && let Expression::Identifier(lhs_ident) = binary.lhs().flatten()
                        && lhs_ident.sym() == name.sym()
                        && self.is_pure_local_or_literal(binary.rhs())
                    {
                        match binary.op() {
                            BinaryOp::Arithmetic(ArithmeticOp::Add) => Some((true, binary.rhs())),
                            BinaryOp::Arithmetic(ArithmeticOp::Sub) => Some((false, binary.rhs())),
                            _ => None,
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some((is_add, rhs_expr)) = fused_op_and_rhs {
                let name_str = name.to_js_string(self.interner());
                let binding = self
                    .lexical_scope
                    .get_identifier_reference(name_str.clone());
                if (binding.is_lexical() || binding.local())
                    && let Ok(mutable_binding) = self.lexical_scope.set_mutable_binding(name_str)
                {
                    let mut compiler = self.position_guard(assign);
                    match compiler.insert_binding(mutable_binding) {
                        BindingKind::Local(Some(local_reg)) => {
                            let local_op = local_reg.into();
                            if is_add
                                && let Expression::Literal(lit) = rhs_expr.flatten()
                                && let boa_ast::expression::literal::LiteralKind::Int(v) =
                                    lit.kind()
                            {
                                compiler.bytecode.emit_add_imm(local_op, local_op, *v);
                                return;
                            }
                            compiler.compile_expr_operand(rhs_expr, |compiler, rhs_op| {
                                if is_add {
                                    compiler.bytecode.emit_add(local_op, local_op, rhs_op);
                                } else {
                                    compiler.bytecode.emit_sub(local_op, local_op, rhs_op);
                                }
                            });
                            return;
                        }
                        BindingKind::Stack(binding_index) => {
                            compiler.compile_expr_operand(rhs_expr, |compiler, rhs_op| {
                                if is_add {
                                    compiler
                                        .bytecode
                                        .emit_add_assign_binding(binding_index.into(), rhs_op);
                                } else {
                                    compiler
                                        .bytecode
                                        .emit_sub_assign_binding(binding_index.into(), rhs_op);
                                }
                            });
                            return;
                        }
                        BindingKind::Global(_) | BindingKind::Local(None) => {}
                    }
                }
            }

            // Direct-to-local assignment `local = rhs` in statement position: avoids
            // compiling `rhs` into a temporary register and then emitting a redundant Move/MoveTake.
            if assign.op() == AssignOp::Assign {
                let name_str = name.to_js_string(self.interner());
                let binding = self
                    .lexical_scope
                    .get_identifier_reference(name_str.clone());
                if (binding.is_lexical() || binding.local())
                    && let Ok(mutable_binding) = self.lexical_scope.set_mutable_binding(name_str)
                    && let BindingKind::Local(Some(local_reg)) =
                        self.insert_binding(mutable_binding)
                {
                    let rhs_flat = assign.rhs().flatten();
                    let safe_direct_dst = match rhs_flat {
                        Expression::Literal(_)
                        | Expression::Identifier(_)
                        | Expression::Call(_) => true,
                        Expression::Binary(b) => matches!(
                            b.op(),
                            BinaryOp::Arithmetic(_)
                                | BinaryOp::Bitwise(_)
                                | BinaryOp::Relational(_)
                        ),
                        Expression::PropertyAccess(PropertyAccess::Simple(_)) => true,
                        _ => false,
                    };
                    if safe_direct_dst {
                        let mut compiler = self.position_guard(assign);
                        if let Some((_, src_op)) = compiler.try_local_reg(rhs_flat) {
                            if u32::from(src_op) != local_reg {
                                compiler.bytecode.emit_move(local_reg.into(), src_op);
                            }
                            return;
                        }
                        let dst_reg = Register::persistent(local_reg);
                        compiler.compile_expr(rhs_flat, &dst_reg);
                        return;
                    }
                }
            }
        }

        // Fused compound property assignment `obj1.p1 +=/-= rhs` in statement position when all
        // object/factor operands are already-initialized local registers (exact spec order).
        if !self.in_with
            && matches!(assign.op(), AssignOp::Add | AssignOp::Sub)
            && let Ok(Access::Property {
                access: PropertyAccess::Simple(prop_access),
            }) = Access::from_assign_target(assign.lhs())
            && let PropertyAccessField::Const(dst_ident) = prop_access.field()
            && self.interner().resolve_expect(dst_ident.sym()).utf8() != Some("length")
            && let Some((_, o1_op)) = self.try_local_reg(prop_access.target())
        {
            use crate::vm::opcode::{PropArith, RegisterOperand};
            let is_add = assign.op() == AssignOp::Add;
            let zero = RegisterOperand::from(0u32);
            let rhs_flat = assign.rhs().flatten();
            // Pattern A: `obj1.p1 +=/-= (a * obj2.p2) * b`
            if let Expression::Binary(outer) = rhs_flat
                && outer.op() == BinaryOp::Arithmetic(ArithmeticOp::Mul)
                && let Expression::Binary(inner) = outer.lhs().flatten()
                && inner.op() == BinaryOp::Arithmetic(ArithmeticOp::Mul)
                && let Expression::PropertyAccess(PropertyAccess::Simple(p2)) =
                    inner.rhs().flatten()
                && let PropertyAccessField::Const(src_ident) = p2.field()
                && let Some((_, a_op)) = self.try_local_reg(inner.lhs())
                && let Some((_, o2_op)) = self.try_local_reg(p2.target())
                && let Some((_, b_op)) = self.try_local_reg(outer.rhs())
            {
                let mut compiler = self.position_guard(assign);
                let ic1 = compiler.push_ic_for_sym(dst_ident.sym());
                let ic2 = compiler.push_ic_for_sym(src_ident.sym());
                compiler.bytecode.emit_prop_arith(
                    if is_add {
                        PropArith::KIND_ADD_MUL2_PROP
                    } else {
                        PropArith::KIND_SUB_MUL2_PROP
                    },
                    zero,
                    o1_op,
                    ic1.into(),
                    o2_op,
                    ic2.into(),
                    a_op,
                    b_op,
                );
                return;
            }
            // Pattern B: `obj1.p1 +=/-= a * obj2.p2`
            if let Expression::Binary(mul) = rhs_flat
                && mul.op() == BinaryOp::Arithmetic(ArithmeticOp::Mul)
                && let Expression::PropertyAccess(PropertyAccess::Simple(p2)) = mul.rhs().flatten()
                && let PropertyAccessField::Const(src_ident) = p2.field()
                && let Some((_, a_op)) = self.try_local_reg(mul.lhs())
                && let Some((_, o2_op)) = self.try_local_reg(p2.target())
            {
                let mut compiler = self.position_guard(assign);
                let ic1 = compiler.push_ic_for_sym(dst_ident.sym());
                let ic2 = compiler.push_ic_for_sym(src_ident.sym());
                compiler.bytecode.emit_prop_arith(
                    if is_add {
                        PropArith::KIND_ADD_MUL1_PROP
                    } else {
                        PropArith::KIND_SUB_MUL1_PROP
                    },
                    zero,
                    o1_op,
                    ic1.into(),
                    o2_op,
                    ic2.into(),
                    a_op,
                    zero,
                );
                return;
            }
            // Pattern C: `obj1.p1 +=/-= a`
            if let Some((_, a_op)) = self.try_local_reg(rhs_flat) {
                let mut compiler = self.position_guard(assign);
                let ic1 = compiler.push_ic_for_sym(dst_ident.sym());
                compiler.bytecode.emit_prop_arith(
                    if is_add {
                        PropArith::KIND_ADD_PROP
                    } else {
                        PropArith::KIND_SUB_PROP
                    },
                    zero,
                    o1_op,
                    ic1.into(),
                    zero,
                    0u32.into(),
                    a_op,
                    zero,
                );
                return;
            }
        }

        // Direct property assignment `obj.prop = rhs` and `arr[idx] = rhs` in statement position:
        // avoids copying local object/index/value registers into temporaries (and Gc ref-count
        // churn on `obj`/`arr`) when evaluation order is provably preserved.
        if !self.in_with
            && assign.op() == AssignOp::Assign
            && let Ok(Access::Property {
                access: PropertyAccess::Simple(prop_access),
            }) = Access::from_assign_target(assign.lhs())
        {
            match prop_access.field() {
                PropertyAccessField::Const(name) => {
                    if matches!(prop_access.target().flatten(), Expression::This(_))
                        && self.this_mode != crate::builtins::function::ThisMode::Lexical
                        && !self
                            .code_block_flags
                            .contains(crate::vm::CodeBlockFlags::IS_DERIVED_CONSTRUCTOR)
                    {
                        let mut compiler = self.position_guard(assign);
                        let name_sym = name.sym();
                        compiler.compile_expr_operand(assign.rhs(), |compiler, val_op| {
                            let val_reg = Register::persistent(u32::from(val_op));
                            compiler.emit_set_this_property_by_name(&val_reg, name_sym);
                        });
                        return;
                    }
                    let local_target = self.try_local_reg(prop_access.target());
                    if let Some((sym_opt, obj_op)) = local_target
                        && sym_opt.is_none_or(|s| !Self::expr_mutates_sym(assign.rhs(), s))
                    {
                        let mut compiler = self.position_guard(assign);
                        let name_sym = name.sym();
                        compiler.compile_expr_operand(assign.rhs(), |compiler, val_op| {
                            compiler.emit_set_property_by_name_op(val_op, None, obj_op, name_sym);
                        });
                        return;
                    }
                }
                PropertyAccessField::Expr(key_expr) => {
                    let mut compiler = self.position_guard(assign);
                    let local_target = compiler.try_local_reg(prop_access.target());
                    let borrow_target = local_target.and_then(|(sym_opt, op)| {
                        sym_opt
                            .is_none_or(|s| {
                                !Self::expr_mutates_sym(key_expr, s)
                                    && !Self::expr_mutates_sym(assign.rhs(), s)
                            })
                            .then_some(op)
                    });
                    let obj_tmp = if borrow_target.is_none() {
                        let r = compiler.register_allocator.alloc();
                        compiler.compile_expr(prop_access.target(), &r);
                        Some(r)
                    } else {
                        None
                    };
                    let obj_op =
                        borrow_target.unwrap_or_else(|| obj_tmp.as_ref().unwrap().variable());

                    let local_key = compiler.try_local_reg(key_expr);
                    let borrow_key = local_key.and_then(|(sym_opt, op)| {
                        sym_opt
                            .is_none_or(|s| !Self::expr_mutates_sym(assign.rhs(), s))
                            .then_some(op)
                    });
                    let pre_update_key = if borrow_key.is_none() {
                        compiler
                            .try_pre_update_local(key_expr)
                            .and_then(|(s, op, is_inc)| {
                                (!Self::expr_mutates_sym(assign.rhs(), s)).then_some((op, is_inc))
                            })
                    } else {
                        None
                    };
                    let key_tmp = if let Some((op, is_inc)) = pre_update_key {
                        if is_inc {
                            compiler.bytecode.emit_inc(op, op);
                        } else {
                            compiler.bytecode.emit_dec(op, op);
                        }
                        None
                    } else if borrow_key.is_none() {
                        let r = compiler.register_allocator.alloc();
                        compiler.compile_expr(key_expr, &r);
                        Some(r)
                    } else {
                        None
                    };
                    let key_op = borrow_key
                        .or_else(|| pre_update_key.map(|(op, _)| op))
                        .unwrap_or_else(|| key_tmp.as_ref().unwrap().variable());

                    compiler.compile_expr_operand(assign.rhs(), |compiler, val_op| {
                        compiler
                            .bytecode
                            .emit_set_property_by_value(val_op, key_op, obj_op, obj_op);
                    });

                    if let Some(r) = key_tmp {
                        compiler.register_allocator.dealloc(r);
                    }
                    if let Some(r) = obj_tmp {
                        compiler.register_allocator.dealloc(r);
                    }
                    return;
                }
            }
        }

        let tmp = self.register_allocator.alloc();
        self.compile_assign(assign, &tmp);
        self.register_allocator.dealloc(tmp);
    }

    pub(crate) fn compile_assign(&mut self, assign: &Assign, dst: &Register) {
        let mut compiler = self.position_guard(assign);

        if assign.op() == AssignOp::Assign {
            match Access::from_assign_target(assign.lhs()) {
                Ok(Access::Property {
                    access: PropertyAccess::Simple(prop_access),
                }) if !compiler.in_with => match prop_access.field() {
                    PropertyAccessField::Const(name) => {
                        if matches!(prop_access.target().flatten(), Expression::This(_))
                            && compiler.this_mode != crate::builtins::function::ThisMode::Lexical
                            && !compiler
                                .code_block_flags
                                .contains(crate::vm::CodeBlockFlags::IS_DERIVED_CONSTRUCTOR)
                        {
                            compiler.compile_expr(assign.rhs(), dst);
                            compiler.emit_set_this_property_by_name(dst, name.sym());
                        } else {
                            let local_target = compiler.try_local_reg(prop_access.target());
                            let borrow_target = local_target.and_then(|(sym_opt, op)| {
                                sym_opt
                                    .is_none_or(|s| !Self::expr_mutates_sym(assign.rhs(), s))
                                    .then_some(op)
                            });
                            let obj_tmp = if borrow_target.is_none() {
                                let r = compiler.register_allocator.alloc();
                                compiler.compile_expr(prop_access.target(), &r);
                                Some(r)
                            } else {
                                None
                            };
                            let obj_op = borrow_target
                                .unwrap_or_else(|| obj_tmp.as_ref().unwrap().variable());
                            compiler.compile_expr(assign.rhs(), dst);
                            compiler.emit_set_property_by_name_op(
                                dst.variable(),
                                None,
                                obj_op,
                                name.sym(),
                            );
                            if let Some(r) = obj_tmp {
                                compiler.register_allocator.dealloc(r);
                            }
                        }
                    }
                    PropertyAccessField::Expr(key_expr) => {
                        let local_target = compiler.try_local_reg(prop_access.target());
                        let borrow_target = local_target.and_then(|(sym_opt, op)| {
                            sym_opt
                                .is_none_or(|s| {
                                    !Self::expr_mutates_sym(key_expr, s)
                                        && !Self::expr_mutates_sym(assign.rhs(), s)
                                })
                                .then_some(op)
                        });
                        let obj_tmp = if borrow_target.is_none() {
                            let r = compiler.register_allocator.alloc();
                            compiler.compile_expr(prop_access.target(), &r);
                            Some(r)
                        } else {
                            None
                        };
                        let obj_op =
                            borrow_target.unwrap_or_else(|| obj_tmp.as_ref().unwrap().variable());

                        let local_key = compiler.try_local_reg(key_expr);
                        let borrow_key = local_key.and_then(|(sym_opt, op)| {
                            sym_opt
                                .is_none_or(|s| !Self::expr_mutates_sym(assign.rhs(), s))
                                .then_some(op)
                        });
                        let key_tmp = if borrow_key.is_none() {
                            let r = compiler.register_allocator.alloc();
                            compiler.compile_expr(key_expr, &r);
                            Some(r)
                        } else {
                            None
                        };
                        let key_op =
                            borrow_key.unwrap_or_else(|| key_tmp.as_ref().unwrap().variable());

                        compiler.compile_expr(assign.rhs(), dst);
                        compiler.bytecode.emit_set_property_by_value(
                            dst.variable(),
                            key_op,
                            obj_op,
                            obj_op,
                        );

                        if let Some(r) = key_tmp {
                            compiler.register_allocator.dealloc(r);
                        }
                        if let Some(r) = obj_tmp {
                            compiler.register_allocator.dealloc(r);
                        }
                    }
                },
                Ok(access) => {
                    compiler.access_set(access, |compiler| {
                        compiler.compile_expr(assign.rhs(), dst);
                        dst
                    });
                }
                Err(pattern) => {
                    compiler.compile_expr(assign.rhs(), dst);
                    compiler.compile_declaration_pattern(pattern, BindingOpcode::SetName, dst);
                }
            }
        } else {
            let access = Access::from_assign_target(assign.lhs())
                .expect("patterns should throw early errors on complex assignment operators");

            let short_circuit = matches!(
                assign.op(),
                AssignOp::BoolAnd | AssignOp::BoolOr | AssignOp::Coalesce
            );

            let emit = |compiler: &mut Self,
                        dst: &Register,
                        expr: &Expression,
                        op: AssignOp|
             -> Option<Label> {
                if short_circuit {
                    let next = compiler.next_opcode_location();
                    match op {
                        AssignOp::BoolAnd => compiler
                            .bytecode
                            .emit_logical_and(Self::DUMMY_ADDRESS, dst.variable()),
                        AssignOp::BoolOr => compiler
                            .bytecode
                            .emit_logical_or(Self::DUMMY_ADDRESS, dst.variable()),
                        AssignOp::Coalesce => compiler
                            .bytecode
                            .emit_coalesce(Self::DUMMY_ADDRESS, dst.variable()),
                        _ => unreachable!(),
                    }
                    compiler.compile_expr(expr, dst);
                    Some(Label { index: next })
                } else {
                    if matches!(op, AssignOp::Add | AssignOp::Sub)
                        && let Expression::Binary(mul) = expr.flatten()
                        && mul.op() == BinaryOp::Arithmetic(ArithmeticOp::Mul)
                    {
                        let dst_op = dst.variable();
                        compiler.compile_operand_checked(mul.lhs(), &[mul.rhs()], |compiler, a| {
                            compiler.compile_expr_operand(mul.rhs(), |compiler, b| {
                                if op == AssignOp::Add {
                                    compiler.bytecode.emit_add_mul(dst_op, dst_op, a, b);
                                } else {
                                    compiler.bytecode.emit_sub_mul(dst_op, dst_op, a, b);
                                }
                            });
                        });
                        return None;
                    }
                    if op == AssignOp::Add
                        && let Expression::Literal(lit) = expr.flatten()
                        && let boa_ast::expression::literal::LiteralKind::Int(v) = lit.kind()
                    {
                        compiler
                            .bytecode
                            .emit_add_imm(dst.variable(), dst.variable(), *v);
                        return None;
                    }
                    compiler.compile_expr_operand(expr, |compiler, rhs_op| match op {
                        AssignOp::Add => {
                            compiler
                                .bytecode
                                .emit_add(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Sub => {
                            compiler
                                .bytecode
                                .emit_sub(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Mul => {
                            compiler
                                .bytecode
                                .emit_mul(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Div => {
                            compiler
                                .bytecode
                                .emit_div(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Mod => {
                            compiler
                                .bytecode
                                .emit_mod(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Exp => {
                            compiler
                                .bytecode
                                .emit_pow(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::And => {
                            compiler
                                .bytecode
                                .emit_bit_and(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Or => {
                            compiler
                                .bytecode
                                .emit_bit_or(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Xor => {
                            compiler
                                .bytecode
                                .emit_bit_xor(dst.variable(), dst.variable(), rhs_op)
                        }
                        AssignOp::Shl => compiler.bytecode.emit_shift_left(
                            dst.variable(),
                            dst.variable(),
                            rhs_op,
                        ),
                        AssignOp::Shr => compiler.bytecode.emit_shift_right(
                            dst.variable(),
                            dst.variable(),
                            rhs_op,
                        ),
                        AssignOp::Ushr => compiler.bytecode.emit_unsigned_shift_right(
                            dst.variable(),
                            dst.variable(),
                            rhs_op,
                        ),
                        _ => unreachable!(),
                    });
                    None
                }
            };

            let early_exit;

            match access {
                Access::Variable { name } => {
                    let name = name.to_js_string(compiler.interner());

                    let binding = compiler
                        .lexical_scope
                        .get_identifier_reference(name.clone());
                    let is_lexical = binding.is_lexical();
                    let index = compiler.get_binding(&binding);

                    if is_lexical {
                        compiler.emit_binding_access(BindingAccessOpcode::GetName, &index, dst);
                    } else {
                        compiler.emit_binding_access(
                            BindingAccessOpcode::GetNameAndLocator,
                            &index,
                            dst,
                        );
                    }

                    early_exit = emit(&mut compiler, dst, assign.rhs(), assign.op());

                    if is_lexical {
                        match compiler.lexical_scope.set_mutable_binding(name.clone()) {
                            Ok(binding) => {
                                let index = compiler.insert_binding(binding);
                                compiler.emit_binding_access(
                                    BindingAccessOpcode::SetName,
                                    &index,
                                    dst,
                                );
                            }
                            Err(BindingLocatorError::MutateImmutable) => {
                                let index = compiler.get_or_insert_string(name);
                                compiler.bytecode.emit_throw_mutate_immutable(index.into());
                            }
                            Err(BindingLocatorError::Silent) => {}
                        }
                    } else {
                        compiler.emit_binding_access(
                            BindingAccessOpcode::SetNameByLocator,
                            &index,
                            dst,
                        );
                    }
                }
                Access::Property { access } => match access {
                    PropertyAccess::Simple(access) => match access.field() {
                        PropertyAccessField::Const(name) => {
                            let local_target = compiler.try_local_reg(access.target());
                            let borrow_target = local_target.and_then(|(sym_opt, op)| {
                                sym_opt
                                    .is_none_or(|s| !Self::expr_mutates_sym(assign.rhs(), s))
                                    .then_some(op)
                            });
                            let obj_tmp = if borrow_target.is_none() {
                                let r = compiler.register_allocator.alloc();
                                compiler.compile_expr(access.target(), &r);
                                Some(r)
                            } else {
                                None
                            };
                            let obj_op = borrow_target
                                .unwrap_or_else(|| obj_tmp.as_ref().unwrap().variable());

                            compiler.emit_get_property_by_name_op(
                                dst.variable(),
                                None,
                                obj_op,
                                name.sym(),
                            );

                            early_exit = emit(&mut compiler, dst, assign.rhs(), assign.op());

                            compiler.emit_set_property_by_name_op(
                                dst.variable(),
                                None,
                                obj_op,
                                name.sym(),
                            );

                            if let Some(r) = obj_tmp {
                                compiler.register_allocator.dealloc(r);
                            }
                        }
                        PropertyAccessField::Expr(expr) => {
                            let local_target = compiler.try_local_reg(access.target());
                            let borrow_target = local_target.and_then(|(sym_opt, op)| {
                                sym_opt
                                    .is_none_or(|s| {
                                        !Self::expr_mutates_sym(expr, s)
                                            && !Self::expr_mutates_sym(assign.rhs(), s)
                                    })
                                    .then_some(op)
                            });
                            let obj_tmp = if borrow_target.is_none() {
                                let r = compiler.register_allocator.alloc();
                                compiler.compile_expr(access.target(), &r);
                                Some(r)
                            } else {
                                None
                            };
                            let obj_op = borrow_target
                                .unwrap_or_else(|| obj_tmp.as_ref().unwrap().variable());

                            let key = compiler.register_allocator.alloc();
                            compiler.compile_expr(expr, &key);

                            compiler.bytecode.emit_get_property_by_value_push(
                                dst.variable(),
                                key.variable(),
                                obj_op,
                                obj_op,
                            );

                            early_exit = emit(&mut compiler, dst, assign.rhs(), assign.op());

                            compiler.bytecode.emit_set_property_by_value(
                                dst.variable(),
                                key.variable(),
                                obj_op,
                                obj_op,
                            );

                            compiler.register_allocator.dealloc(key);
                            if let Some(r) = obj_tmp {
                                compiler.register_allocator.dealloc(r);
                            }
                        }
                    },
                    PropertyAccess::Private(access) => {
                        let index = compiler.get_or_insert_private_name(access.field());

                        let object = compiler.register_allocator.alloc();
                        compiler.compile_expr(access.target(), &object);

                        compiler.bytecode.emit_get_private_field(
                            dst.variable(),
                            object.variable(),
                            index.into(),
                        );

                        early_exit = emit(&mut compiler, dst, assign.rhs(), assign.op());

                        compiler.bytecode.emit_set_private_field(
                            dst.variable(),
                            object.variable(),
                            index.into(),
                        );

                        compiler.register_allocator.dealloc(object);
                    }
                    PropertyAccess::Super(access) => match access.field() {
                        PropertyAccessField::Const(name) => {
                            let object = compiler.register_allocator.alloc();
                            let receiver = compiler.register_allocator.alloc();
                            compiler.super_(&receiver, &object);

                            compiler.emit_get_property_by_name(
                                dst,
                                Some(&receiver),
                                &object,
                                name.sym(),
                            );

                            early_exit = emit(&mut compiler, dst, assign.rhs(), assign.op());

                            compiler.emit_set_property_by_name(
                                dst,
                                Some(&receiver),
                                &object,
                                name.sym(),
                            );

                            compiler.register_allocator.dealloc(receiver);
                            compiler.register_allocator.dealloc(object);
                        }
                        PropertyAccessField::Expr(expr) => {
                            let object = compiler.register_allocator.alloc();
                            let receiver = compiler.register_allocator.alloc();
                            compiler.super_(&receiver, &object);

                            let key = compiler.register_allocator.alloc();
                            compiler.compile_expr(expr, &key);

                            compiler.bytecode.emit_get_property_by_value_push(
                                dst.variable(),
                                key.variable(),
                                receiver.variable(),
                                object.variable(),
                            );

                            early_exit = emit(&mut compiler, dst, assign.rhs(), assign.op());

                            compiler.bytecode.emit_set_property_by_value(
                                dst.variable(),
                                key.variable(),
                                receiver.variable(),
                                object.variable(),
                            );

                            compiler.register_allocator.dealloc(key);
                            compiler.register_allocator.dealloc(receiver);
                            compiler.register_allocator.dealloc(object);
                        }
                    },
                },
                Access::This => unreachable!(),
            }

            if let Some(early_exit) = early_exit {
                let skip = compiler.jump();
                compiler.patch_jump(early_exit);
                compiler.patch_jump(skip);
            }
        }
    }
}
