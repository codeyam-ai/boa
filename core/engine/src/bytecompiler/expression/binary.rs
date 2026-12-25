use crate::{
    builtins::number::f64_to_int32,
    bytecompiler::{ByteCompiler, Label, Register},
    vm::opcode::RegisterOperand,
};
use boa_ast::{
    Expression,
    expression::{
        literal::LiteralKind as AstLiteralKind,
        operator::{
            Binary, BinaryInPrivate,
            binary::{ArithmeticOp, BinaryOp, BitwiseOp, LogicalOp, RelationalOp},
        },
    },
};

impl ByteCompiler<'_> {
    pub(crate) fn compile_binary(&mut self, binary: &Binary, dst: &Register) {
        match binary.op() {
            BinaryOp::Arithmetic(op) => {
                self.compile_expr_operand(binary.lhs(), |self_, lhs| {
                    self_.compile_binary_arithmetic(op, binary.rhs(), dst, lhs);
                });
            }
            BinaryOp::Bitwise(op) => {
                let literal_i32 = |expr: &Expression| -> Option<i32> {
                    if let Expression::Literal(lit) = expr.flatten() {
                        match lit.kind() {
                            AstLiteralKind::Int(v) => Some(*v),
                            AstLiteralKind::Num(v) => Some(f64_to_int32(*v)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                };
                let is_identity_rhs = |op: BitwiseOp, v: i32| -> bool {
                    match op {
                        BitwiseOp::And => v == -1,
                        BitwiseOp::Or | BitwiseOp::Xor => v == 0,
                        BitwiseOp::Shl | BitwiseOp::Shr => (v as u32 & 0x1F) == 0,
                        BitwiseOp::UShr => false,
                    }
                };
                let is_identity_lhs = |op: BitwiseOp, v: i32| -> bool {
                    match op {
                        BitwiseOp::And => v == -1,
                        BitwiseOp::Or | BitwiseOp::Xor => v == 0,
                        BitwiseOp::Shl | BitwiseOp::Shr | BitwiseOp::UShr => false,
                    }
                };

                if let Some(rhs_i32) = literal_i32(binary.rhs())
                    && is_identity_rhs(op, rhs_i32)
                {
                    self.compile_expr_operand(binary.lhs(), |self_, src| {
                        self_.bytecode.emit_to_int32(dst.variable(), src);
                    });
                    return;
                }
                if let Some(lhs_i32) = literal_i32(binary.lhs())
                    && is_identity_lhs(op, lhs_i32)
                {
                    self.compile_expr_operand(binary.rhs(), |self_, src| {
                        self_.bytecode.emit_to_int32(dst.variable(), src);
                    });
                    return;
                }

                if let Expression::Literal(lit) = binary.lhs().flatten()
                    && let AstLiteralKind::Num(v) = lit.kind()
                {
                    let tmp = self.register_allocator.alloc();
                    self.emit_store_integer(f64_to_int32(*v), &tmp);
                    self.compile_binary_bitwise(op, binary.rhs(), dst, tmp.variable());
                    self.register_allocator.dealloc(tmp);
                } else {
                    self.compile_expr_operand(binary.lhs(), |self_, lhs| {
                        self_.compile_binary_bitwise(op, binary.rhs(), dst, lhs);
                    });
                }
            }
            BinaryOp::Relational(op) => {
                self.compile_expr_operand(binary.lhs(), |self_, lhs| {
                    self_.compile_binary_relational(op, binary.rhs(), dst, lhs);
                });
            }
            BinaryOp::Logical(op) => {
                self.compile_expr(binary.lhs(), dst);
                let exit = self.next_opcode_location();
                match op {
                    LogicalOp::And => self
                        .bytecode
                        .emit_logical_and(Self::DUMMY_ADDRESS, dst.variable()),
                    LogicalOp::Or => self
                        .bytecode
                        .emit_logical_or(Self::DUMMY_ADDRESS, dst.variable()),
                    LogicalOp::Coalesce => self
                        .bytecode
                        .emit_coalesce(Self::DUMMY_ADDRESS, dst.variable()),
                }
                self.compile_expr(binary.rhs(), dst);
                self.patch_jump(Label { index: exit });
            }
            BinaryOp::Comma => {
                // Evaluate LHS for side effects, then RHS is the result.
                self.compile_expr_operand(binary.lhs(), |_, _| {});
                self.compile_expr(binary.rhs(), dst);
            }
        }
    }

    fn compile_binary_arithmetic(
        &mut self,
        op: ArithmeticOp,
        rhs_expr: &Expression,
        dst: &Register,
        lhs: RegisterOperand,
    ) {
        self.compile_expr_operand(rhs_expr, |self_, rhs| {
            let bytecode = &mut self_.bytecode;
            match op {
                ArithmeticOp::Add => bytecode.emit_add(dst.variable(), lhs, rhs),
                ArithmeticOp::Sub => bytecode.emit_sub(dst.variable(), lhs, rhs),
                ArithmeticOp::Div => bytecode.emit_div(dst.variable(), lhs, rhs),
                ArithmeticOp::Mul => bytecode.emit_mul(dst.variable(), lhs, rhs),
                ArithmeticOp::Exp => bytecode.emit_pow(dst.variable(), lhs, rhs),
                ArithmeticOp::Mod => bytecode.emit_mod(dst.variable(), lhs, rhs),
            }
        });
    }

    fn compile_binary_bitwise(
        &mut self,
        op: BitwiseOp,
        rhs_expr: &Expression,
        dst: &Register,
        lhs: RegisterOperand,
    ) {
        let emit_op = |bytecode: &mut crate::vm::opcode::BytecodeEmitter,
                       dst: RegisterOperand,
                       lhs: RegisterOperand,
                       rhs: RegisterOperand| match op {
            BitwiseOp::And => bytecode.emit_bit_and(dst, lhs, rhs),
            BitwiseOp::Or => bytecode.emit_bit_or(dst, lhs, rhs),
            BitwiseOp::Xor => bytecode.emit_bit_xor(dst, lhs, rhs),
            BitwiseOp::Shl => bytecode.emit_shift_left(dst, lhs, rhs),
            BitwiseOp::Shr => bytecode.emit_shift_right(dst, lhs, rhs),
            BitwiseOp::UShr => bytecode.emit_unsigned_shift_right(dst, lhs, rhs),
        };

        if let Expression::Literal(lit) = rhs_expr.flatten()
            && let AstLiteralKind::Num(v) = lit.kind()
        {
            let folded = match op {
                BitwiseOp::Shl | BitwiseOp::Shr | BitwiseOp::UShr => {
                    (f64_to_int32(*v) as u32 & 0x1F) as i32
                }
                BitwiseOp::And | BitwiseOp::Or | BitwiseOp::Xor => f64_to_int32(*v),
            };
            let tmp = self.register_allocator.alloc();
            self.emit_store_integer(folded, &tmp);
            emit_op(&mut self.bytecode, dst.variable(), lhs, tmp.variable());
            self.register_allocator.dealloc(tmp);
            return;
        }

        self.compile_expr_operand(rhs_expr, |self_, rhs| {
            emit_op(&mut self_.bytecode, dst.variable(), lhs, rhs);
        });
    }

    fn compile_binary_relational(
        &mut self,
        op: RelationalOp,
        rhs_expr: &Expression,
        dst: &Register,
        lhs: RegisterOperand,
    ) {
        self.compile_expr_operand(rhs_expr, |self_, rhs| {
            let bytecode = &mut self_.bytecode;
            match op {
                RelationalOp::Equal => bytecode.emit_eq(dst.variable(), lhs, rhs),
                RelationalOp::NotEqual => {
                    bytecode.emit_not_eq(dst.variable(), lhs, rhs);
                }
                RelationalOp::StrictEqual => {
                    bytecode.emit_strict_eq(dst.variable(), lhs, rhs);
                }
                RelationalOp::StrictNotEqual => {
                    bytecode.emit_strict_not_eq(dst.variable(), lhs, rhs);
                }
                RelationalOp::GreaterThan => {
                    bytecode.emit_greater_than(dst.variable(), lhs, rhs);
                }
                RelationalOp::GreaterThanOrEqual => {
                    bytecode.emit_greater_than_or_eq(dst.variable(), lhs, rhs);
                }
                RelationalOp::LessThan => {
                    bytecode.emit_less_than(dst.variable(), lhs, rhs);
                }
                RelationalOp::LessThanOrEqual => {
                    bytecode.emit_less_than_or_eq(dst.variable(), lhs, rhs);
                }
                RelationalOp::In => bytecode.emit_in(dst.variable(), lhs, rhs),
                RelationalOp::InstanceOf => {
                    bytecode.emit_instance_of(dst.variable(), lhs, rhs);
                }
            }
        });
    }

    pub(crate) fn compile_binary_in_private(&mut self, binary: &BinaryInPrivate, dst: &Register) {
        let index = self.get_or_insert_private_name(*binary.lhs());
        self.compile_expr(binary.rhs(), dst);
        self.bytecode
            .emit_in_private(dst.variable(), index.into(), dst.variable());
    }
}
