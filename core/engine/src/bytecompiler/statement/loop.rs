use boa_ast::{
    Expression, Statement, StatementListItem,
    declaration::Binding,
    expression::operator::{
        assign::{AssignOp, AssignTarget},
        binary::{ArithmeticOp, BinaryOp, RelationalOp},
        update::{UpdateOp, UpdateTarget},
    },
    operations::bound_names,
    scope::BindingLocatorError,
    statement::{
        DoWhileLoop, ForInLoop, ForLoop, ForOfLoop, WhileLoop,
        iteration::{ForLoopInitializer, IterableLoopInitializer},
    },
};
use boa_interner::Sym;

use crate::{
    bytecompiler::{
        Access, BindingAccessOpcode, BindingKind, ByteCompiler, HoistedOperand, Label, ToJsString,
    },
    vm::opcode::{BindingOpcode, RegisterOperand},
};

impl ByteCompiler<'_> {
    pub(crate) fn compile_for_loop(&mut self, for_loop: &ForLoop, labels: &[Sym], use_expr: bool) {
        self.has_loop = true;
        let using_kind = match for_loop.init() {
            Some(ForLoopInitializer::Lexical(decl)) => decl.declaration().using_kind(),
            _ => None,
        };

        if let Some(is_async) = using_kind {
            let Some(ForLoopInitializer::Lexical(decl)) = for_loop.init() else {
                unreachable!()
            };
            let mut outer_scope_local = None;
            let mut outer_scope = None;
            if decl.scope().all_bindings_local() {
                outer_scope_local = Some(self.lexical_scope.clone());
                self.lexical_scope = decl.scope().clone();
            } else {
                outer_scope = Some(self.lexical_scope.clone());
                let scope_index = self.push_scope(decl.scope());
                self.bytecode.emit_push_scope(scope_index.into());
            }

            self.compile_with_dispose_scope(use_expr, is_async, |compiler| {
                compiler.compile_lexical_decl(decl.declaration());
                compiler.compile_for_loop_body(for_loop, labels, use_expr, None);
            });

            if let Some(outer_scope_local) = outer_scope_local {
                self.lexical_scope = outer_scope_local;
            }
            self.pop_declarative_scope(outer_scope);
            return;
        }

        let mut let_binding_indices = None;
        let mut outer_scope_local = None;
        let mut outer_scope = None;

        if let Some(init) = for_loop.init() {
            match init {
                ForLoopInitializer::Expression(expr) => {
                    let value = self.register_allocator.alloc();
                    self.compile_expr(expr, &value);
                    self.register_allocator.dealloc(value);
                }
                ForLoopInitializer::Var(decl) => {
                    self.compile_var_decl(decl);
                }
                ForLoopInitializer::Lexical(decl) => {
                    let scope_index = if decl.scope().all_bindings_local() {
                        outer_scope_local = Some(self.lexical_scope.clone());
                        self.lexical_scope = decl.scope().clone();
                        None
                    } else {
                        outer_scope = Some(self.lexical_scope.clone());
                        let scope_index = self.push_scope(decl.scope());
                        self.bytecode.emit_push_scope(scope_index.into());
                        Some(scope_index)
                    };

                    let names = bound_names(decl.declaration());
                    if decl.declaration().is_immutable() {
                    } else {
                        let mut indices = Vec::with_capacity(names.len());
                        for name in &names {
                            let name = name.to_js_string(self.interner());
                            let binding = decl
                                .scope()
                                .get_binding_reference(&name)
                                .expect("binding must exist");
                            let index = self.insert_binding(binding);
                            indices.push(index);
                        }
                        let_binding_indices = Some((indices, scope_index));
                    }
                    self.compile_lexical_decl(decl.declaration());
                }
            }
        }

        self.compile_for_loop_body(for_loop, labels, use_expr, let_binding_indices);

        if let Some(outer_scope_local) = outer_scope_local {
            self.lexical_scope = outer_scope_local;
        }
        self.pop_declarative_scope(outer_scope);
    }

    fn compile_for_loop_body(
        &mut self,
        for_loop: &ForLoop,
        labels: &[Sym],
        use_expr: bool,
        let_binding_indices: Option<(Vec<BindingKind>, Option<u32>)>,
    ) {
        self.push_empty_loop_jump_control(use_expr);

        // Hoist loop-invariant constants from the condition (e.g. `10` in `i < 10`)
        // so the value is loaded into a register once, not on every iteration.
        let hoisted = self.try_hoist_loop_condition(for_loop.condition());

        // Fast path: invert simple local-counter loops (`for (...; i < limit; i++)`)
        // into a single entry guard plus a fused `Loop{Inc,Dec}JumpIf*` tail superinstruction.
        if !self.in_with
            && !matches!(let_binding_indices, Some((_, Some(_))))
            && self.try_compile_fused_for_loop_body(for_loop, labels, use_expr, hoisted.as_ref())
        {
            if let Some(hoisted) = hoisted {
                self.register_allocator.dealloc(hoisted.register);
            }
            return;
        }

        // Per-iteration binding copy: for `for (let i = ...)`, each iteration needs
        // a fresh binding per the spec (important for closures). When the scope requires
        // a runtime environment (scope_index is Some), we must pop/push the environment
        // and copy bindings. When all bindings are local (scope_index is None), the
        // GetName/PutLexicalValue pair is a no-op (Move to temp, Move back) and can be skipped.
        if let Some((let_binding_indices, Some(scope_index))) = &let_binding_indices {
            let mut values = Vec::with_capacity(let_binding_indices.len());
            for index in let_binding_indices {
                let value = self.register_allocator.alloc();
                self.emit_binding_access(BindingAccessOpcode::GetName, index, &value);
                values.push((index, value));
            }

            self.bytecode.emit_pop_environment();
            self.bytecode.emit_push_scope((*scope_index).into());

            for (index, value) in values {
                self.emit_binding_access(BindingAccessOpcode::PutLexicalValue, index, &value);
                self.register_allocator.dealloc(value);
            }
        }

        let initial_jump = self.jump();
        let start_address = self.next_opcode_location();

        self.current_jump_control_mut()
            .expect("jump_control must exist as it was just pushed")
            .set_labels(labels);
        self.current_jump_control_mut()
            .expect("jump_control must exist as it was just pushed")
            .set_start_address(start_address);

        if let Some((let_binding_indices, Some(scope_index))) = &let_binding_indices {
            let mut values = Vec::with_capacity(let_binding_indices.len());
            for index in let_binding_indices {
                let value = self.register_allocator.alloc();
                self.emit_binding_access(BindingAccessOpcode::GetName, index, &value);
                values.push((index, value));
            }

            self.bytecode.emit_pop_environment();
            self.bytecode.emit_push_scope((*scope_index).into());

            for (index, value) in values {
                self.emit_binding_access(BindingAccessOpcode::PutLexicalValue, index, &value);
                self.register_allocator.dealloc(value);
            }
        }

        self.bytecode.emit_increment_loop_iteration();

        if let Some(final_expr) = for_loop.final_expr() {
            self.compile_expr_for_side_effects(final_expr);
        }

        self.patch_jump(initial_jump);

        let exit = for_loop
            .condition()
            .map(|condition| self.compile_condition_and_branch(condition, hoisted.as_ref()));

        self.compile_stmt(for_loop.body(), use_expr, true);

        self.bytecode.emit_jump(start_address);

        if let Some(exit) = exit {
            self.patch_jump(exit);
        }
        self.pop_loop_control_info();

        if let Some(hoisted) = hoisted {
            self.register_allocator.dealloc(hoisted.register);
        }
    }

    /// Attempts to compile a `for` loop with a local mutable counter (`i++`/`++i`/`i--`/`--i`)
    /// and a relational comparison against a hoisted or local limit into a bottom-tested loop
    /// using a single fused `LoopIncJumpIf*` / `LoopDecJumpIf*` tail superinstruction.
    fn try_compile_fused_for_loop_body(
        &mut self,
        for_loop: &ForLoop,
        labels: &[Sym],
        use_expr: bool,
        hoisted: Option<&HoistedOperand>,
    ) -> bool {
        let Some(final_expr) = for_loop.final_expr() else {
            return false;
        };
        let Expression::Update(update) = final_expr.flatten() else {
            return false;
        };
        let UpdateTarget::Identifier(counter_ident) = update.target() else {
            return false;
        };
        let is_inc = matches!(
            update.op(),
            UpdateOp::IncrementPost | UpdateOp::IncrementPre
        );

        let Some(condition) = for_loop.condition() else {
            return false;
        };
        let Expression::Binary(binary) = condition.flatten() else {
            return false;
        };
        let BinaryOp::Relational(rel_op) = binary.op() else {
            return false;
        };
        match (is_inc, rel_op) {
            (true, RelationalOp::LessThan | RelationalOp::LessThanOrEqual)
            | (false, RelationalOp::GreaterThan | RelationalOp::GreaterThanOrEqual) => {}
            _ => return false,
        }

        let Expression::Identifier(lhs_ident) = binary.lhs().flatten() else {
            return false;
        };
        if lhs_ident.sym() != counter_ident.sym() {
            return false;
        }

        let counter_name = counter_ident.to_js_string(self.interner());
        let counter_binding = self
            .lexical_scope
            .get_identifier_reference(counter_name.clone());
        if !(counter_binding.is_lexical() || counter_binding.local())
            || self
                .lexical_scope
                .set_mutable_binding(counter_name)
                .is_err()
        {
            return false;
        }
        let BindingKind::Local(Some(counter_reg)) = self.get_binding(&counter_binding) else {
            return false;
        };
        let counter_op = counter_reg.into();

        let limit_ident_sym = if let Expression::Identifier(rhs_ident) = binary.rhs().flatten() {
            Some(rhs_ident.sym())
        } else {
            None
        };

        enum FusedLimit {
            Reg(RegisterOperand),
            Binding(u32),
        }

        let fused_limit = if let Some(h) = hoisted
            && h.is_rhs
        {
            FusedLimit::Reg(h.register.variable())
        } else if let Expression::Identifier(rhs_ident) = binary.rhs().flatten() {
            let rhs_name = rhs_ident.to_js_string(self.interner());
            let rhs_binding = self.lexical_scope.get_identifier_reference(rhs_name);
            match self.get_binding(&rhs_binding) {
                BindingKind::Local(Some(limit_reg)) => FusedLimit::Reg(limit_reg.into()),
                BindingKind::Stack(binding_index)
                    if !self.in_with
                        && is_inc
                        && matches!(
                            rel_op,
                            RelationalOp::LessThan | RelationalOp::LessThanOrEqual
                        ) =>
                {
                    FusedLimit::Binding(binding_index)
                }
                _ => return false,
            }
        } else {
            return false;
        };

        self.current_jump_control_mut()
            .expect("jump_control must exist as it was just pushed")
            .set_labels(labels);

        let exit_index = match fused_limit {
            FusedLimit::Reg(limit_op) => {
                let idx = self.next_opcode_location();
                match rel_op {
                    RelationalOp::LessThan => self.bytecode.emit_jump_if_not_less_than(
                        Self::DUMMY_ADDRESS,
                        counter_op,
                        limit_op,
                    ),
                    RelationalOp::LessThanOrEqual => {
                        self.bytecode.emit_jump_if_not_less_than_or_equal(
                            Self::DUMMY_ADDRESS,
                            counter_op,
                            limit_op,
                        )
                    }
                    RelationalOp::GreaterThan => self.bytecode.emit_jump_if_not_greater_than(
                        Self::DUMMY_ADDRESS,
                        counter_op,
                        limit_op,
                    ),
                    RelationalOp::GreaterThanOrEqual => {
                        self.bytecode.emit_jump_if_not_greater_than_or_equal(
                            Self::DUMMY_ADDRESS,
                            counter_op,
                            limit_op,
                        )
                    }
                    _ => unreachable!(),
                }
                idx
            }
            FusedLimit::Binding(binding_index) => {
                let tmp_limit = self.register_allocator.alloc();
                self.bytecode
                    .emit_get_name(tmp_limit.variable(), binding_index.into());
                let idx = self.next_opcode_location();
                match rel_op {
                    RelationalOp::LessThan => self.bytecode.emit_jump_if_not_less_than(
                        Self::DUMMY_ADDRESS,
                        counter_op,
                        tmp_limit.variable(),
                    ),
                    RelationalOp::LessThanOrEqual => {
                        self.bytecode.emit_jump_if_not_less_than_or_equal(
                            Self::DUMMY_ADDRESS,
                            counter_op,
                            tmp_limit.variable(),
                        )
                    }
                    _ => unreachable!(),
                }
                self.register_allocator.dealloc(tmp_limit);
                idx
            }
        };
        let exit = Label { index: exit_index };

        // Detect single-statement `acc += counter` or `acc = acc + counter` body inside
        // `for (...; counter < limit; counter++)` and fuse body + increment + branch into
        // a single `LoopAddAssignLocalIncLt` / `LoopAddAssignBindingIncLt` superinstruction.
        if let FusedLimit::Reg(limit_op) = fused_limit
            && !use_expr
            && !self.in_with
            && is_inc
            && rel_op == RelationalOp::LessThan
        {
            let single_expr = match for_loop.body() {
                Statement::Expression(expr) => Some(expr),
                Statement::Block(block) => {
                    let stmts = block.statement_list().statements();
                    if stmts.len() == 1
                        && let StatementListItem::Statement(stmt) = &stmts[0]
                        && let Statement::Expression(expr) = stmt.as_ref()
                    {
                        Some(expr)
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some(expr) = single_expr
                && let Expression::Assign(assign) = expr.flatten()
                && let AssignTarget::Identifier(acc_ident) = assign.lhs()
                && acc_ident.sym() != counter_ident.sym()
                && limit_ident_sym != Some(acc_ident.sym())
            {
                let matches_add_counter = match assign.op() {
                    AssignOp::Add => matches!(
                        assign.rhs().flatten(),
                        Expression::Identifier(rhs_id) if rhs_id.sym() == counter_ident.sym()
                    ),
                    AssignOp::Assign => matches!(
                        assign.rhs().flatten(),
                        Expression::Binary(bin)
                            if bin.op() == BinaryOp::Arithmetic(ArithmeticOp::Add)
                                && matches!(bin.lhs().flatten(), Expression::Identifier(l) if l.sym() == acc_ident.sym())
                                && matches!(bin.rhs().flatten(), Expression::Identifier(r) if r.sym() == counter_ident.sym())
                    ),
                    _ => false,
                };

                if matches_add_counter {
                    let acc_name = acc_ident.to_js_string(self.interner());
                    let acc_binding = self
                        .lexical_scope
                        .get_identifier_reference(acc_name.clone());
                    if (acc_binding.is_lexical() || acc_binding.local())
                        && let Ok(mutable_binding) =
                            self.lexical_scope.set_mutable_binding(acc_name)
                    {
                        let body_start = self.next_opcode_location();
                        match self.insert_binding(mutable_binding) {
                            BindingKind::Local(Some(acc_reg)) => {
                                self.bytecode.emit_loop_add_assign_local_inc_lt(
                                    body_start,
                                    acc_reg.into(),
                                    counter_op,
                                    limit_op,
                                );
                                self.patch_jump(exit);
                                self.pop_loop_control_info();
                                return true;
                            }
                            BindingKind::Stack(binding_index) => {
                                self.bytecode.emit_loop_add_assign_binding_inc_lt(
                                    body_start,
                                    binding_index.into(),
                                    counter_op,
                                    limit_op,
                                );
                                self.patch_jump(exit);
                                self.pop_loop_control_info();
                                return true;
                            }
                            BindingKind::Global(_) | BindingKind::Local(None) => {}
                        }
                    }
                }
            }
        }

        let body_start = self.next_opcode_location();
        self.compile_stmt(for_loop.body(), use_expr, true);

        let continue_target = self.next_opcode_location();
        self.current_jump_control_mut()
            .expect("jump_control must exist as it was just pushed")
            .set_start_address(continue_target);

        match fused_limit {
            FusedLimit::Reg(limit_op) => match rel_op {
                RelationalOp::LessThan => {
                    self.bytecode
                        .emit_loop_inc_jump_if_less_than(body_start, counter_op, limit_op);
                }
                RelationalOp::LessThanOrEqual => {
                    self.bytecode
                        .emit_loop_inc_jump_if_less_than_or_equal(body_start, counter_op, limit_op);
                }
                RelationalOp::GreaterThan => {
                    self.bytecode
                        .emit_loop_dec_jump_if_greater_than(body_start, counter_op, limit_op);
                }
                RelationalOp::GreaterThanOrEqual => {
                    self.bytecode.emit_loop_dec_jump_if_greater_than_or_equal(
                        body_start, counter_op, limit_op,
                    );
                }
                _ => unreachable!(),
            },
            FusedLimit::Binding(binding_index) => match rel_op {
                RelationalOp::LessThan => {
                    self.bytecode.emit_loop_inc_jump_if_lt_binding(
                        body_start,
                        counter_op,
                        binding_index.into(),
                    );
                }
                RelationalOp::LessThanOrEqual => {
                    self.bytecode.emit_loop_inc_jump_if_le_binding(
                        body_start,
                        counter_op,
                        binding_index.into(),
                    );
                }
                _ => unreachable!(),
            },
        }

        self.patch_jump(exit);
        self.pop_loop_control_info();
        true
    }

    pub(crate) fn compile_for_in_loop(
        &mut self,
        for_in_loop: &ForInLoop,
        labels: &[Sym],
        use_expr: bool,
    ) {
        self.has_loop = true;
        // Handle https://tc39.es/ecma262/#prod-annexB-ForInOfStatement
        if let IterableLoopInitializer::Var(var) = for_in_loop.initializer()
            && let Binding::Identifier(ident) = var.binding()
            && let Some(init) = var.init()
        {
            let ident = ident.to_js_string(self.interner());
            let value = self.register_allocator.alloc();
            self.compile_expr(init, &value);
            self.emit_binding(BindingOpcode::InitVar, ident, &value);
            self.register_allocator.dealloc(value);
        }
        let outer_scope = self.push_declarative_scope(for_in_loop.target_scope());
        let value = self.register_allocator.alloc();
        self.compile_expr(for_in_loop.target(), &value);
        self.pop_declarative_scope(outer_scope);

        let early_exit = self.jump_if_null_or_undefined(&value);

        self.bytecode.emit_create_for_in_iterator(value.variable());

        self.register_allocator.dealloc(value);

        let start_address = self.next_opcode_location();
        self.push_loop_control_info_for_of_in_loop(labels, start_address, use_expr);
        self.bytecode.emit_increment_loop_iteration();

        self.bytecode.emit_iterator_next();

        let done_reg = self.register_allocator.alloc();
        self.bytecode.emit_iterator_done(done_reg.variable());
        let exit = self.jump_if_true(&done_reg);
        self.register_allocator.dealloc(done_reg);

        let outer_scope = self.push_declarative_scope(for_in_loop.scope());

        // For let/const/var with a local identifier binding, emit iterator_value
        // directly into the binding's persistent register to avoid a Move.
        if let IterableLoopInitializer::Let(Binding::Identifier(ident))
        | IterableLoopInitializer::Const(Binding::Identifier(ident)) = for_in_loop.initializer()
            && let ident = ident.to_js_string(self.interner())
            && let binding = self.lexical_scope.get_identifier_reference(ident)
            && binding.local()
        {
            let reg = self.register_allocator.alloc_persistent();
            self.local_binding_registers.insert(binding, reg.index());
            self.bytecode.emit_iterator_value(reg.variable());
        } else if !self.in_with
            && let IterableLoopInitializer::Var(decl) = for_in_loop.initializer()
            && let Binding::Identifier(ident) = decl.binding()
            && let ident = ident.to_js_string(self.interner())
            && let binding = self.lexical_scope.get_identifier_reference(ident)
            && binding.local()
            && let Some(&reg_idx) = self.local_binding_registers.get(&binding)
        {
            self.bytecode.emit_iterator_value(reg_idx.into());
        } else {
            let value = self.register_allocator.alloc();
            self.bytecode.emit_iterator_value(value.variable());

            match for_in_loop.initializer() {
                IterableLoopInitializer::Identifier(ident) => {
                    let ident = ident.to_js_string(self.interner());
                    self.emit_binding(BindingOpcode::InitVar, ident, &value);
                }
                IterableLoopInitializer::Access(access) => {
                    self.access_set(Access::Property { access }, |_| &value);
                }
                IterableLoopInitializer::Var(declaration) => match declaration.binding() {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner());
                        self.emit_binding(BindingOpcode::InitVar, ident, &value);
                    }
                    Binding::Pattern(pattern) => {
                        self.compile_declaration_pattern(pattern, BindingOpcode::InitVar, &value);
                    }
                },
                IterableLoopInitializer::Let(declaration)
                | IterableLoopInitializer::Const(declaration)
                | IterableLoopInitializer::Using(declaration)
                | IterableLoopInitializer::AwaitUsing(declaration) => match declaration {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner());
                        self.emit_binding(BindingOpcode::InitLexical, ident, &value);
                    }
                    Binding::Pattern(pattern) => {
                        self.compile_declaration_pattern(
                            pattern,
                            BindingOpcode::InitLexical,
                            &value,
                        );
                    }
                },
                IterableLoopInitializer::Pattern(pattern) => {
                    self.compile_declaration_pattern(pattern, BindingOpcode::SetName, &value);
                }
            }

            self.register_allocator.dealloc(value);
        }

        self.compile_stmt(for_in_loop.body(), use_expr, true);
        self.pop_declarative_scope(outer_scope);

        self.bytecode.emit_jump(start_address);

        self.patch_jump(exit);
        self.pop_loop_control_info();

        self.iterator_close(false);
        self.patch_jump(early_exit);
    }

    pub(crate) fn compile_for_of_loop(
        &mut self,
        for_of_loop: &ForOfLoop,
        labels: &[Sym],
        use_expr: bool,
    ) {
        self.has_loop = true;
        let outer_scope = self.push_declarative_scope(for_of_loop.iterable_scope());
        let object = self.register_allocator.alloc();
        self.compile_expr(for_of_loop.iterable(), &object);
        self.pop_declarative_scope(outer_scope);

        if for_of_loop.r#await() {
            self.bytecode.emit_get_async_iterator(object.variable());
        } else {
            self.bytecode.emit_get_iterator(object.variable());
        }

        self.register_allocator.dealloc(object);

        let start_address = self.next_opcode_location();
        if for_of_loop.r#await() {
            self.push_loop_control_info_for_await_of_loop(labels, start_address, use_expr);
        } else {
            self.push_loop_control_info_for_of_in_loop(labels, start_address, use_expr);
        }
        self.bytecode.emit_increment_loop_iteration();

        self.bytecode.emit_iterator_next();
        if for_of_loop.r#await() {
            let value = self.register_allocator.alloc();
            self.bytecode.emit_iterator_result(value.variable());
            self.bytecode.emit_await(value.variable());
            let resume_kind = self.register_allocator.alloc();
            self.pop_into_register(&resume_kind);
            self.pop_into_register(&value);

            self.bytecode
                .emit_iterator_finish_async_next(resume_kind.variable(), value.variable());
            self.generator_next(&value, &resume_kind);
            self.register_allocator.dealloc(value);
            self.register_allocator.dealloc(resume_kind);
        }

        let done_reg = self.register_allocator.alloc();
        self.bytecode.emit_iterator_done(done_reg.variable());
        let exit = self.jump_if_true(&done_reg);
        self.register_allocator.dealloc(done_reg);

        let outer_scope = self.push_declarative_scope(for_of_loop.scope());

        // `for (using x of ...)` / `for (await using x of ...)` creates a per-iteration
        // dispose scope covering resource registration, binding initialization, and the body.
        let handler_index = if let IterableLoopInitializer::Using(declaration)
        | IterableLoopInitializer::AwaitUsing(declaration) =
            for_of_loop.initializer()
        {
            let is_async = matches!(
                for_of_loop.initializer(),
                IterableLoopInitializer::AwaitUsing(_)
            );
            let value = self.register_allocator.alloc();
            self.bytecode.emit_iterator_value(value.variable());
            let handler_index = self.push_handler();
            self.compile_with_dispose_scope(use_expr, is_async, |compiler| {
                if let Some(&scope) = compiler.dispose_scopes.last() {
                    if is_async {
                        compiler
                            .bytecode
                            .emit_add_async_disposable_resource(scope.into(), value.variable());
                    } else {
                        compiler
                            .bytecode
                            .emit_add_disposable_resource(scope.into(), value.variable());
                    }
                }
                match declaration {
                    Binding::Identifier(ident) => {
                        let ident = ident.to_js_string(compiler.interner());
                        let binding = compiler
                            .lexical_scope
                            .get_identifier_reference(ident.clone());
                        if binding.local() {
                            let reg = compiler.register_allocator.alloc_persistent();
                            compiler
                                .bytecode
                                .emit_move(reg.variable(), value.variable());
                            compiler
                                .local_binding_registers
                                .insert(binding, reg.index());
                        } else {
                            compiler.emit_binding(BindingOpcode::InitLexical, ident, &value);
                        }
                    }
                    Binding::Pattern(pattern) => {
                        compiler.compile_declaration_pattern(
                            pattern,
                            BindingOpcode::InitLexical,
                            &value,
                        );
                    }
                }
                compiler.register_allocator.dealloc(value);
                compiler.compile_stmt(for_of_loop.body(), use_expr, true);
            });
            handler_index
        } else {
            // For let/const with a local identifier binding, emit iterator_value
            // directly into the binding's persistent register to avoid a Move.
            let handler_index = if let IterableLoopInitializer::Let(Binding::Identifier(ident))
            | IterableLoopInitializer::Const(Binding::Identifier(ident)) =
                for_of_loop.initializer()
                && let ident = ident.to_js_string(self.interner())
                && let ident = self.lexical_scope.get_identifier_reference(ident)
                && ident.local()
            {
                let reg = self.register_allocator.alloc_persistent();
                self.local_binding_registers.insert(ident, reg.index());
                self.bytecode.emit_iterator_value(reg.variable());

                self.push_handler()
            } else {
                let value = self.register_allocator.alloc();
                self.bytecode.emit_iterator_value(value.variable());
                let handler_index = self.push_handler();
                match for_of_loop.initializer() {
                    IterableLoopInitializer::Identifier(ident) => {
                        let ident = ident.to_js_string(self.interner());
                        match self.lexical_scope.set_mutable_binding(ident.clone()) {
                            Ok(binding) => {
                                let index = self.insert_binding(binding);
                                self.emit_binding_access(
                                    BindingAccessOpcode::DefInitVar,
                                    &index,
                                    &value,
                                );
                            }
                            Err(BindingLocatorError::MutateImmutable) => {
                                let index = self.get_or_insert_string(ident);
                                self.bytecode.emit_throw_mutate_immutable(index.into());
                            }
                            Err(BindingLocatorError::Silent) => {}
                        }
                    }
                    IterableLoopInitializer::Access(access) => {
                        self.access_set(Access::Property { access }, |_| &value);
                    }
                    IterableLoopInitializer::Var(declaration) => {
                        // ignore initializers since those aren't allowed on for-of loops.
                        assert!(declaration.init().is_none());
                        match declaration.binding() {
                            Binding::Identifier(ident) => {
                                let ident = ident.to_js_string(self.interner());
                                self.emit_binding(BindingOpcode::InitVar, ident, &value);
                            }
                            Binding::Pattern(pattern) => {
                                self.compile_declaration_pattern(
                                    pattern,
                                    BindingOpcode::InitVar,
                                    &value,
                                );
                            }
                        }
                    }
                    IterableLoopInitializer::Let(declaration)
                    | IterableLoopInitializer::Const(declaration) => match declaration {
                        Binding::Identifier(ident) => {
                            let ident = ident.to_js_string(self.interner());
                            self.emit_binding(BindingOpcode::InitLexical, ident, &value);
                        }
                        Binding::Pattern(pattern) => {
                            self.compile_declaration_pattern(
                                pattern,
                                BindingOpcode::InitLexical,
                                &value,
                            );
                        }
                    },
                    IterableLoopInitializer::Pattern(pattern) => {
                        self.compile_declaration_pattern(pattern, BindingOpcode::SetName, &value);
                    }
                    IterableLoopInitializer::Using(_) | IterableLoopInitializer::AwaitUsing(_) => {
                        unreachable!()
                    }
                }

                self.register_allocator.dealloc(value);
                handler_index
            };

            self.compile_stmt(for_of_loop.body(), use_expr, true);
            handler_index
        };

        {
            let exit = self.jump();
            self.patch_handler(handler_index);

            let error = self.register_allocator.alloc();
            self.bytecode.emit_exception(error.variable());

            // NOTE: Capture throw of the iterator close and ignore it.
            let handler_index = self.push_handler();
            self.iterator_close(for_of_loop.r#await());
            self.patch_handler(handler_index);

            self.bytecode.emit_throw(error.variable());
            self.register_allocator.dealloc(error);
            self.patch_jump(exit);
        }

        self.pop_declarative_scope(outer_scope);
        self.bytecode.emit_jump(start_address);

        self.patch_jump(exit);
        self.pop_loop_control_info();

        self.iterator_close(for_of_loop.r#await());
    }

    pub(crate) fn compile_while_loop(
        &mut self,
        while_loop: &WhileLoop,
        labels: &[Sym],
        use_expr: bool,
    ) {
        self.has_loop = true;
        // Hoist loop-invariant constants from the condition.
        let hoisted = self.try_hoist_loop_condition(Some(while_loop.condition()));

        let start_address = self.next_opcode_location();
        self.bytecode.emit_increment_loop_iteration();
        self.push_loop_control_info(labels, start_address, use_expr);

        let always_true = hoisted.is_none()
            && matches!(
                while_loop.condition().flatten(),
                Expression::Literal(lit)
                    if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Bool(true))
            );
        let exit = if always_true {
            None
        } else {
            Some(self.compile_condition_and_branch(while_loop.condition(), hoisted.as_ref()))
        };

        self.compile_stmt(while_loop.body(), use_expr, true);

        self.bytecode.emit_jump(start_address);

        if let Some(exit) = exit {
            self.patch_jump(exit);
        }
        self.pop_loop_control_info();

        if let Some(hoisted) = hoisted {
            self.register_allocator.dealloc(hoisted.register);
        }
    }

    pub(crate) fn compile_do_while_loop(
        &mut self,
        do_while_loop: &DoWhileLoop,
        labels: &[Sym],
        use_expr: bool,
    ) {
        self.has_loop = true;
        // Hoist loop-invariant constants from the condition.
        let hoisted = self.try_hoist_loop_condition(Some(do_while_loop.cond()));

        let initial_label = self.jump();

        let start_address = self.next_opcode_location();

        self.push_loop_control_info(labels, start_address, use_expr);

        let condition_label_address = self.next_opcode_location();
        self.bytecode.emit_increment_loop_iteration();

        let exit = self.compile_condition_and_branch(do_while_loop.cond(), hoisted.as_ref());

        self.patch_jump(initial_label);

        self.compile_stmt(do_while_loop.body(), use_expr, true);

        self.bytecode.emit_jump(condition_label_address);
        self.patch_jump(exit);

        self.pop_loop_control_info();

        if let Some(hoisted) = hoisted {
            self.register_allocator.dealloc(hoisted.register);
        }
    }
}
