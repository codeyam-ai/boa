use crate::{
    JsString, SpannedSourceText,
    builtins::function::ThisMode,
    bytecompiler::ByteCompiler,
    js_string,
    vm::{
        CodeBlock, CodeBlockFlags,
        source_info::{SourceInfo, SourceMap, SourcePath},
    },
};
use boa_ast::{
    function::{FormalParameterList, FunctionBody},
    scope::{FunctionScopes, Scope},
};
use boa_gc::{Gc, GcRefCell};
use boa_interner::Interner;
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};
use thin_vec::ThinVec;

/// Shared optional [`Interner`] slot attached to lazily compiled functions from reusable
/// [`CompiledScript`](crate::script::CompiledScript)s so they compile validly in any `Context`.
pub(crate) type LazyInterner = Rc<RefCell<Option<Interner>>>;

/// Source payload for a lazily compiled function: either a parsed & scope-analyzed AST or a
/// pre-scanned body source span that is parsed and scope-analyzed on first invocation.
#[derive(Debug, Clone)]
pub(crate) enum LazyFunctionBody {
    Parsed {
        body: FunctionBody,
        scopes: FunctionScopes,
        contains_direct_eval: bool,
    },
    Prescanned {
        body_span: boa_ast::LinearSpan,
        outer_scope: Scope,
    },
}

/// Captured AST and scope metadata used to lazily compile a function on first invocation.
#[derive(Debug, Clone)]
pub(crate) struct LazyFunctionData {
    pub(crate) compiler: FunctionCompiler,
    pub(crate) parameters: FormalParameterList,
    pub(crate) body: LazyFunctionBody,
    pub(crate) variable_environment: Scope,
    pub(crate) lexical_environment: Scope,
    pub(crate) interner: Option<LazyInterner>,
}

/// `FunctionCompiler` is used to compile AST functions to bytecode.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct FunctionCompiler {
    name: JsString,
    generator: bool,
    r#async: bool,
    pub(crate) strict: bool,
    arrow: bool,
    method: bool,
    in_with: bool,
    force_function_scope: bool,
    name_scope: Option<Scope>,
    pub(crate) spanned_source_text: SpannedSourceText,
    source_path: SourcePath,
    lazy_interner: Option<LazyInterner>,
}

impl FunctionCompiler {
    /// Create a new `FunctionCompiler`.
    pub(crate) fn new(spanned_source_text: SpannedSourceText) -> Self {
        Self {
            name: js_string!(),
            generator: false,
            r#async: false,
            strict: false,
            arrow: false,
            method: false,
            in_with: false,
            force_function_scope: false,
            name_scope: None,
            spanned_source_text,
            source_path: SourcePath::None,
            lazy_interner: None,
        }
    }

    /// Attach a shared self-contained interner for reusable cross-context lazy compilation.
    pub(crate) fn lazy_interner(mut self, lazy_interner: Option<LazyInterner>) -> Self {
        self.lazy_interner = lazy_interner;
        self
    }

    /// Set the name of the function.
    pub(crate) fn name<N>(mut self, name: N) -> Self
    where
        N: Into<Option<JsString>>,
    {
        let name = name.into();
        if let Some(name) = name {
            self.name = name;
        }
        self
    }

    /// Indicate if the function is an arrow function.
    pub(crate) const fn arrow(mut self, arrow: bool) -> Self {
        self.arrow = arrow;
        self
    }
    /// Indicate if the function is a method function.
    pub(crate) const fn method(mut self, method: bool) -> Self {
        self.method = method;
        self
    }
    /// Indicate if the function is a generator function.
    pub(crate) const fn generator(mut self, generator: bool) -> Self {
        self.generator = generator;
        self
    }

    /// Indicate if the function is an async function.
    pub(crate) const fn r#async(mut self, r#async: bool) -> Self {
        self.r#async = r#async;
        self
    }

    /// Indicate if the function is in a strict context.
    pub(crate) const fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Provide the name scope of the function.
    pub(crate) fn name_scope(mut self, name_scope: Option<Scope>) -> Self {
        self.name_scope = name_scope;
        self
    }

    /// Indicate if the function is in a `with` statement.
    pub(crate) const fn in_with(mut self, in_with: bool) -> Self {
        self.in_with = in_with;
        self
    }

    /// Indicate if the function is in a `with` statement.
    pub(crate) const fn force_function_scope(mut self, force_function_scope: bool) -> Self {
        self.force_function_scope = force_function_scope;
        self
    }

    /// Set source map file path.
    pub(crate) fn source_path(mut self, source_path: SourcePath) -> Self {
        self.source_path = source_path;
        self
    }

    /// Creates a lightweight lazy [`CodeBlock`] stub carrying the function's metadata
    /// (`name`, `length`, `flags`, `this_mode`, `source_info`) and deferred AST/scopes so
    /// [`ByteCompiler`] only runs on the first call to this function.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile_lazy(
        mut self,
        parameters: &FormalParameterList,
        body: &FunctionBody,
        variable_environment: Scope,
        lexical_environment: Scope,
        scopes: &FunctionScopes,
        contains_direct_eval: bool,
    ) -> Gc<CodeBlock> {
        self.strict = self.strict || body.strict();

        let mut flags = CodeBlockFlags::IS_LAZY;
        flags.set(CodeBlockFlags::STRICT, self.strict);
        flags.set(CodeBlockFlags::IS_ASYNC, self.r#async);
        flags.set(CodeBlockFlags::IS_GENERATOR, self.generator);
        flags.set(
            CodeBlockFlags::HAS_PROTOTYPE_PROPERTY,
            !self.arrow && !self.method && !self.r#async && !self.generator,
        );
        if self
            .name_scope
            .as_ref()
            .is_some_and(|s| !s.all_bindings_local())
        {
            flags |= CodeBlockFlags::HAS_BINDING_IDENTIFIER;
        }
        if !body.is_lazy() {
            if contains_direct_eval || !scopes.function_scope().all_bindings_local() {
                flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
            } else if !self.arrow {
                flags.set(
                    CodeBlockFlags::HAS_FUNCTION_SCOPE,
                    self.force_function_scope || scopes.requires_function_scope(),
                );
            }
        }

        let this_mode = if self.arrow {
            ThisMode::Lexical
        } else if self.strict {
            ThisMode::Strict
        } else {
            ThisMode::Global
        };

        let length = parameters.length();
        let parameter_length = parameters.as_ref().len() as u32;
        let source_info = SourceInfo::new(
            SourceMap::new(Box::default(), self.source_path.clone()),
            self.name.clone(),
            self.spanned_source_text.clone(),
        );

        let interner = self.lazy_interner.clone();
        let lazy_body = if let Some(body_span) = body.lazy_span() {
            LazyFunctionBody::Prescanned {
                body_span,
                outer_scope: scopes.function_scope().clone(),
            }
        } else {
            LazyFunctionBody::Parsed {
                body: body.clone(),
                scopes: scopes.clone(),
                contains_direct_eval,
            }
        };
        let lazy_data = Box::new(LazyFunctionData {
            compiler: self,
            parameters: parameters.clone(),
            body: lazy_body,
            variable_environment,
            lexical_environment,
            interner,
        });

        let lazy_ext = match lazy_data.body {
            LazyFunctionBody::Prescanned { .. } => 256,
            LazyFunctionBody::Parsed { .. } => 512,
        };
        Gc::new(CodeBlock {
            flags: Cell::new(flags),
            length,
            parameter_length,
            register_count: 0,
            simple_param_count: 0,
            simple_param_regs: [0; 8],
            leaf_fast_path: crate::vm::LeafFastPath::None,
            branch_affine: None,
            filter_push: None,
            guard_pair_bind: None,
            collection_loop: None,
            int_expr: None,
            numeric_loops: None,
            int_loops: None,
            oo_ir: RefCell::new(None),
            prop_float: None,
            graph_walk: None,
            leaf_ctor: crate::vm::LeafCtorFastPath::default(),
            this_mode,
            mapped_arguments_binding_indices: ThinVec::new(),
            bytecode: crate::vm::opcode::Bytecode::default(),
            constants: ThinVec::default(),
            bindings: Box::default(),
            handlers: ThinVec::default(),
            ic: Box::default(),
            source_info,
            global_lexs: Box::default(),
            global_fns: Box::default(),
            global_vars: Box::default(),
            debug_id: CodeBlock::get_next_codeblock_id(),
            lazy: RefCell::new(Some(lazy_data)),
            compiled: GcRefCell::new(None),
            external_bytes: RefCell::new(boa_gc::ExternalBytes::new(lazy_ext)),
            #[cfg(feature = "trace")]
            traced: Cell::new(false),
        })
    }

    /// Compile a function statement list and it's parameters into bytecode.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compile(
        mut self,
        parameters: &FormalParameterList,
        body: &FunctionBody,
        variable_environment: Scope,
        lexical_environment: Scope,
        scopes: &FunctionScopes,
        contains_direct_eval: bool,
        interner: &mut Interner,
    ) -> Gc<CodeBlock> {
        self.strict = self.strict || body.strict();

        let length = parameters.length();

        let mut compiler = ByteCompiler::new(
            self.name,
            self.strict,
            false,
            variable_environment,
            lexical_environment,
            self.r#async,
            self.generator,
            interner,
            self.in_with,
            self.spanned_source_text,
            self.source_path,
        );

        compiler.lazy_interner = self.lazy_interner;
        compiler.length = length;
        compiler.code_block_flags.set(
            CodeBlockFlags::HAS_PROTOTYPE_PROPERTY,
            !self.arrow && !self.method && !self.r#async && !self.generator,
        );

        if self.arrow {
            compiler.this_mode = ThisMode::Lexical;
        }

        if let Some(ref scope) = self.name_scope
            && !scope.all_bindings_local()
        {
            compiler.code_block_flags |= CodeBlockFlags::HAS_BINDING_IDENTIFIER;
            let _ = compiler.push_scope(scope);
        }

        if contains_direct_eval || !scopes.function_scope().all_bindings_local() {
            compiler.code_block_flags |= CodeBlockFlags::HAS_FUNCTION_SCOPE;
        } else if !self.arrow {
            compiler.code_block_flags.set(
                CodeBlockFlags::HAS_FUNCTION_SCOPE,
                self.force_function_scope || scopes.requires_function_scope(),
            );
        }

        if compiler.code_block_flags.has_function_scope() {
            let _ = compiler.push_scope(scopes.function_scope());
        } else {
            compiler.variable_scope = scopes.function_scope().clone();
            compiler.lexical_scope = scopes.function_scope().clone();
        }

        if !self.arrow
            && !self.r#async
            && !self.generator
            && !self.in_with
            && !self.force_function_scope
            && !contains_direct_eval
            && !compiler.code_block_flags.has_function_scope()
            && parameters.as_ref().is_empty()
            && scopes.arguments_object_accessed()
            && let Some(alias) = analyze_virtual_arguments(body, compiler.interner())
        {
            compiler.virtual_arguments = true;
            compiler.virtual_arguments_alias = alias;
        }

        // Taken from:
        //  - 15.9.3 Runtime Semantics: EvaluateAsyncConciseBody: <https://tc39.es/ecma262/#sec-runtime-semantics-evaluateasyncconcisebody>
        //  - 15.8.4 Runtime Semantics: EvaluateAsyncFunctionBody: <https://tc39.es/ecma262/#sec-runtime-semantics-evaluateasyncfunctionbody>
        //
        // Note: In `EvaluateAsyncGeneratorBody` unlike the async non-generator functions we don't handle exceptions thrown by
        // `FunctionDeclarationInstantiation` (so they are propagated).
        //
        // See: 15.6.2 Runtime Semantics: EvaluateAsyncGeneratorBody: https://tc39.es/ecma262/#sec-runtime-semantics-evaluateasyncgeneratorbody
        if compiler.is_async() && !compiler.is_generator() {
            // 1. Let promiseCapability be ! NewPromiseCapability(%Promise%).
            compiler.bytecode.emit_create_promise_capability();

            // 2. Let declResult be Completion(FunctionDeclarationInstantiation(functionObject, argumentsList)).
            //
            // Note: We push an exception handler so we catch exceptions that are thrown by the
            // `FunctionDeclarationInstantiation` abstract function.
            //
            // Patched in `ByteCompiler::finish()`.
            compiler.async_handler = Some(compiler.push_handler());
        }

        compiler.function_declaration_instantiation(
            body,
            parameters,
            self.arrow,
            self.strict,
            self.generator,
            scopes,
        );

        // Taken from:
        // - 27.6.3.2 AsyncGeneratorStart ( generator, generatorBody ): <https://tc39.es/ecma262/#sec-asyncgeneratorstart>
        //
        // Note: We do handle exceptions thrown by generator body in `AsyncGeneratorStart`.
        if compiler.is_generator() {
            assert!(compiler.async_handler.is_none());

            if compiler.is_async() {
                // Patched in `ByteCompiler::finish()`.
                compiler.async_handler = Some(compiler.push_handler());
            }
        }

        if !self.r#async && !self.generator && !self.arrow && !self.in_with && !contains_direct_eval
        {
            if !compiler.code_block_flags.has_function_scope()
                && parameters.as_ref().len() == 4
                && body.statement_list().statements().len() == 3
                && (compiler
                    .code_block_flags
                    .contains(CodeBlockFlags::HAS_BINDING_IDENTIFIER)
                    || self.name_scope.is_some())
            {
                let self_name_sym = compiler
                    .function_name
                    .to_std_string()
                    .ok()
                    .and_then(|s| compiler.interner.get(&*s));
                compiler.graph_walk = crate::vm::graph_walk::detect_for_in_graph_walk(
                    self_name_sym,
                    parameters,
                    body.statement_list(),
                    &compiler.lexical_scope,
                    compiler.interner,
                )
                .map(|p| Box::new(crate::vm::graph_walk::GraphWalkMeta::Walk(*p)));
            } else if parameters.as_ref().len() == 2
                && body.statement_list().statements().len() == 2
                && (compiler
                    .code_block_flags
                    .contains(CodeBlockFlags::HAS_BINDING_IDENTIFIER)
                    || self.name_scope.is_some())
            {
                let self_name_sym = compiler
                    .function_name
                    .to_std_string()
                    .ok()
                    .and_then(|s| compiler.interner.get(&*s));
                compiler.graph_walk = crate::vm::graph_walk::detect_for_in_graph_clone(
                    self_name_sym,
                    parameters,
                    body.statement_list(),
                    &compiler.lexical_scope,
                    compiler.interner,
                )
                .map(|p| Box::new(crate::vm::graph_walk::GraphWalkMeta::Clone(*p)));
            } else if !compiler.code_block_flags.has_function_scope()
                && parameters.as_ref().len() == 1
                && (1..=2).contains(&body.statement_list().statements().len())
            {
                compiler.graph_walk = crate::vm::graph_walk::detect_id_mint_plan(
                    parameters,
                    body.statement_list(),
                    &compiler.lexical_scope,
                    compiler.interner,
                )
                .map(|p| Box::new(crate::vm::graph_walk::GraphWalkMeta::IdMint(*p)));
            }
        }

        {
            let mut compiler = compiler.position_guard(body);
            compiler.compile_statement_list(body.statement_list(), false, false);
        }

        compiler.params = parameters.clone();
        compiler.parameter_scope = scopes.parameter_scope();

        let code = compiler.finish();

        Gc::new(code)
    }
}

/// Conservatively determines whether a 0-parameter function body only accesses
/// `arguments` (and optionally one immutable top-level `var alias = arguments;`
/// binding) through read-only `.length` and `[expr]` property reads, with no
/// escaping, mutation, method-call `this` exposure, nested functions, `with`,
/// `eval`, or `try`.
///
/// Returns `Some(alias_sym_opt)` when virtualizing `arguments` is 100% spec-equivalent.
fn analyze_virtual_arguments(
    body: &FunctionBody,
    interner: &Interner,
) -> Option<Option<boa_interner::Sym>> {
    use boa_ast::{
        Declaration, Expression, Statement, StatementListItem,
        declaration::Binding,
        expression::{
            access::{PropertyAccess, PropertyAccessField},
            operator::{assign::AssignTarget, update::UpdateTarget},
        },
        statement::{Switch, iteration::ForLoopInitializer},
    };
    use boa_interner::Sym;

    struct Checker<'a> {
        interner: &'a Interner,
        alias: Option<Sym>,
        alias_seen_before_init: bool,
        alias_inited: bool,
        saw_arguments_use: bool,
    }

    impl Checker<'_> {
        fn is_target_sym(&self, sym: Sym) -> bool {
            sym == Sym::ARGUMENTS || self.alias == Some(sym)
        }

        fn is_virtual_access(&self, expr: &Expression) -> bool {
            if let Expression::PropertyAccess(PropertyAccess::Simple(pa)) = expr.flatten()
                && let Expression::Identifier(id) = pa.target().flatten()
                && self.is_target_sym(id.sym())
            {
                return true;
            }
            false
        }

        fn check_binding_not_target(&self, binding: &Binding) -> bool {
            match binding {
                Binding::Identifier(id) => !self.is_target_sym(id.sym()),
                Binding::Pattern(_) => false,
            }
        }

        fn check_expr(&mut self, expr: &Expression) -> bool {
            match expr {
                Expression::Literal(_) | Expression::This(_) | Expression::RegExpLiteral(_) => true,
                Expression::Parenthesized(p) => self.check_expr(p.expression()),
                Expression::Identifier(id) => {
                    // Bare `arguments` or `alias` outside `.length` / `[expr]` escapes it.
                    if id.sym() == Sym::ARGUMENTS || self.alias == Some(id.sym()) {
                        return false;
                    }
                    true
                }
                Expression::PropertyAccess(PropertyAccess::Simple(pa)) => {
                    if let Expression::Identifier(id) = pa.target().flatten()
                        && self.is_target_sym(id.sym())
                    {
                        if self.alias == Some(id.sym()) && !self.alias_inited {
                            self.alias_seen_before_init = true;
                            return false;
                        }
                        self.saw_arguments_use = true;
                        return match pa.field() {
                            PropertyAccessField::Const(field) => {
                                self.interner.resolve_expect(field.sym()).utf8() == Some("length")
                            }
                            PropertyAccessField::Expr(idx) => self.check_expr(idx),
                        };
                    }
                    self.check_expr(pa.target())
                        && match pa.field() {
                            PropertyAccessField::Const(_) => true,
                            PropertyAccessField::Expr(idx) => self.check_expr(idx),
                        }
                }
                Expression::Unary(u) => {
                    use boa_ast::expression::operator::unary::UnaryOp;
                    if u.op() == UnaryOp::Delete {
                        return false;
                    }
                    self.check_expr(u.target())
                }
                Expression::Update(u) => match u.target() {
                    UpdateTarget::Identifier(id) => !self.is_target_sym(id.sym()),
                    UpdateTarget::PropertyAccess(PropertyAccess::Simple(pa)) => {
                        if let Expression::Identifier(id) = pa.target().flatten()
                            && self.is_target_sym(id.sym())
                        {
                            return false;
                        }
                        self.check_expr(pa.target())
                            && match pa.field() {
                                PropertyAccessField::Const(_) => true,
                                PropertyAccessField::Expr(idx) => self.check_expr(idx),
                            }
                    }
                    UpdateTarget::PropertyAccess(_) => false,
                },
                Expression::Binary(b) => self.check_expr(b.lhs()) && self.check_expr(b.rhs()),
                Expression::Conditional(c) => {
                    self.check_expr(c.condition())
                        && self.check_expr(c.if_true())
                        && self.check_expr(c.if_false())
                }
                Expression::Assign(a) => {
                    let lhs_ok = match a.lhs() {
                        AssignTarget::Identifier(id) => !self.is_target_sym(id.sym()),
                        AssignTarget::Access(PropertyAccess::Simple(pa)) => {
                            if let Expression::Identifier(id) = pa.target().flatten()
                                && self.is_target_sym(id.sym())
                            {
                                return false;
                            }
                            self.check_expr(pa.target())
                                && match pa.field() {
                                    PropertyAccessField::Const(_) => true,
                                    PropertyAccessField::Expr(idx) => self.check_expr(idx),
                                }
                        }
                        _ => false,
                    };
                    lhs_ok && self.check_expr(a.rhs())
                }
                Expression::Call(c) => {
                    // Reject `arguments[i]()` / `alias[i]()` because the call would pass
                    // `arguments` as `this` to the callee.
                    if self.is_virtual_access(c.function()) {
                        return false;
                    }
                    self.check_expr(c.function()) && c.args().iter().all(|a| self.check_expr(a))
                }
                Expression::New(n) => {
                    self.check_expr(n.call().function())
                        && n.call().args().iter().all(|a| self.check_expr(a))
                }
                Expression::ArrayLiteral(a) => a
                    .as_ref()
                    .iter()
                    .all(|e| e.as_ref().is_none_or(|e| self.check_expr(e))),
                _ => false,
            }
        }

        fn check_stmt(&mut self, stmt: &Statement, top_level: bool) -> bool {
            match stmt {
                Statement::Empty => true,
                Statement::Var(var) => {
                    for v in var.0.as_ref() {
                        let Binding::Identifier(id) = v.binding() else {
                            return false;
                        };
                        if id.sym() == Sym::ARGUMENTS {
                            return false;
                        }
                        if top_level
                            && self.alias.is_none()
                            && !self.alias_inited
                            && let Some(init) = v.init()
                            && let Expression::Identifier(rhs) = init.flatten()
                            && rhs.sym() == Sym::ARGUMENTS
                        {
                            self.alias = Some(id.sym());
                            self.alias_inited = true;
                            continue;
                        }
                        if !self.check_binding_not_target(v.binding()) {
                            return false;
                        }
                        if let Some(init) = v.init()
                            && !self.check_expr(init)
                        {
                            return false;
                        }
                    }
                    true
                }
                Statement::Expression(e) => self.check_expr(e),
                Statement::Return(r) => r.target().is_none_or(|e| self.check_expr(e)),
                Statement::Throw(t) => self.check_expr(t.target()),
                Statement::Break(_) | Statement::Continue(_) => true,
                Statement::Block(b) => b
                    .statement_list()
                    .statements()
                    .iter()
                    .all(|item| self.check_item(item, false)),
                Statement::If(i) => {
                    self.check_expr(i.cond())
                        && self.check_stmt(i.body(), false)
                        && i.else_node().is_none_or(|e| self.check_stmt(e, false))
                }
                Statement::WhileLoop(w) => {
                    self.check_expr(w.condition()) && self.check_stmt(w.body(), false)
                }
                Statement::DoWhileLoop(w) => {
                    self.check_stmt(w.body(), false) && self.check_expr(w.cond())
                }
                Statement::ForLoop(f) => {
                    let init_ok = match f.init() {
                        None => true,
                        Some(ForLoopInitializer::Expression(e)) => self.check_expr(e),
                        Some(ForLoopInitializer::Var(v)) => v.0.as_ref().iter().all(|decl| {
                            self.check_binding_not_target(decl.binding())
                                && decl.init().is_none_or(|e| self.check_expr(e))
                        }),
                        Some(ForLoopInitializer::Lexical(lex)) => lex
                            .declaration()
                            .variable_list()
                            .as_ref()
                            .iter()
                            .all(|decl| {
                                self.check_binding_not_target(decl.binding())
                                    && decl.init().is_none_or(|e| self.check_expr(e))
                            }),
                    };
                    init_ok
                        && f.condition().is_none_or(|e| self.check_expr(e))
                        && f.final_expr().is_none_or(|e| self.check_expr(e))
                        && self.check_stmt(f.body(), false)
                }
                Statement::Switch(s) => self.check_switch(s),
                Statement::Labelled(l) => match l.item() {
                    boa_ast::statement::LabelledItem::Statement(s) => self.check_stmt(s, false),
                    boa_ast::statement::LabelledItem::FunctionDeclaration(_) => false,
                },
                _ => false,
            }
        }

        fn check_switch(&mut self, s: &Switch) -> bool {
            if !self.check_expr(s.val()) {
                return false;
            }
            for case in s.cases() {
                if let Some(cond) = case.condition()
                    && !self.check_expr(cond)
                {
                    return false;
                }
                if !case
                    .body()
                    .statements()
                    .iter()
                    .all(|item| self.check_item(item, false))
                {
                    return false;
                }
            }
            true
        }

        fn check_item(&mut self, item: &StatementListItem, top_level: bool) -> bool {
            match item {
                StatementListItem::Statement(stmt) => self.check_stmt(stmt, top_level),
                StatementListItem::Declaration(decl) => match decl.as_ref() {
                    Declaration::Lexical(lex) => lex.variable_list().as_ref().iter().all(|decl| {
                        self.check_binding_not_target(decl.binding())
                            && decl.init().is_none_or(|e| self.check_expr(e))
                    }),
                    _ => false,
                },
            }
        }
    }

    let mut checker = Checker {
        interner,
        alias: None,
        alias_seen_before_init: false,
        alias_inited: false,
        saw_arguments_use: false,
    };

    for item in body.statement_list().statements() {
        if !checker.check_item(item, true) {
            return None;
        }
    }

    if checker.alias_seen_before_init || !checker.saw_arguments_use {
        return None;
    }

    // If an alias was discovered after earlier statements, ensure those earlier statements
    // did not also reference `alias` before its initializer.
    if let Some(alias_sym) = checker.alias {
        let mut recheck = Checker {
            interner,
            alias: Some(alias_sym),
            alias_seen_before_init: false,
            alias_inited: false,
            saw_arguments_use: false,
        };
        for item in body.statement_list().statements() {
            if let StatementListItem::Statement(stmt) = item
                && let Statement::Var(var) = stmt.as_ref()
                && var.0.as_ref().iter().any(|v| {
                    matches!(v.binding(), Binding::Identifier(id) if id.sym() == alias_sym)
                        && v.init().is_some_and(|e| {
                            matches!(e.flatten(), Expression::Identifier(rhs) if rhs.sym() == Sym::ARGUMENTS)
                        })
                })
            {
                recheck.alias_inited = true;
                continue;
            }
            if !recheck.check_item(item, false) {
                return None;
            }
        }
    }

    Some(checker.alias)
}
