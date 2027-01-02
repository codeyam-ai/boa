//! Boa's bytecode compiler.
//!
//! The bytecompiler is responsible for lowering ECMAScript AST nodes into
//! executable bytecode for the virtual machine.
//!
//! It walks the parsed AST and emits instructions using the bytecode emitter,
//! producing code blocks that are later executed by the VM.
//!
//! This module provides the necessary functionality to compile JavaScript code into bytecode.
//! Conceptually, it is the bridge between the spec's runtime semantics and Boa's opcode-based VM.
//! When the ECMAScript algorithms use the `!` prefix for an abstract operation, Boa treats the
//! corresponding assumption as an internal compiler or bytecode invariant, and documents that
//! mapping near the assertion sites that rely on it.
//!
//! Relevant specification entry points include [script evaluation][script],
//! [module evaluation][module], and the expression and statement [runtime semantics][evaluation]
//! that eventually feed into those top-level algorithms.
//!
//! [script]: https://tc39.es/ecma262/#sec-runtime-semantics-scriptevaluation
//! [module]: https://tc39.es/ecma262/#sec-moduleevaluation
//! [evaluation]: https://tc39.es/ecma262/#sec-runtime-semantics-evaluation

mod class;
mod declaration;
mod declarations;
mod env;
mod expression;
mod function;
mod generator;
mod jump_control;
mod liveness;
mod module;
mod register;
mod statement;
mod utils;

use std::{
    borrow::{Borrow, BorrowMut},
    cell::Cell,
    ops::{Deref, DerefMut},
};

use crate::{
    JsBigInt, JsStr, JsString, SourceText, SpannedSourceText,
    builtins::function::{ThisMode, arguments::MappedArguments},
    js_string,
    vm::{
        CallFrame, CodeBlock, CodeBlockFlags, Constant, GeneratorResumeKind, GlobalFunctionBinding,
        Handler, InlineCache,
        opcode::{Address, BindingOpcode, BytecodeEmitter, RegisterOperand},
        source_info::{SourceInfo, SourceMap, SourceMapBuilder, SourcePath},
    },
};
use boa_ast::{
    Declaration, Expression, LinearSpan, Position, Spanned, Statement, StatementList,
    StatementListItem,
    declaration::{Binding, LexicalDeclaration, VarDeclaration},
    expression::{
        Call, Identifier, New, Optional, OptionalOperationKind,
        access::{PropertyAccess, PropertyAccessField},
        literal::ObjectMethodDefinition,
        operator::{
            Binary,
            assign::AssignTarget,
            binary::{BinaryOp, RelationalOp},
            update::UpdateTarget,
        },
    },
    function::{
        ArrowFunction, AsyncArrowFunction, AsyncFunctionDeclaration, AsyncFunctionExpression,
        AsyncGeneratorDeclaration, AsyncGeneratorExpression, ClassMethodDefinition,
        FormalParameterList, FunctionBody, FunctionDeclaration, FunctionExpression,
        GeneratorDeclaration, GeneratorExpression, PrivateName,
    },
    operations::returns_value,
    pattern::Pattern,
    property::MethodDefinitionKind,
    scope::{BindingLocator, BindingLocatorError, FunctionScopes, IdentifierReference, Scope},
};
use boa_gc::Gc;
use boa_interner::{Interner, Sym};
use boa_macros::js_str;
use boa_string::StaticJsStrings;
use rustc_hash::FxHashMap;
use thin_vec::ThinVec;

pub(crate) use declarations::{
    global_declaration_instantiation_context, prepare_eval_declaration_instantiation,
};
pub(crate) use function::{FunctionCompiler, LazyFunctionBody, LazyFunctionData, LazyInterner};
pub(crate) use jump_control::JumpControlInfo;
use jump_control::JumpControlInfoFlags;
pub(crate) use register::*;

/// Whether a statement list declares `using` bindings directly: `Some(true)` if any is an
/// `await using` (the list then disposes asynchronously), `Some(false)` for only sync
/// `using`, `None` for neither.
fn statement_list_using_kind(list: &StatementList) -> Option<bool> {
    let mut kind = None;
    for item in list.statements() {
        if let StatementListItem::Declaration(decl) = item
            && let Declaration::Lexical(lexical) = decl.as_ref()
        {
            match lexical {
                LexicalDeclaration::AwaitUsing(_) => return Some(true),
                LexicalDeclaration::Using(_) => kind = Some(false),
                _ => {}
            }
        }
    }
    kind
}

pub(crate) trait ToJsString {
    fn to_js_string(&self, interner: &Interner) -> JsString;
}

impl ToJsString for Sym {
    #[allow(clippy::cast_possible_truncation)]
    fn to_js_string(&self, interner: &Interner) -> JsString {
        let resolved = interner.resolve_expect(*self);
        if let Some(utf8) = resolved.utf8()
            && utf8.is_ascii()
        {
            let bytes = utf8.as_bytes();
            if bytes.len() == 1 {
                return StaticJsStrings::ascii_char(bytes[0]);
            }
            let js_str = JsStr::latin1(bytes);
            if let Some(s) = StaticJsStrings::get_string(&js_str) {
                return s;
            }
            return js_string!(js_str);
        }
        let utf16 = resolved.utf16();
        if interner.is_latin1(*self) {
            if utf16.len() <= 64 {
                let mut buf = [0u8; 64];
                for (dst, &src) in buf.iter_mut().zip(utf16.iter()) {
                    *dst = src as u8;
                }
                let js_str = JsStr::latin1(&buf[..utf16.len()]);
                if let Some(s) = StaticJsStrings::get_string(&js_str) {
                    return s;
                }
                js_string!(js_str)
            } else {
                let bytes: Vec<u8> = utf16.iter().map(|&c| c as u8).collect();
                js_string!(JsStr::latin1(&bytes))
            }
        } else {
            js_string!(utf16)
        }
    }
}

impl ToJsString for Identifier {
    fn to_js_string(&self, interner: &Interner) -> JsString {
        self.sym().to_js_string(interner)
    }
}

/// Describes how a node has been defined in the source code.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum NodeKind {
    Declaration,
    Expression,
}

/// Describes the type of a function.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum FunctionKind {
    Ordinary,
    Arrow,
    AsyncArrow,
    Async,
    Generator,
    AsyncGenerator,
}

impl FunctionKind {
    pub(crate) const fn is_arrow(self) -> bool {
        matches!(self, Self::Arrow | Self::AsyncArrow)
    }

    pub(crate) const fn is_async(self) -> bool {
        matches!(self, Self::Async | Self::AsyncGenerator | Self::AsyncArrow)
    }

    pub(crate) const fn is_generator(self) -> bool {
        matches!(self, Self::Generator | Self::AsyncGenerator)
    }
}

/// Describes the complete specification of a function node.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FunctionSpec<'a> {
    pub(crate) kind: FunctionKind,
    pub(crate) name: Option<Identifier>,
    parameters: &'a FormalParameterList,
    body: &'a FunctionBody,
    pub(crate) scopes: &'a FunctionScopes,
    pub(crate) name_scope: Option<&'a Scope>,
    linear_span: Option<LinearSpan>,
    pub(crate) contains_direct_eval: bool,
}

impl PartialEq for FunctionSpec<'_> {
    fn eq(&self, other: &Self) -> bool {
        // all fields except `linear_span`
        self.kind == other.kind
            && self.name == other.name
            && self.parameters == other.parameters
            && self.body == other.body
            && self.scopes == other.scopes
            && self.name_scope == other.name_scope
    }
}

impl<'a> From<&'a FunctionDeclaration> for FunctionSpec<'a> {
    fn from(function: &'a FunctionDeclaration) -> Self {
        FunctionSpec {
            kind: FunctionKind::Ordinary,
            name: Some(function.name()),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: None,
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a GeneratorDeclaration> for FunctionSpec<'a> {
    fn from(function: &'a GeneratorDeclaration) -> Self {
        FunctionSpec {
            kind: FunctionKind::Generator,
            name: Some(function.name()),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: None,
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a AsyncFunctionDeclaration> for FunctionSpec<'a> {
    fn from(function: &'a AsyncFunctionDeclaration) -> Self {
        FunctionSpec {
            kind: FunctionKind::Async,
            name: Some(function.name()),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: None,
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a AsyncGeneratorDeclaration> for FunctionSpec<'a> {
    fn from(function: &'a AsyncGeneratorDeclaration) -> Self {
        FunctionSpec {
            kind: FunctionKind::AsyncGenerator,
            name: Some(function.name()),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: None,
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a FunctionExpression> for FunctionSpec<'a> {
    fn from(function: &'a FunctionExpression) -> Self {
        FunctionSpec {
            kind: FunctionKind::Ordinary,
            name: function.name(),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: function.name_scope(),
            linear_span: function.linear_span(),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a ArrowFunction> for FunctionSpec<'a> {
    fn from(function: &'a ArrowFunction) -> Self {
        FunctionSpec {
            kind: FunctionKind::Arrow,
            name: function.name(),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: None,
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a AsyncArrowFunction> for FunctionSpec<'a> {
    fn from(function: &'a AsyncArrowFunction) -> Self {
        FunctionSpec {
            kind: FunctionKind::AsyncArrow,
            name: function.name(),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: None,
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a AsyncFunctionExpression> for FunctionSpec<'a> {
    fn from(function: &'a AsyncFunctionExpression) -> Self {
        FunctionSpec {
            kind: FunctionKind::Async,
            name: function.name(),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: function.name_scope(),
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a GeneratorExpression> for FunctionSpec<'a> {
    fn from(function: &'a GeneratorExpression) -> Self {
        FunctionSpec {
            kind: FunctionKind::Generator,
            name: function.name(),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: function.name_scope(),
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a AsyncGeneratorExpression> for FunctionSpec<'a> {
    fn from(function: &'a AsyncGeneratorExpression) -> Self {
        FunctionSpec {
            kind: FunctionKind::AsyncGenerator,
            name: function.name(),
            parameters: function.parameters(),
            body: function.body(),
            scopes: function.scopes(),
            name_scope: function.name_scope(),
            linear_span: Some(function.linear_span()),
            contains_direct_eval: function.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a ClassMethodDefinition> for FunctionSpec<'a> {
    fn from(method: &'a ClassMethodDefinition) -> Self {
        let kind = match method.kind() {
            MethodDefinitionKind::Generator => FunctionKind::Generator,
            MethodDefinitionKind::AsyncGenerator => FunctionKind::AsyncGenerator,
            MethodDefinitionKind::Async => FunctionKind::Async,
            _ => FunctionKind::Ordinary,
        };

        FunctionSpec {
            kind,
            name: None,
            parameters: method.parameters(),
            body: method.body(),
            scopes: method.scopes(),
            name_scope: None,
            linear_span: Some(method.linear_span()),
            contains_direct_eval: method.contains_direct_eval(),
        }
    }
}

impl<'a> From<&'a ObjectMethodDefinition> for FunctionSpec<'a> {
    fn from(method: &'a ObjectMethodDefinition) -> Self {
        let kind = match method.kind() {
            MethodDefinitionKind::Generator => FunctionKind::Generator,
            MethodDefinitionKind::AsyncGenerator => FunctionKind::AsyncGenerator,
            MethodDefinitionKind::Async => FunctionKind::Async,
            _ => FunctionKind::Ordinary,
        };

        FunctionSpec {
            kind,
            name: method.name().literal(),
            parameters: method.parameters(),
            body: method.body(),
            scopes: method.scopes(),
            name_scope: None,
            linear_span: Some(method.linear_span()),
            contains_direct_eval: method.contains_direct_eval(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum MethodKind {
    Get,
    Set,
    Ordinary,
}

/// Represents a callable expression, like `f()` or `new Cl()`
#[derive(Debug, Clone, Copy)]
enum Callable<'a> {
    Call(&'a Call),
    New(&'a New),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Literal {
    String(JsString),
    BigInt(JsBigInt),
}

#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Label {
    index: Address,
}

/// A loop-invariant operand that was hoisted out of a loop condition.
///
/// When a loop condition like `i < 10` has a literal operand, we can compile
/// the constant (`10`) into a register once before the loop, rather than
/// re-emitting a `PushInt8`/`PushInt32` on every iteration.
pub(crate) struct HoistedOperand {
    /// The register holding the pre-compiled constant value.
    pub(crate) register: Register,
    /// `true` if this operand is the RHS of the comparison (e.g. `10` in `i < 10`).
    pub(crate) is_rhs: bool,
}

#[derive(Debug, Clone, Copy)]
#[allow(variant_size_differences)]
enum Access<'a> {
    Variable { name: Identifier },
    Property { access: &'a PropertyAccess },
    This,
}

impl Access<'_> {
    const fn from_assign_target(target: &AssignTarget) -> Result<Access<'_>, &Pattern> {
        match target {
            AssignTarget::Identifier(ident) => Ok(Access::Variable { name: *ident }),
            AssignTarget::Access(access) => Ok(Access::Property { access }),
            AssignTarget::Pattern(pat) => Err(pat),
        }
    }

    const fn from_expression(expr: &Expression) -> Option<Access<'_>> {
        match expr {
            Expression::Identifier(name) => Some(Access::Variable { name: *name }),
            Expression::PropertyAccess(access) => Some(Access::Property { access }),
            Expression::This(_this) => Some(Access::This),
            Expression::Parenthesized(expr) => Self::from_expression(expr.expression()),
            _ => None,
        }
    }

    const fn from_update_target(target: &UpdateTarget) -> Access<'_> {
        match target {
            UpdateTarget::Identifier(name) => Access::Variable { name: *name },
            UpdateTarget::PropertyAccess(access) => Access::Property { access },
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum BindingAccessOpcode {
    PutLexicalValue,
    DefInitVar,
    SetName,
    SetNameByLocator,
    GetName,
    GetNameAndLocator,
    GetNameOrUndefined,
    DeleteName,
    GetLocator,
    DefVar,
    DefEvalVar,
}

/// Manages the source position scope, push on creation, pop on drop.
pub(crate) struct SourcePositionGuard<'a, 'b> {
    compiler: &'a mut ByteCompiler<'b>,
}
impl<'a, 'b> SourcePositionGuard<'a, 'b> {
    fn new(compiler: &'a mut ByteCompiler<'b>, position: Position) -> Self {
        compiler.push_source_position(position);
        Self { compiler }
    }
}
impl Drop for SourcePositionGuard<'_, '_> {
    fn drop(&mut self) {
        self.pop_source_position();
    }
}
impl<'a> Deref for SourcePositionGuard<'_, 'a> {
    type Target = ByteCompiler<'a>;
    fn deref(&self) -> &Self::Target {
        self.compiler
    }
}
impl DerefMut for SourcePositionGuard<'_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.compiler
    }
}
impl<'a> Borrow<ByteCompiler<'a>> for SourcePositionGuard<'_, 'a> {
    fn borrow(&self) -> &ByteCompiler<'a> {
        self.compiler
    }
}
impl<'a> BorrowMut<ByteCompiler<'a>> for SourcePositionGuard<'_, 'a> {
    fn borrow_mut(&mut self) -> &mut ByteCompiler<'a> {
        self.compiler
    }
}

/// The [`ByteCompiler`] is used to compile ECMAScript AST from [`boa_ast`] to bytecode.
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct ByteCompiler<'ctx> {
    /// Name of this function.
    pub(crate) function_name: JsString,

    /// The number of arguments expected.
    pub(crate) length: u32,

    pub(crate) register_allocator: RegisterAllocator,

    /// `[[ThisMode]]`
    pub(crate) this_mode: ThisMode,

    /// Parameters passed to this function.
    pub(crate) params: FormalParameterList,

    /// Scope of the function parameters.
    pub(crate) parameter_scope: Scope,

    /// Bytecode
    pub(crate) bytecode: BytecodeEmitter,

    pub(crate) source_map_builder: SourceMapBuilder,
    pub(crate) source_path: SourcePath,

    pub(crate) constants: ThinVec<Constant>,

    /// Locators for all bindings in the codeblock.
    pub(crate) bindings: Vec<BindingLocator>,

    pub(crate) local_binding_registers: FxHashMap<IdentifierReference, u32>,

    /// The current variable scope.
    pub(crate) variable_scope: Scope,

    /// The current lexical scope.
    pub(crate) lexical_scope: Scope,

    pub(crate) current_open_environments_count: u32,
    code_block_flags: CodeBlockFlags,
    handlers: ThinVec<Handler>,
    pub(crate) ic: Vec<InlineCache>,
    literals_map: FxHashMap<Literal, u32>,
    names_map: FxHashMap<Sym, u32>,
    bindings_map: FxHashMap<BindingLocator, u32>,

    /// Cache of non-local `const` binding values in persistent registers.
    /// Avoids repeated `GetName` environment lookups for immutable bindings.
    const_binding_cache: FxHashMap<BindingLocator, u32>,

    /// Registers holding the dispose scopes of the enclosing statement lists with
    /// `using` declarations, innermost last.
    dispose_scopes: Vec<u32>,

    jump_info: Vec<JumpControlInfo>,

    /// Used to handle exception throws that escape the async function types.
    ///
    /// Async functions and async generator functions, need to be closed and resolved.
    pub(crate) async_handler: Option<u32>,
    json_parse: bool,

    /// Whether the function is in a `with` statement.
    pub(crate) in_with: bool,

    /// Used to determine if a we emitted a `CreateUnmappedArgumentsObject` opcode
    pub(crate) emitted_mapped_arguments_object_opcode: bool,

    /// When true, this 0-parameter function reads `arguments.length` / `arguments[i]` directly
    /// from the call frame without allocating a `MappedArguments`/`UnmappedArguments` object.
    pub(crate) virtual_arguments: bool,
    /// Optional single immutable `var alias = arguments;` identifier sym folded into virtual arguments.
    pub(crate) virtual_arguments_alias: Option<Sym>,

    pub(crate) interner: &'ctx mut Interner,
    pub(crate) lazy_interner: Option<LazyInterner>,
    spanned_source_text: SpannedSourceText,

    pub(crate) global_lexs: Vec<u32>,
    pub(crate) global_fns: Vec<GlobalFunctionBinding>,
    pub(crate) global_vars: Vec<u32>,
    pub(crate) graph_walk: Option<Box<crate::vm::graph_walk::GraphWalkMeta>>,
    pub(crate) has_loop: bool,

    #[cfg(feature = "annex-b")]
    pub(crate) annex_b_function_names: Vec<Sym>,
}

pub(crate) enum BindingKind {
    Stack(u32),
    Local(Option<u32>),
    Global(u32),
}

/// Where the call result should go.
#[derive(Copy, Clone)]
enum CallResultDest<'a> {
    /// Pop result into the given register.
    Register(&'a Register),
    /// Discard the result (emit Pop).
    Discard,
    /// Leave the result on the stack.
    Stack,
}

impl<'ctx> ByteCompiler<'ctx> {
    /// Represents a placeholder address that will be patched later.
    const DUMMY_ADDRESS: Address = Address::new(u32::MAX);
    const DUMMY_LABEL: Label = Label {
        index: Address::new(u32::MAX),
    };

    /// Creates a new [`ByteCompiler`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::fn_params_excessive_bools)]
    pub(crate) fn new(
        name: JsString,
        strict: bool,
        json_parse: bool,
        variable_scope: Scope,
        lexical_scope: Scope,
        is_async: bool,
        is_generator: bool,
        interner: &'ctx mut Interner,
        in_with: bool,
        spanned_source_text: SpannedSourceText,
        source_path: SourcePath,
    ) -> ByteCompiler<'ctx> {
        let mut code_block_flags = CodeBlockFlags::empty();
        code_block_flags.set(CodeBlockFlags::STRICT, strict);
        code_block_flags.set(CodeBlockFlags::IS_ASYNC, is_async);
        code_block_flags.set(CodeBlockFlags::IS_GENERATOR, is_generator);
        code_block_flags |= CodeBlockFlags::HAS_PROTOTYPE_PROPERTY;

        let mut register_allocator = RegisterAllocator::default();
        let undefined_register = register_allocator.alloc_persistent();
        debug_assert_eq!(
            undefined_register.index(),
            CallFrame::undefined_register().index()
        );
        if is_async {
            let promise_register = register_allocator.alloc_persistent();
            let resolve_register = register_allocator.alloc_persistent();
            let reject_register = register_allocator.alloc_persistent();

            debug_assert_eq!(
                promise_register.index(),
                CallFrame::promise_capability_promise_register().index()
            );
            debug_assert_eq!(
                resolve_register.index(),
                CallFrame::promise_capability_resolve_register().index()
            );
            debug_assert_eq!(
                reject_register.index(),
                CallFrame::promise_capability_reject_register().index()
            );

            if is_generator {
                let async_function_object_register = register_allocator.alloc_persistent();
                debug_assert_eq!(
                    async_function_object_register.index(),
                    CallFrame::async_generator_object_register().index()
                );
            }
        }

        Self {
            function_name: name,
            length: 0,
            bytecode: BytecodeEmitter::new(),
            source_map_builder: SourceMapBuilder::default(),
            constants: ThinVec::default(),
            bindings: Vec::default(),
            local_binding_registers: FxHashMap::default(),
            this_mode: ThisMode::Global,
            params: FormalParameterList::default(),
            parameter_scope: Scope::default(),
            current_open_environments_count: 0,

            register_allocator,
            code_block_flags,
            handlers: ThinVec::default(),
            ic: Vec::default(),

            literals_map: FxHashMap::default(),
            names_map: FxHashMap::default(),
            bindings_map: FxHashMap::default(),
            const_binding_cache: FxHashMap::default(),
            dispose_scopes: Vec::new(),
            jump_info: Vec::new(),
            async_handler: None,
            json_parse,
            variable_scope,
            lexical_scope,
            interner,
            lazy_interner: None,
            spanned_source_text,
            source_path,

            #[cfg(feature = "annex-b")]
            annex_b_function_names: Vec::new(),
            in_with,
            emitted_mapped_arguments_object_opcode: false,
            virtual_arguments: false,
            virtual_arguments_alias: None,

            global_lexs: Vec::new(),
            global_fns: Vec::new(),
            global_vars: Vec::new(),
            graph_walk: None,
            has_loop: false,
        }
    }

    pub(crate) fn source_text(&self) -> SourceText {
        self.spanned_source_text.source_text()
    }

    pub(crate) const fn strict(&self) -> bool {
        self.code_block_flags.contains(CodeBlockFlags::STRICT)
    }

    pub(crate) const fn is_async(&self) -> bool {
        self.code_block_flags.contains(CodeBlockFlags::IS_ASYNC)
    }

    pub(crate) const fn is_generator(&self) -> bool {
        self.code_block_flags.contains(CodeBlockFlags::IS_GENERATOR)
    }

    pub(crate) const fn is_async_generator(&self) -> bool {
        self.is_async() && self.is_generator()
    }

    pub(crate) fn interner(&self) -> &Interner {
        self.interner
    }

    fn get_or_insert_literal(&mut self, literal: Literal) -> u32 {
        if let Some(index) = self.literals_map.get(&literal) {
            return *index;
        }

        let value = match literal.clone() {
            Literal::String(value) => Constant::String(value),
            Literal::BigInt(value) => Constant::BigInt(value),
        };

        let index = self.constants.len() as u32;
        self.constants.push(value);
        self.literals_map.insert(literal, index);
        index
    }

    fn get_or_insert_name(&mut self, name: Sym) -> u32 {
        if let Some(index) = self.names_map.get(&name) {
            return *index;
        }

        let index = self.constants.len() as u32;
        let string = name.to_js_string(self.interner());
        self.constants.push(Constant::String(string));
        self.names_map.insert(name, index);
        index
    }

    fn get_or_insert_string(&mut self, value: JsString) -> u32 {
        self.get_or_insert_literal(Literal::String(value))
    }

    #[inline]
    fn get_or_insert_private_name(&mut self, name: PrivateName) -> u32 {
        self.get_or_insert_name(name.description())
    }

    // TODO: Make this return `Option<BindingKind>` instead of making BindingKind::Local
    //       inner field optional.
    #[inline]
    pub(crate) fn get_binding(&mut self, binding: &IdentifierReference) -> BindingKind {
        if binding.is_global_object() {
            if let Some(index) = self.bindings_map.get(&binding.locator()) {
                return BindingKind::Global(*index);
            }

            let index = self.bindings.len() as u32;
            self.bindings.push(binding.locator().clone());
            self.bindings_map.insert(binding.locator(), index);
            return BindingKind::Global(index);
        }

        if binding.local() {
            return BindingKind::Local(self.local_binding_registers.get(binding).copied());
        }

        if let Some(index) = self.bindings_map.get(&binding.locator()) {
            return BindingKind::Stack(*index);
        }

        let index = self.bindings.len() as u32;
        self.bindings.push(binding.locator().clone());
        self.bindings_map.insert(binding.locator(), index);
        BindingKind::Stack(index)
    }

    #[inline]
    pub(crate) fn insert_binding(&mut self, binding: IdentifierReference) -> BindingKind {
        if binding.is_global_object() {
            if let Some(index) = self.bindings_map.get(&binding.locator()) {
                return BindingKind::Global(*index);
            }

            let index = self.bindings.len() as u32;
            self.bindings.push(binding.locator().clone());
            self.bindings_map.insert(binding.locator(), index);
            return BindingKind::Global(index);
        }

        if binding.local() {
            return BindingKind::Local(Some(
                *self
                    .local_binding_registers
                    .entry(binding)
                    .or_insert_with(|| self.register_allocator.alloc_persistent().index()),
            ));
        }

        if let Some(index) = self.bindings_map.get(&binding.locator()) {
            return BindingKind::Stack(*index);
        }

        let index = self.bindings.len() as u32;
        self.bindings.push(binding.locator().clone());
        self.bindings_map.insert(binding.locator(), index);
        BindingKind::Stack(index)
    }

    #[inline]
    #[must_use]
    pub(crate) fn push_function_to_constants(&mut self, function: Gc<CodeBlock>) -> u32 {
        let index = self.constants.len() as u32;
        self.constants.push(Constant::Function(function));
        index
    }

    fn emit_binding(&mut self, opcode: BindingOpcode, name: JsString, value: &Register) {
        match opcode {
            BindingOpcode::Var => {
                let binding = self.variable_scope.get_identifier_reference(name);
                if !binding.locator().is_global() {
                    let index = self.insert_binding(binding);
                    self.emit_binding_access(BindingAccessOpcode::DefVar, &index, value);
                }
            }
            BindingOpcode::InitVar => match self.lexical_scope.set_mutable_binding(name.clone()) {
                Ok(binding) => {
                    let index = self.insert_binding(binding);
                    self.emit_binding_access(BindingAccessOpcode::DefInitVar, &index, value);
                }
                Err(BindingLocatorError::MutateImmutable) => {
                    let index = self.get_or_insert_string(name);
                    self.bytecode.emit_throw_mutate_immutable(index.into());
                }
                Err(BindingLocatorError::Silent) => {}
            },
            BindingOpcode::InitLexical => {
                let binding = self.lexical_scope.get_identifier_reference(name);
                let index = self.insert_binding(binding);
                self.emit_binding_access(BindingAccessOpcode::PutLexicalValue, &index, value);
            }
            BindingOpcode::SetName => match self.lexical_scope.set_mutable_binding(name.clone()) {
                Ok(binding) => {
                    let index = self.insert_binding(binding);
                    self.emit_binding_access(BindingAccessOpcode::SetName, &index, value);
                }
                Err(BindingLocatorError::MutateImmutable) => {
                    let index = self.get_or_insert_string(name);
                    self.bytecode.emit_throw_mutate_immutable(index.into());
                }
                Err(BindingLocatorError::Silent) => {}
            },
        }
    }

    fn next_opcode_location(&mut self) -> Address {
        self.bytecode.next_opcode_location()
    }

    pub(crate) fn position_guard(
        &mut self,
        spanned: impl Spanned,
    ) -> SourcePositionGuard<'_, 'ctx> {
        SourcePositionGuard::new(self, spanned.span().start())
    }

    pub(crate) fn push_source_position<T>(&mut self, position: T)
    where
        T: Into<Option<Position>>,
    {
        let start_pc = self.next_opcode_location();
        self.source_map_builder
            .push_source_position(start_pc.as_u32(), position.into());
    }

    pub(crate) fn pop_source_position(&mut self) {
        let start_pc = self.next_opcode_location();
        self.source_map_builder
            .pop_source_position(start_pc.as_u32());
    }

    pub(crate) fn emit_get_function(&mut self, dst: &Register, index: u32) {
        self.bytecode
            .emit_get_function(dst.variable(), index.into());
    }

    fn pop_into_register(&mut self, dst: &Register) {
        self.bytecode.emit_pop_into_register(dst.variable());
    }

    pub(crate) fn push_from_register(&mut self, src: &Register) {
        self.bytecode.emit_push_from_register(src.variable());
    }

    pub(crate) fn emit_binding_access(
        &mut self,
        opcode: BindingAccessOpcode,
        binding: &BindingKind,
        value: &Register,
    ) {
        match binding {
            BindingKind::Global(index) => match opcode {
                BindingAccessOpcode::SetNameByLocator => {
                    self.bytecode.emit_set_name_by_locator(value.variable());
                }
                BindingAccessOpcode::GetName => {
                    let ic_index = self.ic.len() as u32;
                    let name = self.bindings[*index as usize].name().clone();
                    self.ic.push(InlineCache::new(name));
                    self.bytecode.emit_get_name_global(
                        value.variable(),
                        (*index).into(),
                        ic_index.into(),
                    );
                }
                BindingAccessOpcode::GetLocator => self.bytecode.emit_get_locator((*index).into()),
                BindingAccessOpcode::DefVar => self.bytecode.emit_def_var((*index).into()),
                BindingAccessOpcode::DefEvalVar => {
                    self.bytecode.emit_def_eval_var((*index).into());
                }
                BindingAccessOpcode::PutLexicalValue => self
                    .bytecode
                    .emit_put_lexical_value(value.variable(), (*index).into()),
                BindingAccessOpcode::DefInitVar => self
                    .bytecode
                    .emit_def_init_var(value.variable(), (*index).into()),
                BindingAccessOpcode::SetName => self
                    .bytecode
                    .emit_set_name(value.variable(), (*index).into()),
                BindingAccessOpcode::GetNameAndLocator => self
                    .bytecode
                    .emit_get_name_and_locator(value.variable(), (*index).into()),
                BindingAccessOpcode::GetNameOrUndefined => self
                    .bytecode
                    .emit_get_name_or_undefined(value.variable(), (*index).into()),
                BindingAccessOpcode::DeleteName => self
                    .bytecode
                    .emit_delete_name(value.variable(), (*index).into()),
            },
            BindingKind::Stack(index) => match opcode {
                BindingAccessOpcode::SetNameByLocator => {
                    self.bytecode.emit_set_name_by_locator(value.variable());
                }
                BindingAccessOpcode::GetLocator => self.bytecode.emit_get_locator((*index).into()),
                BindingAccessOpcode::DefVar => self.bytecode.emit_def_var((*index).into()),
                BindingAccessOpcode::DefEvalVar => {
                    self.bytecode.emit_def_eval_var((*index).into());
                }
                BindingAccessOpcode::PutLexicalValue => self
                    .bytecode
                    .emit_put_lexical_value(value.variable(), (*index).into()),
                BindingAccessOpcode::DefInitVar => self
                    .bytecode
                    .emit_def_init_var(value.variable(), (*index).into()),
                BindingAccessOpcode::SetName => self
                    .bytecode
                    .emit_set_name(value.variable(), (*index).into()),
                BindingAccessOpcode::GetName => self
                    .bytecode
                    .emit_get_name(value.variable(), (*index).into()),
                BindingAccessOpcode::GetNameAndLocator => self
                    .bytecode
                    .emit_get_name_and_locator(value.variable(), (*index).into()),
                BindingAccessOpcode::GetNameOrUndefined => self
                    .bytecode
                    .emit_get_name_or_undefined(value.variable(), (*index).into()),
                BindingAccessOpcode::DeleteName => self
                    .bytecode
                    .emit_delete_name(value.variable(), (*index).into()),
            },
            BindingKind::Local(None) => {
                let error_msg = self.get_or_insert_literal(Literal::String(js_string!(
                    "access of uninitialized binding"
                )));
                self.bytecode
                    .emit_throw_new_reference_error(error_msg.into());
            }
            BindingKind::Local(Some(index)) => match opcode {
                BindingAccessOpcode::GetName
                | BindingAccessOpcode::GetNameOrUndefined
                | BindingAccessOpcode::GetNameAndLocator => {
                    self.bytecode.emit_move(value.variable(), (*index).into());
                }
                BindingAccessOpcode::GetLocator
                | BindingAccessOpcode::DefVar
                | BindingAccessOpcode::DefEvalVar => {}
                BindingAccessOpcode::SetName
                | BindingAccessOpcode::DefInitVar
                | BindingAccessOpcode::PutLexicalValue
                | BindingAccessOpcode::SetNameByLocator => {
                    self.bytecode.emit_move((*index).into(), value.variable());
                }
                BindingAccessOpcode::DeleteName => self.bytecode.emit_store_false(value.variable()),
            },
        }
    }

    pub(crate) fn emit_get_property_by_name_op(
        &mut self,
        dst: RegisterOperand,
        receiver: Option<RegisterOperand>,
        value: RegisterOperand,
        ident: Sym,
    ) {
        let ic_index = self.ic.len() as u32;

        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));

        if let Some(receiver) = receiver {
            self.bytecode.emit_get_property_by_name_with_this(
                dst,
                receiver,
                value,
                ic_index.into(),
            );
        } else if name == &StaticJsStrings::LENGTH {
            self.bytecode
                .emit_get_length_property(dst, value, ic_index.into());
        } else {
            self.bytecode
                .emit_get_property_by_name(dst, value, ic_index.into());
        }
    }

    fn emit_get_property_by_name(
        &mut self,
        dst: &Register,
        receiver: Option<&Register>,
        value: &Register,
        ident: Sym,
    ) {
        self.emit_get_property_by_name_op(
            dst.variable(),
            receiver.map(Register::variable),
            value.variable(),
            ident,
        );
    }

    fn emit_push_method_by_name(&mut self, value: RegisterOperand, ident: Sym) {
        let ic_index = self.ic.len() as u32;
        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));
        self.bytecode
            .emit_push_method_by_name(value, ic_index.into());
    }

    fn emit_get_this_property_by_name(&mut self, dst: &Register, ident: Sym) {
        let ic_index = self.ic.len() as u32;
        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));
        self.bytecode
            .emit_get_this_property_by_name(dst.variable(), ic_index.into());
    }

    fn emit_set_this_property_by_name(&mut self, value: &Register, ident: Sym) {
        let ic_index = self.ic.len() as u32;
        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));
        self.bytecode
            .emit_set_this_property_by_name(value.variable(), ic_index.into());
    }

    fn emit_push_this_method_by_name(&mut self, ident: Sym) {
        let ic_index = self.ic.len() as u32;
        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));
        self.bytecode.emit_push_this_method_by_name(ic_index.into());
    }

    pub(crate) fn push_ic_for_sym(&mut self, ident: Sym) -> u32 {
        let ic_index = self.ic.len() as u32;
        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));
        ic_index
    }

    fn emit_get_this_property_2(&mut self, dst: &Register, prop1: Sym, prop2: Sym) {
        let ic1 = self.push_ic_for_sym(prop1);
        let ic2 = self.push_ic_for_sym(prop2);
        self.bytecode
            .emit_get_this_property2(dst.variable(), ic1.into(), ic2.into());
    }

    fn emit_call_method_0(&mut self, dst: RegisterOperand, object: RegisterOperand, ident: Sym) {
        let ic = self.push_ic_for_sym(ident);
        self.bytecode.emit_call_method0(dst, object, ic.into());
    }

    fn emit_call_method_1(
        &mut self,
        dst: RegisterOperand,
        object: RegisterOperand,
        ident: Sym,
        arg: RegisterOperand,
    ) {
        let ic_index = self.push_ic_for_sym(ident);
        self.bytecode
            .emit_call_method1(dst, object, ic_index.into(), arg);
    }

    fn emit_call_method_2(
        &mut self,
        dst: RegisterOperand,
        object: RegisterOperand,
        ident: Sym,
        arg0: RegisterOperand,
        arg1: RegisterOperand,
    ) {
        let ic = self.push_ic_for_sym(ident);
        self.bytecode
            .emit_call_method2(dst, object, ic.into(), arg0, arg1);
    }

    fn emit_call_this_method_0(&mut self, dst: RegisterOperand, ident: Sym) {
        let ic = self.push_ic_for_sym(ident);
        self.bytecode.emit_call_this_method0(dst, ic.into());
    }

    fn emit_call_this_method_1(&mut self, dst: RegisterOperand, ident: Sym, arg0: RegisterOperand) {
        let ic = self.push_ic_for_sym(ident);
        self.bytecode.emit_call_this_method1(dst, ic.into(), arg0);
    }

    fn emit_call_this_method_2(
        &mut self,
        dst: RegisterOperand,
        ident: Sym,
        arg0: RegisterOperand,
        arg1: RegisterOperand,
    ) {
        let ic = self.push_ic_for_sym(ident);
        self.bytecode
            .emit_call_this_method2(dst, ic.into(), arg0, arg1);
    }

    fn emit_call_this_prop_method_0(&mut self, dst: RegisterOperand, prop: Sym, method: Sym) {
        let prop_ic = self.push_ic_for_sym(prop);
        let method_ic = self.push_ic_for_sym(method);
        self.bytecode
            .emit_call_this_prop_method0(dst, prop_ic.into(), method_ic.into());
    }

    fn emit_call_this_prop_method_1(
        &mut self,
        dst: RegisterOperand,
        prop: Sym,
        method: Sym,
        arg0: RegisterOperand,
    ) {
        let prop_ic = self.push_ic_for_sym(prop);
        let method_ic = self.push_ic_for_sym(method);
        self.bytecode
            .emit_call_this_prop_method1(dst, prop_ic.into(), method_ic.into(), arg0);
    }

    pub(crate) fn emit_set_property_by_name_op(
        &mut self,
        value: RegisterOperand,
        receiver: Option<RegisterOperand>,
        object: RegisterOperand,
        ident: Sym,
    ) {
        let ic_index = self.ic.len() as u32;

        let name_index = self.get_or_insert_name(ident);
        let Constant::String(ref name) = self.constants[name_index as usize].clone() else {
            unreachable!("there should be a string at index")
        };
        self.ic.push(InlineCache::new(name.clone()));

        if let Some(receiver) = receiver {
            self.bytecode.emit_set_property_by_name_with_this(
                value,
                receiver,
                object,
                ic_index.into(),
            );
        } else {
            self.bytecode
                .emit_set_property_by_name(value, object, ic_index.into());
        }
    }

    fn emit_set_property_by_name(
        &mut self,
        value: &Register,
        receiver: Option<&Register>,
        object: &Register,
        ident: Sym,
    ) {
        self.emit_set_property_by_name_op(
            value.variable(),
            receiver.map(Register::variable),
            object.variable(),
            ident,
        );
    }

    fn emit_type_error(&mut self, message: &str) {
        let error_msg = self.get_or_insert_literal(Literal::String(js_string!(message)));
        self.bytecode.emit_throw_new_type_error(error_msg.into());
    }

    fn emit_store_integer(&mut self, value: i32, dst: &Register) {
        self.emit_store_integer_with_index(value, dst.variable());
    }

    fn emit_store_integer_with_index(&mut self, value: i32, dst: RegisterOperand) {
        match value {
            0 => self.bytecode.emit_store_zero(dst),
            1 => self.bytecode.emit_store_one(dst),
            x if i32::from(x as i8) == x => self.bytecode.emit_store_int8(dst, x as i8),
            x if i32::from(x as i16) == x => {
                self.bytecode.emit_store_int16(dst, x as i16);
            }
            x => self.bytecode.emit_store_int32(dst, x),
        }
    }

    fn emit_store_literal(&mut self, literal: Literal, dst: &Register) {
        let index = self.get_or_insert_literal(literal);
        self.bytecode
            .emit_store_literal(dst.variable(), index.into());
    }

    fn emit_store_rational(&mut self, value: f64, dst: &Register) {
        if value.is_nan() {
            return self.bytecode.emit_store_nan(dst.variable());
        }

        if value.is_infinite() {
            if value.is_sign_positive() {
                return self.bytecode.emit_store_positive_infinity(dst.variable());
            }
            return self.bytecode.emit_store_negative_infinity(dst.variable());
        }

        // Check if the f64 value can fit in an i32.
        if f64::from(value as i32).to_bits() == value.to_bits() {
            self.emit_store_integer(value as i32, dst);
        } else {
            let f32_value = value as f32;

            #[allow(clippy::float_cmp)]
            if f64::from(f32_value) == value {
                self.bytecode.emit_store_float(dst.variable(), f32_value);
            } else {
                self.bytecode.emit_store_double(dst.variable(), value);
            }
        }
    }

    fn jump(&mut self) -> Label {
        let index = self.next_opcode_location();
        self.bytecode.emit_jump(Self::DUMMY_ADDRESS);
        Label { index }
    }

    pub(crate) fn jump_if_true(&mut self, value: &Register) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_jump_if_true(Self::DUMMY_ADDRESS, value.variable());
        Label { index }
    }

    pub(crate) fn if_else(
        &mut self,
        bool: &Register,
        true_case: impl FnOnce(&mut ByteCompiler<'_>),
        false_case: impl FnOnce(&mut ByteCompiler<'_>),
    ) {
        let jump_false = self.jump_if_false(bool);

        // if true, jump to end to avoid running the code for the `else`
        true_case(self);
        let jump_to_end = self.jump();

        // if false, we should be already at the end so no need to do anything.
        self.patch_jump(jump_false);
        false_case(self);
        self.patch_jump(jump_to_end);
    }

    /// Generates the `if-else` pattern.
    ///
    /// This will also deallocate the `bool` register.
    pub(crate) fn if_else_with_dealloc(
        &mut self,
        bool: Register,
        true_case: impl FnOnce(&mut ByteCompiler<'_>),
        false_case: impl FnOnce(&mut ByteCompiler<'_>),
    ) {
        let jump_false = self.jump_if_false(&bool);
        self.register_allocator.dealloc(bool);

        // if true, jump to end to avoid running the code for the `else`
        true_case(self);
        let jump_to_end = self.jump();

        // if false, we should be already at the end so no need to do anything.
        self.patch_jump(jump_false);
        false_case(self);
        self.patch_jump(jump_to_end);
    }

    /// Generates the `if`-`else` pattern directly from a condition expression,
    /// fusing a relational condition into the branch when possible.
    ///
    /// For a relational condition (`<`, `<=`, `>`, `>=`) this emits a single
    /// fused comparison+branch opcode (e.g. `if (a < b)` becomes one
    /// `JumpIfNotLessThan`) instead of computing a boolean into a register with
    /// `LessThan` and then testing it with `JumpIfFalse` — saving a dispatch and
    /// a register. Non-relational conditions fall back to compiling the
    /// condition into a temporary register followed by `JumpIfFalse`.
    pub(crate) fn compile_if_else(
        &mut self,
        condition: &Expression,
        true_case: impl FnOnce(&mut ByteCompiler<'_>),
        false_case: impl FnOnce(&mut ByteCompiler<'_>),
    ) {
        let jump_false = self.compile_condition_and_branch(condition, None);

        // if true, jump to end to avoid running the code for the `else`
        true_case(self);
        let jump_to_end = self.jump();

        // if false, we should be already at the end so no need to do anything.
        self.patch_jump(jump_false);
        false_case(self);
        self.patch_jump(jump_to_end);
    }

    pub(crate) fn jump_if_false(&mut self, value: &Register) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_jump_if_false(Self::DUMMY_ADDRESS, value.variable());
        Label { index }
    }

    /// Compile a condition expression and emit a conditional jump.
    ///
    /// When the condition is a relational comparison (`<`, `<=`, `>`, `>=`),
    /// emits a single fused comparison+branch opcode instead of separate
    /// `LessThan` + `JumpIfFalse` instructions.
    ///
    /// If `hoisted` is provided, the pre-compiled register is used for one
    /// operand of the comparison, avoiding a constant reload on every iteration.
    pub(crate) fn compile_condition_and_branch(
        &mut self,
        condition: &Expression,
        hoisted: Option<&HoistedOperand>,
    ) -> Label {
        // `flatten()` strips outer parentheses so that conditions like
        // `(a < b)` (common in ternaries and hand-parenthesized code) still
        // reach the fused comparison+branch path.
        match condition.flatten() {
            Expression::Binary(binary) => {
                if let BinaryOp::Relational(op) = binary.op()
                    && let Some(label) = self.try_fused_comparison_branch(op, binary, hoisted)
                {
                    return label;
                }
            }
            Expression::Unary(unary)
                if unary.op() == boa_ast::expression::operator::unary::UnaryOp::Not =>
            {
                let mut label_index = Address::new(0);
                self.compile_expr_operand(unary.target(), |compiler, val_op| {
                    label_index = compiler.next_opcode_location();
                    compiler
                        .bytecode
                        .emit_jump_if_true(Self::DUMMY_ADDRESS, val_op);
                });
                return Label { index: label_index };
            }
            _ => {}
        }
        // Fallback: compile expr + jump_if_false
        let value = self.register_allocator.alloc();
        self.compile_expr(condition, &value);
        let label = self.jump_if_false(&value);
        self.register_allocator.dealloc(value);
        label
    }

    /// Try to hoist a constant operand from a loop condition into a register
    /// that is loaded once before the loop, rather than on every iteration.
    ///
    /// Returns `Some(HoistedOperand)` when one side of a relational comparison
    /// is a literal value (e.g. `i < 10` hoists `10`).
    pub(crate) fn try_hoist_loop_condition(
        &mut self,
        condition: Option<&Expression>,
    ) -> Option<HoistedOperand> {
        let condition = condition?;
        let Expression::Binary(binary) = condition else {
            return None;
        };
        let BinaryOp::Relational(op) = binary.op() else {
            return None;
        };
        match op {
            RelationalOp::LessThan
            | RelationalOp::LessThanOrEqual
            | RelationalOp::GreaterThan
            | RelationalOp::GreaterThanOrEqual => {}
            _ => return None,
        }
        // Prefer hoisting RHS (most common pattern: `i < 10`)
        if self.is_loop_invariant(binary.rhs()) {
            let reg = self.register_allocator.alloc();
            self.compile_expr(binary.rhs(), &reg);
            return Some(HoistedOperand {
                register: reg,
                is_rhs: true,
            });
        }
        // Try LHS (less common: `0 < i`)
        if self.is_loop_invariant(binary.lhs()) {
            let reg = self.register_allocator.alloc();
            self.compile_expr(binary.lhs(), &reg);
            return Some(HoistedOperand {
                register: reg,
                is_rhs: false,
            });
        }
        None
    }

    /// Returns `true` if the expression is loop-invariant and would benefit
    /// from being hoisted out of a loop (compiled once before the loop rather
    /// than on every iteration).
    ///
    /// An expression qualifies if it is:
    /// - A literal value (always immutable, always emits code)
    /// - A `const` identifier that is NOT already optimized by
    ///   [`compile_expr_operand`](Self::compile_expr_operand) (i.e., not local
    ///   and not in `const_binding_cache`), since those are already handled
    ///   with zero instructions inside the loop.
    fn is_loop_invariant(&self, expr: &Expression) -> bool {
        match expr {
            Expression::Literal(_) => true,
            Expression::Identifier(name) => {
                let name = self.resolve_identifier_expect(*name);
                let binding = self.lexical_scope.get_identifier_reference(name.clone());
                // Local bindings already use persistent registers directly
                // in compile_expr_operand — hoisting would add a redundant Move.
                if binding.local() {
                    return false;
                }
                // Cached const bindings are already handled by compile_expr_operand
                // without emitting code — hoisting would add a redundant Move.
                if !self.in_with && self.const_binding_cache.contains_key(&binding.locator()) {
                    return false;
                }
                // Only hoist if the binding is immutable (const).
                // Mutable bindings (let, var) can change between iterations.
                matches!(self.lexical_scope.is_binding_mutable(&name), Some(false))
            }
            _ => false,
        }
    }

    fn try_fused_comparison_branch(
        &mut self,
        op: RelationalOp,
        binary: &Binary,
        hoisted: Option<&HoistedOperand>,
    ) -> Option<Label> {
        use crate::vm::opcode::BytecodeEmitter;

        let is_null_lit = |expr: &Expression| {
            matches!(
                expr.flatten(),
                Expression::Literal(lit)
                    if matches!(lit.kind(), boa_ast::expression::literal::LiteralKind::Null)
            )
        };
        if hoisted.is_none() && matches!(op, RelationalOp::Equal | RelationalOp::NotEqual) {
            let non_null_expr = if is_null_lit(binary.rhs()) {
                Some(binary.lhs())
            } else if is_null_lit(binary.lhs()) {
                Some(binary.rhs())
            } else {
                None
            };
            if let Some(expr) = non_null_expr {
                if let Expression::PropertyAccess(PropertyAccess::Simple(prop)) = expr.flatten()
                    && matches!(prop.target().flatten(), Expression::This(_))
                    && let PropertyAccessField::Const(ident) = prop.field()
                {
                    let ic_index = self.push_ic_for_sym(ident.sym());
                    let label_index = self.next_opcode_location();
                    if op == RelationalOp::Equal {
                        self.bytecode.emit_jump_if_this_prop_not_loose_null(
                            Self::DUMMY_ADDRESS,
                            ic_index.into(),
                        );
                    } else {
                        self.bytecode.emit_jump_if_this_prop_loose_null(
                            Self::DUMMY_ADDRESS,
                            ic_index.into(),
                        );
                    }
                    return Some(Label { index: label_index });
                }
                let mut label_index = Address::new(0);
                self.compile_expr_operand(expr, |compiler, val_op| {
                    label_index = compiler.next_opcode_location();
                    if op == RelationalOp::Equal {
                        compiler
                            .bytecode
                            .emit_jump_if_not_loose_null(Self::DUMMY_ADDRESS, val_op);
                    } else {
                        compiler
                            .bytecode
                            .emit_jump_if_loose_null(Self::DUMMY_ADDRESS, val_op);
                    }
                });
                return Some(Label { index: label_index });
            }
        }
        if hoisted.is_none()
            && !self.in_with
            && op == RelationalOp::Equal
            && let Expression::PropertyAccess(PropertyAccess::Simple(prop)) = binary.lhs().flatten()
            && matches!(prop.target().flatten(), Expression::This(_))
            && let PropertyAccessField::Const(prop_ident) = prop.field()
            && let Expression::Identifier(rhs_ident) = binary.rhs().flatten()
        {
            let rhs_name = rhs_ident.to_js_string(self.interner());
            let binding = self.lexical_scope.get_identifier_reference(rhs_name);
            if binding.is_global_object()
                && let BindingKind::Global(bind_idx) = self.insert_binding(binding)
            {
                let this_ic = self.push_ic_for_sym(prop_ident.sym());
                let global_ic = self.ic.len() as u32;
                let g_name = self.bindings[bind_idx as usize].name().clone();
                self.ic.push(InlineCache::new(g_name));
                let label_index = self.next_opcode_location();
                self.bytecode.emit_jump_if_this_prop_not_loose_eq_global(
                    Self::DUMMY_ADDRESS,
                    this_ic.into(),
                    bind_idx.into(),
                    global_ic.into(),
                );
                return Some(Label { index: label_index });
            }
        }

        let emit_fn: fn(&mut BytecodeEmitter, Address, RegisterOperand, RegisterOperand) = match op
        {
            RelationalOp::LessThan => BytecodeEmitter::emit_jump_if_not_less_than,
            RelationalOp::LessThanOrEqual => BytecodeEmitter::emit_jump_if_not_less_than_or_equal,
            RelationalOp::GreaterThan => BytecodeEmitter::emit_jump_if_not_greater_than,
            RelationalOp::GreaterThanOrEqual => {
                BytecodeEmitter::emit_jump_if_not_greater_than_or_equal
            }
            RelationalOp::Equal => BytecodeEmitter::emit_jump_if_not_loose_eq,
            RelationalOp::NotEqual => BytecodeEmitter::emit_jump_if_loose_eq,
            _ => return None,
        };
        let mut label_index = Address::new(0);
        match hoisted {
            Some(h) if h.is_rhs => {
                let rhs = h.register.variable();
                self.compile_expr_operand(binary.lhs(), |compiler, lhs| {
                    label_index = compiler.next_opcode_location();
                    emit_fn(&mut compiler.bytecode, Self::DUMMY_ADDRESS, lhs, rhs);
                });
            }
            Some(h) => {
                let lhs = h.register.variable();
                self.compile_expr_operand(binary.rhs(), |compiler, rhs| {
                    label_index = compiler.next_opcode_location();
                    emit_fn(&mut compiler.bytecode, Self::DUMMY_ADDRESS, lhs, rhs);
                });
            }
            None => {
                self.compile_expr_operand(binary.lhs(), |compiler, lhs| {
                    compiler.compile_expr_operand(binary.rhs(), |compiler, rhs| {
                        label_index = compiler.next_opcode_location();
                        emit_fn(&mut compiler.bytecode, Self::DUMMY_ADDRESS, lhs, rhs);
                    });
                });
            }
        }
        Some(Label { index: label_index })
    }

    pub(crate) fn jump_if_null_or_undefined(&mut self, value: &Register) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_jump_if_null_or_undefined(Self::DUMMY_ADDRESS, value.variable());
        Label { index }
    }

    pub(crate) fn jump_if_not_undefined(&mut self, value: &Register) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_jump_if_not_undefined(Self::DUMMY_ADDRESS, value.variable());
        Label { index }
    }

    pub(crate) fn jump_if_neq(&mut self, lhs: &Register, rhs: &Register) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_jump_if_not_equal(Self::DUMMY_ADDRESS, lhs.variable(), rhs.variable());
        Label { index }
    }

    pub(crate) fn case(&mut self, value: &Register, condition: &Register) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_case(Self::DUMMY_ADDRESS, value.variable(), condition.variable());
        Label { index }
    }

    pub(crate) fn template_lookup(&mut self, dst: &Register, site: u64) -> Label {
        let index = self.next_opcode_location();
        self.bytecode
            .emit_template_lookup(Self::DUMMY_ADDRESS, site, dst.variable());
        Label { index }
    }

    fn emit_resume_kind(&mut self, resume_kind: GeneratorResumeKind, dst: &Register) {
        self.emit_store_integer(resume_kind as i32, dst);
    }

    fn jump_if_not_resume_kind(
        &mut self,
        resume_kind: GeneratorResumeKind,
        value: &Register,
    ) -> Label {
        let r1 = self.register_allocator.alloc();
        self.emit_store_integer((resume_kind as u8).into(), &r1);

        let index = self.next_opcode_location();
        self.bytecode
            .emit_jump_if_not_equal(Self::DUMMY_ADDRESS, r1.variable(), value.variable());
        self.register_allocator.dealloc(r1);
        Label { index }
    }

    #[track_caller]
    pub(crate) fn patch_jump_with_target(&mut self, label: Label, target: Address) {
        self.bytecode.patch_jump(label.index, target);
    }

    fn patch_jump(&mut self, label: Label) {
        let target = self.next_opcode_location();
        self.patch_jump_with_target(label, target);
    }

    fn resolve_identifier_expect(&self, identifier: Identifier) -> JsString {
        identifier.to_js_string(self.interner())
    }

    fn super_(&mut self, this: &Register, super_: &Register) {
        // Reuse super to avoid allocating a register just to get the function object.
        self.bytecode.emit_this(this.variable());
        self.bytecode.emit_get_function_object(super_.variable());
        self.bytecode.emit_get_home_object(super_.variable());

        let r1 = self.register_allocator.alloc();
        self.bytecode.emit_store_null(r1.variable());
        // jump to evaluation if `super` is already a valid home object.
        let skip_move = self.jump_if_neq(&r1, super_);
        self.bytecode.emit_move(r1.variable(), this.variable());
        self.bytecode.emit_is_object(r1.variable());

        // If `this` is also not an object, then `super` should be left as `null`.
        // Jump to the end in this case because `super` is already `null`.
        let skip_eval = self.jump_if_false(&r1);
        self.register_allocator.dealloc(r1);

        // `this` is an object, so replace `super` with it and get its
        // prototype.
        self.bytecode.emit_move(super_.variable(), this.variable());
        self.patch_jump(skip_move);

        self.bytecode.emit_get_prototype(super_.variable());

        self.patch_jump(skip_eval);
    }

    fn access_get(&mut self, access: Access<'_>, dst: &Register) {
        match access {
            Access::Variable { name } => {
                let name = self.resolve_identifier_expect(name);
                let binding = self.lexical_scope.get_identifier_reference(name);
                let index = self.get_binding(&binding);
                if !self.in_with
                    && let Some(&cached_reg) = self.const_binding_cache.get(&binding.locator())
                {
                    self.bytecode.emit_move(dst.variable(), cached_reg.into());
                    return;
                }
                self.emit_binding_access(BindingAccessOpcode::GetName, &index, dst);
            }
            Access::Property { access } => match access {
                PropertyAccess::Simple(access) => {
                    let mut compiler = self.position_guard(access.field());

                    if compiler.virtual_arguments
                        && let Expression::Identifier(target_ident) = access.target().flatten()
                        && (target_ident.sym() == Sym::ARGUMENTS
                            || compiler.virtual_arguments_alias == Some(target_ident.sym()))
                    {
                        let zero = RegisterOperand::from(0u32);
                        match access.field() {
                            PropertyAccessField::Const(ident)
                                if compiler.interner().resolve_expect(ident.sym()).utf8()
                                    == Some("length") =>
                            {
                                compiler.bytecode.emit_prop_arith(
                                    crate::vm::opcode::PropArith::KIND_GET_ARGUMENTS_LENGTH,
                                    dst.variable(),
                                    zero,
                                    0u32.into(),
                                    zero,
                                    0u32.into(),
                                    zero,
                                    zero,
                                );
                                return;
                            }
                            PropertyAccessField::Expr(expr) => {
                                compiler.compile_expr_operand(expr, |compiler, key_op| {
                                    compiler.bytecode.emit_prop_arith(
                                        crate::vm::opcode::PropArith::KIND_GET_ARGUMENT_BY_VAL,
                                        dst.variable(),
                                        zero,
                                        0u32.into(),
                                        zero,
                                        0u32.into(),
                                        key_op,
                                        zero,
                                    );
                                });
                                return;
                            }
                            PropertyAccessField::Const(_) => {}
                        }
                    }

                    if let PropertyAccessField::Const(ident) = access.field()
                        && matches!(access.target().flatten(), Expression::This(_))
                    {
                        compiler.emit_get_this_property_by_name(dst, ident.sym());
                        return;
                    }
                    if let PropertyAccessField::Const(ident2) = access.field()
                        && let Expression::PropertyAccess(PropertyAccess::Simple(inner)) =
                            access.target().flatten()
                        && let PropertyAccessField::Const(ident1) = inner.field()
                        && matches!(inner.target().flatten(), Expression::This(_))
                        && compiler.interner().resolve_expect(ident2.sym()).utf8() != Some("length")
                    {
                        compiler.emit_get_this_property_2(dst, ident1.sym(), ident2.sym());
                        return;
                    }

                    match access.field() {
                        PropertyAccessField::Const(ident) => {
                            if !dst.is_persistent()
                                && matches!(
                                    access.target().flatten(),
                                    Expression::PropertyAccess(PropertyAccess::Simple(_))
                                )
                            {
                                compiler.compile_expr(access.target(), dst);
                                compiler.emit_get_property_by_name_op(
                                    dst.variable(),
                                    None,
                                    dst.variable(),
                                    ident.sym(),
                                );
                            } else {
                                compiler.compile_expr_operand(access.target(), |compiler, obj_op| {
                                    compiler.emit_get_property_by_name_op(
                                        dst.variable(),
                                        None,
                                        obj_op,
                                        ident.sym(),
                                    );
                                });
                            }
                        }
                        PropertyAccessField::Expr(expr) => {
                            if !compiler.in_with
                                && let Expression::PropertyAccess(PropertyAccess::Simple(inner)) =
                                    access.target().flatten()
                                && let PropertyAccessField::Const(ident1) = inner.field()
                                && matches!(inner.target().flatten(), Expression::This(_))
                                && let Some((_, key_op)) = compiler.try_local_reg(expr)
                            {
                                let ic1 = compiler.push_ic_for_sym(ident1.sym());
                                let zero = RegisterOperand::from(0u32);
                                compiler.bytecode.emit_prop_arith(
                                    crate::vm::opcode::PropArith::KIND_THIS_PROP_BY_VAL,
                                    dst.variable(),
                                    zero,
                                    ic1.into(),
                                    zero,
                                    0u32.into(),
                                    key_op,
                                    zero,
                                );
                                return;
                            }
                            let local_target = compiler.try_local_reg(access.target());
                            let can_borrow_target = local_target.is_some_and(|(sym_opt, _)| {
                                sym_opt.is_none_or(|sym| !Self::expr_mutates_sym(expr, sym))
                            });
                            if can_borrow_target {
                                let (_, obj_op) = local_target.expect("checked above");
                                if let Some((_, key_op, is_inc)) =
                                    compiler.try_pre_update_local(expr)
                                {
                                    if is_inc {
                                        compiler.bytecode.emit_inc_get_by_val(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                        );
                                    } else {
                                        compiler.bytecode.emit_dec(key_op, key_op);
                                        compiler.bytecode.emit_get_property_by_value(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                            obj_op,
                                        );
                                    }
                                } else if let Expression::Binary(bin) = expr.flatten()
                                    && let Some(is_sub) = match bin.op() {
                                        BinaryOp::Arithmetic(
                                            boa_ast::expression::operator::binary::ArithmeticOp::Add,
                                        ) => Some(0u8),
                                        BinaryOp::Arithmetic(
                                            boa_ast::expression::operator::binary::ArithmeticOp::Sub,
                                        ) => Some(1u8),
                                        _ => None,
                                    }
                                    && let Expression::Literal(lit) = bin.rhs().flatten()
                                    && let boa_ast::expression::literal::LiteralKind::Int(offset) =
                                        lit.kind()
                                {
                                    compiler.compile_expr_operand(bin.lhs(), |compiler, key_op| {
                                        compiler.bytecode.emit_get_by_val_imm(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                            *offset,
                                            is_sub,
                                        );
                                    });
                                } else {
                                    compiler.compile_expr_operand(expr, |compiler, key_op| {
                                        compiler.bytecode.emit_get_property_by_value(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                            obj_op,
                                        );
                                    });
                                }
                            } else {
                                let object = compiler.register_allocator.alloc();
                                compiler.compile_expr(access.target(), &object);
                                let obj_op = object.variable();
                                if let Some((_, key_op, is_inc)) =
                                    compiler.try_pre_update_local(expr)
                                {
                                    if is_inc {
                                        compiler.bytecode.emit_inc_get_by_val(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                        );
                                    } else {
                                        compiler.bytecode.emit_dec(key_op, key_op);
                                        compiler.bytecode.emit_get_property_by_value(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                            obj_op,
                                        );
                                    }
                                } else if let Expression::Binary(bin) = expr.flatten()
                                    && let Some(is_sub) = match bin.op() {
                                        BinaryOp::Arithmetic(
                                            boa_ast::expression::operator::binary::ArithmeticOp::Add,
                                        ) => Some(0u8),
                                        BinaryOp::Arithmetic(
                                            boa_ast::expression::operator::binary::ArithmeticOp::Sub,
                                        ) => Some(1u8),
                                        _ => None,
                                    }
                                    && let Expression::Literal(lit) = bin.rhs().flatten()
                                    && let boa_ast::expression::literal::LiteralKind::Int(offset) =
                                        lit.kind()
                                {
                                    compiler.compile_expr_operand(bin.lhs(), |compiler, key_op| {
                                        compiler.bytecode.emit_get_by_val_imm(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                            *offset,
                                            is_sub,
                                        );
                                    });
                                } else {
                                    compiler.compile_expr_operand(expr, |compiler, key_op| {
                                        compiler.bytecode.emit_get_property_by_value(
                                            dst.variable(),
                                            key_op,
                                            obj_op,
                                            obj_op,
                                        );
                                    });
                                }
                                compiler.register_allocator.dealloc(object);
                            }
                        }
                    }
                }
                PropertyAccess::Private(access) => {
                    let mut compiler = self.position_guard(access.field());

                    let index = compiler.get_or_insert_private_name(access.field());
                    let object = compiler.register_allocator.alloc();
                    compiler.compile_expr(access.target(), &object);
                    compiler.bytecode.emit_get_private_field(
                        dst.variable(),
                        object.variable(),
                        index.into(),
                    );
                    compiler.register_allocator.dealloc(object);
                }
                PropertyAccess::Super(access) => {
                    let mut compiler = self.position_guard(access.field());

                    let value = compiler.register_allocator.alloc();
                    let receiver = compiler.register_allocator.alloc();
                    compiler.super_(&receiver, &value);

                    match access.field() {
                        PropertyAccessField::Const(ident) => {
                            compiler.emit_get_property_by_name(
                                dst,
                                Some(&receiver),
                                &value,
                                ident.sym(),
                            );
                        }
                        PropertyAccessField::Expr(expr) => {
                            let key = compiler.register_allocator.alloc();
                            compiler.compile_expr(expr, &key);
                            compiler.bytecode.emit_get_property_by_value(
                                dst.variable(),
                                key.variable(),
                                receiver.variable(),
                                value.variable(),
                            );
                            compiler.register_allocator.dealloc(key);
                        }
                    }
                    compiler.register_allocator.dealloc(receiver);
                    compiler.register_allocator.dealloc(value);
                }
            },
            Access::This => {
                self.bytecode.emit_this(dst.variable());
            }
        }
    }

    fn access_set<'a, F>(&mut self, access: Access<'_>, expr_fn: F)
    where
        F: FnOnce(&mut ByteCompiler<'_>) -> &'a Register,
    {
        match access {
            Access::Variable { name } => {
                let name = self.resolve_identifier_expect(name);
                let binding = self.lexical_scope.get_identifier_reference(name.clone());
                let is_lexical = binding.is_lexical();
                let index = self.get_binding(&binding);

                let value = self.register_allocator.alloc();
                if !is_lexical {
                    self.emit_binding_access(BindingAccessOpcode::GetLocator, &index, &value);
                }
                self.register_allocator.dealloc(value);

                let value = expr_fn(self);

                if is_lexical {
                    match self.lexical_scope.set_mutable_binding(name.clone()) {
                        Ok(binding) => {
                            let index = self.insert_binding(binding);
                            self.emit_binding_access(BindingAccessOpcode::SetName, &index, value);
                        }
                        Err(BindingLocatorError::MutateImmutable) => {
                            let index = self.get_or_insert_string(name);
                            self.bytecode.emit_throw_mutate_immutable(index.into());
                        }
                        Err(BindingLocatorError::Silent) => {}
                    }
                } else {
                    self.emit_binding_access(BindingAccessOpcode::SetNameByLocator, &index, value);
                }
            }
            Access::Property { access } => match access {
                PropertyAccess::Simple(access) => match access.field() {
                    PropertyAccessField::Const(name) => {
                        if matches!(access.target().flatten(), Expression::This(_))
                            && self.this_mode != ThisMode::Lexical
                            && !self
                                .code_block_flags
                                .contains(CodeBlockFlags::IS_DERIVED_CONSTRUCTOR)
                        {
                            let value = expr_fn(self);
                            self.emit_set_this_property_by_name(value, name.sym());
                        } else {
                            let object = self.register_allocator.alloc();
                            self.compile_expr(access.target(), &object);
                            let value = expr_fn(self);
                            self.emit_set_property_by_name(value, None, &object, name.sym());
                            self.register_allocator.dealloc(object);
                        }
                    }
                    PropertyAccessField::Expr(expr) => {
                        let object = self.register_allocator.alloc();
                        self.compile_expr(access.target(), &object);

                        let key = self.register_allocator.alloc();
                        self.compile_expr(expr, &key);

                        let value = expr_fn(self);

                        self.bytecode.emit_set_property_by_value(
                            value.variable(),
                            key.variable(),
                            object.variable(),
                            object.variable(),
                        );

                        self.register_allocator.dealloc(object);
                        self.register_allocator.dealloc(key);
                    }
                },
                PropertyAccess::Private(access) => {
                    let index = self.get_or_insert_private_name(access.field());

                    let object = self.register_allocator.alloc();
                    self.compile_expr(access.target(), &object);

                    let value = expr_fn(self);

                    self.bytecode.emit_set_private_field(
                        value.variable(),
                        object.variable(),
                        index.into(),
                    );

                    self.register_allocator.dealloc(object);
                }
                PropertyAccess::Super(access) => match access.field() {
                    PropertyAccessField::Const(name) => {
                        let object = self.register_allocator.alloc();
                        let receiver = self.register_allocator.alloc();
                        self.super_(&receiver, &object);

                        let value = expr_fn(self);

                        self.emit_set_property_by_name(value, Some(&receiver), &object, name.sym());

                        self.register_allocator.dealloc(receiver);
                        self.register_allocator.dealloc(object);
                    }
                    PropertyAccessField::Expr(expr) => {
                        let object = self.register_allocator.alloc();
                        let receiver = self.register_allocator.alloc();
                        self.super_(&receiver, &object);

                        let key = self.register_allocator.alloc();
                        self.compile_expr(expr, &key);

                        let value = expr_fn(self);

                        self.bytecode.emit_set_property_by_value(
                            value.variable(),
                            key.variable(),
                            receiver.variable(),
                            object.variable(),
                        );

                        self.register_allocator.dealloc(key);
                        self.register_allocator.dealloc(receiver);
                        self.register_allocator.dealloc(object);
                    }
                },
            },
            Access::This => {
                // In non-strict code, assignment to `this` is a no-op per spec; we still evaluate
                // the RHS for side effects (e.g. `this = foo()` must call foo()).
                let _ = expr_fn(self);
            }
        }
    }

    fn access_delete(&mut self, access: Access<'_>, dst: &Register) {
        match access {
            Access::Property { access } => match access {
                PropertyAccess::Simple(access) => match access.field() {
                    PropertyAccessField::Const(name) => {
                        let index = self.get_or_insert_name(name.sym());
                        self.compile_expr(access.target(), dst);
                        self.bytecode
                            .emit_delete_property_by_name(dst.variable(), index.into());
                    }
                    PropertyAccessField::Expr(expr) => {
                        self.compile_expr(access.target(), dst);
                        let key = self.register_allocator.alloc();
                        self.compile_expr(expr, &key);
                        self.bytecode
                            .emit_delete_property_by_value(dst.variable(), key.variable());
                        self.register_allocator.dealloc(key);
                    }
                },
                PropertyAccess::Super(_) => self.bytecode.emit_delete_super_throw(),
                PropertyAccess::Private(_) => {
                    unreachable!("deleting private properties should always throw early errors.")
                }
            },
            Access::Variable { name } => {
                let name = name.to_js_string(self.interner());
                let binding = self.lexical_scope.get_identifier_reference(name);
                let index = self.get_binding(&binding);
                self.emit_binding_access(BindingAccessOpcode::DeleteName, &index, dst);
            }
            Access::This => self.bytecode.emit_store_true(dst.variable()),
        }
    }

    /// Compile a [`StatementList`].
    ///
    /// A list that declares `using` / `await using` bindings directly runs inside a
    /// dispose scope (see [`Self::compile_with_dispose_scope`]).
    pub fn compile_statement_list(&mut self, list: &StatementList, use_expr: bool, block: bool) {
        if let Some(is_async) = statement_list_using_kind(list) {
            self.compile_with_dispose_scope(use_expr, is_async, |compiler| {
                compiler.compile_statement_list_items(list, use_expr, block);
            });
            return;
        }
        self.compile_statement_list_items(list, use_expr, block);
    }

    /// Compile `body` inside a dispose scope that disposes on every exit.
    ///
    /// Equivalent to `try { body } finally { DisposeResources(scope, completion) }`:
    /// normal completion, `break` / `continue` / `return` (through the finally jump table),
    /// a `throw` (the pending error, wrapped in `SuppressedError` if a disposer throws too)
    /// and a generator `return()` all dispose the resources in reverse order.
    pub(crate) fn compile_with_dispose_scope(
        &mut self,
        use_expr: bool,
        is_async: bool,
        body: impl FnOnce(&mut Self),
    ) {
        let scope = self.push_dispose_scope(is_async);

        let has_error = self.register_allocator.alloc();
        let error = self.register_allocator.alloc();
        let generator_return = self.register_allocator.alloc();
        let finally_re_throw = self.register_allocator.alloc();
        let finally_jump_index = self.register_allocator.alloc();
        self.bytecode.emit_store_false(has_error.variable());
        self.bytecode.emit_store_false(generator_return.variable());
        self.bytecode.emit_store_true(finally_re_throw.variable());
        self.bytecode.emit_store_zero(finally_jump_index.variable());
        self.push_try_with_finally_control_info(&finally_re_throw, &finally_jump_index, use_expr);

        let try_handler = self.push_handler();
        body(self);
        self.bytecode.emit_store_false(finally_re_throw.variable());
        let finally = self.jump();
        self.patch_handler(try_handler);

        // Exceptional exit: capture the pending error. `Exception` re-throws the empty
        // exception of a generator `return()`, which lands on `catch_handler` instead.
        let catch_handler = self.push_handler();
        self.bytecode.emit_exception(error.variable());
        self.bytecode.emit_store_true(has_error.variable());
        let no_throw = self.jump();
        self.patch_handler(catch_handler);
        self.bytecode.emit_store_true(generator_return.variable());

        self.patch_jump(no_throw);
        self.patch_jump(finally);

        let finally_start = self.next_opcode_location();
        self.jump_info
            .last_mut()
            .expect("there should be a try block")
            .flags |= JumpControlInfoFlags::IN_FINALLY;

        // DisposeResources keeps the statement list's completion value.
        let accumulator = self.register_allocator.alloc();
        self.bytecode
            .emit_set_register_from_accumulator(accumulator.variable());
        self.emit_dispose_resources_of(&scope, &has_error, &error, is_async);
        self.bytecode.emit_set_accumulator(accumulator.variable());
        self.register_allocator.dealloc(accumulator);

        // A pending error was re-thrown by DisposeResources; only a generator `return()`
        // still needs to continue unwinding here.
        let do_not_throw_exit = self.jump_if_false(&finally_re_throw);
        let not_generator_return = self.jump_if_false(&generator_return);
        self.bytecode.emit_re_throw();
        self.patch_jump(not_generator_return);
        self.bytecode.emit_throw(error.variable());
        self.patch_jump(do_not_throw_exit);
        self.pop_try_with_finally_control_info(finally_start);

        self.register_allocator.dealloc(finally_re_throw);
        self.register_allocator.dealloc(finally_jump_index);
        self.register_allocator.dealloc(generator_return);
        self.register_allocator.dealloc(error);
        self.register_allocator.dealloc(has_error);
        self.dispose_scopes.pop();
        self.register_allocator.dealloc(scope);
    }

    /// Allocate a register holding a fresh (async) dispose scope and make it the
    /// innermost entry of `dispose_scopes`.
    fn push_dispose_scope(&mut self, is_async: bool) -> Register {
        let scope = self.register_allocator.alloc();
        if is_async {
            self.bytecode
                .emit_create_async_dispose_scope(scope.variable());
        } else {
            self.bytecode.emit_create_dispose_scope(scope.variable());
        }
        self.dispose_scopes.push(scope.index());
        scope
    }

    /// Emit `DisposeResources(scope, completion)`: the async form awaits the promise
    /// `AsyncDisposeResources` returns (if non-undefined) and resumes the generator with its result.
    fn emit_dispose_resources_of(
        &mut self,
        scope: &Register,
        has_error: &Register,
        error: &Register,
        is_async: bool,
    ) {
        if !is_async {
            self.bytecode.emit_dispose_resources(
                scope.variable(),
                has_error.variable(),
                error.variable(),
            );
            return;
        }
        let promise = self.register_allocator.alloc();
        self.bytecode.emit_async_dispose_resources(
            scope.variable(),
            has_error.variable(),
            error.variable(),
            promise.variable(),
        );
        let skip_await = self.jump_if_null_or_undefined(&promise);
        self.bytecode.emit_await(promise.variable());
        let resume_kind = self.register_allocator.alloc();
        self.pop_into_register(&resume_kind);
        self.pop_into_register(&promise);
        self.generator_next(&promise, &resume_kind);
        self.register_allocator.dealloc(resume_kind);
        self.patch_jump(skip_await);
        self.register_allocator.dealloc(promise);
    }

    /// Compile the items of a [`StatementList`].
    fn compile_statement_list_items(&mut self, list: &StatementList, use_expr: bool, block: bool) {
        if use_expr || self.jump_control_info_has_use_expr() {
            let mut use_expr_index = 0;
            for (i, statement) in list.statements().iter().enumerate() {
                match statement {
                    StatementListItem::Statement(statement) => match statement.as_ref() {
                        Statement::Break(_) | Statement::Continue(_) => break,
                        Statement::Empty | Statement::Var(_) => {}
                        Statement::Block(block) if !returns_value(block) => {}
                        _ => use_expr_index = i,
                    },
                    StatementListItem::Declaration(_) => {}
                }
            }

            for (i, item) in list.statements().iter().enumerate() {
                self.compile_stmt_list_item(item, i == use_expr_index, block);
            }
        } else {
            for item in list.statements() {
                self.compile_stmt_list_item(item, false, block);
            }
        }
    }

    /// Compile an [`Expression`].
    #[inline]
    pub(crate) fn compile_expr(&mut self, expr: &Expression, dst: &'_ Register) {
        self.compile_expr_impl(expr, dst);
    }

    /// Compile an expression purely for its side effects, discarding the result.
    ///
    /// This avoids allocating a register and emitting a store for the result
    /// when it's not needed (e.g., expression statements, for-loop updates).
    pub(crate) fn compile_expr_for_side_effects(&mut self, expr: &Expression) {
        match expr {
            Expression::Call(call) => {
                self.call(Callable::Call(call), CallResultDest::Discard);
            }
            Expression::New(new) => {
                self.call(Callable::New(new), CallResultDest::Discard);
            }
            Expression::Update(update) => {
                let tmp = self.register_allocator.alloc();
                self.compile_update(update, &tmp, true);
                self.register_allocator.dealloc(tmp);
            }
            Expression::Assign(assign) => {
                self.compile_assign_discard(assign);
            }
            Expression::Parenthesized(parenthesized) => {
                self.compile_expr_for_side_effects(parenthesized.expression());
            }
            _ => {
                let tmp = self.register_allocator.alloc();
                self.compile_expr(expr, &tmp);
                self.register_allocator.dealloc(tmp);
            }
        }
    }

    /// Compile an expression and leave the result on the stack.
    ///
    /// For call/new expressions, this avoids the `PopIntoRegister` + `PushFromRegister`
    /// round-trip by leaving the call result directly on the stack. For identifier
    /// expressions resolving to a local or const-cached register, this pushes from
    /// that register directly, avoiding a `Move` into a temporary.
    pub(crate) fn compile_expr_to_stack(&mut self, expr: &Expression) {
        match expr {
            Expression::Call(call) => {
                self.call(Callable::Call(call), CallResultDest::Stack);
            }
            Expression::New(new) => {
                self.call(Callable::New(new), CallResultDest::Stack);
            }
            Expression::Parenthesized(parenthesized) => {
                self.compile_expr_to_stack(parenthesized.expression());
            }
            _ => {
                self.compile_expr_operand(expr, |this, op| {
                    this.bytecode.emit_push_from_register(op);
                });
            }
        }
    }

    /// Returns `true` if `expr` may assign to or update the local identifier `sym`.
    ///
    /// Because a `binding.local()` variable cannot be captured by closures or accessed
    /// through `eval`/`with`, only direct AST assignments/updates to `sym` within the
    /// same function can mutate its register. Unknown/complex expression forms return
    /// `true` conservatively.
    pub(crate) fn expr_mutates_sym(expr: &Expression, sym: Sym) -> bool {
        use boa_ast::expression::operator::{assign::AssignTarget, update::UpdateTarget};

        match expr {
            Expression::Literal(_)
            | Expression::RegExpLiteral(_)
            | Expression::Identifier(_)
            | Expression::This(_)
            | Expression::FunctionExpression(_)
            | Expression::ArrowFunction(_)
            | Expression::AsyncArrowFunction(_)
            | Expression::GeneratorExpression(_)
            | Expression::AsyncFunctionExpression(_)
            | Expression::AsyncGeneratorExpression(_)
            | Expression::ClassExpression(_) => false,
            Expression::Parenthesized(p) => Self::expr_mutates_sym(p.expression(), sym),
            Expression::Unary(u) => Self::expr_mutates_sym(u.target(), sym),
            Expression::Update(u) => match u.target() {
                UpdateTarget::Identifier(id) => id.sym() == sym,
                UpdateTarget::PropertyAccess(pa) => Self::prop_access_mutates_sym(pa, sym),
            },
            Expression::Binary(b) => {
                Self::expr_mutates_sym(b.lhs(), sym) || Self::expr_mutates_sym(b.rhs(), sym)
            }
            Expression::BinaryInPrivate(b) => Self::expr_mutates_sym(b.rhs(), sym),
            Expression::Conditional(c) => {
                Self::expr_mutates_sym(c.condition(), sym)
                    || Self::expr_mutates_sym(c.if_true(), sym)
                    || Self::expr_mutates_sym(c.if_false(), sym)
            }
            Expression::PropertyAccess(pa) => Self::prop_access_mutates_sym(pa, sym),
            Expression::Call(c) => {
                Self::expr_mutates_sym(c.function(), sym)
                    || c.args().iter().any(|a| Self::expr_mutates_sym(a, sym))
            }
            Expression::New(n) => {
                Self::expr_mutates_sym(n.call().function(), sym)
                    || n.call()
                        .args()
                        .iter()
                        .any(|a| Self::expr_mutates_sym(a, sym))
            }
            Expression::Assign(a) => {
                let lhs_mut = match a.lhs() {
                    AssignTarget::Identifier(id) => id.sym() == sym,
                    AssignTarget::Access(pa) => Self::prop_access_mutates_sym(pa, sym),
                    AssignTarget::Pattern(_) => true,
                };
                lhs_mut || Self::expr_mutates_sym(a.rhs(), sym)
            }
            Expression::ArrayLiteral(a) => a
                .as_ref()
                .iter()
                .any(|e| e.as_ref().is_some_and(|e| Self::expr_mutates_sym(e, sym))),
            Expression::Spread(s) => Self::expr_mutates_sym(s.target(), sym),
            _ => true,
        }
    }

    fn prop_access_mutates_sym(pa: &PropertyAccess, sym: Sym) -> bool {
        match pa {
            PropertyAccess::Simple(s) => {
                Self::expr_mutates_sym(s.target(), sym)
                    || matches!(s.field(), PropertyAccessField::Expr(e) if Self::expr_mutates_sym(e, sym))
            }
            PropertyAccess::Private(p) => Self::expr_mutates_sym(p.target(), sym),
            PropertyAccess::Super(s) => {
                matches!(s.field(), PropertyAccessField::Expr(e) if Self::expr_mutates_sym(e, sym))
            }
        }
    }

    /// If `expr` is an identifier resolving to a persistent local register or a cached
    /// immutable `const` register, returns `(Some(sym_if_mutable), reg_operand)`.
    pub(crate) fn try_local_reg(
        &mut self,
        expr: &Expression,
    ) -> Option<(Option<Sym>, RegisterOperand)> {
        if let Expression::Identifier(name) = expr.flatten() {
            let sym = name.sym();
            let name_str = self.resolve_identifier_expect(*name);
            let binding = self.lexical_scope.get_identifier_reference(name_str);
            let index = self.get_binding(&binding);
            if let BindingKind::Local(Some(local_reg)) = &index {
                return Some((Some(sym), RegisterOperand::from(*local_reg)));
            }
            if !self.in_with
                && let Some(&cached_reg) = self.const_binding_cache.get(&binding.locator())
            {
                return Some((None, cached_reg.into()));
            }
        }
        None
    }

    /// If `expr` is a prefix `++local` or `--local` on a mutable local register, returns
    /// `(sym, reg_operand, is_increment)`.
    pub(crate) fn try_pre_update_local(
        &mut self,
        expr: &Expression,
    ) -> Option<(Sym, RegisterOperand, bool)> {
        use boa_ast::expression::operator::update::{UpdateOp, UpdateTarget};

        if self.in_with {
            return None;
        }
        let Expression::Update(update) = expr.flatten() else {
            return None;
        };
        let is_inc = match update.op() {
            UpdateOp::IncrementPre => true,
            UpdateOp::DecrementPre => false,
            _ => return None,
        };
        let UpdateTarget::Identifier(ident) = update.target() else {
            return None;
        };
        let sym = ident.sym();
        let name_str = ident.to_js_string(self.interner());
        let binding = self
            .lexical_scope
            .get_identifier_reference(name_str.clone());
        if !(binding.is_lexical() || binding.local()) {
            return None;
        }
        if self.lexical_scope.set_mutable_binding(name_str).is_err() {
            return None;
        }
        if let BindingKind::Local(Some(local_reg)) = self.get_binding(&binding) {
            Some((sym, RegisterOperand::from(local_reg), is_inc))
        } else {
            None
        }
    }

    /// Compile an expression and return the operand where the result lives.
    ///
    /// For local variable references, this returns the local's persistent register
    /// directly without emitting a `Move` instruction. For all other expressions,
    /// it allocates a temporary register and compiles into it.
    ///
    /// The `inner_fn` passed in will be called before the register get deallocated.
    pub(crate) fn compile_expr_operand(
        &mut self,
        expr: &Expression,
        inner_fn: impl FnOnce(&mut Self, RegisterOperand),
    ) {
        if let Some((_, reg_op)) = self.try_local_reg(expr) {
            inner_fn(self, reg_op);
            return;
        }
        let reg = self.register_allocator.alloc();
        self.compile_expr(expr, &reg);
        let op = reg.variable();
        inner_fn(self, op);
        self.register_allocator.dealloc(reg);
    }

    /// Compile a property access expression, prepending `this` to the property value in the stack.
    ///
    /// This compiles the access in a way that the state of the stack after executing the property
    /// access becomes `...rest, this, value`. where `...rest` is the rest of the stack, `this` is the
    /// `this` value of the access, and `value` is the final result of the access.
    ///
    /// This is mostly useful for optional chains with calls (`a.b?.()`) and for regular chains
    /// with calls (`a.b()`), since both of them must have `a` be the value of `this` for the function
    /// call `b()`, but a regular compilation of the access would lose the `this` value after accessing
    /// `b`.
    fn compile_access_preserve_this(
        &mut self,
        access: &PropertyAccess,
        this: &Register,
        dst: &Register,
    ) {
        match access {
            PropertyAccess::Simple(access) => {
                self.compile_expr(access.target(), this);

                match access.field() {
                    PropertyAccessField::Const(ident) => {
                        self.emit_get_property_by_name(dst, None, this, ident.sym());
                    }
                    PropertyAccessField::Expr(field) => {
                        let key = self.register_allocator.alloc();
                        self.compile_expr(field, &key);
                        self.bytecode.emit_get_property_by_value(
                            dst.variable(),
                            key.variable(),
                            this.variable(),
                            this.variable(),
                        );
                        self.register_allocator.dealloc(key);
                    }
                }
            }
            PropertyAccess::Private(access) => {
                self.compile_expr(access.target(), this);

                let index = self.get_or_insert_private_name(access.field());
                self.bytecode
                    .emit_get_private_field(dst.variable(), this.variable(), index.into());
            }
            PropertyAccess::Super(access) => {
                let object = self.register_allocator.alloc();
                self.super_(this, &object);

                match access.field() {
                    PropertyAccessField::Const(ident) => {
                        self.emit_get_property_by_name(dst, Some(this), &object, ident.sym());
                    }
                    PropertyAccessField::Expr(expr) => {
                        let key = self.register_allocator.alloc();
                        self.compile_expr(expr, &key);
                        self.bytecode.emit_get_property_by_value(
                            dst.variable(),
                            key.variable(),
                            this.variable(),
                            object.variable(),
                        );
                        self.register_allocator.dealloc(key);
                    }
                }
                self.register_allocator.dealloc(object);
            }
        }
    }

    /// Compile an optional chain expression, prepending `this` to the property value in the stack.
    ///
    /// This compiles the access in a way that the state of the stack after executing the optional
    /// chain becomes `...rest, this, value`. where `...rest` is the rest of the stack, `this` is the
    /// `this` value of the chain, and `value` is the result of the chain.
    ///
    /// This is mostly useful for inner optional chains with external calls (`(a?.b)()`), because the
    /// external call is not in the optional chain, and compiling an optional chain in the usual way
    /// would only return the result of the chain without preserving the `this` value. In other words,
    /// `this` would be set to `undefined` for that call, which is incorrect since `a` should be the
    /// `this` value of the call.
    fn compile_optional_preserve_this(
        &mut self,
        optional: &Optional,
        this: &Register,
        value: &Register,
    ) {
        let mut jumps = Vec::with_capacity(optional.chain().len());

        match optional.target().flatten() {
            Expression::PropertyAccess(access) => {
                self.compile_access_preserve_this(access, this, value);
            }
            Expression::Optional(opt) => self.compile_optional_preserve_this(opt, this, value),
            expr => {
                self.bytecode.emit_store_undefined(this.variable());
                self.compile_expr(expr, value);
            }
        }

        jumps.push(self.jump_if_null_or_undefined(value));

        let (first, rest) = optional
            .chain()
            .split_first()
            .expect("chain must have at least one element");
        assert!(first.shorted());

        self.compile_optional_item_kind(first.kind(), this, value);

        for item in rest {
            if item.shorted() {
                jumps.push(self.jump_if_null_or_undefined(value));
            }
            self.compile_optional_item_kind(item.kind(), this, value);
        }

        let skip_undef = self.jump();

        for label in jumps {
            self.patch_jump(label);
            self.bytecode.emit_store_undefined(value.variable());
        }

        self.patch_jump(skip_undef);
    }

    /// Compile a `delete` expression on an optional chain.
    ///
    /// Follows the same short-circuit logic as `compile_optional_preserve_this`, but
    /// emits delete opcodes for the final link in the chain instead of get opcodes.
    /// When the chain short-circuits (base is null/undefined), returns `true` per spec.
    pub(crate) fn compile_optional_delete(&mut self, optional: &Optional, dst: &Register) {
        let value = self.register_allocator.alloc();
        let this = self.register_allocator.alloc();

        let mut jumps = Vec::with_capacity(optional.chain().len());

        // Compile the target expression (base of the chain).
        match optional.target().flatten() {
            Expression::PropertyAccess(access) => {
                self.compile_access_preserve_this(access, &this, &value);
            }
            Expression::Optional(opt) => {
                self.compile_optional_preserve_this(opt, &this, &value);
            }
            expr => {
                self.bytecode.emit_store_undefined(this.variable());
                self.compile_expr(expr, &value);
            }
        }

        jumps.push(self.jump_if_null_or_undefined(&value));

        let chain = optional.chain();
        let chain_len = chain.len();

        let (first, rest) = chain
            .split_first()
            .expect("chain must have at least one element");
        assert!(first.shorted());

        if chain_len == 1 {
            // The only item is also the last — emit delete.
            self.compile_optional_delete_final(first.kind(), &this, &value, dst);
        } else {
            // Not the last — emit a regular get.
            self.compile_optional_item_kind(first.kind(), &this, &value);

            for (i, item) in rest.iter().enumerate() {
                if item.shorted() {
                    jumps.push(self.jump_if_null_or_undefined(&value));
                }
                if i == rest.len() - 1 {
                    // Last item — emit delete.
                    self.compile_optional_delete_final(item.kind(), &this, &value, dst);
                } else {
                    self.compile_optional_item_kind(item.kind(), &this, &value);
                }
            }
        }

        let skip_true = self.jump();

        // Short-circuit path: delete on null/undefined base returns true per spec.
        for label in jumps {
            self.patch_jump(label);
        }
        self.bytecode.emit_store_true(dst.variable());

        self.patch_jump(skip_true);

        self.register_allocator.dealloc(this);
        self.register_allocator.dealloc(value);
    }

    /// Emit delete opcodes for the final operation in an optional chain.
    fn compile_optional_delete_final(
        &mut self,
        kind: &OptionalOperationKind,
        this: &Register,
        value: &Register,
        dst: &Register,
    ) {
        match kind {
            OptionalOperationKind::SimplePropertyAccess { field } => {
                self.bytecode.emit_move(this.variable(), value.variable());
                match field {
                    PropertyAccessField::Const(name) => {
                        let index = self.get_or_insert_name(name.sym());
                        self.bytecode.emit_move(dst.variable(), value.variable());
                        self.bytecode
                            .emit_delete_property_by_name(dst.variable(), index.into());
                    }
                    PropertyAccessField::Expr(expr) => {
                        self.bytecode.emit_move(dst.variable(), value.variable());
                        let key = self.register_allocator.alloc();
                        self.compile_expr(expr, &key);
                        self.bytecode
                            .emit_delete_property_by_value(dst.variable(), key.variable());
                        self.register_allocator.dealloc(key);
                    }
                }
            }
            OptionalOperationKind::PrivatePropertyAccess { .. } => {
                unreachable!("deleting private properties should always throw early errors.")
            }
            OptionalOperationKind::Call { .. } => {
                // `delete obj?.method()` — evaluate the call, then return true.
                self.compile_optional_item_kind(kind, this, value);
                self.bytecode.emit_store_true(dst.variable());
            }
        }
    }

    /// Compile a single operation in an optional chain.
    ///
    /// On successful compilation, the state of the stack on execution will become `...rest, this, value`,
    /// where `this` is the target of the property access (`undefined` on calls), and `value` is the
    /// result of executing the action.
    /// For example, in the expression `a?.b.c()`, after compiling and executing:
    ///
    /// - `a?.b`, the state of the stack will become `...rest, a, b`.
    /// - `b.c`, the state of the stack will become `...rest, b, c`.
    /// - `c()`, the state of the stack will become `...rest, undefined, c()`.
    ///
    /// # Requirements
    /// - This should only be called after verifying that the previous value of the chain
    ///   is not null or undefined (if the operator `?.` was used).
    /// - This assumes that the state of the stack before compiling is `...rest, this, value`,
    ///   since the operation compiled by this function could be a call.
    fn compile_optional_item_kind(
        &mut self,
        kind: &OptionalOperationKind,
        this: &Register,
        value: &Register,
    ) {
        match kind {
            OptionalOperationKind::SimplePropertyAccess { field } => {
                self.bytecode.emit_move(this.variable(), value.variable());
                match field {
                    PropertyAccessField::Const(name) => {
                        self.emit_get_property_by_name(value, None, value, name.sym());
                    }
                    PropertyAccessField::Expr(expr) => {
                        let key = self.register_allocator.alloc();
                        self.compile_expr(expr, &key);
                        self.bytecode.emit_get_property_by_value(
                            value.variable(),
                            key.variable(),
                            value.variable(),
                            value.variable(),
                        );
                        self.register_allocator.dealloc(key);
                    }
                }
            }
            OptionalOperationKind::PrivatePropertyAccess { field } => {
                self.bytecode.emit_move(this.variable(), value.variable());
                let index = self.get_or_insert_private_name(*field);
                self.bytecode.emit_get_private_field(
                    value.variable(),
                    value.variable(),
                    index.into(),
                );
            }
            OptionalOperationKind::Call { args } => {
                self.push_from_register(this);
                self.push_from_register(value);

                let args = &**args;
                let contains_spread = args.iter().any(|arg| matches!(arg, Expression::Spread(_)));

                if contains_spread {
                    let array = self.register_allocator.alloc();
                    let array_op = array.variable();

                    self.bytecode.emit_store_new_array(array_op);

                    for arg in args {
                        if let Expression::Spread(spread) = arg {
                            let value = self.register_allocator.alloc();
                            self.compile_expr(spread.target(), &value);
                            self.bytecode.emit_get_iterator(value.variable());
                            self.bytecode.emit_push_iterator_to_array(array_op);
                            self.register_allocator.dealloc(value);
                        } else {
                            self.compile_expr_operand(arg, |this, op| {
                                this.bytecode.emit_push_value_to_array(op, array_op);
                            });
                        }
                    }

                    self.push_from_register(&array);
                    self.register_allocator.dealloc(array);

                    self.bytecode.emit_call_spread();
                } else {
                    for arg in args {
                        self.compile_expr_to_stack(arg);
                    }
                    self.bytecode.emit_call((args.len() as u32).into());
                }

                self.pop_into_register(value);
                self.bytecode.emit_store_undefined(this.variable());
            }
        }
    }

    /// Compile a [`VarDeclaration`].
    fn compile_var_decl(&mut self, decl: &VarDeclaration) {
        for variable in decl.0.as_ref() {
            match variable.binding() {
                Binding::Identifier(ident) => {
                    if self.virtual_arguments
                        && self.virtual_arguments_alias == Some(ident.sym())
                        && let Some(expr) = variable.init()
                        && let Expression::Identifier(rhs_id) = expr.flatten()
                        && rhs_id.sym() == Sym::ARGUMENTS
                    {
                        continue;
                    }
                    let ident = ident.to_js_string(self.interner());
                    if let Some(expr) = variable.init() {
                        let binding = self.lexical_scope.get_identifier_reference(ident.clone());
                        let index = self.insert_binding(binding);
                        let value = self.register_allocator.alloc();
                        self.emit_binding_access(BindingAccessOpcode::GetLocator, &index, &value);
                        self.compile_expr(expr, &value);
                        self.emit_binding_access(
                            BindingAccessOpcode::SetNameByLocator,
                            &index,
                            &value,
                        );
                        self.register_allocator.dealloc(value);
                    } else {
                        let value = self.register_allocator.alloc();
                        self.emit_binding(BindingOpcode::Var, ident, &value);
                        self.register_allocator.dealloc(value);
                    }
                }
                Binding::Pattern(pattern) => {
                    let value = self.register_allocator.alloc();
                    if let Some(init) = variable.init() {
                        self.compile_expr(init, &value);
                    } else {
                        self.bytecode.emit_store_undefined(value.variable());
                    }
                    self.compile_declaration_pattern(pattern, BindingOpcode::InitVar, &value);
                    self.register_allocator.dealloc(value);
                }
            }
        }
    }

    /// Compile a [`LexicalDeclaration`].
    fn compile_lexical_decl(&mut self, decl: &LexicalDeclaration) {
        match decl {
            LexicalDeclaration::Let(decls) => {
                for variable in decls.as_ref() {
                    match variable.binding() {
                        Binding::Identifier(ident) => {
                            let ident = ident.to_js_string(self.interner());
                            let binding = self.lexical_scope.get_identifier_reference(ident);
                            if binding.local() {
                                // Pre-allocate the persistent register but do NOT
                                // insert into local_binding_registers yet, so that
                                // TDZ checks still fire during initializer compilation.
                                let reg = self.register_allocator.alloc_persistent();
                                if let Some(init) = variable.init() {
                                    self.compile_expr(init, &reg);
                                } else {
                                    self.bytecode.emit_store_undefined(reg.variable());
                                }
                                self.local_binding_registers.insert(binding, reg.index());
                            } else {
                                let value = self.register_allocator.alloc();
                                if let Some(init) = variable.init() {
                                    self.compile_expr(init, &value);
                                } else {
                                    self.bytecode.emit_store_undefined(value.variable());
                                }
                                let binding_kind = self.insert_binding(binding);
                                self.emit_binding_access(
                                    BindingAccessOpcode::PutLexicalValue,
                                    &binding_kind,
                                    &value,
                                );
                                self.register_allocator.dealloc(value);
                            }
                        }
                        Binding::Pattern(pattern) => {
                            let value = self.register_allocator.alloc();
                            if let Some(init) = variable.init() {
                                self.compile_expr(init, &value);
                            } else {
                                self.bytecode.emit_store_undefined(value.variable());
                            }
                            self.compile_declaration_pattern(
                                pattern,
                                BindingOpcode::InitLexical,
                                &value,
                            );
                            self.register_allocator.dealloc(value);
                        }
                    }
                }
            }
            LexicalDeclaration::Const(decls) => {
                for variable in decls.as_ref() {
                    match variable.binding() {
                        Binding::Identifier(ident) => {
                            let ident = ident.to_js_string(self.interner());
                            let init = variable
                                .init()
                                .expect("const declaration must have initializer");
                            let binding =
                                self.lexical_scope.get_identifier_reference(ident.clone());
                            if binding.local() {
                                let reg = self.register_allocator.alloc_persistent();
                                self.compile_expr(init, &reg);
                                self.local_binding_registers.insert(binding, reg.index());
                            } else {
                                let value = self.register_allocator.alloc();
                                self.compile_expr(init, &value);
                                let binding_kind = self.insert_binding(binding.clone());
                                self.emit_binding_access(
                                    BindingAccessOpcode::PutLexicalValue,
                                    &binding_kind,
                                    &value,
                                );
                                // Cache non-local const bindings in a persistent register
                                // so subsequent reads avoid GetName environment lookups.
                                let cache_reg = self.register_allocator.alloc_persistent();
                                self.bytecode
                                    .emit_move(cache_reg.variable(), value.variable());
                                self.const_binding_cache
                                    .insert(binding.locator(), cache_reg.index());
                                self.register_allocator.dealloc(value);
                            }
                        }
                        Binding::Pattern(pattern) => {
                            let value = self.register_allocator.alloc();
                            if let Some(init) = variable.init() {
                                self.compile_expr(init, &value);
                            } else {
                                self.bytecode.emit_store_undefined(value.variable());
                            }
                            self.compile_declaration_pattern(
                                pattern,
                                BindingOpcode::InitLexical,
                                &value,
                            );
                            self.register_allocator.dealloc(value);
                        }
                    }
                }
            }
            LexicalDeclaration::Using(decls) | LexicalDeclaration::AwaitUsing(decls) => {
                let is_async = matches!(decl, LexicalDeclaration::AwaitUsing(_));
                // `using x = init` / `await using x = init`: evaluate the initializer,
                // AddDisposableResource(scope, value, hint) — which throws a TypeError
                // for a value without a dispose method — then bind the variable. The
                // enclosing statement list's dispose scope (see
                // `compile_with_dispose_scope`) disposes it on exit.
                for variable in decls.as_ref() {
                    // A binding no closure captures lives in a persistent register (as
                    // `let` / `const` do), registered only after the initializer so TDZ
                    // checks still fire inside it.
                    if let Binding::Identifier(ident) = variable.binding() {
                        let ident = ident.to_js_string(self.interner());
                        let binding = self.lexical_scope.get_identifier_reference(ident.clone());
                        if binding.local() {
                            let reg = self.register_allocator.alloc_persistent();
                            if let Some(init) = variable.init() {
                                self.compile_expr(init, &reg);
                            } else {
                                self.bytecode.emit_store_undefined(reg.variable());
                            }
                            if let Some(&scope) = self.dispose_scopes.last() {
                                if is_async {
                                    self.bytecode.emit_add_async_disposable_resource(
                                        scope.into(),
                                        reg.variable(),
                                    );
                                } else {
                                    self.bytecode
                                        .emit_add_disposable_resource(scope.into(), reg.variable());
                                }
                            }
                            self.local_binding_registers.insert(binding, reg.index());
                            continue;
                        }
                    }
                    let value = self.register_allocator.alloc();
                    if let Some(init) = variable.init() {
                        self.compile_expr(init, &value);
                    } else {
                        self.bytecode.emit_store_undefined(value.variable());
                    }
                    if let Some(&scope) = self.dispose_scopes.last() {
                        if is_async {
                            self.bytecode
                                .emit_add_async_disposable_resource(scope.into(), value.variable());
                        } else {
                            self.bytecode
                                .emit_add_disposable_resource(scope.into(), value.variable());
                        }
                    }
                    match variable.binding() {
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
                    }
                    self.register_allocator.dealloc(value);
                }
            }
        }
    }

    /// Compile a [`StatementListItem`].
    fn compile_stmt_list_item(&mut self, item: &StatementListItem, use_expr: bool, block: bool) {
        match item {
            StatementListItem::Statement(stmt) => {
                self.compile_stmt(stmt, use_expr, false);
            }
            StatementListItem::Declaration(decl) => self.compile_decl(decl, block),
        }
    }

    /// Compile a [`Declaration`].
    #[allow(unused_variables)]
    pub fn compile_decl(&mut self, decl: &Declaration, block: bool) {
        match decl {
            #[cfg(feature = "annex-b")]
            Declaration::FunctionDeclaration(function) if block => {
                let name = function.name();
                if self.annex_b_function_names.contains(&name.sym()) {
                    let name = name.to_js_string(self.interner());
                    let binding = self.lexical_scope.get_identifier_reference(name.clone());
                    let index = self.get_binding(&binding);

                    let value = self.register_allocator.alloc();
                    self.emit_binding_access(BindingAccessOpcode::GetName, &index, &value);
                    match self.variable_scope.set_mutable_binding_var(name.clone()) {
                        Ok(binding) => {
                            let index = self.get_binding(&binding);
                            self.emit_binding_access(BindingAccessOpcode::SetName, &index, &value);
                        }
                        Err(BindingLocatorError::MutateImmutable) => {
                            let index = self.get_or_insert_string(name);
                            self.bytecode.emit_throw_mutate_immutable(index.into());
                        }
                        Err(BindingLocatorError::Silent) => {}
                    }
                    self.register_allocator.dealloc(value);
                }
            }
            Declaration::ClassDeclaration(class) => self.compile_class(class.as_ref().into(), None),
            Declaration::Lexical(lexical) => self.compile_lexical_decl(lexical),
            _ => {}
        }
    }

    /// Compiles a function AST Node into bytecode, and returns its index into
    /// the `functions` array.
    pub(crate) fn function(&mut self, function: FunctionSpec<'_>) -> u32 {
        let (generator, r#async, arrow) = (
            function.kind.is_generator(),
            function.kind.is_async(),
            function.kind.is_arrow(),
        );

        let FunctionSpec {
            name,
            parameters,
            body,
            scopes,
            name_scope,
            linear_span,
            ..
        } = function;

        let name = if let Some(name) = name {
            Some(name.sym().to_js_string(self.interner()))
        } else {
            Some(js_string!())
        };

        let spanned_source_text = SpannedSourceText::new(self.source_text(), linear_span);

        let code = FunctionCompiler::new(spanned_source_text)
            .name(name)
            .generator(generator)
            .r#async(r#async)
            .strict(self.strict())
            .arrow(arrow)
            .in_with(self.in_with)
            .name_scope(name_scope.cloned())
            .source_path(self.source_path.clone())
            .lazy_interner(self.lazy_interner.clone())
            .compile_lazy(
                parameters,
                body,
                self.variable_scope.clone(),
                self.lexical_scope.clone(),
                scopes,
                function.contains_direct_eval,
            );

        self.push_function_to_constants(code)
    }

    /// Compiles a function AST Node into bytecode, setting its corresponding binding or
    /// pushing it to the stack if necessary.
    pub(crate) fn function_with_binding(
        &mut self,
        function: FunctionSpec<'_>,
        node_kind: NodeKind,
        dst: &Register,
    ) {
        let name = function.name;
        let index = self.function(function);
        self.emit_get_function(dst, index);
        match node_kind {
            NodeKind::Declaration => {
                self.emit_binding(
                    BindingOpcode::InitVar,
                    name.expect("function declaration must have a name")
                        .to_js_string(self.interner()),
                    dst,
                );
            }
            NodeKind::Expression => {}
        }
    }

    /// Compile an object method AST Node into bytecode.
    pub(crate) fn object_method(
        &mut self,
        function: FunctionSpec<'_>,
        kind: MethodKind,
    ) -> Register {
        let (generator, r#async, arrow) = (
            function.kind.is_generator(),
            function.kind.is_async(),
            function.kind.is_arrow(),
        );
        let FunctionSpec {
            name,
            parameters,
            body,
            scopes,
            name_scope,
            linear_span,
            ..
        } = function;

        let name = if let Some(name) = name {
            let name = name.sym().to_js_string(self.interner());
            match kind {
                MethodKind::Ordinary => Some(name),
                MethodKind::Get => Some(js_string!(js_str!("get "), &name)),
                MethodKind::Set => Some(js_string!(js_str!("set "), &name)),
            }
        } else {
            Some(js_string!())
        };

        let spanned_source_text = SpannedSourceText::new(self.source_text(), linear_span);

        let code = FunctionCompiler::new(spanned_source_text)
            .name(name)
            .generator(generator)
            .r#async(r#async)
            .strict(self.strict())
            .arrow(arrow)
            .method(true)
            .in_with(self.in_with)
            .name_scope(name_scope.cloned())
            .source_path(self.source_path.clone())
            .lazy_interner(self.lazy_interner.clone())
            .compile_lazy(
                parameters,
                body,
                self.variable_scope.clone(),
                self.lexical_scope.clone(),
                scopes,
                function.contains_direct_eval,
            );

        let index = self.push_function_to_constants(code);
        let dst = self.register_allocator.alloc();
        self.emit_get_function(&dst, index);
        dst
    }

    /// Compile a class method AST Node into bytecode.
    fn method(&mut self, function: FunctionSpec<'_>) -> Register {
        let (generator, r#async, arrow) = (
            function.kind.is_generator(),
            function.kind.is_async(),
            function.kind.is_arrow(),
        );
        let FunctionSpec {
            name,
            parameters,
            body,
            scopes,
            linear_span,
            ..
        } = function;

        let name = if let Some(name) = name {
            Some(name.sym().to_js_string(self.interner()))
        } else {
            Some(js_string!())
        };

        let spanned_source_text = SpannedSourceText::new(self.source_text(), linear_span);

        let code = FunctionCompiler::new(spanned_source_text)
            .name(name)
            .generator(generator)
            .r#async(r#async)
            .strict(true)
            .arrow(arrow)
            .method(true)
            .in_with(self.in_with)
            .name_scope(function.name_scope.cloned())
            .source_path(self.source_path.clone())
            .lazy_interner(self.lazy_interner.clone())
            .compile_lazy(
                parameters,
                body,
                self.variable_scope.clone(),
                self.lexical_scope.clone(),
                scopes,
                function.contains_direct_eval,
            );

        let index = self.push_function_to_constants(code);
        let dst = self.register_allocator.alloc();
        self.emit_get_function(&dst, index);
        dst
    }

    fn call(&mut self, callable: Callable<'_>, dst: CallResultDest<'_>) {
        #[derive(PartialEq)]
        enum CallKind {
            CallEval,
            Call,
            New,
        }

        let (call, mut kind) = match callable {
            Callable::Call(call) => (call, CallKind::Call),
            Callable::New(new) => (new.call(), CallKind::New),
        };

        // Fused `Math.<unary>(x*x + y*y + z*z)` and `Math.<unary>(x)` -> `PropArith`
        // (zero-refcount global+method lookup with exact spec-order fallback on any miss).
        if kind == CallKind::Call
            && !self.in_with
            && call.args().len() == 1
            && let CallResultDest::Register(dst_reg) = dst
            && let Expression::PropertyAccess(PropertyAccess::Simple(simple)) =
                call.function().flatten()
            && let PropertyAccessField::Const(method_ident) = simple.field()
            && let Expression::Identifier(global_ident) = simple.target().flatten()
            && self.interner().resolve_expect(global_ident.sym()).utf8() == Some("Math")
        {
            let global_name = self.resolve_identifier_expect(*global_ident);
            let global_binding = self.lexical_scope.get_identifier_reference(global_name);
            if let BindingKind::Global(bind_idx) = self.get_binding(&global_binding) {
                let arg0 = call.args()[0].flatten();
                let mut sumsq3: Option<(RegisterOperand, RegisterOperand, RegisterOperand)> = None;
                if let Expression::Binary(add2) = arg0
                    && add2.op()
                        == BinaryOp::Arithmetic(
                            boa_ast::expression::operator::binary::ArithmeticOp::Add,
                        )
                    && let Expression::Binary(add1) = add2.lhs().flatten()
                    && add1.op()
                        == BinaryOp::Arithmetic(
                            boa_ast::expression::operator::binary::ArithmeticOp::Add,
                        )
                    && let Expression::Binary(mx) = add1.lhs().flatten()
                    && mx.op()
                        == BinaryOp::Arithmetic(
                            boa_ast::expression::operator::binary::ArithmeticOp::Mul,
                        )
                    && let Expression::Binary(my) = add1.rhs().flatten()
                    && my.op()
                        == BinaryOp::Arithmetic(
                            boa_ast::expression::operator::binary::ArithmeticOp::Mul,
                        )
                    && let Expression::Binary(mz) = add2.rhs().flatten()
                    && mz.op()
                        == BinaryOp::Arithmetic(
                            boa_ast::expression::operator::binary::ArithmeticOp::Mul,
                        )
                    && let Some((_, x1)) = self.try_local_reg(mx.lhs())
                    && let Some((_, x2)) = self.try_local_reg(mx.rhs())
                    && u32::from(x1) == u32::from(x2)
                    && let Some((_, y1)) = self.try_local_reg(my.lhs())
                    && let Some((_, y2)) = self.try_local_reg(my.rhs())
                    && u32::from(y1) == u32::from(y2)
                    && let Some((_, z1)) = self.try_local_reg(mz.lhs())
                    && let Some((_, z2)) = self.try_local_reg(mz.rhs())
                    && u32::from(z1) == u32::from(z2)
                {
                    sumsq3 = Some((x1, y1, z1));
                }

                if let Some((rx, ry, rz)) = sumsq3 {
                    let mut compiler = self.position_guard(call);
                    let global_ic = compiler.ic.len() as u32;
                    let gname = compiler.bindings[bind_idx as usize].name().clone();
                    compiler.ic.push(InlineCache::new(gname));
                    let prop_ic = compiler.push_ic_for_sym(method_ident.sym());
                    compiler.bytecode.emit_prop_arith(
                        crate::vm::opcode::PropArith::KIND_CALL_GLOBAL_SUMSQ3,
                        dst_reg.variable(),
                        rx,
                        global_ic.into(),
                        ry,
                        prop_ic.into(),
                        rz,
                        RegisterOperand::from(bind_idx),
                    );
                    return;
                }
                if let Some((_, a_op)) = self.try_local_reg(arg0) {
                    let mut compiler = self.position_guard(call);
                    let global_ic = compiler.ic.len() as u32;
                    let gname = compiler.bindings[bind_idx as usize].name().clone();
                    compiler.ic.push(InlineCache::new(gname));
                    let prop_ic = compiler.push_ic_for_sym(method_ident.sym());
                    let zero = RegisterOperand::from(0u32);
                    compiler.bytecode.emit_prop_arith(
                        crate::vm::opcode::PropArith::KIND_CALL_GLOBAL_1,
                        dst_reg.variable(),
                        zero,
                        global_ic.into(),
                        zero,
                        prop_ic.into(),
                        a_op,
                        RegisterOperand::from(bind_idx),
                    );
                    return;
                }
            }
        }

        // Direct register-based method calls for 0..=2 side-effect-free arguments
        // (`this.p.m()`, `this.p.m(a)`, `this.m(...)`, `obj.m(...)`).
        if kind == CallKind::Call
            && call.args().len() <= 2
            && let Expression::PropertyAccess(PropertyAccess::Simple(simple)) =
                call.function().flatten()
            && let PropertyAccessField::Const(ident) = simple.field()
            && call.args().iter().all(|a| {
                !matches!(a, Expression::Spread(_))
                    && (self.is_pure_local_or_literal(a)
                        || (matches!(a.flatten(), Expression::This(_))
                            && !self
                                .code_block_flags
                                .contains(CodeBlockFlags::IS_DERIVED_CONSTRUCTOR)))
            })
        {
            let sym = ident.sym();
            let args = call.args();
            let target_expr = simple.target();
            let mut compiler = self.position_guard(call);
            let (dst_op, stack_tmp) = match dst {
                CallResultDest::Register(dst_reg) => (dst_reg.variable(), None),
                CallResultDest::Discard => (RegisterOperand::new(u32::MAX), None),
                CallResultDest::Stack => {
                    let tmp = compiler.register_allocator.alloc();
                    (tmp.variable(), Some(tmp))
                }
            };

            if matches!(target_expr.flatten(), Expression::This(_)) {
                match args.len() {
                    0 => compiler.emit_call_this_method_0(dst_op, sym),
                    1 => {
                        compiler.compile_expr_operand(&args[0], |compiler, a0| {
                            compiler.emit_call_this_method_1(dst_op, sym, a0);
                        });
                    }
                    _ => {
                        compiler.compile_expr_operand(&args[0], |compiler, a0| {
                            compiler.compile_expr_operand(&args[1], |compiler, a1| {
                                compiler.emit_call_this_method_2(dst_op, sym, a0, a1);
                            });
                        });
                    }
                }
            } else if args.len() <= 1
                && let Expression::PropertyAccess(PropertyAccess::Simple(inner)) =
                    target_expr.flatten()
                && let PropertyAccessField::Const(prop_ident) = inner.field()
                && matches!(inner.target().flatten(), Expression::This(_))
            {
                let prop_sym = prop_ident.sym();
                if args.is_empty() {
                    compiler.emit_call_this_prop_method_0(dst_op, prop_sym, sym);
                } else {
                    compiler.compile_expr_operand(&args[0], |compiler, a0| {
                        compiler.emit_call_this_prop_method_1(dst_op, prop_sym, sym, a0);
                    });
                }
            } else {
                match args.len() {
                    0 => {
                        compiler.compile_expr_operand(target_expr, |compiler, this_op| {
                            compiler.emit_call_method_0(dst_op, this_op, sym);
                        });
                    }
                    1 => {
                        compiler.compile_expr_operand(target_expr, |compiler, this_op| {
                            compiler.compile_expr_operand(&args[0], |compiler, a0| {
                                compiler.emit_call_method_1(dst_op, this_op, sym, a0);
                            });
                        });
                    }
                    _ => {
                        compiler.compile_expr_operand(target_expr, |compiler, this_op| {
                            compiler.compile_expr_operand(&args[0], |compiler, a0| {
                                compiler.compile_expr_operand(&args[1], |compiler, a1| {
                                    compiler.emit_call_method_2(dst_op, this_op, sym, a0, a1);
                                });
                            });
                        });
                    }
                }
            }

            if let Some(tmp) = stack_tmp {
                compiler.push_from_register(&tmp);
                compiler.register_allocator.dealloc(tmp);
            }
            return;
        }

        match call.function().flatten() {
            Expression::PropertyAccess(access) if kind == CallKind::Call => {
                if let PropertyAccess::Simple(simple) = access
                    && let PropertyAccessField::Const(ident) = simple.field()
                {
                    let sym = ident.sym();
                    if matches!(simple.target().flatten(), Expression::This(_)) {
                        self.emit_push_this_method_by_name(sym);
                    } else {
                        self.compile_expr_operand(simple.target(), |compiler, this_op| {
                            compiler.emit_push_method_by_name(this_op, sym);
                        });
                    }
                } else {
                    let this = self.register_allocator.alloc();
                    let dst = self.register_allocator.alloc();
                    self.compile_access_preserve_this(access, &this, &dst);
                    self.push_from_register(&this);
                    self.push_from_register(&dst);
                    self.register_allocator.dealloc(this);
                    self.register_allocator.dealloc(dst);
                }
            }
            Expression::Optional(opt) if kind == CallKind::Call => {
                let this = self.register_allocator.alloc();
                let dst = self.register_allocator.alloc();
                self.compile_optional_preserve_this(opt, &this, &dst);
                self.push_from_register(&this);
                self.push_from_register(&dst);
                self.register_allocator.dealloc(this);
                self.register_allocator.dealloc(dst);
            }
            expr if kind == CallKind::Call => {
                if let Expression::Identifier(ident) = expr {
                    if ident.sym() == Sym::EVAL {
                        kind = CallKind::CallEval;
                    }

                    if self.in_with {
                        let name = self.resolve_identifier_expect(*ident);
                        let binding = self.lexical_scope.get_identifier_reference(name);
                        let index = self.get_binding(&binding);
                        let index = match index {
                            BindingKind::Global(index) | BindingKind::Stack(index) => index,
                            BindingKind::Local(_) => {
                                unreachable!("with binding cannot be local")
                            }
                        };
                        let value = self.register_allocator.alloc();
                        self.bytecode
                            .emit_this_for_object_environment_name(value.variable(), index.into());
                        self.push_from_register(&value);
                        self.register_allocator.dealloc(value);
                        self.compile_expr_to_stack(expr);
                    } else if kind == CallKind::Call {
                        let name = self.resolve_identifier_expect(*ident);
                        let binding = self.lexical_scope.get_identifier_reference(name);
                        let binding_kind = self.get_binding(&binding);
                        if let BindingKind::Global(index) = binding_kind {
                            let ic_index = self.ic.len() as u32;
                            let name = self.bindings[index as usize].name().clone();
                            self.ic.push(InlineCache::new(name));
                            self.bytecode
                                .emit_push_global_func(index.into(), ic_index.into());
                        } else {
                            self.push_from_register(&CallFrame::undefined_register());
                            self.compile_expr_to_stack(expr);
                        }
                    } else {
                        self.push_from_register(&CallFrame::undefined_register());
                        self.compile_expr_to_stack(expr);
                    }
                } else {
                    self.push_from_register(&CallFrame::undefined_register());
                    self.compile_expr_to_stack(expr);
                }
            }
            expr => {
                if kind == CallKind::New
                    && !self.in_with
                    && let Expression::Identifier(ident) = expr
                {
                    let name = self.resolve_identifier_expect(*ident);
                    let binding = self.lexical_scope.get_identifier_reference(name);
                    if let BindingKind::Global(index) = self.get_binding(&binding) {
                        let ic_index = self.ic.len() as u32;
                        let name = self.bindings[index as usize].name().clone();
                        self.ic.push(InlineCache::new(name));
                        self.bytecode
                            .emit_push_global_func(index.into(), ic_index.into());
                    } else {
                        let value = self.register_allocator.alloc();
                        self.compile_expr(expr, &value);
                        self.push_from_register(&CallFrame::undefined_register());
                        self.push_from_register(&value);
                        self.register_allocator.dealloc(value);
                    }
                } else {
                    let value = self.register_allocator.alloc();
                    self.compile_expr(expr, &value);
                    self.push_from_register(&CallFrame::undefined_register());
                    self.push_from_register(&value);
                    self.register_allocator.dealloc(value);
                }
            }
        }

        let mut compiler = self.position_guard(call);

        let contains_spread = call
            .args()
            .iter()
            .any(|arg| matches!(arg, Expression::Spread(_)));

        if contains_spread {
            let array = compiler.register_allocator.alloc();
            let array_op = array.variable();

            compiler.bytecode.emit_store_new_array(array_op);

            for arg in call.args() {
                if let Expression::Spread(spread) = arg {
                    let value = compiler.register_allocator.alloc();
                    compiler.compile_expr(spread.target(), &value);
                    compiler.bytecode.emit_get_iterator(value.variable());
                    compiler.bytecode.emit_push_iterator_to_array(array_op);
                    compiler.register_allocator.dealloc(value);
                } else {
                    compiler.compile_expr_operand(arg, |this, op| {
                        this.bytecode.emit_push_value_to_array(op, array_op);
                    });
                }
            }

            compiler.push_from_register(&array);
            compiler.register_allocator.dealloc(array);
        } else {
            for arg in call.args() {
                compiler.compile_expr_to_stack(arg);
            }
        }

        match kind {
            CallKind::CallEval => {
                let scope_index = compiler.constants.len() as u32;
                let lexical_scope = compiler.lexical_scope.clone();
                compiler.constants.push(Constant::Scope(lexical_scope));
                if contains_spread {
                    compiler.bytecode.emit_call_eval_spread(scope_index.into());
                } else {
                    compiler
                        .bytecode
                        .emit_call_eval((call.args().len() as u32).into(), scope_index.into());
                }
            }
            CallKind::Call if contains_spread => compiler.bytecode.emit_call_spread(),
            CallKind::Call => {
                compiler
                    .bytecode
                    .emit_call((call.args().len() as u32).into());
            }
            CallKind::New if contains_spread => compiler.bytecode.emit_new_spread(),
            CallKind::New => compiler
                .bytecode
                .emit_new((call.args().len() as u32).into()),
        }
        match dst {
            CallResultDest::Register(dst) => compiler.pop_into_register(dst),
            CallResultDest::Discard => compiler.bytecode.emit_pop(),
            CallResultDest::Stack => {} // leave result on stack
        }
    }

    /// Finish compiling code with the [`ByteCompiler`] and return the generated [`CodeBlock`].
    #[inline]
    #[must_use]
    #[allow(clippy::missing_const_for_fn)]
    pub fn finish(mut self) -> CodeBlock {
        // Push return at the end of the function compilation.
        if let Some(async_handler) = self.async_handler {
            self.patch_handler(async_handler);
        }
        self.r#return(false);

        let final_bytecode_len = self.next_opcode_location();

        let mapped_arguments_binding_indices = if self.emitted_mapped_arguments_object_opcode {
            MappedArguments::binding_indices(&self.params, &self.parameter_scope, self.interner)
        } else {
            ThinVec::default()
        };

        let register_count = self.register_allocator.finish();

        let source_map_entries = self.source_map_builder.build(final_bytecode_len.as_u32());

        let mut bytecode = self.bytecode.into_bytecode();
        let bindings = self.bindings.into_boxed_slice();
        let ic = self.ic.into_boxed_slice();
        let ext_bytes = CodeBlock::estimate_external_bytes(
            bytecode.bytes.len(),
            self.constants.len(),
            bindings.len(),
            self.handlers.len(),
            ic.len(),
            false,
        );

        let (
            simple_param_count,
            simple_param_regs,
            mut leaf_fast_path,
            branch_affine,
            filter_push,
            guard_pair_bind,
            int_expr,
            leaf_ctor,
        ) = {
            use crate::vm::{
                LeafFastPath,
                opcode::{InstructionIterator, Opcode},
            };
            let bytes = &bytecode.bytes;
            let read_u32_at = |off: usize| -> u32 {
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            };

            let mut param_count: u8 = 0;
            let mut param_regs = [0u8; 8];
            if !self.emitted_mapped_arguments_object_opcode
                && !self.params.has_rest_parameter()
                && !self.params.has_expressions()
                && !self.code_block_flags.intersects(
                    CodeBlockFlags::SLOW_CALL_MASK
                        | CodeBlockFlags::IS_GENERATOR
                        | CodeBlockFlags::IS_ASYNC,
                )
            {
                let mut pc = 0usize;
                while (param_count as usize) < 8
                    && pc + 9 <= bytes.len()
                    && bytes[pc] == Opcode::GetArgument as u8
                {
                    let idx = read_u32_at(pc + 1);
                    let dst = read_u32_at(pc + 5);
                    if idx != u32::from(param_count)
                        || dst >= register_count
                        || dst > u32::from(u8::MAX)
                        || param_regs[..param_count as usize].contains(&(dst as u8))
                    {
                        break;
                    }
                    param_regs[param_count as usize] = dst as u8;
                    param_count += 1;
                    pc += 9;
                }
                if param_count > 0 {
                    // Verify no instruction after the leading prefix accesses the argument slots.
                    let mut iter = InstructionIterator::new(&bytecode);
                    while let Some((inst_pc, op, _)) = iter.next() {
                        if inst_pc < pc {
                            continue;
                        }
                        if matches!(
                            op,
                            Opcode::GetArgument
                                | Opcode::CreateMappedArgumentsObject
                                | Opcode::CreateUnmappedArgumentsObject
                                | Opcode::RestParameterInit
                        ) {
                            param_count = 0;
                            break;
                        }
                    }
                }
            }

            let entry_pc = (param_count as usize) * 9;
            let leaf = if self.handlers.is_empty()
                && !self.code_block_flags.intersects(
                    CodeBlockFlags::SLOW_CALL_MASK
                        | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                        | CodeBlockFlags::IS_GENERATOR
                        | CodeBlockFlags::IS_ASYNC,
                ) {
                let rem = &bytes[entry_pc..];
                if rem.len() >= 10
                    && rem[0] == Opcode::StoreFalse as u8
                    && rem[5] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                {
                    LeafFastPath::ReturnBool(false)
                } else if rem.len() >= 10
                    && rem[0] == Opcode::StoreTrue as u8
                    && rem[5] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                {
                    LeafFastPath::ReturnBool(true)
                } else if rem.len() >= 10
                    && rem[0] == Opcode::StoreNull as u8
                    && rem[5] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                {
                    LeafFastPath::ReturnNull
                } else if rem.len() >= 10
                    && rem[0] == Opcode::StoreUndefined as u8
                    && rem[5] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                {
                    LeafFastPath::ReturnUndefined
                } else if rem.len() >= 10
                    && rem[0] == Opcode::StoreZero as u8
                    && rem[5] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                {
                    LeafFastPath::ReturnI32(0)
                } else if rem.len() >= 10
                    && rem[0] == Opcode::StoreOne as u8
                    && rem[5] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                {
                    LeafFastPath::ReturnI32(1)
                } else if rem.len() >= 11
                    && rem[0] == Opcode::StoreInt8 as u8
                    && rem[6] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 7)
                {
                    LeafFastPath::ReturnI32(i32::from(rem[5] as i8))
                } else if rem.len() >= 14
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 10)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ReturnThisProp(read_u32_at(entry_pc + 5))
                } else if rem.len() >= 27
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::GetLengthProperty as u8
                    && rem[22] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 23)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ReturnThisPropLength(read_u32_at(entry_pc + 5))
                } else if param_count == 1
                    && rem.len() >= 35
                    && rem[0] == Opcode::PropArith as u8
                    && rem[1] == crate::vm::opcode::PropArith::KIND_THIS_PROP_BY_VAL
                    && rem[30] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 22) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 2) == read_u32_at(entry_pc + 31)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ReturnThisPropAt(read_u32_at(entry_pc + 10))
                } else if param_count == 1
                    && rem.len() >= 31
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::GetPropertyByValue as u8
                    && rem[26] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 14) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 18)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 22)
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 27)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ReturnThisPropAt(read_u32_at(entry_pc + 5))
                } else if rem.len() >= 16
                    && (rem[0] == Opcode::StoreFalse as u8 || rem[0] == Opcode::StoreTrue as u8)
                    && rem[5] == Opcode::SetThisPropertyByName as u8
                    && rem[14] == Opcode::CheckReturn as u8
                    && rem[15] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::SetThisPropBool(
                        read_u32_at(entry_pc + 10),
                        rem[0] == Opcode::StoreTrue as u8,
                    )
                } else if rem.len() >= 16
                    && (rem[0] == Opcode::StoreZero as u8 || rem[0] == Opcode::StoreOne as u8)
                    && rem[5] == Opcode::SetThisPropertyByName as u8
                    && rem[14] == Opcode::CheckReturn as u8
                    && rem[15] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 6)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::SetThisPropI32(
                        read_u32_at(entry_pc + 10),
                        i32::from(rem[0] == Opcode::StoreOne as u8),
                    )
                } else if rem.len() >= 17
                    && rem[0] == Opcode::StoreInt8 as u8
                    && rem[6] == Opcode::SetThisPropertyByName as u8
                    && rem[15] == Opcode::CheckReturn as u8
                    && rem[16] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 7)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::SetThisPropI32(
                        read_u32_at(entry_pc + 11),
                        i32::from(rem[5] as i8),
                    )
                } else if param_count == 1
                    && rem.len() >= 11
                    && rem[0] == Opcode::SetThisPropertyByName as u8
                    && rem[9] == Opcode::CheckReturn as u8
                    && rem[10] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == u32::from(param_regs[0])
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::SetThisPropArg0(read_u32_at(entry_pc + 5))
                } else if param_count == 2
                    && rem.len() >= 18
                    && rem[0] == Opcode::Sub as u8
                    && rem[13] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && read_u32_at(entry_pc + 5) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 9) == u32::from(param_regs[1])
                {
                    LeafFastPath::SubArgs { reversed: false }
                } else if param_count == 2
                    && rem.len() >= 18
                    && rem[0] == Opcode::Sub as u8
                    && rem[13] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && read_u32_at(entry_pc + 5) == u32::from(param_regs[1])
                    && read_u32_at(entry_pc + 9) == u32::from(param_regs[0])
                {
                    LeafFastPath::SubArgs { reversed: true }
                } else if param_count == 1
                    && rem.len() >= 19
                    && rem[0] == Opcode::CallThisPropMethod1 as u8
                    && rem[17] == Opcode::CheckReturn as u8
                    && rem[18] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 13) == u32::from(param_regs[0])
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ThisPropArrayPush(
                        read_u32_at(entry_pc + 5),
                        read_u32_at(entry_pc + 9),
                    )
                } else if param_count == 1
                    && rem.len() >= 28
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::CallMethod1 as u8
                    && rem[26] == Opcode::CheckReturn as u8
                    && rem[27] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && read_u32_at(entry_pc + 22) == u32::from(param_regs[0])
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ThisPropArrayPush(
                        read_u32_at(entry_pc + 5),
                        read_u32_at(entry_pc + 18),
                    )
                } else if rem.len() >= 18
                    && rem[0] == Opcode::CallThisPropMethod0 as u8
                    && rem[13] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ThisPropArrayPop(
                        read_u32_at(entry_pc + 5),
                        read_u32_at(entry_pc + 9),
                    )
                } else if rem.len() >= 33
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::PushMethodByName as u8
                    && rem[18] == Opcode::Call as u8
                    && read_u32_at(entry_pc + 19) == 0
                    && rem[23] == Opcode::PopIntoRegister as u8
                    && rem[28] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 10)
                    && read_u32_at(entry_pc + 24) == read_u32_at(entry_pc + 29)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::ThisPropArrayPop(
                        read_u32_at(entry_pc + 5),
                        read_u32_at(entry_pc + 14),
                    )
                } else if param_count == 1
                    && rem.len() >= 22
                    && rem[0] == Opcode::CallThisPropMethod1 as u8
                    && rem[17] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 18)
                    && read_u32_at(entry_pc + 13) == u32::from(param_regs[0])
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(method_ic) = u16::try_from(read_u32_at(entry_pc + 9))
                {
                    LeafFastPath::ForwardThisPropCall1 { prop_ic, method_ic }
                } else if rem.len() >= 46
                    && rem[0] == Opcode::CallThisMethod0 as u8
                    && rem[9] == Opcode::CallThisMethod0 as u8
                    && rem[18] == Opcode::GetPropertyByName as u8
                    && rem[31] == Opcode::SetPropertyByName as u8
                    && rem[44] == Opcode::CheckReturn as u8
                    && rem[45] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) != u32::MAX
                    && read_u32_at(entry_pc + 10) != u32::MAX
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 23)
                    && read_u32_at(entry_pc + 19) == read_u32_at(entry_pc + 32)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 36)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(dst_m_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(src_m_ic) = u16::try_from(read_u32_at(entry_pc + 14))
                    && let Ok(src_p_ic) = u16::try_from(read_u32_at(entry_pc + 27))
                    && let Ok(dst_p_ic) = u16::try_from(read_u32_at(entry_pc + 40))
                {
                    LeafFastPath::CopyThisMethodPropToThisMethodProp {
                        dst_m_ic,
                        src_m_ic,
                        src_p_ic,
                        dst_p_ic,
                    }
                } else if param_count == 1
                    && rem.len() >= 24
                    && rem[0] == Opcode::CallThisMethod0 as u8
                    && rem[9] == Opcode::SetPropertyByName as u8
                    && rem[22] == Opcode::CheckReturn as u8
                    && rem[23] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) != u32::MAX
                    && read_u32_at(entry_pc + 10) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(method_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                {
                    LeafFastPath::SetThisMethodPropArg0 { method_ic, prop_ic }
                } else if param_count == 2
                    && rem.len() >= 54
                    && rem[0] == Opcode::CallThisMethod2 as u8
                    && rem[17] == Opcode::JumpIfFalse as u8
                    && rem[26] == Opcode::Move as u8
                    && rem[35] == Opcode::Jump as u8
                    && rem[40] == Opcode::Move as u8
                    && rem[49] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) != u32::MAX
                    && read_u32_at(entry_pc + 9) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 13) == u32::from(param_regs[1])
                    && read_u32_at(entry_pc + 18) == (entry_pc + 40) as u32
                    && read_u32_at(entry_pc + 22) == read_u32_at(entry_pc + 1)
                    && read_u32_at(entry_pc + 31) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 36) == (entry_pc + 49) as u32
                    && read_u32_at(entry_pc + 45) == u32::from(param_regs[1])
                    && read_u32_at(entry_pc + 27) == read_u32_at(entry_pc + 41)
                    && read_u32_at(entry_pc + 27) == read_u32_at(entry_pc + 50)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(method_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                {
                    LeafFastPath::SelectArgByThisMethod2 { method_ic }
                } else if rem.len() >= 27
                    && rem[0] == Opcode::CallThisPropMethod0 as u8
                    && rem[13] == Opcode::GetThisPropertyByName as u8
                    && rem[22] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == u32::MAX
                    && read_u32_at(entry_pc + 14) == read_u32_at(entry_pc + 23)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(method_ic) = u16::try_from(read_u32_at(entry_pc + 9))
                    && let Ok(ret_prop_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                {
                    LeafFastPath::CallThisProp0ReturnThisProp {
                        prop_ic,
                        method_ic,
                        ret_prop_ic,
                    }
                } else if rem.len() >= 37
                    && rem[0] == Opcode::UpdateThisPropI8 as u8
                    && rem[5] == 1
                    && rem[6] == Opcode::CallThisPropMethod0 as u8
                    && rem[19] == Opcode::GetThisProperty2 as u8
                    && rem[32] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 7) == u32::MAX
                    && read_u32_at(entry_pc + 20) == read_u32_at(entry_pc + 33)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(inc_ic) = u16::try_from(read_u32_at(entry_pc + 1))
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 11))
                    && let Ok(method_ic) = u16::try_from(read_u32_at(entry_pc + 15))
                    && let Ok(ret_ic1) = u16::try_from(read_u32_at(entry_pc + 24))
                    && let Ok(ret_ic2) = u16::try_from(read_u32_at(entry_pc + 28))
                {
                    LeafFastPath::IncThisPropCallThisProp0ReturnThisProp2 {
                        inc_get_ic: inc_ic,
                        inc_set_ic: inc_ic,
                        prop_ic,
                        method_ic,
                        ret_ic1,
                        ret_ic2,
                    }
                } else if rem.len() >= 41
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::Inc as u8
                    && rem[18] == Opcode::SetThisPropertyByName as u8
                    && rem[27] == Opcode::Move as u8
                    && rem[36] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 19)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 28)
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 32)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 37)
                    && self.this_mode != ThisMode::Lexical
                {
                    LeafFastPath::IncThisProp(read_u32_at(entry_pc + 5), read_u32_at(entry_pc + 23))
                } else if rem.len() >= 24
                    && rem[0] == Opcode::GetNameGlobal as u8
                    && rem[13] == Opcode::SetThisPropertyByName as u8
                    && rem[22] == Opcode::CheckReturn as u8
                    && rem[23] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 14)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(global_ic) = u16::try_from(read_u32_at(entry_pc + 9))
                    && let Ok(set_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                {
                    LeafFastPath::SetThisPropGlobal {
                        bind_idx,
                        global_ic,
                        set_ic,
                    }
                } else if rem.len() >= 46
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::GetNameGlobal as u8
                    && (rem[22] == Opcode::BitOr as u8 || rem[22] == Opcode::BitAnd as u8)
                    && rem[35] == Opcode::SetThisPropertyByName as u8
                    && rem[44] == Opcode::CheckReturn as u8
                    && rem[45] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 27)
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 31)
                    && read_u32_at(entry_pc + 23) == read_u32_at(entry_pc + 36)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(get_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 14))
                    && let Ok(global_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                    && let Ok(set_ic) = u16::try_from(read_u32_at(entry_pc + 40))
                {
                    LeafFastPath::BitOpThisPropGlobal {
                        get_ic,
                        bind_idx,
                        global_ic,
                        set_ic,
                        is_and: rem[22] == Opcode::BitAnd as u8,
                    }
                } else if rem.len() >= 102
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::GetNameGlobal as u8
                    && rem[22] == Opcode::BitAnd as u8
                    && rem[35] == Opcode::StoreZero as u8
                    && rem[40] == Opcode::NotEq as u8
                    && rem[53] == Opcode::LogicalOr as u8
                    && rem[62] == Opcode::GetThisPropertyByName as u8
                    && rem[71] == Opcode::GetNameGlobal as u8
                    && rem[84] == Opcode::Eq as u8
                    && rem[97] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 27)
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 31)
                    && read_u32_at(entry_pc + 23) == read_u32_at(entry_pc + 45)
                    && read_u32_at(entry_pc + 36) == read_u32_at(entry_pc + 49)
                    && read_u32_at(entry_pc + 41) == read_u32_at(entry_pc + 58)
                    && read_u32_at(entry_pc + 54) == (entry_pc + 97) as u32
                    && read_u32_at(entry_pc + 63) == read_u32_at(entry_pc + 89)
                    && read_u32_at(entry_pc + 72) == read_u32_at(entry_pc + 93)
                    && read_u32_at(entry_pc + 85) == read_u32_at(entry_pc + 41)
                    && read_u32_at(entry_pc + 98) == read_u32_at(entry_pc + 41)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(get_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(get_ic2) = usize::try_from(read_u32_at(entry_pc + 67))
                    && ic[usize::from(get_ic)].name == ic[get_ic2].name
                    && let Ok(mask_bind) = u16::try_from(read_u32_at(entry_pc + 14))
                    && let Ok(mask_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                    && let Ok(eq_bind) = u16::try_from(read_u32_at(entry_pc + 76))
                    && let Ok(eq_ic) = u16::try_from(read_u32_at(entry_pc + 80))
                {
                    LeafFastPath::BitTestOrEqThisPropGlobals {
                        get_ic,
                        mask_bind,
                        mask_ic,
                        eq_bind,
                        eq_ic,
                    }
                } else if param_count == 1
                    && rem.len() >= 38
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::PushMethodByName as u8
                    && rem[18] == Opcode::PushFromRegister as u8
                    && rem[23] == Opcode::Call as u8
                    && read_u32_at(entry_pc + 24) == 1
                    && rem[28] == Opcode::PopIntoRegister as u8
                    && rem[33] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 10)
                    && read_u32_at(entry_pc + 19) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 29) == read_u32_at(entry_pc + 34)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(method_ic) = u16::try_from(read_u32_at(entry_pc + 14))
                {
                    LeafFastPath::ForwardThisPropCall1 { prop_ic, method_ic }
                } else if param_count == 2
                    && rem.len() >= 44
                    && rem[0] == Opcode::GetPropertyByName as u8
                    && rem[13] == Opcode::GetPropertyByName as u8
                    && matches!(
                        rem[26],
                        op if op == Opcode::LessThan as u8
                            || op == Opcode::GreaterThan as u8
                            || op == Opcode::LessThanOrEq as u8
                            || op == Opcode::GreaterThanOrEq as u8
                    )
                    && rem[39] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 5) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 18) == u32::from(param_regs[1])
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 31)
                    && read_u32_at(entry_pc + 14) == read_u32_at(entry_pc + 35)
                    && read_u32_at(entry_pc + 27) == read_u32_at(entry_pc + 40)
                    && let Ok(prop_ic0) = u16::try_from(read_u32_at(entry_pc + 9))
                    && let Ok(prop_ic1) = u16::try_from(read_u32_at(entry_pc + 22))
                {
                    let op = if rem[26] == Opcode::LessThan as u8 {
                        0
                    } else if rem[26] == Opcode::GreaterThan as u8 {
                        1
                    } else if rem[26] == Opcode::LessThanOrEq as u8 {
                        2
                    } else {
                        3
                    };
                    LeafFastPath::CompareArgsProp {
                        prop_ic0,
                        prop_ic1,
                        op,
                    }
                } else if rem.len() >= 53
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::GetNameGlobal as u8
                    && rem[22] == Opcode::GetPropertyByName as u8
                    && rem[35] == Opcode::NotEq as u8
                    && rem[48] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 27)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 40)
                    && read_u32_at(entry_pc + 23) == read_u32_at(entry_pc + 44)
                    && read_u32_at(entry_pc + 36) == read_u32_at(entry_pc + 49)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(this_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 14))
                    && let Ok(global_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 31))
                {
                    LeafFastPath::ThisPropNotEqGlobalProp {
                        this_ic,
                        bind_idx,
                        global_ic,
                        prop_ic,
                    }
                } else if rem.len() >= 37
                    && rem[0] == Opcode::GetNameGlobal as u8
                    && rem[13] == Opcode::GetPropertyByName as u8
                    && rem[26] == Opcode::SetThisPropertyByName as u8
                    && rem[35] == Opcode::CheckReturn as u8
                    && rem[36] == Opcode::Return as u8
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 18)
                    && read_u32_at(entry_pc + 14) == read_u32_at(entry_pc + 27)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(global_ic) = u16::try_from(read_u32_at(entry_pc + 9))
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 22))
                    && let Ok(set_ic) = u16::try_from(read_u32_at(entry_pc + 31))
                {
                    LeafFastPath::SetThisPropGlobalProp {
                        bind_idx,
                        global_ic,
                        prop_ic,
                        set_ic,
                    }
                } else if rem.len() >= 76
                    && rem[0] == Opcode::GetThisPropertyByName as u8
                    && rem[9] == Opcode::GetNameGlobal as u8
                    && rem[22] == Opcode::GetPropertyByName as u8
                    && rem[35] == Opcode::JumpIfNotLooseEq as u8
                    && rem[48] == Opcode::GetThisPropertyByName as u8
                    && rem[57] == Opcode::Jump as u8
                    && rem[62] == Opcode::GetThisPropertyByName as u8
                    && rem[71] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 10) == read_u32_at(entry_pc + 27)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 40)
                    && read_u32_at(entry_pc + 23) == read_u32_at(entry_pc + 44)
                    && read_u32_at(entry_pc + 36) == (entry_pc + 62) as u32
                    && read_u32_at(entry_pc + 58) == (entry_pc + 71) as u32
                    && read_u32_at(entry_pc + 49) == read_u32_at(entry_pc + 63)
                    && read_u32_at(entry_pc + 49) == read_u32_at(entry_pc + 72)
                    && self.this_mode != ThisMode::Lexical
                    && let Ok(this_ic) = u16::try_from(read_u32_at(entry_pc + 5))
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 14))
                    && let Ok(global_ic) = u16::try_from(read_u32_at(entry_pc + 18))
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 31))
                    && let Ok(true_ic) = u16::try_from(read_u32_at(entry_pc + 53))
                    && let Ok(false_ic) = u16::try_from(read_u32_at(entry_pc + 67))
                {
                    LeafFastPath::TernaryThisPropEqGlobalProp {
                        this_ic,
                        bind_idx,
                        global_ic,
                        prop_ic,
                        true_ic,
                        false_ic,
                    }
                } else if rem.len() >= 2
                    && rem[0] == Opcode::CheckReturn as u8
                    && rem[1] == Opcode::Return as u8
                {
                    LeafFastPath::ReturnUndefined
                } else if param_count == 1
                    && rem.len() >= 70
                    && rem[0] == Opcode::GetNameGlobal as u8
                    && rem[13] == Opcode::GetPropertyByName as u8
                    && rem[26] == Opcode::GetPropertyByName as u8
                    && (rem[39] == Opcode::CallMethod1 as u8
                        || rem[39] == Opcode::CallMethod1Take as u8)
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 18)
                    && read_u32_at(entry_pc + 14) == read_u32_at(entry_pc + 31)
                    && read_u32_at(entry_pc + 27) == read_u32_at(entry_pc + 44)
                    && read_u32_at(entry_pc + 52) == u32::from(param_regs[0])
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 5))
                    && bindings[usize::from(bind_idx)].is_global()
                    && let Ok(global_ic) = u16::try_from(read_u32_at(entry_pc + 9))
                    && ic[usize::from(global_ic)].name == crate::js_str!("Object")
                    && ic[read_u32_at(entry_pc + 22) as usize].name == crate::js_str!("prototype")
                    && ic[read_u32_at(entry_pc + 35) as usize].name == crate::js_str!("toString")
                    && ic[read_u32_at(entry_pc + 48) as usize].name == crate::js_str!("call")
                    && let Some((r_start, start, off1)) = {
                        let o = entry_pc + 56;
                        if o + 5 <= bytes.len() && bytes[o] == Opcode::StoreZero as u8 {
                            Some((read_u32_at(o + 1), 0i8, o + 5))
                        } else if o + 5 <= bytes.len() && bytes[o] == Opcode::StoreOne as u8 {
                            Some((read_u32_at(o + 1), 1i8, o + 5))
                        } else if o + 6 <= bytes.len() && bytes[o] == Opcode::StoreInt8 as u8 {
                            Some((read_u32_at(o + 1), bytes[o + 5] as i8, o + 6))
                        } else {
                            None
                        }
                    }
                    && let Some((r_end, end, off2)) = {
                        if off1 + 5 <= bytes.len() && bytes[off1] == Opcode::StoreZero as u8 {
                            Some((read_u32_at(off1 + 1), 0i8, off1 + 5))
                        } else if off1 + 5 <= bytes.len() && bytes[off1] == Opcode::StoreOne as u8 {
                            Some((read_u32_at(off1 + 1), 1i8, off1 + 5))
                        } else if off1 + 6 <= bytes.len() && bytes[off1] == Opcode::StoreInt8 as u8
                        {
                            Some((read_u32_at(off1 + 1), bytes[off1 + 5] as i8, off1 + 6))
                        } else {
                            None
                        }
                    }
                    && off2 + 26 <= bytes.len()
                    && bytes[off2] == Opcode::CallMethod2 as u8
                    && bytes[off2 + 21] == Opcode::ReturnValue as u8
                    && read_u32_at(off2 + 5) == read_u32_at(entry_pc + 40)
                    && ic[read_u32_at(off2 + 9) as usize].name == crate::js_str!("slice")
                    && read_u32_at(off2 + 13) == r_start
                    && read_u32_at(off2 + 17) == r_end
                    && read_u32_at(off2 + 1) == read_u32_at(off2 + 22)
                {
                    LeafFastPath::ObjectToStringSlice {
                        bind_idx,
                        global_ic,
                        start,
                        end,
                    }
                } else if param_count == 1
                    && rem.len() >= 27
                    && rem[0] == Opcode::GetPropertyByName as u8
                    && rem[13] == Opcode::LogicalOr as u8
                    && read_u32_at(entry_pc + 5) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 18)
                    && let Ok(prop_ic) = u16::try_from(read_u32_at(entry_pc + 9))
                    && {
                        let target = read_u32_at(entry_pc + 14) as usize;
                        let r_tmp = read_u32_at(entry_pc + 1);
                        let direct_ret = target + 5 <= bytes.len()
                            && bytes[target] == Opcode::ReturnValue as u8
                            && read_u32_at(target + 1) == r_tmp;
                        let reload_ret = target + 18 <= bytes.len()
                            && bytes[target] == Opcode::GetPropertyByName as u8
                            && bytes[target + 13] == Opcode::ReturnValue as u8
                            && read_u32_at(target + 5) == u32::from(param_regs[0])
                            && read_u32_at(target + 1) == read_u32_at(target + 14)
                            && ic[read_u32_at(target + 9) as usize].name
                                == ic[usize::from(prop_ic)].name;
                        direct_ret || reload_ret
                    }
                {
                    LeafFastPath::ReturnArgPropIfTruthy { prop_ic }
                } else if param_count >= 1
                    && rem.len() >= 33
                    && rem[0] == Opcode::GetName as u8
                    && rem[9] == Opcode::StrictEq as u8
                    && (rem[22] == Opcode::LogicalAnd as u8 || rem[22] == Opcode::JumpIfFalse as u8)
                    && let Ok(bind_idx) = u16::try_from(read_u32_at(entry_pc + 5))
                    && !bindings[usize::from(bind_idx)].is_global()
                    && let Some(arg_idx) = {
                        let r_bind = read_u32_at(entry_pc + 1);
                        let r_dst = read_u32_at(entry_pc + 10);
                        if read_u32_at(entry_pc + 27) != r_dst {
                            None
                        } else {
                            let lhs = read_u32_at(entry_pc + 14);
                            let rhs = read_u32_at(entry_pc + 18);
                            let other = if lhs == r_bind {
                                Some(rhs)
                            } else if rhs == r_bind {
                                Some(lhs)
                            } else {
                                None
                            };
                            let arg_opt = other.and_then(|r| {
                                (0..param_count).find(|&i| u32::from(param_regs[i as usize]) == r)
                            });
                            if arg_opt.is_some() {
                                let mut cur = read_u32_at(entry_pc + 23) as usize;
                                let mut reaches_void_ret = false;
                                for _ in 0..8 {
                                    if cur + 2 <= bytes.len()
                                        && bytes[cur] == Opcode::CheckReturn as u8
                                        && bytes[cur + 1] == Opcode::Return as u8
                                    {
                                        reaches_void_ret = true;
                                        break;
                                    }
                                    if cur + 9 <= bytes.len()
                                        && (bytes[cur] == Opcode::LogicalAnd as u8
                                            || bytes[cur] == Opcode::JumpIfFalse as u8)
                                        && read_u32_at(cur + 5) == r_dst
                                    {
                                        cur = read_u32_at(cur + 1) as usize;
                                    } else {
                                        break;
                                    }
                                }
                                if reaches_void_ret { arg_opt } else { None }
                            } else {
                                None
                            }
                        }
                    }
                {
                    LeafFastPath::GuardArgStrictEqEnv { arg_idx, bind_idx }
                } else if param_count == 1
                    && rem.len() >= 41
                    && (rem[0] == Opcode::Move as u8 || rem[0] == Opcode::MoveTake as u8)
                    && rem[9] == Opcode::TypeOf as u8
                    && rem[14] == Opcode::StoreLiteral as u8
                    && rem[23] == Opcode::StrictEq as u8
                    && rem[36] == Opcode::ReturnValue as u8
                    && read_u32_at(entry_pc + 5) == u32::from(param_regs[0])
                    && read_u32_at(entry_pc + 1) == read_u32_at(entry_pc + 10)
                    && read_u32_at(entry_pc + 24) == read_u32_at(entry_pc + 37)
                    && {
                        let r_t = read_u32_at(entry_pc + 1);
                        let r_s = read_u32_at(entry_pc + 15);
                        let lhs = read_u32_at(entry_pc + 28);
                        let rhs = read_u32_at(entry_pc + 32);
                        (lhs == r_t && rhs == r_s) || (lhs == r_s && rhs == r_t)
                    }
                    && let Some(ty) = self
                        .constants
                        .get(read_u32_at(entry_pc + 19) as usize)
                        .and_then(|c| match c {
                            Constant::String(s) => {
                                if s == &crate::js_str!("number") {
                                    Some(0u8)
                                } else if s == &crate::js_str!("string") {
                                    Some(1u8)
                                } else if s == &crate::js_str!("boolean") {
                                    Some(2u8)
                                } else if s == &crate::js_str!("undefined") {
                                    Some(3u8)
                                } else if s == &crate::js_str!("object") {
                                    Some(4u8)
                                } else if s == &crate::js_str!("function") {
                                    Some(5u8)
                                } else if s == &crate::js_str!("symbol") {
                                    Some(6u8)
                                } else if s == &crate::js_str!("bigint") {
                                    Some(7u8)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        })
                {
                    LeafFastPath::ReturnTypeOfArgEq { ty }
                } else if param_count >= 2
                    && rem.len() >= 22
                    && rem[0] == Opcode::StrictEq as u8
                    && rem[13] == Opcode::LogicalOr as u8
                    && {
                        let r_d = read_u32_at(entry_pc + 1);
                        let lhs = read_u32_at(entry_pc + 5);
                        let rhs = read_u32_at(entry_pc + 9);
                        let p0 = u32::from(param_regs[0]);
                        let p1 = u32::from(param_regs[1]);
                        let args_match = (lhs == p0 && rhs == p1) || (lhs == p1 && rhs == p0);
                        if args_match && read_u32_at(entry_pc + 18) == r_d {
                            let mut cur = read_u32_at(entry_pc + 14) as usize;
                            let mut reaches_ret = false;
                            for _ in 0..8 {
                                if cur + 5 <= bytes.len()
                                    && bytes[cur] == Opcode::ReturnValue as u8
                                    && read_u32_at(cur + 1) == r_d
                                {
                                    reaches_ret = true;
                                    break;
                                }
                                if cur + 9 <= bytes.len()
                                    && bytes[cur] == Opcode::LogicalOr as u8
                                    && read_u32_at(cur + 5) == r_d
                                {
                                    cur = read_u32_at(cur + 1) as usize;
                                } else {
                                    break;
                                }
                            }
                            reaches_ret
                        } else {
                            false
                        }
                    }
                {
                    LeafFastPath::ReturnTrueIfArgsStrictEq
                } else if (1..=2).contains(&param_count)
                    && rem.len() >= 37
                    && rem[0] == Opcode::StoreNull as u8
                    && rem[5] == Opcode::StrictEq as u8
                    && rem[18] == Opcode::JumpIfFalse as u8
                    && rem[27] == Opcode::StoreNull as u8
                    && let Some((arg_idx, non_null_pc)) = {
                        let r_null = read_u32_at(entry_pc + 1);
                        let r_eq = read_u32_at(entry_pc + 6);
                        let lhs = read_u32_at(entry_pc + 10);
                        let rhs = read_u32_at(entry_pc + 14);
                        let jf_target = read_u32_at(entry_pc + 19) as usize;
                        let jf_val = read_u32_at(entry_pc + 23);
                        let r_ret = read_u32_at(entry_pc + 28);
                        let arg_match = if (lhs == u32::from(param_regs[0]) && rhs == r_null)
                            || (rhs == u32::from(param_regs[0]) && lhs == r_null)
                        {
                            Some(0u8)
                        } else if param_count >= 2
                            && ((lhs == u32::from(param_regs[1]) && rhs == r_null)
                                || (rhs == u32::from(param_regs[1]) && lhs == r_null))
                        {
                            Some(1u8)
                        } else {
                            None
                        };
                        let returns_null = if rem[32] == Opcode::ReturnValue as u8
                            && read_u32_at(entry_pc + 33) == r_ret
                        {
                            true
                        } else if rem[32] == Opcode::Jump as u8 {
                            let j_dst = read_u32_at(entry_pc + 33) as usize;
                            j_dst + 5 <= bytes.len()
                                && bytes[j_dst] == Opcode::ReturnValue as u8
                                && read_u32_at(j_dst + 1) == r_ret
                        } else {
                            false
                        };
                        if let Some(ai) = arg_match
                            && jf_val == r_eq
                            && jf_target >= entry_pc + 37
                            && jf_target < bytes.len()
                            && returns_null
                        {
                            u16::try_from(jf_target).ok().map(|npc| (ai, npc))
                        } else {
                            None
                        }
                    }
                {
                    LeafFastPath::ReturnNullIfArgNull {
                        arg_idx,
                        non_null_pc,
                    }
                } else if param_count == 1
                    && rem.len() >= 63
                    && rem[0] == Opcode::GetNameAndLocator as u8
                    && rem[9] == Opcode::Inc as u8
                    && rem[18] == Opcode::SetNameByLocator as u8
                    && rem[23] == Opcode::GetNameGlobal as u8
                    && rem[36] == Opcode::InstanceOf as u8
                    && rem[49] == Opcode::JumpIfTrue as u8
                    && rem[58] == Opcode::ReturnValue as u8
                    && let Some((bind_idx, ctor_ic, body_pc)) = {
                        let r_g = read_u32_at(entry_pc + 1);
                        let g_bind = read_u32_at(entry_pc + 5) as usize;
                        let r_inc = read_u32_at(entry_pc + 10);
                        let inc_src = read_u32_at(entry_pc + 14);
                        let set_src = read_u32_at(entry_pc + 19);
                        let r_c = read_u32_at(entry_pc + 24);
                        let c_ic = read_u32_at(entry_pc + 32);
                        let io_dst = read_u32_at(entry_pc + 37);
                        let io_lhs = read_u32_at(entry_pc + 41);
                        let io_rhs = read_u32_at(entry_pc + 45);
                        let jt_target = read_u32_at(entry_pc + 50) as usize;
                        let jt_val = read_u32_at(entry_pc + 54);
                        let ret_src = read_u32_at(entry_pc + 59);
                        let p0 = u32::from(param_regs[0]);
                        if inc_src == r_g
                            && set_src == r_inc
                            && io_dst == r_c
                            && io_lhs == p0
                            && io_rhs == r_c
                            && jt_val == r_c
                            && ret_src == p0
                            && jt_target >= entry_pc + 63
                            && jt_target < bytes.len()
                            && bindings.get(g_bind).is_some_and(BindingLocator::is_global)
                        {
                            u16::try_from(g_bind)
                                .ok()
                                .zip(u16::try_from(c_ic).ok())
                                .zip(u16::try_from(jt_target).ok())
                                .map(|((b, c), t)| (b, c, t))
                        } else {
                            None
                        }
                    }
                {
                    LeafFastPath::IncGlobalAndReturnArgIfNotInstanceOf {
                        bind_idx,
                        ctor_ic,
                        body_pc,
                    }
                } else if param_count == 2
                    && rem.len() >= 94
                    && rem[0] == Opcode::IncrementLoopIteration as u8
                    && rem[1] == Opcode::StoreNull as u8
                    && rem[6] == Opcode::StrictNotEq as u8
                    && rem[19] == Opcode::JumpIfFalse as u8
                    && rem[28] == Opcode::GetPropertyByName as u8
                    && rem[41] == Opcode::GetPropertyByName as u8
                    && rem[54] == Opcode::StrictEq as u8
                    && rem[67] == Opcode::JumpIfFalse as u8
                    && rem[76] == Opcode::GetPropertyByName as u8
                    && rem[89] == Opcode::ReturnValue as u8
                    && let Some((key_arg, list_arg, head_ic, key_ic, next_ic, not_found)) = {
                        let r_null = read_u32_at(entry_pc + 2);
                        let r_c = read_u32_at(entry_pc + 7);
                        let ne_l = read_u32_at(entry_pc + 11);
                        let ne_r = read_u32_at(entry_pc + 15);
                        let p0 = u32::from(param_regs[0]);
                        let p1 = u32::from(param_regs[1]);
                        let list_pair = if ne_l == r_null && ne_r == p1 {
                            Some((0u8, 1u8, p0, p1))
                        } else if ne_r == r_null && ne_l == p1 {
                            Some((0u8, 1u8, p0, p1))
                        } else if ne_l == r_null && ne_r == p0 {
                            Some((1u8, 0u8, p1, p0))
                        } else if ne_r == r_null && ne_l == p0 {
                            Some((1u8, 0u8, p1, p0))
                        } else {
                            None
                        };
                        list_pair.and_then(|(key_arg, list_arg, r_o, r_al)| {
                            let exit_pc = read_u32_at(entry_pc + 20) as usize;
                            let r_h1 = read_u32_at(entry_pc + 29);
                            let r_k = read_u32_at(entry_pc + 42);
                            let r_eq = read_u32_at(entry_pc + 55);
                            let eq_l = read_u32_at(entry_pc + 59);
                            let eq_r = read_u32_at(entry_pc + 63);
                            let skip_pc = read_u32_at(entry_pc + 68) as usize;
                            let r_ret = read_u32_at(entry_pc + 77);
                            if read_u32_at(entry_pc + 24) != r_c
                                || read_u32_at(entry_pc + 33) != r_al
                                || read_u32_at(entry_pc + 46) != r_h1
                                || !((eq_l == r_k && eq_r == r_o) || (eq_l == r_o && eq_r == r_k))
                                || read_u32_at(entry_pc + 72) != r_eq
                                || read_u32_at(entry_pc + 81) != r_al
                                || read_u32_at(entry_pc + 90) != r_ret
                            {
                                return None;
                            }
                            let head_ic = u16::try_from(read_u32_at(entry_pc + 37)).ok()?;
                            let key_ic = u16::try_from(read_u32_at(entry_pc + 50)).ok()?;
                            let head_ic2 = read_u32_at(entry_pc + 85) as usize;
                            if ic.get(head_ic2)?.name != ic.get(usize::from(head_ic))?.name {
                                return None;
                            }
                            let next_ic = if skip_pc + 18 <= bytes.len()
                                && bytes[skip_pc] == Opcode::GetPropertyByName as u8
                                && read_u32_at(skip_pc + 1) == r_al
                                && read_u32_at(skip_pc + 5) == r_al
                                && bytes[skip_pc + 13] == Opcode::Jump as u8
                                && read_u32_at(skip_pc + 14) as usize == entry_pc
                            {
                                u16::try_from(read_u32_at(skip_pc + 9)).ok()?
                            } else if skip_pc + 27 <= bytes.len()
                                && bytes[skip_pc] == Opcode::GetPropertyByName as u8
                                && read_u32_at(skip_pc + 5) == r_al
                                && (bytes[skip_pc + 13] == Opcode::Move as u8
                                    || bytes[skip_pc + 13] == Opcode::MoveTake as u8)
                                && read_u32_at(skip_pc + 14) == r_al
                                && read_u32_at(skip_pc + 18) == read_u32_at(skip_pc + 1)
                                && bytes[skip_pc + 22] == Opcode::Jump as u8
                                && read_u32_at(skip_pc + 23) as usize == entry_pc
                            {
                                u16::try_from(read_u32_at(skip_pc + 9)).ok()?
                            } else {
                                return None;
                            };
                            if exit_pc + 10 > bytes.len()
                                || bytes[exit_pc + 5] != Opcode::ReturnValue as u8
                                || read_u32_at(exit_pc + 1) != read_u32_at(exit_pc + 6)
                            {
                                return None;
                            }
                            let not_found = if bytes[exit_pc] == Opcode::StoreFalse as u8 {
                                0u8
                            } else if bytes[exit_pc] == Opcode::StoreNull as u8 {
                                1u8
                            } else if bytes[exit_pc] == Opcode::StoreUndefined as u8 {
                                2u8
                            } else {
                                return None;
                            };
                            Some((key_arg, list_arg, head_ic, key_ic, next_ic, not_found))
                        })
                    }
                {
                    LeafFastPath::AssocListLookup {
                        key_arg,
                        list_arg,
                        head_ic,
                        key_ic,
                        next_ic,
                        not_found,
                    }
                } else if param_count == 2
                    && rem.len() >= 35
                    && rem[0] == Opcode::GetNameGlobal as u8
                    && rem[13] == Opcode::InstanceOf as u8
                    && (rem[26] == Opcode::JumpIfTrue as u8 || rem[26] == Opcode::JumpIfFalse as u8)
                    && let Some((
                        first_arg,
                        ctor_ic,
                        prop_ic0,
                        prop_ic1,
                        not_first_pc,
                        match_pc,
                    )) =
                        {
                            let p0 = u32::from(param_regs[0]);
                            let p1 = u32::from(param_regs[1]);
                            let is_ret_false = |pos: usize| -> bool {
                                pos + 10 <= bytes.len()
                                    && bytes[pos] == Opcode::StoreFalse as u8
                                    && bytes[pos + 5] == Opcode::ReturnValue as u8
                                    && read_u32_at(pos + 1) == read_u32_at(pos + 6)
                            };
                            let r_i1 = read_u32_at(entry_pc + 1);
                            let bind1 = read_u32_at(entry_pc + 5) as usize;
                            let ic1 = read_u32_at(entry_pc + 9);
                            let lhs1 = read_u32_at(entry_pc + 18);
                            if read_u32_at(entry_pc + 14) == r_i1
                                && read_u32_at(entry_pc + 22) == r_i1
                                && read_u32_at(entry_pc + 31) == r_i1
                                && bindings.get(bind1).is_some_and(|b| b.is_global())
                                && (lhs1 == p0 || lhs1 == p1)
                                && let Ok(ctor_ic_u16) = u16::try_from(ic1)
                            {
                                let first_arg = u8::from(lhs1 == p1);
                                let second_reg = if first_arg == 0 { p1 } else { p0 };
                                if rem[26] == Opcode::JumpIfTrue as u8 {
                                    // Pattern A (`one_way_unify1`-style):
                                    // if (!(arg[first] instanceof C)) { ... }
                                    // else if (!(arg[second] instanceof C)) return false;
                                    // else if (arg0.<p> === arg1.<p>) { ... } else return false;
                                    let e1 = read_u32_at(entry_pc + 27) as usize;
                                    if e1 + 45 <= bytes.len()
                                        && bytes[e1] == Opcode::GetNameGlobal as u8
                                        && bytes[e1 + 13] == Opcode::InstanceOf as u8
                                        && bytes[e1 + 26] == Opcode::JumpIfTrue as u8
                                        && is_ret_false(e1 + 35)
                                    {
                                        let r_i2 = read_u32_at(e1 + 1);
                                        let ic2 = read_u32_at(e1 + 9) as usize;
                                        let e2 = read_u32_at(e1 + 27) as usize;
                                        if read_u32_at(e1 + 14) == r_i2
                                        && read_u32_at(e1 + 18) == second_reg
                                        && read_u32_at(e1 + 22) == r_i2
                                        && read_u32_at(e1 + 31) == r_i2
                                        && ic.get(ic2).map(|x| &x.name)
                                            == ic.get(ic1 as usize).map(|x| &x.name)
                                        && e2 + 39 <= bytes.len()
                                        && bytes[e2] == Opcode::PropArith as u8
                                        && bytes[e2 + 1]
                                            == crate::vm::opcode::PropArith::KIND_STRICT_EQ_PROPS
                                        && bytes[e2 + 30] == Opcode::JumpIfFalse as u8
                                        && read_u32_at(e2 + 2) == read_u32_at(e2 + 35)
                                        && is_ret_false(read_u32_at(e2 + 31) as usize)
                                    {
                                        let o1 = read_u32_at(e2 + 6);
                                        let pic1 = read_u32_at(e2 + 10);
                                        let o2 = read_u32_at(e2 + 14);
                                        let pic2 = read_u32_at(e2 + 18);
                                        let not_first_pc = u16::try_from(entry_pc + 35).unwrap_or(0);
                                        let match_pc = u16::try_from(e2 + 39).unwrap_or(0);
                                        if o1 == p0 && o2 == p1 {
                                            u16::try_from(pic1).ok().zip(u16::try_from(pic2).ok())
                                                .map(|(p_ic0, p_ic1)| {
                                                    (
                                                        first_arg,
                                                        ctor_ic_u16,
                                                        p_ic0,
                                                        p_ic1,
                                                        not_first_pc,
                                                        match_pc,
                                                    )
                                                })
                                        } else if o1 == p1 && o2 == p0 {
                                            u16::try_from(pic2).ok().zip(u16::try_from(pic1).ok())
                                                .map(|(p_ic0, p_ic1)| {
                                                    (
                                                        first_arg,
                                                        ctor_ic_u16,
                                                        p_ic0,
                                                        p_ic1,
                                                        not_first_pc,
                                                        match_pc,
                                                    )
                                                })
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                    } else {
                                        None
                                    }
                                } else {
                                    // Pattern B (`is_term_equal`-style):
                                    // if (arg[first] instanceof C) {
                                    //   if (arg[second] instanceof C) {
                                    //     if ((r1 = arg0.<p>, r2 = arg1.<p>, r1 === r2) !== false) ...
                                    //     else return false;
                                    //   } else return false;
                                    // } else ...
                                    let e1 = entry_pc + 35;
                                    if e1 + 101 <= bytes.len()
                                        && bytes[e1] == Opcode::GetNameGlobal as u8
                                        && bytes[e1 + 13] == Opcode::InstanceOf as u8
                                        && bytes[e1 + 26] == Opcode::JumpIfFalse as u8
                                        && is_ret_false(read_u32_at(e1 + 27) as usize)
                                    {
                                        let r_i2 = read_u32_at(e1 + 1);
                                        let ic2 = read_u32_at(e1 + 9) as usize;
                                        let e2 = e1 + 35;
                                        if read_u32_at(e1 + 14) == r_i2
                                            && read_u32_at(e1 + 18) == second_reg
                                            && read_u32_at(e1 + 22) == r_i2
                                            && read_u32_at(e1 + 31) == r_i2
                                            && ic.get(ic2).map(|x| &x.name)
                                                == ic.get(ic1 as usize).map(|x| &x.name)
                                            && bytes[e2] == Opcode::GetPropertyByName as u8
                                            && bytes[e2 + 13] == Opcode::GetPropertyByName as u8
                                            && bytes[e2 + 26] == Opcode::StrictEq as u8
                                            && bytes[e2 + 39] == Opcode::StoreFalse as u8
                                            && bytes[e2 + 44] == Opcode::StrictNotEq as u8
                                            && bytes[e2 + 57] == Opcode::JumpIfFalse as u8
                                            && is_ret_false(read_u32_at(e2 + 58) as usize)
                                        {
                                            let r1 = read_u32_at(e2 + 1);
                                            let o1 = read_u32_at(e2 + 5);
                                            let pic1 = read_u32_at(e2 + 9);
                                            let r2 = read_u32_at(e2 + 14);
                                            let o2 = read_u32_at(e2 + 18);
                                            let pic2 = read_u32_at(e2 + 22);
                                            let r_eq = read_u32_at(e2 + 27);
                                            let eq_l = read_u32_at(e2 + 31);
                                            let eq_r = read_u32_at(e2 + 35);
                                            let r_fl = read_u32_at(e2 + 40);
                                            let r_ne = read_u32_at(e2 + 45);
                                            let ne_l = read_u32_at(e2 + 49);
                                            let ne_r = read_u32_at(e2 + 53);
                                            if ((eq_l == r1 && eq_r == r2)
                                                || (eq_l == r2 && eq_r == r1))
                                                && ((ne_l == r_eq && ne_r == r_fl)
                                                    || (ne_l == r_fl && ne_r == r_eq))
                                                && read_u32_at(e2 + 62) == r_ne
                                            {
                                                if o1 == p0 && o2 == p1 {
                                                    u16::try_from(pic1)
                                                        .ok()
                                                        .zip(u16::try_from(pic2).ok())
                                                        .map(|(p_ic0, p_ic1)| {
                                                            (
                                                                first_arg,
                                                                ctor_ic_u16,
                                                                p_ic0,
                                                                p_ic1,
                                                                0u16,
                                                                0u16,
                                                            )
                                                        })
                                                } else if o1 == p1 && o2 == p0 {
                                                    u16::try_from(pic2)
                                                        .ok()
                                                        .zip(u16::try_from(pic1).ok())
                                                        .map(|(p_ic0, p_ic1)| {
                                                            (
                                                                first_arg,
                                                                ctor_ic_u16,
                                                                p_ic0,
                                                                p_ic1,
                                                                0u16,
                                                                0u16,
                                                            )
                                                        })
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                }
                            } else {
                                None
                            }
                        }
                {
                    LeafFastPath::GuardPairHeadEq {
                        first_arg,
                        ctor_ic,
                        prop_ic0,
                        prop_ic1,
                        not_first_pc,
                        match_pc,
                    }
                } else if param_count == 2
                    && rem.len() >= 120
                    && rem[0] == Opcode::GetNameGlobal as u8
                    && rem[13] == Opcode::InstanceOf as u8
                    && rem[26] == Opcode::JumpIfTrue as u8
                    && rem[35] == Opcode::PushGlobalFunc as u8
                    && let Some((alist_arg, term_arg, ctor_ic, assoc_ic, val_ic, body_pc)) = {
                        let p0 = u32::from(param_regs[0]);
                        let p1 = u32::from(param_regs[1]);
                        let r_i = read_u32_at(entry_pc + 1);
                        let bind_c = read_u32_at(entry_pc + 5) as usize;
                        let ic_c = read_u32_at(entry_pc + 9);
                        let io_dst = read_u32_at(entry_pc + 14);
                        let io_lhs = read_u32_at(entry_pc + 18);
                        let io_rhs = read_u32_at(entry_pc + 22);
                        let jt_target = read_u32_at(entry_pc + 27) as usize;
                        let jt_val = read_u32_at(entry_pc + 31);
                        let bind_a = read_u32_at(entry_pc + 36) as usize;
                        let ic_a = read_u32_at(entry_pc + 40);
                        let is_push = |op: u8| {
                            op == Opcode::PushFromRegister as u8
                                || op == Opcode::PushFromRegisterTake as u8
                        };
                        let resolves_to_ret = |mut pos: usize, mut reg: u32| -> bool {
                            for _ in 0..4 {
                                if pos + 5 > bytes.len() {
                                    return false;
                                }
                                let op = bytes[pos];
                                if op == Opcode::ReturnValue as u8 {
                                    return read_u32_at(pos + 1) == reg;
                                }
                                if op == Opcode::Jump as u8 {
                                    pos = read_u32_at(pos + 1) as usize;
                                    continue;
                                }
                                if (op == Opcode::Move as u8 || op == Opcode::MoveTake as u8)
                                    && pos + 9 <= bytes.len()
                                    && read_u32_at(pos + 5) == reg
                                {
                                    reg = read_u32_at(pos + 1);
                                    pos += 9;
                                    continue;
                                }
                                return false;
                            }
                            false
                        };
                        if io_dst == r_i
                            && io_rhs == r_i
                            && jt_val == r_i
                            && (io_lhs == p0 || io_lhs == p1)
                            && bindings.get(bind_c).is_some_and(BindingLocator::is_global)
                            && bindings.get(bind_a).is_some_and(BindingLocator::is_global)
                            && is_push(rem[44])
                            && is_push(rem[49])
                            && rem[54] == Opcode::Call as u8
                            && read_u32_at(entry_pc + 55) == 2
                            && rem[59] == Opcode::PopIntoRegister as u8
                        {
                            let term_reg = io_lhs;
                            let alist_reg = if term_reg == p0 { p1 } else { p0 };
                            let term_arg = u8::from(term_reg == p1);
                            let alist_arg = 1 - term_arg;
                            let arg0_push = read_u32_at(entry_pc + 45);
                            let arg1_push = read_u32_at(entry_pc + 50);
                            let mut t_reg = read_u32_at(entry_pc + 60);
                            let mut cur = entry_pc + 64;
                            // Optional `Move`/`MoveTake` into local `var temp_temp = sc_assq(...)`.
                            if cur + 9 <= bytes.len()
                                && (bytes[cur] == Opcode::Move as u8
                                    || bytes[cur] == Opcode::MoveTake as u8)
                                && read_u32_at(cur + 5) == t_reg
                            {
                                t_reg = read_u32_at(cur + 1);
                                cur += 9;
                            }
                            if arg0_push == term_reg
                                && arg1_push == alist_reg
                                && cur + 45 <= bytes.len()
                                && bytes[cur] == Opcode::StoreFalse as u8
                                && bytes[cur + 5] == Opcode::StrictNotEq as u8
                                && bytes[cur + 18] == Opcode::JumpIfFalse as u8
                                && bytes[cur + 27] == Opcode::GetPropertyByName as u8
                            {
                                let r_f = read_u32_at(cur + 1);
                                let r_ne = read_u32_at(cur + 6);
                                let ne_l = read_u32_at(cur + 10);
                                let ne_r = read_u32_at(cur + 14);
                                let jf_target = read_u32_at(cur + 19) as usize;
                                let jf_val = read_u32_at(cur + 23);
                                let gp_dst = read_u32_at(cur + 28);
                                let gp_obj = read_u32_at(cur + 32);
                                let gp_ic = read_u32_at(cur + 36);
                                let after_gp = cur + 40;
                                let then_returns_gp = resolves_to_ret(after_gp, gp_dst);
                                let else_returns_term = resolves_to_ret(jf_target, term_reg)
                                    || (jf_target + 14 <= bytes.len()
                                        && (bytes[jf_target] == Opcode::Move as u8
                                            || bytes[jf_target] == Opcode::MoveTake as u8)
                                        && read_u32_at(jf_target + 5) == term_reg
                                        && resolves_to_ret(
                                            jf_target + 9,
                                            read_u32_at(jf_target + 1),
                                        ));
                                if ((ne_l == t_reg && ne_r == r_f)
                                    || (ne_l == r_f && ne_r == t_reg))
                                    && jf_val == r_ne
                                    && gp_obj == t_reg
                                    && then_returns_gp
                                    && else_returns_term
                                    && jt_target >= after_gp + 5
                                    && jt_target < bytes.len()
                                {
                                    u16::try_from(ic_c)
                                        .ok()
                                        .zip(u16::try_from(ic_a).ok())
                                        .zip(u16::try_from(gp_ic).ok())
                                        .zip(u16::try_from(jt_target).ok())
                                        .map(|(((ci, ai), vi), bp)| {
                                            (alist_arg, term_arg, ci, ai, vi, bp)
                                        })
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                {
                    LeafFastPath::AssocSubstOrEnter {
                        alist_arg,
                        term_arg,
                        ctor_ic,
                        assoc_ic,
                        val_ic,
                        body_pc,
                    }
                } else {
                    LeafFastPath::None
                }
            } else {
                LeafFastPath::None
            };

            let (leaf, branch_affine) = if leaf == LeafFastPath::None
                && self.handlers.is_empty()
                && self.this_mode != ThisMode::Lexical
                && !self.code_block_flags.intersects(
                    CodeBlockFlags::SLOW_CALL_MASK
                        | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                        | CodeBlockFlags::IS_GENERATOR
                        | CodeBlockFlags::IS_ASYNC,
                )
                && entry_pc + 220 <= bytes.len()
            {
                let p = entry_pc;
                let t = p + 48;
                let e = t + 83;
                let end = e + 87;
                let matched = bytes[p] == Opcode::GetThisPropertyByName as u8
                    && bytes[p + 9] == Opcode::GetNameGlobal as u8
                    && bytes[p + 22] == Opcode::GetPropertyByName as u8
                    && bytes[p + 35] == Opcode::JumpIfNotLooseEq as u8
                    && read_u32_at(p + 10) == read_u32_at(p + 27)
                    && read_u32_at(p + 1) == read_u32_at(p + 40)
                    && read_u32_at(p + 23) == read_u32_at(p + 44)
                    && read_u32_at(p + 36) == e as u32
                    && bytes[t] == Opcode::GetThisPropertyByName as u8
                    && bytes[t + 9] == Opcode::GetThisProperty2 as u8
                    && bytes[t + 22] == Opcode::GetThisProperty2 as u8
                    && bytes[t + 35] == Opcode::GetThisProperty2 as u8
                    && bytes[t + 48] == Opcode::MulAdd as u8
                    && bytes[t + 65] == Opcode::SetPropertyByName as u8
                    && bytes[t + 78] == Opcode::Jump as u8
                    && read_u32_at(t + 79) == end as u32
                    && read_u32_at(t + 10) == read_u32_at(t + 53)
                    && read_u32_at(t + 23) == read_u32_at(t + 57)
                    && read_u32_at(t + 36) == read_u32_at(t + 61)
                    && read_u32_at(t + 49) == read_u32_at(t + 66)
                    && read_u32_at(t + 1) == read_u32_at(t + 70)
                    && read_u32_at(t + 1) != read_u32_at(t + 10)
                    && read_u32_at(t + 1) != read_u32_at(t + 23)
                    && read_u32_at(t + 1) != read_u32_at(t + 36)
                    && read_u32_at(t + 1) != read_u32_at(t + 49)
                    && bytes[e] == Opcode::GetThisPropertyByName as u8
                    && bytes[e + 9] == Opcode::GetThisProperty2 as u8
                    && bytes[e + 22] == Opcode::GetThisProperty2 as u8
                    && bytes[e + 35] == Opcode::Sub as u8
                    && bytes[e + 48] == Opcode::GetThisProperty2 as u8
                    && bytes[e + 61] == Opcode::Div as u8
                    && bytes[e + 74] == Opcode::SetPropertyByName as u8
                    && read_u32_at(e + 10) == read_u32_at(e + 40)
                    && read_u32_at(e + 23) == read_u32_at(e + 44)
                    && read_u32_at(e + 36) == read_u32_at(e + 66)
                    && read_u32_at(e + 49) == read_u32_at(e + 70)
                    && read_u32_at(e + 62) == read_u32_at(e + 75)
                    && read_u32_at(e + 1) == read_u32_at(e + 79)
                    && read_u32_at(e + 1) != read_u32_at(e + 10)
                    && read_u32_at(e + 1) != read_u32_at(e + 23)
                    && read_u32_at(e + 1) != read_u32_at(e + 36)
                    && read_u32_at(e + 1) != read_u32_at(e + 49)
                    && read_u32_at(e + 1) != read_u32_at(e + 62)
                    && bytes[end] == Opcode::CheckReturn as u8
                    && bytes[end + 1] == Opcode::Return as u8;
                if matched
                    && let (
                        Ok(cond_ic),
                        Ok(bind_idx),
                        Ok(global_ic),
                        Ok(g_prop_ic),
                        Ok(t_dst_ic),
                        Ok(t_dst_p),
                        Ok(t_a_ic),
                        Ok(t_a_p),
                        Ok(t_b_ic),
                        Ok(t_b_p),
                        Ok(t_c_ic),
                        Ok(t_c_p),
                        Ok(f_dst_ic),
                        Ok(f_dst_p),
                        Ok(f_a_ic),
                        Ok(f_a_p),
                        Ok(f_c_ic),
                        Ok(f_c_p),
                        Ok(f_b_ic),
                        Ok(f_b_p),
                    ) = (
                        u16::try_from(read_u32_at(p + 5)),
                        u16::try_from(read_u32_at(p + 14)),
                        u16::try_from(read_u32_at(p + 18)),
                        u16::try_from(read_u32_at(p + 31)),
                        u16::try_from(read_u32_at(t + 5)),
                        u16::try_from(read_u32_at(t + 74)),
                        u16::try_from(read_u32_at(t + 14)),
                        u16::try_from(read_u32_at(t + 18)),
                        u16::try_from(read_u32_at(t + 27)),
                        u16::try_from(read_u32_at(t + 31)),
                        u16::try_from(read_u32_at(t + 40)),
                        u16::try_from(read_u32_at(t + 44)),
                        u16::try_from(read_u32_at(e + 5)),
                        u16::try_from(read_u32_at(e + 83)),
                        u16::try_from(read_u32_at(e + 14)),
                        u16::try_from(read_u32_at(e + 18)),
                        u16::try_from(read_u32_at(e + 27)),
                        u16::try_from(read_u32_at(e + 31)),
                        u16::try_from(read_u32_at(e + 53)),
                        u16::try_from(read_u32_at(e + 57)),
                    )
                    && bindings
                        .get(usize::from(bind_idx))
                        .is_some_and(|b| b.is_global())
                {
                    (
                        LeafFastPath::BranchThisPropAffine,
                        Some(Box::new(crate::vm::BranchThisPropAffine {
                            cond_ic,
                            bind_idx,
                            global_ic,
                            g_prop_ic,
                            t_dst_ic,
                            t_dst_p,
                            t_a_ic,
                            t_a_p,
                            t_b_ic,
                            t_b_p,
                            t_c_ic,
                            t_c_p,
                            f_dst_ic,
                            f_dst_p,
                            f_a_ic,
                            f_a_p,
                            f_c_ic,
                            f_c_p,
                            f_b_ic,
                            f_b_p,
                        })),
                    )
                } else {
                    (leaf, None)
                }
            } else {
                (leaf, None)
            };

            let (leaf, filter_push) = if leaf == LeafFastPath::None
                && param_count == 2
                && self.has_loop
                && self.handlers.is_empty()
                && !self.code_block_flags.intersects(
                    CodeBlockFlags::SLOW_CALL_MASK
                        | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                        | CodeBlockFlags::IS_GENERATOR
                        | CodeBlockFlags::IS_ASYNC,
                ) {
                // Skip leading `Move dst, r00` (`var` undefined initializations).
                let mut p = entry_pc;
                let mut skipped = 0usize;
                while skipped < 6
                    && p + 9 <= bytes.len()
                    && bytes[p] == Opcode::Move as u8
                    && read_u32_at(p + 5) == 0
                {
                    p += 9;
                    skipped += 1;
                }
                let r_src = u32::from(param_regs[0]);
                let r_dst = u32::from(param_regs[1]);
                let mut matched_fp = None;
                // 1) `excl = src.<excl_ic>` (+ optional Move)
                if p + 13 <= bytes.len()
                    && bytes[p] == Opcode::GetPropertyByName as u8
                    && read_u32_at(p + 5) == r_src
                {
                    let r_e0 = read_u32_at(p + 1);
                    let excl_ic = read_u32_at(p + 9);
                    let (r_excl, p) = if p + 22 <= bytes.len()
                        && bytes[p + 13] == Opcode::Move as u8
                        && read_u32_at(p + 18) == r_e0
                    {
                        (read_u32_at(p + 14), p + 22)
                    } else {
                        (r_e0, p + 13)
                    };
                    // 2) `coll = src.<coll_ic>` (+ optional Move)
                    if p + 13 <= bytes.len()
                        && bytes[p] == Opcode::GetPropertyByName as u8
                        && read_u32_at(p + 5) == r_src
                    {
                        let r_co0 = read_u32_at(p + 1);
                        let coll_ic = read_u32_at(p + 9);
                        let (r_coll, p) = if p + 22 <= bytes.len()
                            && bytes[p + 13] == Opcode::Move as u8
                            && read_u32_at(p + 18) == r_co0
                        {
                            (read_u32_at(p + 14), p + 22)
                        } else {
                            (r_co0, p + 13)
                        };
                        // 3) `i = 0` (`StoreZero` + optional Move) + `Jump cond_pc`
                        if p + 5 <= bytes.len() && bytes[p] == Opcode::StoreZero as u8 {
                            let r_z0 = read_u32_at(p + 1);
                            let (r_i, p) = if p + 14 <= bytes.len()
                                && bytes[p + 5] == Opcode::Move as u8
                                && read_u32_at(p + 10) == r_z0
                            {
                                (read_u32_at(p + 6), p + 14)
                            } else {
                                (r_z0, p + 5)
                            };
                            let start_pc = p + 5;
                            let cond_pc = start_pc + 10;
                            if p + 5 <= bytes.len()
                                && bytes[p] == Opcode::Jump as u8
                                && read_u32_at(p + 1) == cond_pc as u32
                                && cond_pc <= bytes.len()
                                && bytes[start_pc] == Opcode::IncrementLoopIteration as u8
                                && bytes[start_pc + 1] == Opcode::Inc as u8
                                && read_u32_at(start_pc + 2) == r_i
                                && read_u32_at(start_pc + 6) == r_i
                            {
                                let (r_lhs, call_sz_pc) = if cond_pc + 9 <= bytes.len()
                                    && bytes[cond_pc] == Opcode::Move as u8
                                    && read_u32_at(cond_pc + 5) == r_i
                                {
                                    (read_u32_at(cond_pc + 1), cond_pc + 9)
                                } else {
                                    (r_i, cond_pc)
                                };
                                // 4) `CallMethod0 r_sz, r_coll, size_ic; JumpIfNotLessThan exit_pc, r_lhs, r_sz`
                                if call_sz_pc + 26 <= bytes.len()
                                    && bytes[call_sz_pc] == Opcode::CallMethod0 as u8
                                    && read_u32_at(call_sz_pc + 5) == r_coll
                                    && bytes[call_sz_pc + 13] == Opcode::JumpIfNotLessThan as u8
                                    && read_u32_at(call_sz_pc + 18) == r_lhs
                                    && read_u32_at(call_sz_pc + 22) == read_u32_at(call_sz_pc + 1)
                                {
                                    let size_ic = read_u32_at(call_sz_pc + 9);
                                    let exit_pc = read_u32_at(call_sz_pc + 14) as usize;
                                    let at_pc = call_sz_pc + 26;
                                    // 5) `CallMethod1 r_c0, r_coll, at_ic, r_i` (+ optional Move)
                                    if at_pc + 17 <= bytes.len()
                                        && bytes[at_pc] == Opcode::CallMethod1 as u8
                                        && read_u32_at(at_pc + 5) == r_coll
                                        && read_u32_at(at_pc + 13) == r_i
                                    {
                                        let r_c0 = read_u32_at(at_pc + 1);
                                        let at_ic = read_u32_at(at_pc + 9);
                                        let (r_c, ne_pc) = if at_pc + 26 <= bytes.len()
                                            && bytes[at_pc + 17] == Opcode::Move as u8
                                            && read_u32_at(at_pc + 22) == r_c0
                                        {
                                            (read_u32_at(at_pc + 18), at_pc + 26)
                                        } else {
                                            (r_c0, at_pc + 17)
                                        };
                                        // 6) `NotEq r_ne, r_c, r_excl; LogicalAnd after_pred, r_ne;
                                        //     CallMethod0 r_ne, r_c, pred_ic;
                                        //     JumpIfFalse cont_pc, r_ne;
                                        //     CallMethod1 u32::MAX, r_dst, add_ic, r_c;
                                        //     [Jump cont_pc;] Jump start_pc; CheckReturn; Return`
                                        let pred_pc = ne_pc + 22;
                                        let jif_pc = pred_pc + 13;
                                        let add_pc = jif_pc + 9;
                                        let after_add = add_pc + 17;
                                        if after_add + 7 <= bytes.len()
                                            && bytes[ne_pc] == Opcode::NotEq as u8
                                            && read_u32_at(ne_pc + 5) == r_c
                                            && read_u32_at(ne_pc + 9) == r_excl
                                            && bytes[ne_pc + 13] == Opcode::LogicalAnd as u8
                                            && read_u32_at(ne_pc + 14) == jif_pc as u32
                                            && read_u32_at(ne_pc + 18) == read_u32_at(ne_pc + 1)
                                            && bytes[pred_pc] == Opcode::CallMethod0 as u8
                                            && read_u32_at(pred_pc + 1) == read_u32_at(ne_pc + 1)
                                            && read_u32_at(pred_pc + 5) == r_c
                                            && bytes[jif_pc] == Opcode::JumpIfFalse as u8
                                            && read_u32_at(jif_pc + 5) == read_u32_at(ne_pc + 1)
                                            && bytes[add_pc] == Opcode::CallMethod1 as u8
                                            && read_u32_at(add_pc + 1) == u32::MAX
                                            && read_u32_at(add_pc + 5) == r_dst
                                            && read_u32_at(add_pc + 13) == r_c
                                        {
                                            let pred_ic = read_u32_at(pred_pc + 9);
                                            let add_ic = read_u32_at(add_pc + 9);
                                            let cont_pc = read_u32_at(jif_pc + 1) as usize;
                                            let tail_ok = if cont_pc == after_add {
                                                true
                                            } else {
                                                cont_pc == after_add + 5
                                                    && bytes[after_add] == Opcode::Jump as u8
                                                    && read_u32_at(after_add + 1) == cont_pc as u32
                                            };
                                            if tail_ok
                                                && cont_pc + 7 == bytes.len()
                                                && bytes[cont_pc] == Opcode::Jump as u8
                                                && read_u32_at(cont_pc + 1) == start_pc as u32
                                                && cont_pc + 5 == exit_pc
                                                && bytes[exit_pc] == Opcode::CheckReturn as u8
                                                && bytes[exit_pc + 1] == Opcode::Return as u8
                                                && r_excl != r_src
                                                && r_excl != r_dst
                                                && r_coll != r_src
                                                && r_coll != r_dst
                                                && r_coll != r_excl
                                                && r_i != r_dst
                                                && r_i != r_excl
                                                && r_i != r_coll
                                                && r_c != r_dst
                                                && r_c != r_excl
                                                && r_c != r_coll
                                                && r_c != r_i
                                                && let (
                                                    Ok(excl_ic),
                                                    Ok(coll_ic),
                                                    Ok(size_ic),
                                                    Ok(at_ic),
                                                    Ok(pred_ic),
                                                    Ok(add_ic),
                                                ) = (
                                                    u16::try_from(excl_ic),
                                                    u16::try_from(coll_ic),
                                                    u16::try_from(size_ic),
                                                    u16::try_from(at_ic),
                                                    u16::try_from(pred_ic),
                                                    u16::try_from(add_ic),
                                                )
                                            {
                                                matched_fp = Some(Box::new(
                                                    crate::vm::FilterObjCollectionPush {
                                                        excl_ic,
                                                        coll_ic,
                                                        size_ic,
                                                        at_ic,
                                                        pred_ic,
                                                        add_ic,
                                                    },
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(fp) = matched_fp {
                    (LeafFastPath::FilterObjCollectionPush, Some(fp))
                } else {
                    (leaf, None)
                }
            } else {
                (leaf, None)
            };

            let guard_pair_bind = if let LeafFastPath::GuardPairHeadEq {
                first_arg,
                ctor_ic,
                not_first_pc,
                ..
            } = leaf
                && not_first_pc != 0
            {
                let p0 = u32::from(param_regs[0]);
                let p1 = u32::from(param_regs[1]);
                let (first_reg, second_reg) = if first_arg == 0 { (p0, p1) } else { (p1, p0) };
                let is_push = |op: u8| {
                    op == Opcode::PushFromRegister as u8
                        || op == Opcode::PushFromRegisterTake as u8
                };
                let p = usize::from(not_first_pc);
                if p + 69 <= bytes.len()
                    && bytes[p] == Opcode::PushGlobalFunc as u8
                    && is_push(bytes[p + 9])
                    && read_u32_at(p + 10) == first_reg
                    && bytes[p + 14] == Opcode::GetNameGlobal as u8
                    && is_push(bytes[p + 27])
                    && read_u32_at(p + 28) == read_u32_at(p + 15)
                    && bytes[p + 32] == Opcode::Call as u8
                    && read_u32_at(p + 33) == 2
                    && bytes[p + 37] == Opcode::PopIntoRegister as u8
                {
                    let assoc_bind = read_u32_at(p + 1) as usize;
                    let assoc_ic = read_u32_at(p + 5);
                    let g_bind1 = read_u32_at(p + 19) as usize;
                    let mut t_reg = read_u32_at(p + 38);
                    let mut cur = p + 42;
                    if cur + 9 <= bytes.len()
                        && (bytes[cur] == Opcode::Move as u8
                            || bytes[cur] == Opcode::MoveTake as u8)
                        && read_u32_at(cur + 5) == t_reg
                    {
                        t_reg = read_u32_at(cur + 1);
                        cur += 9;
                    }
                    if bindings.get(assoc_bind).is_some_and(BindingLocator::is_global)
                        && bindings.get(g_bind1).is_some_and(BindingLocator::is_global)
                        && cur + 27 <= bytes.len()
                        && bytes[cur] == Opcode::StoreFalse as u8
                        && bytes[cur + 5] == Opcode::StrictNotEq as u8
                        && bytes[cur + 18] == Opcode::JumpIfFalse as u8
                    {
                        let r_f = read_u32_at(cur + 1);
                        let r_ne = read_u32_at(cur + 6);
                        let ne_l = read_u32_at(cur + 10);
                        let ne_r = read_u32_at(cur + 14);
                        let else1 = read_u32_at(cur + 19) as usize;
                        let jf1_v = read_u32_at(cur + 23);
                        if ((ne_l == t_reg && ne_r == r_f) || (ne_l == r_f && ne_r == t_reg))
                            && jf1_v == r_ne
                            && else1 + 33 <= bytes.len()
                            && bytes[else1] == Opcode::PushGlobalFunc as u8
                            && is_push(bytes[else1 + 9])
                            && read_u32_at(else1 + 10) == first_reg
                            && bytes[else1 + 14] == Opcode::Call as u8
                            && read_u32_at(else1 + 15) == 1
                            && bytes[else1 + 19] == Opcode::PopIntoRegister as u8
                            && bytes[else1 + 24] == Opcode::JumpIfFalse as u8
                            && read_u32_at(else1 + 29) == read_u32_at(else1 + 20)
                        {
                            let isnum_bind = read_u32_at(else1 + 1) as usize;
                            let isnum_ic = read_u32_at(else1 + 5);
                            let else2 = read_u32_at(else1 + 25) as usize;
                            if bindings.get(isnum_bind).is_some_and(BindingLocator::is_global)
                                && else2 + 81 <= bytes.len()
                                && bytes[else2] == Opcode::GetLocator as u8
                                && bytes[else2 + 5] == Opcode::PushGlobalFunc as u8
                                && bytes[else2 + 14] == Opcode::PushGlobalFunc as u8
                                && is_push(bytes[else2 + 23])
                                && read_u32_at(else2 + 24) == first_reg
                                && is_push(bytes[else2 + 28])
                                && read_u32_at(else2 + 29) == second_reg
                                && bytes[else2 + 33] == Opcode::New as u8
                                && read_u32_at(else2 + 34) == 2
                                && bytes[else2 + 38] == Opcode::GetNameGlobal as u8
                                && is_push(bytes[else2 + 51])
                                && read_u32_at(else2 + 52) == read_u32_at(else2 + 39)
                                && bytes[else2 + 56] == Opcode::New as u8
                                && read_u32_at(else2 + 57) == 2
                                && bytes[else2 + 61] == Opcode::PopIntoRegister as u8
                                && bytes[else2 + 66] == Opcode::SetNameByLocator as u8
                                && read_u32_at(else2 + 67) == read_u32_at(else2 + 62)
                                && bytes[else2 + 71] == Opcode::StoreTrue as u8
                                && bytes[else2 + 76] == Opcode::ReturnValue as u8
                                && read_u32_at(else2 + 77) == read_u32_at(else2 + 72)
                            {
                                let g_bind2 = read_u32_at(else2 + 1) as usize;
                                let c_ic1 = read_u32_at(else2 + 10) as usize;
                                let c_ic2 = read_u32_at(else2 + 19) as usize;
                                let g_bind3 = read_u32_at(else2 + 43) as usize;
                                let g_name = bindings[g_bind1].name();
                                let c_name = ic.get(usize::from(ctor_ic)).map(|x| &x.name);
                                if bindings.get(g_bind2).is_some_and(|b| b.is_global() && b.name() == g_name)
                                    && bindings.get(g_bind3).is_some_and(|b| b.is_global() && b.name() == g_name)
                                    && ic.get(c_ic1).map(|x| &x.name) == c_name
                                    && ic.get(c_ic2).map(|x| &x.name) == c_name
                                    && let (Ok(assoc_ic), Ok(is_num_ic), Ok(global_bind)) = (
                                        u16::try_from(assoc_ic),
                                        u16::try_from(isnum_ic),
                                        u16::try_from(g_bind2),
                                    )
                                {
                                    Some(Box::new(crate::vm::GuardPairBindMeta {
                                        assoc_ic,
                                        is_num_ic,
                                        global_bind,
                                    }))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let int_expr = if leaf == LeafFastPath::None {
                crate::vm::int_expr::try_compile_int_expr(
                    &bytecode,
                    entry_pc,
                    register_count,
                    param_count,
                    &param_regs,
                    &bindings,
                    &self.handlers,
                    self.code_block_flags,
                )
            } else {
                None
            };

            let leaf_ctor = if self.handlers.is_empty()
                && self.this_mode != ThisMode::Lexical
                && !self.emitted_mapped_arguments_object_opcode
                && !self.params.has_rest_parameter()
                && !self.params.has_expressions()
                && !self.code_block_flags.intersects(
                    CodeBlockFlags::SLOW_CALL_MASK
                        | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                        | CodeBlockFlags::IS_GENERATOR
                        | CodeBlockFlags::IS_ASYNC,
                ) {
                use crate::vm::{LeafCtorArg, LeafCtorFastPath};
                let mut ctor = LeafCtorFastPath::default();
                let mut seen_names: [Option<&JsString>; 4] = [None; 4];
                let mut c = entry_pc;
                let mut pending_const: Option<(u32, LeafCtorArg)> = None;
                let mut has_new_array = false;
                let mut valid = true;
                while c < bytes.len() {
                    let op = bytes[c];
                    if op == Opcode::CheckReturn as u8 {
                        break;
                    }
                    if op == Opcode::SetThisPropertyByName as u8 && c + 9 <= bytes.len() {
                        let count = ctor.count as usize;
                        if count >= 4 {
                            valid = false;
                            break;
                        }
                        let val_reg = read_u32_at(c + 1);
                        let ic_idx = read_u32_at(c + 5);
                        let arg = if let Some((cr, ca)) = pending_const.take() {
                            if cr != val_reg {
                                valid = false;
                                break;
                            }
                            ca
                        } else if let Some(p) =
                            (0..param_count as usize).find(|&p| u32::from(param_regs[p]) == val_reg)
                        {
                            LeafCtorArg::Param(p as u8)
                        } else {
                            valid = false;
                            break;
                        };
                        let Some(ic_entry) = ic.get(ic_idx as usize) else {
                            valid = false;
                            break;
                        };
                        let key = crate::property::PropertyKey::from(ic_entry.name.clone());
                        if matches!(key, crate::property::PropertyKey::Index(_))
                            || seen_names[..count]
                                .iter()
                                .any(|s| *s == Some(&ic_entry.name))
                        {
                            valid = false;
                            break;
                        }
                        seen_names[count] = Some(&ic_entry.name);
                        ctor.ic_indices[count] = ic_idx;
                        ctor.args[count] = arg;
                        ctor.count += 1;
                        c += 9;
                        continue;
                    }
                    if pending_const.is_some() {
                        valid = false;
                        break;
                    }
                    let (const_dst, const_arg, step) =
                        if op == Opcode::StoreNull as u8 && c + 5 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::Null, 5)
                        } else if op == Opcode::StoreTrue as u8 && c + 5 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::Bool(true), 5)
                        } else if op == Opcode::StoreFalse as u8 && c + 5 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::Bool(false), 5)
                        } else if op == Opcode::StoreUndefined as u8 && c + 5 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::Undefined, 5)
                        } else if op == Opcode::StoreZero as u8 && c + 5 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::I8(0), 5)
                        } else if op == Opcode::StoreOne as u8 && c + 5 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::I8(1), 5)
                        } else if op == Opcode::StoreInt8 as u8 && c + 6 <= bytes.len() {
                            (read_u32_at(c + 1), LeafCtorArg::I8(bytes[c + 5] as i8), 6)
                        } else if op == Opcode::PushGlobalFunc as u8
                            && c + 19 <= bytes.len()
                            && bytes[c + 9] == Opcode::New as u8
                            && read_u32_at(c + 10) == 0
                            && bytes[c + 14] == Opcode::PopIntoRegister as u8
                            && let Ok(bind_idx) = u16::try_from(read_u32_at(c + 1))
                            && let Ok(global_ic) = u16::try_from(read_u32_at(c + 5))
                            && bindings
                                .get(usize::from(bind_idx))
                                .is_some_and(|b| b.is_global())
                            && ic
                                .get(usize::from(global_ic))
                                .is_some_and(|e| e.name == crate::js_str!("Array"))
                            && (!has_new_array
                                || (ctor.array_bind == bind_idx && ctor.array_ic == global_ic))
                        {
                            has_new_array = true;
                            ctor.array_bind = bind_idx;
                            ctor.array_ic = global_ic;
                            (read_u32_at(c + 15), LeafCtorArg::NewEmptyArray, 19)
                        } else {
                            valid = false;
                            break;
                        };
                    if (0..param_count as usize).any(|p| u32::from(param_regs[p]) == const_dst) {
                        valid = false;
                        break;
                    }
                    pending_const = Some((const_dst, const_arg));
                    c += step;
                }
                if valid
                    && ctor.count > 0
                    && pending_const.is_none()
                    && c + 2 == bytes.len()
                    && bytes[c] == Opcode::CheckReturn as u8
                    && bytes[c + 1] == Opcode::Return as u8
                {
                    let n = ctor.count as usize;
                    let mut take_mask = 0u8;
                    for i in 0..n {
                        if let LeafCtorArg::Param(p) = ctor.args[i] {
                            let reused_later = (i + 1..n)
                                .any(|j| matches!(ctor.args[j], LeafCtorArg::Param(q) if q == p));
                            if !reused_later {
                                take_mask |= 1 << i;
                            }
                        }
                    }
                    ctor.take_mask = take_mask;
                    ctor.has_new_array = has_new_array;
                    ctor
                } else {
                    LeafCtorFastPath::default()
                }
            } else {
                crate::vm::LeafCtorFastPath::default()
            };

            (
                param_count,
                param_regs,
                leaf,
                branch_affine,
                filter_push,
                guard_pair_bind,
                int_expr,
                leaf_ctor,
            )
        };

        if self.has_loop
            || !self.handlers.is_empty()
            || (register_count <= 64 && bytecode.bytes.len() >= 16 && bytecode.bytes.len() <= 8192)
        {
            liveness::rewrite_last_use_moves(
                &mut bytecode,
                register_count,
                &self.handlers,
                self.code_block_flags,
            );
        }

        let numeric_loops = if self.has_loop {
            crate::vm::numeric_loop::try_compile_numeric_loops(
                &bytecode,
                register_count,
                &self.handlers,
            )
        } else {
            None
        };

        let collection_loop = if self.has_loop
            && self.handlers.is_empty()
            && !self.code_block_flags.intersects(
                CodeBlockFlags::SLOW_CALL_MASK
                    | CodeBlockFlags::IS_DERIVED_CONSTRUCTOR
                    | CodeBlockFlags::IS_GENERATOR
                    | CodeBlockFlags::IS_ASYNC,
            ) {
            use crate::vm::opcode::{InstructionIterator, Opcode};
            let bytes = &bytecode.bytes;
            let read_u32_at = |off: usize| -> u32 {
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            };
            let mut found = None;
            let mut iter = InstructionIterator::new(&bytecode);
            while let Some((start_pc, op, _)) = iter.next() {
                if op != Opcode::IncrementLoopIteration {
                    continue;
                }
                if start_pc + 10 > bytes.len() || bytes[start_pc + 1] != Opcode::Inc as u8 {
                    continue;
                }
                let r_i = read_u32_at(start_pc + 2);
                if read_u32_at(start_pc + 6) != r_i {
                    continue;
                }
                let cond_pc = start_pc + 10;
                // Optional `Move r_lhs, r_i` emitted by `compile_operand_checked` when the
                // RHS of `i < recv.size()` is a call expression.
                let (r_lhs, call_sz_pc) = if cond_pc + 9 <= bytes.len()
                    && (bytes[cond_pc] == Opcode::Move as u8
                        || bytes[cond_pc] == Opcode::MoveTake as u8)
                    && read_u32_at(cond_pc + 5) == r_i
                {
                    (read_u32_at(cond_pc + 1), cond_pc + 9)
                } else {
                    (r_i, cond_pc)
                };
                let (r_sz, r_recv, size_ic, after_sz) = if call_sz_pc + 9 <= bytes.len()
                    && bytes[call_sz_pc] == Opcode::CallThisMethod0 as u8
                    && self.this_mode != ThisMode::Lexical
                {
                    (
                        read_u32_at(call_sz_pc + 1),
                        u32::MAX,
                        read_u32_at(call_sz_pc + 5),
                        call_sz_pc + 9,
                    )
                } else if call_sz_pc + 13 <= bytes.len()
                    && bytes[call_sz_pc] == Opcode::CallMethod0 as u8
                {
                    (
                        read_u32_at(call_sz_pc + 1),
                        read_u32_at(call_sz_pc + 5),
                        read_u32_at(call_sz_pc + 9),
                        call_sz_pc + 13,
                    )
                } else {
                    continue;
                };
                if r_sz == u32::MAX
                    || r_sz == r_i
                    || r_sz == r_lhs
                    || r_recv == r_i
                    || r_recv == r_sz
                {
                    continue;
                }
                if after_sz + 13 > bytes.len()
                    || bytes[after_sz] != Opcode::JumpIfNotLessThan as u8
                    || read_u32_at(after_sz + 5) != r_lhs
                    || read_u32_at(after_sz + 9) != r_sz
                {
                    continue;
                }
                let exit_pc = read_u32_at(after_sz + 1);
                let after_cmp = after_sz + 13;
                let (r_c0, at_ic, after_at) = if r_recv == u32::MAX {
                    if after_cmp + 13 > bytes.len()
                        || (bytes[after_cmp] != Opcode::CallThisMethod1 as u8
                            && bytes[after_cmp] != Opcode::CallThisMethod1Take as u8)
                        || read_u32_at(after_cmp + 9) != r_i
                    {
                        continue;
                    }
                    (
                        read_u32_at(after_cmp + 1),
                        read_u32_at(after_cmp + 5),
                        after_cmp + 13,
                    )
                } else {
                    if after_cmp + 17 > bytes.len()
                        || (bytes[after_cmp] != Opcode::CallMethod1 as u8
                            && bytes[after_cmp] != Opcode::CallMethod1Take as u8)
                        || read_u32_at(after_cmp + 5) != r_recv
                        || read_u32_at(after_cmp + 13) != r_i
                    {
                        continue;
                    }
                    (
                        read_u32_at(after_cmp + 1),
                        read_u32_at(after_cmp + 9),
                        after_cmp + 17,
                    )
                };
                if r_c0 == u32::MAX || r_c0 == r_i || r_c0 == r_recv {
                    continue;
                }
                let (r_c, after_mv) = if after_at + 9 <= bytes.len()
                    && (bytes[after_at] == Opcode::Move as u8
                        || bytes[after_at] == Opcode::MoveTake as u8)
                    && read_u32_at(after_at + 5) == r_c0
                {
                    let dst = read_u32_at(after_at + 1);
                    if dst == r_i || dst == r_recv {
                        continue;
                    }
                    (dst, after_at + 9)
                } else {
                    (r_c0, after_at)
                };
                if after_mv + 18 > bytes.len()
                    || bytes[after_mv] != Opcode::CallMethod0 as u8
                    || read_u32_at(after_mv + 5) != r_c
                {
                    continue;
                }
                let dst_exec = read_u32_at(after_mv + 1);
                if dst_exec != u32::MAX {
                    continue;
                }
                let exec_ic = read_u32_at(after_mv + 9);
                let backedge_pc = after_mv + 13;
                if bytes[backedge_pc] != Opcode::Jump as u8
                    || read_u32_at(backedge_pc + 1) != start_pc as u32
                    || (backedge_pc + 5) as u32 != exit_pc
                {
                    continue;
                }
                found = Some(Box::new(crate::vm::CollectionMethodLoop {
                    backedge_pc: backedge_pc as u32,
                    exit_pc,
                    r_i,
                    r_lhs,
                    r_sz,
                    r_c,
                    r_c0,
                    r_recv,
                    size_ic,
                    at_ic,
                    exec_ic,
                }));
                break;
            }
            found
        } else {
            None
        };

        let int_loops = if self.has_loop {
            let numeric_backedges: Vec<u32> = numeric_loops
                .as_deref()
                .map_or_else(Vec::new, |ls| ls.iter().map(|l| l.backedge_pc).collect());
            crate::vm::int_loop::try_compile_int_loops(
                &bytecode,
                register_count,
                &bindings,
                &ic,
                &self.handlers,
                &numeric_backedges,
            )
        } else {
            None
        };

        let prop_float = if self.has_loop && leaf_fast_path == crate::vm::LeafFastPath::None {
            let compiled = crate::vm::prop_float_ir::try_compile_prop_float_program(
                &bytecode,
                register_count,
                simple_param_count,
                simple_param_regs,
                &bindings,
                &ic,
                &self.handlers,
                self.code_block_flags,
                &self.this_mode,
            )
            .map(Box::new);
            if compiled.is_some() {
                leaf_fast_path = crate::vm::LeafFastPath::PropFloatProgram;
            }
            compiled
        } else {
            None
        };

        CodeBlock {
            length: self.length,
            register_count,
            simple_param_count,
            simple_param_regs,
            leaf_fast_path,
            branch_affine,
            filter_push,
            guard_pair_bind,
            collection_loop,
            int_expr,
            numeric_loops,
            int_loops,
            oo_ir: std::cell::RefCell::new(None),
            prop_float,
            graph_walk: self.graph_walk,
            leaf_ctor,
            this_mode: self.this_mode,
            parameter_length: self.params.as_ref().len() as u32,
            mapped_arguments_binding_indices,
            bytecode,
            constants: self.constants,
            bindings,
            handlers: self.handlers,
            flags: Cell::new(self.code_block_flags),
            ic,
            source_info: SourceInfo::new(
                SourceMap::new(source_map_entries, self.source_path),
                self.function_name,
                self.spanned_source_text,
            ),
            global_lexs: self.global_lexs.into_boxed_slice(),
            global_fns: self.global_fns.into_boxed_slice(),
            global_vars: self.global_vars.into_boxed_slice(),
            debug_id: CodeBlock::get_next_codeblock_id(),
            lazy: std::cell::RefCell::new(None),
            compiled: boa_gc::GcRefCell::new(None),
            external_bytes: std::cell::RefCell::new(boa_gc::ExternalBytes::new(ext_bytes)),
            #[cfg(feature = "trace")]
            traced: Cell::new(false),
        }
    }

    fn compile_declaration_pattern(
        &mut self,
        pattern: &Pattern,
        def: BindingOpcode,
        object: &Register,
    ) {
        self.compile_declaration_pattern_impl(pattern, def, object);
    }
}
