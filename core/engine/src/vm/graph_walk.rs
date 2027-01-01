//! Compile-time recognition and direct native execution of generic recursive
//! `for..in` own-property object-graph walkers with cycle tracking.
//!
//! Recognizes functions of the generic form:
//! ```js
//! function walk(obj, callback, keyArg, visited) {
//!     visited = visited || {};
//!     var getId = outer.<holder>.<idFn>;
//!     for (var k in obj) {
//!         if (obj.hasOwnProperty(k)) {
//!             callback.call(obj, k, obj[k], keyArg || k);
//!             var v = obj[k], tag = outer.<holder>.<typeFn>(v);
//!             // recurse on "Object" / "Array" tags when !visited[getId(v)]
//!         }
//!     }
//! }
//! ```
//! No identifier or property names are hardcoded: every binding locator,
//! property name, and helper function is extracted from the function's AST and
//! verified dynamically at call time against generic [`LeafFastPath`] proofs
//! (`ObjectToStringSlice`, `ReturnArgPropIfTruthy`, `GuardArgStrictEqEnv`) and
//! unmodified intrinsics (`Object.prototype.hasOwnProperty`,
//! `Function.prototype.call`, `Object.prototype.toString`). Any non-ordinary
//! object, `Proxy`, accessor, or monkey-patched intrinsic falls back cleanly
//! to normal bytecode execution with identical ECMAScript semantics.

use std::rc::Rc;

use boa_ast::{
    Expression, Statement, StatementList, StatementListItem,
    declaration::{Binding, Variable},
    expression::{
        access::{PropertyAccess, PropertyAccessField},
        literal::{LiteralKind, ObjectLiteral, PropertyDefinition},
        operator::{
            assign::{AssignOp, AssignTarget},
            binary::{BinaryOp, LogicalOp, RelationalOp},
            unary::UnaryOp,
            update::{UpdateOp, UpdateTarget},
        },
    },
    function::FormalParameterList,
    property::PropertyName,
    scope::{BindingLocator, BindingLocatorScope, Scope},
    statement::iteration::IterableLoopInitializer,
};
use boa_interner::{Interner, Sym};

use crate::{
    Context, JsResult, JsString, JsSymbol, JsValue,
    builtins::{
        Array, OrdinaryObject,
        function::OrdinaryFunction,
        object::for_in_iterator::{CachedShapeKeys, FastForIn},
    },
    bytecompiler::ToJsString,
    environments::EnvironmentStack,
    js_string,
    native_function::NativeFunctionObject,
    object::{
        IndexedProperties, JsObject,
        internal_methods::ORDINARY_INTERNAL_METHODS,
        shape::{shared_shape::TransitionKey, slot::SlotAttributes},
    },
    property::PropertyKey,
    vm::{CodeBlock, LeafFastPath, RuntimeLimitError},
};

/// Compiled metadata for a generic lazy object-ID minter of the form:
/// - `return (e.<prop> || Object.defineProperty(e, "<prop>", { value: ++<ctr> })), e.<prop>;`
/// - `return e.<prop> || (Object.defineProperty(e, "<prop>", { value: ++<ctr> }), e.<prop>);`
/// - `if (!e.<prop>) Object.defineProperty(e, "<prop>", { value: ++<ctr> }); return e.<prop>;`
#[derive(Clone, Debug)]
pub(crate) struct IdMintPlan {
    /// Property name defined as a non-enumerable, non-writable, non-configurable data property.
    pub(crate) prop_name: JsString,
    /// Outer declarative binding holding the monotonic numeric counter (`++<ctr>`).
    pub(crate) counter_binding: BindingLocator,
}

/// Optional graph-walk / deep-clone / ID-minter metadata stored on [`CodeBlock`].
#[derive(Clone, Debug)]
pub(crate) enum GraphWalkMeta {
    Walk(ForInGraphWalkPlan),
    Clone(ForInGraphClonePlan),
    IdMint(IdMintPlan),
}

impl GraphWalkMeta {
    #[inline]
    pub(crate) const fn is_walk(&self) -> bool {
        matches!(self, Self::Walk(_))
    }

    #[inline]
    pub(crate) const fn is_clone(&self) -> bool {
        matches!(self, Self::Clone(_))
    }
}

/// Compiled metadata for a generic recursive `for..in` / `Array.prototype.forEach`
/// cycle-preserving deep-cloner function (`switch (type(v)) { case "Object": ... case "Array": ... default: return v }`).
#[derive(Clone, Debug)]
pub(crate) struct ForInGraphClonePlan {
    /// Binding locator of the outer container variable referenced in the cloner.
    pub(crate) outer_binding: BindingLocator,
    /// Property name on `outer_binding` pointing to the helper holder object.
    pub(crate) holder_prop: JsString,
    /// Property name on the holder object pointing to the object-ID helper.
    pub(crate) id_fn_prop: JsString,
    /// Property name on the holder object pointing to the type-tag helper.
    pub(crate) type_fn_prop: JsString,
}

/// Compiled metadata for a generic recursive `for..in` object-graph walker.
#[derive(Clone, Debug)]
pub(crate) struct ForInGraphWalkPlan {
    /// Binding locator of the outer container variable referenced in the walker.
    pub(crate) outer_binding: BindingLocator,
    /// Property name on `outer_binding` pointing to the helper holder object.
    pub(crate) holder_prop: JsString,
    /// Property name on the holder object pointing to the object-ID helper.
    pub(crate) id_fn_prop: JsString,
    /// Property name on the holder object pointing to the type-tag helper.
    pub(crate) type_fn_prop: JsString,
    /// Whether the recursive call for `"Object"` children passes `null` (`true`)
    /// or the current property key (`false`) as the 3rd argument.
    pub(crate) object_passes_null: bool,
    /// Whether the recursive call for `"Array"` children passes `null` (`true`)
    /// or the current property key (`false`) as the 3rd argument.
    pub(crate) array_passes_null: bool,
}

#[inline]
fn ident_sym(expr: &Expression) -> Option<Sym> {
    match expr.flatten() {
        Expression::Identifier(id) => Some(id.sym()),
        _ => None,
    }
}

#[inline]
fn prop_const_sym(expr: &Expression) -> Option<(&Expression, Sym)> {
    match expr.flatten() {
        Expression::PropertyAccess(PropertyAccess::Simple(s)) => match s.field() {
            PropertyAccessField::Const(id) => Some((s.target(), id.sym())),
            PropertyAccessField::Expr(_) => None,
        },
        _ => None,
    }
}

#[inline]
fn prop_expr<'a>(expr: &'a Expression) -> Option<(&'a Expression, &'a Expression)> {
    match expr.flatten() {
        Expression::PropertyAccess(PropertyAccess::Simple(s)) => match s.field() {
            PropertyAccessField::Expr(e) => Some((s.target(), e.as_ref())),
            PropertyAccessField::Const(_) => None,
        },
        _ => None,
    }
}

#[inline]
fn is_true_expr(expr: &Expression) -> bool {
    match expr.flatten() {
        Expression::Literal(lit) => matches!(lit.kind(), LiteralKind::Bool(true)),
        Expression::Unary(u) if u.op() == UnaryOp::Not => matches!(
            u.target().flatten(),
            Expression::Literal(lit) if matches!(lit.kind(), LiteralKind::Int(0))
        ),
        _ => false,
    }
}

#[inline]
fn string_lit_sym(expr: &Expression) -> Option<Sym> {
    match expr.flatten() {
        Expression::Literal(lit) => match lit.kind() {
            LiteralKind::String(s) => Some(*s),
            _ => None,
        },
        _ => None,
    }
}

/// Matches `tagLit !== tagVar || visited[idFn(val)]` (or `tagVar !== tagLit || ...`).
fn match_skip_cond(
    expr: &Expression,
    tag_var: Sym,
    visited_var: Sym,
    id_fn_var: Sym,
    val_var: Sym,
) -> Option<Sym> {
    let Expression::Binary(or_bin) = expr.flatten() else {
        return None;
    };
    if or_bin.op() != BinaryOp::Logical(LogicalOp::Or) {
        return None;
    }
    let Expression::Binary(neq) = or_bin.lhs().flatten() else {
        return None;
    };
    if neq.op() != BinaryOp::Relational(RelationalOp::StrictNotEqual) {
        return None;
    }
    let tag_sym = if ident_sym(neq.rhs()) == Some(tag_var) {
        string_lit_sym(neq.lhs())?
    } else if ident_sym(neq.lhs()) == Some(tag_var) {
        string_lit_sym(neq.rhs())?
    } else {
        return None;
    };
    if !is_visited_id_access(or_bin.rhs(), visited_var, id_fn_var, val_var) {
        return None;
    }
    Some(tag_sym)
}

/// Matches `visited[idFn(val)]`.
fn is_visited_id_access(
    expr: &Expression,
    visited_var: Sym,
    id_fn_var: Sym,
    val_var: Sym,
) -> bool {
    let Some((target, key_expr)) = prop_expr(expr) else {
        return false;
    };
    if ident_sym(target) != Some(visited_var) {
        return false;
    }
    let Expression::Call(call) = key_expr.flatten() else {
        return false;
    };
    ident_sym(call.function()) == Some(id_fn_var)
        && call.args().len() == 1
        && ident_sym(&call.args()[0]) == Some(val_var)
}

/// Matches `(visited[idFn(val)] = true, selfFn(val, cb, thirdArg, visited))` and returns
/// `Some(true)` if `thirdArg` is `null` or `Some(false)` if `thirdArg` is `key_var`.
fn match_mark_and_recurse(
    expr: &Expression,
    visited_var: Sym,
    id_fn_var: Sym,
    val_var: Sym,
    self_sym: Sym,
    cb_var: Sym,
    key_var: Sym,
) -> Option<bool> {
    let Expression::Binary(comma) = expr.flatten() else {
        return None;
    };
    if comma.op() != BinaryOp::Comma {
        return None;
    }
    let Expression::Assign(assign) = comma.lhs().flatten() else {
        return None;
    };
    if assign.op() != AssignOp::Assign || !is_true_expr(assign.rhs()) {
        return None;
    }
    let AssignTarget::Access(PropertyAccess::Simple(acc)) = assign.lhs() else {
        return None;
    };
    if ident_sym(acc.target()) != Some(visited_var) {
        return None;
    }
    let PropertyAccessField::Expr(key_expr) = acc.field() else {
        return None;
    };
    let Expression::Call(id_call) = key_expr.flatten() else {
        return None;
    };
    if ident_sym(id_call.function()) != Some(id_fn_var)
        || id_call.args().len() != 1
        || ident_sym(&id_call.args()[0]) != Some(val_var)
    {
        return None;
    }
    let Expression::Call(rec_call) = comma.rhs().flatten() else {
        return None;
    };
    if ident_sym(rec_call.function()) != Some(self_sym) || rec_call.args().len() != 4 {
        return None;
    }
    if ident_sym(&rec_call.args()[0]) != Some(val_var)
        || ident_sym(&rec_call.args()[1]) != Some(cb_var)
        || ident_sym(&rec_call.args()[3]) != Some(visited_var)
    {
        return None;
    }
    match rec_call.args()[2].flatten() {
        Expression::Literal(lit) if matches!(lit.kind(), LiteralKind::Null) => Some(true),
        e if ident_sym(e) == Some(key_var) => Some(false),
        _ => None,
    }
}

/// Matches `Object.defineProperty(param_sym, "<prop_sym>", { value: ++<ctr> })`
/// and returns `<ctr>`'s symbol.
fn match_define_prop_mint_call(
    expr: &Expression,
    param_sym: Sym,
    prop_sym: Sym,
    lexical_scope: &Scope,
    interner: &Interner,
) -> Option<Sym> {
    let Expression::Call(call) = expr.flatten() else {
        return None;
    };
    if call.args().len() != 3 {
        return None;
    }
    let (obj_expr, method_sym) = prop_const_sym(call.function())?;
    let obj_sym = ident_sym(obj_expr)?;
    if interner.resolve_expect(obj_sym).utf8() != Some("Object")
        || interner.resolve_expect(method_sym).utf8() != Some("defineProperty")
    {
        return None;
    }
    if !lexical_scope
        .get_identifier_reference(js_string!("Object"))
        .locator()
        .is_global()
    {
        return None;
    }
    if ident_sym(&call.args()[0]) != Some(param_sym)
        || string_lit_sym(&call.args()[1]) != Some(prop_sym)
    {
        return None;
    }
    let Expression::ObjectLiteral(desc_obj): &Expression = call.args()[2].flatten() else {
        return None;
    };
    match_value_inc_descriptor(desc_obj, interner)
}

fn match_value_inc_descriptor(desc_obj: &ObjectLiteral, interner: &Interner) -> Option<Sym> {
    let props = desc_obj.properties();
    if props.len() != 1 {
        return None;
    }
    let PropertyDefinition::Property(PropertyName::Literal(key_ident), val_expr) = &props[0] else {
        return None;
    };
    if interner.resolve_expect(key_ident.sym()).utf8() != Some("value") {
        return None;
    }
    let Expression::Update(upd) = val_expr.flatten() else {
        return None;
    };
    if upd.op() != UpdateOp::IncrementPre {
        return None;
    }
    let UpdateTarget::Identifier(ctr_ident) = upd.target() else {
        return None;
    };
    Some(ctr_ident.sym())
}

/// Attempts to recognize a generic lazy object-ID minter function from its AST.
pub(crate) fn detect_id_mint_plan(
    parameters: &FormalParameterList,
    body: &StatementList,
    lexical_scope: &Scope,
    interner: &Interner,
) -> Option<Box<IdMintPlan>> {
    if !parameters.is_simple() || parameters.as_ref().len() != 1 {
        return None;
    }
    let Binding::Identifier(p0) = parameters.as_ref()[0].variable().binding() else {
        return None;
    };
    let param_sym = p0.sym();
    let items = body.statements();

    let (prop_sym, ctr_sym) = if items.len() == 1 {
        let StatementListItem::Statement(stmt) = &items[0] else {
            return None;
        };
        let Statement::Return(ret) = stmt.as_ref() else {
            return None;
        };
        let ret_expr = ret.target()?.flatten();
        match ret_expr {
            // Case A: `return (e.<prop> || Object.defineProperty(e, "<prop>", { value: ++n })), e.<prop>`
            Expression::Binary(comma) if comma.op() == BinaryOp::Comma => {
                let (ret_target, ret_prop) = prop_const_sym(comma.rhs())?;
                if ident_sym(ret_target) != Some(param_sym) {
                    return None;
                }
                let Expression::Binary(or_bin) = comma.lhs().flatten() else {
                    return None;
                };
                if or_bin.op() != BinaryOp::Logical(LogicalOp::Or) {
                    return None;
                }
                let (lhs_target, lhs_prop) = prop_const_sym(or_bin.lhs())?;
                if ident_sym(lhs_target) != Some(param_sym) || lhs_prop != ret_prop {
                    return None;
                }
                let ctr = match_define_prop_mint_call(
                    or_bin.rhs(),
                    param_sym,
                    ret_prop,
                    lexical_scope,
                    interner,
                )?;
                (ret_prop, ctr)
            }
            // Case B: `return e.<prop> || (Object.defineProperty(e, "<prop>", { value: ++n }), e.<prop>)`
            Expression::Binary(or_bin) if or_bin.op() == BinaryOp::Logical(LogicalOp::Or) => {
                let (lhs_target, lhs_prop) = prop_const_sym(or_bin.lhs())?;
                if ident_sym(lhs_target) != Some(param_sym) {
                    return None;
                }
                let Expression::Binary(comma) = or_bin.rhs().flatten() else {
                    return None;
                };
                if comma.op() != BinaryOp::Comma {
                    return None;
                }
                let (rhs_target, rhs_prop) = prop_const_sym(comma.rhs())?;
                if ident_sym(rhs_target) != Some(param_sym) || rhs_prop != lhs_prop {
                    return None;
                }
                let ctr = match_define_prop_mint_call(
                    comma.lhs(),
                    param_sym,
                    lhs_prop,
                    lexical_scope,
                    interner,
                )?;
                (lhs_prop, ctr)
            }
            _ => return None,
        }
    } else if items.len() == 2 {
        // Case C: `if (!e.<prop>) Object.defineProperty(e, "<prop>", { value: ++n }); return e.<prop>;`
        let StatementListItem::Statement(stmt0) = &items[0] else {
            return None;
        };
        let StatementListItem::Statement(stmt1) = &items[1] else {
            return None;
        };
        let Statement::If(if_stmt) = stmt0.as_ref() else {
            return None;
        };
        if if_stmt.else_node().is_some() {
            return None;
        }
        let Expression::Unary(not_expr) = if_stmt.cond().flatten() else {
            return None;
        };
        if not_expr.op() != UnaryOp::Not {
            return None;
        }
        let (cond_target, cond_prop) = prop_const_sym(not_expr.target())?;
        if ident_sym(cond_target) != Some(param_sym) {
            return None;
        }
        let body_expr = match if_stmt.body() {
            Statement::Expression(e) => e,
            Statement::Block(b) => {
                let stmts = b.statement_list().statements();
                if stmts.len() != 1 {
                    return None;
                }
                let StatementListItem::Statement(inner) = &stmts[0] else {
                    return None;
                };
                let Statement::Expression(e) = inner.as_ref() else {
                    return None;
                };
                e
            }
            _ => return None,
        };
        let Statement::Return(ret) = stmt1.as_ref() else {
            return None;
        };
        let (ret_target, ret_prop) = prop_const_sym(ret.target()?)?;
        if ident_sym(ret_target) != Some(param_sym) || ret_prop != cond_prop {
            return None;
        }
        let ctr = match_define_prop_mint_call(
            body_expr,
            param_sym,
            cond_prop,
            lexical_scope,
            interner,
        )?;
        (cond_prop, ctr)
    } else {
        return None;
    };

    let prop_name = prop_sym.to_js_string(interner);
    // Reject array indices and `"length"` so minting onto Arrays is always ordinary.
    if !matches!(PropertyKey::from(prop_name.clone()), PropertyKey::String(_))
        || prop_name == crate::js_str!("length")
    {
        return None;
    }

    let ctr_name = ctr_sym.to_js_string(interner);
    let ctr_ref = lexical_scope.get_identifier_reference(ctr_name.clone());
    if ctr_ref.locator().is_global()
        || lexical_scope.is_binding_mutable(&ctr_name) != Some(true)
        || matches!(ctr_ref.locator().scope(), BindingLocatorScope::GlobalObject)
    {
        return None;
    }

    Some(Box::new(IdMintPlan {
        prop_name,
        counter_binding: ctr_ref.locator(),
    }))
}

/// Attempts to recognize a generic recursive `for..in` own-property graph walker
/// from a function's AST during compilation.
pub(crate) fn detect_for_in_graph_walk(
    self_name: Option<Sym>,
    parameters: &FormalParameterList,
    body: &StatementList,
    lexical_scope: &Scope,
    interner: &Interner,
) -> Option<Box<ForInGraphWalkPlan>> {
    let self_sym = self_name?;
    if !parameters.is_simple() || parameters.as_ref().len() != 4 {
        return None;
    }
    let items = body.statements();
    if items.len() != 3 {
        return None;
    }
    let param_sym = |idx: usize| -> Option<Sym> {
        match parameters.as_ref()[idx].variable().binding() {
            Binding::Identifier(id) => Some(id.sym()),
            Binding::Pattern(_) => None,
        }
    };
    let p_obj = param_sym(0)?;
    let p_cb = param_sym(1)?;
    let p_prop = param_sym(2)?;
    let p_visited = param_sym(3)?;

    // Stmt 0: `p_visited = p_visited || {}`
    let StatementListItem::Statement(stmt0) = &items[0] else {
        return None;
    };
    let Statement::Expression(expr0) = stmt0.as_ref() else {
        return None;
    };
    let Expression::Assign(a0) = expr0.flatten() else {
        return None;
    };
    if a0.op() != AssignOp::Assign {
        return None;
    }
    let AssignTarget::Identifier(lhs0) = a0.lhs() else {
        return None;
    };
    if lhs0.sym() != p_visited {
        return None;
    }
    let Expression::Binary(or0) = a0.rhs().flatten() else {
        return None;
    };
    if or0.op() != BinaryOp::Logical(LogicalOp::Or) || ident_sym(or0.lhs()) != Some(p_visited) {
        return None;
    }
    let Expression::ObjectLiteral(obj0) = or0.rhs().flatten() else {
        return None;
    };
    if !obj0.properties().is_empty() {
        return None;
    }

    // Stmt 1: `var idFn = outer.holder.idFnProp`
    let StatementListItem::Statement(stmt1) = &items[1] else {
        return None;
    };
    let Statement::Var(var1) = stmt1.as_ref() else {
        return None;
    };
    if var1.0.as_ref().len() != 1 {
        return None;
    }
    let v1: &Variable = &var1.0.as_ref()[0];
    let Binding::Identifier(id_fn_ident) = v1.binding() else {
        return None;
    };
    let id_fn_var = id_fn_ident.sym();
    let (holder_expr, id_fn_prop_sym) = prop_const_sym(v1.init()?)?;
    let (outer_expr, holder_prop_sym) = prop_const_sym(holder_expr)?;
    let outer_sym = ident_sym(outer_expr)?;

    // Stmt 2: `for (var k in p_obj) if (p_obj.hasOwnProperty(k)) { ... }`
    let StatementListItem::Statement(stmt2) = &items[2] else {
        return None;
    };
    let Statement::ForInLoop(for_in) = stmt2.as_ref() else {
        return None;
    };
    let key_var = match for_in.initializer() {
        IterableLoopInitializer::Var(v) => match v.binding() {
            Binding::Identifier(id) => id.sym(),
            Binding::Pattern(_) => return None,
        },
        _ => return None,
    };
    if ident_sym(for_in.target()) != Some(p_obj) {
        return None;
    }
    let Statement::If(if_stmt) = for_in.body() else {
        return None;
    };
    if if_stmt.else_node().is_some() {
        return None;
    }
    // Condition: `p_obj.hasOwnProperty(k)`
    let Expression::Call(hop_call) = if_stmt.cond().flatten() else {
        return None;
    };
    let (hop_target, hop_sym) = prop_const_sym(hop_call.function())?;
    if ident_sym(hop_target) != Some(p_obj)
        || interner.resolve(hop_sym).and_then(|s| s.utf8()) != Some("hasOwnProperty")
        || hop_call.args().len() != 1
        || ident_sym(&hop_call.args()[0]) != Some(key_var)
    {
        return None;
    }
    let Statement::Block(blk) = if_stmt.body() else {
        return None;
    };
    let b_items = blk.statement_list().statements();
    if b_items.len() != 3 {
        return None;
    }

    // Body 0: `p_cb.call(p_obj, k, p_obj[k], p_prop || k)`
    let StatementListItem::Statement(bs0) = &b_items[0] else {
        return None;
    };
    let Statement::Expression(be0) = bs0.as_ref() else {
        return None;
    };
    let Expression::Call(cb_call) = be0.flatten() else {
        return None;
    };
    let (cb_target, call_sym) = prop_const_sym(cb_call.function())?;
    if ident_sym(cb_target) != Some(p_cb)
        || interner.resolve(call_sym).and_then(|s| s.utf8()) != Some("call")
        || cb_call.args().len() != 4
    {
        return None;
    }
    if ident_sym(&cb_call.args()[0]) != Some(p_obj) || ident_sym(&cb_call.args()[1]) != Some(key_var)
    {
        return None;
    }
    let (arg2_t, arg2_k) = prop_expr(&cb_call.args()[2])?;
    if ident_sym(arg2_t) != Some(p_obj) || ident_sym(arg2_k) != Some(key_var) {
        return None;
    }
    let Expression::Binary(arg3_or) = cb_call.args()[3].flatten() else {
        return None;
    };
    if arg3_or.op() != BinaryOp::Logical(LogicalOp::Or)
        || ident_sym(arg3_or.lhs()) != Some(p_prop)
        || ident_sym(arg3_or.rhs()) != Some(key_var)
    {
        return None;
    }

    // Body 1: `var val = p_obj[k], tag = outer.holder.typeFn(val)`
    let StatementListItem::Statement(bs1) = &b_items[1] else {
        return None;
    };
    let Statement::Var(bvar1) = bs1.as_ref() else {
        return None;
    };
    if bvar1.0.as_ref().len() != 2 {
        return None;
    }
    let bv0 = &bvar1.0.as_ref()[0];
    let bv1 = &bvar1.0.as_ref()[1];
    let Binding::Identifier(val_ident) = bv0.binding() else {
        return None;
    };
    let Binding::Identifier(tag_ident) = bv1.binding() else {
        return None;
    };
    let val_var = val_ident.sym();
    let tag_var = tag_ident.sym();
    let (v0_t, v0_k) = prop_expr(bv0.init()?)?;
    if ident_sym(v0_t) != Some(p_obj) || ident_sym(v0_k) != Some(key_var) {
        return None;
    }
    let Expression::Call(type_call) = bv1.init()?.flatten() else {
        return None;
    };
    let (type_holder_expr, type_fn_prop_sym) = prop_const_sym(type_call.function())?;
    let (type_outer_expr, type_holder_prop_sym) = prop_const_sym(type_holder_expr)?;
    if ident_sym(type_outer_expr) != Some(outer_sym)
        || type_holder_prop_sym != holder_prop_sym
        || type_call.args().len() != 1
        || ident_sym(&type_call.args()[0]) != Some(val_var)
    {
        return None;
    }

    // Body 2: `tagA !== tag || visited[idFn(val)] ? (tagB !== tag || visited[idFn(val)] || (visited[idFn(val)] = !0, self(val, cb, k, visited))) : (visited[idFn(val)] = !0, self(val, cb, null, visited))`
    let StatementListItem::Statement(bs2) = &b_items[2] else {
        return None;
    };
    let Statement::Expression(be2) = bs2.as_ref() else {
        return None;
    };
    let Expression::Conditional(cond) = be2.flatten() else {
        return None;
    };
    let tag_a_sym = match_skip_cond(cond.condition(), tag_var, p_visited, id_fn_var, val_var)?;
    let branch_a_passes_null = match_mark_and_recurse(
        cond.if_false(),
        p_visited,
        id_fn_var,
        val_var,
        self_sym,
        p_cb,
        key_var,
    )?;

    let Expression::Binary(true_or) = cond.if_true().flatten() else {
        return None;
    };
    if true_or.op() != BinaryOp::Logical(LogicalOp::Or) {
        return None;
    }
    let (tag_b_sym, rec_b_expr) =
        if let Some(t) = match_skip_cond(true_or.lhs(), tag_var, p_visited, id_fn_var, val_var) {
            (t, true_or.rhs())
        } else if let Expression::Binary(neq) = true_or.lhs().flatten()
            && neq.op() == BinaryOp::Relational(RelationalOp::StrictNotEqual)
            && let Expression::Binary(rhs_or) = true_or.rhs().flatten()
            && rhs_or.op() == BinaryOp::Logical(LogicalOp::Or)
            && is_visited_id_access(rhs_or.lhs(), p_visited, id_fn_var, val_var)
        {
            let t = if ident_sym(neq.rhs()) == Some(tag_var) {
                string_lit_sym(neq.lhs())?
            } else if ident_sym(neq.lhs()) == Some(tag_var) {
                string_lit_sym(neq.rhs())?
            } else {
                return None;
            };
            (t, rhs_or.rhs())
        } else {
            return None;
        };
    let branch_b_passes_null = match_mark_and_recurse(
        rec_b_expr,
        p_visited,
        id_fn_var,
        val_var,
        self_sym,
        p_cb,
        key_var,
    )?;

    let tag_a_str = interner.resolve(tag_a_sym).and_then(|s| s.utf8())?;
    let tag_b_str = interner.resolve(tag_b_sym).and_then(|s| s.utf8())?;
    let (object_passes_null, array_passes_null) = match (tag_a_str, tag_b_str) {
        ("Object", "Array") => (branch_a_passes_null, branch_b_passes_null),
        ("Array", "Object") => (branch_b_passes_null, branch_a_passes_null),
        _ => return None,
    };

    let outer_name = outer_sym.to_js_string(interner);
    let outer_ref = lexical_scope.get_identifier_reference(outer_name);
    let outer_binding = outer_ref.locator();
    if !matches!(
        outer_binding.scope(),
        BindingLocatorScope::Stack(_) | BindingLocatorScope::GlobalDeclarative
    ) {
        return None;
    }

    Some(Box::new(ForInGraphWalkPlan {
        outer_binding,
        holder_prop: holder_prop_sym.to_js_string(interner),
        id_fn_prop: id_fn_prop_sym.to_js_string(interner),
        type_fn_prop: type_fn_prop_sym.to_js_string(interner),
        object_passes_null,
        array_passes_null,
    }))
}

#[inline]
fn lookup_own_ordinary_data(obj: &JsObject, key: &PropertyKey) -> Option<JsValue> {
    if !std::ptr::fn_addr_eq(obj.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__) {
        return None;
    }
    let b = obj.borrow();
    let slot = b.shape().lookup(key)?;
    if slot.attributes.is_accessor_descriptor() {
        return None;
    }
    b.properties().storage.get(slot.index as usize).cloned()
}

/// Checks whether `obj` is an ordinary object or array whose prototype chain is
/// `null`, `%Object.prototype%`, or `%Array.prototype% -> %Object.prototype%`,
/// with no enumerable prototype properties and no own `hasOwnProperty` shadowing.
#[inline]
fn is_clean_walk_target(
    obj: &JsObject,
    obj_proto: &JsObject,
    arr_proto: &JsObject,
    arr_proto_clean: bool,
) -> bool {
    if !FastForIn::is_ordinary_for_in(obj) {
        return false;
    }
    unsafe {
        obj.as_ref_fast().shape().with_prototype(|proto| match proto {
            None => true,
            Some(p) if JsObject::equals(p, obj_proto) => true,
            Some(p) if arr_proto_clean && JsObject::equals(p, arr_proto) => true,
            _ => false,
        })
    }
}

/// Classifies a borrowed `obj` as `Some(true)` for `"Object"`, `Some(false)` for `"Array"`,
/// `None` if it is another built-in (`RegExp`, `Function`, `Date`, etc.) that matches neither,
/// or `Err(())` if an exotic object or `@@toStringTag` requires slow-path classification.
#[inline]
fn classify_object_or_array_obj(
    obj: &JsObject,
    obj_proto: &JsObject,
    arr_proto: &JsObject,
    re_proto: &JsObject,
    fn_proto: &JsObject,
) -> Result<Option<bool>, ()> {
    if !std::ptr::fn_addr_eq(obj.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__) {
        return Err(());
    }
    let borrowed = unsafe { obj.as_ref_fast() };
    let shape = borrowed.shape();
    if shape.may_have_symbol_keys()
        && shape
            .lookup(&PropertyKey::Symbol(JsSymbol::to_string_tag()))
            .is_some()
    {
        return Err(());
    }
    let proto_clean = shape.with_prototype(|proto| match proto {
        None => true,
        Some(p) => {
            JsObject::equals(p, obj_proto)
                || JsObject::equals(p, arr_proto)
                || JsObject::equals(p, re_proto)
                || JsObject::equals(p, fn_proto)
        }
    });
    if !proto_clean {
        return Err(());
    }
    if obj.is::<OrdinaryObject>() {
        Ok(Some(true))
    } else if obj.is_array() {
        Ok(Some(false))
    } else {
        Ok(None)
    }
}

/// Classifies `val` as `Some(true)` for `"Object"`, `Some(false)` for `"Array"`,
/// `None` if it is a primitive or other built-in (`RegExp`, `Function`, `Date`, etc.)
/// that matches neither `"Object"` nor `"Array"`, or `Err(())` if an exotic object or
/// `@@toStringTag` requires slow-path classification.
#[inline]
fn classify_object_or_array(
    val: &JsValue,
    obj_proto: &JsObject,
    arr_proto: &JsObject,
    re_proto: &JsObject,
    fn_proto: &JsObject,
) -> Result<Option<bool>, ()> {
    let Some(obj) = val.as_object_borrowed() else {
        return Ok(None);
    };
    classify_object_or_array_obj(&obj, obj_proto, arr_proto, re_proto, fn_proto)
}

enum FastId {
    Found(u32),
    Absent,
    Slow,
}

struct WalkRuntime<'a> {
    plan: &'a ForInGraphWalkPlan,
    walk_fn: JsObject,
    cb: JsObject,
    cb_guard_env_bind: Option<(JsObject, u16)>,
    cb_guard_expected: Option<JsValue>,
    holder: JsObject,
    id_fn: JsObject,
    id_mint_counter: Option<BindingLocator>,
    id_prop_key: PropertyKey,
    id_prop_hash: u64,
    /// Per-walk 256-entry direct-mapped cache `(shape_addr -> own_data_slot_idx)` for `id_prop_key`
    /// (`u32::MAX` means shape verified not to have an own data slot for `id_prop_key`).
    id_slot_cache: [(usize, u32); 256],
    /// Per-walk 128-entry local cache `(shape_addr -> CachedShapeKeys)` to avoid repeated
    /// `RefCell` borrows of `ctx.vm.for_in_keys_cache`.
    shape_keys_cache: [(usize, Option<CachedShapeKeys>); 128],
    /// When the caller passed a truthy `visited` object, updates go directly to `visited`.
    /// When the caller omitted/passed falsy `visited`, `local_visited` tracks seen numeric IDs
    /// in a compact bitset without allocating or mutating a JS object unless a fallback runs.
    visited: Option<JsObject>,
    local_visited: Vec<u64>,
    obj_proto: JsObject,
    arr_proto: JsObject,
    re_proto: JsObject,
    fn_proto: JsObject,
    arr_proto_clean: bool,
    ic_epoch: u64,
    loop_iter: u64,
    loop_limit: u64,
    max_depth: usize,
}

impl WalkRuntime<'_> {
    #[inline]
    fn refresh_epoch(&mut self) {
        let now = boa_gc::collection_epoch();
        if now != self.ic_epoch {
            self.ic_epoch = now;
            self.id_slot_cache = [(0, 0); 256];
            for slot in &mut self.shape_keys_cache {
                *slot = (0, None);
            }
        }
    }

    #[inline]
    fn test_and_set_local_visited(&mut self, id: u32) -> bool {
        let word_idx = (id >> 6) as usize;
        let bit = 1u64 << (id & 63);
        if word_idx < self.local_visited.len() {
            let w = self.local_visited[word_idx];
            if (w & bit) != 0 {
                return false;
            }
            self.local_visited[word_idx] = w | bit;
            return true;
        }
        self.local_visited.resize(word_idx + 1, 0);
        self.local_visited[word_idx] = bit;
        true
    }

    fn materialize_visited(&mut self, ctx: &Context) -> JsObject {
        if let Some(ref v) = self.visited {
            return v.clone();
        }
        let vo = ctx
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, Vec::new());
        if !self.local_visited.is_empty() {
            let mut bm = vo.borrow_mut();
            let props = bm.properties_mut();
            for (w_idx, &word) in self.local_visited.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let tz = w.trailing_zeros();
                    let id = ((w_idx as u32) << 6) | tz;
                    let _ = props.set_ordinary_indexed_value(id, &JsValue::new(true));
                    w &= w - 1;
                }
            }
        }
        self.visited = Some(vo.clone());
        vo
    }

    #[inline]
    fn get_cached_shape_keys(
        &mut self,
        shape_addr: usize,
        shape: &crate::object::shape::Shape,
        ctx: &Context,
    ) -> CachedShapeKeys {
        let local_idx = ((shape_addr >> 6) ^ (shape_addr >> 13)) & 127;
        if self.shape_keys_cache[local_idx].0 == shape_addr
            && let Some(ref rc) = self.shape_keys_cache[local_idx].1
        {
            return rc.clone();
        }
        let idx = ((shape_addr >> 6) ^ (shape_addr >> 13)) & (crate::vm::FOR_IN_KEYS_CACHE_SIZE - 1);
        let hit = ctx
            .vm
            .for_in_keys_cache
            .borrow()
            .as_deref()
            .and_then(|table| {
                let entry = &table[idx];
                (entry.0 == self.ic_epoch && entry.1 == shape_addr).then(|| entry.2.clone())
            });
        if let Some(cached) = hit {
            self.shape_keys_cache[local_idx] = (shape_addr, Some(cached.clone()));
            return cached;
        }
        let mut vec = Vec::new();
        let mut has_own_hop = false;
        shape.for_each_property(|key, slot| {
            if let PropertyKey::String(s) = key {
                if s == &crate::js_str!("hasOwnProperty") {
                    has_own_hop = true;
                }
                if slot.attributes.contains(SlotAttributes::ENUMERABLE) {
                    vec.push((s.clone(), Some((slot.index, slot.attributes))));
                }
            }
            true
        });
        let rc: CachedShapeKeys = Rc::new((has_own_hop, vec.into_boxed_slice()));
        let mut guard = ctx.vm.for_in_keys_cache.borrow_mut();
        let table = guard.get_or_insert_with(|| {
            let empty: CachedShapeKeys = Rc::new((false, Box::new([])));
            vec![(u64::MAX, 0usize, empty); crate::vm::FOR_IN_KEYS_CACHE_SIZE].into_boxed_slice()
        });
        table[idx] = (self.ic_epoch, shape_addr, rc.clone());
        self.shape_keys_cache[local_idx] = (shape_addr, Some(rc.clone()));
        rc
    }

    #[inline]
    fn read_fast_id(&mut self, obj: &JsObject, ctx: &Context) -> FastId {
        self.refresh_epoch();
        let borrowed = unsafe { obj.as_ref_fast() };
        let shape = borrowed.shape();
        if shape.is_shared() {
            let shape_addr = shape.to_addr_usize();
            let cache_idx = ((shape_addr >> 6) ^ (shape_addr >> 14)) & 255;
            let entry = self.id_slot_cache[cache_idx];
            let slot_idx = if entry.0 == shape_addr {
                if entry.1 == u32::MAX {
                    return FastId::Absent;
                }
                entry.1 as usize
            } else {
                let vm_idx =
                    ((shape_addr >> 6) ^ (shape_addr >> 13)) & (crate::vm::GRAPH_WALK_ID_CACHE_SIZE - 1);
                let vm_hit = ctx
                    .vm
                    .graph_walk_id_cache
                    .borrow()
                    .as_deref()
                    .and_then(|table| {
                        let e = table[vm_idx];
                        (e.0 == self.ic_epoch && e.1 == shape_addr && e.2 == self.id_prop_hash)
                            .then_some(e.3)
                    });
                let resolved = if let Some(s) = vm_hit {
                    s
                } else {
                    let s = match shape.lookup(&self.id_prop_key) {
                        Some(slot) if !slot.attributes.is_accessor_descriptor() => slot.index,
                        None => u32::MAX,
                        Some(_) => return FastId::Slow,
                    };
                    let mut guard = ctx.vm.graph_walk_id_cache.borrow_mut();
                    let table = guard.get_or_insert_with(|| {
                        vec![(u64::MAX, 0usize, 0u64, 0u32); crate::vm::GRAPH_WALK_ID_CACHE_SIZE]
                            .into_boxed_slice()
                    });
                    table[vm_idx] = (self.ic_epoch, shape_addr, self.id_prop_hash, s);
                    s
                };
                self.id_slot_cache[cache_idx] = (shape_addr, resolved);
                if resolved == u32::MAX {
                    return FastId::Absent;
                }
                resolved as usize
            };
            let Some(v) = borrowed.properties().storage.get(slot_idx) else {
                return FastId::Slow;
            };
            let Some(n) = v.as_i32() else {
                return FastId::Slow;
            };
            return if n > 0 {
                FastId::Found(n as u32)
            } else {
                FastId::Slow
            };
        }
        let Some(slot) = shape.lookup(&self.id_prop_key) else {
            return FastId::Absent;
        };
        if slot.attributes.is_accessor_descriptor() {
            return FastId::Slow;
        }
        let Some(v) = borrowed.properties().storage.get(slot.index as usize) else {
            return FastId::Slow;
        };
        let Some(n) = v.as_i32() else {
            return FastId::Slow;
        };
        if n > 0 {
            FastId::Found(n as u32)
        } else {
            FastId::Slow
        }
    }

    #[inline]
    fn mark_visited_if_unseen(&mut self, child_obj: &JsObject, ctx: &mut Context) -> JsResult<bool> {
        let fast_id = self.read_fast_id(child_obj, ctx);
        if let FastId::Found(id) = fast_id {
            if let Some(ref vo) = self.visited {
                let seen = {
                    let vb = unsafe { vo.as_ref_fast() };
                    vb.properties()
                        .get_fast_indexed_property(id, true)
                        .is_some_and(|v| v.to_boolean())
                };
                if seen {
                    return Ok(false);
                }
                if vo
                    .borrow_mut()
                    .properties_mut()
                    .set_ordinary_indexed_value(id, &JsValue::new(true))
                {
                    return Ok(true);
                }
            } else if (id as usize) < 65_536 {
                return Ok(self.test_and_set_local_visited(id));
            }
        }
        // Fast mint path: when `id_fn` matches the generic lazy ID-minter pattern and
        // `Object.defineProperty` / `Object.prototype` are unmodified, define the own
        // non-enumerable, non-writable, non-configurable integer ID property directly in
        // Rust without JS call overhead or temporary descriptor object allocation.
        if matches!(fast_id, FastId::Absent)
            && let Some(ref ctr_loc) = self.id_mint_counter
        {
            let can_direct_mint = {
                let b = unsafe { child_obj.as_ref_fast() };
                b.extensible()
                    && (std::ptr::fn_addr_eq(
                        child_obj.vtable().__define_own_property__,
                        ORDINARY_INTERNAL_METHODS.__define_own_property__,
                    ) || child_obj.is_array())
            };
            if can_direct_mint {
                let global_env = ctx.vm.frame().realm.environment();
                let minted_opt = self
                    .id_fn
                    .downcast_ref::<OrdinaryFunction>()
                    .and_then(|f| {
                        let cur = f.environments.get_static_binding_direct(global_env, ctr_loc)?;
                        let next = cur.as_i32()?.checked_add(1)?;
                        if next <= 0 {
                            return None;
                        }
                        f.environments
                            .set_static_binding_direct(global_env, ctr_loc, JsValue::new(next))
                            .ok()?;
                        Some(next)
                    });
                if let Some(next_id) = minted_opt {
                    let minted_shape = {
                        let mut bm = child_obj.borrow_mut();
                        let props = bm.properties_mut();
                        let next_shape = props.shape.insert_property_transition(TransitionKey {
                            property_key: self.id_prop_key.clone(),
                            attributes: SlotAttributes::empty(),
                        });
                        let new_slot_idx = props.storage.len() as u32;
                        let shared_addr = next_shape
                            .is_shared()
                            .then(|| (next_shape.to_addr_usize(), new_slot_idx));
                        props.shape = next_shape;
                        props.storage.push(JsValue::new(next_id));
                        shared_addr
                    };
                    if let Some((new_addr, new_slot)) = minted_shape {
                        let cache_idx = ((new_addr >> 6) ^ (new_addr >> 14)) & 255;
                        self.id_slot_cache[cache_idx] = (new_addr, new_slot);
                    }
                    let id = next_id as u32;
                    if let Some(ref vo) = self.visited {
                        if vo
                            .borrow_mut()
                            .properties_mut()
                            .set_ordinary_indexed_value(id, &JsValue::new(true))
                        {
                            return Ok(true);
                        }
                        let id_key = PropertyKey::from(id);
                        vo.set(id_key, JsValue::new(true), true, ctx)?;
                        return Ok(true);
                    } else if (id as usize) < 65_536 {
                        return Ok(self.test_and_set_local_visited(id));
                    }
                    let vo = self.materialize_visited(ctx);
                    vo.set(PropertyKey::from(id), JsValue::new(true), true, ctx)?;
                    return Ok(true);
                }
            }
        }
        // Slow path: invoke `id_fn` (e.g. first visit minting the ID property via
        // `Object.defineProperty`), then check/mark `visited[id]`.
        let child_val = JsValue::new(child_obj.clone());
        let id_val = self
            .id_fn
            .call(&JsValue::new(self.holder.clone()), &[child_val], ctx)?;
        self.refresh_epoch();
        if self.visited.is_none()
            && let Some(n) = id_val.as_i32()
            && n > 0
            && (n as usize) < 65_536
        {
            return Ok(self.test_and_set_local_visited(n as u32));
        }
        let vo = self.materialize_visited(ctx);
        let id_key = id_val.to_property_key(ctx)?;
        if vo.get(id_key.clone(), ctx)?.to_boolean() {
            return Ok(false);
        }
        let id_val2 = self.id_fn.call(
            &JsValue::new(self.holder.clone()),
            &[JsValue::new(child_obj.clone())],
            ctx,
        )?;
        self.refresh_epoch();
        let id_key2 = id_val2.to_property_key(ctx)?;
        vo.set(id_key2, JsValue::new(true), true, ctx)?;
        Ok(true)
    }

    fn refresh_cb_guard(&mut self, ctx: &Context) {
        if let Some((ref cb_obj, bind_idx)) = self.cb_guard_env_bind {
            let global_env = ctx.vm.frame().realm.environment();
            self.cb_guard_expected = cb_obj.downcast_ref::<OrdinaryFunction>().and_then(|f| {
                let code = if f.code.is_lazy() {
                    f.code.compiled.borrow().clone()?
                } else {
                    f.code.clone()
                };
                let loc = &code.bindings[bind_idx as usize];
                f.environments.get_static_binding_direct(global_env, loc)
            });
        }
    }

    fn walk_node(
        &mut self,
        target: JsObject,
        key_arg: JsValue,
        depth: usize,
        ctx: &mut Context,
    ) -> JsResult<()> {
        if depth >= self.max_depth
            || !is_clean_walk_target(
                &target,
                &self.obj_proto,
                &self.arr_proto,
                self.arr_proto_clean,
            )
        {
            let vo = self.materialize_visited(ctx);
            return self
                .walk_fn
                .call(
                    &JsValue::undefined(),
                    &[
                        JsValue::new(target),
                        JsValue::new(self.cb.clone()),
                        key_arg,
                        JsValue::new(vo),
                    ],
                    ctx,
                )
                .map(|_| ());
        }

        // Fast branch 1: Dense Array without enumerable own string properties (including
        // visited arrays that have non-enumerable own properties such as an ID tag).
        let dense_array_len: Option<u32> = {
            let b = unsafe { target.as_ref_fast() };
            if target.is_array() {
                let len_opt = match &b.properties().indexed_properties {
                    IndexedProperties::DenseI32(v) => Some(v.len() as u32),
                    IndexedProperties::DenseF64(v) => Some(v.len() as u32),
                    IndexedProperties::DenseElement(v) => Some(v.len() as u32),
                    _ => None,
                };
                len_opt.filter(|_| {
                    let sh = b.shape();
                    let arr_tmpl_addr = ctx
                        .vm
                        .frame()
                        .realm
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize();
                    if sh.to_addr_usize() == arr_tmpl_addr {
                        true
                    } else if sh.is_shared() {
                        let keys = self.get_cached_shape_keys(sh.to_addr_usize(), sh, ctx);
                        !keys.0 && keys.1.is_empty()
                    } else {
                        let mut ok = true;
                        sh.for_each_property(|key, slot| {
                            if let PropertyKey::String(s) = key
                                && (s == &crate::js_str!("hasOwnProperty")
                                    || slot.attributes.contains(SlotAttributes::ENUMERABLE))
                            {
                                ok = false;
                                return false;
                            }
                            true
                        });
                        ok
                    }
                })
            } else {
                None
            }
        };

        if let Some(len) = dense_array_len {
            let mut mutated = false;
            for idx in 0..len {
                self.loop_iter = self.loop_iter.wrapping_add(1);
                if self.loop_iter > self.loop_limit {
                    return Err(RuntimeLimitError::LoopIteration.into());
                }
                // Zero-clone fast path for unmutated `DenseElement` arrays when callback guard
                // skips the callback: inspect element, classify, and check visited in place.
                if !mutated
                    && let Some(ref exp) = self.cb_guard_expected
                    && let IndexedProperties::DenseElement(ref elems) =
                        unsafe { target.as_ref_fast() }.properties().indexed_properties
                    && let Some(val_ref) = elems.get(idx as usize)
                    && !val_ref.strict_equals(exp)
                {
                    let Some(obj_ref) = val_ref.as_object_borrowed() else {
                        continue;
                    };
                    let is_obj = match classify_object_or_array_obj(
                        &obj_ref,
                        &self.obj_proto,
                        &self.arr_proto,
                        &self.re_proto,
                        &self.fn_proto,
                    ) {
                        Ok(Some(b)) => b,
                        Ok(None) => continue,
                        Err(()) => {
                            let val_cloned = val_ref.clone();
                            let Some(tag_v) =
                                OrdinaryObject::fast_to_string_tag_unchecked(&val_cloned, ctx)
                            else {
                                continue;
                            };
                            let Some(s) = tag_v.as_string() else {
                                continue;
                            };
                            if s == crate::js_str!("Object") {
                                true
                            } else if s == crate::js_str!("Array") {
                                false
                            } else {
                                continue;
                            }
                        }
                    };
                    if self.mark_visited_if_unseen(&obj_ref, ctx)? {
                        let child_clone = obj_ref.clone();
                        drop(obj_ref);
                        let next_key = if (is_obj && self.plan.object_passes_null)
                            || (!is_obj && self.plan.array_passes_null)
                        {
                            JsValue::null()
                        } else {
                            JsValue::new(JsString::from(idx))
                        };
                        self.walk_node(child_clone, next_key, depth + 1, ctx)?;
                    }
                    continue;
                }
                let val_opt = if !mutated {
                    unsafe { target.as_ref_fast() }
                        .properties()
                        .get_dense_property(idx)
                } else if target.has_own_property(PropertyKey::from(idx), ctx)? {
                    Some(target.get(PropertyKey::from(idx), ctx)?)
                } else {
                    None
                };
                let Some(mut val) = val_opt else {
                    continue;
                };
                let skip_cb = self
                    .cb_guard_expected
                    .as_ref()
                    .is_some_and(|exp| !val.strict_equals(exp));
                if !skip_cb {
                    let key_str = JsString::from(idx);
                    let key_val = JsValue::new(key_str.clone());
                    let prop_arg = if key_arg.to_boolean() {
                        key_arg.clone()
                    } else {
                        key_val.clone()
                    };
                    self.cb.call(
                        &JsValue::new(target.clone()),
                        &[key_val, val, prop_arg],
                        ctx,
                    )?;
                    mutated = true;
                    self.refresh_epoch();
                    self.refresh_cb_guard(ctx);
                    val = target.get(PropertyKey::from(idx), ctx)?;
                }
                let is_obj = match classify_object_or_array(
                    &val,
                    &self.obj_proto,
                    &self.arr_proto,
                    &self.re_proto,
                    &self.fn_proto,
                ) {
                    Ok(Some(b)) => b,
                    Ok(None) => continue,
                    Err(()) => {
                        let Some(tag_v) = OrdinaryObject::fast_to_string_tag_unchecked(&val, ctx)
                        else {
                            continue;
                        };
                        let Some(s) = tag_v.as_string() else {
                            continue;
                        };
                        if s == crate::js_str!("Object") {
                            true
                        } else if s == crate::js_str!("Array") {
                            false
                        } else {
                            continue;
                        }
                    }
                };
                let child_obj = val.as_object().expect("classified as object or array");
                if self.mark_visited_if_unseen(&child_obj, ctx)? {
                    let next_key = if (is_obj && self.plan.object_passes_null)
                        || (!is_obj && self.plan.array_passes_null)
                    {
                        JsValue::null()
                    } else {
                        JsValue::new(JsString::from(idx))
                    };
                    self.walk_node(child_obj, next_key, depth + 1, ctx)?;
                }
            }
            return Ok(());
        }

        // Fast branch 2: Non-indexed OrdinaryObject with SharedShape or UniqueShape.
        enum ObjKeys {
            Shared(usize, CachedShapeKeys),
            Unique(Vec<(JsString, Option<(u32, SlotAttributes)>)>),
        }
        let obj_keys_opt: Option<ObjKeys> = {
            let b = unsafe { target.as_ref_fast() };
            if b.properties().indexed_properties.is_empty() {
                if b.shape().is_shared() {
                    let shape_addr = b.shape().to_addr_usize();
                    let keys = self.get_cached_shape_keys(shape_addr, b.shape(), ctx);
                    if keys.0 {
                        None
                    } else {
                        Some(ObjKeys::Shared(shape_addr, keys))
                    }
                } else {
                    let mut vec = Vec::new();
                    let mut has_own_hop = false;
                    b.shape().for_each_property(|key, slot| {
                        if let PropertyKey::String(s) = key {
                            if s == &crate::js_str!("hasOwnProperty") {
                                has_own_hop = true;
                            }
                            if slot.attributes.contains(SlotAttributes::ENUMERABLE) {
                                vec.push((s.clone(), Some((slot.index, slot.attributes))));
                            }
                        }
                        true
                    });
                    if has_own_hop {
                        None
                    } else {
                        Some(ObjKeys::Unique(vec))
                    }
                }
            } else {
                None
            }
        };

        let Some(obj_keys) = obj_keys_opt else {
            let vo = self.materialize_visited(ctx);
            return self
                .walk_fn
                .call(
                    &JsValue::undefined(),
                    &[
                        JsValue::new(target),
                        JsValue::new(self.cb.clone()),
                        key_arg,
                        JsValue::new(vo),
                    ],
                    ctx,
                )
                .map(|_| ());
        };

        let (orig_shape_addr, keys_slice): (usize, &[(JsString, Option<(u32, SlotAttributes)>)]) =
            match &obj_keys {
                ObjKeys::Shared(addr, rc) => (*addr, &rc.1),
                ObjKeys::Unique(v) => (0, v.as_slice()),
            };

        let mut mutated = false;
        for (key_str, slot_opt) in keys_slice.iter() {
            self.loop_iter = self.loop_iter.wrapping_add(1);
            if self.loop_iter > self.loop_limit {
                return Err(RuntimeLimitError::LoopIteration.into());
            }
            if !mutated
                && let Some((slot_idx, attrs)) = *slot_opt
                && !attrs.is_accessor_descriptor()
            {
                let b = unsafe { target.as_ref_fast() };
                if orig_shape_addr == 0 || b.shape().to_addr_usize() == orig_shape_addr {
                    let val_ref = unsafe { b.properties().storage.get_unchecked(slot_idx as usize) };
                    if self
                        .cb_guard_expected
                        .as_ref()
                        .is_some_and(|exp| !val_ref.strict_equals(exp))
                    {
                        let Some(obj_ref) = val_ref.as_object_borrowed() else {
                            continue;
                        };
                        let is_obj = match classify_object_or_array_obj(
                            &obj_ref,
                            &self.obj_proto,
                            &self.arr_proto,
                            &self.re_proto,
                            &self.fn_proto,
                        ) {
                            Ok(Some(b)) => b,
                            Ok(None) => continue,
                            Err(()) => {
                                let val_cloned = val_ref.clone();
                                let Some(tag_v) =
                                    OrdinaryObject::fast_to_string_tag_unchecked(&val_cloned, ctx)
                                else {
                                    continue;
                                };
                                let Some(s) = tag_v.as_string() else {
                                    continue;
                                };
                                if s == crate::js_str!("Object") {
                                    true
                                } else if s == crate::js_str!("Array") {
                                    false
                                } else {
                                    continue;
                                }
                            }
                        };
                        // Note: `mark_visited_if_unseen` borrows `&JsObject` without cloning
                        // unless unseen, eliminating `JsObject` clone/drop on already-visited
                        // DAG children.
                        if self.mark_visited_if_unseen(&obj_ref, ctx)? {
                            let child_obj = obj_ref.clone();
                            drop(obj_ref);
                            let next_key = if (is_obj && self.plan.object_passes_null)
                                || (!is_obj && self.plan.array_passes_null)
                            {
                                JsValue::null()
                            } else {
                                JsValue::new(key_str.clone())
                            };
                            self.walk_node(child_obj, next_key, depth + 1, ctx)?;
                        }
                        continue;
                    }
                }
            }
            let mut val = if !mutated
                && let Some((slot_idx, attrs)) = *slot_opt
                && !attrs.is_accessor_descriptor()
            {
                let b = unsafe { target.as_ref_fast() };
                if orig_shape_addr == 0 || b.shape().to_addr_usize() == orig_shape_addr {
                    unsafe { b.properties().storage.get_unchecked(slot_idx as usize) }.clone()
                } else {
                    mutated = true;
                    let pk = PropertyKey::String(key_str.clone());
                    if !target.has_own_property(pk.clone(), ctx)? {
                        continue;
                    }
                    target.get(pk, ctx)?
                }
            } else {
                let pk = PropertyKey::String(key_str.clone());
                if !target.has_own_property(pk.clone(), ctx)? {
                    continue;
                }
                target.get(pk, ctx)?
            };

            let skip_cb = self
                .cb_guard_expected
                .as_ref()
                .is_some_and(|exp| !val.strict_equals(exp));
            if !skip_cb {
                let key_val = JsValue::new(key_str.clone());
                let prop_arg = if key_arg.to_boolean() {
                    key_arg.clone()
                } else {
                    key_val.clone()
                };
                self.cb.call(
                    &JsValue::new(target.clone()),
                    &[key_val, val, prop_arg],
                    ctx,
                )?;
                mutated = true;
                self.refresh_epoch();
                self.refresh_cb_guard(ctx);
                val = target.get(PropertyKey::String(key_str.clone()), ctx)?;
            }

            let is_obj = match classify_object_or_array(
                &val,
                &self.obj_proto,
                &self.arr_proto,
                &self.re_proto,
                &self.fn_proto,
            ) {
                Ok(Some(b)) => b,
                Ok(None) => continue,
                Err(()) => {
                    let Some(tag_v) = OrdinaryObject::fast_to_string_tag_unchecked(&val, ctx)
                    else {
                        continue;
                    };
                    let Some(s) = tag_v.as_string() else {
                        continue;
                    };
                    if s == crate::js_str!("Object") {
                        true
                    } else if s == crate::js_str!("Array") {
                        false
                    } else {
                        continue;
                    }
                }
            };
            let child_obj = val.as_object().expect("classified as object or array");
            if self.mark_visited_if_unseen(&child_obj, ctx)? {
                let next_key = if (is_obj && self.plan.object_passes_null)
                    || (!is_obj && self.plan.array_passes_null)
                {
                    JsValue::null()
                } else {
                    JsValue::new(key_str.clone())
                };
                self.walk_node(child_obj, next_key, depth + 1, ctx)?;
            }
        }
        Ok(())
    }
}

/// Attempts to execute a call to a `CodeBlock` with an attached [`ForInGraphWalkPlan`].
///
/// Returns `None` if any runtime precondition fails before observable side effects
/// (caller falls through to normal bytecode execution), or `Some(JsResult<JsValue>)`
/// once the walk completes or throws.
#[inline(never)]
pub(crate) fn try_exec_for_in_graph_walk(
    cb_ptr: *const CodeBlock,
    callee_env_ptr: *const EnvironmentStack,
    walk_fn_val: &JsValue,
    args: &[JsValue],
    caller_realm_addr: usize,
    ic_epoch: u64,
    ctx: &mut Context,
) -> Option<JsResult<JsValue>> {
    let cb = unsafe { &*cb_ptr };
    let Some(GraphWalkMeta::Walk(plan)) = cb.graph_walk.as_deref() else {
        return None;
    };
    if callee_env_ptr.is_null() {
        return None;
    }
    let walk_fn = walk_fn_val.as_object()?;
    let target_obj = args.first()?.as_object()?;
    let cb_obj = args.get(1)?.as_object()?;
    let key_arg = args.get(2).cloned().unwrap_or_else(JsValue::undefined);
    let visited_arg = args.get(3).cloned().unwrap_or_else(JsValue::undefined);

    // Verify clean environments and intrinsic `hasOwnProperty` + `Function.prototype.call`.
    let global_env = ctx.vm.frame().realm.environment();
    if global_env.with() || global_env.poisoned() {
        return None;
    }
    let env_stack = unsafe { &*callee_env_ptr };
    if env_stack
        .current_declarative_ref(global_env)
        .is_none_or(|e| e.with() || e.poisoned())
    {
        return None;
    }
    if !OrdinaryObject::obj_proto_has_own_prop_is_intrinsic(ctx)
        || OrdinaryObject::fn_proto_call_if_intrinsic(ctx).is_none()
        || !Array::array_proto_chain_has_no_indices(ctx)
    {
        return None;
    }

    // Verify `callback` is an OrdinaryFunction with unshadowed `Function.prototype.call`.
    let ordinary_call: fn(
        &JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> JsResult<crate::object::internal_methods::CallValue> =
        crate::builtins::function::function_call;
    if !std::ptr::fn_addr_eq(cb_obj.vtable().__call__, ordinary_call) {
        return None;
    }
    let templates = ctx.vm.frame().realm.intrinsics().templates();
    let cb_shape_addr = unsafe { cb_obj.as_ref_fast().shape().to_addr_usize() };
    let cb_default_call = cb_shape_addr == templates.function().shape().to_addr_usize()
        || cb_shape_addr == templates.function_with_prototype().shape().to_addr_usize();
    if !cb_default_call {
        return None;
    }

    // Resolve `outer`, `holder`, `id_fn`, `type_fn` and verify their `LeafFastPath` proofs.
    let outer_val = env_stack.get_static_binding_direct(global_env, &plan.outer_binding)?;
    let outer_obj = outer_val.as_object()?;
    let holder_val =
        lookup_own_ordinary_data(&outer_obj, &PropertyKey::String(plan.holder_prop.clone()))?;
    let holder_obj = holder_val.as_object()?;
    let id_fn_val =
        lookup_own_ordinary_data(&holder_obj, &PropertyKey::String(plan.id_fn_prop.clone()))?;
    let id_fn_obj = id_fn_val.as_object()?;
    let type_fn_val =
        lookup_own_ordinary_data(&holder_obj, &PropertyKey::String(plan.type_fn_prop.clone()))?;
    let type_fn_obj = type_fn_val.as_object()?;

    if !std::ptr::fn_addr_eq(id_fn_obj.vtable().__call__, ordinary_call)
        || !std::ptr::fn_addr_eq(type_fn_obj.vtable().__call__, ordinary_call)
    {
        return None;
    }

    // Resolve `id_fn`, `type_fn`, and `cb_obj` code blocks (compiling lazily if needed,
    // since freshly instantiated closures hold a lazy stub whose `compiled` cell may already
    // be populated or ready to compile).
    let ensure_compiled = |obj: &JsObject, ctx: &mut Context| -> Option<boa_gc::Gc<CodeBlock>> {
        let lazy_cb = {
            let f = obj.downcast_ref::<OrdinaryFunction>()?;
            if !f.code.is_lazy() {
                return Some(f.code.clone());
            }
            if let Some(c) = f.code.compiled.borrow().as_ref() {
                return Some(c.clone());
            }
            f.code.clone()
        };
        let compiled = lazy_cb.compile_lazy(ctx.interner_mut());
        if let Some(mut f_mut) = obj.downcast_mut::<OrdinaryFunction>() {
            f_mut.code = compiled.clone();
        }
        Some(compiled)
    };

    let id_cb = ensure_compiled(&id_fn_obj, ctx)?;
    let LeafFastPath::ReturnArgPropIfTruthy { prop_ic: id_prop_ic } = id_cb.leaf_fast_path else {
        return None;
    };

    let type_cb = ensure_compiled(&type_fn_obj, ctx)?;
    let LeafFastPath::ObjectToStringSlice {
        global_ic,
        start: 8,
        end: -1,
        ..
    } = type_cb.leaf_fast_path
    else {
        return None;
    };
    let g_ic = type_cb.ic.get(global_ic as usize)?;
    if !OrdinaryObject::obj_to_string_slice_fast_check(ctx, ic_epoch, caller_realm_addr, g_ic) {
        return None;
    }

    // Optional guard fast path when `cb` is a `GuardArgStrictEqEnv { arg_idx: 1, bind_idx }`.
    let cb_compiled = ensure_compiled(&cb_obj, ctx)?;
    let global_env = ctx.vm.frame().realm.environment();
    let (cb_guard_env_bind, cb_guard_expected) = {
        let f = cb_obj.downcast_ref::<OrdinaryFunction>()?;
        if let LeafFastPath::GuardArgStrictEqEnv {
            arg_idx: 1,
            bind_idx,
        } = cb_compiled.leaf_fast_path
        {
            if f.environments
                .current_declarative_ref(global_env)
                .is_some_and(|e| !e.with() && !e.poisoned())
            {
                let loc = &cb_compiled.bindings[bind_idx as usize];
                if let Some(exp) = f.environments.get_static_binding_direct(global_env, loc) {
                    (Some((cb_obj.clone(), bind_idx)), Some(exp))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    };

    // Verify clean prototypes for `Object.prototype` and `Array.prototype`.
    let ctors = ctx.vm.frame().realm.intrinsics().constructors();
    let obj_proto = ctors.object().prototype();
    let arr_proto = ctors.array().prototype();
    let re_proto = ctors.regexp().prototype();
    let fn_proto = ctors.function().prototype();
    if !FastForIn::object_proto_has_no_enum(ctx) {
        return None;
    }
    let arr_proto_clean = FastForIn::is_ordinary_for_in(&arr_proto)
        && FastForIn::has_no_enumerable_own_properties(&arr_proto)
        && unsafe { arr_proto.as_ref_fast() }
            .shape()
            .with_prototype(|gp| gp.is_some_and(|gp| JsObject::equals(gp, &obj_proto)));

    if !is_clean_walk_target(&target_obj, &obj_proto, &arr_proto, arr_proto_clean) {
        return None;
    }

    // Resolve `visited = visited || {}`. When omitted/falsy, keep a local `Vec<bool>`
    // bitset instead of allocating a JS object unless a fallback call materializes it.
    let visited = if visited_arg.to_boolean() {
        let vo = visited_arg.as_object()?;
        if !vo.is::<OrdinaryObject>()
            || !std::ptr::fn_addr_eq(vo.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__)
            || !std::ptr::fn_addr_eq(vo.vtable().__set__, ORDINARY_INTERNAL_METHODS.__set__)
        {
            return None;
        }
        let clean_vproto = unsafe { vo.as_ref_fast() }.shape().with_prototype(|p| {
            p.is_none_or(|p| JsObject::equals(p, &obj_proto))
        });
        if !clean_vproto {
            return None;
        }
        Some(vo)
    } else {
        None
    };

    let id_prop_str = id_cb.ic[id_prop_ic as usize].name.clone();
    let id_prop_hash = {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        id_prop_str.hash(&mut h);
        h.finish()
    };
    let id_prop_key = PropertyKey::String(id_prop_str.clone());

    // Verify optional direct ID-minting plan: requires unmodified global `Object`,
    // intrinsic `Object.defineProperty`, clean `Object.prototype` (no descriptor keys
    // or `id_prop_key`), clean `Array.prototype` (no `id_prop_key`), and clean `id_fn` env.
    let id_mint_counter = if let Some(GraphWalkMeta::IdMint(mint_plan)) = id_cb.graph_walk.as_deref()
        && mint_plan.prop_name == id_prop_str
    {
        let global_obj = ctx.realm().global_object();
        let obj_ctor = ctx.realm().intrinsics().constructors().object().constructor();
        let global_object_ok = lookup_own_ordinary_data(
            global_obj,
            &PropertyKey::String(js_string!("Object")),
        )
        .and_then(|v| v.as_object())
        .is_some_and(|o| JsObject::equals(&o, &obj_ctor));
        let define_prop_ok = global_object_ok
            && lookup_own_ordinary_data(
                &obj_ctor,
                &PropertyKey::String(js_string!("defineProperty")),
            )
            .and_then(|v| v.as_object())
            .is_some_and(|f| {
                f.downcast_ref::<NativeFunctionObject>()
                    .is_some_and(|nf| nf.f.is_fn_ptr(OrdinaryObject::define_property))
            });
        let protos_ok = define_prop_ok && {
            let obj_p = unsafe { obj_proto.as_ref_fast() }.shape();
            let arr_p = unsafe { arr_proto.as_ref_fast() }.shape();
            obj_p.lookup(&id_prop_key).is_none()
                && arr_p.lookup(&id_prop_key).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("value"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("writable"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("enumerable"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("configurable"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("get"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("set"))).is_none()
        };
        let env_ok = protos_ok
            && id_fn_obj.downcast_ref::<OrdinaryFunction>().is_some_and(|f| {
                let global_env = ctx.realm().environment();
                f.environments
                    .current_declarative_ref(global_env)
                    .is_some_and(|e| !e.with() && !e.poisoned())
                    && f.environments
                        .get_static_binding_direct(global_env, &mint_plan.counter_binding)
                        .and_then(|v| v.as_i32())
                        .is_some()
            });
        env_ok.then(|| mint_plan.counter_binding.clone())
    } else {
        None
    };

    let max_depth = ctx
        .vm
        .runtime_limits
        .recursion_limit()
        .saturating_sub(ctx.vm.frames.len() + ctx.vm.host_call_depth + 4)
        .min(96);
    let loop_limit = ctx.vm.runtime_limits.loop_iteration_limit();

    let mut rt = WalkRuntime {
        plan,
        walk_fn,
        cb: cb_obj,
        cb_guard_env_bind,
        cb_guard_expected,
        holder: holder_obj,
        id_fn: id_fn_obj,
        id_mint_counter,
        id_prop_key,
        id_prop_hash,
        id_slot_cache: [(0, 0); 256],
        shape_keys_cache: [const { (0, None) }; 128],
        visited,
        local_visited: Vec::new(),
        obj_proto,
        arr_proto,
        re_proto,
        fn_proto,
        arr_proto_clean,
        ic_epoch: boa_gc::collection_epoch(),
        loop_iter: 0,
        loop_limit,
        max_depth,
    };

    Some(rt.walk_node(target_obj, key_arg, 0, ctx).map(|()| JsValue::undefined()))
}

/// Matches `a = expr` (plain assignment to identifier `lhs_sym`).
#[inline]
fn match_ident_assign(expr: &Expression, lhs_sym: Sym) -> Option<&Expression> {
    let Expression::Assign(a) = expr.flatten() else {
        return None;
    };
    if a.op() != AssignOp::Assign {
        return None;
    }
    let AssignTarget::Identifier(id) = a.lhs() else {
        return None;
    };
    (id.sym() == lhs_sym).then(|| a.rhs())
}

/// Matches `a = expr` and returns `(lhs_sym, rhs)`.
#[inline]
fn match_any_ident_assign(expr: &Expression) -> Option<(Sym, &Expression)> {
    let Expression::Assign(a) = expr.flatten() else {
        return None;
    };
    if a.op() != AssignOp::Assign {
        return None;
    }
    let AssignTarget::Identifier(id) = a.lhs() else {
        return None;
    };
    Some((id.sym(), a.rhs()))
}

/// Matches `target[idx_var]` where both `target` and `idx_var` are identifiers.
#[inline]
fn is_ident_bracket_ident(expr: &Expression, target_sym: Sym, idx_sym: Sym) -> bool {
    prop_expr(expr)
        .is_some_and(|(t, k)| ident_sym(t) == Some(target_sym) && ident_sym(k) == Some(idx_sym))
}

/// Matches `target[idx_var] = val_expr` and returns `val_expr`.
#[inline]
fn match_bracket_assign(expr: &Expression, target_sym: Sym, idx_sym: Sym) -> Option<&Expression> {
    let Expression::Assign(a) = expr.flatten() else {
        return None;
    };
    if a.op() != AssignOp::Assign {
        return None;
    }
    let AssignTarget::Access(PropertyAccess::Simple(acc)) = a.lhs() else {
        return None;
    };
    if ident_sym(acc.target()) != Some(target_sym) {
        return None;
    }
    let PropertyAccessField::Expr(key_e) = acc.field() else {
        return None;
    };
    (ident_sym(key_e) == Some(idx_sym)).then(|| a.rhs())
}

/// Matches `outer.<holder>.<method>(arg_sym)` and returns `(outer, holder, method)`.
fn match_holder_method_call1(expr: &Expression, arg_sym: Sym) -> Option<(Sym, Sym, Sym)> {
    let Expression::Call(call) = expr.flatten() else {
        return None;
    };
    if call.args().len() != 1 || ident_sym(&call.args()[0]) != Some(arg_sym) {
        return None;
    }
    let (holder_expr, method_sym) = prop_const_sym(call.function())?;
    let (outer_expr, holder_sym) = prop_const_sym(holder_expr)?;
    let outer_sym = ident_sym(outer_expr)?;
    Some((outer_sym, holder_sym, method_sym))
}

/// Matches `visited = visited || {}`.
fn is_visited_default_init(expr: &Expression, visited_sym: Sym) -> bool {
    let Some(rhs) = match_ident_assign(expr, visited_sym) else {
        return false;
    };
    let Expression::Binary(or_bin) = rhs.flatten() else {
        return false;
    };
    if or_bin.op() != BinaryOp::Logical(LogicalOp::Or) {
        return false;
    }
    if ident_sym(or_bin.lhs()) != Some(visited_sym) {
        return false;
    }
    matches!(
        or_bin.rhs().flatten(),
        Expression::ObjectLiteral(obj) if obj.properties().is_empty()
    )
}

/// Matches `self_sym(arg0, visited_sym)` where `arg0` satisfies `pred`.
fn match_recursive_clone_call<F: FnOnce(&Expression) -> bool>(
    expr: &Expression,
    self_sym: Sym,
    visited_sym: Sym,
    arg0_pred: F,
) -> bool {
    let Expression::Call(call) = expr.flatten() else {
        return false;
    };
    ident_sym(call.function()) == Some(self_sym)
        && call.args().len() == 2
        && arg0_pred(&call.args()[0])
        && ident_sym(&call.args()[1]) == Some(visited_sym)
}

/// Matches a `forEach` callback `function(el, idx) { out[idx] = self(el, visited); }`.
fn match_array_clone_foreach_cb(
    expr: &Expression,
    out_var: Sym,
    self_sym: Sym,
    visited_sym: Sym,
) -> bool {
    let (params, body_items) = match expr.flatten() {
        Expression::FunctionExpression(f) => {
            if !f.parameters().is_simple() || f.parameters().as_ref().len() != 2 {
                return false;
            }
            (f.parameters(), f.body().statement_list().statements())
        }
        Expression::ArrowFunction(a) => {
            if !a.parameters().is_simple() || a.parameters().as_ref().len() != 2 {
                return false;
            }
            (a.parameters(), a.body().statement_list().statements())
        }
        _ => return false,
    };
    let (Binding::Identifier(p0), Binding::Identifier(p1)) = (
        params.as_ref()[0].variable().binding(),
        params.as_ref()[1].variable().binding(),
    ) else {
        return false;
    };
    let el_sym = p0.sym();
    let idx_sym = p1.sym();
    if body_items.len() != 1 {
        return false;
    }
    let StatementListItem::Statement(stmt) = &body_items[0] else {
        return false;
    };
    let assign_expr = match stmt.as_ref() {
        Statement::Expression(e) => e,
        Statement::Return(r) => {
            let Some(e) = r.target() else {
                return false;
            };
            e
        }
        _ => return false,
    };
    let Some(rhs) = match_bracket_assign(assign_expr, out_var, idx_sym) else {
        return false;
    };
    match_recursive_clone_call(rhs, self_sym, visited_sym, |a0| ident_sym(a0) == Some(el_sym))
}

/// Attempts to recognize a generic recursive cycle-preserving deep-cloner function from its AST.
pub(crate) fn detect_for_in_graph_clone(
    self_name: Option<Sym>,
    parameters: &FormalParameterList,
    body: &StatementList,
    lexical_scope: &Scope,
    interner: &Interner,
) -> Option<Box<ForInGraphClonePlan>> {
    let self_sym = self_name?;
    if !parameters.is_simple() || parameters.as_ref().len() != 2 {
        return None;
    }
    let (Binding::Identifier(p0), Binding::Identifier(p1)) = (
        parameters.as_ref()[0].variable().binding(),
        parameters.as_ref()[1].variable().binding(),
    ) else {
        return None;
    };
    let src_param = p0.sym();
    let visited_param = p1.sym();
    let items = body.statements();
    if items.len() != 2 {
        return None;
    }

    // Statement 0: `var out, id;` (2 uninitialized local vars in either order).
    let StatementListItem::Statement(stmt0) = &items[0] else {
        return None;
    };
    let Statement::Var(var_decl) = stmt0.as_ref() else {
        return None;
    };
    let vars = var_decl.0.as_ref();
    if vars.len() != 2 || vars[0].init().is_some() || vars[1].init().is_some() {
        return None;
    }
    let (Binding::Identifier(v0), Binding::Identifier(v1)) = (vars[0].binding(), vars[1].binding())
    else {
        return None;
    };
    let (v0_sym, v1_sym) = (v0.sym(), v1.sym());

    // Statement 1: `switch (visited = visited || {}, outer.holder.typeFn(src)) { ... }`
    let StatementListItem::Statement(stmt1) = &items[1] else {
        return None;
    };
    let Statement::Switch(sw) = stmt1.as_ref() else {
        return None;
    };
    let Expression::Binary(sw_comma) = sw.val().flatten() else {
        return None;
    };
    if sw_comma.op() != BinaryOp::Comma || !is_visited_default_init(sw_comma.lhs(), visited_param) {
        return None;
    }
    let (outer_sym, holder_sym, type_fn_sym) = match_holder_method_call1(sw_comma.rhs(), src_param)?;

    if sw.cases().len() != 3 {
        return None;
    }
    let mut obj_case = None;
    let mut arr_case = None;
    let mut def_case = None;
    for c in sw.cases() {
        match c.condition() {
            None => def_case = Some(c.body()),
            Some(cond) => {
                let tag_sym = string_lit_sym(cond)?;
                match interner.resolve_expect(tag_sym).utf8()? {
                    "Object" => obj_case = Some(c.body()),
                    "Array" => arr_case = Some(c.body()),
                    _ => return None,
                }
            }
        }
    }
    let (obj_body, arr_body, def_body) = (obj_case?, arr_case?, def_case?);

    // `default: return src;`
    if def_body.statements().len() != 1 {
        return None;
    }
    let StatementListItem::Statement(def_s) = &def_body.statements()[0] else {
        return None;
    };
    let Statement::Return(def_ret) = def_s.as_ref() else {
        return None;
    };
    if ident_sym(def_ret.target()?) != Some(src_param) {
        return None;
    }

    // `case "Object":`
    // 0: `if (id = outer.holder.idFn(src), visited[id]) return visited[id];`
    // 1: `for (var k in out = {}, visited[id] = out, src) src.hasOwnProperty(k) && (out[k] = self(src[k], visited));`
    // 2: `return out;`
    let obj_stmts = obj_body.statements();
    if obj_stmts.len() != 3 {
        return None;
    }
    let (
        StatementListItem::Statement(os0),
        StatementListItem::Statement(os1),
        StatementListItem::Statement(os2),
    ) = (&obj_stmts[0], &obj_stmts[1], &obj_stmts[2])
    else {
        return None;
    };
    let Statement::If(if_seen) = os0.as_ref() else {
        return None;
    };
    if if_seen.else_node().is_some() {
        return None;
    }
    let Expression::Binary(if_comma) = if_seen.cond().flatten() else {
        return None;
    };
    if if_comma.op() != BinaryOp::Comma {
        return None;
    }
    let (id_var, id_rhs) = match_any_ident_assign(if_comma.lhs())?;
    if id_var != v0_sym && id_var != v1_sym {
        return None;
    }
    let out_var = if id_var == v0_sym { v1_sym } else { v0_sym };
    let (id_outer, id_holder, id_fn_sym) = match_holder_method_call1(id_rhs, src_param)?;
    if id_outer != outer_sym || id_holder != holder_sym {
        return None;
    }
    if !is_ident_bracket_ident(if_comma.rhs(), visited_param, id_var) {
        return None;
    }
    let ret_seen = match if_seen.body() {
        Statement::Return(r) => r,
        Statement::Block(b) => {
            let stmts = b.statement_list().statements();
            if stmts.len() != 1 {
                return None;
            }
            let StatementListItem::Statement(s) = &stmts[0] else {
                return None;
            };
            let Statement::Return(r) = s.as_ref() else {
                return None;
            };
            r
        }
        _ => return None,
    };
    if !is_ident_bracket_ident(ret_seen.target()?, visited_param, id_var) {
        return None;
    }

    // Statement 1 of `case "Object"`: `for (var k in out = {}, visited[id] = out, src) ...`
    let Statement::ForInLoop(for_in) = os1.as_ref() else {
        return None;
    };
    let IterableLoopInitializer::Var(k_var) = for_in.initializer() else {
        return None;
    };
    if k_var.init().is_some() {
        return None;
    }
    let Binding::Identifier(k_ident) = k_var.binding() else {
        return None;
    };
    let key_var = k_ident.sym();
    // Target: `((out = {}, visited[id] = out), src)`
    let Expression::Binary(tgt_outer) = for_in.target().flatten() else {
        return None;
    };
    if tgt_outer.op() != BinaryOp::Comma || ident_sym(tgt_outer.rhs()) != Some(src_param) {
        return None;
    }
    let Expression::Binary(tgt_inner) = tgt_outer.lhs().flatten() else {
        return None;
    };
    if tgt_inner.op() != BinaryOp::Comma {
        return None;
    }
    let out_init = match_ident_assign(tgt_inner.lhs(), out_var)?;
    if !matches!(out_init.flatten(), Expression::ObjectLiteral(o) if o.properties().is_empty()) {
        return None;
    }
    let vis_val = match_bracket_assign(tgt_inner.rhs(), visited_param, id_var)?;
    if ident_sym(vis_val) != Some(out_var) {
        return None;
    }

    // Loop body: `src.hasOwnProperty(k) && (out[k] = self(src[k], visited))`
    // or `if (src.hasOwnProperty(k)) out[k] = self(src[k], visited);`
    let (hop_check, assign_body) = match for_in.body() {
        Statement::Expression(e) => {
            let Expression::Binary(and_bin) = e.flatten() else {
                return None;
            };
            if and_bin.op() != BinaryOp::Logical(LogicalOp::And) {
                return None;
            }
            (and_bin.lhs(), and_bin.rhs())
        }
        Statement::If(if_s) if if_s.else_node().is_none() => {
            let body_e = match if_s.body() {
                Statement::Expression(e) => e,
                Statement::Block(b) => {
                    let stmts = b.statement_list().statements();
                    if stmts.len() != 1 {
                        return None;
                    }
                    let StatementListItem::Statement(s) = &stmts[0] else {
                        return None;
                    };
                    let Statement::Expression(e) = s.as_ref() else {
                        return None;
                    };
                    e
                }
                _ => return None,
            };
            (if_s.cond(), body_e)
        }
        _ => return None,
    };
    let Expression::Call(hop_call) = hop_check.flatten() else {
        return None;
    };
    let (hop_tgt, hop_name) = prop_const_sym(hop_call.function())?;
    if ident_sym(hop_tgt) != Some(src_param)
        || interner.resolve_expect(hop_name).utf8() != Some("hasOwnProperty")
        || hop_call.args().len() != 1
        || ident_sym(&hop_call.args()[0]) != Some(key_var)
    {
        return None;
    }
    let clone_rhs = match_bracket_assign(assign_body, out_var, key_var)?;
    if !match_recursive_clone_call(clone_rhs, self_sym, visited_param, |a0| {
        is_ident_bracket_ident(a0, src_param, key_var)
    }) {
        return None;
    }

    // Statement 2 of `case "Object"`: `return out;`
    let Statement::Return(obj_ret) = os2.as_ref() else {
        return None;
    };
    if ident_sym(obj_ret.target()?) != Some(out_var) {
        return None;
    }

    // `case "Array":`
    // `return id = outer.holder.idFn(src), visited[id] ? visited[id] : (out = [], visited[id] = out, src.forEach(function(el, idx) { out[idx] = self(el, visited); }), out);`
    let arr_stmts = arr_body.statements();
    if arr_stmts.len() != 1 {
        return None;
    }
    let StatementListItem::Statement(as0) = &arr_stmts[0] else {
        return None;
    };
    let Statement::Return(arr_ret) = as0.as_ref() else {
        return None;
    };
    let Expression::Binary(arr_comma) = arr_ret.target()?.flatten() else {
        return None;
    };
    if arr_comma.op() != BinaryOp::Comma {
        return None;
    }
    let arr_id_rhs = match_ident_assign(arr_comma.lhs(), id_var)?;
    let (a_outer, a_holder, a_id_fn) = match_holder_method_call1(arr_id_rhs, src_param)?;
    if a_outer != outer_sym || a_holder != holder_sym || a_id_fn != id_fn_sym {
        return None;
    }
    let Expression::Conditional(cond) = arr_comma.rhs().flatten() else {
        return None;
    };
    if !is_ident_bracket_ident(cond.condition(), visited_param, id_var)
        || !is_ident_bracket_ident(cond.if_true(), visited_param, id_var)
    {
        return None;
    }
    // `if_false`: `(((out = [], visited[id] = out), src.forEach(cb)), out)`
    let Expression::Binary(c3) = cond.if_false().flatten() else {
        return None;
    };
    if c3.op() != BinaryOp::Comma || ident_sym(c3.rhs()) != Some(out_var) {
        return None;
    }
    let Expression::Binary(c2) = c3.lhs().flatten() else {
        return None;
    };
    if c2.op() != BinaryOp::Comma {
        return None;
    }
    let Expression::Call(fe_call) = c2.rhs().flatten() else {
        return None;
    };
    let (fe_tgt, fe_name) = prop_const_sym(fe_call.function())?;
    if ident_sym(fe_tgt) != Some(src_param)
        || interner.resolve_expect(fe_name).utf8() != Some("forEach")
        || fe_call.args().len() != 1
        || !match_array_clone_foreach_cb(&fe_call.args()[0], out_var, self_sym, visited_param)
    {
        return None;
    }
    let Expression::Binary(c1) = c2.lhs().flatten() else {
        return None;
    };
    if c1.op() != BinaryOp::Comma {
        return None;
    }
    let arr_init = match_ident_assign(c1.lhs(), out_var)?;
    if !matches!(arr_init.flatten(), Expression::ArrayLiteral(a) if a.as_ref().is_empty()) {
        return None;
    }
    let arr_vis_val = match_bracket_assign(c1.rhs(), visited_param, id_var)?;
    if ident_sym(arr_vis_val) != Some(out_var) {
        return None;
    }

    let outer_name = outer_sym.to_js_string(interner);
    let outer_ref = lexical_scope.get_identifier_reference(outer_name);
    let outer_binding = outer_ref.locator();
    if !matches!(
        outer_binding.scope(),
        BindingLocatorScope::Stack(_) | BindingLocatorScope::GlobalDeclarative
    ) {
        return None;
    }

    Some(Box::new(ForInGraphClonePlan {
        outer_binding,
        holder_prop: holder_sym.to_js_string(interner),
        id_fn_prop: id_fn_sym.to_js_string(interner),
        type_fn_prop: type_fn_sym.to_js_string(interner),
    }))
}

/// Cached clone metadata for a `SharedShape`: target shape for fresh `{}` with all enumerable
/// own data properties in enumeration order, plus source storage slot indices.
type CachedCloneShape = Rc<(crate::object::shape::Shape, Box<[u32]>)>;

struct CloneRuntime {
    clone_fn: JsObject,
    holder: JsObject,
    id_fn: JsObject,
    id_mint_counter: Option<BindingLocator>,
    id_prop_key: PropertyKey,
    id_prop_hash: u64,
    id_slot_cache: [(usize, u32); 256],
    /// Direct-mapped cache `src_shape_addr -> Option<CachedCloneShape>` (`None` = not fast-cloneable).
    clone_shape_cache: [(usize, Option<CachedCloneShape>); 128],
    visited: Option<JsObject>,
    local_visited: Vec<Option<JsObject>>,
    obj_proto: JsObject,
    arr_proto: JsObject,
    re_proto: JsObject,
    fn_proto: JsObject,
    arr_proto_clean: bool,
    ic_epoch: u64,
    loop_iter: u64,
    loop_limit: u64,
    max_depth: usize,
}

impl CloneRuntime {
    #[inline]
    fn refresh_epoch(&mut self) {
        let now = boa_gc::collection_epoch();
        if now != self.ic_epoch {
            self.ic_epoch = now;
            self.id_slot_cache = [(0, 0); 256];
            for slot in &mut self.clone_shape_cache {
                *slot = (0, None);
            }
        }
    }

    fn materialize_visited(&mut self, ctx: &Context) -> JsObject {
        if let Some(ref v) = self.visited {
            return v.clone();
        }
        let vo = ctx
            .intrinsics()
            .templates()
            .ordinary_object()
            .create(OrdinaryObject, Vec::new());
        if !self.local_visited.is_empty() {
            let mut bm = vo.borrow_mut();
            let props = bm.properties_mut();
            for (id, entry) in self.local_visited.iter().enumerate() {
                if let Some(obj) = entry {
                    let _ = props.set_ordinary_indexed_value(id as u32, &JsValue::new(obj.clone()));
                }
            }
        }
        self.visited = Some(vo.clone());
        vo
    }

    #[inline]
    fn read_fast_id(&mut self, obj: &JsObject, ctx: &Context) -> FastId {
        self.refresh_epoch();
        let borrowed = unsafe { obj.as_ref_fast() };
        let shape = borrowed.shape();
        if shape.is_shared() {
            let shape_addr = shape.to_addr_usize();
            let cache_idx = ((shape_addr >> 6) ^ (shape_addr >> 14)) & 255;
            let entry = self.id_slot_cache[cache_idx];
            let slot_idx = if entry.0 == shape_addr {
                if entry.1 == u32::MAX {
                    return FastId::Absent;
                }
                entry.1 as usize
            } else {
                let vm_idx = ((shape_addr >> 6) ^ (shape_addr >> 13))
                    & (crate::vm::GRAPH_WALK_ID_CACHE_SIZE - 1);
                let vm_hit = ctx
                    .vm
                    .graph_walk_id_cache
                    .borrow()
                    .as_deref()
                    .and_then(|table| {
                        let e = table[vm_idx];
                        (e.0 == self.ic_epoch && e.1 == shape_addr && e.2 == self.id_prop_hash)
                            .then_some(e.3)
                    });
                let resolved = if let Some(s) = vm_hit {
                    s
                } else {
                    let s = match shape.lookup(&self.id_prop_key) {
                        Some(slot) if !slot.attributes.is_accessor_descriptor() => slot.index,
                        None => u32::MAX,
                        Some(_) => return FastId::Slow,
                    };
                    let mut guard = ctx.vm.graph_walk_id_cache.borrow_mut();
                    let table = guard.get_or_insert_with(|| {
                        vec![(u64::MAX, 0usize, 0u64, 0u32); crate::vm::GRAPH_WALK_ID_CACHE_SIZE]
                            .into_boxed_slice()
                    });
                    table[vm_idx] = (self.ic_epoch, shape_addr, self.id_prop_hash, s);
                    s
                };
                self.id_slot_cache[cache_idx] = (shape_addr, resolved);
                if resolved == u32::MAX {
                    return FastId::Absent;
                }
                resolved as usize
            };
            let Some(v) = borrowed.properties().storage.get(slot_idx) else {
                return FastId::Slow;
            };
            let Some(n) = v.as_i32() else {
                return FastId::Slow;
            };
            return if n > 0 {
                FastId::Found(n as u32)
            } else {
                FastId::Slow
            };
        }
        let Some(slot) = shape.lookup(&self.id_prop_key) else {
            return FastId::Absent;
        };
        if slot.attributes.is_accessor_descriptor() {
            return FastId::Slow;
        }
        let Some(v) = borrowed.properties().storage.get(slot.index as usize) else {
            return FastId::Slow;
        };
        let Some(n) = v.as_i32() else {
            return FastId::Slow;
        };
        if n > 0 {
            FastId::Found(n as u32)
        } else {
            FastId::Slow
        }
    }

    /// Resolves or mints the positive integer ID for `obj`. Returns `Ok(Some(id))` on the fast
    /// numeric path, or `Ok(None)` if a non-numeric/slow ID requires JS fallback.
    #[inline]
    fn get_or_mint_id(&mut self, obj: &JsObject, ctx: &mut Context) -> JsResult<Option<u32>> {
        match self.read_fast_id(obj, ctx) {
            FastId::Found(id) => return Ok(Some(id)),
            FastId::Absent => {
                if let Some(ref ctr_loc) = self.id_mint_counter {
                    let can_direct_mint = {
                        let b = unsafe { obj.as_ref_fast() };
                        b.extensible()
                            && (std::ptr::fn_addr_eq(
                                obj.vtable().__define_own_property__,
                                ORDINARY_INTERNAL_METHODS.__define_own_property__,
                            ) || obj.is_array())
                    };
                    if can_direct_mint {
                        let global_env = ctx.realm().environment();
                        let minted_opt =
                            self.id_fn.downcast_ref::<OrdinaryFunction>().and_then(|f| {
                                let cur =
                                    f.environments.get_static_binding_direct(global_env, ctr_loc)?;
                                let next = cur.as_i32()?.checked_add(1)?;
                                if next <= 0 {
                                    return None;
                                }
                                f.environments
                                    .set_static_binding_direct(
                                        global_env,
                                        ctr_loc,
                                        JsValue::new(next),
                                    )
                                    .ok()?;
                                Some(next)
                            });
                        if let Some(next_id) = minted_opt {
                            let minted_shape = {
                                let mut bm = obj.borrow_mut();
                                let props = bm.properties_mut();
                                let next_shape =
                                    props.shape.insert_property_transition(TransitionKey {
                                        property_key: self.id_prop_key.clone(),
                                        attributes: SlotAttributes::empty(),
                                    });
                                let new_slot_idx = props.storage.len() as u32;
                                let shared_addr = next_shape
                                    .is_shared()
                                    .then(|| (next_shape.to_addr_usize(), new_slot_idx));
                                props.shape = next_shape;
                                props.storage.push(JsValue::new(next_id));
                                shared_addr
                            };
                            if let Some((new_addr, new_slot)) = minted_shape {
                                let cache_idx = ((new_addr >> 6) ^ (new_addr >> 14)) & 255;
                                self.id_slot_cache[cache_idx] = (new_addr, new_slot);
                            }
                            return Ok(Some(next_id as u32));
                        }
                    }
                }
            }
            FastId::Slow => {}
        }
        let id_val = self.id_fn.call(
            &JsValue::new(self.holder.clone()),
            &[JsValue::new(obj.clone())],
            ctx,
        )?;
        self.refresh_epoch();
        if let Some(n) = id_val.as_i32()
            && n > 0
        {
            return Ok(Some(n as u32));
        }
        Ok(None)
    }

    #[inline]
    fn lookup_visited(&self, id: u32, ctx: &mut Context) -> JsResult<Option<JsValue>> {
        if let Some(ref vo) = self.visited {
            let fast = {
                let vb = unsafe { vo.as_ref_fast() };
                vb.properties().get_fast_indexed_property(id, true)
            };
            if let Some(v) = fast {
                return Ok(v.to_boolean().then_some(v));
            }
            return Ok(None);
        }
        let idx = id as usize;
        if let Some(Some(obj)) = self.local_visited.get(idx) {
            return Ok(Some(JsValue::new(obj.clone())));
        }
        let _ = ctx;
        Ok(None)
    }

    #[inline]
    fn store_visited(&mut self, id: u32, cloned: &JsObject, ctx: &mut Context) -> JsResult<()> {
        if let Some(ref vo) = self.visited {
            if vo
                .borrow_mut()
                .properties_mut()
                .set_ordinary_indexed_value(id, &JsValue::new(cloned.clone()))
            {
                return Ok(());
            }
            vo.set(PropertyKey::from(id), JsValue::new(cloned.clone()), true, ctx)?;
            return Ok(());
        }
        let idx = id as usize;
        if idx < 65_536 {
            if idx >= self.local_visited.len() {
                self.local_visited.resize(idx + 1, None);
            }
            self.local_visited[idx] = Some(cloned.clone());
            return Ok(());
        }
        let vo = self.materialize_visited(ctx);
        vo.set(PropertyKey::from(id), JsValue::new(cloned.clone()), true, ctx)?;
        Ok(())
    }

    /// Resolves or builds the cached `(dst_shape, src_slot_indices)` for cloning a `SharedShape`
    /// ordinary object with only enumerable own data properties (no accessors, no `hasOwnProperty`,
    /// no `__proto__`). Returns `None` if slow fallback is required.
    fn get_cached_clone_shape(
        &mut self,
        src_shape_addr: usize,
        src_shape: &crate::object::shape::Shape,
        ctx: &Context,
    ) -> Option<CachedCloneShape> {
        let cache_idx = ((src_shape_addr >> 6) ^ (src_shape_addr >> 13)) & 127;
        if self.clone_shape_cache[cache_idx].0 == src_shape_addr {
            return self.clone_shape_cache[cache_idx].1.clone();
        }
        let mut dst_shape: crate::object::shape::Shape = ctx
            .intrinsics()
            .templates()
            .ordinary_object()
            .shape()
            .clone()
            .into();
        let mut src_slots = Vec::new();
        let mut ok = true;
        let data_attrs =
            SlotAttributes::WRITABLE | SlotAttributes::ENUMERABLE | SlotAttributes::CONFIGURABLE;
        src_shape.for_each_property(|key, slot| {
            if let PropertyKey::String(s) = key {
                if s == &crate::js_str!("hasOwnProperty") {
                    ok = false;
                    return false;
                }
                if slot.attributes.contains(SlotAttributes::ENUMERABLE) {
                    if slot.attributes.is_accessor_descriptor()
                        || s == &crate::js_str!("__proto__")
                    {
                        ok = false;
                        return false;
                    }
                    let next = dst_shape.insert_property_transition(TransitionKey {
                        property_key: PropertyKey::String(s.clone()),
                        attributes: data_attrs,
                    });
                    dst_shape = next;
                    src_slots.push(slot.index);
                }
            }
            true
        });
        let res = (ok && dst_shape.is_shared())
            .then(|| Rc::new((dst_shape, src_slots.into_boxed_slice())));
        self.clone_shape_cache[cache_idx] = (src_shape_addr, res.clone());
        res
    }

    fn fallback_clone(&mut self, val: JsValue, ctx: &mut Context) -> JsResult<JsValue> {
        let vo = self.materialize_visited(ctx);
        let prev_skip = ctx.vm.skip_graph_clone_once;
        ctx.vm.skip_graph_clone_once = true;
        let res = self
            .clone_fn
            .call(&JsValue::undefined(), &[val, JsValue::new(vo)], ctx);
        ctx.vm.skip_graph_clone_once = prev_skip;
        self.refresh_epoch();
        res
    }

    fn clone_val(&mut self, val: &JsValue, depth: usize, ctx: &mut Context) -> JsResult<JsValue> {
        let Some(obj_ref) = val.as_object_borrowed() else {
            return Ok(val.clone());
        };
        let is_obj = match classify_object_or_array_obj(
            &obj_ref,
            &self.obj_proto,
            &self.arr_proto,
            &self.re_proto,
            &self.fn_proto,
        ) {
            Ok(Some(b)) => b,
            Ok(None) => return Ok(val.clone()),
            Err(()) => {
                let Some(tag_v) = OrdinaryObject::fast_to_string_tag_unchecked(val, ctx) else {
                    return Ok(val.clone());
                };
                let Some(s) = tag_v.as_string() else {
                    return Ok(val.clone());
                };
                if s == crate::js_str!("Object") {
                    true
                } else if s == crate::js_str!("Array") {
                    false
                } else {
                    return Ok(val.clone());
                }
            }
        };
        let obj = obj_ref.clone();
        drop(obj_ref);
        self.clone_object(obj, is_obj, depth, ctx)
    }

    fn clone_object(
        &mut self,
        src: JsObject,
        is_obj: bool,
        depth: usize,
        ctx: &mut Context,
    ) -> JsResult<JsValue> {
        if depth >= self.max_depth
            || !is_clean_walk_target(&src, &self.obj_proto, &self.arr_proto, self.arr_proto_clean)
        {
            return self.fallback_clone(JsValue::new(src), ctx);
        }

        if is_obj {
            // Fast path for non-indexed `SharedShape` ordinary objects.
            let is_shared_non_indexed = {
                let b = unsafe { src.as_ref_fast() };
                b.properties().indexed_properties.is_empty() && b.shape().is_shared()
            };
            if !is_shared_non_indexed {
                return self.fallback_clone(JsValue::new(src), ctx);
            }
            let Some(id) = self.get_or_mint_id(&src, ctx)? else {
                return self.fallback_clone(JsValue::new(src), ctx);
            };
            if let Some(existing) = self.lookup_visited(id, ctx)? {
                return Ok(existing);
            }
            self.refresh_epoch();
            // Note: `get_or_mint_id` may have transitioned `src`'s shape (adding the ID property).
            let shape_info = {
                let b = unsafe { src.as_ref_fast() };
                if !b.shape().is_shared() {
                    None
                } else {
                    let addr = b.shape().to_addr_usize();
                    self.get_cached_clone_shape(addr, b.shape(), ctx)
                }
            };
            let Some(cached_shape) = shape_info else {
                return self.fallback_clone(JsValue::new(src), ctx);
            };
            let (ref dst_shape, ref src_slots) = *cached_shape;
            let prop_count = src_slots.len();
            self.loop_iter = self.loop_iter.wrapping_add(prop_count as u64);
            if self.loop_iter > self.loop_limit {
                return Err(RuntimeLimitError::LoopIteration.into());
            }
            // Allocate `res` with final target `SharedShape` and placeholder `undefined` storage,
            // then register in `visited[id]` BEFORE recursing so cyclic references resolve to `res`.
            let res = ctx
                .intrinsics()
                .templates()
                .ordinary_object()
                .create(OrdinaryObject, vec![JsValue::undefined(); prop_count]);
            res.borrow_mut().properties_mut().shape = dst_shape.clone();
            self.store_visited(id, &res, ctx)?;

            enum ChildWork {
                Leaf(JsValue),
                Object(JsObject, bool),
                Classify(JsValue),
            }

            for (dst_idx, &src_slot) in src_slots.iter().enumerate() {
                let work = {
                    let b = unsafe { src.as_ref_fast() };
                    let Some(child_ref) = b.properties().storage.get(src_slot as usize) else {
                        return self.fallback_clone(JsValue::new(src), ctx);
                    };
                    if let Some(child_obj_ref) = child_ref.as_object_borrowed() {
                        match classify_object_or_array_obj(
                            &child_obj_ref,
                            &self.obj_proto,
                            &self.arr_proto,
                            &self.re_proto,
                            &self.fn_proto,
                        ) {
                            Ok(None) => ChildWork::Leaf(child_ref.clone()),
                            Ok(Some(child_is_obj)) => {
                                ChildWork::Object(child_obj_ref.clone(), child_is_obj)
                            }
                            Err(()) => ChildWork::Classify(child_ref.clone()),
                        }
                    } else {
                        ChildWork::Leaf(child_ref.clone())
                    }
                };
                let cloned_child = match work {
                    ChildWork::Leaf(v) => v,
                    ChildWork::Object(child_obj, child_is_obj) => {
                        self.clone_object(child_obj, child_is_obj, depth + 1, ctx)?
                    }
                    ChildWork::Classify(child_val) => self.clone_val(&child_val, depth + 1, ctx)?,
                };
                let mut bm = res.borrow_mut();
                if let Some(slot) = bm.properties_mut().storage.get_mut(dst_idx) {
                    *slot = cloned_child;
                }
            }
            return Ok(JsValue::new(res));
        }

        // Fast path for dense `Array`s without enumerable own string properties.
        let dense_kind = {
            let b = unsafe { src.as_ref_fast() };
            if src.is_array() {
                let len_kind = match &b.properties().indexed_properties {
                    IndexedProperties::DenseI32(v) => Some((0u8, v.len())),
                    IndexedProperties::DenseF64(v) => Some((1u8, v.len())),
                    IndexedProperties::DenseElement(v) => Some((2u8, v.len())),
                    _ => None,
                };
                len_kind.filter(|_| {
                    let sh = b.shape();
                    let arr_tmpl_addr = ctx
                        .realm()
                        .intrinsics()
                        .templates()
                        .array()
                        .shape()
                        .to_addr_usize();
                    if sh.to_addr_usize() == arr_tmpl_addr {
                        true
                    } else {
                        let mut ok = true;
                        sh.for_each_property(|key, slot| {
                            if let PropertyKey::String(s) = key
                                && (s == &crate::js_str!("forEach")
                                    || slot.attributes.contains(SlotAttributes::ENUMERABLE))
                            {
                                ok = false;
                                return false;
                            }
                            true
                        });
                        ok
                    }
                })
            } else {
                None
            }
        };
        let Some((kind, len)) = dense_kind else {
            return self.fallback_clone(JsValue::new(src), ctx);
        };
        let Some(id) = self.get_or_mint_id(&src, ctx)? else {
            return self.fallback_clone(JsValue::new(src), ctx);
        };
        if let Some(existing) = self.lookup_visited(id, ctx)? {
            return Ok(existing);
        }
        self.loop_iter = self.loop_iter.wrapping_add(len as u64);
        if self.loop_iter > self.loop_limit {
            return Err(RuntimeLimitError::LoopIteration.into());
        }

        // Pure numeric dense arrays need zero recursion — clone backing buffer directly.
        if kind == 0 {
            let cloned_vec = match &unsafe { src.as_ref_fast() }.properties().indexed_properties {
                IndexedProperties::DenseI32(v) => v.clone(),
                _ => return self.fallback_clone(JsValue::new(src), ctx),
            };
            let res = ctx
                .intrinsics()
                .templates()
                .array()
                .create_with_indexed_properties(
                    Array,
                    [JsValue::new(len as u32)],
                    IndexedProperties::DenseI32(cloned_vec),
                );
            self.store_visited(id, &res, ctx)?;
            return Ok(JsValue::new(res));
        }
        if kind == 1 {
            let cloned_vec = match &unsafe { src.as_ref_fast() }.properties().indexed_properties {
                IndexedProperties::DenseF64(v) => v.clone(),
                _ => return self.fallback_clone(JsValue::new(src), ctx),
            };
            let res = ctx
                .intrinsics()
                .templates()
                .array()
                .create_with_indexed_properties(
                    Array,
                    [JsValue::new(len as u32)],
                    IndexedProperties::DenseF64(cloned_vec),
                );
            self.store_visited(id, &res, ctx)?;
            return Ok(JsValue::new(res));
        }

        // `DenseElement`: allocate output array, register in `visited[id]` for cycles, fill elements.
        let res = ctx
            .intrinsics()
            .templates()
            .array()
            .create_with_indexed_properties(
                Array,
                [JsValue::new(len as u32)],
                IndexedProperties::DenseElement(thin_vec::thin_vec![JsValue::undefined(); len]),
            );
        self.store_visited(id, &res, ctx)?;

        enum ElemWork {
            Leaf(JsValue),
            Object(JsObject, bool),
            Classify(JsValue),
        }

        for idx in 0..len {
            let work = {
                let b = unsafe { src.as_ref_fast() };
                let IndexedProperties::DenseElement(ref elems) = b.properties().indexed_properties
                else {
                    return self.fallback_clone(JsValue::new(src), ctx);
                };
                let Some(el_ref) = elems.get(idx) else {
                    return self.fallback_clone(JsValue::new(src), ctx);
                };
                if let Some(el_obj_ref) = el_ref.as_object_borrowed() {
                    match classify_object_or_array_obj(
                        &el_obj_ref,
                        &self.obj_proto,
                        &self.arr_proto,
                        &self.re_proto,
                        &self.fn_proto,
                    ) {
                        Ok(None) => ElemWork::Leaf(el_ref.clone()),
                        Ok(Some(el_is_obj)) => ElemWork::Object(el_obj_ref.clone(), el_is_obj),
                        Err(()) => ElemWork::Classify(el_ref.clone()),
                    }
                } else {
                    ElemWork::Leaf(el_ref.clone())
                }
            };
            let cloned_el = match work {
                ElemWork::Leaf(v) => v,
                ElemWork::Object(el_obj, el_is_obj) => {
                    self.clone_object(el_obj, el_is_obj, depth + 1, ctx)?
                }
                ElemWork::Classify(el_val) => self.clone_val(&el_val, depth + 1, ctx)?,
            };
            let mut bm = res.borrow_mut();
            if let IndexedProperties::DenseElement(ref mut dst_elems) =
                bm.properties_mut().indexed_properties
                && let Some(slot) = dst_elems.get_mut(idx)
            {
                *slot = cloned_el;
            } else {
                drop(bm);
                res.set(PropertyKey::from(idx as u32), cloned_el, true, ctx)?;
            }
        }
        Ok(JsValue::new(res))
    }
}

/// Attempts to execute a call to a `CodeBlock` with an attached [`ForInGraphClonePlan`].
///
/// Returns `None` if any runtime precondition fails before observable side effects
/// (caller falls through to normal bytecode execution), or `Some(JsResult<JsValue>)`
/// once cloning completes or throws.
#[inline(never)]
pub(crate) fn try_exec_for_in_graph_clone(
    cb: &CodeBlock,
    callee_env: &EnvironmentStack,
    clone_fn_val: &JsValue,
    args: &[JsValue],
    caller_realm_addr: usize,
    ic_epoch: u64,
    ctx: &mut Context,
) -> Option<JsResult<JsValue>> {
    let Some(GraphWalkMeta::Clone(plan)) = cb.graph_walk.as_deref() else {
        return None;
    };
    let clone_fn = clone_fn_val.as_object()?;
    if ctx.realm().addr() as usize != caller_realm_addr {
        return None;
    }

    let global_env = ctx.realm().environment();
    if callee_env.has_object_environment()
        || global_env.with()
        || global_env.poisoned()
        || callee_env
            .current_declarative_ref(global_env)
            .is_some_and(|e| e.with() || e.poisoned())
    {
        return None;
    }

    // Resolve `outer.<holder>.<idFn>` and `outer.<holder>.<typeFn>`.
    let outer_val = callee_env.get_static_binding_direct(global_env, &plan.outer_binding)?;
    let outer_obj = outer_val.as_object()?;
    let holder_obj = lookup_own_ordinary_data(&outer_obj, &PropertyKey::String(plan.holder_prop.clone()))?
        .as_object()?;
    let id_fn_obj = lookup_own_ordinary_data(&holder_obj, &PropertyKey::String(plan.id_fn_prop.clone()))?
        .as_object()?;
    let type_fn_obj = lookup_own_ordinary_data(&holder_obj, &PropertyKey::String(plan.type_fn_prop.clone()))?
        .as_object()?;

    let type_fn_ok = {
        let lazy_code = type_fn_obj
            .downcast_ref::<OrdinaryFunction>()
            .and_then(|f| f.code.is_lazy().then(|| f.code.clone()));
        if let Some(lc) = lazy_code {
            let compiled = lc.compile_lazy(ctx.interner_mut());
            if let Some(mut fm) = type_fn_obj.downcast_mut::<OrdinaryFunction>() {
                fm.code = compiled;
            }
        }
        type_fn_obj.downcast_ref::<OrdinaryFunction>().is_some_and(|f| {
            !f.code.is_lazy()
                && matches!(f.code.leaf_fast_path, LeafFastPath::ObjectToStringSlice { .. })
        })
    };
    if !type_fn_ok {
        return None;
    }

    let (id_cb, id_prop_ic) = {
        let lazy_code = id_fn_obj
            .downcast_ref::<OrdinaryFunction>()
            .and_then(|f| f.code.is_lazy().then(|| f.code.clone()));
        if let Some(lc) = lazy_code {
            let compiled = lc.compile_lazy(ctx.interner_mut());
            if let Some(mut fm) = id_fn_obj.downcast_mut::<OrdinaryFunction>() {
                fm.code = compiled;
            }
        }
        id_fn_obj.downcast_ref::<OrdinaryFunction>().and_then(|f| {
            if f.code.is_lazy() {
                return None;
            }
            if let LeafFastPath::ReturnArgPropIfTruthy { prop_ic } = f.code.leaf_fast_path {
                Some((f.code.clone(), prop_ic))
            } else {
                None
            }
        })?
    };

    // Verify unmodified intrinsics: `Object.prototype`, `Array.prototype`, `RegExp.prototype`,
    // `Function.prototype`, `hasOwnProperty`, `toString`, `call`, `Array.prototype.forEach`,
    // and no non-`__proto__` accessors on `Object.prototype`.
    let intrinsics = ctx.realm().intrinsics();
    let obj_proto = intrinsics.constructors().object().prototype();
    let arr_proto = intrinsics.constructors().array().prototype();
    let re_proto = intrinsics.constructors().regexp().prototype();
    let fn_proto = intrinsics.constructors().function().prototype();

    let obj_proto_ok = {
        let b = unsafe { obj_proto.as_ref_fast() };
        let sh = b.shape();
        if sh.prototype().is_some() || !b.properties().indexed_properties.is_empty() {
            false
        } else {
            let mut ok = true;
            sh.for_each_property(|k, slot| {
                if slot.attributes.contains(SlotAttributes::ENUMERABLE) {
                    ok = false;
                    return false;
                }
                if slot.attributes.is_accessor_descriptor() {
                    let is_dunder_proto = matches!(
                        k,
                        PropertyKey::String(s) if s == &crate::js_str!("__proto__")
                    );
                    if !is_dunder_proto {
                        ok = false;
                        return false;
                    }
                }
                true
            });
            ok
        }
    };
    if !obj_proto_ok {
        return None;
    }
    let has_own_prop_ok =
        lookup_own_ordinary_data(&obj_proto, &PropertyKey::String(js_string!("hasOwnProperty")))
            .and_then(|v| v.as_object())
            .is_some_and(|f| {
                f.downcast_ref::<NativeFunctionObject>()
                    .is_some_and(|nf| nf.f.is_fn_ptr(OrdinaryObject::has_own_property))
            });
    let to_string_ok =
        lookup_own_ordinary_data(&obj_proto, &PropertyKey::String(js_string!("toString")))
            .and_then(|v| v.as_object())
            .is_some_and(|f| {
                f.downcast_ref::<NativeFunctionObject>()
                    .is_some_and(|nf| nf.f.is_fn_ptr(OrdinaryObject::to_string))
            });
    let fn_call_ok =
        lookup_own_ordinary_data(&fn_proto, &PropertyKey::String(js_string!("call")))
            .and_then(|v| v.as_object())
            .is_some_and(|f| {
                f.downcast_ref::<NativeFunctionObject>().is_some_and(|nf| {
                    nf.f.is_fn_ptr(crate::builtins::function::BuiltInFunctionObject::call)
                })
            });
    let arr_foreach_ok =
        lookup_own_ordinary_data(&arr_proto, &PropertyKey::String(js_string!("forEach")))
            .and_then(|v| v.as_object())
            .is_some_and(|f| {
                f.downcast_ref::<NativeFunctionObject>()
                    .is_some_and(|nf| nf.f.is_fn_ptr(Array::for_each))
            });
    if !has_own_prop_ok || !to_string_ok || !fn_call_ok || !arr_foreach_ok {
        return None;
    }

    let tag_sym_key = PropertyKey::Symbol(JsSymbol::to_string_tag());
    for proto in [&obj_proto, &arr_proto, &re_proto, &fn_proto] {
        let sh = unsafe { proto.as_ref_fast() }.shape();
        if sh.may_have_symbol_keys() && sh.lookup(&tag_sym_key).is_some() {
            return None;
        }
    }

    let arr_proto_clean = {
        let b = unsafe { arr_proto.as_ref_fast() };
        let sh = b.shape();
        let proto_is_obj = sh
            .with_prototype(|p| p.is_some_and(|p| JsObject::equals(p, &obj_proto)));
        if !proto_is_obj || !b.properties().indexed_properties.is_empty() {
            false
        } else {
            let mut ok = true;
            sh.for_each_property(|k, slot| {
                if slot.attributes.contains(SlotAttributes::ENUMERABLE)
                    || slot.attributes.is_accessor_descriptor()
                {
                    ok = false;
                    return false;
                }
                if matches!(k, PropertyKey::String(s) if s == &crate::js_str!("hasOwnProperty")) {
                    ok = false;
                    return false;
                }
                true
            });
            ok
        }
    };
    if !arr_proto_clean {
        return None;
    }

    let src_val = args.first().cloned().unwrap_or_default();
    let visited_arg = args.get(1).cloned().unwrap_or_default();
    let visited: Option<JsObject> = if visited_arg.to_boolean() {
        let vo = visited_arg.as_object()?;
        if !std::ptr::fn_addr_eq(vo.vtable().__get__, ORDINARY_INTERNAL_METHODS.__get__)
            || !std::ptr::fn_addr_eq(vo.vtable().__set__, ORDINARY_INTERNAL_METHODS.__set__)
        {
            return None;
        }
        Some(vo)
    } else {
        None
    };

    // Fast exit for primitive / non-Object / non-Array top-level arguments.
    if !src_val.is_object() {
        return Some(Ok(src_val));
    }

    let id_prop_str = id_cb.ic[id_prop_ic as usize].name.clone();
    let id_prop_hash = {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        id_prop_str.hash(&mut h);
        h.finish()
    };
    let id_prop_key = PropertyKey::String(id_prop_str.clone());

    let id_mint_counter = if let Some(GraphWalkMeta::IdMint(mint_plan)) = id_cb.graph_walk.as_deref()
        && mint_plan.prop_name == id_prop_str
    {
        let global_obj = ctx.realm().global_object();
        let obj_ctor = ctx.realm().intrinsics().constructors().object().constructor();
        let global_object_ok =
            lookup_own_ordinary_data(global_obj, &PropertyKey::String(js_string!("Object")))
                .and_then(|v| v.as_object())
                .is_some_and(|o| JsObject::equals(&o, &obj_ctor));
        let define_prop_ok = global_object_ok
            && lookup_own_ordinary_data(
                &obj_ctor,
                &PropertyKey::String(js_string!("defineProperty")),
            )
            .and_then(|v| v.as_object())
            .is_some_and(|f| {
                f.downcast_ref::<NativeFunctionObject>()
                    .is_some_and(|nf| nf.f.is_fn_ptr(OrdinaryObject::define_property))
            });
        let protos_ok = define_prop_ok && {
            let obj_p = unsafe { obj_proto.as_ref_fast() }.shape();
            let arr_p = unsafe { arr_proto.as_ref_fast() }.shape();
            obj_p.lookup(&id_prop_key).is_none()
                && arr_p.lookup(&id_prop_key).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("value"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("writable"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("enumerable"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("configurable"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("get"))).is_none()
                && obj_p.lookup(&PropertyKey::String(js_string!("set"))).is_none()
        };
        let env_ok = protos_ok
            && id_fn_obj.downcast_ref::<OrdinaryFunction>().is_some_and(|f| {
                let global_env = ctx.realm().environment();
                f.environments
                    .current_declarative_ref(global_env)
                    .is_some_and(|e| !e.with() && !e.poisoned())
                    && f.environments
                        .get_static_binding_direct(global_env, &mint_plan.counter_binding)
                        .and_then(|v| v.as_i32())
                        .is_some()
            });
        env_ok.then(|| mint_plan.counter_binding.clone())
    } else {
        None
    };

    let max_depth = ctx
        .vm
        .runtime_limits
        .recursion_limit()
        .saturating_sub(ctx.vm.frames.len() + ctx.vm.host_call_depth + 4)
        .min(96);
    let loop_limit = ctx.vm.runtime_limits.loop_iteration_limit();

    let mut rt = CloneRuntime {
        clone_fn,
        holder: holder_obj,
        id_fn: id_fn_obj,
        id_mint_counter,
        id_prop_key,
        id_prop_hash,
        id_slot_cache: [(0, 0); 256],
        clone_shape_cache: [const { (0, None) }; 128],
        visited,
        local_visited: Vec::new(),
        obj_proto,
        arr_proto,
        re_proto,
        fn_proto,
        arr_proto_clean,
        ic_epoch,
        loop_iter: 0,
        loop_limit,
        max_depth,
    };

    Some(rt.clone_val(&src_val, 0, ctx))
}

#[cfg(test)]
mod tests {
    use crate::{Context, JsValue, Script, Source};

    fn run_js(src: &str) -> JsValue {
        let mut ctx = Context::default();
        ctx.eval(Source::from_bytes(src))
            .expect("script should succeed")
    }

    #[test]
    fn for_in_graph_clone_handles_cycles_shared_refs_and_arrays() {
        let src = r#"
            var holder = {};
            var seq = 0;
            holder.util = {
                type: function(o) { return Object.prototype.toString.call(o).slice(8, -1); },
                objId: function(obj) {
                    if (!obj['__id']) {
                        Object.defineProperty(obj, '__id', { value: ++seq });
                    }
                    return obj['__id'];
                },
                clone: function deepClone(o, visited) {
                    var clone, id;
                    visited = visited || {};
                    switch (holder.util.type(o)) {
                        case 'Object':
                            id = holder.util.objId(o);
                            if (visited[id]) { return visited[id]; }
                            clone = {};
                            visited[id] = clone;
                            for (var key in o) {
                                if (o.hasOwnProperty(key)) {
                                    clone[key] = deepClone(o[key], visited);
                                }
                            }
                            return clone;
                        case 'Array':
                            id = holder.util.objId(o);
                            if (visited[id]) { return visited[id]; }
                            clone = [];
                            visited[id] = clone;
                            o.forEach(function(v, i) {
                                clone[i] = deepClone(v, visited);
                            });
                            return clone;
                        default:
                            return o;
                    }
                }
            };
            var shared = { x: 10, nums: [1, 2, 3], floats: [1.5, 2.5] };
            var root = { a: shared, b: shared, list: [shared], re: /abc/i };
            root.self = root;
            root.list.push(root.list);
            var copy = holder.util.clone(root);
            [
                copy !== root,
                copy.self === copy,
                copy.a === copy.b,
                copy.a !== shared,
                copy.a.x === 10,
                copy.a.nums.join(',') === '1,2,3',
                copy.a.floats.join(',') === '1.5,2.5',
                copy.list !== root.list,
                copy.list[0] === copy.a,
                copy.list[1] === copy.list,
                copy.re === root.re
            ].every(Boolean);
        "#;
        assert_eq!(run_js(src), JsValue::from(true));
    }

    #[test]
    fn for_in_graph_clone_falls_back_cleanly_for_accessors_and_indexed_props() {
        let src = r#"
            var holder = {};
            var seq = 0;
            holder.util = {
                type: function(o) { return Object.prototype.toString.call(o).slice(8, -1); },
                objId: function(obj) {
                    if (!obj['__id']) {
                        Object.defineProperty(obj, '__id', { value: ++seq });
                    }
                    return obj['__id'];
                },
                clone: function deepClone(o, visited) {
                    var clone, id;
                    visited = visited || {};
                    switch (holder.util.type(o)) {
                        case 'Object':
                            id = holder.util.objId(o);
                            if (visited[id]) { return visited[id]; }
                            clone = {};
                            visited[id] = clone;
                            for (var key in o) {
                                if (o.hasOwnProperty(key)) {
                                    clone[key] = deepClone(o[key], visited);
                                }
                            }
                            return clone;
                        case 'Array':
                            id = holder.util.objId(o);
                            if (visited[id]) { return visited[id]; }
                            clone = [];
                            visited[id] = clone;
                            o.forEach(function(v, i) {
                                clone[i] = deepClone(v, visited);
                            });
                            return clone;
                        default:
                            return o;
                    }
                }
            };
            var tricky = { 0: 'zero' };
            Object.defineProperty(tricky, 'dyn', {
                enumerable: true,
                get: function() { return 42; }
            });
            var sparse = [];
            sparse[3] = 'three';
            var input = { tricky: tricky, sparse: sparse };
            var copy = holder.util.clone(input);
            copy.tricky[0] === 'zero' && copy.tricky.dyn === 42 && copy.sparse[3] === 'three' && !(0 in copy.sparse);
        "#;
        assert_eq!(run_js(src), JsValue::from(true));
    }

    #[test]
    fn negative_inline_cache_invalidates_on_own_and_prototype_mutations() {
        let src = r#"
            function readMissing(o) { return o.missingProp; }
            var a = { x: 1 };
            var b = { y: 2 };
            var c = { z: 3 };
            var d = { w: 4 };
            var e = { q: 5 };
            var r0 = readMissing(a) === undefined && readMissing(b) === undefined
                && readMissing(c) === undefined && readMissing(d) === undefined
                && readMissing(e) === undefined;
            a.missingProp = 'own';
            var r1 = readMissing(a) === 'own';
            Object.prototype.missingProp = 'proto';
            var r2 = readMissing(b) === 'proto' && readMissing(e) === 'proto';
            delete Object.prototype.missingProp;
            var r3 = readMissing(b) === undefined;
            var customProto = {};
            Object.defineProperty(customProto, 'missingProp', { get: function() { return 'getter'; } });
            Object.setPrototypeOf(c, customProto);
            var r4 = readMissing(c) === 'getter';
            r0 && r1 && r2 && r3 && r4;
        "#;
        assert_eq!(run_js(src), JsValue::from(true));
    }

    #[test]
    fn preparsed_script_executes_and_rejects_diverged_scope() {
        let mut ctx = Context::default();
        let before = ctx.realm().scope().layout().to_portable();
        let preparsed = Script::preparse(
            "function add(a, b) { return a + b; } add(19, 23);",
            None,
            &before,
            false,
        )
        .expect("preparse ok")
        .expect("preparse some");
        let script = Script::from_preparsed(preparsed, &mut ctx)
            .expect("from_preparsed ok")
            .expect("scope matches");
        assert_eq!(script.evaluate(&mut ctx).unwrap(), JsValue::from(42));

        let preparsed2 = Script::preparse("1 + 2;", None, &before, false)
            .expect("preparse ok")
            .expect("preparse some");
        ctx.eval(Source::from_bytes("let newGlobalLex = 1;"))
            .unwrap();
        assert!(
            Script::from_preparsed(preparsed2, &mut ctx)
                .expect("from_preparsed ok")
                .is_none()
        );
    }
}
