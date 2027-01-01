//! Generic zero-frame conditional affine leaf execution, indexed-collection
//! method-dispatch loop acceleration, collection filter-push leaf execution,
//! and fused 2-arg property-read method leaf dispatch.

#[cfg(not(feature = "jsvalue-enum"))]
use crate::vm::{LeafFastPath, opcode::Opcode};
use crate::{
    Context, JsObject, JsValue,
    vm::{CallFrameFlags, CodeBlock, CollectionMethodLoop, InlineCache, call_frame::CallFrame},
};

/// Maximum iterations per chunk when a host interrupt hook is installed.
const INTERRUPT_CHUNK_ITERS: usize = 4096;

/// Maximum source collection length handled by atomic stack-buffered
/// [`exec_filter_obj_collection_push`].
const FILTER_PUSH_MAX_ELEMS: usize = 16;

#[cold]
#[inline(never)]
fn drop_js_value_cold(val: JsValue) {
    drop(val);
}

#[inline(always)]
#[allow(clippy::inline_always)]
unsafe fn write_reg_cold(dst: *mut JsValue, val: JsValue) {
    let old = unsafe { std::ptr::replace(dst, val) };
    if old.is_pointer() {
        if boa_gc::finalizer_safe() {
            unsafe { old.drop_pointer_when_finalizer_safe() };
        } else {
            drop_js_value_cold(old);
        }
    } else {
        std::mem::forget(old);
    }
}

#[inline(always)]
#[allow(clippy::inline_always)]
#[allow(clippy::cast_possible_truncation)]
fn box_num(v: f64) -> JsValue {
    let i = v as i32;
    if f64::from(i) == v && !(v == 0.0 && v.is_sign_negative()) {
        JsValue::new(i)
    } else {
        JsValue::new(v)
    }
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline]
fn extract_ordinary_cb(func_val: &JsValue, caller_realm_addr: usize) -> Option<*const CodeBlock> {
    let func_obj = func_val.as_object_borrowed()?;
    let ordinary_call: fn(
        &JsObject,
        usize,
        &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
    ) -> crate::JsResult<crate::object::internal_methods::CallValue> =
        crate::builtins::function::function_call;
    if !std::ptr::fn_addr_eq(func_obj.vtable().__call__, ordinary_call) {
        return None;
    }
    unsafe {
        func_obj.with_ref_fast(|erased| {
            let typed: &crate::object::Object<crate::builtins::function::OrdinaryFunction> =
                &*std::ptr::from_ref(erased).cast();
            let function = typed.data();
            let code_flags = function.code.flags.get();
            if code_flags.intersects(crate::vm::CodeBlockFlags::SLOW_CALL_MASK)
                || !function.environments.is_empty()
                || function.realm().addr() as usize != caller_realm_addr
            {
                return None;
            }
            Some(std::ptr::from_ref(&*function.code))
        })
    }
}

/// Executes [`LeafFastPath::BranchThisPropAffine`]:
/// `if (this.<cond> == Global.<member>) { this.<d1>.<p> = this.<a1>.<p> * this.<b1>.<p> + this.<c1>.<p>; }`
/// `else { this.<d2>.<p> = (this.<a2>.<p> - this.<c2>.<p>) / this.<b2>.<p>; }`
/// with exact IEEE-754 non-FMA arithmetic and fallback to `None` on any cache miss or non-numeric operand.
#[inline]
pub(crate) fn exec_branch_this_prop_affine(
    cb_ptr: *const CodeBlock,
    obj_ref: &JsObject,
    ic_epoch: u64,
    ctx: &Context,
) -> Option<()> {
    #[cfg(not(feature = "jsvalue-enum"))]
    {
        let meta = unsafe { (*cb_ptr).branch_affine.as_deref()? };
        let frame = ctx.vm.frame();
        let global_env = frame.realm.environment();
        if global_env.with() || global_env.poisoned() {
            return None;
        }
        let ics = unsafe { &(*cb_ptr).ic };
        let g_ic = unsafe { ics.get_unchecked(meta.global_ic as usize) };
        if !g_ic.is_absent_from_global_lexical(&frame.realm) {
            return None;
        }
        let gp_ic = unsafe { ics.get_unchecked(meta.g_prop_ic as usize) };
        let rhs = {
            let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
            let gs = g_ic.lookup_own_data_slot(gobj.shape().to_addr_usize(), ic_epoch)?;
            let gmid =
                unsafe { gobj.properties().storage.get_unchecked(gs) }.as_object_borrowed()?;
            let gmo = unsafe { gmid.as_ref_fast() };
            let gps = gp_ic.lookup_own_data_slot(gmo.shape().to_addr_usize(), ic_epoch)?;
            unsafe { gmo.properties().storage.get_unchecked(gps).as_i32()? }
        };
        let (lhs, shape_addr) = {
            let o = unsafe { obj_ref.as_ref_fast() };
            let sh = o.shape().to_addr_usize();
            let cs = unsafe { ics.get_unchecked(meta.cond_ic as usize) }
                .lookup_own_data_slot(sh, ic_epoch)?;
            let v = unsafe { o.properties().storage.get_unchecked(cs).as_i32()? };
            (v, sh)
        };
        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn read_sub_num(
            host: &crate::object::Object<crate::object::ErasedObjectData>,
            host_sh: usize,
            obj_ic: &InlineCache,
            prop_ic: &InlineCache,
            ic_epoch: u64,
        ) -> Option<f64> {
            let os = obj_ic.lookup_own_data_slot(host_sh, ic_epoch)?;
            let sub =
                unsafe { host.properties().storage.get_unchecked(os) }.as_object_borrowed()?;
            let so = unsafe { sub.as_ref_fast() };
            let ps = prop_ic.lookup_own_data_slot(so.shape().to_addr_usize(), ic_epoch)?;
            unsafe { so.properties().storage.get_unchecked(ps).as_number_cheap() }
        }
        let (dst_bits, dst_p_ic, res_val) = if lhs == rhs {
            let o = unsafe { obj_ref.as_ref_fast() };
            let ds = unsafe { ics.get_unchecked(meta.t_dst_ic as usize) }
                .lookup_own_data_slot(shape_addr, ic_epoch)?;
            let dv = unsafe { o.properties().storage.get_unchecked(ds) };
            if !dv.is_object() {
                return None;
            }
            let va = read_sub_num(
                o,
                shape_addr,
                unsafe { ics.get_unchecked(meta.t_a_ic as usize) },
                unsafe { ics.get_unchecked(meta.t_a_p as usize) },
                ic_epoch,
            )?;
            let vb = read_sub_num(
                o,
                shape_addr,
                unsafe { ics.get_unchecked(meta.t_b_ic as usize) },
                unsafe { ics.get_unchecked(meta.t_b_p as usize) },
                ic_epoch,
            )?;
            let vc = read_sub_num(
                o,
                shape_addr,
                unsafe { ics.get_unchecked(meta.t_c_ic as usize) },
                unsafe { ics.get_unchecked(meta.t_c_p as usize) },
                ic_epoch,
            )?;
            let prod = va * vb;
            let res = prod + vc;
            (
                dv.to_raw_bits(),
                unsafe { ics.get_unchecked(meta.t_dst_p as usize) },
                box_num(res),
            )
        } else {
            let o = unsafe { obj_ref.as_ref_fast() };
            let ds = unsafe { ics.get_unchecked(meta.f_dst_ic as usize) }
                .lookup_own_data_slot(shape_addr, ic_epoch)?;
            let dv = unsafe { o.properties().storage.get_unchecked(ds) };
            if !dv.is_object() {
                return None;
            }
            let va = read_sub_num(
                o,
                shape_addr,
                unsafe { ics.get_unchecked(meta.f_a_ic as usize) },
                unsafe { ics.get_unchecked(meta.f_a_p as usize) },
                ic_epoch,
            )?;
            let vc = read_sub_num(
                o,
                shape_addr,
                unsafe { ics.get_unchecked(meta.f_c_ic as usize) },
                unsafe { ics.get_unchecked(meta.f_c_p as usize) },
                ic_epoch,
            )?;
            let vb = read_sub_num(
                o,
                shape_addr,
                unsafe { ics.get_unchecked(meta.f_b_ic as usize) },
                unsafe { ics.get_unchecked(meta.f_b_p as usize) },
                ic_epoch,
            )?;
            let diff = va - vc;
            let res = diff / vb;
            (
                dv.to_raw_bits(),
                unsafe { ics.get_unchecked(meta.f_dst_p as usize) },
                box_num(res),
            )
        };
        let dst_v = unsafe { JsValue::from_raw_bits_borrowed(dst_bits) };
        let dst_obj = dst_v.as_object_borrowed()?;
        let old = {
            let do_obj = unsafe { dst_obj.as_mut_fast() };
            if do_obj.is_prototype.get() {
                return None;
            }
            let s = dst_p_ic.lookup_own_writable_slot(do_obj.shape().to_addr_usize(), ic_epoch)?;
            unsafe { std::mem::replace(do_obj.properties.storage.get_unchecked_mut(s), res_val) }
        };
        if old.is_pointer() {
            if boa_gc::finalizer_safe() {
                unsafe { old.drop_pointer_when_finalizer_safe() };
            } else {
                drop_js_value_cold(old);
            }
        } else {
            std::mem::forget(old);
        }
        Some(())
    }
    #[cfg(feature = "jsvalue-enum")]
    {
        let _ = (cb_ptr, obj_ref, ic_epoch, ctx);
        None
    }
}

/// Loop-local 1-entry cache for `LeafFastPath::CopyThisMethodPropToThisMethodProp`
/// inside [`try_exec_collection_method_loop`].
#[cfg(not(feature = "jsvalue-enum"))]
struct CopyLoopCache {
    elem_shape: usize,
    exec_cb: *const CodeBlock,
    g_shape: usize,
    d_g_slot: usize,
    d_gp_shape: usize,
    d_gp_slot: usize,
    s_g_slot: usize,
    s_gp_shape: usize,
    s_gp_slot: usize,
    d_rhs: i32,
    s_rhs: i32,
    d_cond_slot: usize,
    s_cond_slot: usize,
    d_true_slot: usize,
    d_false_slot: usize,
    s_true_slot: usize,
    s_false_slot: usize,
    src_val_shape: usize,
    src_val_slot: usize,
    dst_val_shape: usize,
    dst_val_slot: usize,
    same_cond: bool,
    non_aliasing: bool,
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn exec_copy_step_unchecked(cc: &CopyLoopCache, elem_obj: &JsObject) -> bool {
    let (dst_b, src_b) = {
        let eo = unsafe { elem_obj.as_ref_fast() };
        let ost = &eo.properties().storage;
        let (dv, sv) = if cc.same_cond {
            let Some(lhs) = (unsafe { ost.get_unchecked(cc.d_cond_slot).as_i32() }) else {
                return false;
            };
            if lhs == cc.d_rhs {
                unsafe {
                    (
                        ost.get_unchecked(cc.d_true_slot),
                        ost.get_unchecked(cc.s_true_slot),
                    )
                }
            } else {
                unsafe {
                    (
                        ost.get_unchecked(cc.d_false_slot),
                        ost.get_unchecked(cc.s_false_slot),
                    )
                }
            }
        } else {
            let Some(d_lhs) = (unsafe { ost.get_unchecked(cc.d_cond_slot).as_i32() }) else {
                return false;
            };
            let Some(s_lhs) = (unsafe { ost.get_unchecked(cc.s_cond_slot).as_i32() }) else {
                return false;
            };
            let dv = unsafe {
                ost.get_unchecked(if d_lhs == cc.d_rhs {
                    cc.d_true_slot
                } else {
                    cc.d_false_slot
                })
            };
            let sv = unsafe {
                ost.get_unchecked(if s_lhs == cc.s_rhs {
                    cc.s_true_slot
                } else {
                    cc.s_false_slot
                })
            };
            (dv, sv)
        };
        if !dv.is_object() || !sv.is_object() {
            return false;
        }
        (dv.to_raw_bits(), sv.to_raw_bits())
    };
    let dv = unsafe { JsValue::from_raw_bits_borrowed(dst_b) };
    let sv = unsafe { JsValue::from_raw_bits_borrowed(src_b) };
    let (Some(d_obj), Some(s_obj)) = (dv.as_object_borrowed(), sv.as_object_borrowed()) else {
        return false;
    };
    let val = {
        let so = unsafe { s_obj.as_ref_fast() };
        if so.shape().to_addr_usize() != cc.src_val_shape {
            return false;
        }
        unsafe {
            so.properties()
                .storage
                .get_unchecked(cc.src_val_slot)
                .clone()
        }
    };
    let do_obj = unsafe { d_obj.as_mut_fast() };
    if do_obj.shape().to_addr_usize() != cc.dst_val_shape || do_obj.is_prototype.get() {
        return false;
    }
    let old = unsafe {
        std::mem::replace(
            do_obj.properties.storage.get_unchecked_mut(cc.dst_val_slot),
            val,
        )
    };
    if old.is_pointer() {
        if boa_gc::finalizer_safe() {
            unsafe { old.drop_pointer_when_finalizer_safe() };
        } else {
            drop_js_value_cold(old);
        }
    } else {
        std::mem::forget(old);
    }
    true
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline]
fn exec_copy_cached_checked(cc: &CopyLoopCache, elem_obj: &JsObject, ctx: &Context) -> bool {
    let frame = ctx.vm.frame();
    let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
    if gobj.shape().to_addr_usize() != cc.g_shape {
        return false;
    }
    let g_st = &gobj.properties().storage;
    let Some(dmid) = unsafe { g_st.get_unchecked(cc.d_g_slot) }.as_object_borrowed() else {
        return false;
    };
    let Some(smid) = unsafe { g_st.get_unchecked(cc.s_g_slot) }.as_object_borrowed() else {
        return false;
    };
    let dmo = unsafe { dmid.as_ref_fast() };
    let smo = unsafe { smid.as_ref_fast() };
    if dmo.shape().to_addr_usize() != cc.d_gp_shape || smo.shape().to_addr_usize() != cc.s_gp_shape
    {
        return false;
    }
    let Some(d_rhs) = (unsafe {
        dmo.properties()
            .storage
            .get_unchecked(cc.d_gp_slot)
            .as_i32()
    }) else {
        return false;
    };
    let Some(s_rhs) = (unsafe {
        smo.properties()
            .storage
            .get_unchecked(cc.s_gp_slot)
            .as_i32()
    }) else {
        return false;
    };
    if d_rhs != cc.d_rhs || s_rhs != cc.s_rhs {
        return false;
    }
    exec_copy_step_unchecked(cc, elem_obj)
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn populate_and_exec_copy_cache(
    exec_cb: *const CodeBlock,
    elem_obj: &JsObject,
    elem_shape: usize,
    dst_m_ic: u16,
    src_m_ic: u16,
    src_p_ic: u16,
    dst_p_ic: u16,
    recv_shape: usize,
    mid_shape_expected: usize,
    arr_shape: usize,
    start_epoch: u64,
    caller_realm_addr: usize,
    ctx: &Context,
) -> Option<CopyLoopCache> {
    let dm_ic = unsafe { (&(*exec_cb).ic).get_unchecked(dst_m_ic as usize) };
    let sm_ic = unsafe { (&(*exec_cb).ic).get_unchecked(src_m_ic as usize) };
    let (dst_cb, _) = dm_ic.lookup_fast_method(elem_shape, start_epoch, caller_realm_addr)?;
    let (src_cb, _) = sm_ic.lookup_fast_method(elem_shape, start_epoch, caller_realm_addr)?;
    let (
        LeafFastPath::TernaryThisPropEqGlobalProp {
            this_ic: d_this_ic,
            bind_idx: d_bind,
            global_ic: d_gic,
            prop_ic: d_pic,
            true_ic: d_true,
            false_ic: d_false,
        },
        LeafFastPath::TernaryThisPropEqGlobalProp {
            this_ic: s_this_ic,
            bind_idx: s_bind,
            global_ic: s_gic,
            prop_ic: s_pic,
            true_ic: s_true,
            false_ic: s_false,
        },
    ) = (unsafe { (*dst_cb).leaf_fast_path }, unsafe {
        (*src_cb).leaf_fast_path
    })
    else {
        return None;
    };
    let frame = ctx.vm.frame();
    let global_env = frame.realm.environment();
    if global_env.with()
        || global_env.poisoned()
        || !unsafe {
            (&(*dst_cb).bindings)
                .get_unchecked(d_bind as usize)
                .is_global()
                && (&(*src_cb).bindings)
                    .get_unchecked(s_bind as usize)
                    .is_global()
        }
    {
        return None;
    }
    let d_ics = unsafe { &(*dst_cb).ic };
    let s_ics = unsafe { &(*src_cb).ic };
    let dg_ic = unsafe { d_ics.get_unchecked(d_gic as usize) };
    let dp_g = unsafe { d_ics.get_unchecked(d_pic as usize) };
    let sg_ic = unsafe { s_ics.get_unchecked(s_gic as usize) };
    let sp_g = unsafe { s_ics.get_unchecked(s_pic as usize) };
    if !dg_ic.is_absent_from_global_lexical(&frame.realm)
        || !sg_ic.is_absent_from_global_lexical(&frame.realm)
    {
        return None;
    }
    let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
    let g_shape = gobj.shape().to_addr_usize();
    let g_st = &gobj.properties().storage;
    let d_g_slot = dg_ic.lookup_own_data_slot(g_shape, start_epoch)?;
    let s_g_slot = sg_ic.lookup_own_data_slot(g_shape, start_epoch)?;
    let dmid = unsafe { g_st.get_unchecked(d_g_slot) }.as_object_borrowed()?;
    let smid = unsafe { g_st.get_unchecked(s_g_slot) }.as_object_borrowed()?;
    let dmo = unsafe { dmid.as_ref_fast() };
    let smo = unsafe { smid.as_ref_fast() };
    let d_gp_shape = dmo.shape().to_addr_usize();
    let s_gp_shape = smo.shape().to_addr_usize();
    let d_gp_slot = dp_g.lookup_own_data_slot(d_gp_shape, start_epoch)?;
    let s_gp_slot = sp_g.lookup_own_data_slot(s_gp_shape, start_epoch)?;
    let d_rhs = unsafe { dmo.properties().storage.get_unchecked(d_gp_slot).as_i32()? };
    let s_rhs = unsafe { smo.properties().storage.get_unchecked(s_gp_slot).as_i32()? };
    let d_cond_slot = unsafe { d_ics.get_unchecked(d_this_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let s_cond_slot = unsafe { s_ics.get_unchecked(s_this_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let d_true_slot = unsafe { d_ics.get_unchecked(d_true as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let d_false_slot = unsafe { d_ics.get_unchecked(d_false as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let s_true_slot = unsafe { s_ics.get_unchecked(s_true as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let s_false_slot = unsafe { s_ics.get_unchecked(s_false as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let (dst_b, src_b) = {
        let eo = unsafe { elem_obj.as_ref_fast() };
        let ost = &eo.properties().storage;
        let d_lhs = unsafe { ost.get_unchecked(d_cond_slot).as_i32()? };
        let s_lhs = unsafe { ost.get_unchecked(s_cond_slot).as_i32()? };
        let dv = unsafe {
            ost.get_unchecked(if d_lhs == d_rhs {
                d_true_slot
            } else {
                d_false_slot
            })
        };
        let sv = unsafe {
            ost.get_unchecked(if s_lhs == s_rhs {
                s_true_slot
            } else {
                s_false_slot
            })
        };
        if !dv.is_object() || !sv.is_object() {
            return None;
        }
        (dv.to_raw_bits(), sv.to_raw_bits())
    };
    let dv = unsafe { JsValue::from_raw_bits_borrowed(dst_b) };
    let sv = unsafe { JsValue::from_raw_bits_borrowed(src_b) };
    let d_obj = dv.as_object_borrowed()?;
    let s_obj = sv.as_object_borrowed()?;
    let sp_ic = unsafe { (&(*exec_cb).ic).get_unchecked(src_p_ic as usize) };
    let dp_ic = unsafe { (&(*exec_cb).ic).get_unchecked(dst_p_ic as usize) };
    let (src_val_shape, src_val_slot, val) = {
        let so = unsafe { s_obj.as_ref_fast() };
        let sh = so.shape().to_addr_usize();
        let s = sp_ic.lookup_own_data_slot(sh, start_epoch)?;
        (sh, s, unsafe {
            so.properties().storage.get_unchecked(s).clone()
        })
    };
    let do_obj = unsafe { d_obj.as_mut_fast() };
    let dst_val_shape = do_obj.shape().to_addr_usize();
    if do_obj.is_prototype.get() {
        return None;
    }
    let dst_val_slot = dp_ic.lookup_own_writable_slot(dst_val_shape, start_epoch)?;
    let old = unsafe {
        std::mem::replace(
            do_obj.properties.storage.get_unchecked_mut(dst_val_slot),
            val,
        )
    };
    if old.is_pointer() {
        if boa_gc::finalizer_safe() {
            unsafe { old.drop_pointer_when_finalizer_safe() };
        } else {
            drop_js_value_cold(old);
        }
    } else {
        std::mem::forget(old);
    }
    let non_aliasing = dst_val_shape != recv_shape
        && dst_val_shape != mid_shape_expected
        && dst_val_shape != arr_shape
        && dst_val_shape != g_shape
        && dst_val_shape != d_gp_shape
        && dst_val_shape != s_gp_shape
        && dst_val_shape != elem_shape;
    Some(CopyLoopCache {
        elem_shape,
        exec_cb,
        g_shape,
        d_g_slot,
        d_gp_shape,
        d_gp_slot,
        s_g_slot,
        s_gp_shape,
        s_gp_slot,
        d_rhs,
        s_rhs,
        d_cond_slot,
        s_cond_slot,
        d_true_slot,
        d_false_slot,
        s_true_slot,
        s_false_slot,
        src_val_shape,
        src_val_slot,
        dst_val_shape,
        dst_val_slot,
        same_cond: d_cond_slot == s_cond_slot && d_rhs == s_rhs,
        non_aliasing,
    })
}

/// Loop-local 1-entry cache for `LeafFastPath::BranchThisPropAffine`
/// inside [`try_exec_collection_method_loop`].
#[cfg(not(feature = "jsvalue-enum"))]
struct AffineLoopCache {
    elem_shape: usize,
    gp_shape: usize,
    rhs: i32,
    cond_slot: usize,
    t_dst_slot: usize,
    t_a_slot: usize,
    t_b_slot: usize,
    t_c_slot: usize,
    f_dst_slot: usize,
    f_a_slot: usize,
    f_c_slot: usize,
    f_b_slot: usize,
    var_shape: usize,
    t_dst_p_slot: usize,
    t_a_p_slot: usize,
    t_b_p_slot: usize,
    t_c_p_slot: usize,
    f_dst_p_slot: usize,
    f_a_p_slot: usize,
    f_c_p_slot: usize,
    f_b_p_slot: usize,
    non_aliasing: bool,
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(always)]
#[allow(clippy::inline_always)]
fn exec_affine_step_unchecked(ac: &AffineLoopCache, elem_obj: &JsObject) -> bool {
    let eo = unsafe { elem_obj.as_ref_fast() };
    let ost = &eo.properties().storage;
    let Some(lhs) = (unsafe { ost.get_unchecked(ac.cond_slot).as_i32() }) else {
        return false;
    };
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn read_var_num(val: &JsValue, var_shape: usize, slot: usize) -> Option<f64> {
        let o = val.as_object_borrowed()?;
        let so = unsafe { o.as_ref_fast() };
        if so.shape().to_addr_usize() != var_shape {
            return None;
        }
        unsafe {
            so.properties()
                .storage
                .get_unchecked(slot)
                .as_number_cheap()
        }
    }
    let (dst_bits, dst_p_slot, res_val) = if lhs == ac.rhs {
        let dv = unsafe { ost.get_unchecked(ac.t_dst_slot) };
        if !dv.is_object() {
            return false;
        }
        let Some(va) = read_var_num(
            unsafe { ost.get_unchecked(ac.t_a_slot) },
            ac.var_shape,
            ac.t_a_p_slot,
        ) else {
            return false;
        };
        let Some(vb) = read_var_num(
            unsafe { ost.get_unchecked(ac.t_b_slot) },
            ac.var_shape,
            ac.t_b_p_slot,
        ) else {
            return false;
        };
        let Some(vc) = read_var_num(
            unsafe { ost.get_unchecked(ac.t_c_slot) },
            ac.var_shape,
            ac.t_c_p_slot,
        ) else {
            return false;
        };
        let prod = va * vb;
        (dv.to_raw_bits(), ac.t_dst_p_slot, box_num(prod + vc))
    } else {
        let dv = unsafe { ost.get_unchecked(ac.f_dst_slot) };
        if !dv.is_object() {
            return false;
        }
        let Some(va) = read_var_num(
            unsafe { ost.get_unchecked(ac.f_a_slot) },
            ac.var_shape,
            ac.f_a_p_slot,
        ) else {
            return false;
        };
        let Some(vc) = read_var_num(
            unsafe { ost.get_unchecked(ac.f_c_slot) },
            ac.var_shape,
            ac.f_c_p_slot,
        ) else {
            return false;
        };
        let Some(vb) = read_var_num(
            unsafe { ost.get_unchecked(ac.f_b_slot) },
            ac.var_shape,
            ac.f_b_p_slot,
        ) else {
            return false;
        };
        let diff = va - vc;
        (dv.to_raw_bits(), ac.f_dst_p_slot, box_num(diff / vb))
    };
    let dv = unsafe { JsValue::from_raw_bits_borrowed(dst_bits) };
    let Some(dst_obj) = dv.as_object_borrowed() else {
        return false;
    };
    let do_obj = unsafe { dst_obj.as_mut_fast() };
    if do_obj.shape().to_addr_usize() != ac.var_shape || do_obj.is_prototype.get() {
        return false;
    }
    let old = unsafe {
        std::mem::replace(
            do_obj.properties.storage.get_unchecked_mut(dst_p_slot),
            res_val,
        )
    };
    if old.is_pointer() {
        if boa_gc::finalizer_safe() {
            unsafe { old.drop_pointer_when_finalizer_safe() };
        } else {
            drop_js_value_cold(old);
        }
    } else {
        std::mem::forget(old);
    }
    true
}

#[cfg(not(feature = "jsvalue-enum"))]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn populate_and_exec_affine_cache(
    exec_cb: *const CodeBlock,
    elem_obj: &JsObject,
    elem_shape: usize,
    recv_shape: usize,
    mid_shape_expected: usize,
    arr_shape: usize,
    start_epoch: u64,
    ctx: &Context,
) -> Option<AffineLoopCache> {
    let meta = unsafe { (*exec_cb).branch_affine.as_deref()? };
    let frame = ctx.vm.frame();
    let global_env = frame.realm.environment();
    if global_env.with() || global_env.poisoned() {
        return None;
    }
    let ics = unsafe { &(*exec_cb).ic };
    let g_ic = unsafe { ics.get_unchecked(meta.global_ic as usize) };
    if !g_ic.is_absent_from_global_lexical(&frame.realm) {
        return None;
    }
    let gp_ic = unsafe { ics.get_unchecked(meta.g_prop_ic as usize) };
    let (g_shape, gp_shape, rhs) = {
        let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
        let gsh = gobj.shape().to_addr_usize();
        let gs = g_ic.lookup_own_data_slot(gsh, start_epoch)?;
        let gmid = unsafe { gobj.properties().storage.get_unchecked(gs) }.as_object_borrowed()?;
        let gmo = unsafe { gmid.as_ref_fast() };
        let gpsh = gmo.shape().to_addr_usize();
        let gps = gp_ic.lookup_own_data_slot(gpsh, start_epoch)?;
        let r = unsafe { gmo.properties().storage.get_unchecked(gps).as_i32()? };
        (gsh, gpsh, r)
    };
    let cond_slot = unsafe { ics.get_unchecked(meta.cond_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let t_dst_slot = unsafe { ics.get_unchecked(meta.t_dst_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let t_a_slot = unsafe { ics.get_unchecked(meta.t_a_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let t_b_slot = unsafe { ics.get_unchecked(meta.t_b_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let t_c_slot = unsafe { ics.get_unchecked(meta.t_c_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let f_dst_slot = unsafe { ics.get_unchecked(meta.f_dst_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let f_a_slot = unsafe { ics.get_unchecked(meta.f_a_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let f_c_slot = unsafe { ics.get_unchecked(meta.f_c_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let f_b_slot = unsafe { ics.get_unchecked(meta.f_b_ic as usize) }
        .lookup_own_data_slot(elem_shape, start_epoch)?;
    let var_shape = {
        let eo = unsafe { elem_obj.as_ref_fast() };
        let v_obj =
            unsafe { eo.properties().storage.get_unchecked(t_dst_slot) }.as_object_borrowed()?;
        let vo = unsafe { v_obj.as_ref_fast() };
        if vo.is_prototype.get() {
            return None;
        }
        vo.shape().to_addr_usize()
    };
    let t_dst_p_slot = unsafe { ics.get_unchecked(meta.t_dst_p as usize) }
        .lookup_own_writable_slot(var_shape, start_epoch)?;
    let t_a_p_slot = unsafe { ics.get_unchecked(meta.t_a_p as usize) }
        .lookup_own_data_slot(var_shape, start_epoch)?;
    let t_b_p_slot = unsafe { ics.get_unchecked(meta.t_b_p as usize) }
        .lookup_own_data_slot(var_shape, start_epoch)?;
    let t_c_p_slot = unsafe { ics.get_unchecked(meta.t_c_p as usize) }
        .lookup_own_data_slot(var_shape, start_epoch)?;
    let f_dst_p_slot = unsafe { ics.get_unchecked(meta.f_dst_p as usize) }
        .lookup_own_writable_slot(var_shape, start_epoch)?;
    let f_a_p_slot = unsafe { ics.get_unchecked(meta.f_a_p as usize) }
        .lookup_own_data_slot(var_shape, start_epoch)?;
    let f_c_p_slot = unsafe { ics.get_unchecked(meta.f_c_p as usize) }
        .lookup_own_data_slot(var_shape, start_epoch)?;
    let f_b_p_slot = unsafe { ics.get_unchecked(meta.f_b_p as usize) }
        .lookup_own_data_slot(var_shape, start_epoch)?;
    let non_aliasing = var_shape != recv_shape
        && var_shape != mid_shape_expected
        && var_shape != arr_shape
        && var_shape != g_shape
        && var_shape != gp_shape
        && var_shape != elem_shape;
    let ac = AffineLoopCache {
        elem_shape,
        gp_shape,
        rhs,
        cond_slot,
        t_dst_slot,
        t_a_slot,
        t_b_slot,
        t_c_slot,
        f_dst_slot,
        f_a_slot,
        f_c_slot,
        f_b_slot,
        var_shape,
        t_dst_p_slot,
        t_a_p_slot,
        t_b_p_slot,
        t_c_p_slot,
        f_dst_p_slot,
        f_a_p_slot,
        f_c_p_slot,
        f_b_p_slot,
        non_aliasing,
    };
    if exec_affine_step_unchecked(&ac, elem_obj) {
        Some(ac)
    } else {
        None
    }
}

/// Attempts to execute a precompiled [`CollectionMethodLoop`] from its loop header
/// (`IncrementLoopIteration`).
///
/// Takes `loop_iter` and `ic_epoch` by value so `Context::run` does not spill them.
/// Returns `Some((completed, new_loop_iter, new_ic_epoch))` when progress or completion
/// occurred, or `None` when bailing out immediately with zero progress.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_exec_collection_method_loop<F>(
    cloop: &CollectionMethodLoop,
    code_block_ptr: *const CodeBlock,
    rp: usize,
    this_slot: usize,
    flags: CallFrameFlags,
    caller_realm_addr: usize,
    loop_iter: u64,
    ic_epoch: u64,
    has_interrupt_hook: bool,
    ctx: &mut Context,
    mut exec_other_leaf: F,
) -> Option<(bool, u64, u64)>
where
    F: FnMut(*const CodeBlock, &JsObject, &mut u64, &mut Context) -> bool,
{
    let _ = CallFrame::DIRECT_RET_DISCARD;
    #[cfg(not(feature = "jsvalue-enum"))]
    {
        let start_epoch = ic_epoch;
        let mut cur_epoch = ic_epoch;
        let i_slot = rp + cloop.r_i as usize;
        let cur_i = unsafe { ctx.vm.stack.stack.get_unchecked(i_slot).as_i32()? };
        let next_i = cur_i.checked_add(1)?;
        if next_i < 0 {
            return None;
        }
        let recv_slot = if cloop.r_recv == u32::MAX {
            if !flags.contains(CallFrameFlags::THIS_VALUE_CACHED) {
                return None;
            }
            this_slot
        } else {
            rp + cloop.r_recv as usize
        };
        let recv_bits = unsafe { ctx.vm.stack.stack.get_unchecked(recv_slot).to_raw_bits() };
        let recv_val = unsafe { JsValue::from_raw_bits_borrowed(recv_bits) };
        let recv_obj = recv_val.as_object_borrowed()?;
        let recv_shape = unsafe { recv_obj.as_ref_fast().shape().to_addr_usize() };
        let ics = unsafe { &(*code_block_ptr).ic };
        let size_ic = unsafe { ics.get_unchecked(cloop.size_ic as usize) };
        let at_ic = unsafe { ics.get_unchecked(cloop.at_ic as usize) };
        let exec_ic = unsafe { ics.get_unchecked(cloop.exec_ic as usize) };

        let (size_cb, _) =
            size_ic.lookup_fast_method(recv_shape, start_epoch, caller_realm_addr)?;
        let (at_cb, _) = at_ic.lookup_fast_method(recv_shape, start_epoch, caller_realm_addr)?;

        let (mid_slot_opt, mid_shape_expected, mid_bits_expected, arr_slot, arr_bits) =
            match (unsafe { (*size_cb).leaf_fast_path }, unsafe {
                (*at_cb).leaf_fast_path
            }) {
                (
                    LeafFastPath::ReturnThisPropLength(s_ic),
                    LeafFastPath::ReturnThisPropAt(a_ic),
                ) => {
                    let s_p = unsafe { (&(*size_cb).ic).get_unchecked(s_ic as usize) };
                    let a_p = unsafe { (&(*at_cb).ic).get_unchecked(a_ic as usize) };
                    let ss = s_p.lookup_own_data_slot(recv_shape, start_epoch)?;
                    let as_ = a_p.lookup_own_data_slot(recv_shape, start_epoch)?;
                    if ss != as_ {
                        return None;
                    }
                    let av = unsafe {
                        recv_obj
                            .as_ref_fast()
                            .properties()
                            .storage
                            .get_unchecked(ss)
                    };
                    if !av.is_object() {
                        return None;
                    }
                    (
                        None,
                        0usize,
                        crate::value::RawJsValueBits::EMPTY,
                        ss,
                        av.to_raw_bits(),
                    )
                }
                (
                    LeafFastPath::ThisPropArrayPop(s_mid_ic, s_m_ic),
                    LeafFastPath::ForwardThisPropCall1 {
                        prop_ic: a_mid_ic,
                        method_ic: a_m_ic,
                    },
                ) => {
                    let sm_p = unsafe { (&(*size_cb).ic).get_unchecked(s_mid_ic as usize) };
                    let am_p = unsafe { (&(*at_cb).ic).get_unchecked(a_mid_ic as usize) };
                    let ms1 = sm_p.lookup_own_data_slot(recv_shape, start_epoch)?;
                    let ms2 = am_p.lookup_own_data_slot(recv_shape, start_epoch)?;
                    if ms1 != ms2 {
                        return None;
                    }
                    let mv = unsafe {
                        recv_obj
                            .as_ref_fast()
                            .properties()
                            .storage
                            .get_unchecked(ms1)
                    };
                    let mid_obj = mv.as_object_borrowed()?;
                    if mid_obj.is_array() {
                        return None;
                    }
                    let mid_bits = mv.to_raw_bits();
                    let mid_shape = unsafe { mid_obj.as_ref_fast().shape().to_addr_usize() };
                    let sm_m = unsafe { (&(*size_cb).ic).get_unchecked(s_m_ic as usize) };
                    let am_m = unsafe { (&(*at_cb).ic).get_unchecked(a_m_ic as usize) };
                    let (inner_s_cb, _) =
                        sm_m.lookup_fast_method(mid_shape, start_epoch, caller_realm_addr)?;
                    let (inner_a_cb, _) =
                        am_m.lookup_fast_method(mid_shape, start_epoch, caller_realm_addr)?;
                    let (
                        LeafFastPath::ReturnThisPropLength(arr_s_ic),
                        LeafFastPath::ReturnThisPropAt(arr_a_ic),
                    ) = (unsafe { (*inner_s_cb).leaf_fast_path }, unsafe {
                        (*inner_a_cb).leaf_fast_path
                    })
                    else {
                        return None;
                    };
                    let as_p = unsafe { (&(*inner_s_cb).ic).get_unchecked(arr_s_ic as usize) };
                    let aa_p = unsafe { (&(*inner_a_cb).ic).get_unchecked(arr_a_ic as usize) };
                    let as1 = as_p.lookup_own_data_slot(mid_shape, start_epoch)?;
                    let as2 = aa_p.lookup_own_data_slot(mid_shape, start_epoch)?;
                    if as1 != as2 {
                        return None;
                    }
                    let av = unsafe {
                        mid_obj
                            .as_ref_fast()
                            .properties()
                            .storage
                            .get_unchecked(as1)
                    };
                    if !av.is_object() {
                        return None;
                    }
                    (Some(ms1), mid_shape, mid_bits, as1, av.to_raw_bits())
                }
                _ => return None,
            };

        let arr_val = unsafe { JsValue::from_raw_bits_borrowed(arr_bits) };
        let arr_obj = arr_val.as_object_borrowed()?;
        if !arr_obj.is_array() {
            return None;
        }
        let arr_shape = unsafe { arr_obj.as_ref_fast().shape().to_addr_usize() };
        let mid_val = unsafe { JsValue::from_raw_bits_borrowed(mid_bits_expected) };
        let mid_obj_opt = mid_slot_opt.and_then(|_| mid_val.as_object_borrowed());

        let loop_limit = ctx.vm.runtime_limits.loop_iteration_limit();
        let mut idx = next_i as usize;
        let mut cur_loop_iter = loop_iter;
        let mut chunk_rem = if has_interrupt_hook {
            INTERRUPT_CHUNK_ITERS
        } else {
            usize::MAX
        };
        let mut last_elem_bits = crate::value::RawJsValueBits::EMPTY;
        let mut completed = false;
        let mut final_len = 0i32;
        let mut copy_cache: Option<CopyLoopCache> = None;
        let mut affine_cache: Option<AffineLoopCache> = None;
        let mut chain_verified = false;

        loop {
            if cur_loop_iter > loop_limit || cur_epoch != start_epoch || chunk_rem == 0 {
                break;
            }
            if !chain_verified {
                let chain_ok = if let Some(ms) = mid_slot_opt {
                    let ro = unsafe { recv_obj.as_ref_fast() };
                    if ro.shape().to_addr_usize() != recv_shape {
                        false
                    } else {
                        let cur_mb =
                            unsafe { ro.properties().storage.get_unchecked(ms).to_raw_bits() };
                        if cur_mb != mid_bits_expected {
                            false
                        } else if let Some(ref mo) = mid_obj_opt {
                            let mref = unsafe { mo.as_ref_fast() };
                            mref.shape().to_addr_usize() == mid_shape_expected
                                && unsafe {
                                    mref.properties()
                                        .storage
                                        .get_unchecked(arr_slot)
                                        .to_raw_bits()
                                        == arr_bits
                                }
                        } else {
                            false
                        }
                    }
                } else {
                    let ro = unsafe { recv_obj.as_ref_fast() };
                    ro.shape().to_addr_usize() == recv_shape
                        && unsafe {
                            ro.properties()
                                .storage
                                .get_unchecked(arr_slot)
                                .to_raw_bits()
                                == arr_bits
                        }
                };
                if !chain_ok {
                    break;
                }
                chain_verified = true;
            }

            // Fast contiguous burst over `&elems[idx..len]` when `copy_cache` or
            // `affine_cache` is hot and proven non-aliasing with the collection chain,
            // global objects, and element shapes.
            let (elem_bits_opt, len_usize) = {
                let ao = unsafe { arr_obj.as_ref_fast() };
                let props = ao.properties();
                let Some(len_i) = (unsafe { props.storage.get_unchecked(0).as_i32() }) else {
                    break;
                };
                if len_i < 0 {
                    break;
                }
                if idx >= len_i as usize {
                    final_len = len_i;
                    completed = true;
                    break;
                }
                let crate::object::IndexedProperties::DenseElement(ref elems) =
                    props.indexed_properties
                else {
                    break;
                };
                if elems.len() != len_i as usize {
                    break;
                }
                let max_steps = (len_i as usize - idx)
                    .min(chunk_rem)
                    .min(loop_limit.saturating_sub(cur_loop_iter).saturating_add(1) as usize);
                let cross_safe = match (&copy_cache, &affine_cache) {
                    (Some(cc), Some(ac)) => {
                        cc.dst_val_shape != ac.gp_shape
                            && ac.var_shape != cc.d_gp_shape
                            && ac.var_shape != cc.s_gp_shape
                    }
                    _ => true,
                };
                if max_steps > 0
                    && cross_safe
                    && (copy_cache.as_ref().is_some_and(|c| c.non_aliasing)
                        || affine_cache.as_ref().is_some_and(|a| a.non_aliasing))
                {
                    let mut advanced = 0usize;
                    while advanced < max_steps {
                        let eb = unsafe { elems.get_unchecked(idx + advanced).to_raw_bits() };
                        let ev = unsafe { JsValue::from_raw_bits_borrowed(eb) };
                        let Some(eobj) = ev.as_object_borrowed() else {
                            break;
                        };
                        let esh = unsafe { eobj.as_ref_fast().shape().to_addr_usize() };
                        let ok = if let Some(ref cc) = copy_cache
                            && cc.non_aliasing
                            && cc.elem_shape == esh
                        {
                            exec_copy_step_unchecked(cc, &eobj)
                        } else if let Some(ref ac) = affine_cache
                            && ac.non_aliasing
                            && ac.elem_shape == esh
                        {
                            exec_affine_step_unchecked(ac, &eobj)
                        } else {
                            false
                        };
                        if !ok {
                            break;
                        }
                        last_elem_bits = eb;
                        advanced += 1;
                    }
                    if advanced > 0 {
                        idx += advanced;
                        cur_loop_iter = cur_loop_iter.wrapping_add(advanced as u64);
                        if has_interrupt_hook {
                            chunk_rem -= advanced;
                        }
                        if idx >= len_i as usize {
                            final_len = len_i;
                            completed = true;
                            break;
                        }
                        if cur_loop_iter > loop_limit || chunk_rem == 0 {
                            break;
                        }
                    }
                }
                (elems.get(idx).map(JsValue::to_raw_bits), len_i as usize)
            };
            let _ = len_usize;
            let Some(elem_bits) = elem_bits_opt else {
                break;
            };
            let elem_val = unsafe { JsValue::from_raw_bits_borrowed(elem_bits) };
            let Some(elem_obj) = elem_val.as_object_borrowed() else {
                break;
            };
            let elem_shape = unsafe { elem_obj.as_ref_fast().shape().to_addr_usize() };
            let Some((exec_cb, _)) =
                exec_ic.lookup_fast_method(elem_shape, start_epoch, caller_realm_addr)
            else {
                break;
            };
            let leaf = unsafe { (*exec_cb).leaf_fast_path };
            let (step_ok, may_alias) = match leaf {
                LeafFastPath::ReturnUndefined
                | LeafFastPath::ReturnBool(_)
                | LeafFastPath::ReturnNull
                | LeafFastPath::ReturnI32(_) => (true, false),
                LeafFastPath::CopyThisMethodPropToThisMethodProp {
                    dst_m_ic,
                    src_m_ic,
                    src_p_ic,
                    dst_p_ic,
                } => {
                    if let Some(ref cc) = copy_cache
                        && cc.elem_shape == elem_shape
                        && cc.exec_cb == exec_cb
                        && exec_copy_cached_checked(cc, &elem_obj, ctx)
                    {
                        (true, !cc.non_aliasing)
                    } else if let Some(new_cc) = populate_and_exec_copy_cache(
                        exec_cb,
                        &elem_obj,
                        elem_shape,
                        dst_m_ic,
                        src_m_ic,
                        src_p_ic,
                        dst_p_ic,
                        recv_shape,
                        mid_shape_expected,
                        arr_shape,
                        start_epoch,
                        caller_realm_addr,
                        ctx,
                    ) {
                        let na = new_cc.non_aliasing;
                        copy_cache = Some(new_cc);
                        (true, !na)
                    } else {
                        (
                            exec_other_leaf(exec_cb, &elem_obj, &mut cur_epoch, ctx),
                            true,
                        )
                    }
                }
                LeafFastPath::BranchThisPropAffine => {
                    if let Some(new_ac) = populate_and_exec_affine_cache(
                        exec_cb,
                        &elem_obj,
                        elem_shape,
                        recv_shape,
                        mid_shape_expected,
                        arr_shape,
                        start_epoch,
                        ctx,
                    ) {
                        let na = new_ac.non_aliasing;
                        affine_cache = Some(new_ac);
                        (true, !na)
                    } else {
                        (
                            exec_branch_this_prop_affine(exec_cb, &elem_obj, start_epoch, ctx)
                                .is_some(),
                            true,
                        )
                    }
                }
                LeafFastPath::None => (false, true),
                _ if leaf.is_free_or_closure() => (false, true),
                _ => (
                    exec_other_leaf(exec_cb, &elem_obj, &mut cur_epoch, ctx),
                    true,
                ),
            };
            if !step_ok {
                break;
            }
            if may_alias {
                chain_verified = false;
            }
            last_elem_bits = elem_bits;
            cur_loop_iter = cur_loop_iter.wrapping_add(1);
            if has_interrupt_hook {
                chunk_rem -= 1;
            }
            idx += 1;
        }

        if completed {
            let stack_ptr = ctx.vm.stack.stack.as_mut_ptr();
            unsafe {
                write_reg_cold(stack_ptr.add(i_slot), JsValue::new(idx as i32));
                if cloop.r_lhs != cloop.r_i {
                    write_reg_cold(
                        stack_ptr.add(rp + cloop.r_lhs as usize),
                        JsValue::new(idx as i32),
                    );
                }
                write_reg_cold(
                    stack_ptr.add(rp + cloop.r_sz as usize),
                    JsValue::new(final_len),
                );
                if !last_elem_bits.is_empty() {
                    let last_val = (*JsValue::from_raw_bits_borrowed(last_elem_bits)).clone();
                    write_reg_cold(stack_ptr.add(rp + cloop.r_c as usize), last_val);
                    if cloop.r_c0 != cloop.r_c && cloop.r_c0 != cloop.r_sz {
                        let last_val0 = (*JsValue::from_raw_bits_borrowed(last_elem_bits)).clone();
                        write_reg_cold(stack_ptr.add(rp + cloop.r_c0 as usize), last_val0);
                    }
                }
            }
            Some((true, cur_loop_iter.wrapping_add(1), cur_epoch))
        } else if idx > next_i as usize {
            let stack_ptr = ctx.vm.stack.stack.as_mut_ptr();
            unsafe {
                write_reg_cold(stack_ptr.add(i_slot), JsValue::new((idx - 1) as i32));
                if !last_elem_bits.is_empty() {
                    let last_val = (*JsValue::from_raw_bits_borrowed(last_elem_bits)).clone();
                    write_reg_cold(stack_ptr.add(rp + cloop.r_c as usize), last_val);
                }
            }
            Some((false, cur_loop_iter, cur_epoch))
        } else {
            None
        }
    }
    #[cfg(feature = "jsvalue-enum")]
    {
        let _ = (
            cloop,
            code_block_ptr,
            rp,
            this_slot,
            flags,
            caller_realm_addr,
            loop_iter,
            ic_epoch,
            has_interrupt_hook,
            ctx,
            &mut exec_other_leaf,
        );
        None
    }
}

/// Executes [`LeafFastPath::FilterObjCollectionPush`]:
/// `var excl = arg0.<excl_ic>; var cc = arg0.<coll_ic>;`
/// `for (var i = 0; i < cc.<size_ic>(); i++) { var c = cc.<at_ic>(i); if (c != excl && c.<pred_ic>()) arg1.<add_ic>(c); }`
///
/// Atomic two-phase execution: validates and collects up to 16 matching elements
/// without mutating anything; on any cache miss, >16 elements, or unusual value,
/// returns `None` with zero side effects so normal bytecode executes cleanly.
#[inline]
pub(crate) fn exec_filter_obj_collection_push(
    cb_ptr: *const CodeBlock,
    arg0_idx: usize,
    arg1_idx: usize,
    caller_realm_addr: usize,
    ic_epoch: u64,
    ctx: &Context,
) -> Option<()> {
    #[cfg(not(feature = "jsvalue-enum"))]
    {
        let meta = unsafe { (*cb_ptr).filter_push.as_deref()? };
        let ics = unsafe { &(*cb_ptr).ic };

        let (excl_bits, coll_bits) = {
            let src_obj =
                unsafe { ctx.vm.stack.stack.get_unchecked(arg0_idx) }.as_object_borrowed()?;
            let so = unsafe { src_obj.as_ref_fast() };
            let sh = so.shape().to_addr_usize();
            let es = unsafe { ics.get_unchecked(meta.excl_ic as usize) }
                .lookup_own_data_slot(sh, ic_epoch)?;
            let cs = unsafe { ics.get_unchecked(meta.coll_ic as usize) }
                .lookup_own_data_slot(sh, ic_epoch)?;
            let st = &so.properties().storage;
            let ev = unsafe { st.get_unchecked(es) };
            let cv = unsafe { st.get_unchecked(cs) };
            if !cv.is_object() {
                return None;
            }
            if !(ev.is_object() || ev.is_null() || ev.is_undefined()) {
                return None;
            }
            (ev.to_raw_bits(), cv.to_raw_bits())
        };

        let coll_val = unsafe { JsValue::from_raw_bits_borrowed(coll_bits) };
        let coll_obj = coll_val.as_object_borrowed()?;
        let coll_shape = unsafe { coll_obj.as_ref_fast().shape().to_addr_usize() };
        let (size_cb, _) = unsafe { ics.get_unchecked(meta.size_ic as usize) }.lookup_fast_method(
            coll_shape,
            ic_epoch,
            caller_realm_addr,
        )?;
        let (at_cb, _) = unsafe { ics.get_unchecked(meta.at_ic as usize) }.lookup_fast_method(
            coll_shape,
            ic_epoch,
            caller_realm_addr,
        )?;
        let (LeafFastPath::ReturnThisPropLength(s_ic), LeafFastPath::ReturnThisPropAt(a_ic)) =
            (unsafe { (*size_cb).leaf_fast_path }, unsafe {
                (*at_cb).leaf_fast_path
            })
        else {
            return None;
        };
        let ss = unsafe { (&(*size_cb).ic).get_unchecked(s_ic as usize) }
            .lookup_own_data_slot(coll_shape, ic_epoch)?;
        let as_ = unsafe { (&(*at_cb).ic).get_unchecked(a_ic as usize) }
            .lookup_own_data_slot(coll_shape, ic_epoch)?;
        if ss != as_ {
            return None;
        }
        let src_arr_bits = {
            let av = unsafe {
                coll_obj
                    .as_ref_fast()
                    .properties()
                    .storage
                    .get_unchecked(ss)
            };
            if !av.is_object() {
                return None;
            }
            av.to_raw_bits()
        };
        let src_arr_val = unsafe { JsValue::from_raw_bits_borrowed(src_arr_bits) };
        let src_arr_obj = src_arr_val.as_object_borrowed()?;
        if !src_arr_obj.is_array() {
            return None;
        }

        let mut matched = [crate::value::RawJsValueBits::EMPTY; FILTER_PUSH_MAX_ELEMS];
        let mut match_count = 0usize;
        let pred_ic = unsafe { ics.get_unchecked(meta.pred_ic as usize) };
        let frame = ctx.vm.frame();
        let global_env = frame.realm.environment();
        let env_clean = !global_env.with() && !global_env.poisoned();
        let loop_limit = ctx.vm.runtime_limits.loop_iteration_limit();

        {
            let ao = unsafe { src_arr_obj.as_ref_fast() };
            let props = ao.properties();
            let len_i = unsafe { props.storage.get_unchecked(0).as_i32()? };
            if len_i < 0 || (len_i as usize) > FILTER_PUSH_MAX_ELEMS {
                return None;
            }
            if (len_i as u64) > loop_limit {
                return None;
            }
            if len_i == 0 {
                return Some(());
            }
            let crate::object::IndexedProperties::DenseElement(ref elems) =
                props.indexed_properties
            else {
                return None;
            };
            if elems.len() != len_i as usize {
                return None;
            }
            for elem in elems {
                let Some(eobj) = elem.as_object_borrowed() else {
                    return None;
                };
                let eb = elem.to_raw_bits();
                if eb == excl_bits {
                    continue;
                }
                let esh = unsafe { eobj.as_ref_fast().shape().to_addr_usize() };
                let (pred_cb, _) = pred_ic.lookup_fast_method(esh, ic_epoch, caller_realm_addr)?;
                let keep = match unsafe { (*pred_cb).leaf_fast_path } {
                    LeafFastPath::ReturnBool(b) => b,
                    LeafFastPath::ReturnThisProp(p_ic) => {
                        let ps = unsafe { (&(*pred_cb).ic).get_unchecked(p_ic as usize) }
                            .lookup_own_data_slot(esh, ic_epoch)?;
                        unsafe {
                            eobj.as_ref_fast()
                                .properties()
                                .storage
                                .get_unchecked(ps)
                                .as_boolean()?
                        }
                    }
                    LeafFastPath::ThisPropNotEqGlobalProp {
                        this_ic,
                        bind_idx,
                        global_ic,
                        prop_ic,
                    } => {
                        if !env_clean
                            || !unsafe {
                                (&(*pred_cb).bindings)
                                    .get_unchecked(bind_idx as usize)
                                    .is_global()
                            }
                        {
                            return None;
                        }
                        let pics = unsafe { &(*pred_cb).ic };
                        let g_ic = unsafe { pics.get_unchecked(global_ic as usize) };
                        if !g_ic.is_absent_from_global_lexical(&frame.realm) {
                            return None;
                        }
                        let gp_ic = unsafe { pics.get_unchecked(prop_ic as usize) };
                        let rhs = {
                            let gobj = unsafe { frame.realm.global_object().as_ref_fast() };
                            let gs =
                                g_ic.lookup_own_data_slot(gobj.shape().to_addr_usize(), ic_epoch)?;
                            let gmid = unsafe { gobj.properties().storage.get_unchecked(gs) }
                                .as_object_borrowed()?;
                            let gmo = unsafe { gmid.as_ref_fast() };
                            let gps = gp_ic
                                .lookup_own_data_slot(gmo.shape().to_addr_usize(), ic_epoch)?;
                            unsafe { gmo.properties().storage.get_unchecked(gps).as_i32()? }
                        };
                        let ts = unsafe { pics.get_unchecked(this_ic as usize) }
                            .lookup_own_data_slot(esh, ic_epoch)?;
                        let lhs = unsafe {
                            eobj.as_ref_fast()
                                .properties()
                                .storage
                                .get_unchecked(ts)
                                .as_i32()?
                        };
                        lhs != rhs
                    }
                    _ => return None,
                };
                if keep {
                    matched[match_count] = eb;
                    match_count += 1;
                }
            }
        }

        if match_count == 0 {
            return Some(());
        }

        let dst_obj = unsafe { ctx.vm.stack.stack.get_unchecked(arg1_idx) }.as_object_borrowed()?;
        let dst_shape = unsafe { dst_obj.as_ref_fast().shape().to_addr_usize() };
        let (add_cb, _) = unsafe { ics.get_unchecked(meta.add_ic as usize) }.lookup_fast_method(
            dst_shape,
            ic_epoch,
            caller_realm_addr,
        )?;
        let LeafFastPath::ThisPropArrayPush(dst_prop_ic, push_ic) =
            (unsafe { (*add_cb).leaf_fast_path })
        else {
            return None;
        };
        let d_slot = unsafe { (&(*add_cb).ic).get_unchecked(dst_prop_ic as usize) }
            .lookup_own_data_slot(dst_shape, ic_epoch)?;
        let dst_arr_bits = {
            let av = unsafe {
                dst_obj
                    .as_ref_fast()
                    .properties()
                    .storage
                    .get_unchecked(d_slot)
            };
            if !av.is_object() {
                return None;
            }
            av.to_raw_bits()
        };
        if dst_arr_bits == src_arr_bits {
            return None;
        }
        let dst_arr_val = unsafe { JsValue::from_raw_bits_borrowed(dst_arr_bits) };
        let dst_arr_obj = dst_arr_val.as_object_borrowed()?;
        if !dst_arr_obj.is_array() {
            return None;
        }
        let default_array_shape = frame
            .realm
            .intrinsics()
            .templates()
            .array()
            .shape()
            .to_addr_usize();
        let p_ic = unsafe { (&(*add_cb).ic).get_unchecked(push_ic as usize) };
        let is_array_push = if let Some(entry) =
            p_ic.lookup_fast_slot(default_array_shape, ic_epoch)
            && entry.proto_depth > 0
            && !entry.slot_attrs.has_get()
            && !entry.proto_val.is_empty()
        {
            if ctx.vm.array_methods_epoch.get() == ic_epoch
                && ctx.vm.array_methods_realm.get() == caller_realm_addr
                && !ctx.vm.array_push_bits.get().is_empty()
            {
                entry.proto_val == ctx.vm.array_push_bits.get()
            } else {
                let native_call: fn(
                    &JsObject,
                    usize,
                    &mut crate::object::internal_methods::InternalMethodCallContext<'_>,
                )
                    -> crate::JsResult<crate::object::internal_methods::CallValue> =
                    crate::native_function::native_function_call;
                let array_push: crate::native_function::NativeFunctionPointer =
                    crate::builtins::Array::push;
                let mv = unsafe { JsValue::from_raw_bits_borrowed(entry.proto_val) };
                let ok = mv.as_object_borrowed().is_some_and(|fo| {
                    std::ptr::fn_addr_eq(fo.vtable().__call__, native_call)
                        && fo
                            .downcast_ref::<crate::native_function::NativeFunctionObject>()
                            .is_some_and(|nf| {
                                nf.constructor.is_none()
                                    && nf
                                        .f
                                        .as_fn_ptr()
                                        .is_some_and(|p| std::ptr::fn_addr_eq(p, array_push))
                            })
                });
                if ok {
                    if ctx.vm.array_methods_epoch.get() != ic_epoch
                        || ctx.vm.array_methods_realm.get() != caller_realm_addr
                    {
                        ctx.vm.array_methods_epoch.set(ic_epoch);
                        ctx.vm.array_methods_realm.set(caller_realm_addr);
                        ctx.vm
                            .array_pop_bits
                            .set(crate::value::RawJsValueBits::EMPTY);
                    }
                    ctx.vm.array_push_bits.set(entry.proto_val);
                }
                ok
            }
        } else {
            false
        };
        if !is_array_push || !crate::builtins::Array::array_proto_chain_has_no_indices(ctx) {
            return None;
        }
        let arr_b = unsafe { dst_arr_obj.as_mut_fast() };
        if !arr_b.extensible || arr_b.shape().to_addr_usize() != default_array_shape {
            return None;
        }
        let cur_len = unsafe { arr_b.properties.storage.get_unchecked(0).as_i32()? };
        if cur_len < 0 {
            return None;
        }
        let new_len = cur_len.checked_add(match_count as i32)?;
        let crate::object::IndexedProperties::DenseElement(ref mut elems) =
            arr_b.properties.indexed_properties
        else {
            return None;
        };
        if elems.len() != cur_len as usize {
            return None;
        }
        for &mb in &matched[..match_count] {
            let v = unsafe { (*JsValue::from_raw_bits_borrowed(mb)).clone() };
            elems.push(v);
        }
        unsafe {
            *arr_b.properties.storage.get_unchecked_mut(0) = JsValue::new(new_len);
        }
        Some(())
    }
    #[cfg(feature = "jsvalue-enum")]
    {
        let _ = (cb_ptr, arg0_idx, arg1_idx, caller_realm_addr, ic_epoch, ctx);
        None
    }
}

/// Fused 2-argument property-read leaf method dispatch from `PushMethodByName`:
/// handles `obj.<method>(arg0, arg1)` where `arg0` is a property read
/// (`GetThisPropertyByName`, `GetThisProperty2`, or `GetPropertyByName` followed by
/// `PushFromRegisterTake`) and `arg1` is any of those or `PushFromRegister[Take]`,
/// followed by `Call 2`, when `obj.<method>` resolves to a pure 2-arg leaf method
/// (`CompareArgsProp` or `SelectArgByThisMethod2`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_exec_fused_method_call2_leaf(
    code_block_ptr: *const CodeBlock,
    bytes_ptr: *const u8,
    bytes_len: usize,
    op_end_pc: usize,
    obj_slot: usize,
    ic: &InlineCache,
    this_slot: usize,
    rp: usize,
    flags: CallFrameFlags,
    caller_realm_addr: usize,
    ic_epoch: u64,
    ctx: &mut Context,
) -> Option<(JsValue, usize)> {
    #[cfg(not(feature = "jsvalue-enum"))]
    {
        #[derive(Clone, Copy)]
        enum ArgExpr {
            ThisProp(usize),
            ThisProp2(usize, usize),
            ObjProp(usize, usize),
            Reg(usize, bool),
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        unsafe fn read_u32_raw(ptr: *const u8, off: usize) -> u32 {
            unsafe { std::ptr::read_unaligned(ptr.add(off).cast::<u32>()) }
        }

        #[inline(always)]
        #[allow(clippy::inline_always)]
        fn parse_arg(
            bytes_ptr: *const u8,
            bytes_len: usize,
            pc: usize,
            has_this: bool,
        ) -> Option<(ArgExpr, usize)> {
            if pc >= bytes_len {
                return None;
            }
            let b = unsafe { *bytes_ptr.add(pc) };
            if b == Opcode::GetThisPropertyByName as u8
                && has_this
                && pc + 14 <= bytes_len
                && unsafe { *bytes_ptr.add(pc + 9) } == Opcode::PushFromRegisterTake as u8
                && unsafe { read_u32_raw(bytes_ptr, pc + 1) == read_u32_raw(bytes_ptr, pc + 10) }
            {
                let ic0 = unsafe { read_u32_raw(bytes_ptr, pc + 5) } as usize;
                Some((ArgExpr::ThisProp(ic0), pc + 14))
            } else if b == Opcode::GetThisProperty2 as u8
                && has_this
                && pc + 18 <= bytes_len
                && unsafe { *bytes_ptr.add(pc + 13) } == Opcode::PushFromRegisterTake as u8
                && unsafe { read_u32_raw(bytes_ptr, pc + 1) == read_u32_raw(bytes_ptr, pc + 14) }
            {
                let ic1 = unsafe { read_u32_raw(bytes_ptr, pc + 5) } as usize;
                let ic2 = unsafe { read_u32_raw(bytes_ptr, pc + 9) } as usize;
                Some((ArgExpr::ThisProp2(ic1, ic2), pc + 18))
            } else if b == Opcode::GetPropertyByName as u8
                && pc + 18 <= bytes_len
                && unsafe { *bytes_ptr.add(pc + 13) } == Opcode::PushFromRegisterTake as u8
                && unsafe { read_u32_raw(bytes_ptr, pc + 1) == read_u32_raw(bytes_ptr, pc + 14) }
            {
                let obj_r = unsafe { read_u32_raw(bytes_ptr, pc + 5) } as usize;
                let ic0 = unsafe { read_u32_raw(bytes_ptr, pc + 9) } as usize;
                Some((ArgExpr::ObjProp(obj_r, ic0), pc + 18))
            } else if (b == Opcode::PushFromRegister as u8
                || b == Opcode::PushFromRegisterTake as u8)
                && pc + 5 <= bytes_len
            {
                let r = unsafe { read_u32_raw(bytes_ptr, pc + 1) } as usize;
                Some((
                    ArgExpr::Reg(r, b == Opcode::PushFromRegisterTake as u8),
                    pc + 5,
                ))
            } else {
                None
            }
        }

        let has_this = flags.contains(CallFrameFlags::THIS_VALUE_CACHED);
        let (a0_expr, pc1) = parse_arg(bytes_ptr, bytes_len, op_end_pc, has_this)?;
        let (a1_expr, pc2) = parse_arg(bytes_ptr, bytes_len, pc1, has_this)?;
        if pc2 + 5 > bytes_len
            || unsafe { *bytes_ptr.add(pc2) } != Opcode::Call as u8
            || unsafe { read_u32_raw(bytes_ptr, pc2 + 1) } != 2
        {
            return None;
        }
        let next_pc = pc2 + 5;

        // Resolve callee method (either prototype method via `lookup_fast_method`
        // or own data-property function like `Strength.stronger` / `weaker` / `weakestOf`).
        let obj_bits = unsafe { ctx.vm.stack.stack.get_unchecked(obj_slot).to_raw_bits() };
        let obj_val = unsafe { JsValue::from_raw_bits_borrowed(obj_bits) };
        let obj_ref = obj_val.as_object_borrowed()?;
        let shape_addr = unsafe { obj_ref.as_ref_fast().shape().to_addr_usize() };
        let cb_ptr =
            if let Some((cb, _)) = ic.lookup_fast_method(shape_addr, ic_epoch, caller_realm_addr) {
                cb
            } else if let Some(slot) = ic.lookup_own_data_slot(shape_addr, ic_epoch) {
                let fv = unsafe {
                    obj_ref
                        .as_ref_fast()
                        .properties()
                        .storage
                        .get_unchecked(slot)
                };
                extract_ordinary_cb(fv, caller_realm_addr)?
            } else {
                return None;
            };

        let leaf = unsafe { (*cb_ptr).leaf_fast_path };
        let (cmp_cb, is_select) = match leaf {
            LeafFastPath::CompareArgsProp { .. } => (cb_ptr, false),
            LeafFastPath::SelectArgByThisMethod2 { method_ic } => {
                let m_ic = unsafe { (&(*cb_ptr).ic).get_unchecked(method_ic as usize) };
                let target_cb = if let Some((cb, _)) =
                    m_ic.lookup_fast_method(shape_addr, ic_epoch, caller_realm_addr)
                {
                    cb
                } else if let Some(slot) = m_ic.lookup_own_data_slot(shape_addr, ic_epoch) {
                    let fv = unsafe {
                        obj_ref
                            .as_ref_fast()
                            .properties()
                            .storage
                            .get_unchecked(slot)
                    };
                    extract_ordinary_cb(fv, caller_realm_addr)?
                } else {
                    return None;
                };
                if !matches!(
                    unsafe { (*target_cb).leaf_fast_path },
                    LeafFastPath::CompareArgsProp { .. }
                ) {
                    return None;
                }
                (target_cb, true)
            }
            _ => return None,
        };

        let ics = unsafe { &(*code_block_ptr).ic };
        let stack = &ctx.vm.stack.stack;
        let eval_arg_bits = |expr: ArgExpr| -> Option<crate::value::RawJsValueBits> {
            match expr {
                ArgExpr::ThisProp(ic0) => {
                    let to = unsafe { stack.get_unchecked(this_slot) }.as_object_borrowed()?;
                    let o = unsafe { to.as_ref_fast() };
                    let s = unsafe { ics.get_unchecked(ic0) }
                        .lookup_own_data_slot(o.shape().to_addr_usize(), ic_epoch)?;
                    Some(unsafe { o.properties().storage.get_unchecked(s).to_raw_bits() })
                }
                ArgExpr::ThisProp2(ic1, ic2) => {
                    let to = unsafe { stack.get_unchecked(this_slot) }.as_object_borrowed()?;
                    let o1 = unsafe { to.as_ref_fast() };
                    let s1 = unsafe { ics.get_unchecked(ic1) }
                        .lookup_own_data_slot(o1.shape().to_addr_usize(), ic_epoch)?;
                    let mid = unsafe { o1.properties().storage.get_unchecked(s1) }
                        .as_object_borrowed()?;
                    let o2 = unsafe { mid.as_ref_fast() };
                    let s2 = unsafe { ics.get_unchecked(ic2) }
                        .lookup_own_data_slot(o2.shape().to_addr_usize(), ic_epoch)?;
                    Some(unsafe { o2.properties().storage.get_unchecked(s2).to_raw_bits() })
                }
                ArgExpr::ObjProp(obj_r, ic0) => {
                    let oo = unsafe { stack.get_unchecked(rp + obj_r) }.as_object_borrowed()?;
                    let o = unsafe { oo.as_ref_fast() };
                    let s = unsafe { ics.get_unchecked(ic0) }
                        .lookup_own_data_slot(o.shape().to_addr_usize(), ic_epoch)?;
                    Some(unsafe { o.properties().storage.get_unchecked(s).to_raw_bits() })
                }
                ArgExpr::Reg(r, _) => Some(unsafe { stack.get_unchecked(rp + r).to_raw_bits() }),
            }
        };

        let a0_bits = eval_arg_bits(a0_expr)?;
        let a1_bits = eval_arg_bits(a1_expr)?;
        let a0_v = unsafe { JsValue::from_raw_bits_borrowed(a0_bits) };
        let a1_v = unsafe { JsValue::from_raw_bits_borrowed(a1_bits) };
        let o0 = a0_v.as_object_borrowed()?;
        let o1 = a1_v.as_object_borrowed()?;

        let LeafFastPath::CompareArgsProp {
            prop_ic0,
            prop_ic1,
            op,
        } = (unsafe { (*cmp_cb).leaf_fast_path })
        else {
            return None;
        };
        let ic0 = unsafe { (&(*cmp_cb).ic).get_unchecked(prop_ic0 as usize) };
        let ic1 = unsafe { (&(*cmp_cb).ic).get_unchecked(prop_ic1 as usize) };
        let v0 = {
            let obj = unsafe { o0.as_ref_fast() };
            let s = ic0.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)?;
            unsafe { obj.properties().storage.get_unchecked(s).as_i32()? }
        };
        let v1 = {
            let obj = unsafe { o1.as_ref_fast() };
            let s = ic1.lookup_own_data_slot(obj.shape().to_addr_usize(), ic_epoch)?;
            unsafe { obj.properties().storage.get_unchecked(s).as_i32()? }
        };
        let cmp = match op {
            0 => v0 < v1,
            1 => v0 > v1,
            2 => v0 <= v1,
            _ => v0 >= v1,
        };
        let res = if is_select {
            if cmp {
                (*a0_v).clone()
            } else {
                (*a1_v).clone()
            }
        } else {
            JsValue::new(cmp)
        };
        drop(o0);
        drop(o1);
        // Clear any `PushFromRegisterTake` source registers now that execution succeeded.
        let stack_ptr = ctx.vm.stack.stack.as_mut_ptr();
        if let ArgExpr::Reg(r, true) = a0_expr {
            unsafe { write_reg_cold(stack_ptr.add(rp + r), JsValue::undefined()) };
        }
        if let ArgExpr::Reg(r, true) = a1_expr {
            unsafe { write_reg_cold(stack_ptr.add(rp + r), JsValue::undefined()) };
        }
        Some((res, next_pc))
    }
    #[cfg(feature = "jsvalue-enum")]
    {
        let _ = (
            code_block_ptr,
            bytes_ptr,
            bytes_len,
            op_end_pc,
            obj_slot,
            ic,
            this_slot,
            rp,
            flags,
            caller_realm_addr,
            ic_epoch,
            ctx,
        );
        None
    }
}
