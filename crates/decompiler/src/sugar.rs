//! Syntax sugar recovery, short-circuit/ternary folding, interference-safe De-SSA,
//! parallel edge-copy sequentialization, and order-preserving expression inlining.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::cfg::{compute_dominators, dominates, rebuild_cfg_edges};
use crate::descriptor::JType;
use crate::ir::{
    BinOp, BlockId, ConcatTemplatePart, InvokeKind, Literal, MethodIr, ResolvedIndy, Stmt, StmtId,
    Terminator, UnaryOp, ValueId, ValueOp, VarId, VarKind,
};
use crate::lifter::{count_value_uses, simplify_trivial_phis};
use crate::resolver::ClassIndex;
use crate::types::{infer_types_with_index, join_types, negate_condition};

/// Execute all sugar passes and De-SSA materialization on `MethodIr`.
pub fn run_sugar_and_dessa(ir: &mut MethodIr) {
    run_sugar_and_dessa_with_index(ir, &ClassIndex::empty());
}

pub fn run_sugar_and_dessa_with_index(ir: &mut MethodIr, index: &ClassIndex) {
    // Phase A0: Merge deferred `new T` + `invokespecial T.<init>` and recover deferred `super(...)`/`this(...)`!
    merge_deferred_new_init(ir);
    recover_deferred_super_this_init(ir);

    // Phase A: SSA-level syntax sugar
    sugar_string_concat_indy(ir);
    sugar_string_builder_chains(ir);
    sugar_array_initializers(ir);

    // Phase B: CFG-level expression folding (short-circuit &&/||, boolean & ternary diamonds)
    let mut folded_any = false;
    for _ in 0..8 {
        let a = fold_short_circuit_conditions(ir);
        let b = fold_boolean_and_ternary_diamonds(ir);
        if a || b {
            folded_any = true;
            simplify_trivial_phis(ir);
            merge_deferred_new_init(ir);
            recover_deferred_super_this_init(ir);
        } else {
            break;
        }
    }
    if folded_any {
        merge_single_pred_goto_blocks(ir);
        sugar_array_initializers(ir);
        infer_types_with_index(ir, index);
    }

    // Phase C: De-SSA (Phi materialization, parallel edge copies, order-preserving inlining)
    dessa_and_inline(ir);

    // Phase D: Statement-level sugar (fuse temp copies, i++, i--, +=, and place pre-super synthetic stores after super())
    sugar_statements(ir);
    reorder_pre_super_field_stores(ir);
    reconcile_var_types(ir, index);

    // Phase E: Ensure all variable names are legal, unique Java identifiers.
    sanitize_var_names(ir);
}

/// Ensure every non-parameter local variable's declared type is a supertype (LUB) of all
/// reference values assigned to it across reachable blocks, preventing `List -> ArrayList`
/// incompatible-type errors when exception-handler Phis or late assignments widen a variable.
fn reconcile_var_types(ir: &mut MethodIr, index: &ClassIndex) {
    let reachable: HashSet<BlockId> = crate::cfg::compute_rpo(&ir.blocks, ir.entry, true)
        .into_iter()
        .collect();
    for _ in 0..8 {
        let mut changed = false;
        let mut updates: Vec<(VarId, JType)> = Vec::new();
        for bb in &ir.blocks {
            if !reachable.contains(&bb.id) {
                continue;
            }
            for &sid in &bb.stmts {
                if let Stmt::AssignVar { var, value } = ir.stmt(sid).stmt {
                    let vd = ir.var(var);
                    if !matches!(vd.kind, VarKind::Local | VarKind::Temp) {
                        continue;
                    }
                    let rhs_ty = &ir.val(value).ty;
                    if vd.ty.is_reference()
                        && rhs_ty.is_reference()
                        && *rhs_ty != JType::Null
                        && *rhs_ty != JType::Unknown
                        && vd.ty != *rhs_ty
                    {
                        let joined = join_types(&vd.ty, rhs_ty, ir, None, index);
                        if joined != vd.ty {
                            updates.push((var, joined));
                        }
                    }
                }
            }
        }
        for (var, new_ty) in updates {
            if ir.var(var).ty != new_ty {
                ir.var_mut(var).ty = new_ty.clone();
                // Keep Var reads and values bound directly to `var` consistent with its widened type
                for vi in 0..ir.values.len() {
                    if ir.values[vi].bound_var == Some(var)
                        || matches!(ir.values[vi].op, ValueOp::Var(vid) if vid == var)
                    {
                        if ir.values[vi].ty.is_reference() && ir.values[vi].ty != new_ty {
                            let cur_ty = ir.values[vi].ty.clone();
                            let j = join_types(&cur_ty, &new_ty, ir, None, index);
                            if j == new_ty {
                                ir.values[vi].ty = new_ty.clone();
                            }
                        }
                    }
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Convert `invokespecial <init>` on `this` (which may have passed through a ternary/branch stack Phi
/// during lifting) into `Stmt::SuperOrThisInit`.
fn recover_deferred_super_this_init(ir: &mut MethodIr) {
    if !ir.is_constructor {
        return;
    }
    for si in 0..ir.stmts.len() {
        let Stmt::Eval(vid) = ir.stmts[si].stmt else {
            continue;
        };
        let init_info = match &ir.val(vid).op {
            ValueOp::Invoke {
                kind: InvokeKind::Special,
                owner,
                name,
                receiver: Some(recv),
                args,
                arg_types,
                ..
            } if name == "<init>" => {
                let recv_is_this = matches!(
                    ir.val(*recv).op,
                    ValueOp::Param {
                        slot: 0,
                        is_this: true
                    }
                );
                if recv_is_this {
                    Some((owner != &ir.class_name, args.clone(), arg_types.clone()))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((is_super, args, arg_types)) = init_info {
            ir.stmts[si].stmt = Stmt::SuperOrThisInit {
                is_super,
                args,
                arg_types,
            };
        }
    }
}

/// Merge trivial `b0 -> Goto(b1)` chains when `b1` has unique predecessor `b0`, zero Phis,
/// identical exception handlers, and is not a handler entry. This brings folded ternary/short-circuit
/// expressions into the same block as their consumer (essential for `super(cond ? a : b)`!).
fn merge_single_pred_goto_blocks(ir: &mut MethodIr) {
    loop {
        let mut merged_one = false;
        let n = ir.blocks.len();
        for bi in 0..n {
            let b0 = BlockId(bi as u32);
            let Terminator::Goto(b1) = ir.blocks[bi].terminator else {
                continue;
            };
            if b1 == b0 || b1 == ir.entry {
                continue;
            }
            if ir.block(b1).preds != [b0]
                || !ir.block(b1).phis.is_empty()
                || ir.block(b1).is_handler_entry
                || ir.block(b0).ex_succs != ir.block(b1).ex_succs
            {
                continue;
            }
            // Merge `b1` into `b0`!
            let b1_stmts = std::mem::take(&mut ir.blocks[b1.index()].stmts);
            let b1_term = std::mem::replace(
                &mut ir.blocks[b1.index()].terminator,
                Terminator::Unreachable,
            );
            let b1_end_pc = ir.blocks[b1.index()].end_pc;
            let b1_start_pc = ir.blocks[b1.index()].start_pc;
            let b0_pc = ir.blocks[bi].start_pc;
            // Reattribute values whose pc was in b1 to stay within b0's pc range if b0 doesn't cover them
            if b1_end_pc > ir.blocks[bi].end_pc && b1_start_pc == ir.blocks[bi].end_pc {
                ir.blocks[bi].end_pc = b1_end_pc;
            } else {
                for v in &mut ir.values {
                    if let Some(pc) = v.pc {
                        if pc >= b1_start_pc && pc < b1_end_pc {
                            v.pc = Some(b0_pc);
                        }
                    }
                }
            }
            ir.blocks[bi].stmts.extend(b1_stmts);
            ir.blocks[bi].terminator = b1_term;
            // Rewrite any Phi input referencing `b1` to reference `b0`!
            for v in &mut ir.values {
                if let ValueOp::Phi { ref mut inputs, .. } = v.op {
                    for (pred, _) in inputs.iter_mut() {
                        if *pred == b1 {
                            *pred = b0;
                        }
                    }
                }
            }
            rebuild_cfg_edges(&mut ir.blocks);
            merged_one = true;
            break;
        }
        if !merged_one {
            break;
        }
    }
}

/// In JVM bytecode, `javac` writes synthetic captured fields (`this.this$0 = p0;`, `this.val$x = p1;`)
/// BEFORE `invokespecial super.<init>()`. In Java source (JLS §8.8.7), `super(...)`/`this(...)` MUST
/// precede all field writes; move any pre-`super` `PutField` on `this` right after `SuperOrThisInit`!
fn reorder_pre_super_field_stores(ir: &mut MethodIr) {
    if !ir.is_constructor || ir.blocks.is_empty() {
        return;
    }
    let entry_idx = ir.entry.index();
    let stmts = ir.blocks[entry_idx].stmts.clone();
    let Some(super_pos) = stmts
        .iter()
        .position(|&sid| matches!(ir.stmt(sid).stmt, Stmt::SuperOrThisInit { .. }))
    else {
        return;
    };
    if super_pos == 0 {
        return;
    }
    let mut before = Vec::new();
    let mut moved_after = Vec::new();
    for &sid in &stmts[..super_pos] {
        let is_this_putfield = match &ir.stmt(sid).stmt {
            Stmt::PutField { object, .. } => {
                matches!(
                    ir.val(*object).op,
                    ValueOp::Param {
                        slot: 0,
                        is_this: true
                    }
                ) || ir
                    .val(*object)
                    .bound_var
                    .map_or(false, |v| ir.var(v).kind == VarKind::This)
            }
            _ => false,
        };
        if is_this_putfield {
            moved_after.push(sid);
        } else {
            before.push(sid);
        }
    }
    if moved_after.is_empty() {
        return;
    }
    let mut new_stmts = Vec::with_capacity(stmts.len());
    new_stmts.extend(before);
    new_stmts.push(stmts[super_pos]);
    new_stmts.extend(moved_after);
    new_stmts.extend_from_slice(&stmts[super_pos + 1..]);
    ir.blocks[entry_idx].stmts = new_stmts;
}

/// Merge `invokespecial <init>` whose receiver was a `ValueOp::New` that passed through a
/// stack Phi (e.g. `new Foo(cond ? a : b, ...)` where a ternary split blocks between `new` and `<init>`).
fn merge_deferred_new_init(ir: &mut MethodIr) {
    let mut candidates: Vec<(ValueId, ValueId, String)> = Vec::new();
    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        if let ValueOp::Invoke {
            kind: InvokeKind::Special,
            name,
            receiver: Some(recv),
            ..
        } = &ir.values[vi].op
        {
            if name == "<init>" {
                if let ValueOp::New { class_name } = &ir.val(*recv).op {
                    candidates.push((vid, *recv, class_name.clone()));
                }
            }
        }
    }
    for (invoke_vid, new_vid, class_name) in candidates {
        // Re-read LIVE `args` & `arg_types` from `ir.values[invoke_vid]` so substitutions from
        // earlier nested `new Outer(new Inner(...))` merges are NEVER clobbered by stale clones!
        let (args, arg_types) = match &ir.val(invoke_vid).op {
            ValueOp::Invoke {
                args, arg_types, ..
            } => (args.clone(), arg_types.clone()),
            _ => continue,
        };
        if args
            .iter()
            .any(|&a| ir.value_reaches(a, new_vid) || ir.value_reaches(a, invoke_vid))
        {
            continue;
        }
        ir.val_mut(invoke_vid).ty = JType::Object(class_name.clone());
        ir.val_mut(invoke_vid).op = ValueOp::NewObject {
            class_name,
            args,
            arg_types,
        };
        ir.substitute_value(new_vid, invoke_vid);
    }
}

/// Convert JDK 9+ `invokedynamic StringConcatFactory` into `ValueOp::StringConcat`.
fn sugar_string_concat_indy(ir: &mut MethodIr) {
    for vi in 0..ir.values.len() {
        let concat_info = match &ir.values[vi].op {
            ValueOp::InvokeDynamic {
                args,
                arg_types,
                resolved: Some(ResolvedIndy::StringConcat { parts }),
                ..
            } => Some((args.clone(), arg_types.clone(), parts.clone(), ir.values[vi].pc)),
            _ => None,
        };
        if let Some((args, arg_types, template_parts, pc)) = concat_info {
            let mut parts = Vec::with_capacity(template_parts.len());
            for tp in template_parts {
                match tp {
                    ConcatTemplatePart::Literal(s) => {
                        let lit = ir.alloc_value(
                            JType::java_lang_string(),
                            ValueOp::Const(Literal::String(s)),
                            pc,
                        );
                        parts.push(lit);
                    }
                    ConcatTemplatePart::Arg(idx) => {
                        if let Some(&arg_v) = args.get(idx) {
                            let coerced = coerce_concat_part(ir, arg_v, arg_types.get(idx), pc);
                            parts.push(coerced);
                        }
                    }
                }
            }
            ir.values[vi].op = ValueOp::StringConcat { parts };
            ir.values[vi].ty = JType::java_lang_string();
        }
    }
}

fn coerce_concat_part(
    ir: &mut MethodIr,
    v: ValueId,
    expected: Option<&JType>,
    pc: Option<u32>,
) -> ValueId {
    let Some(exp) = expected else {
        return v;
    };
    if *exp == JType::Char && ir.val(v).ty != JType::Char {
        return ir.alloc_value(
            JType::Char,
            ValueOp::Cast {
                operand: v,
                to: JType::Char,
                is_checkcast: false,
            },
            pc,
        );
    }
    if *exp == JType::Boolean && ir.val(v).ty != JType::Boolean {
        let zero = ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(0)), pc);
        return ir.alloc_value(
            JType::Boolean,
            ValueOp::Binary {
                op: BinOp::Ne,
                lhs: v,
                rhs: zero,
            },
            pc,
        );
    }
    v
}

/// Convert JDK 8 `new StringBuilder().append(a).append(b).toString()` into `ValueOp::StringConcat`.
fn sugar_string_builder_chains(ir: &mut MethodIr) {
    let uses = count_value_uses(ir);
    let mut elide_evals: HashSet<ValueId> = HashSet::new();

    for vi in 0..ir.values.len() {
        let is_to_string = matches!(
            &ir.values[vi].op,
            ValueOp::Invoke {
                kind: InvokeKind::Virtual,
                owner,
                name,
                receiver: Some(_),
                args,
                ..
            } if owner == "java/lang/StringBuilder" && name == "toString" && args.is_empty()
        );
        if !is_to_string {
            continue;
        }
        let ValueOp::Invoke {
            receiver: Some(mut cur),
            ..
        } = ir.values[vi].op.clone()
        else {
            continue;
        };

        let mut rev_parts: Vec<(ValueId, Option<JType>)> = Vec::new();
        let mut chain_vals: Vec<ValueId> = Vec::new();
        let mut valid = true;

        loop {
            if uses[cur.index()] != 1 {
                valid = false;
                break;
            }
            match &ir.val(cur).op {
                ValueOp::Invoke {
                    kind: InvokeKind::Virtual,
                    owner,
                    name,
                    receiver: Some(prev),
                    args,
                    arg_types,
                    ..
                } if owner == "java/lang/StringBuilder" && name == "append" && args.len() == 1 => {
                    rev_parts.push((args[0], arg_types.first().cloned()));
                    chain_vals.push(cur);
                    cur = *prev;
                }
                ValueOp::NewObject {
                    class_name, args, ..
                } if class_name == "java/lang/StringBuilder" && args.len() <= 1 => {
                    if let Some(&init_arg) = args.first() {
                        // `new StringBuilder(int capacity)` is NOT a string part!
                        if ir.val(init_arg).ty.is_string() {
                            rev_parts.push((init_arg, Some(JType::java_lang_string())));
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    chain_vals.push(cur);
                    break;
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }

        if valid && !rev_parts.is_empty() {
            rev_parts.reverse();
            let pc = ir.values[vi].pc;
            let parts: Vec<ValueId> = rev_parts
                .into_iter()
                .map(|(v, expected)| coerce_concat_part(ir, v, expected.as_ref(), pc))
                .collect();
            ir.values[vi].op = ValueOp::StringConcat { parts };
            ir.values[vi].ty = JType::java_lang_string();
            for cv in chain_vals {
                elide_evals.insert(cv);
            }
        }
    }

    if !elide_evals.is_empty() {
        for s in &mut ir.stmts {
            if let Stmt::Eval(v) = s.stmt {
                if elide_evals.contains(&v) {
                    s.stmt = Stmt::Nop;
                }
            }
        }
    }
}

/// Convert `new T[N]` immediately followed by `arr[0] = e0; ... arr[N-1] = e_{N-1};` into `NewArrayInit`.
fn sugar_array_initializers(ir: &mut MethodIr) {
    for bi in 0..ir.blocks.len() {
        let stmts = ir.blocks[bi].stmts.clone();
        let mut idx = 0usize;
        while idx < stmts.len() {
            let sid = stmts[idx];
            let arr_info = match ir.stmt(sid).stmt {
                Stmt::Eval(arr_val) => match &ir.val(arr_val).op {
                    ValueOp::NewArray { elem_type, counts } if counts.len() == 1 => {
                        match ir.val(counts[0]).op {
                            ValueOp::Const(Literal::Int(n)) if (1..=64).contains(&n) => {
                                Some((arr_val, elem_type.clone(), n as usize))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                },
                _ => None,
            };

            let Some((arr_val, elem_type, count)) = arr_info else {
                idx += 1;
                continue;
            };

            // Scan forward collecting `count` consecutive ArrayStores for indices 0..count,
            // skipping Nops and single-use Eval statements feeding directly into the next store.
            let mut scan = idx + 1;
            let mut elements: Vec<ValueId> = Vec::with_capacity(count);
            let mut store_sids: Vec<StmtId> = Vec::with_capacity(count);
            let mut pending_evals: Vec<ValueId> = Vec::new();
            let mut matched = true;

            for expected_i in 0..count {
                let mut found = false;
                while scan < stmts.len() {
                    let cur_sid = stmts[scan];
                    match &ir.stmt(cur_sid).stmt {
                        Stmt::Nop => {
                            scan += 1;
                        }
                        Stmt::Eval(ev) => {
                            // Allow pure/value evals that don't mention `arr_val`
                            if expr_mentions_value(ir, *ev, arr_val) {
                                matched = false;
                                break;
                            }
                            pending_evals.push(*ev);
                            scan += 1;
                        }
                        Stmt::ArrayStore {
                            array,
                            index,
                            value,
                            ..
                        } if *array == arr_val => {
                            let is_expected_idx = matches!(
                                ir.val(*index).op,
                                ValueOp::Const(Literal::Int(k)) if k == expected_i as i32
                            );
                            if !is_expected_idx || expr_mentions_value(ir, *value, arr_val) {
                                matched = false;
                                break;
                            }
                            // Only accept if every pending_eval since previous store was consumed by `value`.
                            let all_consumed = pending_evals
                                .iter()
                                .all(|&pe| expr_mentions_value(ir, *value, pe));
                            if !all_consumed {
                                matched = false;
                                break;
                            }
                            pending_evals.clear();
                            elements.push(*value);
                            store_sids.push(cur_sid);
                            scan += 1;
                            found = true;
                            break;
                        }
                        _ => {
                            matched = false;
                            break;
                        }
                    }
                }
                if !matched || !found {
                    matched = false;
                    break;
                }
            }

            if matched && elements.len() == count {
                // Move the Eval of `arr_val` to the position of the last ArrayStore so any
                // Eval statements for element expressions stay BEFORE `arr_val` in evaluation order!
                ir.val_mut(arr_val).op = ValueOp::NewArrayInit {
                    elem_type,
                    elements,
                };
                ir.stmt_mut(sid).stmt = Stmt::Nop;
                for &st_sid in &store_sids[..store_sids.len() - 1] {
                    ir.stmt_mut(st_sid).stmt = Stmt::Nop;
                }
                let last_sid = *store_sids.last().unwrap();
                ir.stmt_mut(last_sid).stmt = Stmt::Eval(arr_val);
                idx = scan;
            } else {
                idx += 1;
            }
        }
    }
}

fn expr_mentions_value(ir: &MethodIr, root: ValueId, target: ValueId) -> bool {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(v) = stack.pop() {
        if v == target {
            return true;
        }
        if !seen.insert(v) {
            continue;
        }
        if matches!(ir.val(v).op, ValueOp::Phi { .. }) {
            continue;
        }
        for child in MethodIr::value_operands(&ir.val(v).op) {
            stack.push(child);
        }
    }
    false
}

/// Check if a block has no statements with side effects other than Evals feeding `cond`.
fn is_pure_cond_block(ir: &MethodIr, bb: BlockId, cond: ValueId) -> bool {
    let blk = ir.block(bb);
    if !blk.phis.is_empty() {
        return false;
    }
    for &sid in &blk.stmts {
        match ir.stmt(sid).stmt {
            Stmt::Nop => {}
            Stmt::Eval(v) => {
                if !expr_mentions_value(ir, cond, v) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Check whether any Phi in `target` references `from_bb`.
fn block_has_phi_from(ir: &MethodIr, target: BlockId, from_bb: BlockId) -> bool {
    for &phi in &ir.block(target).phis {
        if let ValueOp::Phi { inputs, .. } = &ir.val(phi).op {
            if inputs.iter().any(|&(p, _)| p == from_bb) {
                return true;
            }
        }
    }
    false
}

/// Fold short-circuit `&&` and `||` basic block chains into compound boolean conditions.
fn fold_short_circuit_conditions(ir: &mut MethodIr) -> bool {
    let mut changed = false;

    for bi in 0..ir.blocks.len() {
        let b0 = BlockId(bi as u32);
        let Terminator::CondBranch {
            cond: c0,
            true_bb: t0,
            false_bb: f0,
        } = ir.block(b0).terminator
        else {
            continue;
        };
        if t0 == b0 || f0 == b0 || t0 == f0 {
            continue;
        }

        // Pattern 1: `t0` is a single-pred pure condition block sharing `f0` -> `c0 && ...`
        if ir.block(t0).preds == [b0]
            && ir.block(t0).ex_succs == ir.block(b0).ex_succs
            && !ir.block(t0).is_handler_entry
        {
            if let Terminator::CondBranch {
                cond: c1,
                true_bb: t1,
                false_bb: f1,
            } = ir.block(t0).terminator
            {
                if t1 != t0
                    && f1 != t0
                    && is_pure_cond_block(ir, t0, c1)
                    && !block_has_phi_from(ir, t1, t0)
                    && !block_has_phi_from(ir, f1, t0)
                {
                    if f1 == f0 {
                        let b0_pc = Some(
                            ir.block(b0)
                                .end_pc
                                .saturating_sub(1)
                                .max(ir.block(b0).start_pc),
                        );
                        let combined = ir.alloc_value(
                            JType::Boolean,
                            ValueOp::Binary {
                                op: BinOp::LogAnd,
                                lhs: c0,
                                rhs: c1,
                            },
                            b0_pc,
                        );
                        reattribute_folded_values(ir, t0, b0);
                        for &sid in &ir.block(t0).stmts.clone() {
                            ir.stmt_mut(sid).stmt = Stmt::Nop;
                        }
                        ir.block_mut(b0).terminator = Terminator::CondBranch {
                            cond: combined,
                            true_bb: t1,
                            false_bb: f0,
                        };
                        ir.block_mut(t0).terminator = Terminator::Unreachable;
                        rebuild_cfg_edges(&mut ir.blocks);
                        changed = true;
                        continue;
                    } else if t1 == f0 {
                        let b0_pc = Some(
                            ir.block(b0)
                                .end_pc
                                .saturating_sub(1)
                                .max(ir.block(b0).start_pc),
                        );
                        let neg_c1 = negate_condition(ir, c1);
                        let combined = ir.alloc_value(
                            JType::Boolean,
                            ValueOp::Binary {
                                op: BinOp::LogAnd,
                                lhs: c0,
                                rhs: neg_c1,
                            },
                            b0_pc,
                        );
                        reattribute_folded_values(ir, t0, b0);
                        for &sid in &ir.block(t0).stmts.clone() {
                            ir.stmt_mut(sid).stmt = Stmt::Nop;
                        }
                        ir.block_mut(b0).terminator = Terminator::CondBranch {
                            cond: combined,
                            true_bb: f1,
                            false_bb: f0,
                        };
                        ir.block_mut(t0).terminator = Terminator::Unreachable;
                        rebuild_cfg_edges(&mut ir.blocks);
                        changed = true;
                        continue;
                    }
                }
            }
        }

        // Pattern 2: `f0` is a single-pred pure condition block sharing `t0` -> `c0 || ...`
        if ir.block(f0).preds == [b0]
            && ir.block(f0).ex_succs == ir.block(b0).ex_succs
            && !ir.block(f0).is_handler_entry
        {
            if let Terminator::CondBranch {
                cond: c1,
                true_bb: t1,
                false_bb: f1,
            } = ir.block(f0).terminator
            {
                if t1 != f0
                    && f1 != f0
                    && is_pure_cond_block(ir, f0, c1)
                    && !block_has_phi_from(ir, t1, f0)
                    && !block_has_phi_from(ir, f1, f0)
                {
                    if t1 == t0 {
                        let b0_pc = Some(
                            ir.block(b0)
                                .end_pc
                                .saturating_sub(1)
                                .max(ir.block(b0).start_pc),
                        );
                        let combined = ir.alloc_value(
                            JType::Boolean,
                            ValueOp::Binary {
                                op: BinOp::LogOr,
                                lhs: c0,
                                rhs: c1,
                            },
                            b0_pc,
                        );
                        reattribute_folded_values(ir, f0, b0);
                        for &sid in &ir.block(f0).stmts.clone() {
                            ir.stmt_mut(sid).stmt = Stmt::Nop;
                        }
                        ir.block_mut(b0).terminator = Terminator::CondBranch {
                            cond: combined,
                            true_bb: t0,
                            false_bb: f1,
                        };
                        ir.block_mut(f0).terminator = Terminator::Unreachable;
                        rebuild_cfg_edges(&mut ir.blocks);
                        changed = true;
                        continue;
                    } else if f1 == t0 {
                        let b0_pc = Some(
                            ir.block(b0)
                                .end_pc
                                .saturating_sub(1)
                                .max(ir.block(b0).start_pc),
                        );
                        let neg_c1 = negate_condition(ir, c1);
                        let combined = ir.alloc_value(
                            JType::Boolean,
                            ValueOp::Binary {
                                op: BinOp::LogOr,
                                lhs: c0,
                                rhs: neg_c1,
                            },
                            b0_pc,
                        );
                        reattribute_folded_values(ir, f0, b0);
                        for &sid in &ir.block(f0).stmts.clone() {
                            ir.stmt_mut(sid).stmt = Stmt::Nop;
                        }
                        ir.block_mut(b0).terminator = Terminator::CondBranch {
                            cond: combined,
                            true_bb: t0,
                            false_bb: t1,
                        };
                        ir.block_mut(f0).terminator = Terminator::Unreachable;
                        rebuild_cfg_edges(&mut ir.blocks);
                        changed = true;
                        continue;
                    }
                }
            }
        }
    }

    changed
}

/// Fold simple value-producing diamond CFGs into `cond` / `!cond` / `cond ? a : b`.
fn fold_boolean_and_ternary_diamonds(ir: &mut MethodIr) -> bool {
    let mut changed = false;

    for bi in 0..ir.blocks.len() {
        let b0 = BlockId(bi as u32);
        let Terminator::CondBranch {
            cond,
            true_bb,
            false_bb,
        } = ir.block(b0).terminator
        else {
            continue;
        };
        if true_bb == false_bb || true_bb == b0 || false_bb == b0 {
            continue;
        }
        if ir.block(true_bb).preds != [b0] || ir.block(false_bb).preds != [b0] {
            continue;
        }
        if !ir.block(true_bb).phis.is_empty() || !ir.block(false_bb).phis.is_empty() {
            continue;
        }
        if ir.block(true_bb).ex_succs != ir.block(b0).ex_succs
            || ir.block(false_bb).ex_succs != ir.block(b0).ex_succs
        {
            continue;
        }

        let (Terminator::Goto(mt), Terminator::Goto(mf)) = (
            &ir.block(true_bb).terminator,
            &ir.block(false_bb).terminator,
        ) else {
            continue;
        };
        if mt != mf {
            continue;
        }
        let merge = *mt;
        if merge == b0 || ir.block(merge).phis.len() != 1 || ir.block(merge).preds.len() != 2 {
            continue;
        }

        let phi_id = ir.block(merge).phis[0];
        let ValueOp::Phi { ref inputs, .. } = ir.val(phi_id).op else {
            continue;
        };
        let Some(&(_, vt)) = inputs.iter().find(|&&(p, _)| p == true_bb) else {
            continue;
        };
        let Some(&(_, vf)) = inputs.iter().find(|&&(p, _)| p == false_bb) else {
            continue;
        };

        // Never fold if `cond`, `vt`, or `vf` transitively references `phi_id` (would create a self-cycle!).
        if ir.value_reaches(cond, phi_id)
            || ir.value_reaches(vt, phi_id)
            || ir.value_reaches(vf, phi_id)
        {
            continue;
        }

        // Ensure both branches only contain Nops or Evals feeding strictly into vt / vf.
        if !is_pure_cond_block(ir, true_bb, vt) || !is_pure_cond_block(ir, false_bb, vf) {
            continue;
        }

        // Check boolean materialization: `if (cond) true else false` -> `cond`
        let is_bool_val = |v: ValueId| -> Option<bool> {
            match ir.val(v).op {
                ValueOp::Const(Literal::Bool(b)) => Some(b),
                ValueOp::Const(Literal::Int(1)) if ir.val(phi_id).ty == JType::Boolean => Some(true),
                ValueOp::Const(Literal::Int(0)) if ir.val(phi_id).ty == JType::Boolean => Some(false),
                _ => None,
            }
        };

        let replacement = match (is_bool_val(vt), is_bool_val(vf)) {
            (Some(true), Some(false)) => cond,
            (Some(false), Some(true)) => negate_condition(ir, cond),
            _ => {
                // Only fold general ternary if both branches have compatible types (avoid javac ternary numeric/ref pitfalls)
                let ty = ir.val(phi_id).ty.clone();
                let t_ty = ir.val(vt).ty.clone();
                let f_ty = ir.val(vf).ty.clone();
                if t_ty != f_ty && !matches!((&t_ty, &f_ty), (JType::Null, _) | (_, JType::Null)) {
                    continue;
                }
                let b0_pc = Some(
                    ir.block(b0)
                        .end_pc
                        .saturating_sub(1)
                        .max(ir.block(b0).start_pc),
                );
                ir.alloc_value(
                    ty,
                    ValueOp::Ternary {
                        cond,
                        then_val: vt,
                        else_val: vf,
                    },
                    b0_pc,
                )
            }
        };

        // Clear branch blocks and merge directly from b0 -> merge!
        reattribute_folded_values(ir, true_bb, b0);
        reattribute_folded_values(ir, false_bb, b0);
        for &sid in &ir.block(true_bb).stmts.clone() {
            ir.stmt_mut(sid).stmt = Stmt::Nop;
        }
        for &sid in &ir.block(false_bb).stmts.clone() {
            ir.stmt_mut(sid).stmt = Stmt::Nop;
        }
        ir.block_mut(true_bb).terminator = Terminator::Unreachable;
        ir.block_mut(false_bb).terminator = Terminator::Unreachable;
        ir.block_mut(b0).terminator = Terminator::Goto(merge);
        ir.block_mut(merge).phis.clear();
        ir.substitute_value(phi_id, replacement);
        rebuild_cfg_edges(&mut ir.blocks);
        changed = true;
    }

    changed
}

/// Re-attribute values whose `pc` fell inside a folded block `folded_bb` to the end of `target_bb`
/// so De-SSA never attempts to materialize them inside the now-unreachable `folded_bb` or before
/// `target_bb`'s own statements.
fn reattribute_folded_values(ir: &mut MethodIr, folded_bb: BlockId, target_bb: BlockId) {
    let s = ir.block(folded_bb).start_pc;
    let e = ir.block(folded_bb).end_pc;
    let new_pc = ir.block(target_bb).end_pc.saturating_sub(1).max(ir.block(target_bb).start_pc);
    for v in &mut ir.values {
        if let Some(pc) = v.pc {
            if pc >= s && pc < e {
                v.pc = Some(new_pc);
            }
        }
    }
}

fn find_debug_name(ir: &MethodIr, slot: Option<u16>, pc: Option<u32>) -> Option<String> {
    let slot = slot?;
    let pc = pc?;
    ir.debug_locals
        .iter()
        .find(|(s, e, sl, _, _)| *sl == slot && pc >= *s && pc < *e)
        .or_else(|| {
            ir.debug_locals
                .iter()
                .find(|(s, _, sl, _, _)| *sl == slot && *s >= pc && *s <= pc + 4)
        })
        .map(|(_, _, _, name, _)| name.clone())
}

/// De-SSA: materialize Phi/CaughtException/multi-use/cross-block/barrier values into `VarId`s,
/// sequentialize parallel edge copies, and perform order-preserving expression inlining.
fn dessa_and_inline(ir: &mut MethodIr) {
    let mut next_local_idx = 0u32;
    let mut next_catch_idx = 0u32;

    // 1. Bind every CaughtException value to a dedicated CatchException VarId.
    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        if matches!(ir.values[vi].op, ValueOp::CaughtException { .. })
            && ir.values[vi].bound_var.is_none()
        {
            let dbg = find_debug_name(ir, ir.values[vi].slot_hint, ir.values[vi].pc);
            let has_dbg = dbg.is_some();
            let name = dbg.unwrap_or_else(|| {
                let n = format!("e{next_catch_idx}");
                next_catch_idx += 1;
                n
            });
            let ty = ir.values[vi].ty.clone();
            let slot_hint = ir.values[vi].slot_hint;
            let var = ir.alloc_var(name, ty, VarKind::CatchException, slot_hint, has_dbg);
            ir.val_mut(vid).bound_var = Some(var);
        }
    }

    // 2. Bind every live Phi to a VarId and collect parallel edge copies.
    //    First, unify exception-handler Phis that cover overlapping try blocks for the SAME local slot
    //    so all catch clauses of a try (and nested tries) share ONE Java variable!
    let mut edge_copies_raw: BTreeMap<(BlockId, BlockId), Vec<(VarId, ValueId)>> = BTreeMap::new();
    let mut entry_prepends: Vec<(BlockId, StmtId)> = Vec::new();

    // Collect handler Phis: `(phi_id, handler_block, slot, ex_preds_set)`
    let mut handler_phis: Vec<(ValueId, BlockId, u16, HashSet<BlockId>)> = Vec::new();
    for bi in 0..ir.blocks.len() {
        let bid = BlockId(bi as u32);
        if ir.blocks[bi].ex_preds.is_empty() {
            continue;
        }
        let ex_set: HashSet<BlockId> = ir.blocks[bi].ex_preds.iter().copied().collect();
        for &phi_id in &ir.blocks[bi].phis {
            if let ValueOp::Phi {
                slot_hint: Some(slot),
                ..
            } = ir.val(phi_id).op
            {
                handler_phis.push((phi_id, bid, slot, ex_set.clone()));
            }
        }
    }

    // Union-Find over handler_phis sharing the same `slot` and overlapping `ex_preds`
    let hp_len = handler_phis.len();
    let mut parent: Vec<usize> = (0..hp_len).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    for i in 0..hp_len {
        for j in (i + 1)..hp_len {
            if handler_phis[i].2 == handler_phis[j].2
                && !handler_phis[i].3.is_disjoint(&handler_phis[j].3)
            {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }
    let mut group_vars: HashMap<usize, VarId> = HashMap::new();
    let mut phi_to_shared_var: HashMap<ValueId, VarId> = HashMap::new();
    for i in 0..hp_len {
        let root = find(&mut parent, i);
        let (phi_id, _, slot, _) = &handler_phis[i];
        let var = *group_vars.entry(root).or_insert_with(|| {
            let dbg = find_debug_name(ir, Some(*slot), ir.val(*phi_id).pc);
            let has_dbg = dbg.is_some();
            let name = dbg.unwrap_or_else(|| {
                let n = format!("v{next_local_idx}");
                next_local_idx += 1;
                n
            });
            let ty = ir.val(*phi_id).ty.clone();
            ir.alloc_var(name, ty, VarKind::Local, Some(*slot), has_dbg)
        });
        phi_to_shared_var.insert(*phi_id, var);
    }

    // Also coalesce direct single-use normal Phi chains (`b_c -> b_p` where `p_c`'s ONLY use
    // in the entire IR is as direct edge input `(b_c, p_c)` of `p_p` for the same local slot
    // and identical type, and `b_p` does not dominate `b_c` or its predecessors).
    // This eliminates `foo_1, foo_2, ..., foo_5` variable explosions across nested `if-else` merges
    // while remaining 100% interference-free (zero live-range overlap on distinct edges).
    {
        let idom = compute_dominators(&ir.blocks, ir.entry, false);
        let idom_ex = compute_dominators(&ir.blocks, ir.entry, true);
        let mut phi_block: HashMap<ValueId, BlockId> = HashMap::new();
        for (bi, bb) in ir.blocks.iter().enumerate() {
            if bb.ex_preds.is_empty() {
                for &pid in &bb.phis {
                    if !phi_to_shared_var.contains_key(&pid) {
                        phi_block.insert(pid, BlockId(bi as u32));
                    }
                }
            }
        }
        let mut non_phi_uses: HashMap<ValueId, usize> = HashMap::new();
        let mut phi_uses: HashMap<ValueId, Vec<(ValueId, BlockId)>> = HashMap::new();
        for (bi, bb) in ir.blocks.iter().enumerate() {
            let ex_set: HashSet<BlockId> = bb.ex_preds.iter().copied().collect();
            for &pid in &bb.phis {
                if let ValueOp::Phi { inputs, .. } = &ir.val(pid).op {
                    for &(pred, inp) in inputs {
                        if inp == pid {
                            continue;
                        }
                        if bb.preds.contains(&pred) {
                            phi_uses.entry(inp).or_default().push((pid, pred));
                        } else if ex_set.contains(&pred) {
                            let is_try_entry = pred == ir.entry
                                || ir.block(pred).preds.iter().any(|p| !ex_set.contains(p));
                            if is_try_entry {
                                *non_phi_uses.entry(inp).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            let _ = bi;
        }
        for v in &ir.values {
            if !matches!(v.op, ValueOp::Phi { .. }) {
                for op in MethodIr::value_operands(&v.op) {
                    *non_phi_uses.entry(op).or_insert(0) += 1;
                }
            }
        }
        for bb in &ir.blocks {
            for &sid in &bb.stmts {
                match &ir.stmt(sid).stmt {
                    Stmt::Eval(v)
                    | Stmt::StoreSlot { value: v, .. }
                    | Stmt::AssignVar { value: v, .. }
                    | Stmt::CompoundAssign { rhs: v, .. }
                    | Stmt::PutStatic { value: v, .. }
                    | Stmt::MonitorEnter(v)
                    | Stmt::MonitorExit(v) => {
                        *non_phi_uses.entry(*v).or_insert(0) += 1;
                    }
                    Stmt::PutField { object, value, .. } => {
                        *non_phi_uses.entry(*object).or_insert(0) += 1;
                        *non_phi_uses.entry(*value).or_insert(0) += 1;
                    }
                    Stmt::ArrayStore {
                        array,
                        index,
                        value,
                        ..
                    } => {
                        *non_phi_uses.entry(*array).or_insert(0) += 1;
                        *non_phi_uses.entry(*index).or_insert(0) += 1;
                        *non_phi_uses.entry(*value).or_insert(0) += 1;
                    }
                    Stmt::SuperOrThisInit { args, .. } => {
                        for &a in args {
                            *non_phi_uses.entry(a).or_insert(0) += 1;
                        }
                    }
                    Stmt::IncDec { .. } | Stmt::Nop => {}
                }
            }
        }
        for bb in &ir.blocks {
            match &bb.terminator {
                Terminator::CondBranch { cond, .. } => {
                    *non_phi_uses.entry(*cond).or_insert(0) += 1;
                }
                Terminator::Switch { selector, .. } => {
                    *non_phi_uses.entry(*selector).or_insert(0) += 1;
                }
                Terminator::Return(Some(v)) | Terminator::Throw(v) => {
                    *non_phi_uses.entry(*v).or_insert(0) += 1;
                }
                _ => {}
            }
        }

        // Map `p_child -> p_parent` for every safe direct-edge coalescing link.
        let mut chain_parent: HashMap<ValueId, ValueId> = HashMap::new();
        for (&p_c, &b_c) in &phi_block {
            if non_phi_uses.get(&p_c).copied().unwrap_or(0) > 0 {
                continue;
            }
            let Some(uses) = phi_uses.get(&p_c) else {
                continue;
            };
            if uses.is_empty() {
                continue;
            }
            let p_p = uses[0].0;
            if !uses.iter().all(|&(cons, pred)| cons == p_p && pred == b_c) {
                continue;
            }
            let Some(&b_p) = phi_block.get(&p_p) else {
                continue;
            };
            if b_p == b_c {
                continue;
            }
            let (slot_c, slot_p) = match (&ir.val(p_c).op, &ir.val(p_p).op) {
                (
                    ValueOp::Phi { slot_hint: Some(sc), .. },
                    ValueOp::Phi { slot_hint: Some(sp), .. },
                ) if sc == sp => (*sc, *sp),
                _ => continue,
            };
            let _ = (slot_c, slot_p);
            if ir.val(p_c).ty != ir.val(p_p).ty {
                continue;
            }
            let dom_table = if idom.get(b_p.index()).copied().flatten().is_some() {
                idom.as_slice()
            } else {
                idom_ex.as_slice()
            };
            if dominates(dom_table, b_p, b_c)
                || ir.block(b_c).preds.iter().any(|&pr| dominates(dom_table, b_p, pr))
            {
                continue;
            }
            chain_parent.insert(p_c, p_p);
        }

        // Resolve chain roots safely (cycle-guarded) and bind each coalesced group to one VarId.
        let mut root_vars: HashMap<ValueId, VarId> = HashMap::new();
        let mut child_ids: Vec<ValueId> = chain_parent.keys().copied().collect();
        child_ids.sort_by_key(|v| v.0);
        for p_c in child_ids {
            let mut cur = p_c;
            let mut hops = 0usize;
            let mut chain = vec![p_c];
            while let Some(&next) = chain_parent.get(&cur) {
                if chain.contains(&next) || hops > 64 {
                    chain.clear();
                    break;
                }
                chain.push(next);
                cur = next;
                hops += 1;
            }
            if chain.len() < 2 {
                continue;
            }
            let root_phi = cur;
            let b_top = phi_block[&root_phi];
            let dom_table = if idom.get(b_top.index()).copied().flatten().is_some() {
                idom.as_slice()
            } else {
                idom_ex.as_slice()
            };
            // Ensure root block does not dominate any member in the coalesced chain.
            if chain[..chain.len() - 1].iter().any(|p| {
                let bm = phi_block[p];
                dominates(dom_table, b_top, bm)
                    || ir.block(bm).preds.iter().any(|&pr| dominates(dom_table, b_top, pr))
            }) {
                continue;
            }
            let var = *root_vars.entry(root_phi).or_insert_with(|| {
                let slot_hint = match ir.val(root_phi).op {
                    ValueOp::Phi { slot_hint, .. } => slot_hint,
                    _ => None,
                };
                let dbg = find_debug_name(ir, slot_hint, ir.val(root_phi).pc);
                let has_dbg = dbg.is_some();
                let name = dbg.unwrap_or_else(|| {
                    let n = format!("v{next_local_idx}");
                    next_local_idx += 1;
                    n
                });
                let ty = ir.val(root_phi).ty.clone();
                ir.alloc_var(name, ty, VarKind::Local, slot_hint, has_dbg)
            });
            for pid in chain {
                phi_to_shared_var.insert(pid, var);
            }
        }
    }

    for bi in 0..ir.blocks.len() {
        let bid = BlockId(bi as u32);
        let phis = ir.blocks[bi].phis.clone();
        let preds = ir.blocks[bi].preds.clone();
        let ex_preds = ir.blocks[bi].ex_preds.clone();

        for phi_id in phis {
            let (inputs, slot_hint) = match &ir.val(phi_id).op {
                ValueOp::Phi {
                    inputs, slot_hint, ..
                } => (inputs.clone(), *slot_hint),
                _ => continue,
            };
            let var = if let Some(&shared) = phi_to_shared_var.get(&phi_id) {
                shared
            } else {
                let dbg = find_debug_name(ir, slot_hint, ir.val(phi_id).pc);
                let has_dbg = dbg.is_some();
                let name = dbg.unwrap_or_else(|| {
                    let n = format!("v{next_local_idx}");
                    next_local_idx += 1;
                    n
                });
                let ty = ir.val(phi_id).ty.clone();
                ir.alloc_var(name, ty, VarKind::Local, slot_hint, has_dbg)
            };
            ir.val_mut(phi_id).bound_var = Some(var);

            // Exception handler Phi: rewrite StoreSlots inside protected try blocks in-place
            // and copy the entry-of-try value on edges entering the try region from outside!
            if !ex_preds.is_empty() {
                if let Some(slot) = slot_hint {
                    let try_set: HashSet<BlockId> = ex_preds.iter().copied().collect();
                    for &tb in &ex_preds {
                        let mut stored_in_tb: Vec<ValueId> = Vec::new();
                        let tb_stmts = ir.block(tb).stmts.clone();
                        for sid in tb_stmts {
                            match ir.stmt(sid).stmt {
                                Stmt::StoreSlot { slot: s, value } if s == slot => {
                                    stored_in_tb.push(value);
                                    ir.stmt_mut(sid).stmt = Stmt::AssignVar { var, value };
                                }
                                Stmt::AssignVar { var: v, value } if v == var => {
                                    stored_in_tb.push(value);
                                }
                                _ => {}
                            }
                        }

                        let tb_inputs: Vec<ValueId> = inputs
                            .iter()
                            .filter(|&&(p, _)| p == tb)
                            .map(|&(_, v)| v)
                            .collect();
                        if let Some(&first_v) = tb_inputs.first() {
                            let is_entry_val = stored_in_tb.is_empty()
                                || tb_inputs.len() > stored_in_tb.len()
                                || !stored_in_tb.contains(&first_v);
                            if is_entry_val
                                && first_v != phi_id
                                && ir.val(first_v).bound_var != Some(var)
                            {
                                let tb_preds = ir.block(tb).preds.clone();
                                if tb == ir.entry {
                                    let sid = ir.alloc_stmt(
                                        Stmt::AssignVar {
                                            var,
                                            value: first_v,
                                        },
                                        Some(ir.block(tb).start_pc),
                                    );
                                    entry_prepends.push((tb, sid));
                                } else {
                                    for p in tb_preds {
                                        if !try_set.contains(&p) {
                                            let list = edge_copies_raw.entry((p, tb)).or_default();
                                            if !list.iter().any(|&(dv, _)| dv == var) {
                                                list.push((var, first_v));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Normal predecessor edges -> queue parallel edge copies.
            for (pred, input_val) in inputs {
                if !preds.contains(&pred) {
                    continue;
                }
                if input_val == phi_id || ir.val(input_val).bound_var == Some(var) {
                    continue;
                }
                let list = edge_copies_raw.entry((pred, bid)).or_default();
                if !list.iter().any(|&(dv, _)| dv == var) {
                    list.push((var, input_val));
                }
            }
        }
    }

    // Prepend any try-at-entry initializations.
    for (tb, sid) in entry_prepends {
        ir.block_mut(tb).stmts.insert(0, sid);
    }

    // Clear any remaining StoreSlot whose slot had no live handler Phi.
    for s in &mut ir.stmts {
        if matches!(s.stmt, Stmt::StoreSlot { .. }) {
            s.stmt = Stmt::Nop;
        }
    }

    // 3. Compute reachable blocks so dead/folded blocks never steal def_block or use_counts!
    let reachable_vec = crate::cfg::compute_rpo(&ir.blocks, ir.entry, true);
    let reachable: HashSet<BlockId> = reachable_vec.into_iter().collect();

    // Determine defining block for every value across REACHABLE blocks only.
    let mut def_block: Vec<Option<BlockId>> = vec![None; ir.values.len()];
    for bb in &ir.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        for &phi in &bb.phis {
            def_block[phi.index()] = Some(bb.id);
        }
        for &sid in &bb.stmts {
            if let Stmt::Eval(v) = ir.stmt(sid).stmt {
                def_block[v.index()] = Some(bb.id);
            }
        }
    }
    for vi in 0..ir.values.len() {
        if def_block[vi].is_none() {
            if let Some(pc) = ir.values[vi].pc {
                for bb in &ir.blocks {
                    if reachable.contains(&bb.id) && pc >= bb.start_pc && pc < bb.end_pc {
                        def_block[vi] = Some(bb.id);
                        break;
                    }
                }
            }
        }
    }

    // Track values that live strictly inside a lazy operand (RHS of &&/||, or branch of ?:)
    // so they are NEVER hoisted eagerly before the short-circuit/ternary operator!
    let mut lazy_subexprs = vec![false; ir.values.len()];
    for vi in 0..ir.values.len() {
        match ir.values[vi].op {
            ValueOp::Binary {
                op: BinOp::LogAnd | BinOp::LogOr,
                rhs,
                ..
            } => mark_lazy_tree(ir, rhs, &mut lazy_subexprs),
            ValueOp::Ternary {
                then_val, else_val, ..
            } => {
                mark_lazy_tree(ir, then_val, &mut lazy_subexprs);
                mark_lazy_tree(ir, else_val, &mut lazy_subexprs);
            }
            _ => {}
        }
    }

    // Also mark single-use pure trees feeding `Stmt::SuperOrThisInit` in constructors as lazy so
    // `super(cond ? a : b)` never emits temp local declarations before `super(...)` (JLS §8.8.7)!
    if ir.is_constructor {
        for bb in &ir.blocks {
            if !reachable.contains(&bb.id) {
                continue;
            }
            for &sid in &bb.stmts {
                if let Stmt::SuperOrThisInit { args, .. } = &ir.stmt(sid).stmt {
                    for &a in args {
                        mark_lazy_tree(ir, a, &mut lazy_subexprs);
                    }
                }
            }
        }
    }

    // Count uses across blocks + raw edge copies, and detect cross-block usage!
    let mut use_counts = vec![0usize; ir.values.len()];
    let mut used_outside_def = vec![false; ir.values.len()];
    let mut visited_for_count = vec![false; ir.values.len()];

    let count_root = |root: ValueId,
                          use_block: BlockId,
                          ir: &MethodIr,
                          use_counts: &mut [usize],
                          used_outside_def: &mut [bool],
                          visited: &mut [bool]| {
        let mut stack = vec![root];
        while let Some(v) = stack.pop() {
            use_counts[v.index()] += 1;
            if let Some(db) = def_block[v.index()] {
                if db != use_block {
                    used_outside_def[v.index()] = true;
                }
            }
            if ir.val(v).bound_var.is_some() || matches!(ir.val(v).op, ValueOp::Phi { .. }) {
                continue;
            }
            if !visited[v.index()] {
                visited[v.index()] = true;
                for child in MethodIr::value_operands(&ir.val(v).op) {
                    stack.push(child);
                }
            }
        }
    };

    for bb in &ir.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        for &sid in &bb.stmts {
            match &ir.stmt(sid).stmt {
                Stmt::Eval(v) => {
                    // Traverse operands of pinned Eval without counting the Eval itself as a consumer of `v`
                    if !visited_for_count[v.index()] && ir.val(*v).bound_var.is_none() {
                        visited_for_count[v.index()] = true;
                        for child in MethodIr::value_operands(&ir.val(*v).op) {
                            count_root(
                                child,
                                bb.id,
                                ir,
                                &mut use_counts,
                                &mut used_outside_def,
                                &mut visited_for_count,
                            );
                        }
                    }
                }
                Stmt::AssignVar { value: v, .. }
                | Stmt::CompoundAssign { rhs: v, .. }
                | Stmt::PutStatic { value: v, .. }
                | Stmt::MonitorEnter(v)
                | Stmt::MonitorExit(v) => {
                    count_root(
                        *v,
                        bb.id,
                        ir,
                        &mut use_counts,
                        &mut used_outside_def,
                        &mut visited_for_count,
                    );
                }
                Stmt::PutField { object, value, .. } => {
                    count_root(*object, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
                    count_root(*value, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
                }
                Stmt::ArrayStore {
                    array,
                    index,
                    value,
                    ..
                } => {
                    count_root(*array, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
                    count_root(*index, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
                    count_root(*value, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
                }
                Stmt::SuperOrThisInit { args, .. } => {
                    for &a in args {
                        count_root(a, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
                    }
                }
                Stmt::StoreSlot { .. } | Stmt::IncDec { .. } | Stmt::Nop => {}
            }
        }
        match &bb.terminator {
            Terminator::CondBranch { cond, .. } => {
                count_root(*cond, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
            }
            Terminator::Switch { selector, .. } => {
                count_root(*selector, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
            }
            Terminator::Return(Some(v)) | Terminator::Throw(v) => {
                count_root(*v, bb.id, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
            }
            _ => {}
        }
    }
    for (&(pred, _), copies) in &edge_copies_raw {
        for &(_, src) in copies {
            count_root(src, pred, ir, &mut use_counts, &mut used_outside_def, &mut visited_for_count);
        }
    }

    // 4. Materialize any non-trivial value that is multi-used or used outside its defining block
    //    AND didn't have an explicit `Stmt::Eval` (pure cross-block/multi-use expression).
    let mut has_eval_stmt = vec![false; ir.values.len()];
    for bb in &ir.blocks {
        if !reachable.contains(&bb.id) {
            continue;
        }
        for &sid in &bb.stmts {
            if let Stmt::Eval(v) = ir.stmt(sid).stmt {
                has_eval_stmt[v.index()] = true;
            }
        }
    }

    // Pure expressions that need materialization (used > 1 time or across blocks)
    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        if ir.values[vi].bound_var.is_some() || has_eval_stmt[vi] || lazy_subexprs[vi] {
            continue;
        }
        if matches!(
            ir.values[vi].op,
            ValueOp::Const(_)
                | ValueOp::Param { .. }
                | ValueOp::Var(_)
                | ValueOp::CaughtException { .. }
                | ValueOp::Phi { .. }
                | ValueOp::New { .. }
        ) {
            continue;
        }
        if use_counts[vi] > 1 || used_outside_def[vi] {
            if let Some(db) = def_block[vi] {
                let dbg = find_debug_name(ir, ir.values[vi].slot_hint, ir.values[vi].pc);
                let has_dbg = dbg.is_some();
                let name = dbg.unwrap_or_else(|| {
                    let n = format!("v{next_local_idx}");
                    next_local_idx += 1;
                    n
                });
                let ty = ir.values[vi].ty.clone();
                let slot_hint = ir.values[vi].slot_hint;
                let pc = ir.values[vi].pc;
                let var = ir.alloc_var(name, ty, VarKind::Local, slot_hint, has_dbg);
                ir.val_mut(vid).bound_var = Some(var);
                let sid = ir.alloc_stmt(Stmt::AssignVar { var, value: vid }, pc);
                // Insert in topological + pc order inside `db.stmts`!
                insert_stmt_topologically(ir, db, sid, vid, pc);
            }
        }
    }

    // 5. Order-preserving stack-suffix inliner for `Stmt::Eval(v)` within each basic block!
    for bi in 0..ir.blocks.len() {
        let bid = BlockId(bi as u32);
        let stmts = ir.blocks[bi].stmts.clone();
        // Stack of pending single-use Eval statements `(stmt_id, value_id)` that haven't been flushed yet.
        let mut pending: Vec<(StmtId, ValueId)> = Vec::new();

        let flush_all = |ir: &mut MethodIr,
                         pending: &mut Vec<(StmtId, ValueId)>,
                         next_local_idx: &mut u32| {
            for (psid, pv) in pending.drain(..) {
                materialize_eval_stmt(ir, psid, pv, next_local_idx);
            }
        };

        let consume_for_roots = |ir: &mut MethodIr,
                                 roots: &[ValueId],
                                 pending: &mut Vec<(StmtId, ValueId)>,
                                 next_local_idx: &mut u32,
                                 flush_remaining: bool| {
            if pending.is_empty() {
                return;
            }
            let pending_set: HashSet<ValueId> = pending.iter().map(|&(_, v)| v).collect();
            let mut eval_order: Vec<ValueId> = Vec::new();
            for &r in roots {
                collect_pending_in_eval_order(ir, r, &pending_set, &mut eval_order);
            }
            let mut k = eval_order.len();
            while k > 0 && !pending.is_empty() && pending.last().unwrap().1 == eval_order[k - 1] {
                let (psid, _) = pending.pop().unwrap();
                ir.stmt_mut(psid).stmt = Stmt::Nop; // Safely inlined!
                k -= 1;
            }
            // If `k > 0`, some pending operand was referenced out-of-order: must flush all pending!
            if flush_remaining || k > 0 {
                for (psid, pv) in pending.drain(..) {
                    materialize_eval_stmt(ir, psid, pv, next_local_idx);
                }
            }
        };

        for sid in stmts {
            let stmt_clone = ir.stmt(sid).stmt.clone();
            match stmt_clone {
                Stmt::Nop | Stmt::IncDec { .. } => {}
                Stmt::Eval(v) => {
                    let will_push_pending = ir.val(v).ty != JType::Void
                        && use_counts[v.index()] == 1
                        && ir.val(v).bound_var.is_none()
                        && !used_outside_def[v.index()];

                    // First try to inline pending evals into `v`'s own operands!
                    // Only keep unconsumed pending items beneath `v` if `v` itself will be pushed to `pending`.
                    let direct_ops = MethodIr::value_operands(&ir.val(v).op);
                    consume_for_roots(
                        ir,
                        &direct_ops,
                        &mut pending,
                        &mut next_local_idx,
                        !will_push_pending,
                    );

                    if ir.val(v).ty == JType::Void || use_counts[v.index()] == 0 {
                        // Void call or discarded expression statement: keep as Stmt::Eval(v)
                    } else if will_push_pending {
                        pending.push((sid, v));
                    } else {
                        materialize_eval_stmt(ir, sid, v, &mut next_local_idx);
                    }
                }
                Stmt::AssignVar { value, .. }
                | Stmt::CompoundAssign { rhs: value, .. }
                | Stmt::PutStatic { value, .. }
                | Stmt::MonitorEnter(value)
                | Stmt::MonitorExit(value) => {
                    consume_for_roots(ir, &[value], &mut pending, &mut next_local_idx, true);
                }
                Stmt::PutField { object, value, .. } => {
                    consume_for_roots(ir, &[object, value], &mut pending, &mut next_local_idx, true);
                }
                Stmt::ArrayStore {
                    array,
                    index,
                    value,
                    ..
                } => {
                    consume_for_roots(ir, &[array, index, value], &mut pending, &mut next_local_idx, true);
                }
                Stmt::SuperOrThisInit { args, .. } => {
                    consume_for_roots(ir, &args, &mut pending, &mut next_local_idx, true);
                }
                Stmt::StoreSlot { .. } => {
                    flush_all(ir, &mut pending, &mut next_local_idx);
                }
            }
        }

        // At block end: CondBranch/Switch evaluate their condition/selector BEFORE any outgoing edge copies,
        // so single-use pending values feeding cond/selector can always be inlined safely (since values
        // also used by edge copies have `used_outside_def == true` and are never in `pending`).
        let has_copies = ir
            .block(bid)
            .succs
            .iter()
            .any(|s| edge_copies_raw.contains_key(&(bid, *s)));
        match ir.block(bid).terminator.clone() {
            Terminator::CondBranch { cond, .. } => {
                consume_for_roots(ir, &[cond], &mut pending, &mut next_local_idx, true);
            }
            Terminator::Switch { selector, .. } => {
                consume_for_roots(ir, &[selector], &mut pending, &mut next_local_idx, true);
            }
            Terminator::Return(Some(v)) | Terminator::Throw(v) if !has_copies => {
                consume_for_roots(ir, &[v], &mut pending, &mut next_local_idx, true);
            }
            _ => {
                flush_all(ir, &mut pending, &mut next_local_idx);
            }
        }
    }

    // 6. Sequentialize parallel edge copies on every edge `(pred, succ)` (cycle-safe!).
    let mut temp_idx = 0u32;
    for ((pred, succ), copies) in edge_copies_raw {
        let seq_stmts = sequentialize_parallel_copies(ir, copies, &mut temp_idx);
        if !seq_stmts.is_empty() {
            ir.block_mut(pred).edge_copies.push((succ, seq_stmts));
        }
    }
}

fn mark_lazy_tree(ir: &MethodIr, root: ValueId, marks: &mut [bool]) {
    let mut stack = vec![root];
    while let Some(v) = stack.pop() {
        if marks[v.index()] || ir.val(v).bound_var.is_some() {
            continue;
        }
        marks[v.index()] = true;
        if matches!(ir.val(v).op, ValueOp::Phi { .. }) {
            continue;
        }
        for c in MethodIr::value_operands(&ir.val(v).op) {
            stack.push(c);
        }
    }
}

fn stmt_references_value(ir: &MethodIr, sid: StmtId, target: ValueId) -> bool {
    match &ir.stmt(sid).stmt {
        Stmt::Eval(v)
        | Stmt::StoreSlot { value: v, .. }
        | Stmt::CompoundAssign { rhs: v, .. }
        | Stmt::PutStatic { value: v, .. }
        | Stmt::MonitorEnter(v)
        | Stmt::MonitorExit(v) => expr_mentions_value(ir, *v, target),
        Stmt::AssignVar { var, value } => {
            if ir.val(*value).bound_var == Some(*var) {
                MethodIr::value_operands(&ir.val(*value).op)
                    .into_iter()
                    .any(|c| expr_mentions_value(ir, c, target))
            } else {
                expr_mentions_value(ir, *value, target)
            }
        }
        Stmt::PutField { object, value, .. } => {
            expr_mentions_value(ir, *object, target) || expr_mentions_value(ir, *value, target)
        }
        Stmt::ArrayStore {
            array,
            index,
            value,
            ..
        } => {
            expr_mentions_value(ir, *array, target)
                || expr_mentions_value(ir, *index, target)
                || expr_mentions_value(ir, *value, target)
        }
        Stmt::SuperOrThisInit { args, .. } => {
            args.iter().any(|&a| expr_mentions_value(ir, a, target))
        }
        Stmt::IncDec { .. } | Stmt::Nop => false,
    }
}

fn insert_stmt_topologically(
    ir: &mut MethodIr,
    bb: BlockId,
    sid: StmtId,
    vid: ValueId,
    pc: Option<u32>,
) {
    // 1. Must be placed BEFORE the first statement in `bb` that references `vid` (if any),
    //    AND before the first statement with strictly greater `pc`!
    //    Within the same `pc`, statements NOT referencing `vid` stay BEFORE `sid` (preserving
    //    creation/topological order when multiple values share the same `pc`).
    let stmts = ir.block(bb).stmts.clone();
    let mut pos = stmts.len();
    for (idx, &existing) in stmts.iter().enumerate() {
        if stmt_references_value(ir, existing, vid) {
            pos = idx;
            break;
        }
        if let (Some(tpc), Some(epc)) = (pc, ir.stmt(existing).pc) {
            if epc > tpc {
                pos = idx;
                break;
            }
        }
    }
    ir.block_mut(bb).stmts.insert(pos, sid);
}

fn materialize_eval_stmt(ir: &mut MethodIr, sid: StmtId, v: ValueId, next_local_idx: &mut u32) {
    let var = if let Some(existing) = ir.val(v).bound_var {
        existing
    } else {
        let dbg = find_debug_name(ir, ir.val(v).slot_hint, ir.val(v).pc);
        let has_dbg = dbg.is_some();
        let name = dbg.unwrap_or_else(|| {
            let n = format!("v{}", *next_local_idx);
            *next_local_idx += 1;
            n
        });
        let ty = ir.val(v).ty.clone();
        let slot_hint = ir.val(v).slot_hint;
        let var = ir.alloc_var(name, ty, VarKind::Local, slot_hint, has_dbg);
        ir.val_mut(v).bound_var = Some(var);
        var
    };
    ir.stmt_mut(sid).stmt = Stmt::AssignVar { var, value: v };
}

fn collect_pending_in_eval_order(
    ir: &MethodIr,
    root: ValueId,
    pending_set: &HashSet<ValueId>,
    out: &mut Vec<ValueId>,
) {
    fn walk(
        ir: &MethodIr,
        v: ValueId,
        pending_set: &HashSet<ValueId>,
        seen: &mut HashSet<ValueId>,
        out: &mut Vec<ValueId>,
    ) {
        if !seen.insert(v) {
            return;
        }
        if pending_set.contains(&v) {
            out.push(v);
            return;
        }
        if ir.val(v).bound_var.is_some() || matches!(ir.val(v).op, ValueOp::Phi { .. }) {
            return;
        }
        for child in MethodIr::value_operands(&ir.val(v).op) {
            walk(ir, child, pending_set, seen, out);
        }
    }
    let mut seen = HashSet::new();
    walk(ir, root, pending_set, &mut seen, out);
}

/// Sequentialize simultaneous parallel assignments `[(dst_i, src_i)]`, breaking cycles with a temp var.
fn sequentialize_parallel_copies(
    ir: &mut MethodIr,
    mut copies: Vec<(VarId, ValueId)>,
    temp_idx: &mut u32,
) -> Vec<StmtId> {
    // Filter out trivial self-copies `v = v`
    copies.retain(|&(dst, src)| !is_direct_var_read(ir, src, dst));
    if copies.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(copies.len() + 1);
    let mut remapped: HashMap<VarId, ValueId> = HashMap::new();

    while !copies.is_empty() {
        // Find a copy `(dst, src)` whose `dst` is NOT read by any OTHER pending copy's `src`.
        let ready_idx = copies.iter().enumerate().position(|(i, &(dst, _))| {
            copies.iter().enumerate().all(|(j, &(_, other_src))| {
                i == j || !expr_reads_var(ir, other_src, dst, &remapped)
            })
        });

        if let Some(idx) = ready_idx {
            let (dst, src) = copies.remove(idx);
            let final_src = clone_expr_with_var_remap(ir, src, &remapped);
            if !is_direct_var_read(ir, final_src, dst) {
                let sid = ir.alloc_stmt(
                    Stmt::AssignVar {
                        var: dst,
                        value: final_src,
                    },
                    None,
                );
                out.push(sid);
            }
        } else {
            // Cycle detected (e.g. `a <- b; b <- a;` or `a <- b; b <- a + b;`):
            // Save the old value of `copies[0].0` into a fresh temporary variable!
            let cycle_var = copies[0].0;
            let ty = ir.var(cycle_var).ty.clone();
            let tmp_name = format!("tmp{}", *temp_idx);
            *temp_idx += 1;
            let tmp_var = ir.alloc_var(tmp_name, ty.clone(), VarKind::Temp, None, false);
            let read_old = ir.alloc_value(ty.clone(), ValueOp::Var(cycle_var), None);
            let save_sid = ir.alloc_stmt(
                Stmt::AssignVar {
                    var: tmp_var,
                    value: read_old,
                },
                None,
            );
            out.push(save_sid);
            let tmp_val = ir.alloc_value(ty, ValueOp::Var(tmp_var), None);
            remapped.insert(cycle_var, tmp_val);
            // Now `cycle_var` is no longer read by any other copy (they will read `tmp_val`!),
            // so the next loop iteration makes immediate progress!
        }
    }

    out
}

fn is_direct_var_read(ir: &MethodIr, v: ValueId, var: VarId) -> bool {
    if ir.val(v).bound_var == Some(var) {
        return true;
    }
    matches!(ir.val(v).op, ValueOp::Var(vid) if vid == var)
}

fn expr_reads_var(
    ir: &MethodIr,
    root: ValueId,
    target_var: VarId,
    remapped: &HashMap<VarId, ValueId>,
) -> bool {
    if remapped.contains_key(&target_var) {
        return false;
    }
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(bv) = ir.val(v).bound_var {
            if bv == target_var {
                return true;
            }
            continue;
        }
        match &ir.val(v).op {
            ValueOp::Var(vid) => {
                if *vid == target_var {
                    return true;
                }
            }
            ValueOp::Phi { .. } => {}
            op => {
                for child in MethodIr::value_operands(op) {
                    stack.push(child);
                }
            }
        }
    }
    false
}

fn clone_expr_with_var_remap(
    ir: &mut MethodIr,
    root: ValueId,
    remapped: &HashMap<VarId, ValueId>,
) -> ValueId {
    if remapped.is_empty() {
        return root;
    }
    let mut memo: HashMap<ValueId, ValueId> = HashMap::new();
    clone_expr_with_var_remap_inner(ir, root, remapped, &mut memo, 0)
}

fn clone_expr_with_var_remap_inner(
    ir: &mut MethodIr,
    root: ValueId,
    remapped: &HashMap<VarId, ValueId>,
    memo: &mut HashMap<ValueId, ValueId>,
    depth: usize,
) -> ValueId {
    if depth > 64 {
        return root;
    }
    if let Some(&cached) = memo.get(&root) {
        return cached;
    }
    if let Some(bv) = ir.val(root).bound_var {
        let res = remapped.get(&bv).copied().unwrap_or(root);
        memo.insert(root, res);
        return res;
    }
    // Insert sentinel first to break any unexpected cycles cleanly
    memo.insert(root, root);
    let vd = ir.val(root).clone();
    let res = match vd.op {
        ValueOp::Var(vid) => remapped.get(&vid).copied().unwrap_or(root),
        ValueOp::Unary { op, operand } => {
            let new_op = clone_expr_with_var_remap_inner(ir, operand, remapped, memo, depth + 1);
            if new_op == operand {
                root
            } else {
                ir.alloc_value(vd.ty, ValueOp::Unary { op, operand: new_op }, vd.pc)
            }
        }
        ValueOp::Binary { op, lhs, rhs } => {
            let nl = clone_expr_with_var_remap_inner(ir, lhs, remapped, memo, depth + 1);
            let nr = clone_expr_with_var_remap_inner(ir, rhs, remapped, memo, depth + 1);
            if nl == lhs && nr == rhs {
                root
            } else {
                ir.alloc_value(vd.ty, ValueOp::Binary { op, lhs: nl, rhs: nr }, vd.pc)
            }
        }
        ValueOp::Cast {
            operand,
            to,
            is_checkcast,
        } => {
            let no = clone_expr_with_var_remap_inner(ir, operand, remapped, memo, depth + 1);
            if no == operand {
                root
            } else {
                ir.alloc_value(
                    vd.ty,
                    ValueOp::Cast {
                        operand: no,
                        to,
                        is_checkcast,
                    },
                    vd.pc,
                )
            }
        }
        ValueOp::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            let nc = clone_expr_with_var_remap_inner(ir, cond, remapped, memo, depth + 1);
            let nt = clone_expr_with_var_remap_inner(ir, then_val, remapped, memo, depth + 1);
            let nf = clone_expr_with_var_remap_inner(ir, else_val, remapped, memo, depth + 1);
            if nc == cond && nt == then_val && nf == else_val {
                root
            } else {
                ir.alloc_value(
                    vd.ty,
                    ValueOp::Ternary {
                        cond: nc,
                        then_val: nt,
                        else_val: nf,
                    },
                    vd.pc,
                )
            }
        }
        _ => root,
    };
    memo.insert(root, res);
    res
}

/// Statement-level sugar: fuse redundant single-use temp copies, `i++`, `i--`, and `x += y`.
fn sugar_statements(ir: &mut MethodIr) {
    let can_fuse_temp = |ir: &MethodIr,
                         tmp: VarId,
                         expr: ValueId,
                         reads: &[usize],
                         writes: &[usize]|
     -> bool {
        let empty_remap = HashMap::new();
        let reads_self = if ir.val(expr).bound_var == Some(tmp) {
            MethodIr::value_operands(&ir.val(expr).op)
                .into_iter()
                .any(|c| expr_reads_var(ir, c, tmp, &empty_remap))
        } else {
            expr_reads_var(ir, expr, tmp, &empty_remap)
        };
        reads[tmp.index()] == 1
            && writes[tmp.index()] == 1
            && matches!(ir.var(tmp).kind, VarKind::Temp | VarKind::Local)
            && !matches!(
                ir.val(expr).op,
                ValueOp::Phi { .. } | ValueOp::CaughtException { .. } | ValueOp::New { .. }
            )
            && (ir.val(expr).bound_var.is_none() || ir.val(expr).bound_var == Some(tmp))
            && !reads_self
    };

    // 1. Iteratively fuse single-use temp copies (`tmp = expr; dst = tmp;`, `tmp = expr; return tmp;`,
    //    `tmp = expr; throw tmp;`, `tmp = expr; if (tmp)`, `tmp = expr; switch (tmp)`,
    //    `tmp = expr; Foo.f = tmp;`, `tmp = expr; obj.f = tmp;` when `obj` is pure).
    for _round in 0..6 {
        let mut var_reads = vec![0usize; ir.vars.len()];
        let mut var_writes = vec![0usize; ir.vars.len()];
        count_var_refs(ir, &mut var_reads, &mut var_writes);
        let mut fused_any = false;

        for bi in 0..ir.blocks.len() {
            // 1a. Fuse adjacent statements inside `stmts`
            let stmts = ir.blocks[bi].stmts.clone();
            let live: Vec<StmtId> = stmts
                .into_iter()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            let mut idx = 0usize;
            while idx + 1 < live.len() {
                let (s1, s2) = (live[idx], live[idx + 1]);
                let mut did_fuse = false;
                if let Stmt::AssignVar {
                    var: tmp,
                    value: expr,
                } = ir.stmt(s1).stmt
                {
                    if can_fuse_temp(ir, tmp, expr, &var_reads, &var_writes) {
                        match ir.stmt(s2).stmt.clone() {
                            Stmt::AssignVar { var: dst, value: rhs }
                                if tmp != dst
                                    && is_direct_var_read(ir, rhs, tmp)
                                    && ir.var(tmp).ty == ir.var(dst).ty =>
                            {
                                if ir.val(expr).bound_var == Some(tmp) {
                                    ir.val_mut(expr).bound_var = Some(dst);
                                }
                                ir.stmt_mut(s1).stmt = Stmt::Nop;
                                ir.stmt_mut(s2).stmt = Stmt::AssignVar {
                                    var: dst,
                                    value: expr,
                                };
                                did_fuse = true;
                            }
                            Stmt::PutStatic {
                                owner,
                                name,
                                field_type,
                                value,
                            } if !ir.var(tmp).has_debug_name
                                && is_direct_var_read(ir, value, tmp)
                                && ir.val(expr).ty == ir.var(tmp).ty =>
                            {
                                if ir.val(expr).bound_var == Some(tmp) {
                                    ir.val_mut(expr).bound_var = None;
                                }
                                ir.stmt_mut(s1).stmt = Stmt::Nop;
                                ir.stmt_mut(s2).stmt = Stmt::PutStatic {
                                    owner,
                                    name,
                                    field_type,
                                    value: expr,
                                };
                                did_fuse = true;
                            }
                            Stmt::PutField {
                                object,
                                owner,
                                name,
                                field_type,
                                value,
                            } if !ir.var(tmp).has_debug_name
                                && is_direct_var_read(ir, value, tmp)
                                && ir.val(expr).ty == ir.var(tmp).ty
                                && is_pure_local_or_this(ir, object, tmp) =>
                            {
                                if ir.val(expr).bound_var == Some(tmp) {
                                    ir.val_mut(expr).bound_var = None;
                                }
                                ir.stmt_mut(s1).stmt = Stmt::Nop;
                                ir.stmt_mut(s2).stmt = Stmt::PutField {
                                    object,
                                    owner,
                                    name,
                                    field_type,
                                    value: expr,
                                };
                                did_fuse = true;
                            }
                            _ => {}
                        }
                    }
                }
                if did_fuse {
                    fused_any = true;
                    idx += 2;
                } else {
                    idx += 1;
                }
            }

            // 1b. Fuse last live stmt of block into first edge_copy (if single successor)
            //     OR into the block's own Terminator (`return`/`throw`/`if`/`switch`)!
            let last_stmt = ir.blocks[bi]
                .stmts
                .iter()
                .rev()
                .copied()
                .find(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop));
            if let Some(s1) = last_stmt {
                if let Stmt::AssignVar {
                    var: tmp,
                    value: expr,
                } = ir.stmt(s1).stmt
                {
                    if can_fuse_temp(ir, tmp, expr, &var_reads, &var_writes) {
                        // First check single-successor edge copy
                        let mut fused_end = false;
                        if ir.blocks[bi].succs.len() == 1 && ir.blocks[bi].edge_copies.len() == 1 {
                            if let Some(s2) = ir.blocks[bi].edge_copies[0].1.first().copied() {
                                if let Stmt::AssignVar {
                                    var: dst,
                                    value: rhs,
                                } = ir.stmt(s2).stmt
                                {
                                    if tmp != dst
                                        && is_direct_var_read(ir, rhs, tmp)
                                        && ir.var(tmp).ty == ir.var(dst).ty
                                    {
                                        if ir.val(expr).bound_var == Some(tmp) {
                                            ir.val_mut(expr).bound_var = Some(dst);
                                        }
                                        ir.stmt_mut(s1).stmt = Stmt::Nop;
                                        ir.stmt_mut(s2).stmt = Stmt::AssignVar {
                                            var: dst,
                                            value: expr,
                                        };
                                        fused_any = true;
                                        fused_end = true;
                                    }
                                }
                            }
                        }

                        // Otherwise check Terminator consumption (`return tmp`, `throw tmp`, `if (tmp)`, `switch (tmp)`)
                        if !fused_end
                            && !ir.var(tmp).has_debug_name
                            && ir.val(expr).ty == ir.var(tmp).ty
                        {
                            let term = ir.blocks[bi].terminator.clone();
                            match term {
                                Terminator::Return(Some(rv))
                                    if is_direct_var_read(ir, rv, tmp)
                                        && ir.blocks[bi].edge_copies.is_empty() =>
                                {
                                    if ir.val(expr).bound_var == Some(tmp) {
                                        ir.val_mut(expr).bound_var = None;
                                    }
                                    ir.stmt_mut(s1).stmt = Stmt::Nop;
                                    ir.blocks[bi].terminator = Terminator::Return(Some(expr));
                                    fused_any = true;
                                }
                                Terminator::Throw(tv)
                                    if is_direct_var_read(ir, tv, tmp)
                                        && ir.blocks[bi].edge_copies.is_empty() =>
                                {
                                    if ir.val(expr).bound_var == Some(tmp) {
                                        ir.val_mut(expr).bound_var = None;
                                    }
                                    ir.stmt_mut(s1).stmt = Stmt::Nop;
                                    ir.blocks[bi].terminator = Terminator::Throw(expr);
                                    fused_any = true;
                                }
                                Terminator::CondBranch {
                                    cond,
                                    true_bb,
                                    false_bb,
                                } if ir.var(tmp).ty == JType::Boolean => {
                                    if is_direct_var_read(ir, cond, tmp) {
                                        if ir.val(expr).bound_var == Some(tmp) {
                                            ir.val_mut(expr).bound_var = None;
                                        }
                                        ir.stmt_mut(s1).stmt = Stmt::Nop;
                                        ir.blocks[bi].terminator = Terminator::CondBranch {
                                            cond: expr,
                                            true_bb,
                                            false_bb,
                                        };
                                        fused_any = true;
                                    } else if ir.val(cond).bound_var.is_none() {
                                        if let ValueOp::Unary {
                                            op: UnaryOp::Not,
                                            operand,
                                        } = ir.val(cond).op
                                        {
                                            if is_direct_var_read(ir, operand, tmp) {
                                                if ir.val(expr).bound_var == Some(tmp) {
                                                    ir.val_mut(expr).bound_var = None;
                                                }
                                                ir.stmt_mut(s1).stmt = Stmt::Nop;
                                                ir.val_mut(cond).op = ValueOp::Unary {
                                                    op: UnaryOp::Not,
                                                    operand: expr,
                                                };
                                                fused_any = true;
                                            }
                                        }
                                    }
                                }
                                Terminator::Switch {
                                    selector,
                                    cases,
                                    default_bb,
                                } if is_direct_var_read(ir, selector, tmp) => {
                                    if ir.val(expr).bound_var == Some(tmp) {
                                        ir.val_mut(expr).bound_var = None;
                                    }
                                    ir.stmt_mut(s1).stmt = Stmt::Nop;
                                    ir.blocks[bi].terminator = Terminator::Switch {
                                        selector: expr,
                                        cases,
                                        default_bb,
                                    };
                                    fused_any = true;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }

        if !fused_any {
            break;
        }
    }

    // 2. Convert `x = x + 1` -> `x++`, `x = x - 1` -> `x--`, `x = x <op> y` -> `x <op>= y`.
    for si in 0..ir.stmts.len() {
        let rewrite = match ir.stmts[si].stmt {
            Stmt::AssignVar { var, value } => {
                // Only elide true no-op self-copies (`x = Var(x)` or `x = Phi/Param/CaughtException(x)`),
                // NEVER elide a defining statement `x = expr` where `expr.bound_var == Some(x)`!
                let is_self_copy = match &ir.val(value).op {
                    ValueOp::Var(v) => *v == var,
                    ValueOp::Phi { .. } | ValueOp::Param { .. } | ValueOp::CaughtException { .. } => {
                        ir.val(value).bound_var == Some(var)
                    }
                    _ => false,
                };
                if is_self_copy {
                    Some(Stmt::Nop)
                } else if ir.val(value).bound_var.is_none()
                    || ir.val(value).bound_var == Some(var)
                {
                    if let ValueOp::Binary { op, lhs, rhs } = ir.val(value).op {
                        let var_ty = &ir.var(var).ty;
                        let is_safe_compound_ty = matches!(
                            var_ty,
                            JType::Int | JType::Long | JType::Float | JType::Double
                        );
                        if is_safe_compound_ty && is_direct_var_read(ir, lhs, var) {
                            match (op, &ir.val(rhs).op) {
                                (BinOp::Add, ValueOp::Const(Literal::Int(1)))
                                    if *var_ty == JType::Int =>
                                {
                                    Some(Stmt::IncDec { var, delta: 1 })
                                }
                                (BinOp::Add, ValueOp::Const(Literal::Int(-1)))
                                | (BinOp::Sub, ValueOp::Const(Literal::Int(1)))
                                    if *var_ty == JType::Int =>
                                {
                                    Some(Stmt::IncDec { var, delta: -1 })
                                }
                                (
                                    BinOp::Add
                                    | BinOp::Sub
                                    | BinOp::Mul
                                    | BinOp::Div
                                    | BinOp::Rem
                                    | BinOp::BitAnd
                                    | BinOp::BitOr
                                    | BinOp::BitXor
                                    | BinOp::Shl
                                    | BinOp::Shr
                                    | BinOp::Ushr,
                                    _,
                                ) => Some(Stmt::CompoundAssign { var, op, rhs }),
                                _ => None,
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
            _ => None,
        };

        if let Some(new_stmt) = rewrite {
            ir.stmts[si].stmt = new_stmt;
        }
    }
}

fn is_pure_local_or_this(ir: &MethodIr, v: ValueId, exclude_var: VarId) -> bool {
    if let Some(bv) = ir.val(v).bound_var {
        return bv != exclude_var;
    }
    match ir.val(v).op {
        ValueOp::Param { is_this: true, .. } => true,
        ValueOp::Var(vid) => vid != exclude_var,
        _ => false,
    }
}

fn count_var_refs(ir: &MethodIr, reads: &mut [usize], writes: &mut [usize]) {
    let scan_val = |root: ValueId, reads: &mut [usize]| {
        let mut stack = vec![root];
        let mut seen = HashSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(bv) = ir.val(v).bound_var {
                reads[bv.index()] += 1;
                continue;
            }
            match &ir.val(v).op {
                ValueOp::Var(vid) => reads[vid.index()] += 1,
                ValueOp::Phi { .. } => {}
                op => {
                    for c in MethodIr::value_operands(op) {
                        stack.push(c);
                    }
                }
            }
        }
    };

    for bb in &ir.blocks {
        let all_sids = bb
            .stmts
            .iter()
            .copied()
            .chain(bb.edge_copies.iter().flat_map(|(_, v)| v.iter().copied()));
        for sid in all_sids {
            match &ir.stmt(sid).stmt {
                Stmt::AssignVar { var, value } => {
                    writes[var.index()] += 1;
                    // For AssignVar defining `value` itself (when `value.bound_var == Some(*var)`),
                    // scan `value`'s operands rather than counting `var` as read!
                    if ir.val(*value).bound_var == Some(*var) {
                        for c in MethodIr::value_operands(&ir.val(*value).op) {
                            scan_val(c, reads);
                        }
                    } else {
                        scan_val(*value, reads);
                    }
                }
                Stmt::CompoundAssign { var, rhs, .. } => {
                    writes[var.index()] += 1;
                    reads[var.index()] += 1;
                    scan_val(*rhs, reads);
                }
                Stmt::IncDec { var, .. } => {
                    writes[var.index()] += 1;
                    reads[var.index()] += 1;
                }
                Stmt::Eval(v) => {
                    for c in MethodIr::value_operands(&ir.val(*v).op) {
                        scan_val(c, reads);
                    }
                }
                Stmt::PutStatic { value, .. }
                | Stmt::MonitorEnter(value)
                | Stmt::MonitorExit(value) => scan_val(*value, reads),
                Stmt::PutField { object, value, .. } => {
                    scan_val(*object, reads);
                    scan_val(*value, reads);
                }
                Stmt::ArrayStore {
                    array,
                    index,
                    value,
                    ..
                } => {
                    scan_val(*array, reads);
                    scan_val(*index, reads);
                    scan_val(*value, reads);
                }
                Stmt::SuperOrThisInit { args, .. } => {
                    for &a in args {
                        scan_val(a, reads);
                    }
                }
                Stmt::StoreSlot { .. } | Stmt::Nop => {}
            }
        }
        match &bb.terminator {
            Terminator::CondBranch { cond, .. } => scan_val(*cond, reads),
            Terminator::Switch { selector, .. } => scan_val(*selector, reads),
            Terminator::Return(Some(v)) | Terminator::Throw(v) => scan_val(*v, reads),
            _ => {}
        }
    }
}

fn sanitize_var_names(ir: &mut MethodIr) {
    let mut used: HashSet<String> = HashSet::new();
    for var in &mut ir.vars {
        if var.kind == VarKind::This {
            var.name = "this".to_string();
            used.insert("this".to_string());
            continue;
        }
        let mut base = sanitize_java_ident(&var.name);
        if is_java_keyword(&base) || base == "this" || base == "super" {
            base = format!("_{base}");
        }
        let mut candidate = base.clone();
        let mut suffix = 1u32;
        while !used.insert(candidate.clone()) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        var.name = candidate;
    }
}

pub fn sanitize_java_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for (i, ch) in raw.chars().enumerate() {
        let ok = if i == 0 {
            ch.is_ascii_alphabetic() || ch == '_'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_'
        };
        if ok {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("v_");
    }
    out
}

pub fn is_java_keyword(s: &str) -> bool {
    matches!(
        s,
        "abstract"
            | "assert"
            | "boolean"
            | "break"
            | "byte"
            | "case"
            | "catch"
            | "char"
            | "class"
            | "const"
            | "continue"
            | "default"
            | "do"
            | "double"
            | "else"
            | "enum"
            | "extends"
            | "false"
            | "final"
            | "finally"
            | "float"
            | "for"
            | "goto"
            | "if"
            | "implements"
            | "import"
            | "instanceof"
            | "int"
            | "interface"
            | "long"
            | "native"
            | "new"
            | "null"
            | "package"
            | "private"
            | "protected"
            | "public"
            | "return"
            | "short"
            | "static"
            | "strictfp"
            | "super"
            | "switch"
            | "synchronized"
            | "this"
            | "throw"
            | "throws"
            | "transient"
            | "true"
            | "try"
            | "void"
            | "volatile"
            | "while"
            | "_"
            | "var"
            | "yield"
            | "record"
            | "sealed"
            | "permits"
    )
}
