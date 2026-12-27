//! Forward + backward type inference and boolean/primitive refinement over SSA IR.

use crate::descriptor::JType;
use crate::ir::{BinOp, Literal, MethodIr, Stmt, Terminator, UnaryOp, ValueId, ValueOp};
use crate::resolver::ClassIndex;

/// Run iterative type inference and boolean literal normalization on `MethodIr`.
pub fn infer_types(ir: &mut MethodIr) {
    infer_types_with_index(ir, &ClassIndex::empty());
}

/// Run iterative type inference using a cross-class `ClassIndex` for bridged LUB resolution.
pub fn infer_types_with_index(ir: &mut MethodIr, index: &ClassIndex) {
    // Pass 0: Seed debug LocalVariableTable + JVM StackMapTable hints.
    seed_debug_local_types(ir);
    seed_stack_map_types(ir);

    // Pass 1: Iterative forward + backward type propagation until fixed point.
    for _iter in 0..32 {
        let mut changed = false;

        // Forward propagation across all values
        for vi in 0..ir.values.len() {
            let vid = ValueId(vi as u32);
            let old_ty = ir.values[vi].ty.clone();
            let new_ty = infer_value_forward(ir, vid, index);
            if new_ty != old_ty && is_better_type(&old_ty, &new_ty, index) {
                ir.values[vi].ty = new_ty;
                changed = true;
            }
        }

        // Refine ArrayLoad / ArrayStore elem_type from array's inferred component type
        for vi in 0..ir.values.len() {
            if let ValueOp::ArrayLoad {
                array,
                ref elem_type,
                ..
            } = ir.values[vi].op
            {
                if let Some(comp) = ir.val(array).ty.array_component() {
                    if comp != *elem_type && is_better_type(elem_type, &comp, index) {
                        if let ValueOp::ArrayLoad {
                            ref mut elem_type, ..
                        } = ir.values[vi].op
                        {
                            *elem_type = comp.clone();
                        }
                        if is_better_type(&ir.values[vi].ty, &comp, index) {
                            ir.values[vi].ty = comp;
                        }
                        changed = true;
                    }
                }
            }
        }
        for si in 0..ir.stmts.len() {
            if let Stmt::ArrayStore {
                array,
                ref elem_type,
                ..
            } = ir.stmts[si].stmt
            {
                if let Some(comp) = ir.val(array).ty.array_component() {
                    if comp != *elem_type && is_better_type(elem_type, &comp, index) {
                        if let Stmt::ArrayStore {
                            ref mut elem_type, ..
                        } = ir.stmts[si].stmt
                        {
                            *elem_type = comp;
                        }
                        changed = true;
                    }
                }
            }
        }

        // Backward propagation from typed sinks (returns, puts, invokes, array stores, comparisons, phis)
        if propagate_backward(ir) {
            changed = true;
        }

        if !changed {
            break;
        }
    }

    // Pass 2: Materialize boolean literals and simplify boolean comparisons against true/false.
    normalize_booleans(ir);

    // Pass 3: Fallback any remaining Unknown types to java/lang/Object.
    for v in &mut ir.values {
        if v.ty == JType::Unknown {
            v.ty = JType::java_lang_object();
        }
    }
}

fn seed_debug_local_types(ir: &mut MethodIr) {
    if ir.debug_locals.is_empty() {
        return;
    }
    for vi in 0..ir.values.len() {
        let Some(slot) = ir.values[vi].slot_hint else {
            continue;
        };
        let Some(pc) = ir.values[vi].pc else {
            continue;
        };
        // Find matching LVT entry covering `pc` (or starting right after `pc`, e.g. store at pc, live at pc+1..=pc+3)
        let matched = ir
            .debug_locals
            .iter()
            .find(|(s, e, sl, _, _)| *sl == slot && pc >= *s && pc < *e)
            .or_else(|| {
                ir.debug_locals
                    .iter()
                    .find(|(s, _, sl, _, _)| *sl == slot && *s >= pc && *s <= pc + 4)
            });
        if let Some((_, _, _, _, ty)) = matched {
            let cur = &ir.values[vi].ty;
            // Only refine Unknown -> Ref, or Int -> Boolean/Byte/Char/Short (when compatible with op).
            let ok = match (cur, ty) {
                (JType::Unknown, t) if t.is_reference() => true,
                (JType::Int, JType::Boolean) => can_be_boolean(ir, ValueId(vi as u32)),
                (JType::Int, JType::Byte | JType::Char | JType::Short) => {
                    matches!(
                        ir.values[vi].op,
                        ValueOp::Phi { .. } | ValueOp::Const(Literal::Int(_))
                    )
                }
                _ => false,
            };
            if ok {
                ir.values[vi].ty = ty.clone();
            }
        }
    }
}

fn seed_stack_map_types(ir: &mut MethodIr) {
    if ir.stack_map_locals.is_empty() {
        return;
    }
    for vi in 0..ir.values.len() {
        let (slot, pc) = match (&ir.values[vi].op, ir.values[vi].slot_hint, ir.values[vi].pc) {
            (ValueOp::Phi { block, slot_hint: Some(s), .. }, _, _) => {
                (*s, ir.block(*block).start_pc)
            }
            (_, Some(s), Some(p)) => (s, p),
            _ => continue,
        };
        if let Some(locals) = ir.stack_map_locals.get(&pc) {
            if let Some(sm_ty) = locals.get(slot as usize) {
                if *sm_ty != JType::Unknown
                    && *sm_ty != JType::Null
                    && ir.values[vi].ty == JType::Unknown
                {
                    ir.values[vi].ty = sm_ty.clone();
                }
            }
        }
    }
}

fn infer_value_forward(ir: &MethodIr, vid: ValueId, index: &ClassIndex) -> JType {
    let vd = ir.val(vid);
    match &vd.op {
        ValueOp::Phi { inputs, .. } => {
            let mut acc = JType::Unknown;
            for &(_, inp) in inputs {
                if inp == vid {
                    continue;
                }
                let ity = &ir.val(inp).ty;
                acc = join_types(&acc, ity, ir, Some(inp), index);
            }
            if acc == JType::Unknown {
                vd.ty.clone()
            } else {
                acc
            }
        }
        ValueOp::Unary { op: UnaryOp::Not, .. } => JType::Boolean,
        ValueOp::Unary { operand, .. } => ir.val(*operand).ty.clone(),
        ValueOp::Binary { op, lhs, rhs } => {
            if op.is_boolean_result() {
                JType::Boolean
            } else if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                && is_boolean_or_bool_const(ir, *lhs)
                && is_boolean_or_bool_const(ir, *rhs)
                && (ir.val(*lhs).ty == JType::Boolean || ir.val(*rhs).ty == JType::Boolean)
            {
                JType::Boolean
            } else {
                vd.ty.clone()
            }
        }
        ValueOp::Ternary {
            then_val, else_val, ..
        } => {
            let t1 = &ir.val(*then_val).ty;
            let t2 = &ir.val(*else_val).ty;
            join_types(t1, t2, ir, Some(*else_val), index)
        }
        ValueOp::StringConcat { .. } => JType::java_lang_string(),
        ValueOp::Var(var_id) => ir.var(*var_id).ty.clone(),
        _ => vd.ty.clone(),
    }
}

fn propagate_backward(ir: &mut MethodIr) -> bool {
    let mut changed = false;

    // Collect (value, expected_type) constraints first to satisfy borrow checker cleanly.
    let mut constraints: Vec<(ValueId, JType)> = Vec::new();

    for bb in &ir.blocks {
        if let Terminator::Return(Some(v)) = bb.terminator {
            if ir.return_type != JType::Void {
                constraints.push((v, ir.return_type.clone()));
            }
        }
        for &sid in &bb.stmts {
            match &ir.stmt(sid).stmt {
                Stmt::PutStatic {
                    field_type, value, ..
                }
                | Stmt::PutField {
                    field_type, value, ..
                } => {
                    constraints.push((*value, field_type.clone()));
                }
                Stmt::ArrayStore {
                    elem_type, value, ..
                } => {
                    constraints.push((*value, elem_type.clone()));
                }
                Stmt::SuperOrThisInit { args, arg_types, .. } => {
                    for (&a, ty) in args.iter().zip(arg_types.iter()) {
                        constraints.push((a, ty.clone()));
                    }
                }
                Stmt::AssignVar { var, value } => {
                    constraints.push((*value, ir.var(*var).ty.clone()));
                }
                _ => {}
            }
        }
    }

    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        let cur_ty = ir.values[vi].ty.clone();
        match &ir.values[vi].op {
            ValueOp::Invoke {
                args, arg_types, ..
            }
            | ValueOp::NewObject {
                args, arg_types, ..
            }
            | ValueOp::InvokeDynamic {
                args, arg_types, ..
            } => {
                for (&a, ty) in args.iter().zip(arg_types.iter()) {
                    constraints.push((a, ty.clone()));
                }
            }
            ValueOp::Phi { inputs, .. } => {
                if cur_ty == JType::Boolean || cur_ty.is_reference() {
                    for &(_, inp) in inputs {
                        if inp != vid {
                            constraints.push((inp, cur_ty.clone()));
                        }
                    }
                }
            }
            ValueOp::Binary {
                op: BinOp::Eq | BinOp::Ne,
                lhs,
                rhs,
            } => {
                if ir.val(*lhs).ty == JType::Boolean {
                    constraints.push((*rhs, JType::Boolean));
                } else if ir.val(*rhs).ty == JType::Boolean {
                    constraints.push((*lhs, JType::Boolean));
                }
            }
            ValueOp::Binary {
                op: BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor,
                lhs,
                rhs,
            } => {
                if cur_ty == JType::Boolean {
                    constraints.push((*lhs, JType::Boolean));
                    constraints.push((*rhs, JType::Boolean));
                }
            }
            ValueOp::Ternary {
                then_val, else_val, ..
            } => {
                if cur_ty == JType::Boolean {
                    constraints.push((*then_val, JType::Boolean));
                    constraints.push((*else_val, JType::Boolean));
                }
            }
            _ => {}
        }
    }

    for (vid, expected) in constraints {
        let cur = ir.val(vid).ty.clone();
        if expected == JType::Boolean && cur == JType::Int && can_be_boolean(ir, vid) {
            ir.val_mut(vid).ty = JType::Boolean;
            changed = true;
        } else if expected == JType::Char && cur == JType::Int && can_be_char(ir, vid) {
            ir.val_mut(vid).ty = JType::Char;
            changed = true;
        } else if cur == JType::Unknown && expected != JType::Unknown && expected != JType::Null {
            ir.val_mut(vid).ty = expected;
            changed = true;
        }
    }

    changed
}

fn can_be_char(ir: &MethodIr, vid: ValueId) -> bool {
    match &ir.val(vid).op {
        ValueOp::Const(Literal::Int(n)) => (0..=65535).contains(n),
        ValueOp::Phi { inputs, .. } => inputs.iter().all(|&(_, inp)| {
            inp == vid
                || ir.val(inp).ty == JType::Char
                || matches!(ir.val(inp).op, ValueOp::Const(Literal::Int(n)) if (0..=65535).contains(&n))
                || matches!(ir.val(inp).op, ValueOp::Phi { .. })
        }),
        _ => false,
    }
}

fn can_be_boolean(ir: &MethodIr, vid: ValueId) -> bool {
    match &ir.val(vid).op {
        ValueOp::Const(Literal::Int(0 | 1)) | ValueOp::Const(Literal::Bool(_)) => true,
        ValueOp::Phi { inputs, .. } => inputs.iter().all(|&(_, inp)| {
            inp == vid
                || ir.val(inp).ty == JType::Boolean
                || matches!(ir.val(inp).op, ValueOp::Const(Literal::Int(0 | 1)))
                || matches!(ir.val(inp).op, ValueOp::Phi { .. })
        }),
        ValueOp::Binary { op, lhs, rhs } => {
            op.is_boolean_result()
                || (matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                    && is_boolean_or_bool_const(ir, *lhs)
                    && is_boolean_or_bool_const(ir, *rhs))
        }
        ValueOp::Unary { op: UnaryOp::Not, .. } | ValueOp::InstanceOf { .. } => true,
        ValueOp::Ternary {
            then_val, else_val, ..
        } => is_boolean_or_bool_const(ir, *then_val) && is_boolean_or_bool_const(ir, *else_val),
        _ => false,
    }
}

fn is_boolean_or_bool_const(ir: &MethodIr, vid: ValueId) -> bool {
    ir.val(vid).ty == JType::Boolean
        || matches!(ir.val(vid).op, ValueOp::Const(Literal::Int(0 | 1)))
}

fn is_better_type(old: &JType, new: &JType, index: &ClassIndex) -> bool {
    if old == new {
        return false;
    }
    match (old, new) {
        (JType::Unknown, _) => true,
        (_, JType::Unknown) => false,
        (JType::Null, t) if t.is_reference() && *t != JType::Null => true,
        (JType::Int, JType::Boolean | JType::Byte | JType::Char | JType::Short) => true,
        (JType::Byte, JType::Boolean) => true,
        (JType::Boolean | JType::Byte | JType::Char | JType::Short, JType::Int) => true,
        (JType::Object(a), JType::Object(b)) if a == "java/lang/Object" && b != "java/lang/Object" => true,
        (JType::Object(a), JType::Object(b)) if b == "java/lang/Object" && a != "java/lang/Object" => true,
        // Allow monotonic widening from a subtype to a supertype/interface (e.g. ArrayList -> List)
        (JType::Object(a), JType::Object(b)) => index.common_supertype(a, b) == *b,
        (
            JType::Array { elem: e1, dims: d1 },
            JType::Array { elem: e2, dims: d2 },
        ) if d1 == d2 => is_better_type(e1, e2, index),
        (JType::Array { .. }, JType::Object(b)) if b == "java/lang/Object" => true,
        _ => false,
    }
}

/// Join (Least Upper Bound) of two JVM types for SSA Phi merges.
pub fn join_types(
    a: &JType,
    b: &JType,
    ir: &MethodIr,
    b_val: Option<ValueId>,
    index: &ClassIndex,
) -> JType {
    if a == b {
        return a.clone();
    }
    match (a, b) {
        (JType::Unknown, other) | (other, JType::Unknown) => other.clone(),
        (JType::Null, other) | (other, JType::Null) => {
            if other.is_reference() {
                other.clone()
            } else {
                JType::java_lang_object()
            }
        }
        (JType::Boolean, JType::Int) => {
            if let Some(bv) = b_val {
                if can_be_boolean(ir, bv) {
                    return JType::Boolean;
                }
            }
            JType::Int
        }
        (JType::Int, JType::Boolean) => JType::Int,
        (x, y) if x.is_int_like() && y.is_int_like() => match (x, y) {
            (JType::Byte, JType::Short) | (JType::Short, JType::Byte) => JType::Short,
            _ => JType::Int,
        },
        (JType::Object(c1), JType::Object(c2)) => join_object_types(c1, c2, ir, index),
        (
            JType::Array { elem: e1, dims: d1 },
            JType::Array { elem: e2, dims: d2 },
        ) if d1 == d2 && e1.is_reference() && e2.is_reference() => JType::Array {
            elem: Box::new(join_types(e1, e2, ir, None, index)),
            dims: *d1,
        },
        (x, y) if x.is_reference() && y.is_reference() => JType::java_lang_object(),
        _ => a.clone(),
    }
}

fn join_object_types(a: &str, b: &str, ir: &MethodIr, index: &ClassIndex) -> JType {
    if a == b {
        return JType::Object(a.to_string());
    }
    if a == "java/lang/Object" || b == "java/lang/Object" {
        return JType::java_lang_object();
    }
    if let Some(ref sup) = ir.super_name {
        if (a == ir.class_name && b == sup) || (b == ir.class_name && a == sup) {
            return JType::Object(sup.clone());
        }
    }
    index.join_objects(a, b)
}

fn normalize_booleans(ir: &mut MethodIr) {
    // 1. Convert Int(0/1) with inferred Boolean type into Literal::Bool(false/true).
    for v in &mut ir.values {
        if v.ty == JType::Boolean {
            if let ValueOp::Const(Literal::Int(n)) = v.op {
                if n == 0 || n == 1 {
                    v.op = ValueOp::Const(Literal::Bool(n != 0));
                }
            }
        }
    }

    // 2. Simplify boolean comparisons against true/false and boolean `^ true` -> `!x`.
    let mut replacements: Vec<(ValueId, ValueId)> = Vec::new();
    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        let op = ir.values[vi].op.clone();
        match op {
            ValueOp::Binary {
                op: BinOp::Eq | BinOp::Ne,
                lhs,
                rhs,
            } => {
                let is_eq = matches!(op, ValueOp::Binary { op: BinOp::Eq, .. });
                let lhs_ty = ir.val(lhs).ty.clone();
                let rhs_ty = ir.val(rhs).ty.clone();
                if lhs_ty == JType::Boolean {
                    let rhs_bool = match ir.val(rhs).op {
                        ValueOp::Const(Literal::Bool(b)) => Some(b),
                        ValueOp::Const(Literal::Int(0)) => Some(false),
                        ValueOp::Const(Literal::Int(1)) => Some(true),
                        _ => None,
                    };
                    if let Some(b) = rhs_bool {
                        if (is_eq && b) || (!is_eq && !b) {
                            replacements.push((vid, lhs));
                        } else {
                            ir.val_mut(vid).op = ValueOp::Unary {
                                op: UnaryOp::Not,
                                operand: lhs,
                            };
                            ir.val_mut(vid).ty = JType::Boolean;
                        }
                    }
                } else if rhs_ty == JType::Boolean {
                    let lhs_bool = match ir.val(lhs).op {
                        ValueOp::Const(Literal::Bool(b)) => Some(b),
                        ValueOp::Const(Literal::Int(0)) => Some(false),
                        ValueOp::Const(Literal::Int(1)) => Some(true),
                        _ => None,
                    };
                    if let Some(b) = lhs_bool {
                        if (is_eq && b) || (!is_eq && !b) {
                            replacements.push((vid, rhs));
                        } else {
                            ir.val_mut(vid).op = ValueOp::Unary {
                                op: UnaryOp::Not,
                                operand: rhs,
                            };
                            ir.val_mut(vid).ty = JType::Boolean;
                        }
                    }
                }
            }
            ValueOp::Binary {
                op: BinOp::BitXor,
                lhs,
                rhs,
            } if ir.val(lhs).ty == JType::Boolean => {
                if matches!(
                    ir.val(rhs).op,
                    ValueOp::Const(Literal::Bool(true)) | ValueOp::Const(Literal::Int(1))
                ) {
                    ir.val_mut(vid).op = ValueOp::Unary {
                        op: UnaryOp::Not,
                        operand: lhs,
                    };
                    ir.val_mut(vid).ty = JType::Boolean;
                }
            }
            ValueOp::Ternary {
                cond,
                then_val,
                else_val,
            } if ir.val(vid).ty == JType::Boolean => {
                let tv = match ir.val(then_val).op {
                    ValueOp::Const(Literal::Bool(b)) => Some(b),
                    ValueOp::Const(Literal::Int(0)) => Some(false),
                    ValueOp::Const(Literal::Int(1)) => Some(true),
                    _ => None,
                };
                let fv = match ir.val(else_val).op {
                    ValueOp::Const(Literal::Bool(b)) => Some(b),
                    ValueOp::Const(Literal::Int(0)) => Some(false),
                    ValueOp::Const(Literal::Int(1)) => Some(true),
                    _ => None,
                };
                match (tv, fv) {
                    (Some(true), Some(false)) => replacements.push((vid, cond)),
                    (Some(false), Some(true)) => {
                        ir.val_mut(vid).op = ValueOp::Unary {
                            op: UnaryOp::Not,
                            operand: cond,
                        };
                        ir.val_mut(vid).ty = JType::Boolean;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    for (old, new) in replacements {
        if !ir.value_reaches(new, old) {
            ir.substitute_value(old, new);
        }
    }

    // 3. Fold constant boolean comparisons & unary not (e.g. `null == null` in JDK 8 try-with-resources).
    for _ in 0..4 {
        let mut folded = false;
        for vi in 0..ir.values.len() {
            let new_bool = match ir.values[vi].op {
                ValueOp::Unary {
                    op: UnaryOp::Not,
                    operand,
                } => match ir.val(operand).op {
                    ValueOp::Const(Literal::Bool(b)) => Some(!b),
                    ValueOp::Const(Literal::Int(n)) => Some(n == 0),
                    _ => None,
                },
                ValueOp::Binary { op, lhs, rhs } => match (&ir.val(lhs).op, &ir.val(rhs).op) {
                    (ValueOp::Const(Literal::Null), ValueOp::Const(Literal::Null)) => match op {
                        BinOp::Eq => Some(true),
                        BinOp::Ne => Some(false),
                        _ => None,
                    },
                    (ValueOp::Const(Literal::Bool(a)), ValueOp::Const(Literal::Bool(b))) => match op {
                        BinOp::Eq => Some(a == b),
                        BinOp::Ne => Some(a != b),
                        BinOp::LogAnd | BinOp::BitAnd => Some(*a && *b),
                        BinOp::LogOr | BinOp::BitOr => Some(*a || *b),
                        BinOp::BitXor => Some(a != b),
                        _ => None,
                    },
                    (ValueOp::Const(Literal::Int(a)), ValueOp::Const(Literal::Int(b))) => match op {
                        BinOp::Eq => Some(a == b),
                        BinOp::Ne => Some(a != b),
                        BinOp::Lt => Some(a < b),
                        BinOp::Le => Some(a <= b),
                        BinOp::Gt => Some(a > b),
                        BinOp::Ge => Some(a >= b),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some(b) = new_bool {
                ir.values[vi].op = ValueOp::Const(Literal::Bool(b));
                ir.values[vi].ty = JType::Boolean;
                folded = true;
            }
        }
        if !folded {
            break;
        }
    }

    // 4. Simplify double negation `!!x -> x`.
    let mut dbl_neg: Vec<(ValueId, ValueId)> = Vec::new();
    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        if let ValueOp::Unary {
            op: UnaryOp::Not,
            operand,
        } = ir.values[vi].op
        {
            if let ValueOp::Unary {
                op: UnaryOp::Not,
                operand: inner,
            } = ir.val(operand).op
            {
                dbl_neg.push((vid, inner));
            }
        }
    }
    for (old, new) in dbl_neg {
        if !ir.value_reaches(new, old) {
            ir.substitute_value(old, new);
        }
    }
}

/// Negate a boolean condition value while strictly preserving IEEE-754 NaN semantics.
pub fn negate_condition(ir: &mut MethodIr, cond: ValueId) -> ValueId {
    let pc = ir.val(cond).pc;
    match ir.val(cond).op.clone() {
        ValueOp::Unary {
            op: UnaryOp::Not,
            operand,
        } => operand,
        ValueOp::Const(Literal::Bool(b)) => {
            ir.alloc_value(JType::Boolean, ValueOp::Const(Literal::Bool(!b)), pc)
        }
        ValueOp::Binary { op, lhs, rhs } if op.is_comparison() => {
            let is_fp =
                ir.val(lhs).ty.is_float_or_double() || ir.val(rhs).ty.is_float_or_double();
            // For floating point, only Eq <-> Ne is NaN-safe to invert directly!
            if !is_fp || matches!(op, BinOp::Eq | BinOp::Ne) {
                if let Some(neg_op) = op.negate_ordered() {
                    return ir.alloc_value(
                        JType::Boolean,
                        ValueOp::Binary {
                            op: neg_op,
                            lhs,
                            rhs,
                        },
                        pc,
                    );
                }
            }
            ir.alloc_value(
                JType::Boolean,
                ValueOp::Unary {
                    op: UnaryOp::Not,
                    operand: cond,
                },
                pc,
            )
        }
        _ => ir.alloc_value(
            JType::Boolean,
            ValueOp::Unary {
                op: UnaryOp::Not,
                operand: cond,
            },
            pc,
        ),
    }
}
