//! Stack-to-SSA JVM bytecode lifter with full opcode coverage and Mem2Reg SSA construction.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use jprism_classfile::attribute::{
    Attribute, BootstrapMethod, CodeAttribute, StackMapFrame, VerificationTypeInfo,
};
use jprism_classfile::bytecode::{DecodedInstruction, Operand};
use jprism_classfile::cp::CpEntry;
use jprism_classfile::flags::MethodFlags;
use jprism_classfile::{ClassFile, MethodInfo};

use crate::cfg::{
    compute_dominance_frontiers, compute_dominators, decode_basic_blocks,
    instruction_branch_targets, rebuild_cfg_edges, DecodedCfg,
};
use crate::descriptor::{parse_field_descriptor, parse_method_descriptor, JType};
use crate::error::{DecompileError, Result};
use crate::ir::{
    BinOp, BlockId, ConcatTemplatePart, ExceptionHandlerIr, InvokeKind, Literal, MethodIr,
    ResolvedIndy, Stmt, SwitchLabel, Terminator, UnaryOp, ValueId, ValueOp, VarKind,
};

/// Lift a JVM method's `Code` attribute into Arena-backed SSA IR (`MethodIr`).
pub fn lift_method(
    cf: &ClassFile<'_>,
    method: &MethodInfo<'_>,
    code: &CodeAttribute<'_>,
) -> Result<MethodIr> {
    let class_name = cf.this_class_name()?.into_owned();
    let super_name = cf.super_class_name().map(|s| s.into_owned());
    let method_name = cf.constant_pool.get_str(method.name_index)?.into_owned();
    let method_desc_str = cf.constant_pool.get_str(method.descriptor_index)?;
    let desc = parse_method_descriptor(&method_desc_str)?;
    let is_static = method.access_flags.contains(MethodFlags::STATIC);

    let mut ir = MethodIr::new(
        class_name,
        super_name,
        method_name,
        is_static,
        desc.params,
        desc.return_type,
        code.max_locals,
    );

    // Extract debug LocalVariableTable if present.
    for attr in &code.attributes {
        if let Attribute::LocalVariableTable(entries) = attr {
            for e in entries {
                if let (Ok(name), Ok(d)) = (
                    cf.constant_pool.get_str(e.name_index),
                    cf.constant_pool.get_str(e.descriptor_or_signature_index),
                ) {
                    if let Ok(ty) = parse_field_descriptor(&d) {
                        ir.debug_locals.push((
                            e.start_pc as u32,
                            e.start_pc as u32 + e.length as u32,
                            e.index,
                            name.into_owned(),
                            ty,
                        ));
                    }
                }
            }
        }
    }

    // Extract MethodParameters (-parameters) names as fallback when LocalVariableTable is absent.
    let method_param_names: Vec<Option<String>> = method
        .attributes
        .iter()
        .find_map(|a| match a {
            Attribute::MethodParameters(params) => Some(
                params
                    .iter()
                    .map(|mp| {
                        if mp.name_index == 0 {
                            None
                        } else {
                            cf.constant_pool
                                .get_str(mp.name_index)
                                .ok()
                                .map(|s| s.into_owned())
                        }
                    })
                    .collect(),
            ),
            _ => None,
        })
        .unwrap_or_default();

    // Extract JVM-verified StackMapTable local frame types for accurate type inference without `-g`.
    extract_stack_map_locals(cf, code, &mut ir);

    // Collect BootstrapMethods attribute from enclosing class.
    let bootstrap_methods: &[BootstrapMethod] = cf
        .attributes
        .iter()
        .find_map(|a| match a {
            Attribute::BootstrapMethods(v) => Some(v.as_slice()),
            _ => None,
        })
        .unwrap_or(&[]);

    // Collect synthetic method names (including Kotlin `$lambda` methods) in this class for lambda inlining.
    let synthetic_methods: BTreeSet<(String, String)> = cf
        .methods
        .iter()
        .filter_map(|m| {
            let name = cf.constant_pool.get_str(m.name_index).ok()?.into_owned();
            let desc = cf.constant_pool.get_str(m.descriptor_index).ok()?.into_owned();
            if m.access_flags.contains(MethodFlags::SYNTHETIC)
                || name.starts_with("lambda$")
                || name.contains("$lambda")
            {
                Some((name, desc))
            } else {
                None
            }
        })
        .collect();

    // Step 1: Decode bytecode and split into basic blocks.
    let mut decoded = decode_basic_blocks(code)?;
    // Inline legacy Java 1.1-1.4 jsr/ret subroutines if present.
    if decoded
        .insns
        .iter()
        .any(|i| matches!(i.opcode, 0xA8 | 0xC9 | 0xA9))
    {
        inline_jsr_subroutines(&mut decoded);
    }
    if decoded.raw_blocks.is_empty() {
        let entry = ir.alloc_block(0, 0);
        ir.entry = entry;
        ir.block_mut(entry).terminator = Terminator::Return(None);
        return Ok(ir);
    }

    for rb in &decoded.raw_blocks {
        ir.alloc_block(rb.start_pc, rb.end_pc);
    }
    ir.entry = BlockId(0);

    // Step 2: Register exception table handlers (filtering self-covering degenerate entries).
    let mut handler_catch_types: HashMap<BlockId, Option<String>> = HashMap::new();
    for ex in &code.exception_table {
        let start_pc = ex.start_pc as u32;
        let end_pc = ex.end_pc as u32;
        let handler_pc = ex.handler_pc as u32;
        let Some(&handler_block) = decoded.pc_to_block.get(&handler_pc) else {
            continue;
        };
        let catch_type = if ex.catch_type == 0 {
            None
        } else {
            cf.constant_pool
                .get_class_name(ex.catch_type)
                .ok()
                .map(|s| s.into_owned())
        };
        let mut try_blocks = Vec::new();
        for rb in &decoded.raw_blocks {
            if rb.start_pc >= start_pc && rb.start_pc < end_pc && rb.id != handler_block {
                try_blocks.push(rb.id);
            }
        }
        if try_blocks.is_empty() {
            // Self-covering degenerate handler (e.g. javac synchronized/finally monitor guard)
            continue;
        }
        ir.block_mut(handler_block).is_handler_entry = true;
        handler_catch_types
            .entry(handler_block)
            .and_modify(|existing| {
                if existing != &catch_type {
                    *existing = None; // multiple catch types -> Throwable
                }
            })
            .or_insert_with(|| catch_type.clone());

        for &tb in &try_blocks {
            let ex_succs = &mut ir.block_mut(tb).ex_succs;
            if !ex_succs.contains(&handler_block) {
                ex_succs.push(handler_block);
            }
            let ex_preds = &mut ir.block_mut(handler_block).ex_preds;
            if !ex_preds.contains(&tb) {
                ex_preds.push(tb);
            }
        }

        ir.exception_handlers.push(ExceptionHandlerIr {
            start_pc,
            end_pc,
            handler_block,
            catch_type,
            try_blocks,
        });
    }

    // Step 3: Allocate initial parameter and `this` variables.
    let mut param_slot_values: Vec<(u16, ValueId)> = Vec::new();
    let mut next_slot: u16 = 0;
    if !ir.is_static {
        let this_ty = JType::Object(ir.class_name.clone());
        let this_var = ir.alloc_var("this".to_string(), this_ty.clone(), VarKind::This, Some(0), true);
        ir.this_var = Some(this_var);
        let this_val = ir.alloc_value(this_ty, ValueOp::Param { slot: 0, is_this: true }, Some(0));
        ir.val_mut(this_val).slot_hint = Some(0);
        ir.val_mut(this_val).bound_var = Some(this_var);
        param_slot_values.push((0, this_val));
        next_slot = 1;
    }

    let param_types_clone = ir.param_types.clone();
    for (idx, pty) in param_types_clone.into_iter().enumerate() {
        let slot = next_slot;
        let dbg_name = ir
            .debug_locals
            .iter()
            .find(|(s, _, sl, _, _)| *s == 0 && *sl == slot)
            .map(|(_, _, _, n, _)| n.clone())
            .or_else(|| method_param_names.get(idx).cloned().flatten());
        let has_debug = dbg_name.is_some();
        let name = dbg_name.unwrap_or_else(|| format!("p{idx}"));
        let pvar = ir.alloc_var(name, pty.clone(), VarKind::Param, Some(slot), has_debug);
        ir.param_vars.push(pvar);
        let pval = ir.alloc_value(pty.clone(), ValueOp::Param { slot, is_this: false }, Some(0));
        ir.val_mut(pval).slot_hint = Some(slot);
        ir.val_mut(pval).bound_var = Some(pvar);
        param_slot_values.push((slot, pval));
        next_slot += pty.slot_width();
    }

    // Step 4: Pre-compute entry operand stack heights/types for every reachable block.
    let entry_stacks = compute_entry_stacks(cf, &decoded, &ir, &handler_catch_types)?;

    // Determine which blocks have normal incoming edges (to distinguish pure handler entries).
    let mut has_normal_pred = vec![false; decoded.raw_blocks.len()];
    for (bi, rb) in decoded.raw_blocks.iter().enumerate() {
        if entry_stacks[bi].is_none() {
            continue;
        }
        for succ in raw_block_normal_succs(&decoded, rb) {
            has_normal_pred[succ.index()] = true;
        }
    }

    // Step 5: Create entry stack Phi / CaughtException SSA values for every reachable block.
    let mut block_entry_vals: Vec<Vec<ValueId>> = vec![Vec::new(); decoded.raw_blocks.len()];
    let mut block_stack_phis: Vec<Vec<ValueId>> = vec![Vec::new(); decoded.raw_blocks.len()];

    for (bi, opt_stack) in entry_stacks.iter().enumerate() {
        let Some(types) = opt_stack else {
            continue;
        };
        let bid = BlockId(bi as u32);
        let start_pc = decoded.raw_blocks[bi].start_pc;
        if types.is_empty() {
            continue;
        }
        if ir.block(bid).is_handler_entry && types.len() == 1 && !has_normal_pred[bi] {
            let ct = handler_catch_types.get(&bid).cloned().flatten();
            let ty = ct
                .as_ref()
                .map(|c| JType::Object(c.clone()))
                .unwrap_or_else(JType::java_lang_throwable);
            let ex_val = ir.alloc_value(ty, ValueOp::CaughtException { catch_type: ct }, Some(start_pc));
            block_entry_vals[bi].push(ex_val);
        } else {
            for ty in types {
                let phi = ir.alloc_value(
                    ty.clone(),
                    ValueOp::Phi {
                        block: bid,
                        inputs: Vec::new(),
                        slot_hint: None,
                    },
                    Some(start_pc),
                );
                ir.block_mut(bid).phis.push(phi);
                block_entry_vals[bi].push(phi);
                block_stack_phis[bi].push(phi);
            }
            if ir.block(bid).is_handler_entry && types.len() == 1 {
                // Both normal pred and exception edge enter this handler: seed CaughtException input.
                let ct = handler_catch_types.get(&bid).cloned().flatten();
                let ty = ct
                    .as_ref()
                    .map(|c| JType::Object(c.clone()))
                    .unwrap_or_else(JType::java_lang_throwable);
                let ex_val =
                    ir.alloc_value(ty, ValueOp::CaughtException { catch_type: ct }, Some(start_pc));
                let phi = block_stack_phis[bi][0];
                if let ValueOp::Phi { inputs, .. } = &mut ir.val_mut(phi).op {
                    inputs.push((bid, ex_val));
                }
            }
        }
    }

    // Step 6: Lift each reachable basic block symbolically.
    let mut exit_stacks: Vec<Option<Vec<ValueId>>> = vec![None; decoded.raw_blocks.len()];
    let mut block_load_events: Vec<Vec<(usize, ValueId, u16)>> =
        vec![Vec::new(); decoded.raw_blocks.len()];
    for (bi, rb) in decoded.raw_blocks.iter().enumerate() {
        if entry_stacks[bi].is_none() {
            continue;
        }
        let mut ctx = BlockLiftCtx {
            cf,
            ir: &mut ir,
            decoded: &decoded,
            bootstrap_methods,
            synthetic_methods: &synthetic_methods,
            block_id: rb.id,
            stack: block_entry_vals[bi].clone(),
            load_events: Vec::new(),
        };
        ctx.lift_raw_block(rb)?;
        exit_stacks[bi] = Some(ctx.stack);
        block_load_events[bi] = ctx.load_events;
    }

    // Wire exit operand stacks to normal successors' stack Phis.
    let num_blocks = ir.blocks.len();
    for bi in 0..num_blocks {
        let Some(ref out_stack) = exit_stacks[bi] else {
            continue;
        };
        let from_bb = BlockId(bi as u32);
        let succs = ir.block(from_bb).terminator.successors();
        for succ in succs {
            let phis = &block_stack_phis[succ.index()];
            if phis.is_empty() {
                continue;
            }
            for (slot_idx, &phi_id) in phis.iter().enumerate() {
                if let Some(&val) = out_stack.get(slot_idx) {
                    if let ValueOp::Phi { inputs, .. } = &mut ir.val_mut(phi_id).op {
                        if !inputs.iter().any(|&(p, _)| p == from_bb) {
                            inputs.push((from_bb, val));
                        }
                    }
                }
            }
        }
    }

    rebuild_cfg_edges(&mut ir.blocks);
    simplify_trivial_phis(&mut ir);

    // If `ir.entry` itself is the target of a back-edge (e.g. a `while (true)` loop starting at pc=0),
    // insert a synthetic 0-statement pre-entry block so `ir.entry` has zero predecessors and Mem2Reg
    // cleanly places parameter-updating Phis at the loop header!
    if !ir.block(ir.entry).preds.is_empty() {
        let old_entry = ir.entry;
        let pre_id = BlockId(ir.blocks.len() as u32);
        let pre_bb = crate::ir::BasicBlock {
            id: pre_id,
            start_pc: 0,
            end_pc: 0,
            preds: Vec::new(),
            succs: vec![old_entry],
            ex_succs: Vec::new(),
            ex_preds: Vec::new(),
            is_handler_entry: false,
            phis: Vec::new(),
            stmts: Vec::new(),
            edge_copies: Vec::new(),
            terminator: Terminator::Goto(old_entry),
        };
        ir.blocks.push(pre_bb);
        block_load_events.push(Vec::new());
        ir.entry = pre_id;
        rebuild_cfg_edges(&mut ir.blocks);
    }

    // Step 7: Mem2Reg — promote LoadSlot / StoreSlot to full SSA with Phi nodes!
    promote_locals_to_ssa(&mut ir, &param_slot_values, &block_load_events);
    eliminate_dead_phis(&mut ir);
    filter_category_mismatched_phis(&mut ir);
    simplify_trivial_phis(&mut ir);
    eliminate_dead_phis(&mut ir);

    Ok(ir)
}

/// Expand delta-encoded `StackMapTable` frames into `ir.stack_map_locals` (pc -> slot types).
fn extract_stack_map_locals(cf: &ClassFile<'_>, code: &CodeAttribute<'_>, ir: &mut MethodIr) {
    let Some(frames) = code.attributes.iter().find_map(|a| match a {
        Attribute::StackMapTable(f) => Some(f.as_slice()),
        _ => None,
    }) else {
        return;
    };

    let vti_to_jtype = |vti: VerificationTypeInfo| -> (JType, bool) {
        match vti {
            VerificationTypeInfo::Top => (JType::Unknown, false),
            VerificationTypeInfo::Integer => (JType::Int, false),
            VerificationTypeInfo::Float => (JType::Float, false),
            VerificationTypeInfo::Double => (JType::Double, true),
            VerificationTypeInfo::Long => (JType::Long, true),
            VerificationTypeInfo::Null => (JType::Null, false),
            VerificationTypeInfo::UninitializedThis => (JType::Object(ir.class_name.clone()), false),
            VerificationTypeInfo::Object(cp_idx) => {
                let ty = cf
                    .constant_pool
                    .get_class_name(cp_idx)
                    .ok()
                    .and_then(|n| JType::from_class_name(&n).ok())
                    .unwrap_or_else(JType::java_lang_object);
                (ty, false)
            }
            VerificationTypeInfo::Uninitialized(_) => (JType::Unknown, false),
        }
    };

    // Build initial frame locals from method signature (expanding Category-2 slots).
    let mut cur_locals: Vec<(JType, bool)> = Vec::new();
    if !ir.is_static {
        cur_locals.push((JType::Object(ir.class_name.clone()), false));
    }
    for pty in &ir.param_types {
        cur_locals.push((pty.clone(), pty.is_wide()));
    }

    let mut cur_pc: i64 = -1;
    for frame in frames {
        let delta = match frame {
            StackMapFrame::Same { offset_delta }
            | StackMapFrame::SameLocals1StackItem { offset_delta, .. }
            | StackMapFrame::Chop { offset_delta, .. }
            | StackMapFrame::Append { offset_delta, .. }
            | StackMapFrame::Full { offset_delta, .. } => *offset_delta as i64,
        };
        cur_pc = if cur_pc < 0 { delta } else { cur_pc + delta + 1 };

        match frame {
            StackMapFrame::Same { .. } | StackMapFrame::SameLocals1StackItem { .. } => {}
            StackMapFrame::Chop { k, .. } => {
                for _ in 0..*k {
                    cur_locals.pop();
                }
            }
            StackMapFrame::Append { locals, .. } => {
                for &vti in locals {
                    cur_locals.push(vti_to_jtype(vti));
                }
            }
            StackMapFrame::Full { locals, .. } => {
                cur_locals.clear();
                for &vti in locals {
                    cur_locals.push(vti_to_jtype(vti));
                }
            }
        }

        // Expand compressed verification locals into JVM slot-indexed JType vector!
        let mut slot_vec = Vec::with_capacity(cur_locals.len() * 2);
        for (ty, is_wide) in &cur_locals {
            slot_vec.push(ty.clone());
            if *is_wide {
                slot_vec.push(JType::Unknown);
            }
        }
        ir.stack_map_locals.insert(cur_pc as u32, slot_vec);
    }
}

/// Inline legacy Java 1.1-1.4 `jsr`/`jsr_w` + `ret` subroutines bottom-up (innermost subroutines
/// first so nested `jsr`-inside-`jsr` finally blocks inline cleanly) with strict block caps.
fn inline_jsr_subroutines(decoded: &mut DecodedCfg) {
    const MAX_CLONED_BLOCKS: usize = 512;
    let mut cloned_count = 0usize;

    let mut next_synth_pc = decoded
        .insns
        .last()
        .map(|i| i.pc + 16)
        .unwrap_or(0x1_0000);

    for _round in 0..8 {
        let mut did_any = false;
        let cur_len = decoded.raw_blocks.len();

        for bi in 0..cur_len {
            if cloned_count >= MAX_CLONED_BLOCKS {
                return;
            }
            let rb = decoded.raw_blocks[bi].clone();
            if rb.insn_start >= rb.insn_end {
                continue;
            }
            let last_idx = rb.insn_end - 1;
            let last_insn = decoded.insns[last_idx].clone();
            if !matches!(last_insn.opcode, 0xA8 | 0xC9) {
                continue;
            }
            let off = match last_insn.operand {
                Operand::I16(o) => o as i64,
                Operand::I32(o) => o as i64,
                _ => continue,
            };
            let sub_pc = (last_insn.pc as i64 + off) as u32;
            let Some(&sub_bb) = decoded.pc_to_block.get(&sub_pc) else {
                continue;
            };
            let Some(ret_rb) = decoded.raw_blocks.get(bi + 1).cloned() else {
                continue;
            };
            let ret_pc = ret_rb.start_pc;

            // Collect subroutine blocks reachable from `sub_bb` up to `ret` (bounded).
            // Defer outer subroutines that still contain an un-inlined inner `jsr` so inner
            // subroutines are always inlined first (bottom-up)!
            let mut sub_blocks = Vec::new();
            let mut visited = BTreeSet::new();
            let mut queue = VecDeque::new();
            queue.push_back(sub_bb);
            visited.insert(sub_bb);
            let mut found_ret = false;
            let mut has_nested_jsr = false;
            while let Some(u) = queue.pop_front() {
                if sub_blocks.len() > 96 {
                    break;
                }
                sub_blocks.push(u);
                let urb = &decoded.raw_blocks[u.index()];
                if urb.insn_end > urb.insn_start {
                    let tail_op = decoded.insns[urb.insn_end - 1].opcode;
                    if tail_op == 0xA9 {
                        found_ret = true;
                        continue;
                    }
                    if matches!(tail_op, 0xA8 | 0xC9) {
                        has_nested_jsr = true;
                        break;
                    }
                }
                for s in raw_block_normal_succs(decoded, urb) {
                    if visited.insert(s) && s.index() < decoded.raw_blocks.len() {
                        queue.push_back(s);
                    }
                }
            }
            if !found_ret || has_nested_jsr || cloned_count + sub_blocks.len() > MAX_CLONED_BLOCKS {
                continue;
            }

            // Assign synthetic start PCs for cloned subroutine blocks.
            let mut old_to_new_pc: HashMap<u32, u32> = HashMap::new();
            for &u in &sub_blocks {
                let urb = &decoded.raw_blocks[u.index()];
                old_to_new_pc.insert(urb.start_pc, next_synth_pc);
                next_synth_pc += ((urb.insn_end - urb.insn_start).max(1) as u32 + 2) * 4;
            }
            let cloned_entry_pc = old_to_new_pc[&sub_pc];

            // Emit cloned blocks into `decoded.insns` and `decoded.raw_blocks`.
            for (si, &u) in sub_blocks.iter().enumerate() {
                let urb = decoded.raw_blocks[u.index()].clone();
                let new_start_pc = old_to_new_pc[&urb.start_pc];
                let insn_start = decoded.insns.len();
                let mut cur_pc = new_start_pc;

                let orig_fallthrough_pc = decoded.raw_blocks.get(u.index() + 1).map(|n| n.start_pc);
                let mut ended_with_uncond_or_ret = false;

                for idx in urb.insn_start..urb.insn_end {
                    let mut cloned = decoded.insns[idx].clone();
                    // Skip initial `astore N` saving jsr returnAddress at subroutine entry!
                    if si == 0
                        && idx == urb.insn_start
                        && matches!(cloned.opcode, 0x3A | 0x4B..=0x4E)
                    {
                        cloned.opcode = 0x00; // nop
                        cloned.operand = Operand::None;
                    }
                    cloned.pc = cur_pc;
                    if cloned.opcode == 0xA9 {
                        // Rewrite `ret` -> `goto_w ret_pc`
                        cloned.opcode = 0xC8;
                        cloned.operand = Operand::I32((ret_pc as i64 - cur_pc as i64) as i32);
                        ended_with_uncond_or_ret = true;
                    } else {
                        if matches!(cloned.opcode, 0xA7 | 0xC8 | 0xAC..=0xB1 | 0xBF | 0xAA | 0xAB) {
                            ended_with_uncond_or_ret = true;
                        }
                        // Remap internal branch targets inside the subroutine to cloned PCs
                        let orig_pc = decoded.insns[idx].pc as i64;
                        match &mut cloned.operand {
                            Operand::I16(o)
                                if matches!(cloned.opcode, 0x99..=0xA8 | 0xC6 | 0xC7) =>
                            {
                                let orig_target = (orig_pc + *o as i64) as u32;
                                let target =
                                    old_to_new_pc.get(&orig_target).copied().unwrap_or(orig_target);
                                let delta = target as i64 - cur_pc as i64;
                                if cloned.opcode == 0xA7
                                    && !(i16::MIN as i64..=i16::MAX as i64).contains(&delta)
                                {
                                    cloned.opcode = 0xC8;
                                    cloned.operand = Operand::I32(delta as i32);
                                } else if (i16::MIN as i64..=i16::MAX as i64).contains(&delta) {
                                    *o = delta as i16;
                                }
                            }
                            Operand::I32(o) if matches!(cloned.opcode, 0xC8 | 0xC9) => {
                                let orig_target = (orig_pc + *o as i64) as u32;
                                let target =
                                    old_to_new_pc.get(&orig_target).copied().unwrap_or(orig_target);
                                *o = (target as i64 - cur_pc as i64) as i32;
                            }
                            Operand::TableSwitch {
                                default_offset,
                                offsets,
                                ..
                            } => {
                                let d_orig = (orig_pc + *default_offset as i64) as u32;
                                let d_new = old_to_new_pc.get(&d_orig).copied().unwrap_or(d_orig);
                                *default_offset = (d_new as i64 - cur_pc as i64) as i32;
                                for o in offsets.iter_mut() {
                                    let t_orig = (orig_pc + *o as i64) as u32;
                                    let t_new =
                                        old_to_new_pc.get(&t_orig).copied().unwrap_or(t_orig);
                                    *o = (t_new as i64 - cur_pc as i64) as i32;
                                }
                            }
                            Operand::LookupSwitch {
                                default_offset,
                                pairs,
                            } => {
                                let d_orig = (orig_pc + *default_offset as i64) as u32;
                                let d_new = old_to_new_pc.get(&d_orig).copied().unwrap_or(d_orig);
                                *default_offset = (d_new as i64 - cur_pc as i64) as i32;
                                for (_, o) in pairs.iter_mut() {
                                    let t_orig = (orig_pc + *o as i64) as u32;
                                    let t_new =
                                        old_to_new_pc.get(&t_orig).copied().unwrap_or(t_orig);
                                    *o = (t_new as i64 - cur_pc as i64) as i32;
                                }
                            }
                            _ => {}
                        }
                    }
                    decoded.insns.push(cloned);
                    cur_pc += 4;
                }

                // If the original block fell through without an unconditional branch, ensure cloned
                // block jumps explicitly to its remapped fallthrough target!
                if !ended_with_uncond_or_ret {
                    let is_cond = urb.insn_end > urb.insn_start
                        && matches!(
                            decoded.insns[urb.insn_end - 1].opcode,
                            0x99..=0xA6 | 0xC6 | 0xC7
                        );
                    if !is_cond {
                        if let Some(ft_pc) = orig_fallthrough_pc {
                            let target = old_to_new_pc.get(&ft_pc).copied().unwrap_or(ft_pc);
                            decoded.insns.push(DecodedInstruction {
                                pc: cur_pc,
                                opcode: 0xC8, // goto_w
                                operand: Operand::I32((target as i64 - cur_pc as i64) as i32),
                            });
                            cur_pc += 4;
                        }
                    }
                }

                let insn_end = decoded.insns.len();
                let new_id = BlockId(decoded.raw_blocks.len() as u32);
                decoded.pc_to_block.insert(new_start_pc, new_id);
                decoded.raw_blocks.push(crate::cfg::RawBlock {
                    id: new_id,
                    start_pc: new_start_pc,
                    end_pc: cur_pc,
                    insn_start,
                    insn_end,
                });
                cloned_count += 1;
            }

            // Rewrite the `jsr` instruction at `last_idx` into `goto_w cloned_entry_pc`!
            let jsr_pc = decoded.insns[last_idx].pc as i64;
            decoded.insns[last_idx].opcode = 0xC8; // goto_w
            decoded.insns[last_idx].operand =
                Operand::I32((cloned_entry_pc as i64 - jsr_pc) as i32);
            did_any = true;
        }

        if !did_any {
            break;
        }
    }
}

/// Eliminate dead Phi cycles (unused JVM local slots carried across loop headers) so
/// dead slot reuses (e.g. a catch-slot reused as a loop int) never leak into De-SSA or typing!
fn eliminate_dead_phis(ir: &mut MethodIr) {
    let n = ir.values.len();
    let mut live = vec![false; n];
    let mut worklist: Vec<ValueId> = Vec::new();

    let mark = |v: ValueId, live: &mut [bool], wl: &mut Vec<ValueId>| {
        if v.index() < live.len() && !live[v.index()] {
            live[v.index()] = true;
            wl.push(v);
        }
    };

    for bb in &ir.blocks {
        for &sid in &bb.stmts {
            match &ir.stmt(sid).stmt {
                Stmt::AssignVar { value, .. }
                | Stmt::StoreSlot { value, .. }
                | Stmt::Eval(value)
                | Stmt::CompoundAssign { rhs: value, .. }
                | Stmt::MonitorEnter(value)
                | Stmt::MonitorExit(value)
                | Stmt::PutStatic { value, .. } => mark(*value, &mut live, &mut worklist),
                Stmt::PutField { object, value, .. } => {
                    mark(*object, &mut live, &mut worklist);
                    mark(*value, &mut live, &mut worklist);
                }
                Stmt::ArrayStore {
                    array,
                    index,
                    value,
                    ..
                } => {
                    mark(*array, &mut live, &mut worklist);
                    mark(*index, &mut live, &mut worklist);
                    mark(*value, &mut live, &mut worklist);
                }
                Stmt::SuperOrThisInit { args, .. } => {
                    for &a in args {
                        mark(a, &mut live, &mut worklist);
                    }
                }
                Stmt::IncDec { .. } | Stmt::Nop => {}
            }
        }
        match &bb.terminator {
            Terminator::CondBranch { cond, .. } => mark(*cond, &mut live, &mut worklist),
            Terminator::Switch { selector, .. } => mark(*selector, &mut live, &mut worklist),
            Terminator::Return(Some(v)) | Terminator::Throw(v) => {
                mark(*v, &mut live, &mut worklist)
            }
            Terminator::Unreachable | Terminator::Goto(_) | Terminator::Return(None) => {}
        }
    }

    while let Some(v) = worklist.pop() {
        match &ir.values[v.index()].op {
            ValueOp::Unary { operand, .. }
            | ValueOp::Cast { operand, .. }
            | ValueOp::InstanceOf { operand, .. }
            | ValueOp::ArrayLength { array: operand }
            | ValueOp::GetField { object: operand, .. } => mark(*operand, &mut live, &mut worklist),
            ValueOp::Binary { lhs, rhs, .. }
            | ValueOp::ArrayLoad {
                array: lhs,
                index: rhs,
                ..
            } => {
                mark(*lhs, &mut live, &mut worklist);
                mark(*rhs, &mut live, &mut worklist);
            }
            ValueOp::Ternary {
                cond,
                then_val,
                else_val,
            } => {
                mark(*cond, &mut live, &mut worklist);
                mark(*then_val, &mut live, &mut worklist);
                mark(*else_val, &mut live, &mut worklist);
            }
            ValueOp::Invoke { receiver, args, .. } => {
                if let Some(r) = receiver {
                    mark(*r, &mut live, &mut worklist);
                }
                for &a in args {
                    mark(a, &mut live, &mut worklist);
                }
            }
            ValueOp::NewObject { args, .. }
            | ValueOp::InvokeDynamic { args, .. }
            | ValueOp::NewArray { counts: args, .. }
            | ValueOp::NewArrayInit { elements: args, .. }
            | ValueOp::StringConcat { parts: args } => {
                for &a in args {
                    mark(a, &mut live, &mut worklist);
                }
            }
            ValueOp::Phi { inputs, .. } => {
                for &(_, inp) in inputs {
                    mark(inp, &mut live, &mut worklist);
                }
            }
            ValueOp::Const(_)
            | ValueOp::Param { .. }
            | ValueOp::CaughtException { .. }
            | ValueOp::LoadSlot { .. }
            | ValueOp::Var(_)
            | ValueOp::GetStatic { .. }
            | ValueOp::New { .. } => {}
        }
    }

    for bb in &mut ir.blocks {
        bb.phis.retain(|p| live[p.index()]);
    }
}

/// JVMS §4.10 verifier invariant: a live JVM local slot cannot legally merge a primitive value
/// and a reference value; mixed ref/prim inputs on a local-slot Phi indicate dead slot reuse
/// (e.g. an exception slot reused as an int counter). Filter out dead category-mismatched inputs
/// based on how the Phi is actually consumed!
fn filter_category_mismatched_phis(ir: &mut MethodIr) {
    // Infer consumer category expectations (0 = unknown, 1 = primitive, 2 = reference)
    let mut expected_cat = vec![0u8; ir.values.len()];

    let mark_cat = |v: ValueId, cat: u8, expected: &mut [u8]| {
        if expected[v.index()] == 0 {
            expected[v.index()] = cat;
        }
    };

    for vi in 0..ir.values.len() {
        match &ir.values[vi].op {
            ValueOp::Unary { operand, .. } => mark_cat(*operand, 1, &mut expected_cat),
            ValueOp::Binary { op, lhs, rhs } => {
                if !matches!(op, BinOp::Eq | BinOp::Ne) {
                    mark_cat(*lhs, 1, &mut expected_cat);
                    mark_cat(*rhs, 1, &mut expected_cat);
                }
            }
            ValueOp::Cast {
                operand,
                is_checkcast,
                ..
            } => {
                mark_cat(*operand, if *is_checkcast { 2 } else { 1 }, &mut expected_cat);
            }
            ValueOp::InstanceOf { operand, .. }
            | ValueOp::ArrayLength { array: operand }
            | ValueOp::GetField { object: operand, .. } => mark_cat(*operand, 2, &mut expected_cat),
            ValueOp::ArrayLoad { array, index, .. } => {
                mark_cat(*array, 2, &mut expected_cat);
                mark_cat(*index, 1, &mut expected_cat);
            }
            ValueOp::NewArray { counts, .. } => {
                for &c in counts {
                    mark_cat(c, 1, &mut expected_cat);
                }
            }
            ValueOp::Invoke {
                receiver,
                args,
                arg_types,
                ..
            } => {
                if let Some(r) = receiver {
                    mark_cat(*r, 2, &mut expected_cat);
                }
                for (&a, ty) in args.iter().zip(arg_types.iter()) {
                    if ty.is_primitive() {
                        mark_cat(a, 1, &mut expected_cat);
                    } else if ty.is_reference() {
                        mark_cat(a, 2, &mut expected_cat);
                    }
                }
            }
            ValueOp::NewObject { args, arg_types, .. }
            | ValueOp::InvokeDynamic { args, arg_types, .. } => {
                for (&a, ty) in args.iter().zip(arg_types.iter()) {
                    if ty.is_primitive() {
                        mark_cat(a, 1, &mut expected_cat);
                    } else if ty.is_reference() {
                        mark_cat(a, 2, &mut expected_cat);
                    }
                }
            }
            _ => {}
        }
    }
    for s in &ir.stmts {
        match &s.stmt {
            Stmt::PutStatic {
                field_type, value, ..
            } => {
                if field_type.is_primitive() {
                    mark_cat(*value, 1, &mut expected_cat);
                } else if field_type.is_reference() {
                    mark_cat(*value, 2, &mut expected_cat);
                }
            }
            Stmt::PutField {
                object,
                field_type,
                value,
                ..
            } => {
                mark_cat(*object, 2, &mut expected_cat);
                if field_type.is_primitive() {
                    mark_cat(*value, 1, &mut expected_cat);
                } else if field_type.is_reference() {
                    mark_cat(*value, 2, &mut expected_cat);
                }
            }
            Stmt::ArrayStore {
                array,
                index,
                elem_type,
                value,
            } => {
                mark_cat(*array, 2, &mut expected_cat);
                mark_cat(*index, 1, &mut expected_cat);
                if elem_type.is_primitive() {
                    mark_cat(*value, 1, &mut expected_cat);
                } else if elem_type.is_reference() {
                    mark_cat(*value, 2, &mut expected_cat);
                }
            }
            Stmt::MonitorEnter(v) | Stmt::MonitorExit(v) => mark_cat(*v, 2, &mut expected_cat),
            _ => {}
        }
    }
    for bb in &ir.blocks {
        match bb.terminator {
            Terminator::Switch { selector, .. } => mark_cat(selector, 1, &mut expected_cat),
            Terminator::Throw(v) => mark_cat(v, 2, &mut expected_cat),
            Terminator::Return(Some(v)) => {
                if ir.return_type.is_primitive() {
                    mark_cat(v, 1, &mut expected_cat);
                } else if ir.return_type.is_reference() {
                    mark_cat(v, 2, &mut expected_cat);
                }
            }
            _ => {}
        }
    }

    // Seed StackMapTable local category hints onto Phis before backward propagation.
    for vi in 0..ir.values.len() {
        if let ValueOp::Phi {
            block,
            slot_hint: Some(slot),
            ..
        } = &ir.values[vi].op
        {
            let bpc = ir.block(*block).start_pc;
            if let Some(ty) = ir
                .stack_map_locals
                .get(&bpc)
                .and_then(|v| v.get(*slot as usize))
            {
                if ty.is_primitive() {
                    mark_cat(ValueId(vi as u32), 1, &mut expected_cat);
                } else if ty.is_reference() {
                    mark_cat(ValueId(vi as u32), 2, &mut expected_cat);
                }
            }
        }
    }

    // Backward fixed-point propagation across Phi-to-Phi chains so loop Phis feeding a
    // downstream primitive/reference use (e.g. a char/int loop var whose slot is reused by
    // a catch(IOException) in an unverified pre-Java-6 classfile) inherit the consumer category!
    for _ in 0..16 {
        let mut changed = false;
        for vi in 0..ir.values.len() {
            let cat = expected_cat[vi];
            if cat != 1 && cat != 2 {
                continue;
            }
            if let ValueOp::Phi { ref inputs, .. } = ir.values[vi].op {
                for &(_, u) in inputs {
                    let ui = u.index();
                    if ui == vi || ui >= expected_cat.len() {
                        continue;
                    }
                    // Only propagate into Phis or Unknown-typed values (don't overwrite known opposite constants/exceptions)
                    let u_ty = &ir.values[ui].ty;
                    let compatible = (cat == 1 && !u_ty.is_reference())
                        || (cat == 2 && !u_ty.is_primitive());
                    if compatible && expected_cat[ui] == 0 {
                        expected_cat[ui] = cat;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Filter opposite-category inputs on Phis using `expected_cat` (derived from StackMapTable + consumers).
    for vi in 0..ir.values.len() {
        let vid = ValueId(vi as u32);
        let target_cat = expected_cat[vi];
        if target_cat != 1 && target_cat != 2 {
            continue;
        }
        let keep: Vec<(BlockId, ValueId)> = if let ValueOp::Phi { ref inputs, .. } = ir.values[vi].op {
            if inputs.len() < 2 {
                continue;
            }
            let filtered: Vec<(BlockId, ValueId)> = inputs
                .iter()
                .copied()
                .filter(|&(_, v)| {
                    if v == vid {
                        return true;
                    }
                    if target_cat == 1 {
                        !ir.val(v).ty.is_reference()
                    } else {
                        !ir.val(v).ty.is_primitive()
                    }
                })
                .collect();
            if filtered.len() == inputs.len() || filtered.is_empty() {
                continue;
            }
            filtered
        } else {
            continue;
        };
        if let ValueOp::Phi { ref mut inputs, .. } = ir.values[vi].op {
            *inputs = keep;
        }
    }
}

fn raw_block_normal_succs(decoded: &DecodedCfg, rb: &crate::cfg::RawBlock) -> Vec<BlockId> {
    let mut out = Vec::new();
    let Some(last) = decoded.insns[rb.insn_start..rb.insn_end].last() else {
        if let Some(next_rb) = decoded.raw_blocks.get(rb.id.index() + 1) {
            out.push(next_rb.id);
        }
        return out;
    };

    for target_pc in instruction_branch_targets(last) {
        if let Some(&tb) = decoded.pc_to_block.get(&target_pc) {
            if !out.contains(&tb) {
                out.push(tb);
            }
        }
    }

    let falls_through = !matches!(
        last.opcode,
        0xA7 // goto
        | 0xC8 // goto_w
        | 0xAA // tableswitch
        | 0xAB // lookupswitch
        | 0xAC..=0xB1 // returns
        | 0xBF // athrow
        | 0xA9 // ret
    );

    if falls_through {
        if let Some(next_rb) = decoded.raw_blocks.get(rb.id.index() + 1) {
            if !out.contains(&next_rb.id) {
                out.push(next_rb.id);
            }
        }
    }
    out
}

/// Fast abstract stack-type worklist pass to discover reachability and entry stack shapes.
fn compute_entry_stacks(
    cf: &ClassFile<'_>,
    decoded: &DecodedCfg,
    ir: &MethodIr,
    handler_catch_types: &HashMap<BlockId, Option<String>>,
) -> Result<Vec<Option<Vec<JType>>>> {
    let n = decoded.raw_blocks.len();
    let mut entry_stacks: Vec<Option<Vec<JType>>> = vec![None; n];
    let mut queue = VecDeque::new();

    entry_stacks[0] = Some(Vec::new());
    queue.push_back(BlockId(0));

    while let Some(bid) = queue.pop_front() {
        let rb = &decoded.raw_blocks[bid.index()];
        let Some(mut stack) = entry_stacks[bid.index()].clone() else {
            continue;
        };

        // Mark exception handlers covering this block as reachable with [Throwable/CatchType].
        for &ex_succ in &ir.block(bid).ex_succs {
            if entry_stacks[ex_succ.index()].is_none() {
                let ct = handler_catch_types
                    .get(&ex_succ)
                    .cloned()
                    .flatten()
                    .map(JType::Object)
                    .unwrap_or_else(JType::java_lang_throwable);
                entry_stacks[ex_succ.index()] = Some(vec![ct]);
                queue.push_back(ex_succ);
            }
        }

        // Simulate stack type transitions for this block.
        for insn in &decoded.insns[rb.insn_start..rb.insn_end] {
            simulate_stack_types(cf, insn, &mut stack)?;
        }

        for succ in raw_block_normal_succs(decoded, rb) {
            if entry_stacks[succ.index()].is_none() {
                entry_stacks[succ.index()] = Some(stack.clone());
                queue.push_back(succ);
            }
        }
    }

    Ok(entry_stacks)
}

fn simulate_stack_types(
    cf: &ClassFile<'_>,
    insn: &DecodedInstruction,
    stack: &mut Vec<JType>,
) -> Result<()> {
    let pop = |s: &mut Vec<JType>| s.pop().unwrap_or(JType::Unknown);
    let cp = &cf.constant_pool;

    match insn.opcode {
        0x00 => {} // nop
        0x01 => stack.push(JType::Null),
        0x02..=0x08 | 0x10 | 0x11 => stack.push(JType::Int),
        0x09 | 0x0A => stack.push(JType::Long),
        0x0B..=0x0D => stack.push(JType::Float),
        0x0E | 0x0F => stack.push(JType::Double),
        0x12 | 0x13 | 0x14 => {
            let idx = match insn.operand {
                Operand::U8(i) => i as u16,
                Operand::U16(i) => i,
                _ => 0,
            };
            let ty = match cp.get(idx)? {
                CpEntry::Integer(_) => JType::Int,
                CpEntry::Float(_) => JType::Float,
                CpEntry::Long(_) => JType::Long,
                CpEntry::Double(_) => JType::Double,
                CpEntry::String { .. } => JType::java_lang_string(),
                CpEntry::Class { .. } => JType::java_lang_class(),
                CpEntry::MethodType { .. } => JType::object("java/lang/invoke/MethodType"),
                CpEntry::MethodHandle { .. } => JType::object("java/lang/invoke/MethodHandle"),
                CpEntry::Dynamic {
                    name_and_type_index, ..
                } => {
                    let (_, d) = cp.get_name_and_type(*name_and_type_index)?;
                    parse_field_descriptor(&d)?
                }
                _ => JType::java_lang_object(),
            };
            stack.push(ty);
        }
        0x15 | 0x1A..=0x1D => stack.push(JType::Int),
        0x16 | 0x1E..=0x21 => stack.push(JType::Long),
        0x17 | 0x22..=0x25 => stack.push(JType::Float),
        0x18 | 0x26..=0x29 => stack.push(JType::Double),
        0x19 | 0x2A..=0x2D => stack.push(JType::Unknown),
        0x2E => { pop(stack); pop(stack); stack.push(JType::Int); }
        0x2F => { pop(stack); pop(stack); stack.push(JType::Long); }
        0x30 => { pop(stack); pop(stack); stack.push(JType::Float); }
        0x31 => { pop(stack); pop(stack); stack.push(JType::Double); }
        0x32 => {
            pop(stack);
            let arr = pop(stack);
            stack.push(arr.array_component().unwrap_or(JType::Unknown));
        }
        0x33 => {
            pop(stack);
            let arr = pop(stack);
            let ty = match arr.array_component() {
                Some(JType::Boolean) => JType::Boolean,
                _ => JType::Byte,
            };
            stack.push(ty);
        }
        0x34 => { pop(stack); pop(stack); stack.push(JType::Char); }
        0x35 => { pop(stack); pop(stack); stack.push(JType::Short); }
        0x36..=0x4E => { pop(stack); }
        0x4F..=0x56 => { pop(stack); pop(stack); pop(stack); }
        0x57 => { pop(stack); } // pop
        0x58 => {
            let v1 = pop(stack);
            if !v1.is_wide() {
                pop(stack);
            }
        }
        0x59 => {
            let v1 = pop(stack);
            stack.push(v1.clone());
            stack.push(v1);
        }
        0x5A => {
            let v1 = pop(stack);
            let v2 = pop(stack);
            stack.push(v1.clone());
            stack.push(v2);
            stack.push(v1);
        }
        0x5B => {
            let v1 = pop(stack);
            let v2 = pop(stack);
            if v2.is_wide() {
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            } else {
                let v3 = pop(stack);
                stack.push(v1.clone());
                stack.push(v3);
                stack.push(v2);
                stack.push(v1);
            }
        }
        0x5C => {
            let v1 = pop(stack);
            if v1.is_wide() {
                stack.push(v1.clone());
                stack.push(v1);
            } else {
                let v2 = pop(stack);
                stack.push(v2.clone());
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            }
        }
        0x5D => {
            let v1 = pop(stack);
            if v1.is_wide() {
                let v2 = pop(stack);
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            } else {
                let v2 = pop(stack);
                let v3 = pop(stack);
                stack.push(v2.clone());
                stack.push(v1.clone());
                stack.push(v3);
                stack.push(v2);
                stack.push(v1);
            }
        }
        0x5E => {
            let v1 = pop(stack);
            if v1.is_wide() {
                let v2 = pop(stack);
                if v2.is_wide() {
                    stack.push(v1.clone());
                    stack.push(v2);
                    stack.push(v1);
                } else {
                    let v3 = pop(stack);
                    stack.push(v1.clone());
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                }
            } else {
                let v2 = pop(stack);
                let v3 = pop(stack);
                if v3.is_wide() {
                    stack.push(v2.clone());
                    stack.push(v1.clone());
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                } else {
                    let v4 = pop(stack);
                    stack.push(v2.clone());
                    stack.push(v1.clone());
                    stack.push(v4);
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                }
            }
        }
        0x5F => {
            let v1 = pop(stack);
            let v2 = pop(stack);
            stack.push(v1);
            stack.push(v2);
        }
        0x60 | 0x64 | 0x68 | 0x6C | 0x70 | 0x78 | 0x7A | 0x7C | 0x7E | 0x80 | 0x82 => {
            pop(stack); pop(stack); stack.push(JType::Int);
        }
        0x61 | 0x65 | 0x69 | 0x6D | 0x71 | 0x79 | 0x7B | 0x7D | 0x7F | 0x81 | 0x83 => {
            pop(stack); pop(stack); stack.push(JType::Long);
        }
        0x62 | 0x66 | 0x6A | 0x6E | 0x72 => {
            pop(stack); pop(stack); stack.push(JType::Float);
        }
        0x63 | 0x67 | 0x6B | 0x6F | 0x73 => {
            pop(stack); pop(stack); stack.push(JType::Double);
        }
        0x74..=0x77 => {} // neg preserves type
        0x84 => {}        // iinc
        0x85 | 0x8C | 0x8F => { pop(stack); stack.push(JType::Long); }
        0x86 | 0x89 | 0x90 => { pop(stack); stack.push(JType::Float); }
        0x87 | 0x8A | 0x8D => { pop(stack); stack.push(JType::Double); }
        0x88 | 0x8B | 0x8E => { pop(stack); stack.push(JType::Int); }
        0x91 => { pop(stack); stack.push(JType::Byte); }
        0x92 => { pop(stack); stack.push(JType::Char); }
        0x93 => { pop(stack); stack.push(JType::Short); }
        0x94..=0x98 => { pop(stack); pop(stack); stack.push(JType::Int); }
        0x99..=0x9E | 0xC6 | 0xC7 => { pop(stack); }
        0x9F..=0xA6 => { pop(stack); pop(stack); }
        0xA7 | 0xC8 | 0xA9 => {}
        0xA8 | 0xC9 => stack.push(JType::Int), // jsr returnAddress
        0xAA | 0xAB => { pop(stack); }
        0xAC..=0xB0 | 0xBF => { stack.clear(); }
        0xB1 => { stack.clear(); }
        0xB2 => {
            let Operand::U16(idx) = insn.operand else { return Ok(()); };
            let (_, _, d) = cp.get_member_ref(idx)?;
            stack.push(parse_field_descriptor(&d)?);
        }
        0xB3 => { pop(stack); }
        0xB4 => {
            pop(stack);
            let Operand::U16(idx) = insn.operand else { return Ok(()); };
            let (_, _, d) = cp.get_member_ref(idx)?;
            stack.push(parse_field_descriptor(&d)?);
        }
        0xB5 => { pop(stack); pop(stack); }
        0xB6..=0xB9 => {
            let idx = match insn.operand {
                Operand::U16(i) => i,
                Operand::InvokeInterface { index, .. } => index,
                _ => 0,
            };
            let (_, _, d) = cp.get_member_ref(idx)?;
            let md = parse_method_descriptor(&d)?;
            for _ in 0..md.params.len() {
                pop(stack);
            }
            if insn.opcode != 0xB8 {
                pop(stack);
            }
            if md.return_type != JType::Void {
                stack.push(md.return_type);
            }
        }
        0xBA => {
            let Operand::InvokeDynamic { index } = insn.operand else { return Ok(()); };
            if let CpEntry::InvokeDynamic { name_and_type_index, .. } = *cp.get(index)? {
                let (_, d) = cp.get_name_and_type(name_and_type_index)?;
                let md = parse_method_descriptor(&d)?;
                for _ in 0..md.params.len() {
                    pop(stack);
                }
                if md.return_type != JType::Void {
                    stack.push(md.return_type);
                }
            }
        }
        0xBB => {
            let Operand::U16(idx) = insn.operand else { return Ok(()); };
            let name = cp.get_class_name(idx)?;
            stack.push(JType::Object(name.into_owned()));
        }
        0xBC => {
            pop(stack);
            let Operand::U8(atype) = insn.operand else { return Ok(()); };
            let elem = JType::from_newarray_atype(atype).unwrap_or(JType::Int);
            stack.push(JType::array_of(elem, 1));
        }
        0xBD => {
            pop(stack);
            let Operand::U16(idx) = insn.operand else { return Ok(()); };
            let name = cp.get_class_name(idx)?;
            let elem = JType::from_class_name(&name)?;
            stack.push(JType::array_of(elem, 1));
        }
        0xBE => { pop(stack); stack.push(JType::Int); }
        0xC0 => {
            pop(stack);
            let Operand::U16(idx) = insn.operand else { return Ok(()); };
            let name = cp.get_class_name(idx)?;
            stack.push(JType::from_class_name(&name)?);
        }
        0xC1 => { pop(stack); stack.push(JType::Boolean); }
        0xC2 | 0xC3 => { pop(stack); }
        0xC4 => {
            if let Operand::Wide { sub_opcode, .. } = insn.operand {
                match sub_opcode {
                    0x15 => stack.push(JType::Int),
                    0x16 => stack.push(JType::Long),
                    0x17 => stack.push(JType::Float),
                    0x18 => stack.push(JType::Double),
                    0x19 => stack.push(JType::Unknown),
                    0x36..=0x3A => { pop(stack); }
                    _ => {}
                }
            }
        }
        0xC5 => {
            let Operand::MultiANewArray { index, dimensions } = insn.operand else {
                return Ok(());
            };
            for _ in 0..dimensions {
                pop(stack);
            }
            let name = cp.get_class_name(index)?;
            stack.push(JType::from_class_name(&name)?);
        }
        _ => {}
    }
    Ok(())
}

struct BlockLiftCtx<'a, 'b> {
    cf: &'b ClassFile<'a>,
    ir: &'b mut MethodIr,
    decoded: &'b DecodedCfg,
    bootstrap_methods: &'b [BootstrapMethod],
    synthetic_methods: &'b BTreeSet<(String, String)>,
    block_id: BlockId,
    stack: Vec<ValueId>,
    /// Exact `(stmt_len_at_load, load_val, slot)` order so Mem2Reg resolves stack-buffered
    /// loads (e.g. `arr[i++] = x` where `iload i` precedes `iinc i, 1` before `bastore`) to
    /// the pre-mutation SSA value rather than the post-mutation store!
    load_events: Vec<(usize, ValueId, u16)>,
}

impl<'a, 'b> BlockLiftCtx<'a, 'b> {
    fn pop(&mut self, pc: u32) -> Result<ValueId> {
        self.stack.pop().ok_or_else(|| DecompileError::LiftError {
            method: format!("{}.{}", self.ir.class_name, self.ir.method_name),
            pc,
            detail: "operand stack underflow".to_string(),
        })
    }

    fn emit_stmt(&mut self, stmt: Stmt, pc: u32) {
        let sid = self.ir.alloc_stmt(stmt, Some(pc));
        self.ir.block_mut(self.block_id).stmts.push(sid);
    }

    fn target_block(&self, pc: u32, from_pc: u32) -> Result<BlockId> {
        self.decoded
            .pc_to_block
            .get(&pc)
            .copied()
            .ok_or_else(|| DecompileError::LiftError {
                method: format!("{}.{}", self.ir.class_name, self.ir.method_name),
                pc: from_pc,
                detail: format!("branch target pc {pc} is not a valid block start"),
            })
    }

    fn fallthrough_block(&self, rb: &crate::cfg::RawBlock) -> Option<BlockId> {
        self.decoded
            .raw_blocks
            .get(rb.id.index() + 1)
            .map(|b| b.id)
    }

    fn lift_raw_block(&mut self, rb: &crate::cfg::RawBlock) -> Result<()> {
        let mut terminated = false;
        for idx in rb.insn_start..rb.insn_end {
            let insn = &self.decoded.insns[idx];
            if self.lift_instruction(insn, rb)? {
                terminated = true;
                break;
            }
        }
        if !terminated {
            if let Some(next_bb) = self.fallthrough_block(rb) {
                self.ir.block_mut(self.block_id).terminator = Terminator::Goto(next_bb);
            }
        }
        Ok(())
    }

    /// Returns `true` if the instruction set the block's `Terminator`.
    fn lift_instruction(
        &mut self,
        insn: &DecodedInstruction,
        rb: &crate::cfg::RawBlock,
    ) -> Result<bool> {
        let pc = insn.pc;
        let cp = &self.cf.constant_pool;

        match insn.opcode {
            0x00 => {} // nop
            0x01 => {
                let v = self.ir.alloc_value(JType::Null, ValueOp::Const(Literal::Null), Some(pc));
                self.stack.push(v);
            }
            0x02..=0x08 => {
                let n = (insn.opcode as i32) - 3; // iconst_m1 = -1 .. iconst_5 = 5
                let v = self.ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(n)), Some(pc));
                self.stack.push(v);
            }
            0x09 | 0x0A => {
                let n = (insn.opcode - 0x09) as i64;
                let v = self.ir.alloc_value(JType::Long, ValueOp::Const(Literal::Long(n)), Some(pc));
                self.stack.push(v);
            }
            0x0B..=0x0D => {
                let n = (insn.opcode - 0x0B) as f32;
                let v = self.ir.alloc_value(JType::Float, ValueOp::Const(Literal::Float(n)), Some(pc));
                self.stack.push(v);
            }
            0x0E | 0x0F => {
                let n = (insn.opcode - 0x0E) as f64;
                let v = self.ir.alloc_value(JType::Double, ValueOp::Const(Literal::Double(n)), Some(pc));
                self.stack.push(v);
            }
            0x10 => {
                let Operand::I8(n) = insn.operand else { unreachable!() };
                let v = self.ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(n as i32)), Some(pc));
                self.stack.push(v);
            }
            0x11 => {
                let Operand::I16(n) = insn.operand else { unreachable!() };
                let v = self.ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(n as i32)), Some(pc));
                self.stack.push(v);
            }
            0x12 | 0x13 | 0x14 => {
                let idx = match insn.operand {
                    Operand::U8(i) => i as u16,
                    Operand::U16(i) => i,
                    _ => unreachable!(),
                };
                let (ty, lit) = match *cp.get(idx)? {
                    CpEntry::Integer(n) => (JType::Int, Literal::Int(n)),
                    CpEntry::Float(f) => (JType::Float, Literal::Float(f)),
                    CpEntry::Long(l) => (JType::Long, Literal::Long(l)),
                    CpEntry::Double(d) => (JType::Double, Literal::Double(d)),
                    CpEntry::String { string_index } => (
                        JType::java_lang_string(),
                        Literal::String(cp.get_str(string_index)?.into_owned()),
                    ),
                    CpEntry::Class { name_index } => {
                        let cname = cp.get_str(name_index)?;
                        let cty = JType::from_class_name(&cname)?;
                        (JType::java_lang_class(), Literal::Class(cty))
                    }
                    _ => (JType::java_lang_object(), Literal::Null),
                };
                let v = self.ir.alloc_value(ty, ValueOp::Const(lit), Some(pc));
                self.stack.push(v);
            }
            // Local loads
            0x15..=0x19 => {
                let Operand::U8(slot) = insn.operand else { unreachable!() };
                self.push_load(insn.opcode, slot as u16, pc);
            }
            0x1A..=0x1D => self.push_load(0x15, (insn.opcode - 0x1A) as u16, pc),
            0x1E..=0x21 => self.push_load(0x16, (insn.opcode - 0x1E) as u16, pc),
            0x22..=0x25 => self.push_load(0x17, (insn.opcode - 0x22) as u16, pc),
            0x26..=0x29 => self.push_load(0x18, (insn.opcode - 0x26) as u16, pc),
            0x2A..=0x2D => self.push_load(0x19, (insn.opcode - 0x2A) as u16, pc),
            // Array loads
            0x2E..=0x35 => {
                let index = self.pop(pc)?;
                let array = self.pop(pc)?;
                let elem_type = match insn.opcode {
                    0x2E => JType::Int,
                    0x2F => JType::Long,
                    0x30 => JType::Float,
                    0x31 => JType::Double,
                    0x32 => self.ir.val(array).ty.array_component().unwrap_or(JType::Unknown),
                    0x33 => match self.ir.val(array).ty.array_component() {
                        Some(JType::Boolean) => JType::Boolean,
                        _ => JType::Byte,
                    },
                    0x34 => JType::Char,
                    0x35 => JType::Short,
                    _ => unreachable!(),
                };
                let v = self.ir.alloc_value(
                    elem_type.clone(),
                    ValueOp::ArrayLoad {
                        array,
                        index,
                        elem_type,
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            // Local stores
            0x36..=0x3A => {
                let Operand::U8(slot) = insn.operand else { unreachable!() };
                let value = self.pop(pc)?;
                self.emit_store(slot as u16, value, pc);
            }
            0x3B..=0x3E => { let v = self.pop(pc)?; self.emit_store((insn.opcode - 0x3B) as u16, v, pc); }
            0x3F..=0x42 => { let v = self.pop(pc)?; self.emit_store((insn.opcode - 0x3F) as u16, v, pc); }
            0x43..=0x46 => { let v = self.pop(pc)?; self.emit_store((insn.opcode - 0x43) as u16, v, pc); }
            0x47..=0x4A => { let v = self.pop(pc)?; self.emit_store((insn.opcode - 0x47) as u16, v, pc); }
            0x4B..=0x4E => { let v = self.pop(pc)?; self.emit_store((insn.opcode - 0x4B) as u16, v, pc); }
            // Array stores
            0x4F..=0x56 => {
                let value = self.pop(pc)?;
                let index = self.pop(pc)?;
                let array = self.pop(pc)?;
                let elem_type = match insn.opcode {
                    0x4F => JType::Int,
                    0x50 => JType::Long,
                    0x51 => JType::Float,
                    0x52 => JType::Double,
                    0x53 => self
                        .ir
                        .val(array)
                        .ty
                        .array_component()
                        .unwrap_or_else(JType::java_lang_object),
                    0x54 => match self.ir.val(array).ty.array_component() {
                        Some(JType::Boolean) => JType::Boolean,
                        _ => JType::Byte,
                    },
                    0x55 => JType::Char,
                    0x56 => JType::Short,
                    _ => unreachable!(),
                };
                self.emit_stmt(
                    Stmt::ArrayStore {
                        array,
                        index,
                        elem_type,
                        value,
                    },
                    pc,
                );
            }
            // Stack ops
            0x57 => { self.pop(pc)?; }
            0x58 => {
                let v1 = self.pop(pc)?;
                if !self.ir.val(v1).ty.is_wide() {
                    self.pop(pc)?;
                }
            }
            0x59 => {
                let v1 = self.pop(pc)?;
                self.stack.push(v1);
                self.stack.push(v1);
            }
            0x5A => {
                let v1 = self.pop(pc)?;
                let v2 = self.pop(pc)?;
                self.stack.push(v1);
                self.stack.push(v2);
                self.stack.push(v1);
            }
            0x5B => {
                let v1 = self.pop(pc)?;
                let v2 = self.pop(pc)?;
                if self.ir.val(v2).ty.is_wide() {
                    self.stack.push(v1);
                    self.stack.push(v2);
                    self.stack.push(v1);
                } else {
                    let v3 = self.pop(pc)?;
                    self.stack.push(v1);
                    self.stack.push(v3);
                    self.stack.push(v2);
                    self.stack.push(v1);
                }
            }
            0x5C => {
                let v1 = self.pop(pc)?;
                if self.ir.val(v1).ty.is_wide() {
                    self.stack.push(v1);
                    self.stack.push(v1);
                } else {
                    let v2 = self.pop(pc)?;
                    self.stack.push(v2);
                    self.stack.push(v1);
                    self.stack.push(v2);
                    self.stack.push(v1);
                }
            }
            0x5D => {
                let v1 = self.pop(pc)?;
                if self.ir.val(v1).ty.is_wide() {
                    let v2 = self.pop(pc)?;
                    self.stack.push(v1);
                    self.stack.push(v2);
                    self.stack.push(v1);
                } else {
                    let v2 = self.pop(pc)?;
                    let v3 = self.pop(pc)?;
                    self.stack.push(v2);
                    self.stack.push(v1);
                    self.stack.push(v3);
                    self.stack.push(v2);
                    self.stack.push(v1);
                }
            }
            0x5E => {
                let v1 = self.pop(pc)?;
                if self.ir.val(v1).ty.is_wide() {
                    let v2 = self.pop(pc)?;
                    if self.ir.val(v2).ty.is_wide() {
                        self.stack.push(v1);
                        self.stack.push(v2);
                        self.stack.push(v1);
                    } else {
                        let v3 = self.pop(pc)?;
                        self.stack.push(v1);
                        self.stack.push(v3);
                        self.stack.push(v2);
                        self.stack.push(v1);
                    }
                } else {
                    let v2 = self.pop(pc)?;
                    let v3 = self.pop(pc)?;
                    if self.ir.val(v3).ty.is_wide() {
                        self.stack.push(v2);
                        self.stack.push(v1);
                        self.stack.push(v3);
                        self.stack.push(v2);
                        self.stack.push(v1);
                    } else {
                        let v4 = self.pop(pc)?;
                        self.stack.push(v2);
                        self.stack.push(v1);
                        self.stack.push(v4);
                        self.stack.push(v3);
                        self.stack.push(v2);
                        self.stack.push(v1);
                    }
                }
            }
            0x5F => {
                let v1 = self.pop(pc)?;
                let v2 = self.pop(pc)?;
                self.stack.push(v1);
                self.stack.push(v2);
            }
            // Binary arithmetic & bitwise
            0x60..=0x73 | 0x78..=0x83 => {
                let (op, ty, may_throw) = match insn.opcode {
                    0x60 => (BinOp::Add, JType::Int, false),
                    0x61 => (BinOp::Add, JType::Long, false),
                    0x62 => (BinOp::Add, JType::Float, false),
                    0x63 => (BinOp::Add, JType::Double, false),
                    0x64 => (BinOp::Sub, JType::Int, false),
                    0x65 => (BinOp::Sub, JType::Long, false),
                    0x66 => (BinOp::Sub, JType::Float, false),
                    0x67 => (BinOp::Sub, JType::Double, false),
                    0x68 => (BinOp::Mul, JType::Int, false),
                    0x69 => (BinOp::Mul, JType::Long, false),
                    0x6A => (BinOp::Mul, JType::Float, false),
                    0x6B => (BinOp::Mul, JType::Double, false),
                    0x6C => (BinOp::Div, JType::Int, true),
                    0x6D => (BinOp::Div, JType::Long, true),
                    0x6E => (BinOp::Div, JType::Float, false),
                    0x6F => (BinOp::Div, JType::Double, false),
                    0x70 => (BinOp::Rem, JType::Int, true),
                    0x71 => (BinOp::Rem, JType::Long, true),
                    0x72 => (BinOp::Rem, JType::Float, false),
                    0x73 => (BinOp::Rem, JType::Double, false),
                    0x78 => (BinOp::Shl, JType::Int, false),
                    0x79 => (BinOp::Shl, JType::Long, false),
                    0x7A => (BinOp::Shr, JType::Int, false),
                    0x7B => (BinOp::Shr, JType::Long, false),
                    0x7C => (BinOp::Ushr, JType::Int, false),
                    0x7D => (BinOp::Ushr, JType::Long, false),
                    0x7E => (BinOp::BitAnd, JType::Int, false),
                    0x7F => (BinOp::BitAnd, JType::Long, false),
                    0x80 => (BinOp::BitOr, JType::Int, false),
                    0x81 => (BinOp::BitOr, JType::Long, false),
                    0x82 => (BinOp::BitXor, JType::Int, false),
                    0x83 => (BinOp::BitXor, JType::Long, false),
                    _ => unreachable!(),
                };
                let rhs = self.pop(pc)?;
                let lhs = self.pop(pc)?;
                let v = self
                    .ir
                    .alloc_value(ty, ValueOp::Binary { op, lhs, rhs }, Some(pc));
                if may_throw {
                    self.emit_stmt(Stmt::Eval(v), pc);
                }
                self.stack.push(v);
            }
            // Unary neg
            0x74..=0x77 => {
                let ty = match insn.opcode {
                    0x74 => JType::Int,
                    0x75 => JType::Long,
                    0x76 => JType::Float,
                    0x77 => JType::Double,
                    _ => unreachable!(),
                };
                let operand = self.pop(pc)?;
                let v = self
                    .ir
                    .alloc_value(ty, ValueOp::Unary { op: UnaryOp::Neg, operand }, Some(pc));
                self.stack.push(v);
            }
            // iinc
            0x84 => {
                let Operand::Iinc { index, value } = insn.operand else { unreachable!() };
                self.emit_iinc(index, value as i32, pc);
            }
            // Primitive conversions
            0x85..=0x93 => {
                let to = match insn.opcode {
                    0x85 | 0x8C | 0x8F => JType::Long,
                    0x86 | 0x89 | 0x90 => JType::Float,
                    0x87 | 0x8A | 0x8D => JType::Double,
                    0x88 | 0x8B | 0x8E => JType::Int,
                    0x91 => JType::Byte,
                    0x92 => JType::Char,
                    0x93 => JType::Short,
                    _ => unreachable!(),
                };
                let operand = self.pop(pc)?;
                let v = self.ir.alloc_value(
                    to.clone(),
                    ValueOp::Cast {
                        operand,
                        to,
                        is_checkcast: false,
                    },
                    Some(pc),
                );
                self.stack.push(v);
            }
            // lcmp / fcmpl / fcmpg / dcmpl / dcmpg
            0x94..=0x98 => {
                let op = match insn.opcode {
                    0x94 => BinOp::LCmp,
                    0x95 | 0x97 => BinOp::CmpL,
                    0x96 | 0x98 => BinOp::CmpG,
                    _ => unreachable!(),
                };
                let rhs = self.pop(pc)?;
                let lhs = self.pop(pc)?;
                let v = self
                    .ir
                    .alloc_value(JType::Int, ValueOp::Binary { op, lhs, rhs }, Some(pc));
                self.stack.push(v);
            }
            // Conditional branches against zero (ifeq..ifle)
            0x99..=0x9E => {
                let Operand::I16(off) = insn.operand else { unreachable!() };
                let branch_op = match insn.opcode {
                    0x99 => BinOp::Eq,
                    0x9A => BinOp::Ne,
                    0x9B => BinOp::Lt,
                    0x9C => BinOp::Ge,
                    0x9D => BinOp::Gt,
                    0x9E => BinOp::Le,
                    _ => unreachable!(),
                };
                let lhs = self.pop(pc)?;
                let cond = self.build_zero_cmp(lhs, branch_op, pc);
                let true_bb = self.target_block((pc as i64 + off as i64) as u32, pc)?;
                let false_bb = self.fallthrough_block(rb).ok_or_else(|| {
                    DecompileError::LiftError {
                        method: self.ir.method_name.clone(),
                        pc,
                        detail: "missing fallthrough block for conditional branch".to_string(),
                    }
                })?;
                self.ir.block_mut(self.block_id).terminator = Terminator::CondBranch {
                    cond,
                    true_bb,
                    false_bb,
                };
                return Ok(true);
            }
            // Two-operand conditional branches (if_icmpeq..if_acmpne)
            0x9F..=0xA6 => {
                let Operand::I16(off) = insn.operand else { unreachable!() };
                let op = match insn.opcode {
                    0x9F | 0xA5 => BinOp::Eq,
                    0xA0 | 0xA6 => BinOp::Ne,
                    0xA1 => BinOp::Lt,
                    0xA2 => BinOp::Ge,
                    0xA3 => BinOp::Gt,
                    0xA4 => BinOp::Le,
                    _ => unreachable!(),
                };
                let rhs = self.pop(pc)?;
                let lhs = self.pop(pc)?;
                let cond = self
                    .ir
                    .alloc_value(JType::Boolean, ValueOp::Binary { op, lhs, rhs }, Some(pc));
                let true_bb = self.target_block((pc as i64 + off as i64) as u32, pc)?;
                let false_bb = self.fallthrough_block(rb).ok_or_else(|| {
                    DecompileError::LiftError {
                        method: self.ir.method_name.clone(),
                        pc,
                        detail: "missing fallthrough block for conditional branch".to_string(),
                    }
                })?;
                self.ir.block_mut(self.block_id).terminator = Terminator::CondBranch {
                    cond,
                    true_bb,
                    false_bb,
                };
                return Ok(true);
            }
            // ifnull / ifnonnull
            0xC6 | 0xC7 => {
                let Operand::I16(off) = insn.operand else { unreachable!() };
                let op = if insn.opcode == 0xC6 { BinOp::Eq } else { BinOp::Ne };
                let lhs = self.pop(pc)?;
                let null_v = self
                    .ir
                    .alloc_value(JType::Null, ValueOp::Const(Literal::Null), Some(pc));
                let cond = self.ir.alloc_value(
                    JType::Boolean,
                    ValueOp::Binary {
                        op,
                        lhs,
                        rhs: null_v,
                    },
                    Some(pc),
                );
                let true_bb = self.target_block((pc as i64 + off as i64) as u32, pc)?;
                let false_bb = self.fallthrough_block(rb).ok_or_else(|| {
                    DecompileError::LiftError {
                        method: self.ir.method_name.clone(),
                        pc,
                        detail: "missing fallthrough block for ifnull/ifnonnull".to_string(),
                    }
                })?;
                self.ir.block_mut(self.block_id).terminator = Terminator::CondBranch {
                    cond,
                    true_bb,
                    false_bb,
                };
                return Ok(true);
            }
            // goto / goto_w
            0xA7 | 0xC8 => {
                let off = match insn.operand {
                    Operand::I16(o) => o as i64,
                    Operand::I32(o) => o as i64,
                    _ => unreachable!(),
                };
                let target = self.target_block((pc as i64 + off) as u32, pc)?;
                self.ir.block_mut(self.block_id).terminator = Terminator::Goto(target);
                return Ok(true);
            }
            // tableswitch
            0xAA => {
                let Operand::TableSwitch {
                    default_offset,
                    low,
                    ref offsets,
                    ..
                } = insn.operand
                else {
                    unreachable!()
                };
                let selector = self.pop(pc)?;
                let default_bb = self.target_block((pc as i64 + default_offset as i64) as u32, pc)?;
                let mut cases = Vec::new();
                for (i, &off) in offsets.iter().enumerate() {
                    let target = self.target_block((pc as i64 + off as i64) as u32, pc)?;
                    if target != default_bb {
                        cases.push((low.wrapping_add(i as i32), target));
                    }
                }
                self.ir.block_mut(self.block_id).terminator = Terminator::Switch {
                    selector,
                    cases,
                    default_bb,
                };
                return Ok(true);
            }
            // lookupswitch
            0xAB => {
                let Operand::LookupSwitch {
                    default_offset,
                    ref pairs,
                } = insn.operand
                else {
                    unreachable!()
                };
                let selector = self.pop(pc)?;
                let default_bb = self.target_block((pc as i64 + default_offset as i64) as u32, pc)?;
                let mut cases = Vec::with_capacity(pairs.len());
                for &(key, off) in pairs {
                    let target = self.target_block((pc as i64 + off as i64) as u32, pc)?;
                    if target != default_bb {
                        cases.push((key, target));
                    }
                }
                self.ir.block_mut(self.block_id).terminator = Terminator::Switch {
                    selector,
                    cases,
                    default_bb,
                };
                return Ok(true);
            }
            // Returns
            0xAC..=0xB0 => {
                let v = self.pop(pc)?;
                self.ir.block_mut(self.block_id).terminator = Terminator::Return(Some(v));
                self.stack.clear();
                return Ok(true);
            }
            0xB1 => {
                self.ir.block_mut(self.block_id).terminator = Terminator::Return(None);
                self.stack.clear();
                return Ok(true);
            }
            // getstatic / putstatic / getfield / putfield
            0xB2 => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let (owner, name, desc) = cp.get_member_ref(idx)?;
                let field_type = parse_field_descriptor(&desc)?;
                let v = self.ir.alloc_value(
                    field_type.clone(),
                    ValueOp::GetStatic {
                        owner: owner.into_owned(),
                        name: name.into_owned(),
                        field_type,
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            0xB3 => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let (owner, name, desc) = cp.get_member_ref(idx)?;
                let field_type = parse_field_descriptor(&desc)?;
                let value = self.pop(pc)?;
                self.emit_stmt(
                    Stmt::PutStatic {
                        owner: owner.into_owned(),
                        name: name.into_owned(),
                        field_type,
                        value,
                    },
                    pc,
                );
            }
            0xB4 => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let (owner, name, desc) = cp.get_member_ref(idx)?;
                let field_type = parse_field_descriptor(&desc)?;
                let object = self.pop(pc)?;
                let v = self.ir.alloc_value(
                    field_type.clone(),
                    ValueOp::GetField {
                        object,
                        owner: owner.into_owned(),
                        name: name.into_owned(),
                        field_type,
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            0xB5 => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let (owner, name, desc) = cp.get_member_ref(idx)?;
                let field_type = parse_field_descriptor(&desc)?;
                let value = self.pop(pc)?;
                let object = self.pop(pc)?;
                self.emit_stmt(
                    Stmt::PutField {
                        object,
                        owner: owner.into_owned(),
                        name: name.into_owned(),
                        field_type,
                        value,
                    },
                    pc,
                );
            }
            // Invocations
            0xB6..=0xB9 => {
                let (kind, idx) = match (insn.opcode, &insn.operand) {
                    (0xB6, Operand::U16(i)) => (InvokeKind::Virtual, *i),
                    (0xB7, Operand::U16(i)) => (InvokeKind::Special, *i),
                    (0xB8, Operand::U16(i)) => (InvokeKind::Static, *i),
                    (0xB9, Operand::InvokeInterface { index, .. }) => (InvokeKind::Interface, *index),
                    _ => unreachable!(),
                };
                let (owner, name, desc) = cp.get_member_ref(idx)?;
                let md = parse_method_descriptor(&desc)?;
                let mut args = vec![ValueId(0); md.params.len()];
                for i in (0..md.params.len()).rev() {
                    args[i] = self.pop(pc)?;
                }
                let receiver = if kind == InvokeKind::Static {
                    None
                } else {
                    Some(self.pop(pc)?)
                };

                if kind == InvokeKind::Special && name.as_ref() == "<init>" {
                    let recv = receiver.expect("invokespecial has receiver");
                    if let ValueOp::New { class_name } = self.ir.val(recv).op.clone() {
                        let obj_ty = JType::Object(class_name.clone());
                        let new_obj = self.ir.alloc_value(
                            obj_ty,
                            ValueOp::NewObject {
                                class_name,
                                args,
                                arg_types: md.params,
                            },
                            Some(pc),
                        );
                        self.emit_stmt(Stmt::Eval(new_obj), pc);
                        // Replace all occurrences of the raw `New` handle on the operand stack and IR.
                        for s_val in &mut self.stack {
                            if *s_val == recv {
                                *s_val = new_obj;
                            }
                        }
                        self.ir.substitute_value(recv, new_obj);
                        return Ok(false);
                    }
                    // Inside a constructor `<init>`, invoking `<init>` on `this` (slot 0) is `super(...)` or `this(...)`.
                    let recv_is_this = matches!(
                        self.ir.val(recv).op,
                        ValueOp::LoadSlot { slot: 0 } | ValueOp::Param { slot: 0, is_this: true }
                    );
                    if self.ir.is_constructor && recv_is_this {
                        let is_super = owner.as_ref() != self.ir.class_name.as_str();
                        self.emit_stmt(
                            Stmt::SuperOrThisInit {
                                is_super,
                                args,
                                arg_types: md.params,
                            },
                            pc,
                        );
                        return Ok(false);
                    }
                }

                let v = self.ir.alloc_value(
                    md.return_type.clone(),
                    ValueOp::Invoke {
                        kind,
                        owner: owner.into_owned(),
                        name: name.into_owned(),
                        receiver,
                        args,
                        arg_types: md.params,
                        ret_type: md.return_type.clone(),
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                if md.return_type != JType::Void {
                    self.stack.push(v);
                }
            }
            // invokedynamic
            0xBA => {
                let Operand::InvokeDynamic { index } = insn.operand else { unreachable!() };
                let (bsm_index, nat_index) = match *cp.get(index)? {
                    CpEntry::InvokeDynamic {
                        bootstrap_method_attr_index,
                        name_and_type_index,
                    } => (bootstrap_method_attr_index, name_and_type_index),
                    _ => {
                        return Err(DecompileError::LiftError {
                            method: self.ir.method_name.clone(),
                            pc,
                            detail: format!("cp[{index}] is not InvokeDynamic"),
                        });
                    }
                };
                let (indy_name, indy_desc) = cp.get_name_and_type(nat_index)?;
                let md = parse_method_descriptor(&indy_desc)?;
                let mut args = vec![ValueId(0); md.params.len()];
                for i in (0..md.params.len()).rev() {
                    args[i] = self.pop(pc)?;
                }
                let resolved = self.resolve_invokedynamic(bsm_index, &indy_name, &md.params);
                let v = self.ir.alloc_value(
                    md.return_type.clone(),
                    ValueOp::InvokeDynamic {
                        bsm_index,
                        name: indy_name.into_owned(),
                        args,
                        arg_types: md.params,
                        ret_type: md.return_type.clone(),
                        resolved,
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                if md.return_type != JType::Void {
                    self.stack.push(v);
                }
            }
            // new
            0xBB => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let class_name = cp.get_class_name(idx)?.into_owned();
                let v = self.ir.alloc_value(
                    JType::Object(class_name.clone()),
                    ValueOp::New { class_name },
                    Some(pc),
                );
                self.stack.push(v);
            }
            // newarray
            0xBC => {
                let Operand::U8(atype) = insn.operand else { unreachable!() };
                let count = self.pop(pc)?;
                let elem_type = JType::from_newarray_atype(atype).unwrap_or(JType::Int);
                let v = self.ir.alloc_value(
                    JType::array_of(elem_type.clone(), 1),
                    ValueOp::NewArray {
                        elem_type,
                        counts: vec![count],
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            // anewarray
            0xBD => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let count = self.pop(pc)?;
                let cname = cp.get_class_name(idx)?;
                let elem_type = JType::from_class_name(&cname)?;
                let v = self.ir.alloc_value(
                    JType::array_of(elem_type.clone(), 1),
                    ValueOp::NewArray {
                        elem_type,
                        counts: vec![count],
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            // arraylength
            0xBE => {
                let array = self.pop(pc)?;
                let v = self
                    .ir
                    .alloc_value(JType::Int, ValueOp::ArrayLength { array }, Some(pc));
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            // athrow
            0xBF => {
                let ex = self.pop(pc)?;
                self.ir.block_mut(self.block_id).terminator = Terminator::Throw(ex);
                self.stack.clear();
                return Ok(true);
            }
            // checkcast
            0xC0 => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let operand = self.pop(pc)?;
                let cname = cp.get_class_name(idx)?;
                let to = JType::from_class_name(&cname)?;
                let v = self.ir.alloc_value(
                    to.clone(),
                    ValueOp::Cast {
                        operand,
                        to,
                        is_checkcast: true,
                    },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            // instanceof
            0xC1 => {
                let Operand::U16(idx) = insn.operand else { unreachable!() };
                let operand = self.pop(pc)?;
                let cname = cp.get_class_name(idx)?;
                let ty = JType::from_class_name(&cname)?;
                let v = self.ir.alloc_value(
                    JType::Boolean,
                    ValueOp::InstanceOf { operand, ty },
                    Some(pc),
                );
                self.stack.push(v);
            }
            0xC2 => {
                let obj = self.pop(pc)?;
                self.emit_stmt(Stmt::MonitorEnter(obj), pc);
            }
            0xC3 => {
                let obj = self.pop(pc)?;
                self.emit_stmt(Stmt::MonitorExit(obj), pc);
            }
            // wide
            0xC4 => {
                let Operand::Wide {
                    sub_opcode,
                    index,
                    iinc_value,
                } = insn.operand
                else {
                    unreachable!()
                };
                match sub_opcode {
                    0x15..=0x19 => self.push_load(sub_opcode, index, pc),
                    0x36..=0x3A => {
                        let v = self.pop(pc)?;
                        self.emit_store(index, v, pc);
                    }
                    0x84 => {
                        self.emit_iinc(index, iinc_value.unwrap_or(0) as i32, pc);
                    }
                    _ => {}
                }
            }
            // multianewarray
            0xC5 => {
                let Operand::MultiANewArray { index, dimensions } = insn.operand else {
                    unreachable!()
                };
                let mut counts = vec![ValueId(0); dimensions as usize];
                for i in (0..dimensions as usize).rev() {
                    counts[i] = self.pop(pc)?;
                }
                let cname = cp.get_class_name(index)?;
                let full_arr = JType::from_class_name(&cname)?;
                let elem_type = match &full_arr {
                    JType::Array { elem, dims } if *dims > dimensions => JType::Array {
                        elem: elem.clone(),
                        dims: dims - dimensions,
                    },
                    JType::Array { elem, .. } => (**elem).clone(),
                    other => other.clone(),
                };
                let v = self.ir.alloc_value(
                    full_arr,
                    ValueOp::NewArray { elem_type, counts },
                    Some(pc),
                );
                self.emit_stmt(Stmt::Eval(v), pc);
                self.stack.push(v);
            }
            // Fallback for leftover jsr/ret if unreachable or deeply nested
            0xA8 | 0xC9 => {
                // Push dummy returnAddress and jump to target
                let off = match insn.operand {
                    Operand::I16(o) => o as i64,
                    Operand::I32(o) => o as i64,
                    _ => 0,
                };
                let ret_v = self
                    .ir
                    .alloc_value(JType::Int, ValueOp::Const(Literal::Int(0)), Some(pc));
                self.stack.push(ret_v);
                let target = self.target_block((pc as i64 + off) as u32, pc)?;
                self.ir.block_mut(self.block_id).terminator = Terminator::Goto(target);
                return Ok(true);
            }
            0xA9 => {
                // Uninlined ret: treat as block end
                self.ir.block_mut(self.block_id).terminator = Terminator::Unreachable;
                return Ok(true);
            }
            other => {
                return Err(DecompileError::Unsupported {
                    method: format!("{}.{}", self.ir.class_name, self.ir.method_name),
                    detail: format!("unsupported opcode 0x{other:02X} at pc {pc}"),
                });
            }
        }
        Ok(false)
    }

    fn push_load(&mut self, opcode: u8, slot: u16, pc: u32) {
        let ty = match opcode {
            0x15 => JType::Int,
            0x16 => JType::Long,
            0x17 => JType::Float,
            0x18 => JType::Double,
            _ => JType::Unknown,
        };
        let stmt_pos = self.ir.block(self.block_id).stmts.len();
        let v = self.ir.alloc_value(ty, ValueOp::LoadSlot { slot }, Some(pc));
        self.ir.val_mut(v).slot_hint = Some(slot);
        self.load_events.push((stmt_pos, v, slot));
        self.stack.push(v);
    }

    fn emit_store(&mut self, slot: u16, value: ValueId, pc: u32) {
        if self.ir.val(value).slot_hint.is_none() {
            self.ir.val_mut(value).slot_hint = Some(slot);
        }
        self.emit_stmt(Stmt::StoreSlot { slot, value }, pc);
    }

    fn emit_iinc(&mut self, slot: u16, delta: i32, pc: u32) {
        let stmt_pos = self.ir.block(self.block_id).stmts.len();
        let cur = self
            .ir
            .alloc_value(JType::Int, ValueOp::LoadSlot { slot }, Some(pc));
        self.ir.val_mut(cur).slot_hint = Some(slot);
        self.load_events.push((stmt_pos, cur, slot));
        let c = self
            .ir
            .alloc_value(JType::Int, ValueOp::Const(Literal::Int(delta)), Some(pc));
        let sum = self.ir.alloc_value(
            JType::Int,
            ValueOp::Binary {
                op: BinOp::Add,
                lhs: cur,
                rhs: c,
            },
            Some(pc),
        );
        self.ir.val_mut(sum).slot_hint = Some(slot);
        self.emit_stmt(Stmt::StoreSlot { slot, value: sum }, pc);
    }

    /// Build NaN-exact comparison against zero, folding `lcmp`/`fcmpl`/`fcmpg`/`dcmpl`/`dcmpg`.
    fn build_zero_cmp(&mut self, lhs: ValueId, branch_op: BinOp, pc: u32) -> ValueId {
        if let ValueOp::Binary { op, lhs: a, rhs: b } = self.ir.val(lhs).op {
            match op {
                BinOp::LCmp => {
                    return self.ir.alloc_value(
                        JType::Boolean,
                        ValueOp::Binary {
                            op: branch_op,
                            lhs: a,
                            rhs: b,
                        },
                        Some(pc),
                    );
                }
                BinOp::CmpG => {
                    // CmpG returns +1 on NaN
                    return match branch_op {
                        BinOp::Lt | BinOp::Le | BinOp::Eq | BinOp::Ne => self.ir.alloc_value(
                            JType::Boolean,
                            ValueOp::Binary {
                                op: branch_op,
                                lhs: a,
                                rhs: b,
                            },
                            Some(pc),
                        ),
                        BinOp::Gt => {
                            let inner = self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Binary {
                                    op: BinOp::Le,
                                    lhs: a,
                                    rhs: b,
                                },
                                Some(pc),
                            );
                            self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Unary {
                                    op: UnaryOp::Not,
                                    operand: inner,
                                },
                                Some(pc),
                            )
                        }
                        BinOp::Ge => {
                            let inner = self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Binary {
                                    op: BinOp::Lt,
                                    lhs: a,
                                    rhs: b,
                                },
                                Some(pc),
                            );
                            self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Unary {
                                    op: UnaryOp::Not,
                                    operand: inner,
                                },
                                Some(pc),
                            )
                        }
                        _ => unreachable!(),
                    };
                }
                BinOp::CmpL => {
                    // CmpL returns -1 on NaN
                    return match branch_op {
                        BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => self.ir.alloc_value(
                            JType::Boolean,
                            ValueOp::Binary {
                                op: branch_op,
                                lhs: a,
                                rhs: b,
                            },
                            Some(pc),
                        ),
                        BinOp::Lt => {
                            let inner = self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Binary {
                                    op: BinOp::Ge,
                                    lhs: a,
                                    rhs: b,
                                },
                                Some(pc),
                            );
                            self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Unary {
                                    op: UnaryOp::Not,
                                    operand: inner,
                                },
                                Some(pc),
                            )
                        }
                        BinOp::Le => {
                            let inner = self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Binary {
                                    op: BinOp::Gt,
                                    lhs: a,
                                    rhs: b,
                                },
                                Some(pc),
                            );
                            self.ir.alloc_value(
                                JType::Boolean,
                                ValueOp::Unary {
                                    op: UnaryOp::Not,
                                    operand: inner,
                                },
                                Some(pc),
                            )
                        }
                        _ => unreachable!(),
                    };
                }
                _ => {}
            }
        }

        let zero = self
            .ir
            .alloc_value(JType::Int, ValueOp::Const(Literal::Int(0)), Some(pc));
        self.ir.alloc_value(
            JType::Boolean,
            ValueOp::Binary {
                op: branch_op,
                lhs,
                rhs: zero,
            },
            Some(pc),
        )
    }

    fn resolve_invokedynamic(
        &self,
        bsm_index: u16,
        indy_name: &str,
        arg_types: &[JType],
    ) -> Option<ResolvedIndy> {
        let bsm = self.bootstrap_methods.get(bsm_index as usize)?;
        let cp = &self.cf.constant_pool;
        let CpEntry::MethodHandle { reference_index, .. } = *cp.get(bsm.method_ref).ok()? else {
            return None;
        };
        let (bsm_owner, bsm_name, _) = cp.get_member_ref(reference_index).ok()?;

        if bsm_owner == "java/lang/invoke/StringConcatFactory" {
            if bsm_name == "makeConcat" {
                let parts = (0..arg_types.len()).map(ConcatTemplatePart::Arg).collect();
                return Some(ResolvedIndy::StringConcat { parts });
            }
            if bsm_name == "makeConcatWithConstants" {
                let recipe_idx = *bsm.arguments.first()?;
                let recipe = match *cp.get(recipe_idx).ok()? {
                    CpEntry::String { string_index } => cp.get_str(string_index).ok()?.into_owned(),
                    CpEntry::Utf8(s) => s.decode().into_owned(),
                    _ => return None,
                };
                let mut parts = Vec::new();
                let mut lit_buf = String::new();
                let mut dyn_idx = 0usize;
                let mut const_idx = 1usize;
                for ch in recipe.chars() {
                    if ch == '\x01' {
                        if !lit_buf.is_empty() {
                            parts.push(ConcatTemplatePart::Literal(std::mem::take(&mut lit_buf)));
                        }
                        parts.push(ConcatTemplatePart::Arg(dyn_idx));
                        dyn_idx += 1;
                    } else if ch == '\x02' {
                        if !lit_buf.is_empty() {
                            parts.push(ConcatTemplatePart::Literal(std::mem::take(&mut lit_buf)));
                        }
                        if let Some(&c_idx) = bsm.arguments.get(const_idx) {
                            let c_str = match *cp.get(c_idx).ok()? {
                                CpEntry::String { string_index } => {
                                    cp.get_str(string_index).ok()?.into_owned()
                                }
                                CpEntry::Integer(v) => v.to_string(),
                                CpEntry::Long(v) => v.to_string(),
                                CpEntry::Float(v) => v.to_string(),
                                CpEntry::Double(v) => v.to_string(),
                                CpEntry::Class { name_index } => {
                                    cp.get_str(name_index).ok()?.replace('/', ".")
                                }
                                _ => String::new(),
                            };
                            parts.push(ConcatTemplatePart::Literal(c_str));
                        }
                        const_idx += 1;
                    } else {
                        lit_buf.push(ch);
                    }
                }
                if !lit_buf.is_empty() {
                    parts.push(ConcatTemplatePart::Literal(lit_buf));
                }
                return Some(ResolvedIndy::StringConcat { parts });
            }
        }

        if bsm_owner == "java/lang/invoke/LambdaMetafactory"
            && (bsm_name == "metafactory" || bsm_name == "altMetafactory")
            && bsm.arguments.len() >= 3
        {
            let impl_mh_idx = bsm.arguments[1];
            let inst_mt_idx = bsm.arguments[2];
            let CpEntry::MethodHandle {
                reference_kind: impl_kind,
                reference_index: impl_ref,
            } = *cp.get(impl_mh_idx).ok()?
            else {
                return None;
            };
            let (impl_owner, impl_name, impl_desc) = cp.get_member_ref(impl_ref).ok()?;
            let CpEntry::MethodType { descriptor_index } = *cp.get(inst_mt_idx).ok()? else {
                return None;
            };
            let inst_desc_str = cp.get_str(descriptor_index).ok()?;
            let inst_md = parse_method_descriptor(&inst_desc_str).ok()?;
            let is_same_class_synthetic = impl_owner.as_ref() == self.ir.class_name.as_str()
                && self
                    .synthetic_methods
                    .contains(&(impl_name.to_string(), impl_desc.to_string()));

            let mut is_serializable = false;
            let mut marker_interfaces = Vec::new();
            if bsm_name == "altMetafactory" && bsm.arguments.len() >= 4 {
                if let Ok(CpEntry::Integer(flags)) = cp.get(bsm.arguments[3]) {
                    is_serializable = (*flags & 1) != 0; // FLAG_SERIALIZABLE
                    if (*flags & 2) != 0 {
                        // FLAG_MARKERS: followed by markerCount and marker Class entries
                        if let Some(&cnt_idx) = bsm.arguments.get(4) {
                            if let Ok(CpEntry::Integer(cnt)) = cp.get(cnt_idx) {
                                let count = (*cnt).clamp(0, 64) as usize;
                                for &m_idx in bsm.arguments.iter().skip(5).take(count) {
                                    if let Ok(CpEntry::Class { name_index }) = cp.get(m_idx) {
                                        if let Ok(name) = cp.get_str(*name_index) {
                                            let owned = name.into_owned();
                                            if !marker_interfaces.contains(&owned) {
                                                marker_interfaces.push(owned);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            return Some(ResolvedIndy::Lambda {
                interface_method_name: indy_name.to_string(),
                sam_params: inst_md.params,
                sam_return: inst_md.return_type,
                impl_kind,
                impl_owner: impl_owner.into_owned(),
                impl_name: impl_name.into_owned(),
                impl_descriptor: impl_desc.into_owned(),
                is_same_class_synthetic,
                is_serializable,
                marker_interfaces,
            });
        }

        if bsm_owner == "java/lang/runtime/SwitchBootstraps"
            && (bsm_name == "typeSwitch" || bsm_name == "enumSwitch")
        {
            let is_enum_switch = bsm_name == "enumSwitch";
            let enum_class = if is_enum_switch {
                match arg_types.first() {
                    Some(JType::Object(cls)) => Some(cls.clone()),
                    _ => None,
                }
            } else {
                None
            };
            let mut labels = Vec::with_capacity(bsm.arguments.len());
            for &arg_idx in &bsm.arguments {
                let lbl = match *cp.get(arg_idx).ok()? {
                    CpEntry::String { string_index } => {
                        let s = cp.get_str(string_index).ok()?.into_owned();
                        if is_enum_switch {
                            SwitchLabel::EnumConst(s)
                        } else {
                            SwitchLabel::String(s)
                        }
                    }
                    CpEntry::Integer(n) => SwitchLabel::Int(n),
                    CpEntry::Class { name_index } => {
                        let raw = cp.get_str(name_index).ok()?;
                        let ty = if raw.starts_with('[') {
                            parse_field_descriptor(&raw).unwrap_or_else(|_| JType::Object(raw.into_owned()))
                        } else {
                            JType::Object(raw.into_owned())
                        };
                        SwitchLabel::Class(ty)
                    }
                    _ => return None,
                };
                labels.push(lbl);
            }
            return Some(ResolvedIndy::TypeSwitch {
                is_enum_switch,
                enum_class,
                labels,
            });
        }

        None
    }
}

/// Promote all `LoadSlot` / `StoreSlot` pairs to SSA form using Dominators + Dominance Frontiers,
/// including exception-edge conservative Phi placement for variables modified inside `try` ranges.
fn promote_locals_to_ssa(
    ir: &mut MethodIr,
    param_slot_values: &[(u16, ValueId)],
    block_load_events: &[Vec<(usize, ValueId, u16)>],
) {
    let n = ir.blocks.len();
    let idom = compute_dominators(&ir.blocks, ir.entry, true);
    let df = compute_dominance_frontiers(&ir.blocks, &idom, true);

    // Build dominator tree children list.
    let mut dom_children: Vec<Vec<BlockId>> = vec![Vec::new(); n];
    for (bi, opt_parent) in idom.iter().enumerate() {
        if let Some(parent) = *opt_parent {
            let b = BlockId(bi as u32);
            if parent != b {
                dom_children[parent.index()].push(b);
            }
        }
    }

    // Discover all local slots defined in each reachable block.
    let mut slot_def_blocks: BTreeMap<u16, BTreeSet<BlockId>> = BTreeMap::new();
    for &(slot, _) in param_slot_values {
        slot_def_blocks.entry(slot).or_default().insert(ir.entry);
    }
    for (bi, bb) in ir.blocks.iter().enumerate() {
        if idom[bi].is_none() {
            continue;
        }
        for &sid in &bb.stmts {
            if let Stmt::StoreSlot { slot, .. } = ir.stmt(sid).stmt {
                slot_def_blocks.entry(slot).or_default().insert(bb.id);
            }
        }
    }

    // Place local-slot Phi nodes at Dominance Frontiers AND at exception handlers covering def blocks.
    let mut local_phis: Vec<Vec<(u16, ValueId)>> = vec![Vec::new(); n];
    for (&slot, def_blocks) in &slot_def_blocks {
        let mut has_phi = BTreeSet::new();
        let mut worklist: VecDeque<BlockId> = def_blocks.iter().copied().collect();
        while let Some(b) = worklist.pop_front() {
            // Standard DF
            for &y in &df[b.index()] {
                if has_phi.insert(y) {
                    let start_pc = ir.block(y).start_pc;
                    let phi = ir.alloc_value(
                        JType::Unknown,
                        ValueOp::Phi {
                            block: y,
                            inputs: Vec::new(),
                            slot_hint: Some(slot),
                        },
                        Some(start_pc),
                    );
                    ir.val_mut(phi).slot_hint = Some(slot);
                    ir.block_mut(y).phis.push(phi);
                    local_phis[y.index()].push((slot, phi));
                    if !def_blocks.contains(&y) {
                        worklist.push_back(y);
                    }
                }
            }
            // Also force a Phi at every exception handler directly reachable from a block that defines `slot`,
            // because an exception inside `b` can occur before OR after the store in `b`.
            let ex_succs = ir.block(b).ex_succs.clone();
            for h in ex_succs {
                if idom[h.index()].is_some() && has_phi.insert(h) {
                    let start_pc = ir.block(h).start_pc;
                    let phi = ir.alloc_value(
                        JType::Unknown,
                        ValueOp::Phi {
                            block: h,
                            inputs: Vec::new(),
                            slot_hint: Some(slot),
                        },
                        Some(start_pc),
                    );
                    ir.val_mut(phi).slot_hint = Some(slot);
                    ir.block_mut(h).phis.push(phi);
                    local_phis[h.index()].push((slot, phi));
                    if !def_blocks.contains(&h) {
                        worklist.push_back(h);
                    }
                }
            }
        }
    }

    // Build mapping from ValueId -> values created in each block (or rewrite LoadSlot in-place during DFS).
    // Because every LoadSlot is only used within the block where it was created (or via stack Phis wired from that block),
    // we track LoadSlots created in each block by scanning operands in execution order!
    // Actually, even better: record which ValueId's are `LoadSlot` in each block via statement/operand discovery,
    // OR remember the exact order of `ValueId`s allocated in each block (since blocks were lifted sequentially!).
    // WAIT: We know every `ValueOp::LoadSlot { slot }` was created inside a specific block during lifting,
    // and `StoreSlot` statements sit in `bb.stmts`!
    // What if a pure `LoadSlot` was used inside an expression WITHOUT a statement of its own (e.g. `iload 1; iload 2; iadd; istore 3`)?
    // Its `ValueId` is strictly smaller than the `StoreSlot` that follows it in the same block!
    // So if we track `current_def[slot]` as we walk `bb.stmts` + `bb.terminator` in order,
    // every `LoadSlot` reachable from `stmt[k]` before `stmt[k]` executes sees the reaching def BEFORE `stmt[k]`'s store!
    let mut stacks: HashMap<u16, Vec<ValueId>> = HashMap::new();
    for &(slot, val) in param_slot_values {
        stacks.entry(slot).or_default().push(val);
    }

    let mut visited_vals = vec![false; ir.values.len()];
    let mut replacements: HashMap<ValueId, ValueId> = HashMap::new();

    rename_block(
        ir,
        ir.entry,
        &dom_children,
        &local_phis,
        block_load_events,
        &mut stacks,
        &mut visited_vals,
        &mut replacements,
    );

    // Apply all LoadSlot -> reaching ValueId replacements in one clean pass!
    if !replacements.is_empty() {
        let map = replacements;
        let resolve = |mut v: ValueId, map: &HashMap<ValueId, ValueId>| -> ValueId {
            let mut guard = 0;
            while let Some(&next) = map.get(&v) {
                if next == v || guard > 64 {
                    break;
                }
                v = next;
                guard += 1;
            }
            v
        };
        for v in &mut ir.values {
            remap_op(&mut v.op, &map, resolve);
        }
        for s in &mut ir.stmts {
            remap_stmt(&mut s.stmt, &map, resolve);
        }
        for b in &mut ir.blocks {
            remap_term(&mut b.terminator, &map, resolve);
        }
    }
}

fn resolve_load_slots_in_expr(
    ir: &MethodIr,
    v: ValueId,
    stacks: &HashMap<u16, Vec<ValueId>>,
    visited: &mut [bool],
    replacements: &mut HashMap<ValueId, ValueId>,
) {
    if visited[v.index()] {
        return;
    }
    visited[v.index()] = true;
    match &ir.val(v).op {
        ValueOp::LoadSlot { slot } => {
            if let Some(def) = stacks.get(slot).and_then(|st| st.last().copied()) {
                replacements.insert(v, def);
            }
        }
        ValueOp::Phi { .. } => {}
        op => {
            for child in MethodIr::value_operands(op) {
                resolve_load_slots_in_expr(ir, child, stacks, visited, replacements);
            }
        }
    }
}

fn rename_block(
    ir: &mut MethodIr,
    block: BlockId,
    dom_children: &[Vec<BlockId>],
    local_phis: &[Vec<(u16, ValueId)>],
    block_load_events: &[Vec<(usize, ValueId, u16)>],
    stacks: &mut HashMap<u16, Vec<ValueId>>,
    visited_vals: &mut [bool],
    replacements: &mut HashMap<ValueId, ValueId>,
) {
    let mut pushed_slots: Vec<u16> = Vec::new();

    // 1. Push local-slot Phis defined at entry of `block`.
    for &(slot, phi_id) in &local_phis[block.index()] {
        stacks.entry(slot).or_default().push(phi_id);
        pushed_slots.push(slot);
    }

    // Snapshot entry defs for exception-edge Phi propagation.
    let ex_succs = ir.block(block).ex_succs.clone();
    let mut ex_slot_defs: HashMap<u16, Vec<ValueId>> = HashMap::new();
    if !ex_succs.is_empty() {
        for (&slot, st) in stacks.iter() {
            if let Some(&top) = st.last() {
                ex_slot_defs.entry(slot).or_default().push(top);
            }
        }
    }

    // 2. Walk statements in execution order: resolve exact-position `load_events` BEFORE each
    //    statement so stack-buffered loads (like `arr[j++] = x`) capture the pre-store SSA def!
    let load_events = block_load_events
        .get(block.index())
        .map(|v| v.as_slice())
        .unwrap_or(&[]);
    let mut ev_cursor = 0usize;
    let stmts = ir.block(block).stmts.clone();
    for (stmt_idx, sid) in stmts.into_iter().enumerate() {
        while ev_cursor < load_events.len() && load_events[ev_cursor].0 <= stmt_idx {
            let (_, lv, lslot) = load_events[ev_cursor];
            if !visited_vals[lv.index()] {
                visited_vals[lv.index()] = true;
                if let Some(def) = stacks.get(&lslot).and_then(|st| st.last().copied()) {
                    replacements.insert(lv, def);
                }
            }
            ev_cursor += 1;
        }
        let stmt_clone = ir.stmt(sid).stmt.clone();
        match stmt_clone {
            Stmt::Eval(v) | Stmt::PutStatic { value: v, .. } | Stmt::MonitorEnter(v) | Stmt::MonitorExit(v) => {
                resolve_load_slots_in_expr(ir, v, stacks, visited_vals, replacements);
            }
            Stmt::PutField { object, value, .. } => {
                resolve_load_slots_in_expr(ir, object, stacks, visited_vals, replacements);
                resolve_load_slots_in_expr(ir, value, stacks, visited_vals, replacements);
            }
            Stmt::ArrayStore {
                array,
                index,
                value,
                ..
            } => {
                resolve_load_slots_in_expr(ir, array, stacks, visited_vals, replacements);
                resolve_load_slots_in_expr(ir, index, stacks, visited_vals, replacements);
                resolve_load_slots_in_expr(ir, value, stacks, visited_vals, replacements);
            }
            Stmt::SuperOrThisInit { args, .. } => {
                for a in args {
                    resolve_load_slots_in_expr(ir, a, stacks, visited_vals, replacements);
                }
            }
            Stmt::StoreSlot { slot, value } => {
                resolve_load_slots_in_expr(ir, value, stacks, visited_vals, replacements);
                // If `value` itself was a `LoadSlot`, prefer its exact-position pre-store
                // resolution recorded in `replacements` (e.g. `int row = i++;`, where `iload i`
                // occurred BEFORE `iinc i, 1` and `istore row` occurred AFTER!).
                let resolved_val = if let ValueOp::LoadSlot { slot: src_slot } = ir.val(value).op {
                    replacements
                        .get(&value)
                        .copied()
                        .or_else(|| stacks.get(&src_slot).and_then(|st| st.last().copied()))
                        .unwrap_or(value)
                } else {
                    value
                };
                stacks.entry(slot).or_default().push(resolved_val);
                pushed_slots.push(slot);
                if !ex_succs.is_empty() {
                    let list = ex_slot_defs.entry(slot).or_default();
                    if !list.contains(&resolved_val) {
                        list.push(resolved_val);
                    }
                }
                // Replace StoreSlot with Nop (keep side-effecting values already pinned by Eval;
                // or if value is pure/local copy inside a try block, keep Eval if needed by ex_succs?
                // Actually, Phis in ex_succs track the value, and De-SSA materializes copies at def!).
                // Wait: what if `x = 1;` is inside a try block (where `1` is a pure Const)?
                // `Const(1)` has NO `Stmt::Eval`, so where would `x = 1;` be emitted inside `try`?!
                // GREAT CATCH!! If `block` has `ex_succs`, or in general to preserve the exact
                // position of `x = 1;` in `try { x = 1; mayThrow(); x = 2; }`, we MUST keep a pinned
                // `Stmt::StoreSlot { slot, value: resolved_val }` (or turn it into `Stmt::Eval` only when
                // `block` has `ex_succs`)!
                if !ex_succs.is_empty() {
                    ir.stmt_mut(sid).stmt = Stmt::StoreSlot {
                        slot,
                        value: resolved_val,
                    };
                } else {
                    ir.stmt_mut(sid).stmt = Stmt::Nop;
                }
            }
            Stmt::AssignVar { value, .. } | Stmt::CompoundAssign { rhs: value, .. } => {
                resolve_load_slots_in_expr(ir, value, stacks, visited_vals, replacements);
            }
            Stmt::IncDec { .. } | Stmt::Nop => {}
        }
    }

    // Flush any remaining loads occurring after the last statement (before terminator/exit stack).
    while ev_cursor < load_events.len() {
        let (_, lv, lslot) = load_events[ev_cursor];
        if !visited_vals[lv.index()] {
            visited_vals[lv.index()] = true;
            if let Some(def) = stacks.get(&lslot).and_then(|st| st.last().copied()) {
                replacements.insert(lv, def);
            }
        }
        ev_cursor += 1;
    }

    // 3. Resolve LoadSlots in block terminator.
    match ir.block(block).terminator.clone() {
        Terminator::CondBranch { cond, .. } => {
            resolve_load_slots_in_expr(ir, cond, stacks, visited_vals, replacements);
        }
        Terminator::Switch { selector, .. } => {
            resolve_load_slots_in_expr(ir, selector, stacks, visited_vals, replacements);
        }
        Terminator::Return(Some(v)) | Terminator::Throw(v) => {
            resolve_load_slots_in_expr(ir, v, stacks, visited_vals, replacements);
        }
        _ => {}
    }

    // Also resolve any LoadSlots passed via stack Phis from `block` to normal successors!
    let succs = ir.block(block).succs.clone();
    for succ in &succs {
        let succ_phis = ir.block(*succ).phis.clone();
        for phi_id in succ_phis {
            let incoming: Vec<ValueId> = match &ir.val(phi_id).op {
                ValueOp::Phi {
                    inputs,
                    slot_hint: None,
                    ..
                } => inputs
                    .iter()
                    .filter(|&&(p, _)| p == block)
                    .map(|&(_, v)| v)
                    .collect(),
                _ => Vec::new(),
            };
            for v in incoming {
                resolve_load_slots_in_expr(ir, v, stacks, visited_vals, replacements);
            }
        }
    }

    // 4. Populate local-slot Phi inputs in normal successors.
    for succ in succs {
        for &(slot, phi_id) in &local_phis[succ.index()] {
            if let Some(&val) = stacks.get(&slot).and_then(|st| st.last()) {
                if let ValueOp::Phi { inputs, .. } = &mut ir.val_mut(phi_id).op {
                    if !inputs.iter().any(|&(p, _)| p == block) {
                        inputs.push((block, val));
                    }
                }
            }
        }
    }

    // 5. Populate local-slot Phi inputs in exception successors with ALL defs reachable in `block`.
    for ex_succ in ex_succs {
        for &(slot, phi_id) in &local_phis[ex_succ.index()] {
            if let Some(defs) = ex_slot_defs.get(&slot) {
                if let ValueOp::Phi { inputs, .. } = &mut ir.val_mut(phi_id).op {
                    for &val in defs {
                        if !inputs.contains(&(block, val)) {
                            inputs.push((block, val));
                        }
                    }
                }
            }
        }
    }

    // 6. Recurse into dominator-tree children.
    for &child in &dom_children[block.index()] {
        rename_block(
            ir,
            child,
            dom_children,
            local_phis,
            block_load_events,
            stacks,
            visited_vals,
            replacements,
        );
    }

    // 7. Pop definitions pushed by this block.
    for slot in pushed_slots.into_iter().rev() {
        if let Some(st) = stacks.get_mut(&slot) {
            st.pop();
        }
    }
}

fn remap_op<F>(op: &mut ValueOp, map: &HashMap<ValueId, ValueId>, resolve: F)
where
    F: Fn(ValueId, &HashMap<ValueId, ValueId>) -> ValueId,
{
    let r = |v: &mut ValueId| *v = resolve(*v, map);
    match op {
        ValueOp::Param { .. }
        | ValueOp::CaughtException { .. }
        | ValueOp::Const(_)
        | ValueOp::Var(_)
        | ValueOp::LoadSlot { .. }
        | ValueOp::GetStatic { .. }
        | ValueOp::New { .. } => {}
        ValueOp::Phi { inputs, .. } => {
            for (_, v) in inputs {
                r(v);
            }
        }
        ValueOp::Unary { operand, .. }
        | ValueOp::Cast { operand, .. }
        | ValueOp::InstanceOf { operand, .. }
        | ValueOp::ArrayLength { array: operand }
        | ValueOp::GetField { object: operand, .. } => r(operand),
        ValueOp::Binary { lhs, rhs, .. } => {
            r(lhs);
            r(rhs);
        }
        ValueOp::ArrayLoad { array, index, .. } => {
            r(array);
            r(index);
        }
        ValueOp::NewObject { args, .. }
        | ValueOp::InvokeDynamic { args, .. }
        | ValueOp::NewArray { counts: args, .. }
        | ValueOp::NewArrayInit { elements: args, .. }
        | ValueOp::StringConcat { parts: args } => {
            for v in args {
                r(v);
            }
        }
        ValueOp::Invoke { receiver, args, .. } => {
            if let Some(rc) = receiver {
                r(rc);
            }
            for v in args {
                r(v);
            }
        }
        ValueOp::Ternary {
            cond,
            then_val,
            else_val,
        } => {
            r(cond);
            r(then_val);
            r(else_val);
        }
    }
}

fn remap_stmt<F>(stmt: &mut Stmt, map: &HashMap<ValueId, ValueId>, resolve: F)
where
    F: Fn(ValueId, &HashMap<ValueId, ValueId>) -> ValueId,
{
    let r = |v: &mut ValueId| *v = resolve(*v, map);
    match stmt {
        Stmt::Eval(v)
        | Stmt::StoreSlot { value: v, .. }
        | Stmt::AssignVar { value: v, .. }
        | Stmt::CompoundAssign { rhs: v, .. }
        | Stmt::PutStatic { value: v, .. }
        | Stmt::MonitorEnter(v)
        | Stmt::MonitorExit(v) => r(v),
        Stmt::PutField { object, value, .. } => {
            r(object);
            r(value);
        }
        Stmt::ArrayStore {
            array,
            index,
            value,
            ..
        } => {
            r(array);
            r(index);
            r(value);
        }
        Stmt::SuperOrThisInit { args, .. } => {
            for v in args {
                r(v);
            }
        }
        Stmt::IncDec { .. } | Stmt::Nop => {}
    }
}

fn remap_term<F>(term: &mut Terminator, map: &HashMap<ValueId, ValueId>, resolve: F)
where
    F: Fn(ValueId, &HashMap<ValueId, ValueId>) -> ValueId,
{
    let r = |v: &mut ValueId| *v = resolve(*v, map);
    match term {
        Terminator::CondBranch { cond, .. } => r(cond),
        Terminator::Switch { selector, .. } => r(selector),
        Terminator::Return(Some(v)) | Terminator::Throw(v) => r(v),
        Terminator::Unreachable | Terminator::Goto(_) | Terminator::Return(None) => {}
    }
}

/// Remove trivial Phis (all non-self inputs equal a single value `v`) and dead Phis (0 uses).
pub fn simplify_trivial_phis(ir: &mut MethodIr) {
    loop {
        let mut changed = false;

        // Pass 1: Collapse trivial Phis (single unique non-self input).
        for bi in 0..ir.blocks.len() {
            let phis = ir.blocks[bi].phis.clone();
            let mut keep = Vec::with_capacity(phis.len());
            for phi_id in phis {
                let unique = match &ir.val(phi_id).op {
                    ValueOp::Phi { inputs, .. } => {
                        let mut uniq: Option<ValueId> = None;
                        let mut trivial = true;
                        for &(_, v) in inputs {
                            if v == phi_id {
                                continue;
                            }
                            match uniq {
                                None => uniq = Some(v),
                                Some(u) if u == v => {}
                                Some(_) => {
                                    trivial = false;
                                    break;
                                }
                            }
                        }
                        if trivial { uniq } else { None }
                    }
                    _ => None,
                };

                if let Some(replacement) = unique {
                    ir.substitute_value(phi_id, replacement);
                    changed = true;
                } else {
                    keep.push(phi_id);
                }
            }
            ir.blocks[bi].phis = keep;
        }

        // Pass 2: Drop Phis that have zero external uses (only self-uses or unused).
        let use_counts = count_value_uses(ir);
        for bi in 0..ir.blocks.len() {
            let before = ir.blocks[bi].phis.len();
            let values = &ir.values;
            ir.blocks[bi].phis.retain(|&phi_id| {
                // Count uses excluding self-references inside this phi
                let self_refs = match &values[phi_id.index()].op {
                    ValueOp::Phi { inputs, .. } => {
                        inputs.iter().filter(|&&(_, v)| v == phi_id).count()
                    }
                    _ => 0,
                };
                use_counts[phi_id.index()] > self_refs
            });
            if ir.blocks[bi].phis.len() != before {
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }
}

/// Count how many times each `ValueId` is referenced across live blocks, statements, phis, and terminators.
pub fn count_value_uses(ir: &MethodIr) -> Vec<usize> {
    let mut counts = vec![0usize; ir.values.len()];
    let mut visited_expr = vec![false; ir.values.len()];

    // Helper: increment direct operands of reachable values
    let mut roots: Vec<ValueId> = Vec::new();
    for bb in &ir.blocks {
        for &phi in &bb.phis {
            if let ValueOp::Phi { inputs, .. } = &ir.val(phi).op {
                for &(_, v) in inputs {
                    counts[v.index()] += 1;
                    roots.push(v);
                }
            }
        }
        for &sid in &bb.stmts {
            match &ir.stmt(sid).stmt {
                Stmt::Eval(v) => {
                    // Eval pins `v`; visit `v`'s children, don't artificially inflate `v`'s use count
                    // unless another expression/statement uses `v`.
                    roots.push(*v);
                }
                Stmt::StoreSlot { value: v, .. }
                | Stmt::AssignVar { value: v, .. }
                | Stmt::CompoundAssign { rhs: v, .. }
                | Stmt::PutStatic { value: v, .. }
                | Stmt::MonitorEnter(v)
                | Stmt::MonitorExit(v) => {
                    counts[v.index()] += 1;
                    roots.push(*v);
                }
                Stmt::PutField { object, value, .. } => {
                    counts[object.index()] += 1;
                    counts[value.index()] += 1;
                    roots.push(*object);
                    roots.push(*value);
                }
                Stmt::ArrayStore {
                    array,
                    index,
                    value,
                    ..
                } => {
                    counts[array.index()] += 1;
                    counts[index.index()] += 1;
                    counts[value.index()] += 1;
                    roots.push(*array);
                    roots.push(*index);
                    roots.push(*value);
                }
                Stmt::SuperOrThisInit { args, .. } => {
                    for &a in args {
                        counts[a.index()] += 1;
                        roots.push(a);
                    }
                }
                Stmt::IncDec { .. } | Stmt::Nop => {}
            }
        }
        match &bb.terminator {
            Terminator::CondBranch { cond, .. } => {
                counts[cond.index()] += 1;
                roots.push(*cond);
            }
            Terminator::Switch { selector, .. } => {
                counts[selector.index()] += 1;
                roots.push(*selector);
            }
            Terminator::Return(Some(v)) | Terminator::Throw(v) => {
                counts[v.index()] += 1;
                roots.push(*v);
            }
            _ => {}
        }
    }

    let mut stack = roots;
    while let Some(v) = stack.pop() {
        if visited_expr[v.index()] {
            continue;
        }
        visited_expr[v.index()] = true;
        if matches!(ir.val(v).op, ValueOp::Phi { .. }) {
            continue;
        }
        for child in MethodIr::value_operands(&ir.val(v).op) {
            counts[child.index()] += 1;
            stack.push(child);
        }
    }

    counts
}
