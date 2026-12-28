//! Structured CFG recovery: converts basic-block CFG into Arena-allocated `Region` tree
//! (`if/else`, `while`, `do-while`, `for`, `switch`, `try-catch`, `synchronized`, labeled breaks,
//! plus a state-machine fallback for irreducible CFGs).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use crate::cfg::{
    compute_dominators, compute_post_dominators, detect_natural_loops, dominates, NaturalLoop,
};
use crate::descriptor::JType;
use crate::ir::{
    BlockId, CatchRegion, Literal, LoopKind, MethodIr, Region, RegionId, Stmt, StmtId,
    SwitchCaseKey, SwitchCaseRegion, Terminator, ValueId, ValueOp, VarId, VarKind,
};
use crate::types::negate_condition;

#[derive(Debug, Clone)]
struct TryGroup {
    id: usize,
    start_pc: u32,
    end_pc: u32,
    try_blocks: BTreeSet<BlockId>,
    /// Ordered `(catch_type, handler_block)` pairs matching JVM exception table priority.
    handlers: Vec<(Option<String>, BlockId)>,
}

#[derive(Debug, Clone)]
struct BreakTarget {
    target: BlockId,
    label: u32,
    used_labeled: bool,
    /// True for `LabeledBlock` targets (Java JLS §14.15 forbids bare `break;` on labeled blocks).
    requires_label: bool,
}

#[derive(Debug, Clone)]
struct ContinueTarget {
    header: BlockId,
    label: u32,
    used_labeled: bool,
}

/// Structure `ir`'s CFG into `ir.regions` and set `ir.root_region`.
pub fn structure_cfg(ir: &mut MethodIr) {
    if ir.blocks.is_empty() {
        let empty = ir.alloc_region(Region::Empty);
        ir.root_region = Some(empty);
        return;
    }

    let idom = compute_dominators(&ir.blocks, ir.entry, false);
    let idom_ex = compute_dominators(&ir.blocks, ir.entry, true);
    let ipdom = compute_post_dominators(&ir.blocks);
    let (loops, reducible) = detect_natural_loops(&ir.blocks, ir.entry, &idom);
    let try_groups = build_try_groups(ir);

    let root = if !reducible && !ir.is_constructor {
        build_state_machine_region(ir)
    } else {
        let max_steps = (ir.blocks.len().max(16)) * 64;
        let num_blocks = ir.blocks.len();
        let mut ctx = Structurer {
            ir,
            idom: &idom,
            idom_ex: &idom_ex,
            ipdom: &ipdom,
            loops: &loops,
            try_groups: &try_groups,
            active_tries: HashSet::new(),
            active_loops: HashSet::new(),
            break_stack: Vec::new(),
            continue_stack: Vec::new(),
            visited_blocks: vec![false; num_blocks],
            next_label: 0,
            used_labels: HashSet::new(),
            steps: 0,
            max_steps,
            recursion_depth: 0,
            bailed_out: false,
        };
        let stop = HashSet::new();
        let r = ctx.structure_from(ctx.ir.entry, &stop, None);
        let used_labels = ctx.used_labels;
        let visited_blocks = ctx.visited_blocks;
        let bailed = ctx.bailed_out
            || has_unvisited_normal_reachable(&ir.blocks, ir.entry, &visited_blocks);

        if bailed {
            if !ir.is_constructor {
                build_state_machine_region(ir)
            } else {
                ir.structure_error =
                    Some("unstructured constructor CFG exceeded structuring limits".to_string());
                strip_unused_labels(ir, r, &used_labels);
                r
            }
        } else {
            strip_unused_labels(ir, r, &used_labels);
            r
        }
    };

    // Region-level sugar: flatten adjacent blocks, recover `synchronized`, strip trailing `continue`,
    // recover `do-while`, `for`, `for-each`, `String switch`, `try-with-resources`, `finally`,
    // deduplicate any unrecovered shadowed catch clauses, constructor guards, and prune dead code.
    let root = recover_synchronized_regions(ir, root);
    let root = strip_trailing_loop_continues(ir, root);
    let root = flatten_adjacent_blocks(ir, root);
    let root = recover_for_and_dowhile_loops(ir, root);
    let root = recover_foreach_loops(ir, root);
    let root = recover_string_switches(ir, root);
    let root = prune_unreachable_and_empty(ir, root);
    let root = flatten_adjacent_blocks(ir, root);
    let root = recover_try_with_resources(ir, root);
    let root = recover_simple_finally(ir, root);
    let root = dedup_shadowed_catch_clauses(ir, root);
    let root = unwrap_ctor_super_guard(ir, root);
    let root = prune_unreachable_and_empty(ir, root);
    ir.root_region = Some(root);
}

fn build_try_groups(ir: &MethodIr) -> Vec<TryGroup> {
    // Step 1: Merge exception table rows that represent the SAME logical `(catch_type, handler_block)`
    // split across either:
    //  (a) a `try` body split around an inlined early-return `finally` block, OR
    //  (b) a `finally` (`catch any`) covering both the `try` body AND its sibling `catch` handlers!
    // Doing this BEFORE grouping handlers with identical `try_blocks` ensures an outer `finally`
    // covering `T ∪ H1 ∪ H2` becomes an OUTER `TryGroup` wrapping the inner `(T, [H1, H2])`,
    // instead of being flattened into the same `try` as `H1`/`H2`!
    struct HandlerRange {
        catch_type: Option<String>,
        handler_block: BlockId,
        start_pc: u32,
        end_pc: u32,
        try_blocks: BTreeSet<BlockId>,
    }

    // Collect all handler blocks triggered by each try block so we know which blocks belong to
    // catch handlers of an overlapping try.
    let mut all_handler_entries: HashSet<BlockId> = HashSet::new();
    for eh in &ir.exception_handlers {
        all_handler_entries.insert(eh.handler_block);
    }

    let mut per_handler: Vec<HandlerRange> = Vec::new();
    for eh in &ir.exception_handlers {
        let tb_set: BTreeSet<BlockId> = eh.try_blocks.iter().copied().collect();
        if tb_set.is_empty() {
            continue;
        }
        // Check if an existing range with the exact same `(catch_type, handler_block)` should merge this row.
        let merge_idx = per_handler.iter().position(|hr| {
            if hr.catch_type != eh.catch_type || hr.handler_block != eh.handler_block {
                return false;
            }
            // Merge if `catch_type` is `None` (catch-all / finally) OR if any block in `tb_set`
            // overlaps `hr.try_blocks` OR starts at a handler entry OR shares a handler set!
            if hr.catch_type.is_none() {
                return true;
            }
            if !hr.try_blocks.is_disjoint(&tb_set) {
                return true;
            }
            // Split try fragment (e.g. javac splitting try around early-return finally):
            // merge if no unrelated handler entry appears strictly between them? Check same handler list below too.
            true
        });
        if let Some(idx) = merge_idx {
            per_handler[idx].start_pc = per_handler[idx].start_pc.min(eh.start_pc);
            per_handler[idx].end_pc = per_handler[idx].end_pc.max(eh.end_pc);
            per_handler[idx].try_blocks.extend(tb_set);
        } else {
            per_handler.push(HandlerRange {
                catch_type: eh.catch_type.clone(),
                handler_block: eh.handler_block,
                start_pc: eh.start_pc,
                end_pc: eh.end_pc,
                try_blocks: tb_set,
            });
        }
    }

    // Step 2: Group merged handler ranges that protect the EXACT SAME block set into a `TryGroup`.
    let mut merged: Vec<TryGroup> = Vec::new();
    for hr in per_handler {
        if let Some(existing) = merged.iter_mut().find(|g| g.try_blocks == hr.try_blocks) {
            if !existing
                .handlers
                .iter()
                .any(|(ct, hb)| ct == &hr.catch_type && *hb == hr.handler_block)
            {
                existing.handlers.push((hr.catch_type, hr.handler_block));
            }
        } else {
            let id = merged.len();
            merged.push(TryGroup {
                id,
                start_pc: hr.start_pc,
                end_pc: hr.end_pc,
                try_blocks: hr.try_blocks,
                handlers: vec![(hr.catch_type, hr.handler_block)],
            });
        }
    }

    // Absorb javac's try-exit trampoline blocks: a 0-statement `Goto(C)` block placed at `end_pc`
    // whose ONLY predecessors are inside `tg.try_blocks` (never entered from catch handlers or outside).
    for g in &mut merged {
        let handler_entries: HashSet<BlockId> = g.handlers.iter().map(|&(_, hb)| hb).collect();
        let mut changed = true;
        while changed {
            changed = false;
            let mut to_add = Vec::new();
            for &tb in &g.try_blocks {
                for &s in &ir.block(tb).succs {
                    if g.try_blocks.contains(&s) || handler_entries.contains(&s) {
                        continue;
                    }
                    let sb = ir.block(s);
                    let empty_stmts = sb
                        .stmts
                        .iter()
                        .all(|&sid| matches!(ir.stmt(sid).stmt, Stmt::Nop));
                    let all_preds_in_try = !sb.preds.is_empty()
                        && sb.preds.iter().all(|p| g.try_blocks.contains(p));
                    if empty_stmts
                        && all_preds_in_try
                        && matches!(sb.terminator, Terminator::Goto(_))
                        && !to_add.contains(&s)
                    {
                        to_add.push(s);
                    }
                }
            }
            for s in to_add {
                g.try_blocks.insert(s);
                changed = true;
            }
        }
    }

    // Step 3: If an outer `TryGroup` protects both an inner `TryGroup` AND the inner's catch
    // handler blocks, ensure the outer's `try_blocks` transitively includes the inner catch
    // handler's non-exiting blocks (so inner catch bodies fit strictly inside outer `scope_blocks`!).
    let snap_groups: Vec<(BTreeSet<BlockId>, Vec<BlockId>)> = merged
        .iter()
        .map(|g| {
            (
                g.try_blocks.clone(),
                g.handlers.iter().map(|&(_, hb)| hb).collect(),
            )
        })
        .collect();
    for g in &mut merged {
        let own_handlers: HashSet<BlockId> = g.handlers.iter().map(|&(_, hb)| hb).collect();
        for (inner_tb, inner_hbs) in &snap_groups {
            if inner_tb.len() < g.try_blocks.len()
                && inner_tb.iter().all(|b| g.try_blocks.contains(b))
                && inner_hbs.iter().any(|hb| g.try_blocks.contains(hb))
            {
                for &hb in inner_hbs {
                    if !own_handlers.contains(&hb) {
                        g.try_blocks.insert(hb);
                    }
                }
            }
        }
    }

    let _ = all_handler_entries;

    // Deduplicate shadowed catch clauses within each TryGroup, while preserving a trailing
    // catch-all (`None`) targeting a DISTINCT handler block after `catch (Throwable)` so
    // `recover_simple_finally` can recover `try { ... } catch (Throwable) {} finally { ... }`
    // (where javac omits the empty catch handler from the catch-all's protected range).
    // Any unrecovered shadowed clauses are pruned afterward by `dedup_shadowed_catch_clauses`.
    for g in &mut merged {
        let mut seen_types: HashSet<String> = HashSet::new();
        let mut seen_throwable_hb: Option<BlockId> = None;
        let mut seen_catch_all = false;
        g.handlers.retain(|(ct, hb)| {
            if seen_catch_all {
                return false;
            }
            match ct.as_deref() {
                None => {
                    if seen_throwable_hb == Some(*hb) {
                        return false;
                    }
                    seen_catch_all = true;
                    true
                }
                Some("java/lang/Throwable") => {
                    if seen_throwable_hb.is_some() {
                        return false;
                    }
                    seen_throwable_hb = Some(*hb);
                    true
                }
                Some(t) => {
                    if seen_throwable_hb.is_some() {
                        return false;
                    }
                    seen_types.insert(t.to_string())
                }
            }
        });
    }

    // Sort outer tries before inner tries when they share start_pc (larger block set first).
    merged.sort_by(|a, b| {
        a.start_pc
            .cmp(&b.start_pc)
            .then_with(|| b.try_blocks.len().cmp(&a.try_blocks.len()))
            .then_with(|| b.end_pc.cmp(&a.end_pc))
    });
    for (i, g) in merged.iter_mut().enumerate() {
        g.id = i;
    }
    merged
}

struct Structurer<'a> {
    ir: &'a mut MethodIr,
    idom: &'a [Option<BlockId>],
    idom_ex: &'a [Option<BlockId>],
    ipdom: &'a [Option<BlockId>],
    loops: &'a BTreeMap<BlockId, NaturalLoop>,
    try_groups: &'a [TryGroup],
    active_tries: HashSet<usize>,
    active_loops: HashSet<BlockId>,
    break_stack: Vec<BreakTarget>,
    continue_stack: Vec<ContinueTarget>,
    visited_blocks: Vec<bool>,
    next_label: u32,
    used_labels: HashSet<u32>,
    steps: usize,
    max_steps: usize,
    recursion_depth: usize,
    bailed_out: bool,
}

impl<'a> Structurer<'a> {
    fn alloc_label(&mut self) -> u32 {
        let l = self.next_label;
        self.next_label += 1;
        l
    }

    fn live_block_stmts(&self, b: BlockId) -> Vec<StmtId> {
        self.ir
            .block(b)
            .stmts
            .iter()
            .copied()
            .filter(|&sid| !matches!(self.ir.stmt(sid).stmt, Stmt::Nop))
            .collect()
    }

    fn edge_copy_stmts(&self, from: BlockId, to: BlockId) -> Vec<StmtId> {
        for (succ, stmts) in &self.ir.block(from).edge_copies {
            if *succ == to {
                return stmts
                    .iter()
                    .copied()
                    .filter(|&sid| !matches!(self.ir.stmt(sid).stmt, Stmt::Nop))
                    .collect();
            }
        }
        Vec::new()
    }

    fn make_seq(&mut self, mut items: Vec<RegionId>) -> RegionId {
        // Flatten nested Seqs and drop Empty regions.
        let mut flat = Vec::with_capacity(items.len());
        for rid in items.drain(..) {
            match self.ir.region(rid).clone() {
                Region::Empty => {}
                Region::Seq(sub) => flat.extend(sub),
                _ => flat.push(rid),
            }
        }
        match flat.len() {
            0 => self.ir.alloc_region(Region::Empty),
            1 => flat[0],
            _ => self.ir.alloc_region(Region::Seq(flat)),
        }
    }

    /// Check if jumping to `target` should emit `continue` to an active loop.
    fn match_continue(&mut self, target: BlockId) -> Option<RegionId> {
        let pos = self
            .continue_stack
            .iter()
            .rposition(|c| c.header == target)?;
        let is_innermost = pos + 1 == self.continue_stack.len();
        let label = if is_innermost {
            None
        } else {
            let l = self.continue_stack[pos].label;
            self.continue_stack[pos].used_labeled = true;
            self.used_labels.insert(l);
            Some(l)
        };
        Some(self.ir.alloc_region(Region::Continue(label)))
    }

    /// Check if jumping to `target` should emit `break` to an active loop/switch/labeled block.
    fn match_break(&mut self, target: BlockId) -> Option<RegionId> {
        let pos = self.break_stack.iter().rposition(|b| b.target == target)?;
        let is_innermost = pos + 1 == self.break_stack.len();
        let label = if is_innermost && !self.break_stack[pos].requires_label {
            None
        } else {
            let l = self.break_stack[pos].label;
            self.break_stack[pos].used_labeled = true;
            self.used_labels.insert(l);
            Some(l)
        };
        Some(self.ir.alloc_region(Region::Break(label)))
    }

    /// Emit edge copies on `from -> target` followed by structuring `target` (or break/continue/stop).
    fn transition(
        &mut self,
        from: BlockId,
        target: BlockId,
        stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> RegionId {
        let copies = self.edge_copy_stmts(from, target);
        let mut parts = Vec::new();
        if !copies.is_empty() {
            parts.push(self.ir.alloc_region(Region::Block { stmts: copies }));
        }

        // Check active loop/switch `continue` and `break` BEFORE `stop.contains` so exiting a
        // loop whose exit block coincides with an outer `try`/`if` stop block ALWAYS emits `break;`!
        if let Some(cont_r) = self.match_continue(target) {
            parts.push(cont_r);
            return self.make_seq(parts);
        }
        if let Some(brk_r) = self.match_break(target) {
            parts.push(brk_r);
            return self.make_seq(parts);
        }
        if stop.contains(&target) {
            return self.make_seq(parts);
        }
        if let Some(allowed) = scope_blocks {
            if !allowed.contains(&target) {
                // Target exits the current scope (e.g., an inlined early-return `finally` block
                // outside a `try` range) without hitting `stop`/break/continue: emit it cleanly!
                let next_r = self.structure_from(target, stop, None);
                parts.push(next_r);
                return self.make_seq(parts);
            }
        }

        let next_r = self.structure_from(target, stop, scope_blocks);
        parts.push(next_r);
        self.make_seq(parts)
    }

    fn structure_from(
        &mut self,
        mut curr: BlockId,
        stop: &HashSet<BlockId>,
        mut scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> RegionId {
        const MAX_STRUCT_DEPTH: usize = 192;
        if self.recursion_depth >= MAX_STRUCT_DEPTH {
            self.bailed_out = true;
            return self.ir.alloc_region(Region::Empty);
        }
        self.recursion_depth += 1;
        let mut seq: Vec<RegionId> = Vec::new();
        let mut visited_linear: HashSet<BlockId> = HashSet::new();

        loop {
            if stop.contains(&curr) {
                break;
            }
            if let Some(allowed) = scope_blocks {
                if !allowed.contains(&curr) {
                    // Target exited the current try/loop scope without hitting `stop`,
                    // `continue_stack`, or `break_stack` (e.g., a loop-exit trampoline,
                    // early `return`/`throw` outside `NaturalLoop.body`, or inlined
                    // early-return `finally` block outside `try_blocks`): clear
                    // `scope_blocks` and emit it cleanly instead of silently dropping it.
                    scope_blocks = None;
                }
            }
            self.steps += 1;
            if self.steps > self.max_steps {
                self.bailed_out = true;
                break;
            }

            // 1. Check if `curr` enters an inactive TryGroup!
            // If `curr` is ALSO an inactive natural loop header, decide nesting order cleanly:
            //   - `while (...) { try { ... } catch (...) { continue; } }` -> handler is in `lp.body`
            //     (or `lp.body` isn't fully covered by `tg.try_blocks`) => enter LOOP first!
            //   - `try { while (...) { ... } } catch (...) { ... }` -> entire `lp.body` is inside
            //     `tg.try_blocks` and handlers are outside `lp.body` => enter TRY first!
            if let Some(tg_idx) = self.find_entering_try(curr, scope_blocks) {
                let enter_loop_first =
                    if self.loops.contains_key(&curr) && !self.active_loops.contains(&curr) {
                        let lp = &self.loops[&curr];
                        let tg = &self.try_groups[tg_idx];
                        let handler_in_loop =
                            tg.handlers.iter().any(|&(_, hb)| lp.body.contains(&hb));
                        handler_in_loop || !lp.body.iter().all(|b| tg.try_blocks.contains(b))
                    } else {
                        false
                    };
                if !enter_loop_first {
                    let (try_region, next_opt) =
                        self.structure_try_group(tg_idx, curr, stop, scope_blocks);
                    seq.push(try_region);
                    match next_opt {
                        Some(next_b) => {
                            if let Some(cont_r) = self.match_continue(next_b) {
                                seq.push(cont_r);
                                break;
                            }
                            if let Some(brk_r) = self.match_break(next_b) {
                                seq.push(brk_r);
                                break;
                            }
                            if stop.contains(&next_b) {
                                break;
                            }
                            curr = next_b;
                            continue;
                        }
                        None => break,
                    }
                }
            }

            // 2. Check if `curr` is an inactive natural loop header!
            if self.loops.contains_key(&curr) && !self.active_loops.contains(&curr) {
                let (loop_region, next_opt) = self.structure_loop(curr, stop, scope_blocks);
                seq.push(loop_region);
                match next_opt {
                    Some(next_b) => {
                        if let Some(cont_r) = self.match_continue(next_b) {
                            seq.push(cont_r);
                            break;
                        }
                        if let Some(brk_r) = self.match_break(next_b) {
                            seq.push(brk_r);
                            break;
                        }
                        if stop.contains(&next_b) {
                            break;
                        }
                        curr = next_b;
                        continue;
                    }
                    None => break,
                }
            }

            // Cycle guard against unstructured back-edges
            if !visited_linear.insert(curr) {
                if let Some(cont_r) = self.match_continue(curr) {
                    seq.push(cont_r);
                } else {
                    self.bailed_out = true;
                }
                break;
            }

            // 3. Emit `curr`'s straight-line statements.
            self.visited_blocks[curr.index()] = true;
            let stmts = self.live_block_stmts(curr);
            if !stmts.is_empty() {
                seq.push(self.ir.alloc_region(Region::Block { stmts }));
            }

            // 4. Process `curr`'s terminator.
            match self.ir.block(curr).terminator.clone() {
                Terminator::Unreachable => break,
                Terminator::Return(val) => {
                    seq.push(self.ir.alloc_region(Region::Return(val)));
                    break;
                }
                Terminator::Throw(ex) => {
                    seq.push(self.ir.alloc_region(Region::Throw(ex)));
                    break;
                }
                Terminator::Goto(target) => {
                    let copies = self.edge_copy_stmts(curr, target);
                    if !copies.is_empty() {
                        seq.push(self.ir.alloc_region(Region::Block { stmts: copies }));
                    }
                    if let Some(cont_r) = self.match_continue(target) {
                        seq.push(cont_r);
                        break;
                    }
                    if let Some(brk_r) = self.match_break(target) {
                        seq.push(brk_r);
                        break;
                    }
                    if stop.contains(&target) {
                        break;
                    }
                    if let Some(allowed) = scope_blocks {
                        if !allowed.contains(&target) {
                            scope_blocks = None;
                        }
                    }
                    curr = target;
                }
                Terminator::CondBranch {
                    cond,
                    true_bb,
                    false_bb,
                } => {
                    let (if_region, next_opt) =
                        self.structure_branch(curr, cond, true_bb, false_bb, stop, scope_blocks);
                    seq.push(if_region);
                    match next_opt {
                        Some(next_b) => {
                            if let Some(cont_r) = self.match_continue(next_b) {
                                seq.push(cont_r);
                                break;
                            }
                            if let Some(brk_r) = self.match_break(next_b) {
                                seq.push(brk_r);
                                break;
                            }
                            if stop.contains(&next_b) {
                                break;
                            }
                            curr = next_b;
                        }
                        None => break,
                    }
                }
                Terminator::Switch {
                    selector,
                    cases,
                    default_bb,
                } => {
                    let (sw_region, next_opt) =
                        self.structure_switch(curr, selector, cases, default_bb, stop, scope_blocks);
                    seq.push(sw_region);
                    match next_opt {
                        Some(next_b) => {
                            if let Some(cont_r) = self.match_continue(next_b) {
                                seq.push(cont_r);
                                break;
                            }
                            if let Some(brk_r) = self.match_break(next_b) {
                                seq.push(brk_r);
                                break;
                            }
                            if stop.contains(&next_b) {
                                break;
                            }
                            curr = next_b;
                        }
                        None => break,
                    }
                }
            }
        }

        self.recursion_depth -= 1;
        self.make_seq(seq)
    }

    fn find_entering_try(
        &self,
        curr: BlockId,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> Option<usize> {
        let curr_pc = self.ir.block(curr).start_pc;
        for tg in self.try_groups {
            if self.active_tries.contains(&tg.id) {
                continue;
            }
            if !tg.try_blocks.contains(&curr) {
                continue;
            }
            // Only enter a try group at its start_pc (or earliest entry block inside it)
            if curr_pc != tg.start_pc {
                let min_pc = tg
                    .try_blocks
                    .iter()
                    .map(|&b| self.ir.block(b).start_pc)
                    .min()
                    .unwrap_or(u32::MAX);
                if curr_pc != min_pc {
                    continue;
                }
            }
            // If we are inside an enclosing scope_blocks (e.g. an outer try or loop), ensure this try
            // fits within it. Note: inside a loop (`NaturalLoop.body`), early `return`/`throw` blocks
            // inside a `try` cannot reach the loop back-edge and therefore aren't in `NaturalLoop.body`,
            // so blocks outside `allowed` that strictly terminate via `return`/`throw` are permitted!
            if let Some(allowed) = scope_blocks {
                let fits = tg.try_blocks.iter().all(|&b| {
                    allowed.contains(&b) || self.block_always_returns_or_throws(b, &HashSet::new())
                });
                if !fits {
                    continue;
                }
            }
            return Some(tg.id);
        }
        None
    }

    fn block_always_returns_or_throws(&self, start: BlockId, stop: &HashSet<BlockId>) -> bool {
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        let mut steps = 0usize;
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            steps += 1;
            if steps > 32 || stop.contains(&u) {
                return false;
            }
            match &self.ir.block(u).terminator {
                Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable => {}
                Terminator::Goto(t) => stack.push(*t),
                Terminator::CondBranch {
                    true_bb, false_bb, ..
                } => {
                    stack.push(*true_bb);
                    stack.push(*false_bb);
                }
                Terminator::Switch {
                    cases, default_bb, ..
                } => {
                    stack.push(*default_bb);
                    for &(_, t) in cases {
                        stack.push(t);
                    }
                }
            }
        }
        true
    }

    fn structure_try_group(
        &mut self,
        tg_idx: usize,
        entry: BlockId,
        outer_stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> (RegionId, Option<BlockId>) {
        let tg = self.try_groups[tg_idx].clone();
        self.active_tries.insert(tg.id);

        let handler_entries: HashSet<BlockId> = tg.handlers.iter().map(|&(_, hb)| hb).collect();

        // Find follow block: normal exit target outside `tg.try_blocks`, not a handler, not in outer_stop/break/continue.
        let is_outer_control = |b: BlockId| -> bool {
            outer_stop.contains(&b)
                || self.continue_stack.iter().any(|c| c.header == b)
                || self.break_stack.iter().any(|bk| bk.target == b)
        };

        let mut try_exits: Vec<BlockId> = Vec::new();
        let mut out_of_scope_try_exits: Vec<BlockId> = Vec::new();
        for &tb in &tg.try_blocks {
            for &s in &self.ir.block(tb).succs {
                if !tg.try_blocks.contains(&s)
                    && !handler_entries.contains(&s)
                    && !is_outer_control(s)
                {
                    if scope_blocks.map_or(true, |a| a.contains(&s)) {
                        if !try_exits.contains(&s) {
                            try_exits.push(s);
                        }
                    } else if !out_of_scope_try_exits.contains(&s) {
                        out_of_scope_try_exits.push(s);
                    }
                }
            }
        }
        out_of_scope_try_exits.sort_by_key(|&b| self.ir.block(b).start_pc);

        // Also check post-handler merge points reachable from DISTINCT catch handler blocks
        // (deduplicating handlers that share the same handler_block, e.g. multi-catch `IOException | ClassNotFoundException`).
        let mut unique_handler_blocks: Vec<BlockId> = Vec::new();
        for &(_, hb) in &tg.handlers {
            if !unique_handler_blocks.contains(&hb) {
                unique_handler_blocks.push(hb);
            }
        }
        let mut handler_reachable_counts: HashMap<BlockId, usize> = HashMap::new();
        for &hb in &unique_handler_blocks {
            let mut seen = HashSet::new();
            let mut stack = vec![hb];
            while let Some(u) = stack.pop() {
                if !seen.insert(u) || is_outer_control(u) || tg.try_blocks.contains(&u) {
                    continue;
                }
                if u != hb && !handler_entries.contains(&u) {
                    *handler_reachable_counts.entry(u).or_insert(0) += 1;
                }
                for &s in &self.ir.block(u).succs {
                    if !is_outer_control(s) && !tg.try_blocks.contains(&s) {
                        stack.push(s);
                    }
                }
            }
        }

        // Pick best follow block:
        // 1. Prefer a try_exit that is also reached by catch handlers (classic try/catch merge!)
        // 2. Else prefer a try_exit that does NOT solely lead to early return/throw (avoid picking
        //    an inlined early-return `finally` block like JDK 8 try-with-resources close+return!)
        // 3. Else earliest try_exit by start_pc
        // 4. Else if try always returns/throws and multiple handlers converge at a common block, use that block
        try_exits.sort_by_key(|&b| self.ir.block(b).start_pc);
        let always_returns_or_throws = |start: BlockId| -> bool {
            let mut seen = HashSet::new();
            let mut stack = vec![start];
            let mut steps = 0usize;
            while let Some(u) = stack.pop() {
                if !seen.insert(u) {
                    continue;
                }
                steps += 1;
                if steps > 32 || outer_stop.contains(&u) {
                    return false;
                }
                match &self.ir.block(u).terminator {
                    Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable => {}
                    Terminator::Goto(t) => stack.push(*t),
                    Terminator::CondBranch {
                        true_bb, false_bb, ..
                    } => {
                        stack.push(*true_bb);
                        stack.push(*false_bb);
                    }
                    Terminator::Switch {
                        cases, default_bb, ..
                    } => {
                        stack.push(*default_bb);
                        for &(_, t) in cases {
                            stack.push(t);
                        }
                    }
                }
            }
            true
        };
        let follow = try_exits
            .iter()
            .copied()
            .find(|b| handler_reachable_counts.contains_key(b))
            .or_else(|| try_exits.iter().copied().find(|&b| !always_returns_or_throws(b)))
            .or_else(|| {
                if unique_handler_blocks.len() >= 2 {
                    handler_reachable_counts
                        .iter()
                        .filter(|&(&b, &cnt)| cnt >= 2 && !always_returns_or_throws(b))
                        .map(|(&b, _)| b)
                        .min_by_key(|&b| self.ir.block(b).start_pc)
                } else {
                    None
                }
            })
            .or_else(|| try_exits.first().copied())
            .or_else(|| {
                // If an inner `try/catch` inside a loop exits to a common post-try block outside
                // `NaturalLoop.body` (e.g. `try { ... } catch { ... } return riskyPost();`), keep
                // that shared exit OUTSIDE the `try` so exceptions thrown by it aren't wrongly caught!
                out_of_scope_try_exits
                    .iter()
                    .copied()
                    .find(|b| handler_reachable_counts.contains_key(b))
            });

        let mut try_stop = outer_stop.clone();
        if let Some(f) = follow {
            try_stop.insert(f);
        }
        // Structure try body strictly within `tg.try_blocks`!
        let try_body = self.structure_from(entry, &try_stop, Some(&tg.try_blocks));

        // Structure each catch handler, stopping at `follow` (and outer_stop).
        let mut catch_stop = outer_stop.clone();
        if let Some(f) = follow {
            catch_stop.insert(f);
        }
        let mut catches = Vec::with_capacity(tg.handlers.len());
        for (catch_type, hb) in &tg.handlers {
            let ex_var = self.find_handler_exception_var(*hb, catch_type.as_deref());
            // A catch handler inside a loop that returns/throws isn't in `NaturalLoop.body`;
            // only restrict it to `scope_blocks` when `scope_blocks` actually contains `*hb`.
            let catch_scope = scope_blocks.filter(|a| a.contains(hb));
            let body = self.structure_from(*hb, &catch_stop, catch_scope);
            catches.push(CatchRegion {
                catch_type: catch_type.clone(),
                exception_var: ex_var,
                body,
            });
        }

        self.active_tries.remove(&tg.id);

        let try_reg = self.ir.alloc_region(Region::TryCatch {
            try_body,
            catches,
            finally_body: None,
        });
        (try_reg, follow)
    }

    fn find_handler_exception_var(&mut self, hb: BlockId, catch_type: Option<&str>) -> VarId {
        find_or_alloc_handler_exception_var(self.ir, hb, catch_type)
    }

    /// Analyze whether normal CFG paths from `start` reach `target`, and whether any normal path
    /// can exit to `outer_stop` (or leave `scope_blocks` without terminating) while avoiding `target`.
    fn analyze_exit_reachability(
        &self,
        start: BlockId,
        target: BlockId,
        outer_stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> (bool, bool) {
        if start == target {
            return (true, false);
        }
        let mut reaches_target = false;
        let mut can_exit_without_target = false;
        let mut seen = HashSet::new();
        let mut stack = vec![start];
        while let Some(u) = stack.pop() {
            if !seen.insert(u) {
                continue;
            }
            if u == target {
                reaches_target = true;
                continue;
            }
            if self.continue_stack.iter().any(|c| c.header == u)
                || self.break_stack.iter().any(|bk| bk.target == u)
            {
                continue;
            }
            if outer_stop.contains(&u) {
                can_exit_without_target = true;
                continue;
            }
            if let Some(allowed) = scope_blocks {
                if !allowed.contains(&u) {
                    if !self.block_always_returns_or_throws(u, outer_stop) {
                        can_exit_without_target = true;
                    }
                    continue;
                }
            }
            for &s in &self.ir.block(u).succs {
                if s == target {
                    reaches_target = true;
                } else {
                    stack.push(s);
                }
            }
        }
        (reaches_target, can_exit_without_target)
    }

    /// Returns true iff every CFG path starting at `start` terminates within a small acyclic
    /// tail via `return`/`throw`/`unreachable`, `break_target`, or an enclosing active
    /// `break_stack`/`continue_stack` target — WITHOUT ever reaching `outer_stop` or entering
    /// any loop or cycle. Such exit tails are safe and clean to emit inline inside a loop body
    /// (e.g., `return x;`, `throw e;`, or a loop-exit trampoline `pos_1 = pos_2; goto loop_exit;`).
    fn loop_exit_tail_always_terminates(
        &self,
        start: BlockId,
        break_target: Option<BlockId>,
        outer_stop: &HashSet<BlockId>,
    ) -> bool {
        // 3-color DFS: 0 = unvisited, 1 = on stack (cycle!), 2 = verified safe.
        let mut color: HashMap<BlockId, u8> = HashMap::new();
        let mut stack: Vec<(BlockId, bool)> = vec![(start, false)];
        let mut steps = 0usize;

        while let Some((u, exiting)) = stack.pop() {
            if exiting {
                color.insert(u, 2);
                continue;
            }
            if Some(u) == break_target {
                continue;
            }
            if self.continue_stack.iter().any(|c| c.header == u)
                || self.break_stack.iter().any(|bk| bk.target == u)
            {
                continue;
            }
            if outer_stop.contains(&u) {
                return false;
            }
            if self.loops.contains_key(&u) {
                return false;
            }
            match color.get(&u).copied().unwrap_or(0) {
                2 => continue,
                1 => return false, // cycle without loop header
                _ => {}
            }
            steps += 1;
            if steps > 32 {
                return false;
            }
            color.insert(u, 1);
            stack.push((u, true));
            match &self.ir.block(u).terminator {
                Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable => {}
                Terminator::Goto(t) => stack.push((*t, false)),
                Terminator::CondBranch {
                    true_bb, false_bb, ..
                } => {
                    stack.push((*true_bb, false));
                    stack.push((*false_bb, false));
                }
                Terminator::Switch {
                    cases, default_bb, ..
                } => {
                    stack.push((*default_bb, false));
                    for &(_, t) in cases {
                        stack.push((t, false));
                    }
                }
            }
        }
        true
    }

    fn is_direct_return_or_throw(&self, b: BlockId) -> bool {
        matches!(
            self.ir.block(b).terminator,
            Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable
        )
    }

    fn structure_loop(
        &mut self,
        header: BlockId,
        outer_stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> (RegionId, Option<BlockId>) {
        let nat = self.loops[&header].clone();
        let loop_body_set: BTreeSet<BlockId> = if let Some(allowed) = scope_blocks {
            nat.body.intersection(allowed).copied().collect()
        } else {
            nat.body.clone()
        };

        // Find all normal exit targets leaving this loop body.
        let mut exits: Vec<BlockId> = Vec::new();
        for &b in &loop_body_set {
            for &s in &self.ir.block(b).succs {
                if !loop_body_set.contains(&s) && !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }

        let is_enclosing_control = |b: BlockId| -> bool {
            self.continue_stack.iter().any(|c| c.header == b)
                || self.break_stack.iter().any(|bk| bk.target == b)
        };
        let is_outer_target = |b: BlockId| -> bool {
            outer_stop.contains(&b) || is_enclosing_control(b)
        };

        // Partition loop exits into:
        //  - in-scope normal exits,
        //  - out-of-scope normal exits (e.g. early-return / finally tail after a loop inside an outer loop/try),
        //  - exits directly targeting `outer_stop`.
        let mut candidate_exits: Vec<BlockId> = exits
            .iter()
            .copied()
            .filter(|&e| !is_outer_target(e) && scope_blocks.map_or(true, |a| a.contains(&e)))
            .collect();
        candidate_exits.sort_by_key(|&b| self.ir.block(b).start_pc);

        let mut out_of_scope_exits: Vec<BlockId> = exits
            .iter()
            .copied()
            .filter(|&e| !is_outer_target(e) && !scope_blocks.map_or(true, |a| a.contains(&e)))
            .collect();
        out_of_scope_exits.sort_by_key(|&b| self.ir.block(b).start_pc);

        let mut stop_exits: Vec<BlockId> = exits
            .iter()
            .copied()
            .filter(|&e| !is_enclosing_control(e) && outer_stop.contains(&e))
            .collect();
        stop_exits.sort_by_key(|&b| self.ir.block(b).start_pc);

        let header_succs = self.ir.block(header).succs.clone();
        let mut latch_succs: Vec<BlockId> = Vec::new();
        for &latch in &nat.latches {
            if loop_body_set.contains(&latch) {
                for &s in &self.ir.block(latch).succs {
                    if !loop_body_set.contains(&s) && !latch_succs.contains(&s) {
                        latch_succs.push(s);
                    }
                }
            }
        }
        let max_loop_pc = loop_body_set
            .iter()
            .map(|&b| self.ir.block(b).start_pc)
            .max()
            .unwrap_or(0);
        let ipdom_header = self.ipdom.get(header.index()).copied().flatten();

        // Pick primary exit from a sorted candidate list:
        // 1. Prefer `ipdom[header]`;
        // 2. Else direct exit from `header` (natural `while (cond)` exit);
        // 3. Else direct exit from a latch placed after `max_loop_pc` (natural `do-while` exit);
        // 4. Else exit placed after `max_loop_pc` that is not a trivial immediate return/throw;
        // 5. Else any exit placed after `max_loop_pc` (preferring post-loop over mid-loop `throw`/`return`);
        // 6. Else exit that is not a trivial immediate return/throw;
        // 7. Else earliest candidate exit by `start_pc`.
        let pick_primary = |cands: &[BlockId]| -> Option<BlockId> {
            ipdom_header
                .filter(|e| cands.contains(e))
                .or_else(|| cands.iter().copied().find(|e| header_succs.contains(e)))
                .or_else(|| {
                    cands.iter().copied().find(|&e| {
                        latch_succs.contains(&e) && self.ir.block(e).start_pc > max_loop_pc
                    })
                })
                .or_else(|| {
                    cands.iter().copied().find(|&e| {
                        self.ir.block(e).start_pc > max_loop_pc
                            && !self.is_direct_return_or_throw(e)
                    })
                })
                .or_else(|| {
                    cands
                        .iter()
                        .copied()
                        .find(|&e| self.ir.block(e).start_pc > max_loop_pc)
                })
                .or_else(|| {
                    cands
                        .iter()
                        .copied()
                        .find(|&e| !self.is_direct_return_or_throw(e))
                })
                .or_else(|| cands.first().copied())
        };

        let mut loop_exit = pick_primary(&candidate_exits);
        let mut break_target = loop_exit;

        // If `ipdom[header]` is directly in `outer_stop` and every other non-enclosing exit
        // strictly terminates into it (e.g. a trampoline `goto ipdom_header` or early return),
        // use `ipdom[header]` directly as `break_target` (with `loop_exit = None`) so no
        // redundant LabeledBlock is needed.
        if let Some(s_ipdom) = ipdom_header.filter(|e| stop_exits.contains(e)) {
            let all_other_terminate = exits
                .iter()
                .copied()
                .filter(|&e| e != s_ipdom && !is_enclosing_control(e))
                .all(|e| self.loop_exit_tail_always_terminates(e, Some(s_ipdom), outer_stop));
            if all_other_terminate {
                break_target = Some(s_ipdom);
                loop_exit = None;
            }
        }

        // If there is no in-scope primary exit:
        // - If an exit directly hits `outer_stop`, register it as `break_target` (`loop_exit = None`,
        //   since the enclosing region emits `outer_stop`).
        // - Otherwise, if an exit leaves `scope_blocks` without hitting `outer_stop` or an enclosing
        //   control target (e.g., an early-return or `finally` tail right after an inner loop),
        //   register it as BOTH `break_target` and `loop_exit` so it is emitted after the loop
        //   rather than silently dropped!
        if break_target.is_none() {
            if let Some(se) = pick_primary(&stop_exits) {
                break_target = Some(se);
            } else if let Some(oe) = pick_primary(&out_of_scope_exits) {
                break_target = Some(oe);
                loop_exit = Some(oe);
            }
        }

        // Check if header can be emitted cleanly as `while (cond)`!
        let header_stmts = self.live_block_stmts(header);
        let while_shape = if header_stmts.is_empty() && !self.find_entering_try(header, Some(&loop_body_set)).is_some() {
            match self.ir.block(header).terminator {
                Terminator::CondBranch {
                    cond,
                    true_bb,
                    false_bb,
                } => {
                    let c_true = self.edge_copy_stmts(header, true_bb);
                    let c_false = self.edge_copy_stmts(header, false_bb);
                    if c_true.is_empty() && c_false.is_empty() {
                        if Some(false_bb) == break_target && loop_body_set.contains(&true_bb) {
                            Some((cond, true_bb))
                        } else if Some(true_bb) == break_target && loop_body_set.contains(&false_bb) {
                            let neg = negate_condition(self.ir, cond);
                            Some((neg, false_bb))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        // Collect secondary exits (multi-exit loops) that need enclosing LabeledBlocks:
        // EVERY exit that isn't `break_target`, isn't already on an enclosing break/continue
        // stack, and does NOT strictly terminate into return/throw/`break_target`/enclosing-control
        // without touching `outer_stop` MUST get a LabeledBlock!
        // Sort non-`outer_stop` exits before `outer_stop` exits so cascading into `outer_stop`
        // produces minimal LabeledBlocks.
        let mut secondary_exits: Vec<BlockId> = exits
            .iter()
            .copied()
            .filter(|&e| {
                Some(e) != break_target
                    && !is_enclosing_control(e)
                    && !self.loop_exit_tail_always_terminates(e, break_target, outer_stop)
            })
            .collect();
        secondary_exits.sort_by_key(|&b| (outer_stop.contains(&b), self.ir.block(b).start_pc));

        let mut sec_labels: Vec<(BlockId, u32)> = Vec::new();
        for &se in &secondary_exits {
            let l = self.alloc_label();
            sec_labels.push((se, l));
            self.break_stack.push(BreakTarget {
                target: se,
                label: l,
                used_labeled: false,
                requires_label: true,
            });
        }

        let loop_label = self.alloc_label();
        self.active_loops.insert(header);
        self.continue_stack.push(ContinueTarget {
            header,
            label: loop_label,
            used_labeled: false,
        });
        // JLS §14.15: EVERY loop shadows bare `break;`, so ALWAYS push a break_stack frame
        // (using a sentinel target when exitless) so breaks to enclosing loops/switches get labeled!
        self.break_stack.push(BreakTarget {
            target: break_target.unwrap_or(BlockId(u32::MAX)),
            label: loop_label,
            used_labeled: false,
            requires_label: false,
        });

        // Soundness invariant: inside a loop body, falling through to `Region::Empty` returns to
        // `header` — NEVER to an `outer_stop` block! Every exit capable of reaching `outer_stop`
        // is already registered on `break_stack` (as `break_target` or a `secondary_exit`), so
        // `inner_stop` MUST be empty to prevent silent non-exiting fallthroughs.
        let inner_stop: HashSet<BlockId> = HashSet::new();

        let (kind, body) = if let Some((cond, body_entry)) = while_shape {
            self.visited_blocks[header.index()] = true;
            let b = if body_entry == header {
                self.ir.alloc_region(Region::Empty)
            } else {
                self.structure_from(body_entry, &inner_stop, Some(&loop_body_set))
            };
            (LoopKind::While { cond }, b)
        } else {
            let b = self.structure_from(header, &inner_stop, Some(&loop_body_set));
            (LoopKind::Infinite, b)
        };

        // Pop loop stacks
        self.break_stack.pop();
        self.continue_stack.pop();
        self.active_loops.remove(&header);

        let mut result_region = self.ir.alloc_region(Region::Loop {
            label: Some(loop_label),
            kind,
            body,
        });

        // Wrap secondary exits in LabeledBlocks if they were actually targeted by a break!
        let mut active_sec_exits: Vec<(BlockId, u32)> = Vec::new();
        for (se, l) in sec_labels.into_iter().rev() {
            let popped = self.break_stack.pop().unwrap();
            if popped.used_labeled || self.used_labels.contains(&l) {
                active_sec_exits.push((se, l));
            }
        }
        active_sec_exits.reverse();

        if active_sec_exits.is_empty() {
            (result_region, loop_exit)
        } else {
            // Wrap each secondary exit in a `LabeledBlock`.
            // Soundness invariant: if the normal exit path `prim` does NOT flow exclusively into
            // `se` (e.g. `prim` reaches `outer_stop` directly while skipping `se`), we MUST prevent
            // `prim` from falling through out of `L_se` into `se` by emitting `break L_done;` to
            // an enclosing `L_done` block that skips `se` cleanly!
            let mut cur_next = loop_exit;
            let mut done_label: Option<u32> = None;
            let mut used_done_label = false;

            for (se, l) in active_sec_exits {
                let mut inside = vec![result_region];
                if let Some(prim) = cur_next {
                    if !outer_stop.contains(&prim) {
                        let prim_scope = scope_blocks.filter(|a| a.contains(&prim));
                        let (reaches_se, exits_without_se) = self
                            .analyze_exit_reachability(prim, se, outer_stop, prim_scope);
                        if reaches_se && !exits_without_se {
                            // Pure cascade: `prim` flows exclusively into `se`, so falling out of
                            // `L_se` directly into `se` is exact.
                            let mut prim_stop = outer_stop.clone();
                            prim_stop.insert(se);
                            let prim_r = self.structure_from(prim, &prim_stop, prim_scope);
                            inside.push(prim_r);
                        } else {
                            // Divergent or mixed exit: paths inside `prim` that target `se` emit
                            // `break L_se;`, while paths falling off `prim` to `outer_stop` must
                            // jump past `se` via `break L_done;`.
                            self.break_stack.push(BreakTarget {
                                target: se,
                                label: l,
                                used_labeled: false,
                                requires_label: true,
                            });
                            let prim_r = self.structure_from(prim, outer_stop, prim_scope);
                            self.break_stack.pop();
                            inside.push(prim_r);
                            if !region_always_exits(self.ir, prim_r) {
                                let dl = *done_label.get_or_insert_with(|| self.alloc_label());
                                used_done_label = true;
                                self.used_labels.insert(dl);
                                inside.push(self.ir.alloc_region(Region::Break(Some(dl))));
                            }
                        }
                    } else if !region_always_exits(self.ir, result_region) {
                        let dl = *done_label.get_or_insert_with(|| self.alloc_label());
                        used_done_label = true;
                        self.used_labels.insert(dl);
                        inside.push(self.ir.alloc_region(Region::Break(Some(dl))));
                    }
                } else if !region_always_exits(self.ir, result_region) {
                    let dl = *done_label.get_or_insert_with(|| self.alloc_label());
                    used_done_label = true;
                    self.used_labels.insert(dl);
                    inside.push(self.ir.alloc_region(Region::Break(Some(dl))));
                }

                let inner_seq = self.make_seq(inside);
                result_region = self.ir.alloc_region(Region::LabeledBlock {
                    label: l,
                    body: inner_seq,
                });
                cur_next = Some(se);
            }

            if used_done_label {
                let dl = done_label.unwrap();
                let mut outer_items = vec![result_region];
                if let Some(last_se) = cur_next {
                    if !outer_stop.contains(&last_se) {
                        let last_scope = scope_blocks.filter(|a| a.contains(&last_se));
                        let last_r = self.structure_from(last_se, outer_stop, last_scope);
                        outer_items.push(last_r);
                    }
                }
                let outer_seq = self.make_seq(outer_items);
                result_region = self.ir.alloc_region(Region::LabeledBlock {
                    label: dl,
                    body: outer_seq,
                });
                cur_next = None;
            }
            (result_region, cur_next)
        }
    }

    fn structure_branch(
        &mut self,
        curr: BlockId,
        cond: ValueId,
        true_bb: BlockId,
        false_bb: BlockId,
        stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> (RegionId, Option<BlockId>) {
        if true_bb == false_bb {
            let r = self.transition(curr, true_bb, stop, scope_blocks);
            return (r, None);
        }

        let is_break_or_continue = |b: BlockId| -> bool {
            self.continue_stack.iter().any(|c| c.header == b)
                || self.break_stack.iter().any(|bk| bk.target == b)
        };

        // Check immediate merge via ipdom[curr], falling back to a sound continuation merge
        // when one or both arms can early-return/throw (e.g. Lombok `equals` diamond chains)
        // so structuring stays O(N) instead of blowing up exponentially into a state machine.
        let raw_merge = self
            .ipdom
            .get(curr.index())
            .copied()
            .flatten()
            .filter(|&m| m != curr && !stop.contains(&m) && scope_blocks.map_or(true, |a| a.contains(&m)))
            .filter(|&m| !is_break_or_continue(m))
            .or_else(|| self.find_continuation_merge(curr, true_bb, false_bb, stop, scope_blocks));

        // Case 1: `false_bb` IS the merge point -> `if (cond) { then }` then continue at `false_bb`!
        if Some(false_bb) == raw_merge && self.edge_copy_stmts(curr, false_bb).is_empty() {
            let mut inner_stop = stop.clone();
            inner_stop.insert(false_bb);
            let then_r = self.transition(curr, true_bb, &inner_stop, scope_blocks);
            let reg = self.ir.alloc_region(Region::If {
                cond,
                then_region: then_r,
                else_region: None,
            });
            return (reg, Some(false_bb));
        }

        // Case 2: `true_bb` IS the merge point -> `if (!cond) { else }` then continue at `true_bb`!
        if Some(true_bb) == raw_merge && self.edge_copy_stmts(curr, true_bb).is_empty() {
            let mut inner_stop = stop.clone();
            inner_stop.insert(true_bb);
            let neg_cond = negate_condition(self.ir, cond);
            let then_r = self.transition(curr, false_bb, &inner_stop, scope_blocks);
            let reg = self.ir.alloc_region(Region::If {
                cond: neg_cond,
                then_region: then_r,
                else_region: None,
            });
            return (reg, Some(true_bb));
        }

        // Case 2b: One branch directly hits `stop` (and is NOT an active loop/switch break or continue!):
        // Wrap the OTHER branch in `if (!cond)` / `if (cond)` so hitting `stop` skips the other branch!
        if stop.contains(&true_bb)
            && !is_break_or_continue(true_bb)
            && !stop.contains(&false_bb)
            && self.edge_copy_stmts(curr, true_bb).is_empty()
        {
            let neg_cond = negate_condition(self.ir, cond);
            let body_r = self.transition(curr, false_bb, stop, scope_blocks);
            let reg = self.ir.alloc_region(Region::If {
                cond: neg_cond,
                then_region: body_r,
                else_region: None,
            });
            return (reg, None);
        }
        if stop.contains(&false_bb)
            && !is_break_or_continue(false_bb)
            && !stop.contains(&true_bb)
            && self.edge_copy_stmts(curr, false_bb).is_empty()
        {
            let body_r = self.transition(curr, true_bb, stop, scope_blocks);
            let reg = self.ir.alloc_region(Region::If {
                cond,
                then_region: body_r,
                else_region: None,
            });
            return (reg, None);
        }

        // Case 3: `true_bb` immediately breaks/continues, `false_bb` continues linearly -> `if (cond) { break/continue; } <false_bb>`!
        if is_break_or_continue(true_bb) && !is_break_or_continue(false_bb) && !stop.contains(&false_bb) {
            let then_r = self.transition(curr, true_bb, stop, scope_blocks);
            let copies_f = self.edge_copy_stmts(curr, false_bb);
            let mut items = vec![self.ir.alloc_region(Region::If {
                cond,
                then_region: then_r,
                else_region: None,
            })];
            if !copies_f.is_empty() {
                items.push(self.ir.alloc_region(Region::Block { stmts: copies_f }));
            }
            return (self.make_seq(items), Some(false_bb));
        }

        // Case 4: `false_bb` immediately breaks/continues, `true_bb` continues linearly -> `if (!cond) { break/continue; } <true_bb>`!
        if is_break_or_continue(false_bb) && !is_break_or_continue(true_bb) && !stop.contains(&true_bb) {
            let neg_cond = negate_condition(self.ir, cond);
            let then_r = self.transition(curr, false_bb, stop, scope_blocks);
            let copies_t = self.edge_copy_stmts(curr, true_bb);
            let mut items = vec![self.ir.alloc_region(Region::If {
                cond: neg_cond,
                then_region: then_r,
                else_region: None,
            })];
            if !copies_t.is_empty() {
                items.push(self.ir.alloc_region(Region::Block { stmts: copies_t }));
            }
            return (self.make_seq(items), Some(true_bb));
        }

        // Case 4b: Early-exit guard flattening when there is no merge point:
        // `if (cond) { return/throw; } <continuation>` instead of deeply nested `else` pyramids!
        if raw_merge.is_none() {
            let is_trivial_leaf = |b: BlockId| {
                matches!(
                    self.ir.block(b).terminator,
                    Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable
                )
            };
            if self.is_small_early_exit_guard(true_bb, stop, scope_blocks)
                && !is_trivial_leaf(false_bb)
                && !stop.contains(&false_bb)
                && !is_break_or_continue(false_bb)
                && scope_blocks.map_or(true, |a| a.contains(&false_bb))
            {
                let then_r = self.transition(curr, true_bb, stop, scope_blocks);
                let copies_f = self.edge_copy_stmts(curr, false_bb);
                let mut items = vec![self.ir.alloc_region(Region::If {
                    cond,
                    then_region: then_r,
                    else_region: None,
                })];
                if !copies_f.is_empty() {
                    items.push(self.ir.alloc_region(Region::Block { stmts: copies_f }));
                }
                return (self.make_seq(items), Some(false_bb));
            }
            if self.is_small_early_exit_guard(false_bb, stop, scope_blocks)
                && !is_trivial_leaf(true_bb)
                && !stop.contains(&true_bb)
                && !is_break_or_continue(true_bb)
                && scope_blocks.map_or(true, |a| a.contains(&true_bb))
            {
                let neg_cond = negate_condition(self.ir, cond);
                let then_r = self.transition(curr, false_bb, stop, scope_blocks);
                let copies_t = self.edge_copy_stmts(curr, true_bb);
                let mut items = vec![self.ir.alloc_region(Region::If {
                    cond: neg_cond,
                    then_region: then_r,
                    else_region: None,
                })];
                if !copies_t.is_empty() {
                    items.push(self.ir.alloc_region(Region::Block { stmts: copies_t }));
                }
                return (self.make_seq(items), Some(true_bb));
            }
        }

        // Case 5: Full `if (cond) { then } else { else }` merging at `raw_merge` (if any).
        let mut inner_stop = stop.clone();
        if let Some(m) = raw_merge {
            inner_stop.insert(m);
        }
        let then_r = self.transition(curr, true_bb, &inner_stop, scope_blocks);
        let else_r = self.transition(curr, false_bb, &inner_stop, scope_blocks);
        let else_opt = if matches!(self.ir.region(else_r), Region::Empty) {
            None
        } else {
            Some(else_r)
        };
        let reg = self.ir.alloc_region(Region::If {
            cond,
            then_region: then_r,
            else_region: else_opt,
        });
        (reg, raw_merge)
    }

    /// Find a sound post-branch continuation merge block `M` when `ipdom[curr]` is `None`
    /// (typically because one or both branch arms can `return`/`throw`, e.g. Lombok `equals()`).
    #[inline(never)]
    fn find_continuation_merge(
        &self,
        curr: BlockId,
        true_bb: BlockId,
        false_bb: BlockId,
        stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> Option<BlockId> {
        let is_break_or_continue = |b: BlockId| -> bool {
            self.continue_stack.iter().any(|c| c.header == b)
                || self.break_stack.iter().any(|bk| bk.target == b)
        };
        let dom_table = if self.idom.get(curr.index()).copied().flatten().is_some() {
            self.idom
        } else {
            self.idom_ex
        };

        let bfs_in_scope = |start: BlockId| -> HashMap<BlockId, usize> {
            let mut dist = HashMap::new();
            let mut q = VecDeque::new();
            if stop.contains(&start)
                || is_break_or_continue(start)
                || scope_blocks.is_some_and(|a| !a.contains(&start))
            {
                return dist;
            }
            dist.insert(start, 0);
            q.push_back(start);
            while let Some(u) = q.pop_front() {
                if dist.len() >= 256 {
                    break;
                }
                let d = dist[&u];
                for &s in &self.ir.block(u).succs {
                    if stop.contains(&s)
                        || is_break_or_continue(s)
                        || scope_blocks.is_some_and(|a| !a.contains(&s))
                    {
                        continue;
                    }
                    if !dist.contains_key(&s) {
                        dist.insert(s, d + 1);
                        q.push_back(s);
                    }
                }
            }
            dist
        };

        let dist_t = bfs_in_scope(true_bb);
        if dist_t.is_empty() {
            return None;
        }
        let dist_f = bfs_in_scope(false_bb);
        if dist_f.is_empty() {
            return None;
        }

        let mut best: Option<(usize, u32, BlockId)> = None;
        for (&cand, &dt) in &dist_t {
            let Some(&df) = dist_f.get(&cand) else {
                continue;
            };
            if cand == curr {
                continue;
            }
            // Skip pure terminal leaf sinks (`return`/`throw`): we want the real continuation
            // merge, leaving tiny terminal exits inside the branch arms!
            if matches!(
                self.ir.block(cand).terminator,
                Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable
            ) {
                continue;
            }
            if !dominates(dom_table, curr, cand) {
                continue;
            }
            // Never pick a merge block sitting in the middle of a `try` group not enclosing `curr`.
            let mid_try = self.try_groups.iter().any(|tg| {
                tg.try_blocks.contains(&cand)
                    && !tg.try_blocks.contains(&curr)
                    && self.ir.block(cand).start_pc != tg.start_pc
            });
            if mid_try {
                continue;
            }

            // Soundness invariant: stopping at `cand` (plus active break/continue targets), neither
            // branch may reach `stop` or leave `scope_blocks` without terminating — otherwise a
            // path meant for `stop` would fall through into `cand`!
            let arm_sound = |start: BlockId| -> bool {
                let mut seen = HashSet::new();
                let mut stack = vec![start];
                while let Some(u) = stack.pop() {
                    if u == cand || is_break_or_continue(u) {
                        continue;
                    }
                    if stop.contains(&u) {
                        return false;
                    }
                    if scope_blocks.is_some_and(|a| !a.contains(&u))
                        && !self.block_always_returns_or_throws(u, stop)
                    {
                        return false;
                    }
                    if !seen.insert(u) {
                        continue;
                    }
                    for &s in &self.ir.block(u).succs {
                        stack.push(s);
                    }
                }
                true
            };

            if !arm_sound(true_bb) || !arm_sound(false_bb) {
                continue;
            }

            let score = (dt + df, self.ir.block(cand).start_pc);
            if best.map_or(true, |(bd, bpc, _)| score < (bd, bpc)) {
                best = Some((score.0, score.1, cand));
            }
        }

        best.map(|(_, _, b)| b)
    }

    /// Returns true if `start` is a small acyclic early-exit guard (`<= 6` blocks, strictly inside
    /// `scope_blocks`, no `try` entry, every path ends in `return`/`throw`/`unreachable`).
    #[inline(never)]
    fn is_small_early_exit_guard(
        &self,
        start: BlockId,
        stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> bool {
        let is_break_or_continue = |b: BlockId| -> bool {
            self.continue_stack.iter().any(|c| c.header == b)
                || self.break_stack.iter().any(|bk| bk.target == b)
        };
        let mut color: HashMap<BlockId, u8> = HashMap::new(); // 1 = visiting, 2 = done
        let mut stack: Vec<(BlockId, bool)> = vec![(start, false)];
        let mut visited_count = 0usize;
        while let Some((u, exit)) = stack.pop() {
            if exit {
                color.insert(u, 2);
                continue;
            }
            match color.get(&u).copied() {
                Some(1) => return false, // cycle!
                Some(2) => continue,
                _ => {}
            }
            if stop.contains(&u)
                || is_break_or_continue(u)
                || scope_blocks.is_some_and(|a| !a.contains(&u))
                || self.find_entering_try(u, scope_blocks).is_some()
            {
                return false;
            }
            visited_count += 1;
            if visited_count > 6 {
                return false;
            }
            color.insert(u, 1);
            stack.push((u, true));
            match &self.ir.block(u).terminator {
                Terminator::Return(_) | Terminator::Throw(_) | Terminator::Unreachable => {}
                Terminator::Goto(t) => stack.push((*t, false)),
                Terminator::CondBranch {
                    true_bb, false_bb, ..
                } => {
                    stack.push((*true_bb, false));
                    stack.push((*false_bb, false));
                }
                Terminator::Switch { .. } => return false,
            }
        }
        true
    }

    fn structure_switch(
        &mut self,
        curr: BlockId,
        selector: ValueId,
        cases: Vec<(i32, BlockId)>,
        default_bb: BlockId,
        stop: &HashSet<BlockId>,
        scope_blocks: Option<&BTreeSet<BlockId>>,
    ) -> (RegionId, Option<BlockId>) {
        let switch_follow = self
            .ipdom
            .get(curr.index())
            .copied()
            .flatten()
            .filter(|&m| m != curr && !stop.contains(&m) && scope_blocks.map_or(true, |a| a.contains(&m)))
            .filter(|&m| {
                !self.continue_stack.iter().any(|c| c.header == m)
                    && !self.break_stack.iter().any(|bk| bk.target == m)
            });

        // Group case keys by target block and sort target blocks by bytecode `start_pc`
        // to naturally preserve JVM switch fallthrough order!
        let mut target_keys: HashMap<BlockId, Vec<i32>> = HashMap::new();
        for (k, tb) in cases {
            target_keys.entry(tb).or_default().push(k);
        }
        target_keys.entry(default_bb).or_default();

        let mut ordered_targets: Vec<BlockId> = target_keys.keys().copied().collect();
        ordered_targets.sort_by_key(|&b| self.ir.block(b).start_pc);

        // If a switch inside a `try`/`if` has cases exiting directly to a unique `stop` block
        // (that isn't already an enclosing break/continue target), register it as THIS switch's
        // break target so those cases emit `break;` instead of silently falling through!
        let switch_break_target = switch_follow.or_else(|| {
            let mut stop_hits: Vec<BlockId> = Vec::new();
            let mut seen = HashSet::new();
            let mut stack: Vec<BlockId> = ordered_targets.clone();
            while let Some(u) = stack.pop() {
                if !seen.insert(u) {
                    continue;
                }
                if stop.contains(&u) {
                    if !self.continue_stack.iter().any(|c| c.header == u)
                        && !self.break_stack.iter().any(|bk| bk.target == u)
                        && !stop_hits.contains(&u)
                    {
                        stop_hits.push(u);
                    }
                    continue;
                }
                if scope_blocks.map_or(true, |a| a.contains(&u)) {
                    for &s in &self.ir.block(u).succs {
                        stack.push(s);
                    }
                }
            }
            if stop_hits.len() == 1 {
                Some(stop_hits[0])
            } else {
                None
            }
        });

        // JLS §14.15: EVERY `switch` shadows bare `break;`, so ALWAYS push a break_stack frame
        // (using sentinel `BlockId(u32::MAX)` when sharing an outer switch's follow block) so
        // breaks targeting an enclosing switch/loop ALWAYS emit a labeled `break L_outer;`!
        let sw_label = self.alloc_label();
        self.break_stack.push(BreakTarget {
            target: switch_break_target.unwrap_or(BlockId(u32::MAX)),
            label: sw_label,
            used_labeled: false,
            requires_label: false,
        });

        // Any edge copies on `curr -> case_target` where `case_target` can be fallen into from
        // a previous switch case MUST be hoisted BEFORE the `switch` statement (not placed inside
        // the `case` body where fallthrough from an earlier case would wrongly re-execute them!).
        let mut pre_switch_stmts: Vec<StmtId> = Vec::new();
        let mut hoisted_targets: HashSet<BlockId> = HashSet::new();
        for &tb in &ordered_targets {
            if self.ir.block(tb).preds.iter().any(|&p| p != curr) {
                let copies = self.edge_copy_stmts(curr, tb);
                if !copies.is_empty() {
                    pre_switch_stmts.extend(copies);
                    hoisted_targets.insert(tb);
                }
            }
        }

        let mut case_regions: Vec<SwitchCaseRegion> = Vec::new();
        for (i, &tb) in ordered_targets.iter().enumerate() {
            let mut keys = target_keys.remove(&tb).unwrap_or_default();
            keys.sort_unstable();
            keys.dedup();
            let is_default = tb == default_bb;

            // Skip empty default that jumps directly to switch_break_target (no keys and no edge copies)
            let edge_copies = if hoisted_targets.contains(&tb) {
                Vec::new()
            } else {
                self.edge_copy_stmts(curr, tb)
            };
            if Some(tb) == switch_break_target && is_default && keys.is_empty() && edge_copies.is_empty() {
                continue;
            }

            let next_case_target = ordered_targets.get(i + 1).copied();
            let mut case_stop = stop.clone();
            if let Some(follow) = switch_break_target {
                // Note: do NOT put switch_break_target in case_stop so `break;` is emitted via break_stack!
                case_stop.remove(&follow);
            }
            // Stop before the next switch case target in pc order so fallthrough works naturally!
            if let Some(next_tb) = next_case_target {
                if Some(next_tb) != switch_break_target {
                    case_stop.insert(next_tb);
                }
            }

            let body = if Some(tb) == switch_break_target {
                let mut parts = Vec::new();
                if !edge_copies.is_empty() {
                    parts.push(self.ir.alloc_region(Region::Block { stmts: edge_copies }));
                }
                parts.push(self.ir.alloc_region(Region::Break(None)));
                self.make_seq(parts)
            } else if hoisted_targets.contains(&tb) {
                self.structure_from(tb, &case_stop, scope_blocks)
            } else {
                self.transition(curr, tb, &case_stop, scope_blocks)
            };

            case_regions.push(SwitchCaseRegion {
                keys: keys.into_iter().map(SwitchCaseKey::Int).collect(),
                is_default,
                body,
            });
        }

        self.break_stack.pop();

        let sw_reg = self.ir.alloc_region(Region::Switch {
            label: Some(sw_label),
            selector,
            cases: case_regions,
        });
        let final_reg = if pre_switch_stmts.is_empty() {
            sw_reg
        } else {
            let pre_blk = self.ir.alloc_region(Region::Block {
                stmts: pre_switch_stmts,
            });
            self.make_seq(vec![pre_blk, sw_reg])
        };
        (final_reg, switch_follow)
    }
}

fn has_unvisited_normal_reachable(
    blocks: &[crate::ir::BasicBlock],
    entry: BlockId,
    visited: &[bool],
) -> bool {
    let mut seen = vec![false; blocks.len()];
    let mut stack = Vec::new();
    if entry.index() < blocks.len() {
        seen[entry.index()] = true;
        stack.push(entry);
    }
    while let Some(u) = stack.pop() {
        if !visited[u.index()] {
            return true;
        }
        for &s in &blocks[u.index()].succs {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        }
    }
    false
}

fn find_or_alloc_handler_exception_var(
    ir: &mut MethodIr,
    hb: BlockId,
    catch_type: Option<&str>,
) -> VarId {
    let start_pc = ir.block(hb).start_pc;
    for v in &ir.values {
        if matches!(v.op, ValueOp::CaughtException { .. }) && v.pc == Some(start_pc) {
            if let Some(var) = v.bound_var {
                return var;
            }
        }
    }
    let ty = catch_type
        .map(|c| JType::Object(c.to_string()))
        .unwrap_or_else(JType::java_lang_throwable);
    let idx = ir.vars.len();
    ir.alloc_var(format!("ex_{idx}"), ty, VarKind::CatchException, None, false)
}

fn value_may_throw_checked(ir: &MethodIr, vid: ValueId, depth: usize) -> bool {
    if depth > 16 {
        return true;
    }
    match &ir.val(vid).op {
        ValueOp::Invoke { .. } | ValueOp::NewObject { .. } | ValueOp::InvokeDynamic { .. } => true,
        other => MethodIr::value_operands(other)
            .into_iter()
            .any(|op| value_may_throw_checked(ir, op, depth + 1)),
    }
}

fn block_may_throw_checked(ir: &MethodIr, bid: BlockId) -> bool {
    let bb = ir.block(bid);
    for &sid in &bb.stmts {
        match &ir.stmt(sid).stmt {
            Stmt::SuperOrThisInit { .. } => return true,
            Stmt::Eval(v) | Stmt::AssignVar { value: v, .. } | Stmt::PutStatic { value: v, .. } => {
                if value_may_throw_checked(ir, *v, 0) {
                    return true;
                }
            }
            Stmt::PutField { object, value, .. } => {
                if value_may_throw_checked(ir, *object, 0)
                    || value_may_throw_checked(ir, *value, 0)
                {
                    return true;
                }
            }
            Stmt::ArrayStore {
                array,
                index,
                value,
                ..
            } => {
                if value_may_throw_checked(ir, *array, 0)
                    || value_may_throw_checked(ir, *index, 0)
                    || value_may_throw_checked(ir, *value, 0)
                {
                    return true;
                }
            }
            Stmt::CompoundAssign { rhs, .. } => {
                if value_may_throw_checked(ir, *rhs, 0) {
                    return true;
                }
            }
            Stmt::MonitorEnter(v) | Stmt::MonitorExit(v) => {
                if value_may_throw_checked(ir, *v, 0) {
                    return true;
                }
            }
            Stmt::StoreSlot { value, .. } => {
                if value_may_throw_checked(ir, *value, 0) {
                    return true;
                }
            }
            Stmt::IncDec { .. } | Stmt::Nop => {}
        }
    }
    match &bb.terminator {
        Terminator::Throw(_) => true,
        Terminator::Return(Some(v)) => value_may_throw_checked(ir, *v, 0),
        Terminator::CondBranch { cond, .. } => value_may_throw_checked(ir, *cond, 0),
        Terminator::Switch { selector, .. } => value_may_throw_checked(ir, *selector, 0),
        _ => false,
    }
}

/// Fallback structured state machine for irreducible CFGs (100% semantically exact,
/// including exception-table dispatch when `ir.exception_handlers` is non-empty).
fn build_state_machine_region(ir: &mut MethodIr) -> RegionId {
    let state_var = ir.alloc_var(
        "__jprism_state".to_string(),
        JType::Int,
        VarKind::Temp,
        None,
        false,
    );
    let init_val = ir.alloc_value(
        JType::Int,
        ValueOp::Const(Literal::Int(ir.entry.0 as i32)),
        None,
    );
    let init_stmt = ir.alloc_stmt(
        Stmt::AssignVar {
            var: state_var,
            value: init_val,
        },
        None,
    );
    let init_block = ir.alloc_region(Region::Block {
        stmts: vec![init_stmt],
    });

    let mut cases = Vec::new();
    let num_blocks = ir.blocks.len();
    for bi in 0..num_blocks {
        let bid = BlockId(bi as u32);
        let term = ir.block(bid).terminator.clone();
        if matches!(term, Terminator::Unreachable) && bi != ir.entry.index() {
            continue;
        }
        let mut case_parts = Vec::new();
        let stmts: Vec<StmtId> = ir
            .block(bid)
            .stmts
            .iter()
            .copied()
            .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
            .collect();
        if !stmts.is_empty() {
            case_parts.push(ir.alloc_region(Region::Block { stmts }));
        }

        let emit_jump = |ir: &mut MethodIr, from: BlockId, target: BlockId| -> RegionId {
            let mut st = Vec::new();
            for (s, copies) in &ir.block(from).edge_copies {
                if *s == target {
                    st.extend(
                        copies
                            .iter()
                            .copied()
                            .filter(|&sid| !matches!(ir.stmt(sid).stmt, Stmt::Nop)),
                    );
                }
            }
            let tv = ir.alloc_value(
                JType::Int,
                ValueOp::Const(Literal::Int(target.0 as i32)),
                None,
            );
            st.push(ir.alloc_stmt(
                Stmt::AssignVar {
                    var: state_var,
                    value: tv,
                },
                None,
            ));
            let blk = ir.alloc_region(Region::Block { stmts: st });
            let brk = ir.alloc_region(Region::Break(None));
            ir.alloc_region(Region::Seq(vec![blk, brk]))
        };

        match term {
            Terminator::Unreachable => {
                case_parts.push(ir.alloc_region(Region::Break(None)));
            }
            Terminator::Return(v) => {
                case_parts.push(ir.alloc_region(Region::Return(v)));
            }
            Terminator::Throw(v) => {
                case_parts.push(ir.alloc_region(Region::Throw(v)));
            }
            Terminator::Goto(t) => {
                case_parts.push(emit_jump(ir, bid, t));
            }
            Terminator::CondBranch {
                cond,
                true_bb,
                false_bb,
            } => {
                let t_reg = emit_jump(ir, bid, true_bb);
                let f_reg = emit_jump(ir, bid, false_bb);
                case_parts.push(ir.alloc_region(Region::If {
                    cond,
                    then_region: t_reg,
                    else_region: Some(f_reg),
                }));
            }
            Terminator::Switch {
                selector,
                cases: sw_cases,
                default_bb,
            } => {
                let mut inner_cases = Vec::new();
                let mut by_target: BTreeMap<BlockId, Vec<i32>> = BTreeMap::new();
                for (k, t) in sw_cases {
                    by_target.entry(t).or_default().push(k);
                }
                by_target.entry(default_bb).or_default();
                for (t, keys) in by_target {
                    let j = emit_jump(ir, bid, t);
                    inner_cases.push(SwitchCaseRegion {
                        keys: keys.into_iter().map(SwitchCaseKey::Int).collect(),
                        is_default: t == default_bb,
                        body: j,
                    });
                }
                case_parts.push(ir.alloc_region(Region::Switch {
                    label: None,
                    selector,
                    cases: inner_cases,
                }));
                case_parts.push(ir.alloc_region(Region::Break(None)));
            }
        }

        let mut body = if case_parts.len() == 1 {
            case_parts[0]
        } else {
            ir.alloc_region(Region::Seq(case_parts))
        };

        // Wrap blocks covered by exception handlers in a `try/catch` dispatching to `hb`!
        let mut raw_handlers: Vec<(Option<String>, BlockId)> = Vec::new();
        for eh in &ir.exception_handlers {
            if eh.try_blocks.contains(&bid) {
                raw_handlers.push((eh.catch_type.clone(), eh.handler_block));
            }
        }
        if !raw_handlers.is_empty() {
            let may_throw_checked = block_may_throw_checked(ir, bid);
            let mut seen_types: HashSet<String> = HashSet::new();
            let mut seen_throwable = false;
            let mut catches = Vec::new();
            for (ct, hb) in raw_handlers {
                if seen_throwable {
                    break;
                }
                let is_broad = matches!(
                    ct.as_deref(),
                    None | Some("java/lang/Throwable")
                        | Some("java/lang/Exception")
                        | Some("java/lang/RuntimeException")
                        | Some("java/lang/Error")
                );
                if !may_throw_checked && !is_broad {
                    continue;
                }
                match ct.as_deref() {
                    None | Some("java/lang/Throwable") => {
                        seen_throwable = true;
                    }
                    Some(t) => {
                        if !seen_types.insert(t.to_string()) {
                            continue;
                        }
                    }
                }
                let ex_var = find_or_alloc_handler_exception_var(ir, hb, ct.as_deref());
                let tv = ir.alloc_value(
                    JType::Int,
                    ValueOp::Const(Literal::Int(hb.0 as i32)),
                    None,
                );
                let set_st = ir.alloc_stmt(
                    Stmt::AssignVar {
                        var: state_var,
                        value: tv,
                    },
                    None,
                );
                let blk = ir.alloc_region(Region::Block {
                    stmts: vec![set_st],
                });
                let brk = ir.alloc_region(Region::Break(None));
                let cbody = ir.alloc_region(Region::Seq(vec![blk, brk]));
                catches.push(CatchRegion {
                    catch_type: ct,
                    exception_var: ex_var,
                    body: cbody,
                });
            }
            if !catches.is_empty() {
                body = ir.alloc_region(Region::TryCatch {
                    try_body: body,
                    catches,
                    finally_body: None,
                });
            }
        }

        cases.push(SwitchCaseRegion {
            keys: vec![SwitchCaseKey::Int(bi as i32)],
            is_default: false,
            body,
        });
    }

    let sel = ir.alloc_value(JType::Int, ValueOp::Var(state_var), None);
    let sw = ir.alloc_region(Region::Switch {
        label: None,
        selector: sel,
        cases,
    });
    let lp = ir.alloc_region(Region::Loop {
        label: None,
        kind: LoopKind::Infinite,
        body: sw,
    });
    ir.alloc_region(Region::Seq(vec![init_block, lp]))
}

fn strip_unused_labels(ir: &mut MethodIr, rid: RegionId, used: &HashSet<u32>) {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Empty | Region::Block { .. } | Region::Break(_) | Region::Continue(_) | Region::Return(_) | Region::Throw(_) => {}
        Region::Seq(items) => {
            for r in items {
                strip_unused_labels(ir, r, used);
            }
        }
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            strip_unused_labels(ir, then_region, used);
            if let Some(e) = else_region {
                strip_unused_labels(ir, e, used);
            }
        }
        Region::Loop { label, body, .. } => {
            if let Some(l) = label {
                if !used.contains(&l) {
                    if let Region::Loop { label: ref mut lb, .. } = ir.region_mut(rid) {
                        *lb = None;
                    }
                }
            }
            strip_unused_labels(ir, body, used);
        }
        Region::Switch { label, cases, .. } => {
            if let Some(l) = label {
                if !used.contains(&l) {
                    if let Region::Switch { label: ref mut lb, .. } = ir.region_mut(rid) {
                        *lb = None;
                    }
                }
            }
            for c in cases {
                strip_unused_labels(ir, c.body, used);
            }
        }
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        }
        | Region::TryWithResources {
            try_body,
            catches,
            finally_body,
            ..
        } => {
            strip_unused_labels(ir, try_body, used);
            for c in catches {
                strip_unused_labels(ir, c.body, used);
            }
            if let Some(f) = finally_body {
                strip_unused_labels(ir, f, used);
            }
        }
        Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
            strip_unused_labels(ir, body, used);
        }
    }
}

/// Recover `synchronized (monitor) { body }` from `MonitorEnter(m); try { ... MonitorExit(m) } catch (Throwable e) { MonitorExit(m); throw e; }`.
fn recover_synchronized_regions(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Seq(items) => {
            let mapped: Vec<RegionId> = items
                .into_iter()
                .map(|r| recover_synchronized_regions(ir, r))
                .collect();
            let mut out = Vec::with_capacity(mapped.len());
            let mut i = 0;
            while i < mapped.len() {
                if i + 1 < mapped.len() {
                    if let Some((before_opt, sync_reg)) =
                        try_match_synchronized(ir, mapped[i], mapped[i + 1])
                    {
                        if let Some(b) = before_opt {
                            out.push(b);
                        }
                        out.push(sync_reg);
                        i += 2;
                        continue;
                    }
                }
                out.push(mapped[i]);
                i += 1;
            }
            match out.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => out[0],
                _ => ir.alloc_region(Region::Seq(out)),
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = recover_synchronized_regions(ir, then_region);
            let e = else_region.map(|er| recover_synchronized_regions(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = recover_synchronized_regions(ir, body);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = recover_synchronized_regions(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_synchronized_regions(ir, try_body);
            for c in &mut catches {
                c.body = recover_synchronized_regions(ir, c.body);
            }
            let fb = finally_body.map(|f| recover_synchronized_regions(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::LabeledBlock { label, body } => {
            let b = recover_synchronized_regions(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        Region::Synchronized { monitor, body } => {
            let b = recover_synchronized_regions(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        _ => rid,
    }
}

fn try_match_synchronized(
    ir: &mut MethodIr,
    first: RegionId,
    second: RegionId,
) -> Option<(Option<RegionId>, RegionId)> {
    let Region::Block { stmts } = ir.region(first).clone() else {
        return None;
    };
    let last_sid = *stmts.last()?;
    let Stmt::MonitorEnter(monitor) = ir.stmt(last_sid).stmt else {
        return None;
    };
    let Region::TryCatch {
        try_body,
        catches,
        finally_body: None,
    } = ir.region(second).clone()
    else {
        return None;
    };
    if catches.len() != 1 || catches[0].catch_type.is_some() {
        return None;
    }
    // Check that the single catch-all clause does MonitorExit + Throw
    if !region_contains_monitorexit(ir, catches[0].body) {
        return None;
    }

    // Strip all MonitorExit statements matching this monitor inside `try_body`.
    let clean_body = strip_monitorexits(ir, try_body);
    let before = if stmts.len() > 1 {
        Some(ir.alloc_region(Region::Block {
            stmts: stmts[..stmts.len() - 1].to_vec(),
        }))
    } else {
        None
    };
    let sync_r = ir.alloc_region(Region::Synchronized {
        monitor,
        body: clean_body,
    });
    Some((before, sync_r))
}

fn region_contains_monitorexit(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Block { stmts } => stmts
            .iter()
            .any(|&s| matches!(ir.stmt(s).stmt, Stmt::MonitorExit(_))),
        Region::Seq(items) => items.iter().any(|&r| region_contains_monitorexit(ir, r)),
        _ => false,
    }
}

fn strip_monitorexits(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Block { stmts } => {
            let kept: Vec<StmtId> = stmts
                .into_iter()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::MonitorExit(_)))
                .collect();
            if kept.is_empty() {
                ir.alloc_region(Region::Empty)
            } else {
                ir.alloc_region(Region::Block { stmts: kept })
            }
        }
        Region::Seq(items) => {
            let mut mapped = Vec::with_capacity(items.len());
            for r in items {
                let nr = strip_monitorexits(ir, r);
                if !matches!(ir.region(nr), Region::Empty) {
                    mapped.push(nr);
                }
            }
            match mapped.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => mapped[0],
                _ => ir.alloc_region(Region::Seq(mapped)),
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = strip_monitorexits(ir, then_region);
            let e = else_region.map(|er| strip_monitorexits(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = strip_monitorexits(ir, body);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = strip_monitorexits(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = strip_monitorexits(ir, try_body);
            for c in &mut catches {
                c.body = strip_monitorexits(ir, c.body);
            }
            let fb = finally_body.map(|f| strip_monitorexits(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::LabeledBlock { label, body } => {
            let b = strip_monitorexits(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

/// Strip redundant trailing `continue;` at the very end of loop bodies so `for` and `do-while` recovery fires cleanly.
fn strip_trailing_loop_continues(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Loop { label, kind, body } => {
            let b = strip_trailing_loop_continues(ir, body);
            let cleaned = strip_tail_continue(ir, b, label);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: cleaned,
            })
        }
        Region::Seq(items) => {
            let mapped = items
                .into_iter()
                .map(|r| strip_trailing_loop_continues(ir, r))
                .collect();
            ir.alloc_region(Region::Seq(mapped))
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = strip_trailing_loop_continues(ir, then_region);
            let e = else_region.map(|er| strip_trailing_loop_continues(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = strip_trailing_loop_continues(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = strip_trailing_loop_continues(ir, try_body);
            for c in &mut catches {
                c.body = strip_trailing_loop_continues(ir, c.body);
            }
            let fb = finally_body.map(|f| strip_trailing_loop_continues(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = strip_trailing_loop_continues(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = strip_trailing_loop_continues(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn strip_tail_continue(ir: &mut MethodIr, rid: RegionId, loop_label: Option<u32>) -> RegionId {
    match ir.region(rid).clone() {
        Region::Continue(None) => ir.alloc_region(Region::Empty),
        Region::Continue(Some(l)) if loop_label == Some(l) => ir.alloc_region(Region::Empty),
        Region::Seq(mut items) => {
            if let Some(last) = items.pop() {
                let new_last = strip_tail_continue(ir, last, loop_label);
                if !matches!(ir.region(new_last), Region::Empty) {
                    items.push(new_last);
                }
            }
            match items.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => items[0],
                _ => ir.alloc_region(Region::Seq(items)),
            }
        }
        _ => rid,
    }
}

/// Recover idiomatic `for (init; cond; update)` and `do { ... } while (cond)` loops from Region AST.
fn recover_for_and_dowhile_loops(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Seq(items) => {
            let mapped: Vec<RegionId> = items
                .into_iter()
                .map(|r| recover_for_and_dowhile_loops(ir, r))
                .collect();
            let mut out = Vec::with_capacity(mapped.len());
            let mut i = 0;
            while i < mapped.len() {
                if i + 1 < mapped.len() {
                    if let Some((prefix_opt, for_reg)) =
                        try_fuse_for_loop(ir, mapped[i], mapped[i + 1])
                    {
                        if let Some(p) = prefix_opt {
                            out.push(p);
                        }
                        out.push(for_reg);
                        i += 2;
                        continue;
                    }
                }
                out.push(mapped[i]);
                i += 1;
            }
            match out.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => out[0],
                _ => ir.alloc_region(Region::Seq(out)),
            }
        }
        Region::Loop { label, kind, body } => {
            let body = recover_for_and_dowhile_loops(ir, body);
            // Try converting `while (true) { stmts...; if (cond) break; }` (with no continue targeting this loop)
            // into `do { stmts...; } while (!cond);`.
            if matches!(kind, LoopKind::Infinite) && !has_continue_targeting(ir, body, label, true) {
                if let Some((trimmed, break_cond)) = extract_trailing_cond_break(ir, body, label) {
                    let keep_cond = negate_condition(ir, break_cond);
                    return ir.alloc_region(Region::Loop {
                        label,
                        kind: LoopKind::DoWhile { cond: keep_cond },
                        body: trimmed,
                    });
                }
            }
            ir.alloc_region(Region::Loop { label, kind, body })
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = recover_for_and_dowhile_loops(ir, then_region);
            let e = else_region.map(|er| recover_for_and_dowhile_loops(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = recover_for_and_dowhile_loops(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_for_and_dowhile_loops(ir, try_body);
            for c in &mut catches {
                c.body = recover_for_and_dowhile_loops(ir, c.body);
            }
            let fb = finally_body.map(|f| recover_for_and_dowhile_loops(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = recover_for_and_dowhile_loops(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = recover_for_and_dowhile_loops(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn try_fuse_for_loop(
    ir: &mut MethodIr,
    prev: RegionId,
    loop_rid: RegionId,
) -> Option<(Option<RegionId>, RegionId)> {
    let Region::Block { stmts: prev_stmts } = ir.region(prev).clone() else {
        return None;
    };
    let init_sid = *prev_stmts.last()?;
    let Stmt::AssignVar { var: iv, .. } = ir.stmt(init_sid).stmt else {
        return None;
    };
    let Region::Loop {
        label,
        kind: LoopKind::While { cond },
        body,
    } = ir.region(loop_rid).clone()
    else {
        return None;
    };
    if has_continue_targeting(ir, body, label, true) {
        return None;
    }
    let (trimmed_body, update_sid) = extract_trailing_var_update(ir, body, iv)?;

    let prefix = if prev_stmts.len() > 1 {
        Some(ir.alloc_region(Region::Block {
            stmts: prev_stmts[..prev_stmts.len() - 1].to_vec(),
        }))
    } else {
        None
    };
    let for_reg = ir.alloc_region(Region::Loop {
        label,
        kind: LoopKind::For {
            init: Some(init_sid),
            cond,
            update: Some(update_sid),
        },
        body: trimmed_body,
    });
    Some((prefix, for_reg))
}

fn extract_trailing_var_update(
    ir: &mut MethodIr,
    body: RegionId,
    target_var: VarId,
) -> Option<(RegionId, StmtId)> {
    let is_update = |sid: StmtId, ir: &MethodIr| -> bool {
        match ir.stmt(sid).stmt {
            Stmt::IncDec { var, .. } | Stmt::CompoundAssign { var, .. } => var == target_var,
            Stmt::AssignVar { var, .. } => var == target_var,
            _ => false,
        }
    };

    match ir.region(body).clone() {
        Region::Block { mut stmts } => {
            let last = *stmts.last()?;
            if is_update(last, ir) {
                stmts.pop();
                let new_body = if stmts.is_empty() {
                    ir.alloc_region(Region::Empty)
                } else {
                    ir.alloc_region(Region::Block { stmts })
                };
                Some((new_body, last))
            } else {
                None
            }
        }
        Region::Seq(mut items) => {
            let last_r = *items.last()?;
            let (new_last, upd) = extract_trailing_var_update(ir, last_r, target_var)?;
            items.pop();
            if !matches!(ir.region(new_last), Region::Empty) {
                items.push(new_last);
            }
            let new_body = match items.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => items[0],
                _ => ir.alloc_region(Region::Seq(items)),
            };
            Some((new_body, upd))
        }
        _ => None,
    }
}

fn extract_trailing_cond_break(
    ir: &mut MethodIr,
    body: RegionId,
    loop_label: Option<u32>,
) -> Option<(RegionId, ValueId)> {
    let Region::Seq(mut items) = ir.region(body).clone() else {
        return None;
    };
    if items.len() < 2 {
        return None;
    }
    let last = *items.last()?;
    let Region::If {
        cond,
        then_region,
        else_region: None,
    } = ir.region(last).clone()
    else {
        return None;
    };
    let is_matching_break = match ir.region(then_region) {
        Region::Break(None) => true,
        Region::Break(Some(l)) => loop_label == Some(*l),
        _ => false,
    };
    if !is_matching_break {
        return None;
    }
    items.pop();
    let trimmed = if items.len() == 1 {
        items[0]
    } else {
        ir.alloc_region(Region::Seq(items))
    };
    Some((trimmed, cond))
}

/// Recover enhanced `for (T elem : array)` and `for (T elem : iterable)` loops from Region AST.
fn recover_foreach_loops(ir: &mut MethodIr, root: RegionId) -> RegionId {
    let mut total_var_counts: HashMap<VarId, usize> = HashMap::new();
    count_region_var_mentions(ir, root, &mut total_var_counts);
    recover_foreach_in(ir, root, &total_var_counts)
}

fn recover_foreach_in(
    ir: &mut MethodIr,
    rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Seq(items) => {
            let mapped: Vec<RegionId> = items
                .into_iter()
                .map(|r| recover_foreach_in(ir, r, total_counts))
                .collect();
            let mut out = Vec::with_capacity(mapped.len());
            let mut i = 0;
            while i < mapped.len() {
                // 1. Two-region match: preceding `Region::Block` + `Region::Loop`
                //    (javac array `arr = expr; len = arr.length; for (...)` OR iterable `it = col.iterator(); while (it.hasNext())`)
                if i + 1 < mapped.len() {
                    if let Some((prefix_opt, fe_reg)) =
                        try_fuse_foreach_with_prefix(ir, mapped[i], mapped[i + 1], total_counts)
                    {
                        if let Some(p) = prefix_opt {
                            out.push(p);
                        }
                        out.push(fe_reg);
                        i += 2;
                        continue;
                    }
                }
                // 2. Standalone direct array loop: `for (int i = 0; i < arr.length; i++) { T e = arr[i]; ... }`
                if let Some(fe_reg) = try_match_direct_array_foreach(ir, mapped[i], total_counts) {
                    out.push(fe_reg);
                    i += 1;
                    continue;
                }
                out.push(mapped[i]);
                i += 1;
            }
            match out.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => out[0],
                _ => ir.alloc_region(Region::Seq(out)),
            }
        }
        Region::Loop { label, kind, body } => {
            let new_body = recover_foreach_in(ir, body, total_counts);
            let rebuilt = ir.alloc_region(Region::Loop {
                label,
                kind,
                body: new_body,
            });
            try_match_direct_array_foreach(ir, rebuilt, total_counts).unwrap_or(rebuilt)
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = recover_foreach_in(ir, then_region, total_counts);
            let e = else_region.map(|er| recover_foreach_in(ir, er, total_counts));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = recover_foreach_in(ir, c.body, total_counts);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_foreach_in(ir, try_body, total_counts);
            for c in &mut catches {
                c.body = recover_foreach_in(ir, c.body, total_counts);
            }
            let fb = finally_body.map(|f| recover_foreach_in(ir, f, total_counts));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = recover_foreach_in(ir, body, total_counts);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = recover_foreach_in(ir, body, total_counts);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn try_fuse_foreach_with_prefix(
    ir: &mut MethodIr,
    prev: RegionId,
    loop_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId)> {
    let Region::Block { stmts: prev_stmts } = ir.region(prev).clone() else {
        return None;
    };
    if prev_stmts.is_empty() {
        return None;
    }

    // Try Pattern A: Array for-each (`[arr = expr;] len = arr.length; for (i = 0; i < len; i++) { e = arr[i]; ... }`)
    if let Some(res) = try_match_prefixed_array_foreach(ir, &prev_stmts, loop_rid, total_counts) {
        return Some(res);
    }

    // Try Pattern B: Iterable for-each (`it = col.iterator(); while (it.hasNext()) { e = (T) it.next(); ... }`)
    if let Some(res) = try_match_iterable_foreach(ir, &prev_stmts, loop_rid, total_counts) {
        return Some(res);
    }

    None
}

fn try_match_prefixed_array_foreach(
    ir: &mut MethodIr,
    prev_stmts: &[StmtId],
    loop_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId)> {
    let Region::Loop {
        label,
        kind:
            LoopKind::For {
                init: Some(init_sid),
                cond,
                update: Some(upd_sid),
            },
        body,
    } = ir.region(loop_rid).clone()
    else {
        return None;
    };

    // init: `idx = 0`, update: `idx++`
    let Stmt::AssignVar {
        var: idx_var,
        value: init_v,
    } = ir.stmt(init_sid).stmt
    else {
        return None;
    };
    if ir.var(idx_var).ty != JType::Int
        || !matches!(ir.val(init_v).op, ValueOp::Const(Literal::Int(0)))
        || !matches!(ir.stmt(upd_sid).stmt, Stmt::IncDec { var, delta: 1 } if var == idx_var)
    {
        return None;
    }

    // cond: `idx < len_var`
    let ValueOp::Binary {
        op: crate::ir::BinOp::Lt,
        lhs,
        rhs,
    } = ir.val(cond).op
    else {
        return None;
    };
    if !val_is_var(ir, lhs, idx_var) {
        return None;
    }
    let len_var = val_as_var(ir, rhs)?;
    if len_var == idx_var || !matches!(ir.var(len_var).kind, VarKind::Local | VarKind::Temp) {
        return None;
    }

    // Last stmt of `prev`: `len_var = arr_ref.length`
    let len_sid = *prev_stmts.last()?;
    let Stmt::AssignVar {
        var: lv,
        value: len_val,
    } = ir.stmt(len_sid).stmt
    else {
        return None;
    };
    if lv != len_var {
        return None;
    }
    let ValueOp::ArrayLength { array: arr_ref } = ir.val(len_val).op else {
        return None;
    };

    // First stmt of `body`: `elem_var = arr[idx]`
    let (elem_sid, rest_body) = extract_leading_stmt(ir, body)?;
    let Stmt::AssignVar {
        var: elem_var,
        value: load_val,
    } = ir.stmt(elem_sid).stmt
    else {
        return None;
    };
    if elem_var == idx_var
        || elem_var == len_var
        || !matches!(ir.var(elem_var).kind, VarKind::Local | VarKind::Temp)
    {
        return None;
    }
    let ValueOp::ArrayLoad {
        array: load_arr,
        index: load_idx,
        ..
    } = ir.val(load_val).op
    else {
        return None;
    };
    if !val_is_var(ir, load_idx, idx_var) {
        return None;
    }

    // `arr_ref` and `load_arr` must refer to the same array variable `arr_v`
    let arr_v = val_as_var(ir, arr_ref)?;
    if !val_is_var(ir, load_arr, arr_v) || arr_v == idx_var || arr_v == len_var || arr_v == elem_var
    {
        return None;
    }

    // Check if stmt immediately preceding `len_sid` is a temp `arr_v = arr_expr`!
    let mut consumed_count = 1usize;
    let mut consumed_arr_var: Option<VarId> = None;
    let mut iterable_val = arr_ref;
    if prev_stmts.len() >= 2 && matches!(ir.var(arr_v).kind, VarKind::Local | VarKind::Temp) {
        let arr_sid = prev_stmts[prev_stmts.len() - 2];
        if let Stmt::AssignVar {
            var: av,
            value: av_expr,
        } = ir.stmt(arr_sid).stmt
        {
            if av == arr_v
                && !matches!(
                    ir.val(av_expr).op,
                    ValueOp::Phi { .. } | ValueOp::CaughtException { .. } | ValueOp::New { .. }
                )
                && (ir.val(av_expr).bound_var.is_none() || ir.val(av_expr).bound_var == Some(arr_v))
                && matches!(ir.val(av_expr).ty, JType::Array { .. })
            {
                let mut arr_local = HashMap::new();
                count_stmt_var_mentions(ir, arr_sid, &mut arr_local);
                count_stmt_var_mentions(ir, len_sid, &mut arr_local);
                count_region_var_mentions(ir, loop_rid, &mut arr_local);
                let mut arr_in_rest = HashMap::new();
                count_region_var_mentions(ir, rest_body, &mut arr_in_rest);
                if arr_in_rest.get(&arr_v).copied().unwrap_or(0) == 0
                    && arr_local.get(&arr_v).copied().unwrap_or(0)
                        == total_counts.get(&arr_v).copied().unwrap_or(0)
                {
                    consumed_count = 2;
                    consumed_arr_var = Some(arr_v);
                    iterable_val = av_expr;
                }
            }
        }
    }

    // Verify exact array component type compatibility
    let arr_ty = ir.val(iterable_val).ty.clone();
    let comp_ty = arr_ty.array_component()?;
    let elem_ty = ir.var(elem_var).ty.clone();
    if comp_ty != elem_ty && !(comp_ty.is_reference() && elem_ty == JType::java_lang_object()) {
        return None;
    }

    // Verify liveness / isolation: `idx_var` and `len_var` unused in `rest_body` and outside;
    // `elem_var` unused outside `loop_rid`!
    let mut rest_counts = HashMap::new();
    count_region_var_mentions(ir, rest_body, &mut rest_counts);
    if rest_counts.get(&idx_var).copied().unwrap_or(0) != 0
        || rest_counts.get(&len_var).copied().unwrap_or(0) != 0
    {
        return None;
    }

    let mut local_counts = HashMap::new();
    for &sid in &prev_stmts[prev_stmts.len() - consumed_count..] {
        count_stmt_var_mentions(ir, sid, &mut local_counts);
    }
    count_region_var_mentions(ir, loop_rid, &mut local_counts);

    if local_counts.get(&idx_var).copied().unwrap_or(0)
        != total_counts.get(&idx_var).copied().unwrap_or(0)
        || local_counts.get(&len_var).copied().unwrap_or(0)
            != total_counts.get(&len_var).copied().unwrap_or(0)
    {
        return None;
    }

    let mut loop_only_counts = HashMap::new();
    count_region_var_mentions(ir, loop_rid, &mut loop_only_counts);
    if loop_only_counts.get(&elem_var).copied().unwrap_or(0)
        != total_counts.get(&elem_var).copied().unwrap_or(0)
    {
        return None;
    }

    // If `arr_v` was NOT a consumed temp, make sure `arr_v` is not overwritten inside `rest_body`
    if consumed_arr_var.is_none() && region_writes_var(ir, rest_body, arr_v) {
        return None;
    }

    // Detach `bound_var` if `iterable_val` was bound to the now-eliminated `arr_v` temp!
    if let Some(av) = consumed_arr_var {
        if ir.val(iterable_val).bound_var == Some(av) {
            ir.val_mut(iterable_val).bound_var = None;
        }
    }

    let prefix = if prev_stmts.len() > consumed_count {
        Some(ir.alloc_region(Region::Block {
            stmts: prev_stmts[..prev_stmts.len() - consumed_count].to_vec(),
        }))
    } else {
        None
    };
    let fe_reg = ir.alloc_region(Region::Loop {
        label,
        kind: LoopKind::ForEach {
            elem_var,
            iterable: iterable_val,
            iter_var: None,
        },
        body: rest_body,
    });
    Some((prefix, fe_reg))
}

fn try_match_direct_array_foreach(
    ir: &mut MethodIr,
    loop_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<RegionId> {
    let Region::Loop {
        label,
        kind:
            LoopKind::For {
                init: Some(init_sid),
                cond,
                update: Some(upd_sid),
            },
        body,
    } = ir.region(loop_rid).clone()
    else {
        return None;
    };

    let Stmt::AssignVar {
        var: idx_var,
        value: init_v,
    } = ir.stmt(init_sid).stmt
    else {
        return None;
    };
    if ir.var(idx_var).ty != JType::Int
        || !matches!(ir.val(init_v).op, ValueOp::Const(Literal::Int(0)))
        || !matches!(ir.stmt(upd_sid).stmt, Stmt::IncDec { var, delta: 1 } if var == idx_var)
    {
        return None;
    }

    let ValueOp::Binary {
        op: crate::ir::BinOp::Lt,
        lhs,
        rhs,
    } = ir.val(cond).op
    else {
        return None;
    };
    if !val_is_var(ir, lhs, idx_var) || ir.val(rhs).bound_var.is_some() {
        return None;
    }
    let ValueOp::ArrayLength { array: arr_ref } = ir.val(rhs).op else {
        return None;
    };
    let arr_v = val_as_var(ir, arr_ref)?;
    if arr_v == idx_var {
        return None;
    }

    let (elem_sid, rest_body) = extract_leading_stmt(ir, body)?;
    let Stmt::AssignVar {
        var: elem_var,
        value: load_val,
    } = ir.stmt(elem_sid).stmt
    else {
        return None;
    };
    if elem_var == idx_var
        || elem_var == arr_v
        || !matches!(ir.var(elem_var).kind, VarKind::Local | VarKind::Temp)
    {
        return None;
    }
    let ValueOp::ArrayLoad {
        array: load_arr,
        index: load_idx,
        ..
    } = ir.val(load_val).op
    else {
        return None;
    };
    if !val_is_var(ir, load_idx, idx_var) || !val_is_var(ir, load_arr, arr_v) {
        return None;
    }

    let arr_ty = ir.val(arr_ref).ty.clone();
    let comp_ty = arr_ty.array_component()?;
    let elem_ty = ir.var(elem_var).ty.clone();
    if comp_ty != elem_ty && !(comp_ty.is_reference() && elem_ty == JType::java_lang_object()) {
        return None;
    }

    let mut rest_counts = HashMap::new();
    count_region_var_mentions(ir, rest_body, &mut rest_counts);
    if rest_counts.get(&idx_var).copied().unwrap_or(0) != 0
        || region_writes_var(ir, rest_body, arr_v)
    {
        return None;
    }

    let mut loop_counts = HashMap::new();
    count_region_var_mentions(ir, loop_rid, &mut loop_counts);
    if loop_counts.get(&idx_var).copied().unwrap_or(0)
        != total_counts.get(&idx_var).copied().unwrap_or(0)
        || loop_counts.get(&elem_var).copied().unwrap_or(0)
            != total_counts.get(&elem_var).copied().unwrap_or(0)
    {
        return None;
    }

    Some(ir.alloc_region(Region::Loop {
        label,
        kind: LoopKind::ForEach {
            elem_var,
            iterable: arr_ref,
            iter_var: None,
        },
        body: rest_body,
    }))
}

fn try_match_iterable_foreach(
    ir: &mut MethodIr,
    prev_stmts: &[StmtId],
    loop_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId)> {
    let Region::Loop {
        label,
        kind: LoopKind::While { cond },
        body,
    } = ir.region(loop_rid).clone()
    else {
        return None;
    };

    // cond: `iter_var.hasNext()`
    if ir.val(cond).bound_var.is_some() {
        return None;
    }
    let ValueOp::Invoke {
        owner: hn_owner,
        name: hn_name,
        receiver: Some(hn_recv),
        args: hn_args,
        ..
    } = &ir.val(cond).op
    else {
        return None;
    };
    if hn_name != "hasNext"
        || !hn_args.is_empty()
        || (hn_owner != "java/util/Iterator" && hn_owner != "java/util/ListIterator")
    {
        return None;
    }
    let iter_var = val_as_var(ir, *hn_recv)?;
    if !matches!(ir.var(iter_var).kind, VarKind::Local | VarKind::Temp) {
        return None;
    }

    // Last stmt of `prev`: `iter_var = iterable.iterator()`
    let it_sid = *prev_stmts.last()?;
    let Stmt::AssignVar {
        var: iv,
        value: it_val,
    } = ir.stmt(it_sid).stmt
    else {
        return None;
    };
    if iv != iter_var {
        return None;
    }
    let ValueOp::Invoke {
        name: it_name,
        receiver: Some(iterable_val),
        args: it_args,
        ret_type: it_ret,
        ..
    } = &ir.val(it_val).op
    else {
        return None;
    };
    if it_name != "iterator"
        || !it_args.is_empty()
        || !matches!(it_ret, JType::Object(c) if c == "java/util/Iterator")
    {
        return None;
    }
    let iterable_val = *iterable_val;
    if !matches!(&ir.val(iterable_val).ty, JType::Object(c) if c != "java/lang/Object") {
        return None;
    }

    // First stmt of `body`: `elem_var = (T) iter_var.next()` or `elem_var = iter_var.next()`
    let (elem_sid, rest_body) = extract_leading_stmt(ir, body)?;
    let Stmt::AssignVar {
        var: elem_var,
        value: next_val,
    } = ir.stmt(elem_sid).stmt
    else {
        return None;
    };
    if elem_var == iter_var || !matches!(ir.var(elem_var).kind, VarKind::Local | VarKind::Temp) {
        return None;
    }
    let next_call = match &ir.val(next_val).op {
        ValueOp::Cast {
            operand,
            is_checkcast: true,
            ..
        } if ir.val(*operand).bound_var.is_none() => *operand,
        _ => next_val,
    };
    let ValueOp::Invoke {
        owner: nx_owner,
        name: nx_name,
        receiver: Some(nx_recv),
        args: nx_args,
        ..
    } = &ir.val(next_call).op
    else {
        return None;
    };
    if nx_name != "next"
        || !nx_args.is_empty()
        || (nx_owner != "java/util/Iterator" && nx_owner != "java/util/ListIterator")
        || !val_is_var(ir, *nx_recv, iter_var)
    {
        return None;
    }

    // Verify `iter_var` is unused in `rest_body` and unused outside `(it_sid, loop_rid)`,
    // and `elem_var` is unused outside `loop_rid`!
    let mut rest_counts = HashMap::new();
    count_region_var_mentions(ir, rest_body, &mut rest_counts);
    if rest_counts.get(&iter_var).copied().unwrap_or(0) != 0 {
        return None;
    }

    let mut local_counts = HashMap::new();
    count_stmt_var_mentions(ir, it_sid, &mut local_counts);
    count_region_var_mentions(ir, loop_rid, &mut local_counts);
    if local_counts.get(&iter_var).copied().unwrap_or(0)
        != total_counts.get(&iter_var).copied().unwrap_or(0)
    {
        return None;
    }

    let mut loop_counts = HashMap::new();
    count_region_var_mentions(ir, loop_rid, &mut loop_counts);
    if loop_counts.get(&elem_var).copied().unwrap_or(0)
        != total_counts.get(&elem_var).copied().unwrap_or(0)
    {
        return None;
    }

    let prefix = if prev_stmts.len() > 1 {
        Some(ir.alloc_region(Region::Block {
            stmts: prev_stmts[..prev_stmts.len() - 1].to_vec(),
        }))
    } else {
        None
    };
    let fe_reg = ir.alloc_region(Region::Loop {
        label,
        kind: LoopKind::ForEach {
            elem_var,
            iterable: iterable_val,
            iter_var: Some(iter_var),
        },
        body: rest_body,
    });
    Some((prefix, fe_reg))
}

fn val_as_var(ir: &MethodIr, v: ValueId) -> Option<VarId> {
    if let Some(bv) = ir.val(v).bound_var {
        return Some(bv);
    }
    match ir.val(v).op {
        ValueOp::Var(vid) => Some(vid),
        _ => None,
    }
}

fn val_is_var(ir: &MethodIr, v: ValueId, target: VarId) -> bool {
    val_as_var(ir, v) == Some(target)
}

fn extract_leading_stmt(ir: &mut MethodIr, body: RegionId) -> Option<(StmtId, RegionId)> {
    match ir.region(body).clone() {
        Region::Block { stmts } => {
            let first_pos = stmts
                .iter()
                .position(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))?;
            let first = stmts[first_pos];
            let rem: Vec<StmtId> = stmts[first_pos + 1..].to_vec();
            let rest = if rem.is_empty() {
                ir.alloc_region(Region::Empty)
            } else {
                ir.alloc_region(Region::Block { stmts: rem })
            };
            Some((first, rest))
        }
        Region::Seq(mut items) => {
            let first_idx = items
                .iter()
                .position(|&r| !matches!(ir.region(r), Region::Empty))?;
            let (first, rem_first) = extract_leading_stmt(ir, items[first_idx])?;
            let mut new_items = Vec::with_capacity(items.len());
            if !matches!(ir.region(rem_first), Region::Empty) {
                new_items.push(rem_first);
            }
            new_items.extend(items.drain(first_idx + 1..));
            let rest = match new_items.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => new_items[0],
                _ => ir.alloc_region(Region::Seq(new_items)),
            };
            Some((first, rest))
        }
        _ => None,
    }
}

fn count_value_var_mentions(ir: &MethodIr, root: ValueId, counts: &mut HashMap<VarId, usize>) {
    let mut stack = vec![root];
    let mut seen = HashSet::new();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(bv) = ir.val(v).bound_var {
            *counts.entry(bv).or_insert(0) += 1;
            continue;
        }
        match &ir.val(v).op {
            ValueOp::Var(vid) => *counts.entry(*vid).or_insert(0) += 1,
            ValueOp::Phi { .. } => {}
            op => {
                for c in MethodIr::value_operands(op) {
                    stack.push(c);
                }
            }
        }
    }
}

fn count_stmt_var_mentions(ir: &MethodIr, sid: StmtId, counts: &mut HashMap<VarId, usize>) {
    match &ir.stmt(sid).stmt {
        Stmt::AssignVar { var, value } => {
            *counts.entry(*var).or_insert(0) += 1;
            if ir.val(*value).bound_var == Some(*var) {
                for c in MethodIr::value_operands(&ir.val(*value).op) {
                    count_value_var_mentions(ir, c, counts);
                }
            } else {
                count_value_var_mentions(ir, *value, counts);
            }
        }
        Stmt::CompoundAssign { var, rhs, .. } => {
            *counts.entry(*var).or_insert(0) += 1;
            count_value_var_mentions(ir, *rhs, counts);
        }
        Stmt::IncDec { var, .. } => {
            *counts.entry(*var).or_insert(0) += 1;
        }
        Stmt::Eval(v) => {
            for c in MethodIr::value_operands(&ir.val(*v).op) {
                count_value_var_mentions(ir, c, counts);
            }
        }
        Stmt::PutStatic { value, .. }
        | Stmt::MonitorEnter(value)
        | Stmt::MonitorExit(value) => count_value_var_mentions(ir, *value, counts),
        Stmt::PutField { object, value, .. } => {
            count_value_var_mentions(ir, *object, counts);
            count_value_var_mentions(ir, *value, counts);
        }
        Stmt::ArrayStore {
            array,
            index,
            value,
            ..
        } => {
            count_value_var_mentions(ir, *array, counts);
            count_value_var_mentions(ir, *index, counts);
            count_value_var_mentions(ir, *value, counts);
        }
        Stmt::SuperOrThisInit { args, .. } => {
            for &a in args {
                count_value_var_mentions(ir, a, counts);
            }
        }
        Stmt::StoreSlot { .. } | Stmt::Nop => {}
    }
}

fn count_region_var_mentions(ir: &MethodIr, rid: RegionId, counts: &mut HashMap<VarId, usize>) {
    match ir.region(rid) {
        Region::Empty | Region::Break(_) | Region::Continue(_) | Region::Return(None) => {}
        Region::Block { stmts } => {
            for &sid in stmts {
                count_stmt_var_mentions(ir, sid, counts);
            }
        }
        Region::Seq(items) => {
            for &r in items {
                count_region_var_mentions(ir, r, counts);
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            count_value_var_mentions(ir, *cond, counts);
            count_region_var_mentions(ir, *then_region, counts);
            if let Some(e) = else_region {
                count_region_var_mentions(ir, *e, counts);
            }
        }
        Region::Loop { kind, body, .. } => {
            match kind {
                LoopKind::Infinite => {}
                LoopKind::While { cond } | LoopKind::DoWhile { cond } => {
                    count_value_var_mentions(ir, *cond, counts);
                }
                LoopKind::For { init, cond, update } => {
                    if let Some(i) = init {
                        count_stmt_var_mentions(ir, *i, counts);
                    }
                    count_value_var_mentions(ir, *cond, counts);
                    if let Some(u) = update {
                        count_stmt_var_mentions(ir, *u, counts);
                    }
                }
                LoopKind::ForEach {
                    elem_var,
                    iterable,
                    iter_var,
                } => {
                    *counts.entry(*elem_var).or_insert(0) += 1;
                    if let Some(iv) = iter_var {
                        *counts.entry(*iv).or_insert(0) += 1;
                    }
                    count_value_var_mentions(ir, *iterable, counts);
                }
            }
            count_region_var_mentions(ir, *body, counts);
        }
        Region::Switch {
            selector, cases, ..
        } => {
            count_value_var_mentions(ir, *selector, counts);
            for c in cases {
                count_region_var_mentions(ir, c.body, counts);
            }
        }
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        } => {
            count_region_var_mentions(ir, *try_body, counts);
            for c in catches {
                *counts.entry(c.exception_var).or_insert(0) += 1;
                count_region_var_mentions(ir, c.body, counts);
            }
            if let Some(f) = finally_body {
                count_region_var_mentions(ir, *f, counts);
            }
        }
        Region::TryWithResources {
            resources,
            try_body,
            catches,
            finally_body,
        } => {
            for &(rv, init) in resources {
                *counts.entry(rv).or_insert(0) += 1;
                count_value_var_mentions(ir, init, counts);
            }
            count_region_var_mentions(ir, *try_body, counts);
            for c in catches {
                *counts.entry(c.exception_var).or_insert(0) += 1;
                count_region_var_mentions(ir, c.body, counts);
            }
            if let Some(f) = finally_body {
                count_region_var_mentions(ir, *f, counts);
            }
        }
        Region::Synchronized { monitor, body } => {
            count_value_var_mentions(ir, *monitor, counts);
            count_region_var_mentions(ir, *body, counts);
        }
        Region::LabeledBlock { body, .. } => {
            count_region_var_mentions(ir, *body, counts);
        }
        Region::Return(Some(v)) | Region::Throw(v) => count_value_var_mentions(ir, *v, counts),
    }
}

fn region_writes_var(ir: &MethodIr, rid: RegionId, target: VarId) -> bool {
    match ir.region(rid) {
        Region::Block { stmts } => stmts.iter().any(|&s| match ir.stmt(s).stmt {
            Stmt::AssignVar { var, .. }
            | Stmt::CompoundAssign { var, .. }
            | Stmt::IncDec { var, .. } => var == target,
            _ => false,
        }),
        Region::Seq(items) => items.iter().any(|&r| region_writes_var(ir, r, target)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            region_writes_var(ir, *then_region, target)
                || else_region.map_or(false, |e| region_writes_var(ir, e, target))
        }
        Region::Loop { kind, body, .. } => {
            let hdr = match kind {
                LoopKind::For { init, update, .. } => {
                    let check = |s: StmtId| match ir.stmt(s).stmt {
                        Stmt::AssignVar { var, .. }
                        | Stmt::CompoundAssign { var, .. }
                        | Stmt::IncDec { var, .. } => var == target,
                        _ => false,
                    };
                    init.map_or(false, check) || update.map_or(false, check)
                }
                LoopKind::ForEach { elem_var, .. } => *elem_var == target,
                _ => false,
            };
            hdr || region_writes_var(ir, *body, target)
        }
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| region_writes_var(ir, c.body, target)),
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        } => {
            region_writes_var(ir, *try_body, target)
                || catches
                    .iter()
                    .any(|c| c.exception_var == target || region_writes_var(ir, c.body, target))
                || finally_body.map_or(false, |f| region_writes_var(ir, f, target))
        }
        Region::TryWithResources {
            resources,
            try_body,
            catches,
            finally_body,
        } => {
            resources.iter().any(|&(rv, _)| rv == target)
                || region_writes_var(ir, *try_body, target)
                || catches
                    .iter()
                    .any(|c| c.exception_var == target || region_writes_var(ir, c.body, target))
                || finally_body.map_or(false, |f| region_writes_var(ir, f, target))
        }
        Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
            region_writes_var(ir, *body, target)
        }
        _ => false,
    }
}

/// Recover Java `switch (str)` from javac's 2-switch `hashCode()` + `equals()` bytecode idiom.
fn recover_string_switches(ir: &mut MethodIr, root: RegionId) -> RegionId {
    let mut total_counts = HashMap::new();
    count_region_var_mentions(ir, root, &mut total_counts);
    recover_string_switches_in(ir, root, &total_counts)
}

fn recover_string_switches_in(
    ir: &mut MethodIr,
    rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Seq(items) => {
            let mapped: Vec<RegionId> = items
                .into_iter()
                .map(|r| recover_string_switches_in(ir, r, total_counts))
                .collect();
            let mut out = Vec::with_capacity(mapped.len());
            let mut i = 0;
            while i < mapped.len() {
                if i + 2 < mapped.len() {
                    if let Some((prefix_opt, merged_sw)) = try_fuse_string_switch(
                        ir,
                        mapped[i],
                        mapped[i + 1],
                        mapped[i + 2],
                        total_counts,
                    ) {
                        if let Some(p) = prefix_opt {
                            out.push(p);
                        }
                        out.push(merged_sw);
                        i += 3;
                        continue;
                    }
                }
                out.push(mapped[i]);
                i += 1;
            }
            match out.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => out[0],
                _ => ir.alloc_region(Region::Seq(out)),
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = recover_string_switches_in(ir, then_region, total_counts);
            let e = else_region.map(|er| recover_string_switches_in(ir, er, total_counts));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = recover_string_switches_in(ir, body, total_counts);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = recover_string_switches_in(ir, c.body, total_counts);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_string_switches_in(ir, try_body, total_counts);
            for c in &mut catches {
                c.body = recover_string_switches_in(ir, c.body, total_counts);
            }
            let fb = finally_body.map(|f| recover_string_switches_in(ir, f, total_counts));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = recover_string_switches_in(ir, body, total_counts);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = recover_string_switches_in(ir, body, total_counts);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn try_fuse_string_switch(
    ir: &mut MethodIr,
    init_blk: RegionId,
    hash_sw_rid: RegionId,
    body_sw_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId)> {
    let Region::Block { stmts: prev_stmts } = ir.region(init_blk).clone() else {
        return None;
    };
    if prev_stmts.is_empty() {
        return None;
    }

    // 1. Check `hash_sw`: `switch (str_var.hashCode()) { ... }`
    let Region::Switch {
        selector: hash_sel,
        cases: hash_cases,
        ..
    } = ir.region(hash_sw_rid).clone()
    else {
        return None;
    };
    if hash_cases.is_empty() || ir.val(hash_sel).bound_var.is_some() {
        return None;
    }
    let ValueOp::Invoke {
        owner: h_owner,
        name: h_name,
        receiver: Some(str_recv),
        args: h_args,
        ..
    } = &ir.val(hash_sel).op
    else {
        return None;
    };
    if h_owner != "java/lang/String" || h_name != "hashCode" || !h_args.is_empty() {
        return None;
    }
    let str_recv = *str_recv;
    let str_var = val_as_var(ir, str_recv)?;
    if ir.var(str_var).ty != JType::java_lang_string() {
        return None;
    }

    // 2. Check `body_sw`: `switch (idx_var) { ... }`
    let Region::Switch {
        label: body_label,
        selector: body_sel,
        cases: body_cases,
    } = ir.region(body_sw_rid).clone()
    else {
        return None;
    };
    let idx_var = val_as_var(ir, body_sel)?;
    if idx_var == str_var
        || ir.var(idx_var).ty != JType::Int
        || !matches!(ir.var(idx_var).kind, VarKind::Local | VarKind::Temp)
    {
        return None;
    }

    // 3. Find `idx_var = -1;` (and optional `str_var = str_expr;`) at the tail of `prev_stmts`
    let last_pos = prev_stmts
        .iter()
        .rposition(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))?;
    let second_last_pos = prev_stmts[..last_pos]
        .iter()
        .rposition(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop));

    let is_idx_init = |sid: StmtId| -> bool {
        matches!(
            ir.stmt(sid).stmt,
            Stmt::AssignVar { var, value }
                if var == idx_var && matches!(ir.val(value).op, ValueOp::Const(Literal::Int(-1)))
        )
    };
    let get_str_init = |sid: StmtId| -> Option<ValueId> {
        if let Stmt::AssignVar { var, value } = ir.stmt(sid).stmt {
            if var == str_var
                && matches!(ir.var(str_var).kind, VarKind::Local | VarKind::Temp)
                && ir.val(value).ty == JType::java_lang_string()
                && !matches!(
                    ir.val(value).op,
                    ValueOp::Phi { .. } | ValueOp::CaughtException { .. } | ValueOp::New { .. }
                )
                && (ir.val(value).bound_var.is_none() || ir.val(value).bound_var == Some(str_var))
            {
                return Some(value);
            }
        }
        None
    };

    let (idx_init_sid, str_init_opt, keep_prefix_len) = if is_idx_init(prev_stmts[last_pos]) {
        // `[str_var = expr;] idx_var = -1;`
        if let Some(p2) = second_last_pos {
            if let Some(sv) = get_str_init(prev_stmts[p2]) {
                (prev_stmts[last_pos], Some((prev_stmts[p2], sv)), p2)
            } else {
                (prev_stmts[last_pos], None, last_pos)
            }
        } else {
            (prev_stmts[last_pos], None, last_pos)
        }
    } else if let Some(p2) = second_last_pos {
        // `idx_var = -1; str_var = expr;`
        if is_idx_init(prev_stmts[p2]) {
            if let Some(sv) = get_str_init(prev_stmts[last_pos]) {
                (prev_stmts[p2], Some((prev_stmts[last_pos], sv)), p2)
            } else {
                return None;
            }
        } else {
            return None;
        }
    } else {
        return None;
    };

    // 4. Parse every case of `hash_sw` into `idx -> Vec<String>` and verify exact Java hashCode!
    let mut idx_to_strings: BTreeMap<i32, Vec<String>> = BTreeMap::new();
    let mut seen_strings: HashSet<String> = HashSet::new();
    for hc in &hash_cases {
        if hc.is_default {
            if hc.keys.is_empty() && region_is_empty_or_break(ir, hc.body) {
                continue;
            }
            return None;
        }
        if hc.keys.len() != 1 {
            return None;
        }
        let SwitchCaseKey::Int(expected_hash) = hc.keys[0] else {
            return None;
        };
        let mut pairs: Vec<(String, i32)> = Vec::new();
        if !extract_hash_case_mappings(ir, hc.body, str_var, idx_var, &mut pairs) || pairs.is_empty()
        {
            return None;
        }
        for (lit, case_idx) in pairs {
            if java_string_hash(&lit) != expected_hash || !seen_strings.insert(lit.clone()) {
                return None;
            }
            idx_to_strings.entry(case_idx).or_default().push(lit);
        }
    }
    if idx_to_strings.is_empty() {
        return None;
    }

    // 5. Verify `idx_var` is NEVER used outside `(idx_init_sid, hash_sw, body_sw)` and never inside `body_sw` case bodies!
    for bc in &body_cases {
        let mut bc_counts = HashMap::new();
        count_region_var_mentions(ir, bc.body, &mut bc_counts);
        if bc_counts.get(&idx_var).copied().unwrap_or(0) != 0 {
            return None;
        }
    }
    let mut local_idx_counts = HashMap::new();
    count_stmt_var_mentions(ir, idx_init_sid, &mut local_idx_counts);
    count_region_var_mentions(ir, hash_sw_rid, &mut local_idx_counts);
    count_region_var_mentions(ir, body_sw_rid, &mut local_idx_counts);
    if local_idx_counts.get(&idx_var).copied().unwrap_or(0)
        != total_counts.get(&idx_var).copied().unwrap_or(0)
    {
        return None;
    }

    // 6. Verify every non-default key in `body_sw` maps cleanly to string literal(s) in `idx_to_strings`
    let mut mapped_body_cases: Vec<SwitchCaseRegion> = Vec::with_capacity(body_cases.len());
    let mut used_indices: HashSet<i32> = HashSet::new();
    for bc in &body_cases {
        let mut new_keys: Vec<SwitchCaseKey> = Vec::new();
        for k in &bc.keys {
            let SwitchCaseKey::Int(ci) = *k else {
                return None;
            };
            let lits = idx_to_strings.get(&ci)?;
            used_indices.insert(ci);
            for lit in lits {
                new_keys.push(SwitchCaseKey::String(lit.clone()));
            }
        }
        mapped_body_cases.push(SwitchCaseRegion {
            keys: new_keys,
            is_default: bc.is_default,
            body: bc.body,
        });
    }
    if used_indices.len() != idx_to_strings.len() {
        return None;
    }

    // 7. Decide whether to inline `str_var = str_expr` directly into `switch (str_expr)`
    let mut final_selector = str_recv;
    let mut final_prefix_end = last_pos;
    if let Some((str_sid, str_expr)) = str_init_opt {
        let mut str_local = HashMap::new();
        count_stmt_var_mentions(ir, str_sid, &mut str_local);
        count_region_var_mentions(ir, hash_sw_rid, &mut str_local);
        let mut str_in_body = HashMap::new();
        count_region_var_mentions(ir, body_sw_rid, &mut str_in_body);
        if str_in_body.get(&str_var).copied().unwrap_or(0) == 0
            && str_local.get(&str_var).copied().unwrap_or(0)
                == total_counts.get(&str_var).copied().unwrap_or(0)
        {
            if ir.val(str_expr).bound_var == Some(str_var) {
                ir.val_mut(str_expr).bound_var = None;
            }
            final_selector = str_expr;
            final_prefix_end = keep_prefix_len;
        } else if !is_idx_init(prev_stmts[last_pos]) {
            // Order was `idx_var = -1; str_var = expr;` and `str_var` is still needed!
            // Keep `str_var = expr;` in prefix (without `idx_var = -1;`).
            let mut kept: Vec<StmtId> = prev_stmts[..keep_prefix_len].to_vec();
            kept.push(str_sid);
            let prefix = Some(ir.alloc_region(Region::Block { stmts: kept }));
            let merged = ir.alloc_region(Region::Switch {
                label: body_label,
                selector: final_selector,
                cases: mapped_body_cases,
            });
            return Some((prefix, merged));
        }
    }

    let prefix = if final_prefix_end > 0 {
        Some(ir.alloc_region(Region::Block {
            stmts: prev_stmts[..final_prefix_end].to_vec(),
        }))
    } else {
        None
    };
    let merged = ir.alloc_region(Region::Switch {
        label: body_label,
        selector: final_selector,
        cases: mapped_body_cases,
    });
    Some((prefix, merged))
}

fn java_string_hash(s: &str) -> i32 {
    let mut h: i32 = 0;
    for unit in s.encode_utf16() {
        h = h.wrapping_mul(31).wrapping_add(unit as i32);
    }
    h
}

fn region_is_empty_or_break(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Empty | Region::Break(None) => true,
        Region::Block { stmts } => stmts.iter().all(|&s| matches!(ir.stmt(s).stmt, Stmt::Nop)),
        Region::Seq(items) => items.iter().all(|&r| region_is_empty_or_break(ir, r)),
        _ => false,
    }
}

/// True if `rid` only does optional `idx_var = -1;` (redundant Phi edge-copy) and/or `break;`.
fn region_is_default_exit_break(ir: &MethodIr, rid: RegionId, idx_var: VarId) -> bool {
    match ir.region(rid) {
        Region::Empty | Region::Break(None) => true,
        Region::Block { stmts } => stmts.iter().all(|&s| match ir.stmt(s).stmt {
            Stmt::Nop => true,
            Stmt::AssignVar { var, value } if var == idx_var => {
                matches!(ir.val(value).op, ValueOp::Const(Literal::Int(-1)))
            }
            _ => false,
        }),
        Region::Seq(items) => items
            .iter()
            .all(|&r| region_is_default_exit_break(ir, r, idx_var)),
        _ => false,
    }
}

fn match_string_equals(ir: &MethodIr, cond: ValueId, str_var: VarId) -> Option<(String, bool)> {
    if ir.val(cond).bound_var.is_some() {
        return None;
    }
    let (inner, negated) = match ir.val(cond).op {
        ValueOp::Unary {
            op: crate::ir::UnaryOp::Not,
            operand,
        } if ir.val(operand).bound_var.is_none() => (operand, true),
        _ => (cond, false),
    };
    let ValueOp::Invoke {
        owner,
        name,
        receiver: Some(recv),
        args,
        ..
    } = &ir.val(inner).op
    else {
        return None;
    };
    if name != "equals" || args.len() != 1 || (owner != "java/lang/String" && owner != "java/lang/Object") {
        return None;
    }
    if val_is_var(ir, *recv, str_var) {
        if let ValueOp::Const(Literal::String(s)) = &ir.val(args[0]).op {
            return Some((s.clone(), negated));
        }
    }
    if val_is_var(ir, args[0], str_var) {
        if let ValueOp::Const(Literal::String(s)) = &ir.val(*recv).op {
            return Some((s.clone(), negated));
        }
    }
    None
}

fn extract_single_idx_assign(ir: &MethodIr, rid: RegionId, idx_var: VarId) -> Option<i32> {
    match ir.region(rid) {
        Region::Block { stmts } => {
            let live: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            if live.len() != 1 {
                return None;
            }
            match ir.stmt(live[0]).stmt {
                Stmt::AssignVar { var, value } if var == idx_var => match ir.val(value).op {
                    ValueOp::Const(Literal::Int(k)) if k >= 0 => Some(k),
                    _ => None,
                },
                _ => None,
            }
        }
        Region::Seq(items) => {
            let mut found: Option<i32> = None;
            for &r in items {
                if region_is_empty_or_break(ir, r) {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = extract_single_idx_assign(ir, r, idx_var);
                found?;
            }
            found
        }
        _ => None,
    }
}

fn extract_hash_case_mappings(
    ir: &MethodIr,
    rid: RegionId,
    str_var: VarId,
    idx_var: VarId,
    out: &mut Vec<(String, i32)>,
) -> bool {
    if region_is_default_exit_break(ir, rid, idx_var) {
        return true;
    }
    match ir.region(rid) {
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let Some((lit, negated)) = match_string_equals(ir, *cond, str_var) else {
                return false;
            };
            if !negated {
                let Some(k) = extract_single_idx_assign(ir, *then_region, idx_var) else {
                    return false;
                };
                out.push((lit, k));
                if let Some(er) = else_region {
                    extract_hash_case_mappings(ir, *er, str_var, idx_var, out)
                } else {
                    true
                }
            } else {
                // `if (!s.equals("lit")) { <break or nested hash collision chain> } else { idx = K; break; }`
                let Some(er) = else_region else {
                    return false;
                };
                let Some(k) = extract_single_idx_assign(ir, *er, idx_var) else {
                    return false;
                };
                out.push((lit, k));
                extract_hash_case_mappings(ir, *then_region, str_var, idx_var, out)
            }
        }
        Region::Seq(items) => {
            let mut j = 0;
            while j < items.len() {
                if region_is_default_exit_break(ir, items[j], idx_var) {
                    j += 1;
                    continue;
                }
                if let Region::If {
                    cond,
                    then_region,
                    else_region: None,
                } = ir.region(items[j])
                {
                    if let Some((lit, true)) = match_string_equals(ir, *cond, str_var) {
                        if region_is_default_exit_break(ir, *then_region, idx_var)
                            && j + 1 < items.len()
                        {
                            if let Some(k) = extract_single_idx_assign(ir, items[j + 1], idx_var) {
                                out.push((lit, k));
                                j += 2;
                                continue;
                            }
                        }
                    }
                }
                if !extract_hash_case_mappings(ir, items[j], str_var, idx_var, out) {
                    return false;
                }
                j += 1;
            }
            true
        }
        _ => false,
    }
}

/// For JDK 25+ JEP 492 constructors with pre-super guards (`assert cond; super(...);`),
/// flatten `if (cond) { super(...); ... } else { throw ...; }` into `if (!cond) { throw ...; } super(...); ...`
/// so `super(...)` stays at top-level constructor scope as required by Java syntax.
fn unwrap_ctor_super_guard(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    if !ir.is_constructor {
        return rid;
    }
    match ir.region(rid).clone() {
        Region::If {
            cond,
            then_region,
            else_region: Some(else_r),
        } => {
            if region_always_exits(ir, else_r) && region_contains_super_or_this_init(ir, then_region)
            {
                let neg = negate_condition(ir, cond);
                let guard = ir.alloc_region(Region::If {
                    cond: neg,
                    then_region: else_r,
                    else_region: None,
                });
                let tail = unwrap_ctor_super_guard(ir, then_region);
                ir.alloc_region(Region::Seq(vec![guard, tail]))
            } else if region_always_exits(ir, then_region)
                && region_contains_super_or_this_init(ir, else_r)
            {
                let guard = ir.alloc_region(Region::If {
                    cond,
                    then_region,
                    else_region: None,
                });
                let tail = unwrap_ctor_super_guard(ir, else_r);
                ir.alloc_region(Region::Seq(vec![guard, tail]))
            } else {
                rid
            }
        }
        Region::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for r in items {
                out.push(unwrap_ctor_super_guard(ir, r));
            }
            ir.alloc_region(Region::Seq(out))
        }
        _ => rid,
    }
}

fn region_contains_super_or_this_init(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Block { stmts } => stmts
            .iter()
            .any(|&s| matches!(ir.stmt(s).stmt, Stmt::SuperOrThisInit { .. })),
        Region::Seq(items) => items
            .iter()
            .any(|&r| region_contains_super_or_this_init(ir, r)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            region_contains_super_or_this_init(ir, *then_region)
                || else_region.map_or(false, |e| region_contains_super_or_this_init(ir, e))
        }
        _ => false,
    }
}

/// Flatten nested `Seq`s and merge consecutive `Region::Block` siblings so multi-statement
/// syntax sugar (`for-each`, `String switch`, `try-with-resources`) sees contiguous init statements.
fn flatten_adjacent_blocks(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    match ir.region(rid).clone() {
        Region::Seq(items) => {
            let mut flat: Vec<RegionId> = Vec::with_capacity(items.len());
            for r in items {
                let nr = flatten_adjacent_blocks(ir, r);
                match ir.region(nr).clone() {
                    Region::Empty => {}
                    Region::Seq(sub) => flat.extend(sub),
                    _ => flat.push(nr),
                }
            }
            let mut merged: Vec<RegionId> = Vec::with_capacity(flat.len());
            for r in flat {
                if let (Some(&last_r), Region::Block { stmts: cur_stmts }) =
                    (merged.last(), ir.region(r).clone())
                {
                    if let Region::Block {
                        stmts: mut prev_stmts,
                    } = ir.region(last_r).clone()
                    {
                        prev_stmts.extend(cur_stmts);
                        let comb = ir.alloc_region(Region::Block { stmts: prev_stmts });
                        *merged.last_mut().unwrap() = comb;
                        continue;
                    }
                }
                merged.push(r);
            }
            match merged.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => merged[0],
                _ => ir.alloc_region(Region::Seq(merged)),
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = flatten_adjacent_blocks(ir, then_region);
            let e = else_region.map(|er| flatten_adjacent_blocks(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = flatten_adjacent_blocks(ir, body);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = flatten_adjacent_blocks(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = flatten_adjacent_blocks(ir, try_body);
            for c in &mut catches {
                c.body = flatten_adjacent_blocks(ir, c.body);
            }
            let fb = finally_body.map(|f| flatten_adjacent_blocks(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = flatten_adjacent_blocks(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = flatten_adjacent_blocks(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

/// Recover Java `try (Type res = init) { ... }` from both JDK 9+ (simplified close+addSuppressed)
/// and JDK 8 (primary `Throwable = null` + nested try/catch) bytecode idioms, then collapse nested
/// multi-resource TWRs, enclosing catch/finally clauses, and trailing `v = expr; } return v;`.
fn recover_try_with_resources(ir: &mut MethodIr, root: RegionId) -> RegionId {
    let mut total_counts = HashMap::new();
    count_region_var_mentions(ir, root, &mut total_counts);
    recover_twr_in(ir, root, &total_counts)
}

fn recover_twr_in(
    ir: &mut MethodIr,
    rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Seq(items) => {
            let mapped: Vec<RegionId> = items
                .into_iter()
                .map(|r| recover_twr_in(ir, r, total_counts))
                .collect();
            let mut out: Vec<RegionId> = Vec::with_capacity(mapped.len());
            let mut i = 0;
            while i < mapped.len() {
                if i + 2 < mapped.len() {
                    if let Some((prefix_opt, twr_reg, rem_after_opt)) = try_match_twr_triple(
                        ir,
                        mapped[i],
                        mapped[i + 1],
                        mapped[i + 2],
                        total_counts,
                    ) {
                        if let Some(p) = prefix_opt {
                            out.push(p);
                        }
                        out.push(twr_reg);
                        if let Some(rem) = rem_after_opt {
                            // Try fusing immediate `return ret_var;` right into `twr_reg`!
                            if !try_fuse_twr_trailing_return(ir, out.last_mut().unwrap(), rem, total_counts)
                            {
                                out.push(rem);
                            }
                        }
                        i += 3;
                        continue;
                    }
                }
                // Also fuse `TryWithResources` directly followed by `Return(Some(rv))` in `Seq`!
                if let Some(last_r) = out.last_mut() {
                    if try_fuse_twr_trailing_return(ir, last_r, mapped[i], total_counts) {
                        i += 1;
                        continue;
                    }
                }
                out.push(mapped[i]);
                i += 1;
            }
            match out.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => out[0],
                _ => ir.alloc_region(Region::Seq(out)),
            }
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_twr_in(ir, try_body, total_counts);
            for c in &mut catches {
                c.body = recover_twr_in(ir, c.body, total_counts);
            }
            let fb = finally_body.map(|f| recover_twr_in(ir, f, total_counts));
            // Collapse `try { try (Res r = ...) { body } } catch (SpecificEx e) { ... }` into one `TryWithResources`!
            // Do NOT collapse a single `catch (Throwable)` here so an enclosing outer TWR resource can match first!
            let is_single_catch_all = catches.len() == 1
                && is_catch_all_or_throwable(&catches[0].catch_type)
                && fb.is_none();
            if !is_single_catch_all {
                if let Region::TryWithResources {
                    resources,
                    try_body: inner_tb,
                    catches: inner_catches,
                    finally_body: None,
                } = ir.region(tb).clone()
                {
                    if inner_catches.is_empty() {
                        return ir.alloc_region(Region::TryWithResources {
                            resources,
                            try_body: inner_tb,
                            catches,
                            finally_body: fb,
                        });
                    }
                }
            }
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = recover_twr_in(ir, then_region, total_counts);
            let e = else_region.map(|er| recover_twr_in(ir, er, total_counts));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = recover_twr_in(ir, body, total_counts);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = recover_twr_in(ir, c.body, total_counts);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = recover_twr_in(ir, body, total_counts);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = recover_twr_in(ir, body, total_counts);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn try_match_twr_triple(
    ir: &mut MethodIr,
    init_blk: RegionId,
    try_rid: RegionId,
    after_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId, Option<RegionId>)> {
    let Region::Block { stmts: prev_stmts } = ir.region(init_blk).clone() else {
        return None;
    };
    let live_indices: Vec<usize> = prev_stmts
        .iter()
        .enumerate()
        .filter(|(_, &s)| !matches!(ir.stmt(s).stmt, Stmt::Nop))
        .map(|(i, _)| i)
        .collect();
    if live_indices.is_empty() {
        return None;
    }

    // Try JDK 9+ pattern first: `[res = init]`, `try { body } catch (Throwable e0) { [if (res != null)] try { res.close(); } catch (Throwable e1) { e0.addSuppressed(e1); } throw e0; }`, `[if (res != null)] res.close();`
    if let Some(res) =
        try_match_jdk9_twr(ir, &prev_stmts, &live_indices, try_rid, after_rid, total_counts)
    {
        return Some(res);
    }

    // Try JDK 8 pattern: `[res = init; primary = null;]`, `try { try { body } catch (Throwable e1) { primary = e1; throw e1; } } catch (Throwable e2) { if (res != null) ... throw e2; }`, `[if (res != null)] res.close();`
    if live_indices.len() >= 2 {
        if let Some(res) =
            try_match_jdk8_twr(ir, &prev_stmts, &live_indices, try_rid, after_rid, total_counts)
        {
            return Some(res);
        }
    }

    None
}

fn is_valid_twr_resource(ir: &MethodIr, res_var: VarId, init_expr: ValueId) -> bool {
    if !matches!(ir.var(res_var).kind, VarKind::Local | VarKind::Temp) {
        return false;
    }
    if !matches!(
        &ir.var(res_var).ty,
        JType::Object(c) if c != "java/lang/Object" && c != "java/lang/Throwable"
    ) {
        return false;
    }
    if matches!(
        ir.val(init_expr).op,
        ValueOp::Phi { .. } | ValueOp::CaughtException { .. } | ValueOp::New { .. }
    ) {
        return false;
    }
    if !(ir.val(init_expr).bound_var.is_none() || ir.val(init_expr).bound_var == Some(res_var)) {
        return false;
    }
    let mut init_counts = HashMap::new();
    if ir.val(init_expr).bound_var == Some(res_var) {
        for c in MethodIr::value_operands(&ir.val(init_expr).op) {
            count_value_var_mentions(ir, c, &mut init_counts);
        }
    } else {
        count_value_var_mentions(ir, init_expr, &mut init_counts);
    }
    init_counts.get(&res_var).copied().unwrap_or(0) == 0
}

fn is_catch_all_or_throwable(ct: &Option<String>) -> bool {
    ct.is_none() || ct.as_deref() == Some("java/lang/Throwable")
}

fn try_match_jdk9_twr(
    ir: &mut MethodIr,
    prev_stmts: &[StmtId],
    live_indices: &[usize],
    try_rid: RegionId,
    after_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId, Option<RegionId>)> {
    let init_idx = *live_indices.last()?;
    let init_sid = prev_stmts[init_idx];
    let Stmt::AssignVar {
        var: res_var,
        value: init_expr,
    } = ir.stmt(init_sid).stmt
    else {
        return None;
    };
    if !is_valid_twr_resource(ir, res_var, init_expr) {
        return None;
    }

    let Region::TryCatch {
        try_body,
        catches,
        finally_body: None,
    } = ir.region(try_rid).clone()
    else {
        return None;
    };
    if catches.len() != 1 || !is_catch_all_or_throwable(&catches[0].catch_type) {
        return None;
    }
    if !match_jdk9_twr_catch(ir, catches[0].body, res_var, catches[0].exception_var) {
        return None;
    }
    if region_has_escaping_exit(ir, try_body, 0) || region_writes_var(ir, try_body, res_var) {
        return None;
    }

    let (close_consumed_counts, rem_after_opt) = peel_leading_close(ir, after_rid, res_var)?;

    // Verify `res_var` is NEVER referenced anywhere outside `(init_sid, try_rid, close_part)`!
    let mut local_counts = close_consumed_counts;
    count_stmt_var_mentions(ir, init_sid, &mut local_counts);
    count_region_var_mentions(ir, try_rid, &mut local_counts);
    if local_counts.get(&res_var).copied().unwrap_or(0)
        != total_counts.get(&res_var).copied().unwrap_or(0)
    {
        return None;
    }

    let prefix = if init_idx > 0 {
        Some(ir.alloc_region(Region::Block {
            stmts: prev_stmts[..init_idx].to_vec(),
        }))
    } else {
        None
    };
    let twr_reg = build_merged_twr(ir, res_var, init_expr, try_body);
    Some((prefix, twr_reg, rem_after_opt))
}

fn try_match_jdk8_twr(
    ir: &mut MethodIr,
    prev_stmts: &[StmtId],
    live_indices: &[usize],
    try_rid: RegionId,
    after_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> Option<(Option<RegionId>, RegionId, Option<RegionId>)> {
    let prim_idx = live_indices[live_indices.len() - 1];
    let res_idx = live_indices[live_indices.len() - 2];
    let prim_sid = prev_stmts[prim_idx];
    let res_sid = prev_stmts[res_idx];

    let Stmt::AssignVar {
        var: primary_var,
        value: prim_val,
    } = ir.stmt(prim_sid).stmt
    else {
        return None;
    };
    if !matches!(ir.val(prim_val).op, ValueOp::Const(Literal::Null))
        || ir.var(primary_var).ty != JType::java_lang_throwable()
        || !matches!(ir.var(primary_var).kind, VarKind::Local | VarKind::Temp)
    {
        return None;
    }

    let Stmt::AssignVar {
        var: res_var,
        value: init_expr,
    } = ir.stmt(res_sid).stmt
    else {
        return None;
    };
    if res_var == primary_var || !is_valid_twr_resource(ir, res_var, init_expr) {
        return None;
    }

    // Outer try: `try { inner_try } catch (Throwable e2) { if (res != null) ... throw e2; }`
    let Region::TryCatch {
        try_body: outer_try_body,
        catches: outer_catches,
        finally_body: None,
    } = ir.region(try_rid).clone()
    else {
        return None;
    };
    if outer_catches.len() != 1 || !is_catch_all_or_throwable(&outer_catches[0].catch_type) {
        return None;
    }

    // Inner try: `try { real_body } catch (Throwable e1) { primary = e1; throw e1; }`
    let Region::TryCatch {
        try_body: real_body,
        catches: inner_catches,
        finally_body: None,
    } = ir.region(outer_try_body).clone()
    else {
        return None;
    };
    if inner_catches.len() != 1 || !is_catch_all_or_throwable(&inner_catches[0].catch_type) {
        return None;
    }
    if !match_jdk8_inner_catch(ir, inner_catches[0].body, primary_var, inner_catches[0].exception_var)
    {
        return None;
    }
    if !match_jdk8_outer_catch(
        ir,
        outer_catches[0].body,
        res_var,
        primary_var,
        outer_catches[0].exception_var,
    ) {
        return None;
    }
    if region_has_escaping_exit(ir, real_body, 0) || region_writes_var(ir, real_body, res_var) {
        return None;
    }

    let (close_consumed_counts, rem_after_opt) = peel_leading_close(ir, after_rid, res_var)?;

    // Verify `primary_var` is unused in `real_body` and unused outside, AND `res_var` is unused outside!
    let mut body_counts = HashMap::new();
    count_region_var_mentions(ir, real_body, &mut body_counts);
    if body_counts.get(&primary_var).copied().unwrap_or(0) != 0 {
        return None;
    }

    let mut local_counts = close_consumed_counts;
    count_stmt_var_mentions(ir, res_sid, &mut local_counts);
    count_stmt_var_mentions(ir, prim_sid, &mut local_counts);
    count_region_var_mentions(ir, try_rid, &mut local_counts);
    if local_counts.get(&res_var).copied().unwrap_or(0)
        != total_counts.get(&res_var).copied().unwrap_or(0)
        || local_counts.get(&primary_var).copied().unwrap_or(0)
            != total_counts.get(&primary_var).copied().unwrap_or(0)
    {
        return None;
    }

    let prefix = if res_idx > 0 {
        Some(ir.alloc_region(Region::Block {
            stmts: prev_stmts[..res_idx].to_vec(),
        }))
    } else {
        None
    };
    let twr_reg = build_merged_twr(ir, res_var, init_expr, real_body);
    Some((prefix, twr_reg, rem_after_opt))
}

fn build_merged_twr(
    ir: &mut MethodIr,
    res_var: VarId,
    init_expr: ValueId,
    try_body: RegionId,
) -> RegionId {
    // Collapse nested `try (R1 r1 = e1) { try (R2 r2 = e2) { body } }` into `try (R1 r1 = e1; R2 r2 = e2) { body }`!
    if let Region::TryWithResources {
        resources: inner_res,
        try_body: inner_body,
        catches,
        finally_body: None,
    } = ir.region(try_body).clone()
    {
        if catches.is_empty() {
            let mut combined = Vec::with_capacity(1 + inner_res.len());
            combined.push((res_var, init_expr));
            combined.extend(inner_res);
            return ir.alloc_region(Region::TryWithResources {
                resources: combined,
                try_body: inner_body,
                catches: Vec::new(),
                finally_body: None,
            });
        }
    }
    ir.alloc_region(Region::TryWithResources {
        resources: vec![(res_var, init_expr)],
        try_body,
        catches: Vec::new(),
        finally_body: None,
    })
}

fn is_close_stmt(ir: &MethodIr, sid: StmtId, res_var: VarId) -> bool {
    let Stmt::Eval(v) = ir.stmt(sid).stmt else {
        return false;
    };
    matches!(
        &ir.val(v).op,
        ValueOp::Invoke {
            name,
            receiver: Some(r),
            args,
            ..
        } if name == "close" && args.is_empty() && val_is_var(ir, *r, res_var)
    )
}

fn is_single_close_region(ir: &MethodIr, rid: RegionId, res_var: VarId) -> bool {
    match ir.region(rid) {
        Region::Block { stmts } => {
            let live: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            live.len() == 1 && is_close_stmt(ir, live[0], res_var)
        }
        Region::Seq(items) => {
            let live: Vec<RegionId> = items
                .iter()
                .copied()
                .filter(|&r| !matches!(ir.region(r), Region::Empty))
                .collect();
            live.len() == 1 && is_single_close_region(ir, live[0], res_var)
        }
        _ => false,
    }
}

fn is_null_check(ir: &MethodIr, cond: ValueId, target_var: VarId, expect_ne_null: bool) -> bool {
    if ir.val(cond).bound_var.is_some() {
        return false;
    }
    let ValueOp::Binary { op, lhs, rhs } = ir.val(cond).op else {
        return false;
    };
    let expected_op = if expect_ne_null {
        crate::ir::BinOp::Ne
    } else {
        crate::ir::BinOp::Eq
    };
    if op != expected_op {
        return false;
    }
    (val_is_var(ir, lhs, target_var) && matches!(ir.val(rhs).op, ValueOp::Const(Literal::Null)))
        || (val_is_var(ir, rhs, target_var)
            && matches!(ir.val(lhs).op, ValueOp::Const(Literal::Null)))
}

fn is_suppressed_close_try(
    ir: &MethodIr,
    rid: RegionId,
    res_var: VarId,
    primary_var: VarId,
) -> bool {
    let Region::TryCatch {
        try_body,
        catches,
        finally_body: None,
    } = ir.region(rid)
    else {
        return false;
    };
    if catches.len() != 1 || !is_catch_all_or_throwable(&catches[0].catch_type) {
        return false;
    }
    if !is_single_close_region(ir, *try_body, res_var) {
        return false;
    }
    let sup_var = catches[0].exception_var;
    is_single_add_suppressed_region(ir, catches[0].body, primary_var, sup_var)
}

fn is_single_add_suppressed_region(
    ir: &MethodIr,
    rid: RegionId,
    primary_var: VarId,
    sup_var: VarId,
) -> bool {
    match ir.region(rid) {
        Region::Block { stmts } => {
            let live: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            if live.len() != 1 {
                return false;
            }
            let Stmt::Eval(v) = ir.stmt(live[0]).stmt else {
                return false;
            };
            matches!(
                &ir.val(v).op,
                ValueOp::Invoke {
                    name,
                    receiver: Some(r),
                    args,
                    ..
                } if name == "addSuppressed"
                    && args.len() == 1
                    && val_is_var(ir, *r, primary_var)
                    && val_is_var(ir, args[0], sup_var)
            )
        }
        Region::Seq(items) => {
            let live: Vec<RegionId> = items
                .iter()
                .copied()
                .filter(|&r| !matches!(ir.region(r), Region::Empty))
                .collect();
            live.len() == 1 && is_single_add_suppressed_region(ir, live[0], primary_var, sup_var)
        }
        _ => false,
    }
}

fn match_jdk9_twr_catch(
    ir: &MethodIr,
    catch_body: RegionId,
    res_var: VarId,
    ex_var: VarId,
) -> bool {
    let Region::Seq(items) = ir.region(catch_body) else {
        return false;
    };
    let live: Vec<RegionId> = items
        .iter()
        .copied()
        .filter(|&r| !matches!(ir.region(r), Region::Empty))
        .collect();
    if live.len() != 2 {
        return false;
    }
    let matches_close_part = match ir.region(live[0]) {
        Region::TryCatch { .. } => is_suppressed_close_try(ir, live[0], res_var, ex_var),
        Region::If {
            cond,
            then_region,
            else_region: None,
        } => {
            is_null_check(ir, *cond, res_var, true)
                && is_suppressed_close_try(ir, *then_region, res_var, ex_var)
        }
        _ => false,
    };
    let matches_rethrow = matches!(ir.region(live[1]), Region::Throw(v) if val_is_var(ir, *v, ex_var));
    matches_close_part && matches_rethrow
}

fn match_jdk8_inner_catch(
    ir: &MethodIr,
    catch_body: RegionId,
    primary_var: VarId,
    ex_var: VarId,
) -> bool {
    let Region::Seq(items) = ir.region(catch_body) else {
        return false;
    };
    let live: Vec<RegionId> = items
        .iter()
        .copied()
        .filter(|&r| !matches!(ir.region(r), Region::Empty))
        .collect();
    if live.len() != 2 {
        return false;
    }
    let assigns_primary = match ir.region(live[0]) {
        Region::Block { stmts } => {
            let ls: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            ls.len() == 1
                && matches!(
                    ir.stmt(ls[0]).stmt,
                    Stmt::AssignVar { var, value } if var == primary_var && val_is_var(ir, value, ex_var)
                )
        }
        _ => false,
    };
    let rethrows = matches!(ir.region(live[1]), Region::Throw(v) if val_is_var(ir, *v, ex_var));
    assigns_primary && rethrows
}

fn match_jdk8_outer_catch(
    ir: &MethodIr,
    catch_body: RegionId,
    res_var: VarId,
    primary_var: VarId,
    ex_var: VarId,
) -> bool {
    let Region::Seq(items) = ir.region(catch_body) else {
        return false;
    };
    let live: Vec<RegionId> = items
        .iter()
        .copied()
        .filter(|&r| !matches!(ir.region(r), Region::Empty))
        .collect();
    if live.len() != 2 {
        return false;
    }
    let matches_branch = |inner: RegionId| -> bool {
        let Region::If {
            cond,
            then_region,
            else_region: Some(else_r),
        } = ir.region(inner)
        else {
            return false;
        };
        if is_null_check(ir, *cond, primary_var, false) {
            is_single_close_region(ir, *then_region, res_var)
                && is_suppressed_close_try(ir, *else_r, res_var, primary_var)
        } else if is_null_check(ir, *cond, primary_var, true) {
            is_suppressed_close_try(ir, *then_region, res_var, primary_var)
                && is_single_close_region(ir, *else_r, res_var)
        } else {
            false
        }
    };
    let matches_close_part = match ir.region(live[0]) {
        Region::If {
            cond,
            then_region,
            else_region: None,
        } if is_null_check(ir, *cond, res_var, true) => matches_branch(*then_region),
        _ => matches_branch(live[0]),
    };
    let rethrows = matches!(ir.region(live[1]), Region::Throw(v) if val_is_var(ir, *v, ex_var));
    matches_close_part && rethrows
}

fn peel_leading_close(
    ir: &mut MethodIr,
    rid: RegionId,
    res_var: VarId,
) -> Option<(HashMap<VarId, usize>, Option<RegionId>)> {
    match ir.region(rid).clone() {
        Region::Block { stmts } => {
            let first_pos = stmts
                .iter()
                .position(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))?;
            if !is_close_stmt(ir, stmts[first_pos], res_var) {
                return None;
            }
            let mut counts = HashMap::new();
            count_stmt_var_mentions(ir, stmts[first_pos], &mut counts);
            let rem = if first_pos + 1 < stmts.len() {
                Some(ir.alloc_region(Region::Block {
                    stmts: stmts[first_pos + 1..].to_vec(),
                }))
            } else {
                None
            };
            Some((counts, rem))
        }
        Region::If {
            cond,
            then_region,
            else_region: None,
        } if is_null_check(ir, cond, res_var, true)
            && is_single_close_region(ir, then_region, res_var) =>
        {
            let mut counts = HashMap::new();
            count_region_var_mentions(ir, rid, &mut counts);
            Some((counts, None))
        }
        Region::Seq(mut items) => {
            let first_idx = items
                .iter()
                .position(|&r| !matches!(ir.region(r), Region::Empty))?;
            let (counts, rem_first) = peel_leading_close(ir, items[first_idx], res_var)?;
            let mut rest = Vec::with_capacity(items.len());
            if let Some(rf) = rem_first {
                rest.push(rf);
            }
            rest.extend(items.drain(first_idx + 1..));
            let rem = match rest.len() {
                0 => None,
                1 => Some(rest[0]),
                _ => Some(ir.alloc_region(Region::Seq(rest))),
            };
            Some((counts, rem))
        }
        _ => None,
    }
}

fn region_has_escaping_exit(ir: &MethodIr, rid: RegionId, break_depth: usize) -> bool {
    match ir.region(rid) {
        Region::Return(_) => true,
        Region::Break(None) | Region::Continue(None) => break_depth == 0,
        Region::Break(Some(_)) | Region::Continue(Some(_)) => true,
        Region::Seq(items) => items
            .iter()
            .any(|&r| region_has_escaping_exit(ir, r, break_depth)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            region_has_escaping_exit(ir, *then_region, break_depth)
                || else_region.map_or(false, |e| region_has_escaping_exit(ir, e, break_depth))
        }
        Region::Loop { body, .. } => region_has_escaping_exit(ir, *body, break_depth + 1),
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| region_has_escaping_exit(ir, c.body, break_depth + 1)),
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        }
        | Region::TryWithResources {
            try_body,
            catches,
            finally_body,
            ..
        } => {
            region_has_escaping_exit(ir, *try_body, break_depth)
                || catches
                    .iter()
                    .any(|c| region_has_escaping_exit(ir, c.body, break_depth))
                || finally_body.map_or(false, |f| region_has_escaping_exit(ir, f, break_depth))
        }
        Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
            region_has_escaping_exit(ir, *body, break_depth)
        }
        _ => false,
    }
}

/// Fuse `try (Res r = init) { ... rv = expr; } return rv;` -> `try (Res r = init) { ... return expr; }`
/// when `rv` is a single-use temp local matching the method return type.
fn try_fuse_twr_trailing_return(
    ir: &mut MethodIr,
    twr_slot: &mut RegionId,
    next_rid: RegionId,
    total_counts: &HashMap<VarId, usize>,
) -> bool {
    let Region::Return(Some(ret_v)) = ir.region(next_rid).clone() else {
        return false;
    };
    let Some(rv) = val_as_var(ir, ret_v) else {
        return false;
    };
    if !matches!(ir.var(rv).kind, VarKind::Local | VarKind::Temp)
        || ir.var(rv).ty != ir.return_type
        || total_counts.get(&rv).copied().unwrap_or(0) != 2
    {
        return false;
    }
    let Region::TryWithResources {
        resources,
        try_body,
        catches,
        finally_body: None,
    } = ir.region(*twr_slot).clone()
    else {
        return false;
    };
    if !catches.is_empty() {
        return false;
    }
    let Some((new_body, ret_expr)) = replace_trailing_var_assign_with_return(ir, try_body, rv)
    else {
        return false;
    };
    let _ = ret_expr;
    *twr_slot = ir.alloc_region(Region::TryWithResources {
        resources,
        try_body: new_body,
        catches,
        finally_body: None,
    });
    true
}

fn replace_trailing_var_assign_with_return(
    ir: &mut MethodIr,
    rid: RegionId,
    target_var: VarId,
) -> Option<(RegionId, ValueId)> {
    match ir.region(rid).clone() {
        Region::Block { mut stmts } => {
            let last_pos = stmts
                .iter()
                .rposition(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))?;
            let Stmt::AssignVar { var, value } = ir.stmt(stmts[last_pos]).stmt else {
                return None;
            };
            if var != target_var
                || ir.val(value).ty != ir.var(target_var).ty
                || matches!(
                    ir.val(value).op,
                    ValueOp::Phi { .. } | ValueOp::CaughtException { .. } | ValueOp::New { .. }
                )
            {
                return None;
            }
            if ir.val(value).bound_var == Some(target_var) {
                ir.val_mut(value).bound_var = None;
            }
            stmts.truncate(last_pos);
            let ret_r = ir.alloc_region(Region::Return(Some(value)));
            let new_r = if stmts.is_empty() {
                ret_r
            } else {
                let blk = ir.alloc_region(Region::Block { stmts });
                ir.alloc_region(Region::Seq(vec![blk, ret_r]))
            };
            Some((new_r, value))
        }
        Region::Seq(mut items) => {
            let last_pos = items
                .iter()
                .rposition(|&r| !matches!(ir.region(r), Region::Empty))?;
            let (new_last, val) =
                replace_trailing_var_assign_with_return(ir, items[last_pos], target_var)?;
            items[last_pos] = new_last;
            Some((ir.alloc_region(Region::Seq(items)), val))
        }
        _ => None,
    }
}

/// Recover clean `try { ... } [catch ...] finally { stmt; }` from javac's duplicated catch-all
/// `try { ... } catch (Throwable e0) { stmt; throw e0; } stmt;` pattern (e.g. `lock.unlock()`,
/// `stream.close()`, or `static final` field initialization in `<clinit>`).
fn recover_simple_finally(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    match ir.region(rid).clone() {
        Region::Seq(items) => {
            let mut work: Vec<RegionId> = items
                .into_iter()
                .map(|r| recover_simple_finally(ir, r))
                .collect();
            // Process right-to-left so trailing `try/finally` blocks are already recovered before
            // an earlier `try/catch/finally` compares its inlined post-cleanup continuation tail!
            let mut i = work.len();
            while i > 0 {
                i -= 1;
                if i + 1 < work.len() {
                    if let Some((merged_try, consumed, rem_opt)) =
                        try_match_simple_finally(ir, work[i], &work[i + 1..])
                    {
                        let mut repl = Vec::with_capacity(2);
                        repl.push(merged_try);
                        if let Some(rem) = rem_opt {
                            repl.push(rem);
                        }
                        work.splice(i..=i + consumed, repl);
                    }
                }
            }
            match work.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => work[0],
                _ => ir.alloc_region(Region::Seq(work)),
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = recover_simple_finally(ir, then_region);
            let e = else_region.map(|er| recover_simple_finally(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = recover_simple_finally(ir, body);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = recover_simple_finally(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_simple_finally(ir, try_body);
            for c in &mut catches {
                c.body = recover_simple_finally(ir, c.body);
            }
            let fb = finally_body.map(|f| recover_simple_finally(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::TryWithResources {
            resources,
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = recover_simple_finally(ir, try_body);
            for c in &mut catches {
                c.body = recover_simple_finally(ir, c.body);
            }
            let fb = finally_body.map(|f| recover_simple_finally(ir, f));
            ir.alloc_region(Region::TryWithResources {
                resources,
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = recover_simple_finally(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = recover_simple_finally(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct SplitSlotMatch {
    /// At most one `(normal_var -> catch_all_var)` split-slot mapping on the same JVM slot.
    pair: Option<(VarId, VarId)>,
}

fn try_match_simple_finally(
    ir: &mut MethodIr,
    try_rid: RegionId,
    after_slice: &[RegionId],
) -> Option<(RegionId, usize, Option<RegionId>)> {
    let Region::TryCatch {
        try_body,
        catches,
        finally_body: None,
    } = ir.region(try_rid).clone()
    else {
        return None;
    };
    if catches.is_empty() || after_slice.is_empty() {
        return None;
    }
    let last_idx = catches.len() - 1;
    if catches[last_idx].catch_type.is_some() {
        return None;
    }
    // Preceding catches must all be typed (not catch-all).
    if catches[..last_idx].iter().any(|c| c.catch_type.is_none()) {
        return None;
    }

    let ex_var = catches[last_idx].exception_var;
    let cleanup_items = extract_cleanup_before_rethrow(ir, catches[last_idx].body, ex_var)?;

    // Ensure `ex_var` is not referenced inside the extracted cleanup body itself.
    let mut cleanup_counts = HashMap::new();
    for &cr in &cleanup_items {
        count_region_var_mentions(ir, cr, &mut cleanup_counts);
    }
    if cleanup_counts.get(&ex_var).copied().unwrap_or(0) != 0 {
        return None;
    }

    // Case 1: General `try { ... } [catch (T e) { ... }] finally { cleanup... }`
    // Supports single-statement, multi-statement, and structured (`if`/`else`, `synchronized`)
    // cleanup bodies, preceding empty/non-empty typed catches (including `catch (Throwable)`),
    // and split-slot SSA locals on the same physical JVM slot.
    if !region_has_escaping_exit(ir, try_body, 0) {
        let mut split = SplitSlotMatch::default();
        if let Some((consumed, rem_opt)) =
            peel_matching_cleanup_prefix(ir, after_slice, &cleanup_items, &mut split, true)
        {
            // Collect the full post-cleanup continuation (`rem_opt` plus any trailing siblings in
            // `after_slice[consumed..]`) because `structure_try_group` picks the normal-exit
            // `finally` block as `follow`, causing typed catch handlers to inline both `cleanup`
            // and the shared post-finally continuation (e.g. `return;` or downstream statements).
            let mut post_cleanup_tail = Vec::new();
            if let Some(r) = rem_opt {
                flatten_non_empty_regions(ir, r, &mut post_cleanup_tail);
            }
            for &r in &after_slice[consumed..] {
                flatten_non_empty_regions(ir, r, &mut post_cleanup_tail);
            }

            // Verify preceding typed catches (if any) each end with `cleanup` (optionally followed
            // by the exact same `post_cleanup_tail`) and contain no other escaping exits.
            let mut stripped_catches = Vec::with_capacity(last_idx);
            let mut catches_ok = true;
            for c in &catches[..last_idx] {
                let mut body_for_cleanup = c.body;
                if !post_cleanup_tail.is_empty() {
                    let mut tail_split = SplitSlotMatch::default();
                    if let Some(without_tail) = strip_matching_cleanup_suffix(
                        ir,
                        body_for_cleanup,
                        &post_cleanup_tail,
                        &mut tail_split,
                    ) {
                        if tail_split.pair.is_none() {
                            body_for_cleanup = without_tail;
                        }
                    }
                }
                if region_has_escaping_exit(ir, body_for_cleanup, 0) {
                    catches_ok = false;
                    break;
                }
                let mut catch_split = SplitSlotMatch::default();
                let Some(stripped_body) = strip_matching_cleanup_suffix(
                    ir,
                    body_for_cleanup,
                    &cleanup_items,
                    &mut catch_split,
                ) else {
                    catches_ok = false;
                    break;
                };
                if catch_split.pair.is_some() || region_has_escaping_exit(ir, stripped_body, 0) {
                    catches_ok = false;
                    break;
                }
                stripped_catches.push(CatchRegion {
                    catch_type: c.catch_type.clone(),
                    exception_var: c.exception_var,
                    body: stripped_body,
                });
            }

            if catches_ok {
                let mut split_ok = true;
                if let Some((inner_var, outer_var)) = split.pair {
                    split_ok = verify_and_rebind_split_slot(
                        ir,
                        try_body,
                        &catches[..last_idx],
                        &cleanup_items,
                        inner_var,
                        outer_var,
                    );
                }
                if split_ok {
                    let fin_reg = if cleanup_items.len() == 1 {
                        cleanup_items[0]
                    } else {
                        ir.alloc_region(Region::Seq(cleanup_items))
                    };
                    let merged = if stripped_catches.is_empty() {
                        if let Region::TryCatch {
                            try_body: inner_tb,
                            catches: inner_catches,
                            finally_body: None,
                        } = ir.region(try_body).clone()
                        {
                            ir.alloc_region(Region::TryCatch {
                                try_body: inner_tb,
                                catches: inner_catches,
                                finally_body: Some(fin_reg),
                            })
                        } else {
                            ir.alloc_region(Region::TryCatch {
                                try_body,
                                catches: Vec::new(),
                                finally_body: Some(fin_reg),
                            })
                        }
                    } else {
                        ir.alloc_region(Region::TryCatch {
                            try_body,
                            catches: stripped_catches,
                            finally_body: Some(fin_reg),
                        })
                    };
                    return Some((merged, consumed, rem_opt));
                }
            }
        }
    }

    // Case 2: `<clinit>` `static final` `PutStatic(owner, field, var)` where inner `TryCatch` catch
    // branches also end with `PutStatic(owner, field, rhs)` after assigning `var = rhs` (e.g. `LdapURL`!)
    if ir.is_clinit && catches.len() == 1 {
        if let Some(fin_sid) = extract_single_stmt_before_rethrow(ir, catches[0].body, ex_var) {
            if let Some((norm_sid, rem_opt)) = peel_first_stmt_from_region(ir, after_slice[0]) {
                if let Stmt::PutStatic {
                    owner: fo,
                    name: fnm,
                    value: fv,
                    ..
                } = ir.stmt(fin_sid).stmt.clone()
                {
                    if let Some(fvar) = val_as_var(ir, fv) {
                        let norm_matches = matches!(
                            &ir.stmt(norm_sid).stmt,
                            Stmt::PutStatic { owner, name, .. } if *owner == fo && *name == fnm
                        );
                        if norm_matches {
                            if let Region::TryCatch {
                                try_body: inner_tb,
                                catches: mut inner_catches,
                                finally_body: None,
                            } = ir.region(try_body).clone()
                            {
                                let mut ok = !region_has_escaping_exit(ir, inner_tb, 0);
                                for c in &mut inner_catches {
                                    if let Some(stripped) =
                                        strip_trailing_putstatic_and_return(ir, c.body, &fo, &fnm)
                                    {
                                        c.body = stripped;
                                    }
                                    if region_has_escaping_exit(ir, c.body, 0) {
                                        ok = false;
                                    }
                                }
                                if ok {
                                    let _ = fvar;
                                    let fin_reg = ir.alloc_region(Region::Block {
                                        stmts: vec![fin_sid],
                                    });
                                    let merged = ir.alloc_region(Region::TryCatch {
                                        try_body: inner_tb,
                                        catches: inner_catches,
                                        finally_body: Some(fin_reg),
                                    });
                                    return Some((merged, 1, rem_opt));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

fn flatten_non_empty_regions(ir: &MethodIr, rid: RegionId, out: &mut Vec<RegionId>) {
    match ir.region(rid) {
        Region::Empty => {}
        Region::Block { stmts } => {
            if stmts.iter().any(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop)) {
                out.push(rid);
            }
        }
        Region::Seq(items) => {
            for &r in items {
                flatten_non_empty_regions(ir, r, out);
            }
        }
        _ => out.push(rid),
    }
}

fn extract_cleanup_before_rethrow(
    ir: &MethodIr,
    rid: RegionId,
    ex_var: VarId,
) -> Option<Vec<RegionId>> {
    let mut flat = Vec::new();
    flatten_non_empty_regions(ir, rid, &mut flat);
    if flat.len() < 2 || flat.len() > 17 {
        return None;
    }
    let last = *flat.last()?;
    if !matches!(ir.region(last), Region::Throw(v) if val_is_var(ir, *v, ex_var)) {
        return None;
    }
    flat.pop();
    Some(flat)
}

fn peel_matching_cleanup_prefix(
    ir: &mut MethodIr,
    after_slice: &[RegionId],
    cleanup_items: &[RegionId],
    split: &mut SplitSlotMatch,
    allow_split: bool,
) -> Option<(usize, Option<RegionId>)> {
    if cleanup_items.is_empty() || after_slice.is_empty() {
        return None;
    }
    // Special case: single cleanup `Region::Block` may match a prefix of statements inside
    // the first `Region::Block` of `after_slice[0]`.
    if cleanup_items.len() == 1 {
        if let Region::Block { stmts: c_stmts } = ir.region(cleanup_items[0]).clone() {
            let live_c: Vec<StmtId> = c_stmts
                .into_iter()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            if !live_c.is_empty() {
                if let Some((rem_opt, matched_split)) =
                    peel_stmt_prefix_from_region(ir, after_slice[0], &live_c, *split, allow_split)
                {
                    *split = matched_split;
                    return Some((1, rem_opt));
                }
            }
        }
    }

    // General case: flatten consecutive regions from `after_slice` until we have enough items
    // to match `cleanup_items` 1-to-1!
    let mut flat_items: Vec<RegionId> = Vec::new();
    let mut consumed = 0usize;
    for &r in after_slice {
        consumed += 1;
        flatten_non_empty_regions(ir, r, &mut flat_items);
        if flat_items.len() >= cleanup_items.len() {
            break;
        }
    }
    if flat_items.len() < cleanup_items.len() {
        return None;
    }
    let mut trial_split = *split;
    for (norm_r, clean_r) in flat_items.iter().zip(cleanup_items.iter()) {
        if !regions_structurally_match(ir, *norm_r, *clean_r, &mut trial_split, allow_split, 0) {
            return None;
        }
    }
    *split = trial_split;
    let rem_items = &flat_items[cleanup_items.len()..];
    let rem_opt = match rem_items.len() {
        0 => None,
        1 => Some(rem_items[0]),
        _ => Some(ir.alloc_region(Region::Seq(rem_items.to_vec()))),
    };
    Some((consumed, rem_opt))
}

fn peel_stmt_prefix_from_region(
    ir: &mut MethodIr,
    rid: RegionId,
    clean_stmts: &[StmtId],
    mut split: SplitSlotMatch,
    allow_split: bool,
) -> Option<(Option<RegionId>, SplitSlotMatch)> {
    match ir.region(rid).clone() {
        Region::Block { stmts } => {
            let live: Vec<StmtId> = stmts
                .into_iter()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            if live.len() < clean_stmts.len() {
                return None;
            }
            for (&ns, &cs) in live.iter().zip(clean_stmts.iter()) {
                if !stmts_match_with_split(ir, ns, cs, &mut split, allow_split) {
                    return None;
                }
            }
            let rem = if live.len() > clean_stmts.len() {
                Some(ir.alloc_region(Region::Block {
                    stmts: live[clean_stmts.len()..].to_vec(),
                }))
            } else {
                None
            };
            Some((rem, split))
        }
        Region::Seq(mut items) => {
            let pos = items
                .iter()
                .position(|&r| !matches!(ir.region(r), Region::Empty))?;
            let (rem_first, matched_split) =
                peel_stmt_prefix_from_region(ir, items[pos], clean_stmts, split, allow_split)?;
            let mut rest = Vec::with_capacity(items.len());
            if let Some(rf) = rem_first {
                rest.push(rf);
            }
            rest.extend(items.drain(pos + 1..));
            let rem = match rest.len() {
                0 => None,
                1 => Some(rest[0]),
                _ => Some(ir.alloc_region(Region::Seq(rest))),
            };
            Some((rem, matched_split))
        }
        _ => None,
    }
}

fn strip_matching_cleanup_suffix(
    ir: &mut MethodIr,
    body_rid: RegionId,
    cleanup_items: &[RegionId],
    split: &mut SplitSlotMatch,
) -> Option<RegionId> {
    let mut flat = Vec::new();
    flatten_non_empty_regions(ir, body_rid, &mut flat);
    if flat.is_empty() || cleanup_items.is_empty() {
        return None;
    }
    // Single-block suffix match inside the last block
    if cleanup_items.len() == 1 {
        if let Region::Block { stmts: c_stmts } = ir.region(cleanup_items[0]).clone() {
            let live_c: Vec<StmtId> = c_stmts
                .into_iter()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            if !live_c.is_empty() {
                if let Some(&last_r) = flat.last() {
                    if let Region::Block { stmts: b_stmts } = ir.region(last_r).clone() {
                        let live_b: Vec<StmtId> = b_stmts
                            .into_iter()
                            .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                            .collect();
                        if live_b.len() >= live_c.len() {
                            let start = live_b.len() - live_c.len();
                            let mut trial = *split;
                            let all_ok = live_b[start..]
                                .iter()
                                .zip(live_c.iter())
                                .all(|(&ns, &cs)| {
                                    stmts_match_with_split(ir, ns, cs, &mut trial, false)
                                });
                            if all_ok {
                                *split = trial;
                                flat.pop();
                                if start > 0 {
                                    flat.push(ir.alloc_region(Region::Block {
                                        stmts: live_b[..start].to_vec(),
                                    }));
                                }
                                return Some(match flat.len() {
                                    0 => ir.alloc_region(Region::Empty),
                                    1 => flat[0],
                                    _ => ir.alloc_region(Region::Seq(flat)),
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    if flat.len() < cleanup_items.len() {
        return None;
    }
    let start = flat.len() - cleanup_items.len();
    let mut trial = *split;
    for (&nr, &cr) in flat[start..].iter().zip(cleanup_items.iter()) {
        if !regions_structurally_match(ir, nr, cr, &mut trial, false, 0) {
            return None;
        }
    }
    *split = trial;
    flat.truncate(start);
    Some(match flat.len() {
        0 => ir.alloc_region(Region::Empty),
        1 => flat[0],
        _ => ir.alloc_region(Region::Seq(flat)),
    })
}

fn verify_and_rebind_split_slot(
    ir: &mut MethodIr,
    try_body: RegionId,
    preceding_catches: &[CatchRegion],
    cleanup_items: &[RegionId],
    inner_var: VarId,
    outer_var: VarId,
) -> bool {
    if inner_var == outer_var {
        return true;
    }
    let iv = ir.var(inner_var);
    let ov = ir.var(outer_var);
    if !matches!(iv.kind, VarKind::Local | VarKind::Temp)
        || !matches!(ov.kind, VarKind::Local | VarKind::Temp)
        || iv.slot_hint.is_none()
        || iv.slot_hint != ov.slot_hint
        || iv.ty != ov.ty
    {
        return false;
    }
    // `inner_var` must not appear in any catch body or in the catch-all cleanup itself.
    let mut c_counts = HashMap::new();
    for c in preceding_catches {
        count_region_var_mentions(ir, c.body, &mut c_counts);
    }
    for &cr in cleanup_items {
        count_region_var_mentions(ir, cr, &mut c_counts);
    }
    if c_counts.get(&inner_var).copied().unwrap_or(0) != 0 {
        return false;
    }
    // Path A: every `AssignVar { var: inner_var, value }` inside `try_body` is paired in lockstep
    // with an adjacent `AssignVar { var: outer_var, value2 }` of equal value in the same block
    // (jprism's exception-edge Phi representation).
    let mut inner_writes = 0usize;
    if try_body_has_lockstep_writes(ir, try_body, inner_var, outer_var, &mut inner_writes)
        && inner_writes > 0
    {
        return true;
    }
    // Path B: every write to `inner_var` in `try_body` occurs in a tail position with no later
    // throwing operations and no reads of `inner_var` inside `try_body`; rebind those tail stores
    // to `outer_var`.
    let mut tail_stores = Vec::new();
    if collect_tail_split_slot_stores(ir, try_body, inner_var, true, &mut tail_stores)
        && !tail_stores.is_empty()
    {
        for sid in tail_stores {
            if let Stmt::AssignVar { var, .. } = &mut ir.stmt_mut(sid).stmt {
                *var = outer_var;
            }
        }
        return true;
    }
    false
}

fn try_body_has_lockstep_writes(
    ir: &MethodIr,
    rid: RegionId,
    inner_var: VarId,
    outer_var: VarId,
    write_count: &mut usize,
) -> bool {
    match ir.region(rid) {
        Region::Empty | Region::Break(_) | Region::Continue(_) | Region::Return(_) | Region::Throw(_) => true,
        Region::Block { stmts } => {
            let live: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            for (idx, &sid) in live.iter().enumerate() {
                match &ir.stmt(sid).stmt {
                    Stmt::AssignVar { var, value } if *var == inner_var => {
                        *write_count += 1;
                        let prev_matches = idx > 0
                            && matches!(
                                &ir.stmt(live[idx - 1]).stmt,
                                Stmt::AssignVar { var: pv, value: pval }
                                    if *pv == outer_var
                                        && values_structurally_equal(ir, *value, *pval, 0)
                            );
                        let next_matches = idx + 1 < live.len()
                            && matches!(
                                &ir.stmt(live[idx + 1]).stmt,
                                Stmt::AssignVar { var: nv, value: nval }
                                    if *nv == outer_var
                                        && values_structurally_equal(ir, *value, *nval, 0)
                            );
                        if !prev_matches && !next_matches {
                            return false;
                        }
                    }
                    Stmt::CompoundAssign { var, .. } | Stmt::IncDec { var, .. }
                        if *var == inner_var =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
            true
        }
        Region::Seq(items) => items
            .iter()
            .all(|&r| try_body_has_lockstep_writes(ir, r, inner_var, outer_var, write_count)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            try_body_has_lockstep_writes(ir, *then_region, inner_var, outer_var, write_count)
                && else_region.map_or(true, |e| {
                    try_body_has_lockstep_writes(ir, e, inner_var, outer_var, write_count)
                })
        }
        Region::Loop { body, .. }
        | Region::Synchronized { body, .. }
        | Region::LabeledBlock { body, .. } => {
            try_body_has_lockstep_writes(ir, *body, inner_var, outer_var, write_count)
        }
        Region::Switch { cases, .. } => cases
            .iter()
            .all(|c| try_body_has_lockstep_writes(ir, c.body, inner_var, outer_var, write_count)),
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        }
        | Region::TryWithResources {
            try_body,
            catches,
            finally_body,
            ..
        } => {
            try_body_has_lockstep_writes(ir, *try_body, inner_var, outer_var, write_count)
                && catches.iter().all(|c| {
                    try_body_has_lockstep_writes(ir, c.body, inner_var, outer_var, write_count)
                })
                && finally_body.map_or(true, |f| {
                    try_body_has_lockstep_writes(ir, f, inner_var, outer_var, write_count)
                })
        }
    }
}

fn collect_tail_split_slot_stores(
    ir: &MethodIr,
    rid: RegionId,
    inner_var: VarId,
    in_tail: bool,
    out: &mut Vec<StmtId>,
) -> bool {
    match ir.region(rid) {
        Region::Empty => true,
        Region::Block { stmts } => {
            let live: Vec<StmtId> = stmts
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            for (idx, &sid) in live.iter().enumerate() {
                let is_last = idx + 1 == live.len();
                match &ir.stmt(sid).stmt {
                    Stmt::AssignVar { var, value } if *var == inner_var => {
                        if !in_tail || !is_last {
                            return false;
                        }
                        let mut m = HashMap::new();
                        count_value_var_mentions(ir, *value, &mut m);
                        if m.get(&inner_var).copied().unwrap_or(0) != 0 {
                            return false;
                        }
                        out.push(sid);
                    }
                    _ => {
                        let mut m = HashMap::new();
                        count_stmt_var_mentions(ir, sid, &mut m);
                        if m.get(&inner_var).copied().unwrap_or(0) != 0 {
                            return false;
                        }
                    }
                }
            }
            true
        }
        Region::Seq(items) => {
            let live: Vec<RegionId> = items
                .iter()
                .copied()
                .filter(|&r| !matches!(ir.region(r), Region::Empty))
                .collect();
            for (idx, &r) in live.iter().enumerate() {
                let is_last = idx + 1 == live.len();
                if !collect_tail_split_slot_stores(ir, r, inner_var, in_tail && is_last, out) {
                    return false;
                }
            }
            true
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let mut m = HashMap::new();
            count_value_var_mentions(ir, *cond, &mut m);
            if m.get(&inner_var).copied().unwrap_or(0) != 0 {
                return false;
            }
            collect_tail_split_slot_stores(ir, *then_region, inner_var, in_tail, out)
                && else_region.map_or(true, |e| {
                    collect_tail_split_slot_stores(ir, e, inner_var, in_tail, out)
                })
        }
        _ => {
            let mut m = HashMap::new();
            count_region_var_mentions(ir, rid, &mut m);
            m.get(&inner_var).copied().unwrap_or(0) == 0
        }
    }
}

fn regions_structurally_match(
    ir: &MethodIr,
    a: RegionId,
    b: RegionId,
    split: &mut SplitSlotMatch,
    allow_split: bool,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    match (ir.region(a), ir.region(b)) {
        (Region::Empty, Region::Empty) => true,
        (Region::Block { stmts: sa }, Region::Block { stmts: sb }) => {
            let la: Vec<StmtId> = sa
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            let lb: Vec<StmtId> = sb
                .iter()
                .copied()
                .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
                .collect();
            la.len() == lb.len()
                && la
                    .iter()
                    .zip(lb.iter())
                    .all(|(&x, &y)| stmts_match_with_split(ir, x, y, split, allow_split))
        }
        (Region::Seq(_), _) | (_, Region::Seq(_)) => {
            let mut fa = Vec::new();
            let mut fb = Vec::new();
            flatten_non_empty_regions(ir, a, &mut fa);
            flatten_non_empty_regions(ir, b, &mut fb);
            fa.len() == fb.len()
                && fa.iter().zip(fb.iter()).all(|(&x, &y)| {
                    regions_structurally_match(ir, x, y, split, allow_split, depth + 1)
                })
        }
        (
            Region::If {
                cond: ca,
                then_region: ta,
                else_region: ea,
            },
            Region::If {
                cond: cb,
                then_region: tb,
                else_region: eb,
            },
        ) => {
            let mut direct_split = *split;
            if values_match_with_split(ir, *ca, *cb, &mut direct_split, allow_split, 0)
                && regions_structurally_match(ir, *ta, *tb, &mut direct_split, allow_split, depth + 1)
                && match (ea, eb) {
                    (Some(x), Some(y)) => regions_structurally_match(
                        ir,
                        *x,
                        *y,
                        &mut direct_split,
                        allow_split,
                        depth + 1,
                    ),
                    (None, None) => true,
                    _ => false,
                }
            {
                *split = direct_split;
                return true;
            }
            // Also handle swapped polarity `if (!c) { B } else { A }` vs `if (c) { A } else { B }`.
            if let (Some(x), Some(y)) = (ea, eb) {
                let mut inv_split = *split;
                if values_are_negated_match(ir, *ca, *cb, &mut inv_split, allow_split)
                    && regions_structurally_match(
                        ir,
                        *ta,
                        *y,
                        &mut inv_split,
                        allow_split,
                        depth + 1,
                    )
                    && regions_structurally_match(
                        ir,
                        *x,
                        *tb,
                        &mut inv_split,
                        allow_split,
                        depth + 1,
                    )
                {
                    *split = inv_split;
                    return true;
                }
            }
            false
        }
        (
            Region::Synchronized {
                monitor: ma,
                body: ba,
            },
            Region::Synchronized {
                monitor: mb,
                body: bb,
            },
        ) => {
            values_match_with_split(ir, *ma, *mb, split, allow_split, 0)
                && regions_structurally_match(ir, *ba, *bb, split, allow_split, depth + 1)
        }
        (
            Region::TryCatch {
                try_body: ta,
                catches: ca,
                finally_body: fa,
            },
            Region::TryCatch {
                try_body: tb,
                catches: cb,
                finally_body: fb,
            },
        ) => {
            ca.len() == cb.len()
                && regions_structurally_match(ir, *ta, *tb, split, allow_split, depth + 1)
                && ca.iter().zip(cb.iter()).all(|(x, y)| {
                    x.catch_type == y.catch_type
                        && regions_structurally_match(ir, x.body, y.body, split, allow_split, depth + 1)
                })
                && match (fa, fb) {
                    (Some(x), Some(y)) => {
                        regions_structurally_match(ir, *x, *y, split, allow_split, depth + 1)
                    }
                    (None, None) => true,
                    _ => false,
                }
        }
        (
            Region::TryWithResources {
                resources: ra,
                try_body: ta,
                catches: ca,
                finally_body: fa,
            },
            Region::TryWithResources {
                resources: rb,
                try_body: tb,
                catches: cb,
                finally_body: fb,
            },
        ) => {
            ra.len() == rb.len()
                && ca.len() == cb.len()
                && ra.iter().zip(rb.iter()).all(|((va, ia), (vb, ib))| {
                    va == vb && values_match_with_split(ir, *ia, *ib, split, allow_split, 0)
                })
                && regions_structurally_match(ir, *ta, *tb, split, allow_split, depth + 1)
                && ca.iter().zip(cb.iter()).all(|(x, y)| {
                    x.catch_type == y.catch_type
                        && regions_structurally_match(ir, x.body, y.body, split, allow_split, depth + 1)
                })
                && match (fa, fb) {
                    (Some(x), Some(y)) => {
                        regions_structurally_match(ir, *x, *y, split, allow_split, depth + 1)
                    }
                    (None, None) => true,
                    _ => false,
                }
        }
        (
            Region::Loop {
                kind: ka,
                body: ba,
                ..
            },
            Region::Loop {
                kind: kb,
                body: bb,
                ..
            },
        ) => {
            let kind_ok = match (ka, kb) {
                (LoopKind::Infinite, LoopKind::Infinite) => true,
                (LoopKind::While { cond: ca }, LoopKind::While { cond: cb })
                | (LoopKind::DoWhile { cond: ca }, LoopKind::DoWhile { cond: cb }) => {
                    values_match_with_split(ir, *ca, *cb, split, allow_split, 0)
                }
                (
                    LoopKind::For {
                        init: ia,
                        cond: ca,
                        update: ua,
                    },
                    LoopKind::For {
                        init: ib,
                        cond: cb,
                        update: ub,
                    },
                ) => {
                    let init_ok = match (ia, ib) {
                        (Some(x), Some(y)) => stmts_match_with_split(ir, *x, *y, split, allow_split),
                        (None, None) => true,
                        _ => false,
                    };
                    let upd_ok = match (ua, ub) {
                        (Some(x), Some(y)) => stmts_match_with_split(ir, *x, *y, split, allow_split),
                        (None, None) => true,
                        _ => false,
                    };
                    init_ok && values_match_with_split(ir, *ca, *cb, split, allow_split, 0) && upd_ok
                }
                (
                    LoopKind::ForEach {
                        elem_var: ea,
                        iterable: ia,
                        ..
                    },
                    LoopKind::ForEach {
                        elem_var: eb,
                        iterable: ib,
                        ..
                    },
                ) => ea == eb && values_match_with_split(ir, *ia, *ib, split, allow_split, 0),
                _ => false,
            };
            kind_ok && regions_structurally_match(ir, *ba, *bb, split, allow_split, depth + 1)
        }
        (
            Region::Switch {
                selector: sa,
                cases: ca,
                ..
            },
            Region::Switch {
                selector: sb,
                cases: cb,
                ..
            },
        ) => {
            ca.len() == cb.len()
                && values_match_with_split(ir, *sa, *sb, split, allow_split, 0)
                && ca.iter().zip(cb.iter()).all(|(x, y)| {
                    x.keys == y.keys
                        && x.is_default == y.is_default
                        && regions_structurally_match(ir, x.body, y.body, split, allow_split, depth + 1)
                })
        }
        (Region::LabeledBlock { body: ba, .. }, Region::LabeledBlock { body: bb, .. }) => {
            regions_structurally_match(ir, *ba, *bb, split, allow_split, depth + 1)
        }
        (Region::Break(la), Region::Break(lb)) => la == lb,
        (Region::Continue(la), Region::Continue(lb)) => la == lb,
        (Region::Throw(ta), Region::Throw(tb)) => {
            values_match_with_split(ir, *ta, *tb, split, allow_split, 0)
        }
        (Region::Return(ra), Region::Return(rb)) => match (ra, rb) {
            (None, None) => true,
            (Some(va), Some(vb)) => values_match_with_split(ir, *va, *vb, split, allow_split, 0),
            _ => false,
        },
        _ => false,
    }
}

fn values_are_negated_match(
    ir: &MethodIr,
    a: ValueId,
    b: ValueId,
    split: &mut SplitSlotMatch,
    allow_split: bool,
) -> bool {
    match (&ir.val(a).op, &ir.val(b).op) {
        (
            ValueOp::Binary {
                op: oa,
                lhs: la,
                rhs: ra,
            },
            ValueOp::Binary {
                op: ob,
                lhs: lb,
                rhs: rb,
            },
        ) if oa.negate_ordered() == Some(*ob) => {
            values_match_with_split(ir, *la, *lb, split, allow_split, 0)
                && values_match_with_split(ir, *ra, *rb, split, allow_split, 0)
        }
        (ValueOp::Unary { op: crate::ir::UnaryOp::Not, operand }, _) => {
            values_match_with_split(ir, *operand, b, split, allow_split, 0)
        }
        (_, ValueOp::Unary { op: crate::ir::UnaryOp::Not, operand }) => {
            values_match_with_split(ir, a, *operand, split, allow_split, 0)
        }
        _ => false,
    }
}

/// Remove unreachable shadowed catch clauses (any clause following `catch (Throwable)` or
/// catch-all `None`, or duplicate catch types) after `recover_try_with_resources` and
/// `recover_simple_finally` have had a chance to inspect them.
fn dedup_shadowed_catch_clauses(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    let dedup_list = |catches: Vec<CatchRegion>| -> Vec<CatchRegion> {
        let mut seen_types: HashSet<String> = HashSet::new();
        let mut seen_throwable = false;
        let mut out = Vec::with_capacity(catches.len());
        for c in catches {
            if seen_throwable {
                continue;
            }
            let keep = match c.catch_type.as_deref() {
                None | Some("java/lang/Throwable") => {
                    seen_throwable = true;
                    true
                }
                Some(t) => seen_types.insert(t.to_string()),
            };
            if keep {
                out.push(c);
            }
        }
        out
    };
    match ir.region(rid).clone() {
        Region::Seq(items) => {
            let mapped = items
                .into_iter()
                .map(|r| dedup_shadowed_catch_clauses(ir, r))
                .collect();
            ir.alloc_region(Region::Seq(mapped))
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = dedup_shadowed_catch_clauses(ir, then_region);
            let e = else_region.map(|er| dedup_shadowed_catch_clauses(ir, er));
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = dedup_shadowed_catch_clauses(ir, body);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = dedup_shadowed_catch_clauses(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        } => {
            let tb = dedup_shadowed_catch_clauses(ir, try_body);
            let mut cs = dedup_list(catches);
            for c in &mut cs {
                c.body = dedup_shadowed_catch_clauses(ir, c.body);
            }
            let fb = finally_body.map(|f| dedup_shadowed_catch_clauses(ir, f));
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches: cs,
                finally_body: fb,
            })
        }
        Region::TryWithResources {
            resources,
            try_body,
            catches,
            finally_body,
        } => {
            let tb = dedup_shadowed_catch_clauses(ir, try_body);
            let mut cs = dedup_list(catches);
            for c in &mut cs {
                c.body = dedup_shadowed_catch_clauses(ir, c.body);
            }
            let fb = finally_body.map(|f| dedup_shadowed_catch_clauses(ir, f));
            ir.alloc_region(Region::TryWithResources {
                resources,
                try_body: tb,
                catches: cs,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = dedup_shadowed_catch_clauses(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = dedup_shadowed_catch_clauses(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn extract_single_stmt_before_rethrow(
    ir: &MethodIr,
    rid: RegionId,
    ex_var: VarId,
) -> Option<StmtId> {
    let Region::Seq(items) = ir.region(rid) else {
        return None;
    };
    let live: Vec<RegionId> = items
        .iter()
        .copied()
        .filter(|&r| !matches!(ir.region(r), Region::Empty))
        .collect();
    if live.len() != 2 {
        return None;
    }
    if !matches!(ir.region(live[1]), Region::Throw(v) if val_is_var(ir, *v, ex_var)) {
        return None;
    }
    let Region::Block { stmts } = ir.region(live[0]) else {
        return None;
    };
    let ls: Vec<StmtId> = stmts
        .iter()
        .copied()
        .filter(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))
        .collect();
    if ls.len() == 1 {
        Some(ls[0])
    } else {
        None
    }
}

fn peel_first_stmt_from_region(
    ir: &mut MethodIr,
    rid: RegionId,
) -> Option<(StmtId, Option<RegionId>)> {
    match ir.region(rid).clone() {
        Region::Block { stmts } => {
            let pos = stmts
                .iter()
                .position(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))?;
            let first = stmts[pos];
            let rem = if pos + 1 < stmts.len() {
                Some(ir.alloc_region(Region::Block {
                    stmts: stmts[pos + 1..].to_vec(),
                }))
            } else {
                None
            };
            Some((first, rem))
        }
        Region::Seq(mut items) => {
            let pos = items
                .iter()
                .position(|&r| !matches!(ir.region(r), Region::Empty))?;
            let (first, rem_first) = peel_first_stmt_from_region(ir, items[pos])?;
            let mut rest = Vec::with_capacity(items.len());
            if let Some(rf) = rem_first {
                rest.push(rf);
            }
            rest.extend(items.drain(pos + 1..));
            let rem = match rest.len() {
                0 => None,
                1 => Some(rest[0]),
                _ => Some(ir.alloc_region(Region::Seq(rest))),
            };
            Some((first, rem))
        }
        _ => None,
    }
}

fn strip_trailing_putstatic_and_return(
    ir: &mut MethodIr,
    rid: RegionId,
    owner: &str,
    name: &str,
) -> Option<RegionId> {
    match ir.region(rid).clone() {
        Region::Block { mut stmts } => {
            let pos = stmts
                .iter()
                .rposition(|&s| !matches!(ir.stmt(s).stmt, Stmt::Nop))?;
            if matches!(
                &ir.stmt(stmts[pos]).stmt,
                Stmt::PutStatic { owner: o, name: n, .. } if o == owner && n == name
            ) {
                stmts.truncate(pos);
                Some(if stmts.is_empty() {
                    ir.alloc_region(Region::Empty)
                } else {
                    ir.alloc_region(Region::Block { stmts })
                })
            } else {
                None
            }
        }
        Region::Seq(mut items) => {
            while items
                .last()
                .map_or(false, |&r| matches!(ir.region(r), Region::Empty | Region::Return(None)))
            {
                items.pop();
            }
            let last = items.pop()?;
            let stripped = strip_trailing_putstatic_and_return(ir, last, owner, name)?;
            if !matches!(ir.region(stripped), Region::Empty) {
                items.push(stripped);
            }
            Some(match items.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => items[0],
                _ => ir.alloc_region(Region::Seq(items)),
            })
        }
        _ => None,
    }
}

fn values_structurally_equal(ir: &MethodIr, a: ValueId, b: ValueId, depth: usize) -> bool {
    let mut split = SplitSlotMatch::default();
    values_match_with_split(ir, a, b, &mut split, false, depth)
}

fn values_match_with_split(
    ir: &MethodIr,
    a: ValueId,
    b: ValueId,
    split: &mut SplitSlotMatch,
    allow_split: bool,
    depth: usize,
) -> bool {
    if a == b {
        return true;
    }
    if depth > 10 {
        return false;
    }
    if let (Some(va), Some(vb)) = (val_as_var(ir, a), val_as_var(ir, b)) {
        if va == vb {
            return true;
        }
        if !allow_split {
            return false;
        }
        let iv = ir.var(va);
        let ov = ir.var(vb);
        if matches!(iv.kind, VarKind::Local | VarKind::Temp)
            && matches!(ov.kind, VarKind::Local | VarKind::Temp)
            && iv.slot_hint.is_some()
            && iv.slot_hint == ov.slot_hint
            && iv.ty == ov.ty
        {
            match split.pair {
                None => {
                    split.pair = Some((va, vb));
                    return true;
                }
                Some((pa, pb)) => return pa == va && pb == vb,
            }
        }
        return false;
    }
    if ir.val(a).bound_var.is_some() || ir.val(b).bound_var.is_some() {
        return false;
    }
    match (&ir.val(a).op, &ir.val(b).op) {
        (ValueOp::Param { slot: sa, is_this: ta }, ValueOp::Param { slot: sb, is_this: tb }) => {
            sa == sb && ta == tb
        }
        (ValueOp::Const(la), ValueOp::Const(lb)) => la == lb,
        (
            ValueOp::Unary {
                op: oa,
                operand: xa,
            },
            ValueOp::Unary {
                op: ob,
                operand: xb,
            },
        ) => oa == ob && values_match_with_split(ir, *xa, *xb, split, allow_split, depth + 1),
        (
            ValueOp::Binary {
                op: oa,
                lhs: la,
                rhs: ra,
            },
            ValueOp::Binary {
                op: ob,
                lhs: lb,
                rhs: rb,
            },
        ) => {
            if oa == ob {
                let mut direct = *split;
                if values_match_with_split(ir, *la, *lb, &mut direct, allow_split, depth + 1)
                    && values_match_with_split(ir, *ra, *rb, &mut direct, allow_split, depth + 1)
                {
                    *split = direct;
                    return true;
                }
            }
            if oa.swap_operands() == Some(*ob) {
                let mut swapped = *split;
                if values_match_with_split(ir, *la, *rb, &mut swapped, allow_split, depth + 1)
                    && values_match_with_split(ir, *ra, *lb, &mut swapped, allow_split, depth + 1)
                {
                    *split = swapped;
                    return true;
                }
            }
            false
        }
        (
            ValueOp::Cast {
                operand: xa,
                to: ta,
                is_checkcast: ca,
            },
            ValueOp::Cast {
                operand: xb,
                to: tb,
                is_checkcast: cb,
            },
        ) => {
            ta == tb
                && ca == cb
                && values_match_with_split(ir, *xa, *xb, split, allow_split, depth + 1)
        }
        (
            ValueOp::InstanceOf { operand: xa, ty: ta },
            ValueOp::InstanceOf { operand: xb, ty: tb },
        ) => ta == tb && values_match_with_split(ir, *xa, *xb, split, allow_split, depth + 1),
        (ValueOp::ArrayLength { array: aa }, ValueOp::ArrayLength { array: ab }) => {
            values_match_with_split(ir, *aa, *ab, split, allow_split, depth + 1)
        }
        (
            ValueOp::ArrayLoad {
                array: aa,
                index: ia,
                elem_type: ea,
            },
            ValueOp::ArrayLoad {
                array: ab,
                index: ib,
                elem_type: eb,
            },
        ) => {
            ea == eb
                && values_match_with_split(ir, *aa, *ab, split, allow_split, depth + 1)
                && values_match_with_split(ir, *ia, *ib, split, allow_split, depth + 1)
        }
        (
            ValueOp::GetStatic {
                owner: oa,
                name: na,
                ..
            },
            ValueOp::GetStatic {
                owner: ob,
                name: nb,
                ..
            },
        ) => oa == ob && na == nb,
        (
            ValueOp::GetField {
                object: obja,
                owner: oa,
                name: na,
                ..
            },
            ValueOp::GetField {
                object: objb,
                owner: ob,
                name: nb,
                ..
            },
        ) => {
            oa == ob
                && na == nb
                && values_match_with_split(ir, *obja, *objb, split, allow_split, depth + 1)
        }
        (
            ValueOp::NewObject {
                class_name: ca,
                args: aa,
                ..
            },
            ValueOp::NewObject {
                class_name: cb,
                args: ab,
                ..
            },
        ) => {
            ca == cb
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab.iter())
                    .all(|(&x, &y)| values_match_with_split(ir, x, y, split, allow_split, depth + 1))
        }
        (
            ValueOp::Invoke {
                kind: ka,
                owner: oa,
                name: na,
                receiver: ra,
                args: aa,
                ..
            },
            ValueOp::Invoke {
                kind: kb,
                owner: ob,
                name: nb,
                receiver: rb,
                args: ab,
                ..
            },
        ) => {
            ka == kb
                && oa == ob
                && na == nb
                && aa.len() == ab.len()
                && match (ra, rb) {
                    (Some(x), Some(y)) => {
                        values_match_with_split(ir, *x, *y, split, allow_split, depth + 1)
                    }
                    (None, None) => true,
                    _ => false,
                }
                && aa
                    .iter()
                    .zip(ab.iter())
                    .all(|(&x, &y)| values_match_with_split(ir, x, y, split, allow_split, depth + 1))
        }
        _ => false,
    }
}

fn stmts_match_with_split(
    ir: &MethodIr,
    a: StmtId,
    b: StmtId,
    split: &mut SplitSlotMatch,
    allow_split: bool,
) -> bool {
    match (&ir.stmt(a).stmt, &ir.stmt(b).stmt) {
        (Stmt::Eval(va), Stmt::Eval(vb)) => {
            values_match_with_split(ir, *va, *vb, split, allow_split, 0)
        }
        (
            Stmt::PutStatic {
                owner: oa,
                name: na,
                value: va,
                ..
            },
            Stmt::PutStatic {
                owner: ob,
                name: nb,
                value: vb,
                ..
            },
        ) => oa == ob && na == nb && values_match_with_split(ir, *va, *vb, split, allow_split, 0),
        (
            Stmt::PutField {
                object: obja,
                owner: oa,
                name: na,
                value: va,
                ..
            },
            Stmt::PutField {
                object: objb,
                owner: ob,
                name: nb,
                value: vb,
                ..
            },
        ) => {
            oa == ob
                && na == nb
                && values_match_with_split(ir, *obja, *objb, split, allow_split, 0)
                && values_match_with_split(ir, *va, *vb, split, allow_split, 0)
        }
        (Stmt::AssignVar { var: va, value: ea }, Stmt::AssignVar { var: vb, value: eb }) => {
            va == vb && values_match_with_split(ir, *ea, *eb, split, allow_split, 0)
        }
        (
            Stmt::CompoundAssign {
                var: va,
                op: oa,
                rhs: ra,
            },
            Stmt::CompoundAssign {
                var: vb,
                op: ob,
                rhs: rb,
            },
        ) => va == vb && oa == ob && values_match_with_split(ir, *ra, *rb, split, allow_split, 0),
        (Stmt::IncDec { var: va, delta: da }, Stmt::IncDec { var: vb, delta: db }) => {
            va == vb && da == db
        }
        (
            Stmt::ArrayStore {
                array: aa,
                index: ia,
                value: va,
                ..
            },
            Stmt::ArrayStore {
                array: ab,
                index: ib,
                value: vb,
                ..
            },
        ) => {
            values_match_with_split(ir, *aa, *ab, split, allow_split, 0)
                && values_match_with_split(ir, *ia, *ib, split, allow_split, 0)
                && values_match_with_split(ir, *va, *vb, split, allow_split, 0)
        }
        (Stmt::MonitorEnter(va), Stmt::MonitorEnter(vb))
        | (Stmt::MonitorExit(va), Stmt::MonitorExit(vb)) => {
            values_match_with_split(ir, *va, *vb, split, allow_split, 0)
        }
        _ => false,
    }
}

fn has_continue_targeting(
    ir: &MethodIr,
    rid: RegionId,
    loop_label: Option<u32>,
    is_direct_loop: bool,
) -> bool {
    match ir.region(rid) {
        Region::Continue(None) => is_direct_loop,
        Region::Continue(Some(l)) => loop_label == Some(*l),
        Region::Seq(items) => items
            .iter()
            .any(|&r| has_continue_targeting(ir, r, loop_label, is_direct_loop)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            has_continue_targeting(ir, *then_region, loop_label, is_direct_loop)
                || else_region.map_or(false, |e| {
                    has_continue_targeting(ir, e, loop_label, is_direct_loop)
                })
        }
        Region::Loop { body, .. } => has_continue_targeting(ir, *body, loop_label, false),
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| has_continue_targeting(ir, c.body, loop_label, is_direct_loop)),
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        } => {
            has_continue_targeting(ir, *try_body, loop_label, is_direct_loop)
                || catches
                    .iter()
                    .any(|c| has_continue_targeting(ir, c.body, loop_label, is_direct_loop))
                || finally_body.map_or(false, |f| {
                    has_continue_targeting(ir, f, loop_label, is_direct_loop)
                })
        }
        Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
            has_continue_targeting(ir, *body, loop_label, is_direct_loop)
        }
        _ => false,
    }
}

/// Remove unreachable statements after abrupt transfers (`return`/`throw`/`break`/`continue`)
/// so `javac` never rejects the emitted code with `error: unreachable statement`.
fn prune_unreachable_and_empty(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    let reg = ir.region(rid).clone();
    match reg {
        Region::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for r in items {
                let p = prune_unreachable_and_empty(ir, r);
                if matches!(ir.region(p), Region::Empty) {
                    continue;
                }
                let exits = region_always_exits(ir, p);
                out.push(p);
                if exits {
                    break;
                }
            }
            // JLS §8.7: `return;` is forbidden in `static { ... }` (`<clinit>`).
            // Rewrite `if (cond) { ... return; } rest;` -> `if (cond) { ... } else { rest; }`
            // (or `if (!cond) { rest; }` when `then` was solely `return;`)!
            if ir.is_clinit && out.len() >= 2 {
                let mut idx = out.len() - 1;
                while idx > 0 {
                    idx -= 1;
                    if let Region::If {
                        cond,
                        then_region,
                        else_region: None,
                    } = ir.region(out[idx]).clone()
                    {
                        if region_ends_with_void_return(ir, then_region) {
                            let tail_items: Vec<RegionId> = out.drain((idx + 1)..).collect();
                            let tail_reg = if tail_items.len() == 1 {
                                tail_items[0]
                            } else {
                                ir.alloc_region(Region::Seq(tail_items))
                            };
                            let stripped_then = strip_tail_void_return(ir, then_region);
                            let new_if = if matches!(ir.region(stripped_then), Region::Empty) {
                                let neg = negate_condition(ir, cond);
                                ir.alloc_region(Region::If {
                                    cond: neg,
                                    then_region: tail_reg,
                                    else_region: None,
                                })
                            } else {
                                ir.alloc_region(Region::If {
                                    cond,
                                    then_region: stripped_then,
                                    else_region: Some(tail_reg),
                                })
                            };
                            out[idx] = new_if;
                        }
                    }
                }
            }
            match out.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => out[0],
                _ => ir.alloc_region(Region::Seq(out)),
            }
        }
        Region::If {
            cond,
            then_region,
            else_region,
        } => {
            let t = prune_unreachable_and_empty(ir, then_region);
            let e = else_region
                .map(|er| prune_unreachable_and_empty(ir, er))
                .filter(|&er| !matches!(ir.region(er), Region::Empty));
            // Fold dead constant branches (e.g. `if (null == null)` in JDK 8 try-with-resources!)
            if let Some(const_b) = eval_const_bool(ir, cond) {
                return if const_b {
                    t
                } else {
                    e.unwrap_or_else(|| ir.alloc_region(Region::Empty))
                };
            }
            // Flip `if (cond) {} else { body }` -> `if (!cond) { body }`
            if matches!(ir.region(t), Region::Empty) {
                if let Some(er) = e {
                    let neg = negate_condition(ir, cond);
                    return ir.alloc_region(Region::If {
                        cond: neg,
                        then_region: er,
                        else_region: None,
                    });
                }
            }
            ir.alloc_region(Region::If {
                cond,
                then_region: t,
                else_region: e,
            })
        }
        Region::Loop { label, kind, body } => {
            let b = prune_unreachable_and_empty(ir, body);
            ir.alloc_region(Region::Loop {
                label,
                kind,
                body: b,
            })
        }
        Region::Switch {
            label,
            selector,
            mut cases,
        } => {
            for c in &mut cases {
                c.body = prune_unreachable_and_empty(ir, c.body);
            }
            ir.alloc_region(Region::Switch {
                label,
                selector,
                cases,
            })
        }
        Region::TryCatch {
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = prune_unreachable_and_empty(ir, try_body);
            for c in &mut catches {
                c.body = prune_unreachable_and_empty(ir, c.body);
            }
            let fb = finally_body.map(|f| prune_unreachable_and_empty(ir, f));
            // Strip trivial no-op `try { body } catch (Throwable t) { throw t; }`!
            if fb.is_none()
                && catches.len() == 1
                && is_catch_all_or_throwable(&catches[0].catch_type)
                && is_only_rethrow(ir, catches[0].body, catches[0].exception_var)
            {
                return tb;
            }
            ir.alloc_region(Region::TryCatch {
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::TryWithResources {
            resources,
            try_body,
            mut catches,
            finally_body,
        } => {
            let tb = prune_unreachable_and_empty(ir, try_body);
            for c in &mut catches {
                c.body = prune_unreachable_and_empty(ir, c.body);
            }
            let fb = finally_body.map(|f| prune_unreachable_and_empty(ir, f));
            ir.alloc_region(Region::TryWithResources {
                resources,
                try_body: tb,
                catches,
                finally_body: fb,
            })
        }
        Region::Synchronized { monitor, body } => {
            let b = prune_unreachable_and_empty(ir, body);
            ir.alloc_region(Region::Synchronized { monitor, body: b })
        }
        Region::LabeledBlock { label, body } => {
            let b = prune_unreachable_and_empty(ir, body);
            ir.alloc_region(Region::LabeledBlock { label, body: b })
        }
        _ => rid,
    }
}

fn is_only_rethrow(ir: &MethodIr, rid: RegionId, ex_var: VarId) -> bool {
    match ir.region(rid) {
        Region::Throw(v) => val_is_var(ir, *v, ex_var),
        Region::Seq(items) => {
            let live: Vec<RegionId> = items
                .iter()
                .copied()
                .filter(|&r| !matches!(ir.region(r), Region::Empty))
                .collect();
            live.len() == 1 && is_only_rethrow(ir, live[0], ex_var)
        }
        _ => false,
    }
}

fn eval_const_bool(ir: &MethodIr, cond: ValueId) -> Option<bool> {
    if ir.val(cond).bound_var.is_some() {
        return None;
    }
    match ir.val(cond).op {
        ValueOp::Const(Literal::Bool(b)) => Some(b),
        ValueOp::Const(Literal::Int(n)) => Some(n != 0),
        ValueOp::Unary {
            op: crate::ir::UnaryOp::Not,
            operand,
        } => eval_const_bool(ir, operand).map(|b| !b),
        ValueOp::Binary { op, lhs, rhs } => {
            if ir.val(lhs).bound_var.is_some() || ir.val(rhs).bound_var.is_some() {
                return None;
            }
            match (&ir.val(lhs).op, &ir.val(rhs).op) {
                (ValueOp::Const(Literal::Null), ValueOp::Const(Literal::Null)) => match op {
                    crate::ir::BinOp::Eq => Some(true),
                    crate::ir::BinOp::Ne => Some(false),
                    _ => None,
                },
                (ValueOp::Const(Literal::Bool(a)), ValueOp::Const(Literal::Bool(b))) => match op {
                    crate::ir::BinOp::Eq => Some(a == b),
                    crate::ir::BinOp::Ne => Some(a != b),
                    crate::ir::BinOp::LogAnd | crate::ir::BinOp::BitAnd => Some(*a && *b),
                    crate::ir::BinOp::LogOr | crate::ir::BinOp::BitOr => Some(*a || *b),
                    crate::ir::BinOp::BitXor => Some(a != b),
                    _ => None,
                },
                (ValueOp::Const(Literal::Int(a)), ValueOp::Const(Literal::Int(b))) => match op {
                    crate::ir::BinOp::Eq => Some(a == b),
                    crate::ir::BinOp::Ne => Some(a != b),
                    crate::ir::BinOp::Lt => Some(a < b),
                    crate::ir::BinOp::Le => Some(a <= b),
                    crate::ir::BinOp::Gt => Some(a > b),
                    crate::ir::BinOp::Ge => Some(a >= b),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

fn region_ends_with_void_return(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Return(None) => true,
        Region::Seq(items) => items
            .last()
            .map_or(false, |&r| region_ends_with_void_return(ir, r)),
        _ => false,
    }
}

fn strip_tail_void_return(ir: &mut MethodIr, rid: RegionId) -> RegionId {
    match ir.region(rid).clone() {
        Region::Return(None) => ir.alloc_region(Region::Empty),
        Region::Seq(mut items) => {
            if let Some(last) = items.pop() {
                let stripped = strip_tail_void_return(ir, last);
                if !matches!(ir.region(stripped), Region::Empty) {
                    items.push(stripped);
                }
            }
            match items.len() {
                0 => ir.alloc_region(Region::Empty),
                1 => items[0],
                _ => ir.alloc_region(Region::Seq(items)),
            }
        }
        _ => rid,
    }
}

pub fn region_always_exits(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Return(_) | Region::Throw(_) | Region::Break(_) | Region::Continue(_) => true,
        Region::Seq(items) => items.iter().any(|&r| region_always_exits(ir, r)),
        Region::If {
            then_region,
            else_region: Some(else_r),
            ..
        } => region_always_exits(ir, *then_region) && region_always_exits(ir, *else_r),
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        }
        | Region::TryWithResources {
            try_body,
            catches,
            finally_body,
            ..
        } => {
            if finally_body.map_or(false, |f| region_always_exits(ir, f)) {
                return true;
            }
            region_always_exits(ir, *try_body)
                && catches.iter().all(|c| region_always_exits(ir, c.body))
        }
        Region::Synchronized { body, .. } => region_always_exits(ir, *body),
        Region::Loop {
            label,
            kind: LoopKind::Infinite,
            body,
        } => !has_break_targeting(ir, *body, *label, true),
        Region::Switch { label, cases, .. } => {
            cases.iter().any(|c| c.is_default)
                && cases.iter().all(|c| region_always_exits(ir, c.body))
                && !cases
                    .iter()
                    .any(|c| has_break_targeting(ir, c.body, *label, true))
        }
        _ => false,
    }
}

fn has_break_targeting(
    ir: &MethodIr,
    rid: RegionId,
    target_label: Option<u32>,
    is_direct_breakable: bool,
) -> bool {
    match ir.region(rid) {
        Region::Break(None) => is_direct_breakable,
        Region::Break(Some(l)) => target_label == Some(*l),
        Region::Seq(items) => items
            .iter()
            .any(|&r| has_break_targeting(ir, r, target_label, is_direct_breakable)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            has_break_targeting(ir, *then_region, target_label, is_direct_breakable)
                || else_region.map_or(false, |e| {
                    has_break_targeting(ir, e, target_label, is_direct_breakable)
                })
        }
        Region::Loop { body, .. } => has_break_targeting(ir, *body, target_label, false),
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| has_break_targeting(ir, c.body, target_label, false)),
        Region::TryCatch {
            try_body,
            catches,
            finally_body,
        }
        | Region::TryWithResources {
            try_body,
            catches,
            finally_body,
            ..
        } => {
            has_break_targeting(ir, *try_body, target_label, is_direct_breakable)
                || catches
                    .iter()
                    .any(|c| has_break_targeting(ir, c.body, target_label, is_direct_breakable))
                || finally_body.map_or(false, |f| {
                    has_break_targeting(ir, f, target_label, is_direct_breakable)
                })
        }
        Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
            has_break_targeting(ir, *body, target_label, is_direct_breakable)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cfg::rebuild_cfg_edges;
    use crate::ir::BinOp;

    #[test]
    fn irreducible_cfg_uses_state_machine_fallback() {
        // Construct a classic 2-entry irreducible cycle:
        // B0: if (p0) goto B1 else goto B2
        // B1: goto B2
        // B2: if (p0) goto B1 else return 1
        let mut ir = MethodIr::new(
            "Irred".to_string(),
            Some("java/lang/Object".to_string()),
            "test".to_string(),
            true,
            vec![JType::Boolean],
            JType::Int,
            1,
        );
        let pvar = ir.alloc_var("p0".to_string(), JType::Boolean, VarKind::Param, Some(0), false);
        ir.param_vars.push(pvar);
        let cond = ir.alloc_value(JType::Boolean, ValueOp::Var(pvar), Some(0));
        let one = ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(1)), Some(10));
        let b0 = ir.alloc_block(0, 4);
        let b1 = ir.alloc_block(4, 8);
        let b2 = ir.alloc_block(8, 12);
        let b3 = ir.alloc_block(12, 16);
        ir.entry = b0;
        ir.block_mut(b0).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b2,
        };
        ir.block_mut(b1).terminator = Terminator::Goto(b2);
        ir.block_mut(b2).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b3,
        };
        ir.block_mut(b3).terminator = Terminator::Return(Some(one));
        rebuild_cfg_edges(&mut ir.blocks);

        let idom = compute_dominators(&ir.blocks, ir.entry, false);
        let (_, reducible) = detect_natural_loops(&ir.blocks, ir.entry, &idom);
        assert!(!reducible, "expected CFG to be detected as irreducible");

        structure_cfg(&mut ir);
        let root = ir.root_region.expect("root region should be constructed");
        // Verify state-machine dispatcher produced a Seq([init, Loop(Infinite, Switch(...))])
        let Region::Seq(items) = ir.region(root) else {
            panic!("expected Seq root for state machine");
        };
        assert!(items.len() >= 2);
        let Region::Loop {
            kind: LoopKind::Infinite,
            body,
            ..
        } = ir.region(items[1])
        else {
            panic!("expected infinite dispatcher loop");
        };
        assert!(matches!(ir.region(*body), Region::Switch { .. }));
        let _ = BinOp::Add;
    }

    #[test]
    fn irreducible_cfg_with_try_catch_uses_exception_aware_state_machine() {
        let mut ir = MethodIr::new(
            "IrredTry".to_string(),
            Some("java/lang/Object".to_string()),
            "run".to_string(),
            true,
            vec![JType::Boolean],
            JType::Int,
            1,
        );
        let pvar = ir.alloc_var("p0".to_string(), JType::Boolean, VarKind::Param, Some(0), false);
        ir.param_vars.push(pvar);
        let cond = ir.alloc_value(JType::Boolean, ValueOp::Var(pvar), Some(0));
        let one = ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(1)), Some(10));
        let neg_one = ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(-1)), Some(20));

        let b0 = ir.alloc_block(0, 4);
        let b1 = ir.alloc_block(4, 8);
        let b2 = ir.alloc_block(8, 12);
        let b3 = ir.alloc_block(12, 16);
        let bh = ir.alloc_block(16, 20);
        ir.entry = b0;
        ir.block_mut(b0).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b2,
        };
        ir.block_mut(b1).terminator = Terminator::Goto(b2);
        ir.block_mut(b2).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b3,
        };
        ir.block_mut(b3).terminator = Terminator::Return(Some(one));
        ir.block_mut(bh).is_handler_entry = true;
        ir.block_mut(bh).terminator = Terminator::Return(Some(neg_one));
        ir.exception_handlers.push(crate::ir::ExceptionHandlerIr {
            start_pc: 4,
            end_pc: 12,
            handler_block: bh,
            catch_type: Some("java/lang/RuntimeException".to_string()),
            try_blocks: vec![b1, b2],
        });
        rebuild_cfg_edges(&mut ir.blocks);

        structure_cfg(&mut ir);
        assert!(ir.structure_error.is_none());
        let root = ir.root_region.expect("root region");
        let Region::Seq(items) = ir.region(root) else {
            panic!("expected Seq state machine");
        };
        let Region::Loop {
            kind: LoopKind::Infinite,
            body,
            ..
        } = ir.region(items[1])
        else {
            panic!("expected infinite loop");
        };
        let Region::Switch { cases, .. } = ir.region(*body) else {
            panic!("expected switch dispatcher");
        };
        let has_try_case = cases
            .iter()
            .any(|c| matches!(ir.region(c.body), Region::TryCatch { .. }));
        assert!(has_try_case, "expected protected state-machine cases to wrap in TryCatch");
    }

    #[test]
    fn irreducible_constructor_fails_closed_instead_of_truncating() {
        let mut ir = MethodIr::new(
            "IrredCtor".to_string(),
            Some("java/lang/Object".to_string()),
            "<init>".to_string(),
            false,
            vec![JType::Boolean],
            JType::Void,
            2,
        );
        let pvar = ir.alloc_var("p0".to_string(), JType::Boolean, VarKind::Param, Some(1), false);
        ir.param_vars.push(pvar);
        let cond = ir.alloc_value(JType::Boolean, ValueOp::Var(pvar), Some(0));
        let b0 = ir.alloc_block(0, 4);
        let b1 = ir.alloc_block(4, 8);
        let b2 = ir.alloc_block(8, 12);
        let b3 = ir.alloc_block(12, 16);
        ir.entry = b0;
        ir.block_mut(b0).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b2,
        };
        ir.block_mut(b1).terminator = Terminator::Goto(b2);
        ir.block_mut(b2).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b3,
        };
        ir.block_mut(b3).terminator = Terminator::Return(None);
        rebuild_cfg_edges(&mut ir.blocks);

        structure_cfg(&mut ir);
        assert!(
            ir.structure_error.is_some(),
            "expected irreducible constructor CFG to fail closed"
        );
    }

    fn count_breaks_in_region(ir: &MethodIr, rid: RegionId) -> usize {
        match ir.region(rid) {
            Region::Break(_) => 1,
            Region::Seq(items) => items.iter().map(|&r| count_breaks_in_region(ir, r)).sum(),
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                count_breaks_in_region(ir, *then_region)
                    + else_region.map_or(0, |e| count_breaks_in_region(ir, e))
            }
            Region::Loop { body, .. }
            | Region::Synchronized { body, .. }
            | Region::LabeledBlock { body, .. } => count_breaks_in_region(ir, *body),
            Region::Switch { cases, .. } => cases
                .iter()
                .map(|c| count_breaks_in_region(ir, c.body))
                .sum(),
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            }
            | Region::TryWithResources {
                try_body,
                catches,
                finally_body,
                ..
            } => {
                count_breaks_in_region(ir, *try_body)
                    + catches
                        .iter()
                        .map(|c| count_breaks_in_region(ir, c.body))
                        .sum::<usize>()
                    + finally_body.map_or(0, |f| count_breaks_in_region(ir, f))
            }
            _ => 0,
        }
    }

    fn region_has_stmt(ir: &MethodIr, rid: RegionId, target: StmtId) -> bool {
        match ir.region(rid) {
            Region::Block { stmts } => stmts.contains(&target),
            Region::Seq(items) => items.iter().any(|&r| region_has_stmt(ir, r, target)),
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                region_has_stmt(ir, *then_region, target)
                    || else_region.map_or(false, |e| region_has_stmt(ir, e, target))
            }
            Region::Loop { body, .. }
            | Region::Synchronized { body, .. }
            | Region::LabeledBlock { body, .. } => region_has_stmt(ir, *body, target),
            Region::Switch { cases, .. } => cases.iter().any(|c| region_has_stmt(ir, c.body, target)),
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            }
            | Region::TryWithResources {
                try_body,
                catches,
                finally_body,
                ..
            } => {
                region_has_stmt(ir, *try_body, target)
                    || catches.iter().any(|c| region_has_stmt(ir, c.body, target))
                    || finally_body.map_or(false, |f| region_has_stmt(ir, f, target))
            }
            _ => false,
        }
    }

    #[test]
    fn loop_exit_trampoline_preserves_edge_copy_and_break() {
        // Mirrors `CharChunk.lastSlash()`:
        //   B0: goto B1
        //   B1 (header): if (p0) goto B4 [copy: out = p1] else goto B2
        //   B2:          if (p0) goto B1 else goto B3
        //   B3 (trampoline, outside NaturalLoop.body): goto B4 [copy: out = p2]
        //   B4:          return out
        let mut ir = MethodIr::new(
            "LastSlash".to_string(),
            Some("java/lang/Object".to_string()),
            "lastSlash".to_string(),
            true,
            vec![JType::Boolean, JType::Int, JType::Int],
            JType::Int,
            4,
        );
        let p0 = ir.alloc_var("p0".to_string(), JType::Boolean, VarKind::Param, Some(0), false);
        let p1 = ir.alloc_var("p1".to_string(), JType::Int, VarKind::Param, Some(1), false);
        let p2 = ir.alloc_var("p2".to_string(), JType::Int, VarKind::Param, Some(2), false);
        let out_var = ir.alloc_var("out".to_string(), JType::Int, VarKind::Local, Some(3), false);
        ir.param_vars.extend([p0, p1, p2]);

        let cond = ir.alloc_value(JType::Boolean, ValueOp::Var(p0), Some(18));
        let v_p1 = ir.alloc_value(JType::Int, ValueOp::Var(p1), Some(21));
        let v_p2 = ir.alloc_value(JType::Int, ValueOp::Var(p2), Some(36));
        let v_out = ir.alloc_value(JType::Int, ValueOp::Var(out_var), Some(39));

        let copy_b1_b4 = ir.alloc_stmt(
            Stmt::AssignVar {
                var: out_var,
                value: v_p1,
            },
            Some(21),
        );
        let copy_b3_b4 = ir.alloc_stmt(
            Stmt::AssignVar {
                var: out_var,
                value: v_p2,
            },
            Some(36),
        );

        let b0 = ir.alloc_block(0, 18);
        let b1 = ir.alloc_block(18, 24);
        let b2 = ir.alloc_block(24, 36);
        let b3 = ir.alloc_block(36, 39);
        let b4 = ir.alloc_block(39, 42);
        ir.entry = b0;

        ir.block_mut(b0).terminator = Terminator::Goto(b1);
        ir.block_mut(b1).terminator = Terminator::CondBranch {
            cond,
            true_bb: b4,
            false_bb: b2,
        };
        ir.block_mut(b1).edge_copies.push((b4, vec![copy_b1_b4]));
        ir.block_mut(b2).terminator = Terminator::CondBranch {
            cond,
            true_bb: b1,
            false_bb: b3,
        };
        ir.block_mut(b3).terminator = Terminator::Goto(b4);
        ir.block_mut(b3).edge_copies.push((b4, vec![copy_b3_b4]));
        ir.block_mut(b4).terminator = Terminator::Return(Some(v_out));
        rebuild_cfg_edges(&mut ir.blocks);

        structure_cfg(&mut ir);
        let root = ir.root_region.expect("root region");
        // Must NOT fall back to state machine, and must emit BOTH loop breaks and BOTH edge copies!
        let has_state_var = ir.vars.iter().any(|v| v.name == "__jprism_state");
        assert!(!has_state_var, "expected structured loop, not state machine");
        assert_eq!(
            count_breaks_in_region(&ir, root),
            2,
            "expected both loop exit branches (header exit + B3 trampoline) to emit break"
        );
        assert!(
            region_has_stmt(&ir, root, copy_b1_b4) && region_has_stmt(&ir, root, copy_b3_b4),
            "expected both phi edge copies to be preserved"
        );
    }

    #[test]
    fn nested_loop_direct_outer_stop_exit_emits_labeled_break() {
        // B0: if (p0) goto B1 else goto B5 (outer_stop = B5)
        // B1 (loop header): if (p0) goto B2 else goto B4 (post-loop inside if)
        // B2: if (p1) goto B5 (direct exit to outer_stop!) else goto B3
        // B3: goto B1
        // B4: out = 1; goto B5
        // B5: return out
        let mut ir = MethodIr::new(
            "DirectStop".to_string(),
            Some("java/lang/Object".to_string()),
            "run".to_string(),
            true,
            vec![JType::Boolean, JType::Boolean],
            JType::Int,
            3,
        );
        let p0 = ir.alloc_var("p0".to_string(), JType::Boolean, VarKind::Param, Some(0), false);
        let p1 = ir.alloc_var("p1".to_string(), JType::Boolean, VarKind::Param, Some(1), false);
        let out_var = ir.alloc_var("out".to_string(), JType::Int, VarKind::Local, Some(2), false);
        ir.param_vars.extend([p0, p1]);

        let c0 = ir.alloc_value(JType::Boolean, ValueOp::Var(p0), Some(0));
        let c1 = ir.alloc_value(JType::Boolean, ValueOp::Var(p1), Some(8));
        let one = ir.alloc_value(JType::Int, ValueOp::Const(Literal::Int(1)), Some(16));
        let v_out = ir.alloc_value(JType::Int, ValueOp::Var(out_var), Some(20));
        let set_one = ir.alloc_stmt(
            Stmt::AssignVar {
                var: out_var,
                value: one,
            },
            Some(16),
        );

        let b0 = ir.alloc_block(0, 4);
        let b1 = ir.alloc_block(4, 8);
        let b2 = ir.alloc_block(8, 12);
        let b3 = ir.alloc_block(12, 16);
        let b4 = ir.alloc_block(16, 20);
        let b5 = ir.alloc_block(20, 24);
        ir.entry = b0;

        ir.block_mut(b0).terminator = Terminator::CondBranch {
            cond: c0,
            true_bb: b1,
            false_bb: b5,
        };
        ir.block_mut(b1).terminator = Terminator::CondBranch {
            cond: c0,
            true_bb: b2,
            false_bb: b4,
        };
        ir.block_mut(b2).terminator = Terminator::CondBranch {
            cond: c1,
            true_bb: b5,
            false_bb: b3,
        };
        ir.block_mut(b3).terminator = Terminator::Goto(b1);
        ir.block_mut(b4).stmts.push(set_one);
        ir.block_mut(b4).terminator = Terminator::Goto(b5);
        ir.block_mut(b5).terminator = Terminator::Return(Some(v_out));
        rebuild_cfg_edges(&mut ir.blocks);

        structure_cfg(&mut ir);
        let root = ir.root_region.expect("root region");
        let has_state_var = ir.vars.iter().any(|v| v.name == "__jprism_state");
        assert!(!has_state_var, "expected clean labeled-block structuring");
        assert!(
            count_breaks_in_region(&ir, root) >= 1,
            "expected direct jump from loop to outer_stop to emit a labeled break"
        );
        assert!(region_has_stmt(&ir, root, set_one));
    }

    #[test]
    fn single_block_while_loop_has_empty_body() {
        // B0: if (p0) goto B0 else goto B1
        // B1: return
        let mut ir = MethodIr::new(
            "SelfLoop".to_string(),
            Some("java/lang/Object".to_string()),
            "spin".to_string(),
            true,
            vec![JType::Boolean],
            JType::Void,
            1,
        );
        let p0 = ir.alloc_var("p0".to_string(), JType::Boolean, VarKind::Param, Some(0), false);
        ir.param_vars.push(p0);
        let cond = ir.alloc_value(JType::Boolean, ValueOp::Var(p0), Some(0));

        let b0 = ir.alloc_block(0, 4);
        let b1 = ir.alloc_block(4, 8);
        ir.entry = b0;
        ir.block_mut(b0).terminator = Terminator::CondBranch {
            cond,
            true_bb: b0,
            false_bb: b1,
        };
        ir.block_mut(b1).terminator = Terminator::Return(None);
        rebuild_cfg_edges(&mut ir.blocks);

        structure_cfg(&mut ir);
        let root = ir.root_region.expect("root region");
        let loop_rid = match ir.region(root) {
            Region::Loop { .. } => root,
            Region::Seq(items) => items[0],
            other => panic!("unexpected root region: {other:?}"),
        };
        let Region::Loop {
            kind: LoopKind::While { .. },
            body,
            ..
        } = ir.region(loop_rid)
        else {
            panic!("expected single-block self-loop to structure as While, got {:?}", ir.region(loop_rid));
        };
        assert!(
            matches!(ir.region(*body), Region::Empty),
            "expected empty body for self-loop while(cond){{}} instead of re-evaluating cond"
        );
    }
}

