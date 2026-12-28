//! Basic block construction, dominators, post-dominators, dominance frontiers, and natural loops.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use jprism_classfile::attribute::CodeAttribute;
use jprism_classfile::bytecode::{DecodedInstruction, InstructionIter, Operand};

use crate::error::Result;
use crate::ir::{BasicBlock, BlockId, Terminator};

/// Raw decoded basic block before SSA lifting.
#[derive(Debug, Clone)]
pub struct RawBlock {
    pub id: BlockId,
    pub start_pc: u32,
    pub end_pc: u32,
    /// Slice bounds into the decoded instruction vector.
    pub insn_start: usize,
    pub insn_end: usize,
}

#[derive(Debug, Clone)]
pub struct DecodedCfg {
    pub insns: Vec<DecodedInstruction>,
    pub raw_blocks: Vec<RawBlock>,
    pub pc_to_block: BTreeMap<u32, BlockId>,
}

/// Decode bytecode and split into basic blocks at every branch/switch target, fallthrough,
/// and exception table boundary (`start_pc`, `end_pc`, `handler_pc`).
pub fn decode_basic_blocks(code: &CodeAttribute<'_>) -> Result<DecodedCfg> {
    let mut iter = InstructionIter::new(code.code);
    let mut insns = Vec::new();
    while let Some(insn) = iter.next_instruction()? {
        insns.push(insn);
    }

    if insns.is_empty() {
        return Ok(DecodedCfg {
            insns,
            raw_blocks: Vec::new(),
            pc_to_block: BTreeMap::new(),
        });
    }

    let valid_pcs: BTreeSet<u32> = insns.iter().map(|i| i.pc).collect();
    let mut leaders = BTreeSet::new();
    leaders.insert(insns[0].pc);

    for (idx, insn) in insns.iter().enumerate() {
        let next_pc = insns.get(idx + 1).map(|i| i.pc);
        let targets = instruction_branch_targets(insn);
        if !targets.is_empty() || is_block_terminator(insn.opcode) {
            for t in targets {
                if valid_pcs.contains(&t) {
                    leaders.insert(t);
                }
            }
            if let Some(np) = next_pc {
                leaders.insert(np);
            }
        }
    }

    // Split at exception table boundaries so try-protected ranges map to exact block sets.
    for ex in &code.exception_table {
        let s = ex.start_pc as u32;
        let e = ex.end_pc as u32;
        let h = ex.handler_pc as u32;
        if valid_pcs.contains(&s) {
            leaders.insert(s);
        }
        if valid_pcs.contains(&e) {
            leaders.insert(e);
        }
        if valid_pcs.contains(&h) {
            leaders.insert(h);
        }
    }

    let leader_list: Vec<u32> = leaders.into_iter().collect();
    let mut raw_blocks = Vec::with_capacity(leader_list.len());
    let mut pc_to_block = BTreeMap::new();

    let mut insn_idx = 0usize;
    for (bi, &start_pc) in leader_list.iter().enumerate() {
        while insn_idx < insns.len() && insns[insn_idx].pc < start_pc {
            insn_idx += 1;
        }
        let insn_start = insn_idx;
        let next_leader = leader_list.get(bi + 1).copied();
        while insn_idx < insns.len() {
            if let Some(nl) = next_leader {
                if insns[insn_idx].pc >= nl {
                    break;
                }
            }
            insn_idx += 1;
        }
        let insn_end = insn_idx;
        let end_pc = next_leader.unwrap_or(code.code.len() as u32);
        let id = BlockId(bi as u32);
        pc_to_block.insert(start_pc, id);
        raw_blocks.push(RawBlock {
            id,
            start_pc,
            end_pc,
            insn_start,
            insn_end,
        });
    }

    Ok(DecodedCfg {
        insns,
        raw_blocks,
        pc_to_block,
    })
}

pub fn is_block_terminator(opcode: u8) -> bool {
    matches!(
        opcode,
        0x99..=0xAB // ifeq..lookupswitch (incl. goto, jsr, ret)
        | 0xAC..=0xB1 // ireturn..return
        | 0xBF // athrow
        | 0xC6..=0xC9 // ifnull, ifnonnull, goto_w, jsr_w
    )
}

pub fn instruction_branch_targets(insn: &DecodedInstruction) -> Vec<u32> {
    let pc = insn.pc as i64;
    match &insn.operand {
        Operand::I16(off)
            if matches!(insn.opcode, 0x99..=0xA8 | 0xC6 | 0xC7) =>
        {
            vec![(pc + *off as i64) as u32]
        }
        Operand::I32(off) if matches!(insn.opcode, 0xC8 | 0xC9) => {
            vec![(pc + *off as i64) as u32]
        }
        Operand::TableSwitch {
            default_offset,
            offsets,
            ..
        } => {
            let mut out = Vec::with_capacity(offsets.len() + 1);
            out.push((pc + *default_offset as i64) as u32);
            for &off in offsets {
                out.push((pc + off as i64) as u32);
            }
            out
        }
        Operand::LookupSwitch {
            default_offset,
            pairs,
        } => {
            let mut out = Vec::with_capacity(pairs.len() + 1);
            out.push((pc + *default_offset as i64) as u32);
            for &(_, off) in pairs {
                out.push((pc + off as i64) as u32);
            }
            out
        }
        _ => Vec::new(),
    }
}

/// Rebuild `preds` and `succs` from every block's `Terminator`.
pub fn rebuild_cfg_edges(blocks: &mut [BasicBlock]) {
    for b in blocks.iter_mut() {
        b.preds.clear();
        b.succs = b.terminator.successors();
    }
    let n = blocks.len();
    for i in 0..n {
        let from = BlockId(i as u32);
        let succs = blocks[i].succs.clone();
        for s in succs {
            let preds = &mut blocks[s.index()].preds;
            if !preds.contains(&from) {
                preds.push(from);
            }
        }
    }
}

/// Compute Reverse Post-Order (RPO) of reachable blocks starting from `entry`.
pub fn compute_rpo(blocks: &[BasicBlock], entry: BlockId, include_ex: bool) -> Vec<BlockId> {
    let n = blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);

    // Explicit iterative DFS to avoid stack overflow on huge methods.
    let mut stack: Vec<(BlockId, usize)> = Vec::new();
    if entry.index() < n {
        visited[entry.index()] = true;
        stack.push((entry, 0));
    }

    while let Some((b, next_idx)) = stack.pop() {
        let bb = &blocks[b.index()];
        let total = bb.succs.len() + if include_ex { bb.ex_succs.len() } else { 0 };
        if next_idx < total {
            stack.push((b, next_idx + 1));
            let succ = if next_idx < bb.succs.len() {
                bb.succs[next_idx]
            } else {
                bb.ex_succs[next_idx - bb.succs.len()]
            };
            if !visited[succ.index()] {
                visited[succ.index()] = true;
                stack.push((succ, 0));
            }
        } else {
            postorder.push(b);
        }
    }

    postorder.reverse();
    postorder
}

/// Cooper-Harvey-Kennedy iterative dominator tree computation.
/// Returns `idom[b.index()] = Some(immediate_dominator)` (`idom[entry] = Some(entry)`),
/// or `None` for unreachable blocks.
pub fn compute_dominators(
    blocks: &[BasicBlock],
    entry: BlockId,
    include_ex: bool,
) -> Vec<Option<BlockId>> {
    let n = blocks.len();
    let rpo = compute_rpo(blocks, entry, include_ex);
    let mut rpo_num = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_num[b.index()] = pos;
    }

    let mut idom: Vec<Option<BlockId>> = vec![None; n];
    if entry.index() < n {
        idom[entry.index()] = Some(entry);
    }

    let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
        while b1 != b2 {
            while rpo_num[b1.index()] > rpo_num[b2.index()] {
                b1 = idom[b1.index()].expect("processed node has idom");
            }
            while rpo_num[b2.index()] > rpo_num[b1.index()] {
                b2 = idom[b2.index()].expect("processed node has idom");
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in &rpo {
            if b == entry {
                continue;
            }
            let bb = &blocks[b.index()];
            let mut new_idom: Option<BlockId> = None;

            let pred_iter = bb
                .preds
                .iter()
                .chain(if include_ex { bb.ex_preds.iter() } else { [].iter() });

            for &p in pred_iter {
                if idom[p.index()].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom),
                    });
                }
            }

            if new_idom != idom[b.index()] {
                idom[b.index()] = new_idom;
                changed = true;
            }
        }
    }

    idom
}

/// True if block `a` dominates block `b`.
pub fn dominates(idom: &[Option<BlockId>], a: BlockId, mut b: BlockId) -> bool {
    loop {
        if a == b {
            return true;
        }
        match idom.get(b.index()).copied().flatten() {
            Some(parent) if parent != b => b = parent,
            _ => return false,
        }
    }
}

/// Compute Dominance Frontiers `df[b.index()]` (Cytron et al.).
pub fn compute_dominance_frontiers(
    blocks: &[BasicBlock],
    idom: &[Option<BlockId>],
    include_ex: bool,
) -> Vec<Vec<BlockId>> {
    let n = blocks.len();
    let mut df: Vec<Vec<BlockId>> = vec![Vec::new(); n];

    for b in 0..n {
        let Some(b_idom) = idom[b] else {
            continue;
        };
        let b_id = BlockId(b as u32);
        let bb = &blocks[b];
        let pred_count = bb.preds.len() + if include_ex { bb.ex_preds.len() } else { 0 };
        // Note: even a handler with 1 ex_pred may need Phis handled separately,
        // and standard DF applies whenever pred_count >= 2.
        if pred_count < 2 {
            continue;
        }
        let pred_iter = bb
            .preds
            .iter()
            .chain(if include_ex { bb.ex_preds.iter() } else { [].iter() });
        for &p in pred_iter {
            if idom[p.index()].is_none() {
                continue;
            }
            let mut runner = p;
            while runner != b_idom {
                let list = &mut df[runner.index()];
                if !list.contains(&b_id) {
                    list.push(b_id);
                }
                match idom[runner.index()] {
                    Some(next) if next != runner => runner = next,
                    _ => break,
                }
            }
        }
    }

    df
}

/// Compute Immediate Post-Dominators on normal edges using a virtual EXIT node `n`.
/// Returns `ipdom[b.index()] = Some(target)` where `target` is a real `BlockId`,
/// or `None` if post-dominated directly by virtual EXIT (or unreachable).
pub fn compute_post_dominators(blocks: &[BasicBlock]) -> Vec<Option<BlockId>> {
    let n = blocks.len();
    let exit_node = n;
    let total = n + 1;

    // Build reverse graph adjacency: rev_succs[u] = predecessors of u in forward graph,
    // and virtual EXIT connects to all exit blocks (no normal succs) plus any blocks
    // that cannot reach an exit block (e.g. infinite loops).
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); total];

    for (i, bb) in blocks.iter().enumerate() {
        if bb.succs.is_empty()
            || matches!(bb.terminator, Terminator::Return(_) | Terminator::Throw(_))
        {
            rev_succs[exit_node].push(i);
            rev_preds[i].push(exit_node);
        } else {
            for &s in &bb.succs {
                let si = s.index();
                if !rev_succs[si].contains(&i) {
                    rev_succs[si].push(i);
                }
                if !rev_preds[i].contains(&si) {
                    rev_preds[i].push(si);
                }
            }
        }
    }

    // Ensure blocks in endless loops are still reachable from virtual EXIT so post-dom converges.
    let mut reach = vec![false; total];
    let mut queue = VecDeque::new();
    reach[exit_node] = true;
    queue.push_back(exit_node);
    while let Some(u) = queue.pop_front() {
        for &v in &rev_succs[u] {
            if !reach[v] {
                reach[v] = true;
                queue.push_back(v);
            }
        }
    }
    for i in (0..n).rev() {
        if !reach[i] {
            rev_succs[exit_node].push(i);
            rev_preds[i].push(exit_node);
            reach[i] = true;
            queue.push_back(i);
            while let Some(u) = queue.pop_front() {
                for &v in &rev_succs[u] {
                    if !reach[v] {
                        reach[v] = true;
                        queue.push_back(v);
                    }
                }
            }
        }
    }

    // RPO on reverse graph starting from exit_node
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack = vec![(exit_node, 0usize)];
    visited[exit_node] = true;
    while let Some((u, idx)) = stack.pop() {
        if idx < rev_succs[u].len() {
            stack.push((u, idx + 1));
            let v = rev_succs[u][idx];
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u);
        }
    }
    postorder.reverse();

    let mut rpo_num = vec![usize::MAX; total];
    for (pos, &u) in postorder.iter().enumerate() {
        rpo_num[u] = pos;
    }

    let mut ipdom: Vec<Option<usize>> = vec![None; total];
    ipdom[exit_node] = Some(exit_node);

    let intersect = |mut b1: usize, mut b2: usize, ipdom: &[Option<usize>]| -> usize {
        while b1 != b2 {
            while rpo_num[b1] > rpo_num[b2] {
                b1 = ipdom[b1].unwrap_or(exit_node);
            }
            while rpo_num[b2] > rpo_num[b1] {
                b2 = ipdom[b2].unwrap_or(exit_node);
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &u in &postorder {
            if u == exit_node {
                continue;
            }
            let mut new_ipdom: Option<usize> = None;
            for &p in &rev_preds[u] {
                if ipdom[p].is_some() {
                    new_ipdom = Some(match new_ipdom {
                        None => p,
                        Some(cur) => intersect(p, cur, &ipdom),
                    });
                }
            }
            if new_ipdom != ipdom[u] {
                ipdom[u] = new_ipdom;
                changed = true;
            }
        }
    }

    (0..n)
        .map(|i| match ipdom[i] {
            Some(p) if p < n => Some(BlockId(p as u32)),
            _ => None,
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub latches: Vec<BlockId>,
    pub body: BTreeSet<BlockId>,
}

/// Detect all natural loops on normal edges and check whether the CFG is reducible.
pub fn detect_natural_loops(
    blocks: &[BasicBlock],
    entry: BlockId,
    idom: &[Option<BlockId>],
) -> (BTreeMap<BlockId, NaturalLoop>, bool) {
    let n = blocks.len();
    let mut loops: BTreeMap<BlockId, NaturalLoop> = BTreeMap::new();

    let idom_ex = compute_dominators(blocks, entry, true);

    // Check DFS back-edges for reducibility: if an edge (u -> v) goes to a DFS ancestor
    // and v does NOT dominate u, the CFG is irreducible.
    // For blocks only reachable via exception edges (e.g. loops inside `catch` handlers),
    // `idom[u]` is `None`, so check domination against `idom_ex` instead.
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = on stack, 2 = done
    let mut reducible = true;
    let mut dfs = Vec::new();
    let mut roots = Vec::new();
    if entry.index() < n {
        roots.push(entry);
    }
    for bb in blocks {
        if bb.is_handler_entry && !roots.contains(&bb.id) {
            roots.push(bb.id);
        }
    }

    for root in roots {
        if state[root.index()] != 0 {
            continue;
        }
        state[root.index()] = 1;
        dfs.push((root, 0));
        while let Some((u, idx)) = dfs.pop() {
            let succs = &blocks[u.index()].succs;
            if idx < succs.len() {
                dfs.push((u, idx + 1));
                let v = succs[idx];
                match state[v.index()] {
                    0 => {
                        state[v.index()] = 1;
                        dfs.push((v, 0));
                    }
                    1 => {
                        let dom_table = if idom[u.index()].is_some() {
                            Some(idom)
                        } else if idom_ex[u.index()].is_some() {
                            Some(idom_ex.as_slice())
                        } else {
                            None
                        };
                        if let Some(dt) = dom_table {
                            if !dominates(dt, v, u) {
                                reducible = false;
                            }
                        }
                    }
                    _ => {}
                }
            } else {
                state[u.index()] = 2;
            }
        }
    }

    // Collect natural loops for every back-edge (u -> header) where header dominates u
    // (including loops whose back-edge passes through a `catch` handler via `ex_preds`!).
    for bb in blocks {
        let dom_table = if idom[bb.id.index()].is_some() {
            idom
        } else if idom_ex[bb.id.index()].is_some() {
            &idom_ex
        } else {
            continue;
        };
        for &succ in &bb.succs {
            if dominates(dom_table, succ, bb.id) {
                let entry_loop = loops.entry(succ).or_insert_with(|| {
                    let mut body = BTreeSet::new();
                    body.insert(succ);
                    NaturalLoop {
                        header: succ,
                        latches: Vec::new(),
                        body,
                    }
                });
                if !entry_loop.latches.contains(&bb.id) {
                    entry_loop.latches.push(bb.id);
                }
                let mut work = VecDeque::new();
                if entry_loop.body.insert(bb.id) {
                    work.push_back(bb.id);
                }
                while let Some(node) = work.pop_front() {
                    for &pred in &blocks[node.index()].preds {
                        if dominates(&idom_ex, succ, pred) && entry_loop.body.insert(pred) {
                            work.push_back(pred);
                        }
                    }
                    // Also follow exception predecessors when the back-edge originates in a catch handler
                    if idom[bb.id.index()].is_none() {
                        for &pred in &blocks[node.index()].ex_preds {
                            if dominates(&idom_ex, succ, pred) && entry_loop.body.insert(pred) {
                                work.push_back(pred);
                            }
                        }
                    }
                }
            }
        }
    }

    (loops, reducible)
}
