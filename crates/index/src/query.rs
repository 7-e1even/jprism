//! Structural query engine: CHA/RTA/strict call graph, bidirectional shortest paths,
//! class hierarchy, field/annotation/type refs, symbol search, and class outlines.

use std::collections::{HashMap, HashSet, VecDeque};

use jprism_classfile::flags::{ClassFlags, FieldFlags, MethodFlags};
use serde::Serialize;

use crate::model::{
    type_ref_flags, AnnTargetKind, CallKind, ClassId, FieldId, Index, MethodId,
};
use crate::resolve::{
    format_java_class, format_method_desc, format_method_display, format_method_params,
    format_method_return, format_type_desc, pattern_matches, simple_class_name,
};

/// Virtual dispatch resolution mode for `callers`, `callees`, and `path`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DispatchMode {
    /// Only exact bytecode callsite edges (no virtual subclass/superclass expansion).
    Strict,
    /// Rapid Type Analysis: expand virtual/interface calls to concrete subtypes with `new` seen.
    Rta,
    /// Class Hierarchy Analysis: expand virtual/interface calls to all concrete overriding subtypes.
    Cha,
}

impl Default for DispatchMode {
    fn default() -> Self {
        Self::Rta
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FindKind {
    All,
    Class,
    Method,
    Field,
    Annotation,
}

#[derive(Debug, Clone, Serialize)]
pub struct FindHit {
    pub kind: &'static str,
    pub symbol: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FindResult {
    pub query: String,
    pub total_matches: usize,
    pub truncated: bool,
    pub hits: Vec<FindHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CallHit {
    pub method: String,
    pub raw_desc: String,
    pub kind: CallKind,
    pub depth: usize,
    pub polymorphic: bool,
    pub instantiated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CallQueryResult {
    pub targets: Vec<String>,
    pub mode: DispatchMode,
    pub depth: usize,
    pub total_found: usize,
    pub truncated: bool,
    pub filtered_uninstantiated: usize,
    pub hits: Vec<CallHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PathStep {
    pub method: String,
    pub raw_desc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_kind: Option<CallKind>,
    pub polymorphic: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CallPath {
    pub hops: usize,
    pub steps: Vec<PathStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PathQueryResult {
    pub from: Vec<String>,
    pub to: Vec<String>,
    pub mode: DispatchMode,
    pub max_depth: usize,
    pub nodes_explored: usize,
    pub filtered_uninstantiated: usize,
    pub paths: Vec<CallPath>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HierarchyNode {
    pub class_name: String,
    pub depth: usize,
    pub relation: &'static str,
    pub is_interface: bool,
    pub is_abstract: bool,
    pub instantiated: bool,
    pub defined: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HierarchyResult {
    pub target: String,
    pub is_interface: bool,
    pub is_abstract: bool,
    pub instantiated: bool,
    pub defined: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    pub supertypes: Vec<HierarchyNode>,
    pub subtypes: Vec<HierarchyNode>,
    pub total_subtypes: usize,
    pub subtypes_truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutlineAnnotation {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutlineField {
    pub flags: String,
    pub field_type: String,
    pub name: String,
    pub raw_desc: String,
    pub annotations: Vec<OutlineAnnotation>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutlineMethod {
    pub flags: String,
    pub return_type: String,
    pub name: String,
    pub params: String,
    pub raw_desc: String,
    pub code_bytes: u32,
    pub annotations: Vec<OutlineAnnotation>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassOutline {
    pub class_name: String,
    pub flags: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub super_class: Option<String>,
    pub interfaces: Vec<String>,
    pub defined: bool,
    pub instantiated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_path: Option<String>,
    pub annotations: Vec<OutlineAnnotation>,
    pub fields: Vec<OutlineField>,
    pub methods: Vec<OutlineMethod>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RefHit {
    pub kind: &'static str,
    pub site: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RefsResult {
    pub target: String,
    pub target_kind: &'static str,
    pub total_refs: usize,
    pub truncated: bool,
    pub hits: Vec<RefHit>,
}

fn source_basename(index: &Index, cid: ClassId) -> Option<String> {
    let rec = index.class(cid);
    if !rec.source_id.is_valid() {
        return None;
    }
    let path = index.str(index.source(rec.source_id).path);
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    Some(base.to_owned())
}

/// Collect all transitive superclasses and implemented/extended interfaces of `root`.
pub fn all_supertypes(index: &Index, root: ClassId) -> Vec<ClassId> {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut out = Vec::new();
    visited.insert(root.0);
    queue.push_back(root);

    while let Some(cur) = queue.pop_front() {
        let rec = index.class(cur);
        if rec.super_class.is_valid() && visited.insert(rec.super_class.0) {
            out.push(rec.super_class);
            queue.push_back(rec.super_class);
        }
        for &iface in index.class_ifaces.slice(cur.0) {
            if visited.insert(iface.0) {
                out.push(iface);
                queue.push_back(iface);
            }
        }
    }
    out
}

/// Collect all transitive subclasses and implementors of `root`.
pub fn all_subtypes(index: &Index, root: ClassId) -> Vec<ClassId> {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut out = Vec::new();
    visited.insert(root.0);
    queue.push_back(root);

    while let Some(cur) = queue.pop_front() {
        for &sub in index.class_subclasses.slice(cur.0) {
            if visited.insert(sub.0) {
                out.push(sub);
                queue.push_back(sub);
            }
        }
        for &imp in index.class_implementors.slice(cur.0) {
            if visited.insert(imp.0) {
                out.push(imp);
                queue.push_back(imp);
            }
        }
    }
    out
}

/// Per-query dispatch memoization cache (eliminates redundant `all_subtypes`/`all_supertypes`
/// traversals on high-fanout interfaces/classes like `Object`, `Map`, `Collection`, `Runnable`).
#[derive(Default)]
struct DispatchCache {
    subtypes: HashMap<u32, Vec<ClassId>>,
    supertypes: HashMap<u32, Vec<ClassId>>,
    rta_live: HashMap<u32, bool>,
    /// `(declared_target_mid, mode_u8) -> (resolved_poly_targets, filtered_uninstantiated)`
    virtual_targets: HashMap<(u32, u8), (Vec<MethodId>, usize)>,
}

impl DispatchCache {
    fn subtypes_of(&mut self, index: &Index, root: ClassId) -> &[ClassId] {
        self.subtypes
            .entry(root.0)
            .or_insert_with(|| all_subtypes(index, root))
            .as_slice()
    }

    fn supertypes_of(&mut self, index: &Index, root: ClassId) -> &[ClassId] {
        self.supertypes
            .entry(root.0)
            .or_insert_with(|| all_supertypes(index, root))
            .as_slice()
    }

    fn is_rta_live(&mut self, index: &Index, cid: ClassId) -> bool {
        if let Some(&v) = self.rta_live.get(&cid.0) {
            return v;
        }
        let rec = index.class(cid);
        let live = if !rec.is_defined() {
            true
        } else if rec.is_concrete() {
            rec.is_instantiated()
        } else {
            let subs = self
                .subtypes
                .entry(cid.0)
                .or_insert_with(|| all_subtypes(index, cid));
            subs.iter().any(|&s| {
                let r = index.class(s);
                r.is_concrete() && r.is_instantiated()
            })
        };
        self.rta_live.insert(cid.0, live);
        live
    }

    /// Resolve all concrete polymorphic targets for a virtual/interface call to `declared_target`
    /// under `mode`, handling direct overrides, concrete methods inherited from abstract superclasses,
    /// and interface `default` methods!
    fn resolve_virtual_targets(
        &mut self,
        index: &Index,
        declared_target: MethodId,
        direct_resolved: MethodId,
        mode: DispatchMode,
    ) -> (&[MethodId], usize) {
        let key = (declared_target.0, mode as u8);
        if !self.virtual_targets.contains_key(&key) {
            let tm = index.method(declared_target);
            let tname = index.str(tm.name);
            let tdesc = index.str(tm.desc);
            let subs = self
                .subtypes
                .entry(tm.owner.0)
                .or_insert_with(|| all_subtypes(index, tm.owner))
                .clone();

            let mut targets = Vec::new();
            let mut seen_targets: HashSet<u32> = HashSet::new();
            seen_targets.insert(direct_resolved.0);
            let mut filtered_impls: HashSet<u32> = HashSet::new();

            for sub in subs {
                let sub_rec = index.class(sub);
                if !sub_rec.is_concrete() {
                    continue;
                }
                let Some(impl_m) = resolve_concrete_impl(index, sub, tname, tdesc) else {
                    continue;
                };
                if impl_m == direct_resolved {
                    continue;
                }
                if mode == DispatchMode::Rta && !sub_rec.is_instantiated() {
                    filtered_impls.insert(impl_m.0);
                    continue;
                }
                if seen_targets.insert(impl_m.0) {
                    targets.push(impl_m);
                }
            }
            // Don't count an impl as filtered if another instantiated subclass reached the same impl!
            filtered_impls.retain(|id| !seen_targets.contains(id));
            self.virtual_targets
                .insert(key, (targets, filtered_impls.len()));
        }
        let entry = &self.virtual_targets[&key];
        (entry.0.as_slice(), entry.1)
    }
}

/// Resolve the concrete implementation of `(name, desc)` invoked on runtime class `sub`:
/// walks `sub`'s superclass chain first, then checks transitive interfaces for `default` methods.
fn resolve_concrete_impl(
    index: &Index,
    sub: ClassId,
    name: &str,
    desc: &str,
) -> Option<MethodId> {
    if let Some(m) = resolve_inherited_concrete(index, sub, name, desc) {
        return Some(m);
    }
    // Java 8+ default interface methods (defined & non-abstract on an ancestor interface)
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    let mut cur = sub;
    let mut hops = 0usize;
    while cur.is_valid() && hops < 64 {
        for &iface in index.class_ifaces.slice(cur.0) {
            if visited.insert(iface.0) {
                queue.push_back(iface);
            }
        }
        let rec = index.class(cur);
        if !rec.is_defined() {
            break;
        }
        cur = rec.super_class;
        hops += 1;
    }
    while let Some(iface) = queue.pop_front() {
        if let Some(mid) = index.lookup_method(iface, name, desc) {
            let m = index.method(mid);
            if m.is_defined() && !m.is_abstract() && !m.is_static() && !m.is_private() {
                return Some(mid);
            }
        }
        for &parent in index.class_ifaces.slice(iface.0) {
            if visited.insert(parent.0) {
                queue.push_back(parent);
            }
        }
    }
    None
}

/// Resolve one-hop outgoing callees of `caller` under `mode`.
/// Returns `(Vec<(callee, CallKind, polymorphic)>, filtered_uninstantiated)`.
pub fn expand_callees_one_hop(
    index: &Index,
    caller: MethodId,
    mode: DispatchMode,
) -> (Vec<(MethodId, CallKind, bool)>, usize) {
    let mut cache = DispatchCache::default();
    expand_callees_cached(index, caller, mode, &mut cache)
}

fn expand_callees_cached(
    index: &Index,
    caller: MethodId,
    mode: DispatchMode,
    cache: &mut DispatchCache,
) -> (Vec<(MethodId, CallKind, bool)>, usize) {
    let mut out = Vec::new();
    let mut seen: HashSet<(u32, u8)> = HashSet::new();
    let mut filtered_uninst = 0usize;

    for &edge in index.call_out.slice(caller.0) {
        let target = edge.method();
        let kind = edge.kind();

        if !kind.is_polymorphic() || mode == DispatchMode::Strict {
            if seen.insert((target.0, kind as u8)) {
                out.push((target, kind, false));
            }
            continue;
        }

        let tm = index.method(target);
        let tname = index.str(tm.name);
        let tdesc = index.str(tm.desc);
        if tm.is_static() || tm.is_private() || tname == "<init>" || tname == "<clinit>" {
            if seen.insert((target.0, kind as u8)) {
                out.push((target, kind, false));
            }
            continue;
        }

        // Always keep the declared target (or its inherited concrete definition on superclass)
        // so calls to external/JDK interfaces or concrete classes are never lost.
        let direct_resolved =
            resolve_concrete_impl(index, tm.owner, tname, tdesc).unwrap_or(target);
        if seen.insert((direct_resolved.0, kind as u8)) {
            out.push((direct_resolved, kind, direct_resolved != target));
        }

        // Expand concrete overriding / inherited-from-abstract / default-interface targets.
        let (poly_targets, filt) =
            cache.resolve_virtual_targets(index, target, direct_resolved, mode);
        filtered_uninst += filt;
        for &sub_m in poly_targets {
            if seen.insert((sub_m.0, kind as u8)) {
                out.push((sub_m, kind, true));
            }
        }
    }

    (out, filtered_uninst)
}

fn resolve_inherited_concrete(
    index: &Index,
    owner: ClassId,
    name: &str,
    desc: &str,
) -> Option<MethodId> {
    let mut cur = owner;
    let mut hops = 0usize;
    while cur.is_valid() && hops < 64 {
        let rec = index.class(cur);
        if !rec.is_defined() || rec.is_interface() {
            return None;
        }
        if let Some(mid) = index.lookup_method(cur, name, desc) {
            let m = index.method(mid);
            if m.is_defined() && !m.is_abstract() && !m.is_static() && !m.is_private() {
                return Some(mid);
            }
        }
        cur = rec.super_class;
        hops += 1;
    }
    None
}

/// Resolve one-hop incoming callers of `target` under `mode`.
/// `is_explicit_root` allows polymorphic ancestor lookup for the user's explicit query target
/// even if the target class has no direct `new` opcode in indexed bytecode (e.g. Servlet/DI bean).
pub fn expand_callers_one_hop(
    index: &Index,
    target: MethodId,
    mode: DispatchMode,
    is_explicit_root: bool,
) -> (Vec<(MethodId, CallKind, bool)>, usize) {
    let mut cache = DispatchCache::default();
    expand_callers_cached(index, target, mode, is_explicit_root, &mut cache)
}

fn expand_callers_cached(
    index: &Index,
    target: MethodId,
    mode: DispatchMode,
    is_explicit_root: bool,
    cache: &mut DispatchCache,
) -> (Vec<(MethodId, CallKind, bool)>, usize) {
    let mut out = Vec::new();
    let mut seen: HashSet<(u32, u8)> = HashSet::new();
    let mut filtered_uninst = 0usize;

    // 1. Direct callers targeting this exact MethodId
    for &edge in index.call_in.slice(target.0) {
        if seen.insert((edge.method().0, edge.kind() as u8)) {
            out.push((edge.method(), edge.kind(), false));
        }
    }

    if mode == DispatchMode::Strict {
        return (out, 0);
    }

    let tm = index.method(target);
    let tname = index.str(tm.name);
    let tdesc = index.str(tm.desc);
    if tm.is_static() || tm.is_private() || tname == "<init>" || tname == "<clinit>" {
        return (out, 0);
    }

    let owner_rec = index.class(tm.owner);
    if mode == DispatchMode::Rta && !is_explicit_root && !cache.is_rta_live(index, tm.owner) {
        // Intermediate class with no instantiated concrete type: do not propagate polymorphic callers.
        let mut skipped = 0usize;
        let ancs = cache.supertypes_of(index, tm.owner).to_vec();
        for anc in ancs {
            if let Some(anc_m) = index.lookup_method(anc, tname, tdesc) {
                for &edge in index.call_in.slice(anc_m.0) {
                    if edge.kind().is_polymorphic() {
                        skipped += 1;
                    }
                }
            }
        }
        return (out, skipped);
    }

    // 2. Polymorphic callers targeting ancestor superclass/interface declarations of `(tname, tdesc)`
    let ancs = cache.supertypes_of(index, tm.owner).to_vec();
    for anc in ancs {
        let Some(anc_m) = index.lookup_method(anc, tname, tdesc) else {
            continue;
        };
        for &edge in index.call_in.slice(anc_m.0) {
            if edge.kind().is_polymorphic() && seen.insert((edge.method().0, edge.kind() as u8)) {
                out.push((edge.method(), edge.kind(), true));
            }
        }
    }

    // 3. Direct calls targeting subtypes that inherit `target` without overriding it!
    if owner_rec.is_defined() {
        let subs = cache.subtypes_of(index, tm.owner).to_vec();
        for sub in subs {
            let Some(sub_m) = index.lookup_method(sub, tname, tdesc) else {
                continue;
            };
            let sm = index.method(sub_m);
            if !sm.is_defined() {
                if mode == DispatchMode::Rta && !cache.is_rta_live(index, sub) {
                    filtered_uninst += index.call_in.slice(sub_m.0).len();
                    continue;
                }
                for &edge in index.call_in.slice(sub_m.0) {
                    if seen.insert((edge.method().0, edge.kind() as u8)) {
                        out.push((edge.method(), edge.kind(), true));
                    }
                }
            }
        }
    }

    (out, filtered_uninst)
}

/// Multi-hop `callers` query with BFS, deduplication, and token-safe `--limit`.
pub fn query_callers(
    index: &Index,
    roots: &[MethodId],
    mode: DispatchMode,
    max_depth: usize,
    limit: usize,
) -> CallQueryResult {
    let max_depth = max_depth.clamp(1, 16);
    let mut visited: HashSet<u32> = HashSet::new();
    let mut queue: VecDeque<(MethodId, usize)> = VecDeque::new();
    for &r in roots {
        if visited.insert(r.0) {
            queue.push_back((r, 0));
        }
    }

    let mut all_hits: Vec<CallHit> = Vec::new();
    let mut total_filtered = 0usize;
    let mut cache = DispatchCache::default();

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        let is_root = depth == 0;
        let via = if depth > 0 {
            Some(format_method_display(index, cur))
        } else {
            None
        };
        let (callers, filtered) = expand_callers_cached(index, cur, mode, is_root, &mut cache);
        total_filtered += filtered;

        for (caller, kind, poly) in callers {
            if visited.insert(caller.0) {
                let cm = index.method(caller);
                all_hits.push(CallHit {
                    method: format_method_display(index, caller),
                    raw_desc: index.str(cm.desc).to_owned(),
                    kind,
                    depth: depth + 1,
                    polymorphic: poly,
                    instantiated: index.class(cm.owner).is_instantiated(),
                    via: via.clone(),
                    source: source_basename(index, cm.owner),
                });
                if depth + 1 < max_depth {
                    queue.push_back((caller, depth + 1));
                }
            }
        }
    }

    let total_found = all_hits.len();
    let truncated = limit > 0 && total_found > limit;
    if truncated {
        all_hits.truncate(limit);
    }

    CallQueryResult {
        targets: roots
            .iter()
            .map(|&m| format_method_display(index, m))
            .collect(),
        mode,
        depth: max_depth,
        total_found,
        truncated,
        filtered_uninstantiated: total_filtered,
        hits: all_hits,
    }
}

/// Multi-hop `callees` query with BFS, deduplication, and token-safe `--limit`.
pub fn query_callees(
    index: &Index,
    roots: &[MethodId],
    mode: DispatchMode,
    max_depth: usize,
    limit: usize,
) -> CallQueryResult {
    let max_depth = max_depth.clamp(1, 16);
    let mut visited: HashSet<u32> = HashSet::new();
    let mut queue: VecDeque<(MethodId, usize)> = VecDeque::new();
    for &r in roots {
        if visited.insert(r.0) {
            queue.push_back((r, 0));
        }
    }

    let mut all_hits: Vec<CallHit> = Vec::new();
    let mut total_filtered = 0usize;
    let mut cache = DispatchCache::default();

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        let via = if depth > 0 {
            Some(format_method_display(index, cur))
        } else {
            None
        };
        let (callees, filtered) = expand_callees_cached(index, cur, mode, &mut cache);
        total_filtered += filtered;

        for (callee, kind, poly) in callees {
            if visited.insert(callee.0) {
                let cm = index.method(callee);
                all_hits.push(CallHit {
                    method: format_method_display(index, callee),
                    raw_desc: index.str(cm.desc).to_owned(),
                    kind,
                    depth: depth + 1,
                    polymorphic: poly,
                    instantiated: index.class(cm.owner).is_instantiated(),
                    via: via.clone(),
                    source: source_basename(index, cm.owner),
                });
                if depth + 1 < max_depth {
                    queue.push_back((callee, depth + 1));
                }
            }
        }
    }

    let total_found = all_hits.len();
    let truncated = limit > 0 && total_found > limit;
    if truncated {
        all_hits.truncate(limit);
    }

    CallQueryResult {
        targets: roots
            .iter()
            .map(|&m| format_method_display(index, m))
            .collect(),
        mode,
        depth: max_depth,
        total_found,
        truncated,
        filtered_uninstantiated: total_filtered,
        hits: all_hits,
    }
}

/// Bidirectional BFS shortest/top-K call paths between `sources` and `sinks`.
pub fn query_paths(
    index: &Index,
    sources: &[MethodId],
    sinks: &[MethodId],
    mode: DispatchMode,
    max_depth: usize,
    max_paths: usize,
) -> PathQueryResult {
    const MAX_EXPLORED_NODES: usize = 200_000;
    let max_depth = max_depth.clamp(1, 20);
    let max_paths = max_paths.clamp(1, 50);

    let mut total_filtered = 0usize;
    let mut paths: Vec<CallPath> = Vec::new();
    let mut seen_path_sigs: HashSet<Vec<u32>> = HashSet::new();

    // Trivial 0-hop match
    let sink_set: HashSet<u32> = sinks.iter().map(|m| m.0).collect();
    for &src in sources {
        if sink_set.contains(&src.0) && seen_path_sigs.insert(vec![src.0]) {
            let sm = index.method(src);
            paths.push(CallPath {
                hops: 0,
                steps: vec![PathStep {
                    method: format_method_display(index, src),
                    raw_desc: index.str(sm.desc).to_owned(),
                    edge_kind: None,
                    polymorphic: false,
                    source: source_basename(index, sm.owner),
                }],
            });
            if paths.len() >= max_paths {
                return PathQueryResult {
                    from: sources.iter().map(|&m| format_method_display(index, m)).collect(),
                    to: sinks.iter().map(|&m| format_method_display(index, m)).collect(),
                    mode,
                    max_depth,
                    nodes_explored: sources.len(),
                    filtered_uninstantiated: 0,
                    paths,
                };
            }
        }
    }

    // Forward state: node -> (depth, Option<(prev_node, CallKind, polymorphic)>)
    let mut fwd_parent: HashMap<u32, (usize, Option<(u32, CallKind, bool)>)> = HashMap::new();
    let mut fwd_frontier: Vec<u32> = Vec::new();
    for &s in sources {
        if fwd_parent.insert(s.0, (0, None)).is_none() {
            fwd_frontier.push(s.0);
        }
    }

    // Backward state: node -> (depth_from_sink, Option<(next_node_towards_sink, CallKind, polymorphic)>)
    let mut bwd_parent: HashMap<u32, (usize, Option<(u32, CallKind, bool)>)> = HashMap::new();
    let mut bwd_frontier: Vec<u32> = Vec::new();
    for &t in sinks {
        if bwd_parent.insert(t.0, (0, None)).is_none() {
            bwd_frontier.push(t.0);
        }
    }

    let mut fwd_depth = 0usize;
    let mut bwd_depth = 0usize;
    let mut explored = fwd_frontier.len() + bwd_frontier.len();
    let mut cache = DispatchCache::default();

    while !fwd_frontier.is_empty()
        && !bwd_frontier.is_empty()
        && fwd_depth + bwd_depth < max_depth
        && explored < MAX_EXPLORED_NODES
        && paths.len() < max_paths
    {
        let expand_fwd = fwd_frontier.len() <= bwd_frontier.len();
        if expand_fwd {
            let mut next_frontier = Vec::new();
            let new_depth = fwd_depth + 1;
            for &u in &fwd_frontier {
                let (callees, filt) = expand_callees_cached(index, MethodId(u), mode, &mut cache);
                total_filtered += filt;
                for (v, kind, poly) in callees {
                    // Check meeting point in backward tree!
                    if let Some(&(bd, _)) = bwd_parent.get(&v.0) {
                        if new_depth + bd <= max_depth {
                            if let Some((node_seq, cp)) = reconstruct_meeting_path(
                                index,
                                u,
                                v.0,
                                kind,
                                poly,
                                &fwd_parent,
                                &bwd_parent,
                            ) {
                                if seen_path_sigs.insert(node_seq) {
                                    paths.push(cp);
                                    if paths.len() >= max_paths {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !fwd_parent.contains_key(&v.0) {
                        fwd_parent.insert(v.0, (new_depth, Some((u, kind, poly))));
                        next_frontier.push(v.0);
                        explored += 1;
                        if explored >= MAX_EXPLORED_NODES {
                            break;
                        }
                    }
                }
                if paths.len() >= max_paths || explored >= MAX_EXPLORED_NODES {
                    break;
                }
            }
            fwd_frontier = next_frontier;
            fwd_depth = new_depth;
        } else {
            let mut next_frontier = Vec::new();
            let new_depth = bwd_depth + 1;
            let is_root_layer = bwd_depth == 0;
            for &v in &bwd_frontier {
                let (callers, filt) =
                    expand_callers_cached(index, MethodId(v), mode, is_root_layer, &mut cache);
                total_filtered += filt;
                for (u, kind, poly) in callers {
                    if let Some(&(fd, _)) = fwd_parent.get(&u.0) {
                        if fd + new_depth <= max_depth {
                            if let Some((node_seq, cp)) = reconstruct_meeting_path(
                                index,
                                u.0,
                                v,
                                kind,
                                poly,
                                &fwd_parent,
                                &bwd_parent,
                            ) {
                                if seen_path_sigs.insert(node_seq) {
                                    paths.push(cp);
                                    if paths.len() >= max_paths {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !bwd_parent.contains_key(&u.0) {
                        bwd_parent.insert(u.0, (new_depth, Some((v, kind, poly))));
                        next_frontier.push(u.0);
                        explored += 1;
                        if explored >= MAX_EXPLORED_NODES {
                            break;
                        }
                    }
                }
                if paths.len() >= max_paths || explored >= MAX_EXPLORED_NODES {
                    break;
                }
            }
            bwd_frontier = next_frontier;
            bwd_depth = new_depth;
        }
    }

    paths.sort_by_key(|p| p.hops);

    PathQueryResult {
        from: sources
            .iter()
            .map(|&m| format_method_display(index, m))
            .collect(),
        to: sinks
            .iter()
            .map(|&m| format_method_display(index, m))
            .collect(),
        mode,
        max_depth,
        nodes_explored: explored,
        filtered_uninstantiated: total_filtered,
        paths,
    }
}

fn reconstruct_meeting_path(
    index: &Index,
    u: u32,
    v: u32,
    mid_kind: CallKind,
    mid_poly: bool,
    fwd_parent: &HashMap<u32, (usize, Option<(u32, CallKind, bool)>)>,
    bwd_parent: &HashMap<u32, (usize, Option<(u32, CallKind, bool)>)>,
) -> Option<(Vec<u32>, CallPath)> {
    // Walk backward from `u` to source.
    let mut left_nodes: Vec<(u32, Option<(CallKind, bool)>)> = Vec::new();
    let mut cur = u;
    let mut guard = 0usize;
    loop {
        guard += 1;
        if guard > 64 {
            return None;
        }
        let &(_, prev) = fwd_parent.get(&cur)?;
        match prev {
            Some((p, k, poly)) => {
                left_nodes.push((cur, Some((k, poly))));
                cur = p;
            }
            None => {
                left_nodes.push((cur, None));
                break;
            }
        }
    }
    left_nodes.reverse();

    // Walk forward from `v` to sink.
    let mut steps = Vec::new();
    let mut seq = Vec::new();
    let mut used = HashSet::new();

    for (nid, edge_info) in left_nodes {
        if !used.insert(nid) {
            return None; // avoid cycle
        }
        seq.push(nid);
        let m = index.method(MethodId(nid));
        steps.push(PathStep {
            method: format_method_display(index, MethodId(nid)),
            raw_desc: index.str(m.desc).to_owned(),
            edge_kind: edge_info.map(|(k, _)| k),
            polymorphic: edge_info.map(|(_, p)| p).unwrap_or(false),
            source: source_basename(index, m.owner),
        });
    }

    // Add `v` and follow `bwd_parent` to sink.
    let mut cur_r = v;
    let mut cur_edge = (mid_kind, mid_poly);
    let mut guard_r = 0usize;
    loop {
        guard_r += 1;
        if guard_r > 64 || !used.insert(cur_r) {
            return None;
        }
        seq.push(cur_r);
        let m = index.method(MethodId(cur_r));
        steps.push(PathStep {
            method: format_method_display(index, MethodId(cur_r)),
            raw_desc: index.str(m.desc).to_owned(),
            edge_kind: Some(cur_edge.0),
            polymorphic: cur_edge.1,
            source: source_basename(index, m.owner),
        });
        let &(_, next) = bwd_parent.get(&cur_r)?;
        match next {
            Some((nxt, k, poly)) => {
                cur_r = nxt;
                cur_edge = (k, poly);
            }
            None => break,
        }
    }

    let hops = steps.len().saturating_sub(1);
    Some((seq, CallPath { hops, steps }))
}

/// Query class hierarchy (supertypes and/or subtypes).
pub fn query_hierarchy(
    index: &Index,
    cid: ClassId,
    include_up: bool,
    include_down: bool,
    max_depth: usize,
    limit: usize,
) -> HierarchyResult {
    let rec = index.class(cid);
    let max_depth = max_depth.clamp(1, 32);

    let mut supertypes = Vec::new();
    if include_up {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(cid.0);
        queue.push_back((cid, 0usize));
        while let Some((cur, d)) = queue.pop_front() {
            if d >= max_depth {
                continue;
            }
            let crec = index.class(cur);
            if crec.super_class.is_valid() && visited.insert(crec.super_class.0) {
                let sr = index.class(crec.super_class);
                supertypes.push(HierarchyNode {
                    class_name: format_java_class(index.class_name(crec.super_class)),
                    depth: d + 1,
                    relation: "extends",
                    is_interface: sr.is_interface(),
                    is_abstract: sr.is_abstract(),
                    instantiated: sr.is_instantiated(),
                    defined: sr.is_defined(),
                    source: source_basename(index, crec.super_class),
                });
                queue.push_back((crec.super_class, d + 1));
            }
            for &iface in index.class_ifaces.slice(cur.0) {
                if visited.insert(iface.0) {
                    let ir = index.class(iface);
                    supertypes.push(HierarchyNode {
                        class_name: format_java_class(index.class_name(iface)),
                        depth: d + 1,
                        relation: if crec.is_interface() {
                            "extends"
                        } else {
                            "implements"
                        },
                        is_interface: ir.is_interface(),
                        is_abstract: ir.is_abstract(),
                        instantiated: ir.is_instantiated(),
                        defined: ir.is_defined(),
                        source: source_basename(index, iface),
                    });
                    queue.push_back((iface, d + 1));
                }
            }
        }
    }

    let mut subtypes = Vec::new();
    if include_down {
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(cid.0);
        queue.push_back((cid, 0usize));
        while let Some((cur, d)) = queue.pop_front() {
            if d >= max_depth {
                continue;
            }
            for &sub in index.class_subclasses.slice(cur.0) {
                if visited.insert(sub.0) {
                    let sr = index.class(sub);
                    subtypes.push(HierarchyNode {
                        class_name: format_java_class(index.class_name(sub)),
                        depth: d + 1,
                        relation: "subclass",
                        is_interface: sr.is_interface(),
                        is_abstract: sr.is_abstract(),
                        instantiated: sr.is_instantiated(),
                        defined: sr.is_defined(),
                        source: source_basename(index, sub),
                    });
                    queue.push_back((sub, d + 1));
                }
            }
            for &imp in index.class_implementors.slice(cur.0) {
                if visited.insert(imp.0) {
                    let ir = index.class(imp);
                    subtypes.push(HierarchyNode {
                        class_name: format_java_class(index.class_name(imp)),
                        depth: d + 1,
                        relation: if ir.is_interface() {
                            "subinterface"
                        } else {
                            "implements"
                        },
                        is_interface: ir.is_interface(),
                        is_abstract: ir.is_abstract(),
                        instantiated: ir.is_instantiated(),
                        defined: ir.is_defined(),
                        source: source_basename(index, imp),
                    });
                    queue.push_back((imp, d + 1));
                }
            }
        }
    }

    // Prioritize instantiated concrete classes first at each depth level!
    subtypes.sort_by(|a, b| {
        a.depth
            .cmp(&b.depth)
            .then_with(|| b.instantiated.cmp(&a.instantiated))
            .then_with(|| a.class_name.cmp(&b.class_name))
    });

    let total_subtypes = subtypes.len();
    let subtypes_truncated = limit > 0 && total_subtypes > limit;
    if subtypes_truncated {
        subtypes.truncate(limit);
    }

    HierarchyResult {
        target: format_java_class(index.class_name(cid)),
        is_interface: rec.is_interface(),
        is_abstract: rec.is_abstract(),
        instantiated: rec.is_instantiated(),
        defined: rec.is_defined(),
        source: source_basename(index, cid),
        supertypes,
        subtypes,
        total_subtypes,
        subtypes_truncated,
    }
}

/// Produce a compact pure-bytecode class outline (no decompiler needed).
pub fn query_outline(index: &Index, cid: ClassId, include_synthetic: bool) -> ClassOutline {
    let rec = index.class(cid);
    let flags = ClassFlags(rec.access_flags).names().join(" ");
    let super_class = if rec.super_class.is_valid() {
        let s = format_java_class(index.class_name(rec.super_class));
        if s == "java.lang.Object" {
            None
        } else {
            Some(s)
        }
    } else {
        None
    };
    let interfaces = index
        .class_ifaces
        .slice(cid.0)
        .iter()
        .map(|&i| format_java_class(index.class_name(i)))
        .collect();

    let format_anns = |items: &[crate::model::AnnItem]| -> Vec<OutlineAnnotation> {
        items
            .iter()
            .map(|a| OutlineAnnotation {
                name: format!("@{}", simple_class_name(index.class_name(a.ann_class))),
                value: index.strings.get_opt(a.value).map(str::to_owned),
            })
            .collect()
    };

    let mut fields = Vec::new();
    for &fid in index.class_fields.slice(cid.0) {
        let f = index.field(fid);
        if !f.is_defined() {
            continue;
        }
        let ff = FieldFlags(f.access_flags);
        if !include_synthetic && ff.contains(FieldFlags::SYNTHETIC) {
            continue;
        }
        fields.push(OutlineField {
            flags: ff.names().join(" "),
            field_type: format_type_desc(index.str(f.desc)),
            name: index.str(f.name).to_owned(),
            raw_desc: index.str(f.desc).to_owned(),
            annotations: format_anns(index.field_anns.slice(fid.0)),
        });
    }

    let mut methods = Vec::new();
    for &mid in index.class_methods.slice(cid.0) {
        let m = index.method(mid);
        if !m.is_defined() {
            continue;
        }
        let mf = MethodFlags(m.access_flags);
        if !include_synthetic
            && (mf.contains(MethodFlags::SYNTHETIC) || mf.contains(MethodFlags::BRIDGE))
        {
            continue;
        }
        let desc = index.str(m.desc);
        methods.push(OutlineMethod {
            flags: mf.names().join(" "),
            return_type: format_method_return(desc),
            name: index.str(m.name).to_owned(),
            params: format_method_params(desc),
            raw_desc: desc.to_owned(),
            code_bytes: m.code_bytes,
            annotations: format_anns(index.method_anns.slice(mid.0)),
        });
    }

    ClassOutline {
        class_name: format_java_class(index.class_name(cid)),
        flags,
        super_class,
        interfaces,
        defined: rec.is_defined(),
        instantiated: rec.is_instantiated(),
        source: source_basename(index, cid),
        entry_path: index.strings.get_opt(rec.entry_path).map(str::to_owned),
        annotations: format_anns(index.class_anns.slice(cid.0)),
        fields,
        methods,
    }
}

/// Query all references to a specific field (`[R]`, `[W]`, `[RW]`).
pub fn query_field_refs(index: &Index, fid: FieldId, limit: usize) -> RefsResult {
    let f = index.field(fid);
    let target = format!(
        "{}#{} : {}",
        format_java_class(index.class_name(f.owner)),
        index.str(f.name),
        format_type_desc(index.str(f.desc))
    );
    let raw = index.field_refs.slice(fid.0);
    let total_refs = raw.len();
    let truncated = limit > 0 && total_refs > limit;
    let take_n = if truncated { limit } else { total_refs };

    let mut hits = Vec::with_capacity(take_n);
    for &r in &raw[..take_n] {
        let mid = r.method();
        let rw = match (r.is_read(), r.is_write()) {
            (true, true) => "RW",
            (true, false) => "R",
            (false, true) => "W",
            (false, false) => "?",
        };
        hits.push(RefHit {
            kind: rw,
            site: format_method_display(index, mid),
            detail: None,
            source: source_basename(index, index.method(mid).owner),
        });
    }

    RefsResult {
        target,
        target_kind: "field",
        total_refs,
        truncated,
        hits,
    }
}

/// Query all usages of an annotation class (`@Annotation`).
pub fn query_annotation_refs(index: &Index, ann_cid: ClassId, limit: usize) -> RefsResult {
    let target = format!("@{}", format_java_class(index.class_name(ann_cid)));
    let raw = index.ann_usages.slice(ann_cid.0);
    let total_refs = raw.len();
    let truncated = limit > 0 && total_refs > limit;
    let take_n = if truncated { limit } else { total_refs };

    let mut hits = Vec::with_capacity(take_n);
    for &u in &raw[..take_n] {
        let val = index.strings.get_opt(u.value).map(str::to_owned);
        let (kind, site, src) = match u.target.kind() {
            AnnTargetKind::Class => {
                let cid = ClassId(u.target.raw_id());
                (
                    "class",
                    format_java_class(index.class_name(cid)),
                    source_basename(index, cid),
                )
            }
            AnnTargetKind::Method => {
                let mid = MethodId(u.target.raw_id());
                (
                    "method",
                    format_method_display(index, mid),
                    source_basename(index, index.method(mid).owner),
                )
            }
            AnnTargetKind::Field => {
                let fid = FieldId(u.target.raw_id());
                let f = index.field(fid);
                (
                    "field",
                    format!(
                        "{}#{} : {}",
                        format_java_class(index.class_name(f.owner)),
                        index.str(f.name),
                        format_type_desc(index.str(f.desc))
                    ),
                    source_basename(index, f.owner),
                )
            }
        };
        hits.push(RefHit {
            kind,
            site,
            detail: val,
            source: src,
        });
    }

    RefsResult {
        target,
        target_kind: "annotation",
        total_refs,
        truncated,
        hits,
    }
}

/// Query all references to a class: subclasses, implementors, annotations, type refs (`new`/`cast`/`instanceof`/`catch`/`class`), and method call sites.
pub fn query_class_refs(index: &Index, cid: ClassId, limit: usize) -> RefsResult {
    let target = format_java_class(index.class_name(cid));
    let mut hits: Vec<RefHit> = Vec::new();

    // 1. Direct subclasses & implementors
    for &sub in index.class_subclasses.slice(cid.0) {
        hits.push(RefHit {
            kind: "extends",
            site: format_java_class(index.class_name(sub)),
            detail: None,
            source: source_basename(index, sub),
        });
    }
    for &imp in index.class_implementors.slice(cid.0) {
        hits.push(RefHit {
            kind: "implements",
            site: format_java_class(index.class_name(imp)),
            detail: None,
            source: source_basename(index, imp),
        });
    }

    // 2. Annotation usages (if used as an annotation)
    for &u in index.ann_usages.slice(cid.0) {
        let val = index.strings.get_opt(u.value).map(str::to_owned);
        let (site, src) = match u.target.kind() {
            AnnTargetKind::Class => {
                let c = ClassId(u.target.raw_id());
                (format_java_class(index.class_name(c)), source_basename(index, c))
            }
            AnnTargetKind::Method => {
                let m = MethodId(u.target.raw_id());
                (
                    format_method_display(index, m),
                    source_basename(index, index.method(m).owner),
                )
            }
            AnnTargetKind::Field => {
                let f = FieldId(u.target.raw_id());
                let fr = index.field(f);
                (
                    format!("{}#{}", format_java_class(index.class_name(fr.owner)), index.str(fr.name)),
                    source_basename(index, fr.owner),
                )
            }
        };
        hits.push(RefHit {
            kind: "annotation",
            site,
            detail: val,
            source: src,
        });
    }

    // 3. Bytecode type references (`new`, `cast`, `instanceof`, `catch`, `class`, `array`)
    for &tr in index.type_refs.slice(cid.0) {
        let mut tags = Vec::new();
        if (tr.flags & type_ref_flags::NEW) != 0 {
            tags.push("new");
        }
        if (tr.flags & type_ref_flags::CAST) != 0 {
            tags.push("cast");
        }
        if (tr.flags & type_ref_flags::INSTANCEOF) != 0 {
            tags.push("instanceof");
        }
        if (tr.flags & type_ref_flags::CATCH) != 0 {
            tags.push("catch");
        }
        if (tr.flags & type_ref_flags::CLASS_LIT) != 0 {
            tags.push("class");
        }
        if (tr.flags & type_ref_flags::ARRAY) != 0 {
            tags.push("array");
        }
        hits.push(RefHit {
            kind: "type",
            site: format_method_display(index, tr.method),
            detail: Some(tags.join("|")),
            source: source_basename(index, index.method(tr.method).owner),
        });
    }

    // 4. Direct callers of any method owned by `cid` (deduplicated per caller)
    let mut call_seen = HashSet::new();
    for &mid in index.class_methods.slice(cid.0) {
        let mname = index.str(index.method(mid).name);
        for &edge in index.call_in.slice(mid.0) {
            let caller = edge.method();
            if call_seen.insert((caller.0, mid.0)) {
                hits.push(RefHit {
                    kind: "call",
                    site: format_method_display(index, caller),
                    detail: Some(format!("-> {mname}{}", format_method_params(index.method_desc(mid)))),
                    source: source_basename(index, index.method(caller).owner),
                });
            }
        }
    }

    let total_refs = hits.len();
    let truncated = limit > 0 && total_refs > limit;
    if truncated {
        hits.truncate(limit);
    }

    RefsResult {
        target,
        target_kind: "class",
        total_refs,
        truncated,
        hits,
    }
}

/// Structural symbol search across classes, methods, fields, and `@Annotations`.
/// Does NOT perform source-code full-text search (stays cleanly decoupled from `rg`).
pub fn query_find(
    index: &Index,
    raw_query: &str,
    kind: FindKind,
    defined_only: bool,
    limit: usize,
) -> FindResult {
    let trimmed = raw_query.trim();
    if trimmed.is_empty() {
        return FindResult {
            query: raw_query.to_owned(),
            total_matches: 0,
            truncated: false,
            hits: Vec::new(),
        };
    }

    // Leading `@` automatically narrows to annotation lookup!
    let (eff_kind, pattern) = if let Some(rest) = trimmed.strip_prefix('@') {
        (FindKind::Annotation, rest)
    } else {
        (kind, trimmed)
    };

    let mut scored: Vec<(u8, FindHit)> = Vec::new();
    let mut total_matches = 0usize;
    let collect_cap = if limit > 0 { limit.saturating_mul(8).max(500) } else { usize::MAX };

    // 1. Annotation usages matching annotation class name or annotation value!
    if matches!(eff_kind, FindKind::Annotation | FindKind::All) {
        let ann_pat = pattern.replace('.', "/");
        for (idx, c) in index.classes.iter().enumerate() {
            let usages = index.ann_usages.slice(idx as u32);
            if usages.is_empty() {
                continue;
            }
            let cname = index.str(c.name);
            let simple = simple_class_name(cname);
            let dotted = format_java_class(cname);
            let name_rank = if simple.eq_ignore_ascii_case(pattern)
                || dotted.eq_ignore_ascii_case(pattern)
            {
                Some(0u8)
            } else if pattern_matches(&ann_pat, cname, true)
                || pattern_matches(pattern, simple, true)
            {
                Some(2u8)
            } else {
                None
            };
            if eff_kind == FindKind::Annotation {
                // Match annotation class name OR `@Ann(value)` expression (generic across all annotations!).
                for &u in usages {
                    let val = index.strings.get_opt(u.value);
                    let ann_tag = match val {
                        Some(v) => format!("@{simple}({v})"),
                        None => format!("@{simple}"),
                    };
                    let hit_rank = name_rank.or_else(|| {
                        if let Some(v) = val {
                            if pattern_matches(pattern, v, true)
                                || pattern_matches(pattern, &ann_tag[1..], true)
                            {
                                return Some(1u8);
                            }
                        }
                        None
                    });
                    let Some(r) = hit_rank else {
                        continue;
                    };
                    total_matches += 1;
                    if scored.len() < collect_cap {
                        let (tkind, sym, src) = match u.target.kind() {
                            AnnTargetKind::Class => {
                                let tcid = ClassId(u.target.raw_id());
                                (
                                    "class",
                                    format_java_class(index.class_name(tcid)),
                                    source_basename(index, tcid),
                                )
                            }
                            AnnTargetKind::Method => {
                                let tmid = MethodId(u.target.raw_id());
                                (
                                    "method",
                                    format_method_display(index, tmid),
                                    source_basename(index, index.method(tmid).owner),
                                )
                            }
                            AnnTargetKind::Field => {
                                let tfid = FieldId(u.target.raw_id());
                                let tf = index.field(tfid);
                                (
                                    "field",
                                    format!(
                                        "{}#{}",
                                        format_java_class(index.class_name(tf.owner)),
                                        index.str(tf.name)
                                    ),
                                    source_basename(index, tf.owner),
                                )
                            }
                        };
                        scored.push((
                            r,
                            FindHit {
                                kind: tkind,
                                symbol: sym,
                                detail: Some(ann_tag),
                                source: src,
                            },
                        ));
                    }
                }
            } else if let Some(r) = name_rank {
                total_matches += 1;
                if scored.len() < collect_cap {
                    scored.push((
                        r,
                        FindHit {
                            kind: "annotation",
                            symbol: format!("@{dotted}"),
                            detail: Some(format!("{} usages", usages.len())),
                            source: source_basename(index, ClassId(idx as u32)),
                        },
                    ));
                }
            }
        }
    }

    // 2. Classes
    if matches!(eff_kind, FindKind::Class | FindKind::All) {
        let slash_pat = pattern.replace('.', "/");
        for (idx, c) in index.classes.iter().enumerate() {
            if defined_only && !c.is_defined() {
                continue;
            }
            let cname = index.str(c.name);
            let simple = simple_class_name(cname);
            let rank = if simple == pattern || cname == slash_pat {
                Some(0u8)
            } else if simple.eq_ignore_ascii_case(pattern) {
                Some(1u8)
            } else if pattern_matches(pattern, simple, true) {
                Some(2u8)
            } else if pattern_matches(&slash_pat, cname, true) {
                Some(3u8)
            } else {
                None
            };
            if let Some(r) = rank {
                total_matches += 1;
                if scored.len() < collect_cap {
                    let cid = ClassId(idx as u32);
                    let mcount = index
                        .class_methods
                        .slice(cid.0)
                        .iter()
                        .filter(|&&mid| index.method(mid).is_defined())
                        .count();
                    let mut tags = Vec::new();
                    if c.is_interface() {
                        tags.push("interface");
                    } else if c.is_abstract() {
                        tags.push("abstract");
                    }
                    if c.is_instantiated() {
                        tags.push("new");
                    }
                    if !c.is_defined() {
                        tags.push("external");
                    }
                    let detail = if tags.is_empty() {
                        format!("{mcount} methods")
                    } else {
                        format!("[{}] {mcount} methods", tags.join(","))
                    };
                    scored.push((
                        r,
                        FindHit {
                            kind: "class",
                            symbol: format_java_class(cname),
                            detail: Some(detail),
                            source: source_basename(index, cid),
                        },
                    ));
                }
            }
        }
    }

    // 3. Methods (supports `Class.method`, `Class#method`, or bare method pattern)
    if matches!(eff_kind, FindKind::Method | FindKind::All) {
        let (owner_pat, name_pat) = if let Some((o, m)) = pattern.rsplit_once('#') {
            (Some(o.replace('.', "/")), m)
        } else if let Some((o, m)) = pattern.rsplit_once('.') {
            (Some(o.replace('.', "/")), m)
        } else {
            (None, pattern)
        };

        for (idx, m) in index.methods.iter().enumerate() {
            if defined_only && !m.is_defined() {
                continue;
            }
            let mname = index.str(m.name);
            let name_rank = if mname == name_pat {
                0u8
            } else if mname.eq_ignore_ascii_case(name_pat) {
                1u8
            } else if pattern_matches(name_pat, mname, true) {
                3u8
            } else {
                continue;
            };
            if let Some(ref op) = owner_pat {
                let owner_name = index.class_name(m.owner);
                let owner_simple = simple_class_name(owner_name);
                if !pattern_matches(op, owner_simple, true)
                    && !pattern_matches(op, owner_name, true)
                {
                    continue;
                }
            }
            total_matches += 1;
            if scored.len() < collect_cap {
                let mid = MethodId(idx as u32);
                let detail = if m.has_code() {
                    Some(format!("{}B", m.code_bytes))
                } else if !m.is_defined() {
                    Some("external".to_owned())
                } else {
                    None
                };
                scored.push((
                    name_rank,
                    FindHit {
                        kind: "method",
                        symbol: format_method_display(index, mid),
                        detail,
                        source: source_basename(index, m.owner),
                    },
                ));
            }
        }
    }

    // 4. Fields
    if matches!(eff_kind, FindKind::Field | FindKind::All) {
        let (owner_pat, name_pat) = if let Some((o, f)) = pattern.rsplit_once('#') {
            (Some(o.replace('.', "/")), f)
        } else if let Some((o, f)) = pattern.rsplit_once('.') {
            (Some(o.replace('.', "/")), f)
        } else {
            (None, pattern)
        };

        for f in &index.fields {
            if defined_only && !f.is_defined() {
                continue;
            }
            let fname = index.str(f.name);
            let rank = if fname == name_pat {
                0u8
            } else if fname.eq_ignore_ascii_case(name_pat) {
                1u8
            } else if pattern_matches(name_pat, fname, true) {
                3u8
            } else {
                continue;
            };
            if let Some(ref op) = owner_pat {
                let owner_name = index.class_name(f.owner);
                let owner_simple = simple_class_name(owner_name);
                if !pattern_matches(op, owner_simple, true)
                    && !pattern_matches(op, owner_name, true)
                {
                    continue;
                }
            }
            total_matches += 1;
            if scored.len() < collect_cap {
                scored.push((
                    rank,
                    FindHit {
                        kind: "field",
                        symbol: format!(
                            "{}#{} : {}",
                            format_java_class(index.class_name(f.owner)),
                            fname,
                            format_type_desc(index.str(f.desc))
                        ),
                        detail: None,
                        source: source_basename(index, f.owner),
                    },
                ));
            }
        }
    }

    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.symbol.cmp(&b.1.symbol)));
    let truncated = limit > 0 && total_matches > limit;
    if limit > 0 && scored.len() > limit {
        scored.truncate(limit);
    }

    FindResult {
        query: raw_query.to_owned(),
        total_matches,
        truncated,
        hits: scored.into_iter().map(|(_, h)| h).collect(),
    }
}

/// Format a concise method descriptor helper re-exported for callers.
pub fn format_method_sig_short(desc: &str) -> String {
    format_method_desc(desc)
}
