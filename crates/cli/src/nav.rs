//! CLI implementation for `jprism index` and `jprism nav` subcommands.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Subcommand, ValueEnum};
use jprism_classfile::ClassFile;
use jprism_container::detect_path;
use jprism_decompiler::{
    decompile_class_with_inners, decompile_methods_with_inners, DecompileOptions,
};
use jprism_dex::{convert_android_path, LowerOptions};
use jprism_index::{
    extract_class_bundle_bytes, format_field_display, format_java_class, format_method_display,
    query_annotation_refs, query_callees, query_callers, query_class_refs, query_field_refs,
    query_find, query_hierarchy, query_outline, query_paths, resolve_class, resolve_field,
    resolve_method, BuildOptions, ClassId, DispatchMode, FindKind, Index, IndexBuilder, IndexStats,
    MethodId, ResolveClassResult, ResolveFieldResult, ResolveMethodResult, SourceKind,
};
use serde::Serialize;

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliDispatchMode {
    Rta,
    Cha,
    Strict,
}

impl From<CliDispatchMode> for DispatchMode {
    fn from(m: CliDispatchMode) -> Self {
        match m {
            CliDispatchMode::Rta => DispatchMode::Rta,
            CliDispatchMode::Cha => DispatchMode::Cha,
            CliDispatchMode::Strict => DispatchMode::Strict,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliFindKind {
    All,
    Class,
    Method,
    Field,
    Annotation,
}

impl From<CliFindKind> for FindKind {
    fn from(k: CliFindKind) -> Self {
        match k {
            CliFindKind::All => FindKind::All,
            CliFindKind::Class => FindKind::Class,
            CliFindKind::Method => FindKind::Method,
            CliFindKind::Field => FindKind::Field,
            CliFindKind::Annotation => FindKind::Annotation,
        }
    }
}

#[derive(Subcommand)]
pub enum NavCmd {
    /// Show summary statistics and indexed archives for a `.jidx` file
    Stats,
    /// Find classes, methods, fields, or `@Annotations` by name or wildcard (`*Controller`, `@RequestMapping`)
    Find {
        /// Symbol pattern (`*Servlet*`, `Runtime.exec`, `@RequestMapping`, etc.)
        pattern: String,
        /// Restrict symbol kind (auto-set to `annotation` if pattern starts with `@`)
        #[arg(short, long, value_enum, default_value_t = CliFindKind::All)]
        kind: CliFindKind,
        /// Only show symbols defined in indexed archives (omit external references)
        #[arg(long)]
        defined_only: bool,
        /// Maximum number of results to display (`0` = unlimited)
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
    /// Show a compact pure-bytecode class outline (super, interfaces, annotations, fields, methods)
    Outline {
        /// Class name (`com.foo.Bar`, `Bar`, or `com/foo/Bar`)
        class: String,
        /// Include synthetic and bridge members
        #[arg(long)]
        synthetic: bool,
    },
    /// Find methods that call the target method (polymorphic-aware)
    Callers {
        /// Target method (`com.foo.Bar#baz`, `Bar.baz(String)`, `Runtime.exec`)
        method: String,
        /// Virtual dispatch expansion mode (`rta` = instantiated subtypes, `cha` = all subtypes, `strict` = direct edges only)
        #[arg(short, long, value_enum, default_value_t = CliDispatchMode::Rta)]
        mode: CliDispatchMode,
        /// Call-graph traversal depth (1 = direct/polymorphic callers)
        #[arg(short, long, default_value_t = 1)]
        depth: usize,
        /// Maximum results to display (`0` = unlimited)
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
    /// Find methods called by the target method (includes Lambda targets & polymorphic dispatch)
    Callees {
        /// Source method (`com.foo.Bar#baz`, `Bar.baz(String)`)
        method: String,
        /// Virtual dispatch expansion mode
        #[arg(short, long, value_enum, default_value_t = CliDispatchMode::Rta)]
        mode: CliDispatchMode,
        /// Call-graph traversal depth
        #[arg(short, long, default_value_t = 1)]
        depth: usize,
        /// Maximum results to display (`0` = unlimited)
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
    /// Find shortest call paths between a source method/class and a sink method/class
    Path {
        /// Entry method or class (`MyServlet#doPost`, `com.foo.Entry#handle`)
        #[arg(long)]
        from: String,
        /// Target sink method or class (`java.lang.Runtime#exec`, `Runtime.exec`)
        #[arg(long)]
        to: String,
        /// Virtual dispatch expansion mode
        #[arg(short, long, value_enum, default_value_t = CliDispatchMode::Rta)]
        mode: CliDispatchMode,
        /// Maximum call-chain hops
        #[arg(long, default_value_t = 8)]
        max_depth: usize,
        /// Maximum number of paths to return
        #[arg(long, default_value_t = 5)]
        max_paths: usize,
    },
    /// Inspect superclass chain, interfaces, subclasses, and implementors of a class/interface
    Hierarchy {
        /// Class or interface name (`javax.servlet.http.HttpServlet`, `MyService`)
        class: String,
        /// Show only supertypes (superclasses and interfaces)
        #[arg(long, conflicts_with = "down")]
        up: bool,
        /// Show only subtypes (subclasses and implementors)
        #[arg(long, conflicts_with = "up")]
        down: bool,
        /// Maximum traversal depth
        #[arg(short, long, default_value_t = 4)]
        depth: usize,
        /// Maximum subtypes to display (`0` = unlimited)
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
    /// Find references to a class, field (`Class#field`), or `@Annotation`
    Refs {
        /// Target (`@RequestMapping`, `com.foo.Bar#secret`, or `com.foo.Bar`)
        target: String,
        /// Maximum results to display (`0` = unlimited)
        #[arg(short, long, default_value_t = 50)]
        limit: usize,
    },
    /// On-demand decompile one or more classes (`com.foo.Bar`) or methods (`com.foo.Bar#baz`, `com.foo.Bar#*Path*`, `com.foo.Bar#baz(String)`) directly from the indexed archive
    Show {
        /// One or more classes (`com.foo.Bar`) or methods (`com.foo.Bar#baz`, `com.foo.Bar#*Path*`, `com.foo.Bar#baz(String)`, `com.foo.Bar#static`)
        #[arg(required = true)]
        targets: Vec<String>,
    },
}

#[derive(Debug, Serialize)]
struct IndexBuildJson {
    output: String,
    index_bytes: u64,
    elapsed_secs: f64,
    sources_scanned: usize,
    classes_parsed: usize,
    duplicate_classes_skipped: usize,
    skipped_files: usize,
    parse_errors: usize,
    stats: IndexStats,
}

#[derive(Debug, Serialize)]
struct StatsJson {
    index: String,
    stats: IndexStats,
    sources: Vec<SourceSummaryJson>,
}

#[derive(Debug, Serialize)]
struct SourceSummaryJson {
    path: String,
    kind: String,
    file_size: u64,
}

#[derive(Debug, Serialize)]
struct AmbiguousJson {
    status: &'static str,
    query: String,
    total: usize,
    candidates: Vec<String>,
}

#[derive(Debug, Serialize)]
struct ShowJson {
    class_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    entry_path: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    methods: Vec<String>,
    code: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    stub_methods: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_index(
    paths: &[PathBuf],
    output: &Path,
    add: bool,
    recurse_nested: bool,
    target_release: Option<u16>,
    module_filter: Option<String>,
    jobs: Option<usize>,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let opts = BuildOptions {
        recurse_nested,
        target_release,
        module_filter,
        jobs: jobs.unwrap_or(0),
    };

    let mut effective_paths: Vec<PathBuf> = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    if add && output.exists() {
        let existing = Index::load_from_file(output)?;
        for src in &existing.sources {
            let p = PathBuf::from(existing.str(src.path));
            if !p.exists() {
                eprintln!(
                    "warning: skipping missing previously indexed source: {}",
                    p.display()
                );
                continue;
            }
            let key = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
            if seen_paths.insert(key) {
                effective_paths.push(p);
            }
        }
    }
    for p in paths {
        let key = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
        if seen_paths.insert(key) {
            effective_paths.push(p.clone());
        }
    }

    let mut builder = IndexBuilder::new();
    let mut standard_paths = Vec::new();
    let mut android_paths = Vec::new();

    for p in &effective_paths {
        if !p.is_dir() {
            if let Ok(kind) = detect_path(p) {
                if kind.is_android_dex_container() {
                    android_paths.push((p.clone(), kind));
                    continue;
                }
            }
        }
        standard_paths.push(p.clone());
    }

    if !standard_paths.is_empty() {
        builder.scan_paths(&standard_paths, &opts)?;
    }
    for (ap, kind) in android_paths {
        let size = fs::metadata(&ap).map(|m| m.len()).unwrap_or(0);
        let sid = builder.register_source(ap.clone(), SourceKind::from_input_kind(kind), size);
        let converted = convert_android_path(&ap, &LowerOptions { strict: false })?;
        for (entry, bytes) in converted.classes {
            builder.add_class_bytes(sid, entry, &bytes);
        }
    }

    let (index, report) = builder.finish()?;
    index.save_to_file(output)?;

    let elapsed = t0.elapsed().as_secs_f64();
    let index_bytes = fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    let stats = index.stats();

    if as_json {
        let payload = IndexBuildJson {
            output: output.display().to_string(),
            index_bytes,
            elapsed_secs: elapsed,
            sources_scanned: report.sources_scanned,
            classes_parsed: report.classes_parsed,
            duplicate_classes_skipped: report.duplicate_classes_skipped,
            skipped_files: report.skipped_files.len(),
            parse_errors: report.parse_errors.len(),
            stats,
        };
        outln!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    eprintln!(
        "indexed {} defined class(es) ({} total incl. external, {} instantiated) from {} source(s) in {:.2}s",
        stats.defined_classes,
        stats.total_classes,
        stats.instantiated_classes,
        report.sources_scanned,
        elapsed
    );
    eprintln!(
        "  methods={} (defined={})  fields={}  calls={}  field_refs={}  anns={}  type_refs={}",
        stats.total_methods,
        stats.defined_methods,
        stats.total_fields,
        stats.call_edges,
        stats.field_ref_edges,
        stats.annotation_usages,
        stats.type_ref_edges
    );
    eprintln!(
        "  wrote {} ({:.2} MB, duplicates_skipped={}, parse_errors={})",
        output.display(),
        index_bytes as f64 / (1024.0 * 1024.0),
        report.duplicate_classes_skipped,
        report.parse_errors.len()
    );
    for (p, reason) in report.skipped_files.iter().take(5) {
        eprintln!("  warning: skipped {p}: {reason}");
    }
    Ok(())
}

pub fn cmd_nav(
    index_path: Option<PathBuf>,
    as_json: bool,
    action: NavCmd,
) -> Result<(), Box<dyn std::error::Error>> {
    let idx_path = index_path
        .or_else(|| std::env::var_os("JPRISM_INDEX").map(PathBuf::from))
        .ok_or("missing index file: pass `-i <file.jidx>` or set `JPRISM_INDEX`")?;

    let index = Index::load_from_file(&idx_path)?;

    match action {
        NavCmd::Stats => cmd_nav_stats(&index, &idx_path, as_json),
        NavCmd::Find {
            pattern,
            kind,
            defined_only,
            limit,
        } => cmd_nav_find(&index, &pattern, kind.into(), defined_only, limit, as_json),
        NavCmd::Outline { class, synthetic } => {
            cmd_nav_outline(&index, &class, synthetic, as_json)
        }
        NavCmd::Callers {
            method,
            mode,
            depth,
            limit,
        } => cmd_nav_calls(&index, &method, mode.into(), depth, limit, true, as_json),
        NavCmd::Callees {
            method,
            mode,
            depth,
            limit,
        } => cmd_nav_calls(&index, &method, mode.into(), depth, limit, false, as_json),
        NavCmd::Path {
            from,
            to,
            mode,
            max_depth,
            max_paths,
        } => cmd_nav_path(&index, &from, &to, mode.into(), max_depth, max_paths, as_json),
        NavCmd::Hierarchy {
            class,
            up,
            down,
            depth,
            limit,
        } => cmd_nav_hierarchy(&index, &class, up, down, depth, limit, as_json),
        NavCmd::Refs { target, limit } => cmd_nav_refs(&index, &target, limit, as_json),
        NavCmd::Show { targets } => cmd_nav_show(&index, &idx_path, &targets, as_json),
    }
}

fn emit_ambiguous(
    query: &str,
    candidates: &[String],
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let show_n = candidates.len().min(20);
    if as_json {
        let payload = AmbiguousJson {
            status: "ambiguous",
            query: query.to_owned(),
            total: candidates.len(),
            candidates: candidates[..show_n].to_vec(),
        };
        outln!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }
    eprintln!(
        "ambiguous symbol '{}' ({} matches; pass a qualified name to disambiguate):",
        query,
        candidates.len()
    );
    for c in &candidates[..show_n] {
        eprintln!("  {c}");
    }
    if candidates.len() > show_n {
        eprintln!("  ... (+{} more)", candidates.len() - show_n);
    }
    Err(format!("ambiguous symbol '{query}'").into())
}

fn cmd_nav_stats(
    index: &Index,
    idx_path: &Path,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let stats = index.stats();
    if as_json {
        let sources = index
            .sources
            .iter()
            .map(|s| SourceSummaryJson {
                path: index.str(s.path).to_owned(),
                kind: s.kind.as_str().to_owned(),
                file_size: s.file_size,
            })
            .collect();
        let payload = StatsJson {
            index: idx_path.display().to_string(),
            stats,
            sources,
        };
        outln!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    outln!("index:         {}", idx_path.display());
    outln!("sources:       {}", stats.sources);
    outln!(
        "classes:       {} defined / {} total ({} instantiated)",
        stats.defined_classes, stats.total_classes, stats.instantiated_classes
    );
    outln!(
        "methods:       {} defined / {} total",
        stats.defined_methods, stats.total_methods
    );
    outln!(
        "fields:        {} defined / {} total",
        stats.defined_fields, stats.total_fields
    );
    outln!("call_edges:    {}", stats.call_edges);
    outln!("field_refs:    {}", stats.field_ref_edges);
    outln!("annotations:   {}", stats.annotation_usages);
    outln!("type_refs:     {}", stats.type_ref_edges);
    outln!(
        "string_pool:   {} strings ({:.2} MB)",
        stats.strings,
        stats.string_bytes as f64 / (1024.0 * 1024.0)
    );
    if !index.sources.is_empty() {
        outln!("\nsources ({}):", index.sources.len());
        for s in index.sources.iter().take(30) {
            outln!("  [{}] {}", s.kind.as_str(), index.str(s.path));
        }
        if index.sources.len() > 30 {
            outln!("  ... (+{} more)", index.sources.len() - 30);
        }
    }
    Ok(())
}

fn cmd_nav_find(
    index: &Index,
    pattern: &str,
    kind: FindKind,
    defined_only: bool,
    limit: usize,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let res = query_find(index, pattern, kind, defined_only, limit);
    if as_json {
        outln!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    if res.hits.is_empty() {
        outln!("no matches for '{}'", res.query);
        return Ok(());
    }
    outln!(
        "matches for '{}' ({} shown / {} total):",
        res.query,
        res.hits.len(),
        res.total_matches
    );
    for h in &res.hits {
        let detail = h
            .detail
            .as_deref()
            .map(|d| format!("  {d}"))
            .unwrap_or_default();
        let src = h
            .source
            .as_deref()
            .map(|s| format!("  [{s}]"))
            .unwrap_or_default();
        outln!("  [{:<10}] {}{}{}", h.kind, h.symbol, detail, src);
    }
    if res.truncated {
        outln!(
            "  ... (+{} more; narrow pattern or pass --limit N)",
            res.total_matches - res.hits.len()
        );
    }
    Ok(())
}

fn cmd_nav_outline(
    index: &Index,
    class_query: &str,
    include_synthetic: bool,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let cid = match resolve_class(index, class_query) {
        ResolveClassResult::Unique(c) => c,
        ResolveClassResult::Ambiguous(list) => {
            let cands: Vec<String> = list
                .into_iter()
                .map(|c| format_java_class(index.class_name(c)))
                .collect();
            return emit_ambiguous(class_query, &cands, as_json);
        }
        ResolveClassResult::NotFound => {
            return Err(format!("class not found: '{class_query}'").into());
        }
    };

    let out = query_outline(index, cid, include_synthetic);
    if as_json {
        outln!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    // Compact Aider-style class skeleton
    let mut header_tags = Vec::new();
    if let Some(ref s) = out.source {
        header_tags.push(s.as_str());
    }
    if out.instantiated {
        header_tags.push("new");
    }
    if !out.defined {
        header_tags.push("external");
    }
    if !header_tags.is_empty() {
        outln!("// {} ({})", out.class_name, header_tags.join(", "));
    }
    for ann in &out.annotations {
        match &ann.value {
            Some(v) => outln!("{}({v})", ann.name),
            None => outln!("{}", ann.name),
        }
    }
    let mut decl = String::new();
    if !out.flags.is_empty() {
        decl.push_str(&out.flags);
        decl.push(' ');
    }
    if !out.flags.contains("interface")
        && !out.flags.contains("enum")
        && !out.flags.contains("@interface")
    {
        decl.push_str("class ");
    }
    decl.push_str(&out.class_name);
    if let Some(ref sup) = out.super_class {
        decl.push_str(" extends ");
        decl.push_str(sup);
    }
    if !out.interfaces.is_empty() {
        let kw = if out.flags.contains("interface") {
            " extends "
        } else {
            " implements "
        };
        decl.push_str(kw);
        decl.push_str(&out.interfaces.join(", "));
    }
    outln!("{decl} {{");

    for f in &out.fields {
        for ann in &f.annotations {
            match &ann.value {
                Some(v) => outln!("  {}({v})", ann.name),
                None => outln!("  {}", ann.name),
            }
        }
        if f.flags.is_empty() {
            outln!("  {} {};", f.field_type, f.name);
        } else {
            outln!("  {} {} {};", f.flags, f.field_type, f.name);
        }
    }
    if !out.fields.is_empty() && !out.methods.is_empty() {
        outln!();
    }
    let simple_cls = out
        .class_name
        .rsplit('.')
        .next()
        .unwrap_or(&out.class_name);
    for m in &out.methods {
        for ann in &m.annotations {
            match &ann.value {
                Some(v) => outln!("  {}({v})", ann.name),
                None => outln!("  {}", ann.name),
            }
        }
        let size = if m.code_bytes > 0 {
            format!("  // {}B", m.code_bytes)
        } else {
            String::new()
        };
        if m.name == "<clinit>" {
            outln!("  static {{ ... }}{size}");
        } else if m.name == "<init>" {
            if m.flags.is_empty() {
                outln!("  {simple_cls}{};{size}", m.params);
            } else {
                outln!("  {} {simple_cls}{};{size}", m.flags, m.params);
            }
        } else if m.flags.is_empty() {
            outln!("  {} {}{};{}", m.return_type, m.name, m.params, size);
        } else {
            outln!(
                "  {} {} {}{};{}",
                m.flags, m.return_type, m.name, m.params, size
            );
        }
    }
    outln!("}}");
    Ok(())
}

fn cmd_nav_calls(
    index: &Index,
    method_query: &str,
    mode: DispatchMode,
    depth: usize,
    limit: usize,
    is_callers: bool,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let methods = match resolve_method(index, method_query) {
        ResolveMethodResult::Matched(ms) => ms,
        ResolveMethodResult::Ambiguous(list) => {
            let cands: Vec<String> = list
                .into_iter()
                .map(|m| format_method_display(index, m))
                .collect();
            return emit_ambiguous(method_query, &cands, as_json);
        }
        ResolveMethodResult::NotFound => {
            return Err(format!("method not found: '{method_query}'").into());
        }
    };

    let res = if is_callers {
        query_callers(index, &methods, mode, depth, limit)
    } else {
        query_callees(index, &methods, mode, depth, limit)
    };

    if as_json {
        outln!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    let label = if is_callers { "callers" } else { "callees" };
    let mode_str = match mode {
        DispatchMode::Rta => "rta",
        DispatchMode::Cha => "cha",
        DispatchMode::Strict => "strict",
    };
    if res.targets.len() == 1 {
        outln!(
            "{label} of {} (mode={mode_str}, depth={}, {} shown / {} total):",
            res.targets[0],
            res.depth,
            res.hits.len(),
            res.total_found
        );
    } else {
        outln!(
            "{label} of {} target method(s) matching '{}' (mode={mode_str}, depth={}, {} shown / {} total):",
            res.targets.len(),
            method_query,
            res.depth,
            res.hits.len(),
            res.total_found
        );
    }

    if res.hits.is_empty() {
        outln!("  (none)");
    } else {
        for h in &res.hits {
            let poly = if h.polymorphic { "+poly" } else { "" };
            let dtag = if res.depth > 1 {
                format!("d{} ", h.depth)
            } else {
                String::new()
            };
            let src = h
                .source
                .as_deref()
                .map(|s| format!("  [{s}]"))
                .unwrap_or_default();
            let via = h
                .via
                .as_deref()
                .map(|v| format!("  via {v}"))
                .unwrap_or_default();
            outln!(
                "  {dtag}[{}{poly}] {}{}{}",
                h.kind.as_str(),
                h.method,
                via,
                src
            );
        }
    }
    if res.truncated {
        outln!(
            "  ... (+{} more; narrow or pass --limit N)",
            res.total_found - res.hits.len()
        );
    }
    if res.filtered_uninstantiated > 0 {
        outln!(
            "  note: rta filtered {} uninstantiated subtype(s); use --mode cha to include all",
            res.filtered_uninstantiated
        );
    }
    Ok(())
}

fn resolve_path_endpoint(
    index: &Index,
    query: &str,
    as_json: bool,
) -> Result<Option<Vec<MethodId>>, Box<dyn std::error::Error>> {
    match resolve_method(index, query) {
        ResolveMethodResult::Matched(ms) => Ok(Some(ms)),
        ResolveMethodResult::Ambiguous(list) => {
            let cands: Vec<String> = list
                .into_iter()
                .map(|m| format_method_display(index, m))
                .collect();
            emit_ambiguous(query, &cands, as_json)?;
            Ok(None)
        }
        ResolveMethodResult::NotFound => {
            // Convenience fallback: allow class name endpoint (expands to all methods of that class!)
            match resolve_class(index, query) {
                ResolveClassResult::Unique(cid) => {
                    let ms = index.class_methods.slice(cid.0).to_vec();
                    if ms.is_empty() {
                        Err(format!("class '{query}' has no indexed methods").into())
                    } else {
                        Ok(Some(ms))
                    }
                }
                ResolveClassResult::Ambiguous(list) => {
                    let cands: Vec<String> = list
                        .into_iter()
                        .map(|c| format_java_class(index.class_name(c)))
                        .collect();
                    emit_ambiguous(query, &cands, as_json)?;
                    Ok(None)
                }
                ResolveClassResult::NotFound => {
                    Err(format!("method or class not found: '{query}'").into())
                }
            }
        }
    }
}

fn cmd_nav_path(
    index: &Index,
    from: &str,
    to: &str,
    mode: DispatchMode,
    max_depth: usize,
    max_paths: usize,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(sources) = resolve_path_endpoint(index, from, as_json)? else {
        return Ok(());
    };
    let Some(sinks) = resolve_path_endpoint(index, to, as_json)? else {
        return Ok(());
    };

    let res = query_paths(index, &sources, &sinks, mode, max_depth, max_paths);
    if as_json {
        outln!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    let mode_str = match mode {
        DispatchMode::Rta => "rta",
        DispatchMode::Cha => "cha",
        DispatchMode::Strict => "strict",
    };

    if res.paths.is_empty() {
        outln!(
            "no call path found from '{}' to '{}' (mode={mode_str}, max_depth={}, explored {} nodes)",
            from, to, res.max_depth, res.nodes_explored
        );
        if mode == DispatchMode::Rta {
            outln!("  tip: retry with --mode cha (includes DI/reflection-instantiated classes) or larger --max-depth");
        }
        return Ok(());
    }

    outln!(
        "found {} call path(s) (mode={mode_str}, explored {} nodes):",
        res.paths.len(),
        res.nodes_explored
    );
    for (idx, p) in res.paths.iter().enumerate() {
        outln!("\npath #{} ({} hop(s)):", idx + 1, p.hops);
        for (si, step) in p.steps.iter().enumerate() {
            let src = step
                .source
                .as_deref()
                .map(|s| format!("  [{s}]"))
                .unwrap_or_default();
            if si == 0 {
                outln!("  {si}. {}{}", step.method, src);
            } else {
                let kind = step
                    .edge_kind
                    .map(|k| k.as_str())
                    .unwrap_or("call");
                let poly = if step.polymorphic { "+poly" } else { "" };
                outln!("  {si}. --[{kind}{poly}]--> {}{}", step.method, src);
            }
        }
    }
    if res.filtered_uninstantiated > 0 {
        outln!(
            "\nnote: rta filtered {} uninstantiated subtype edge(s); use --mode cha for full CHA",
            res.filtered_uninstantiated
        );
    }
    Ok(())
}

fn cmd_nav_hierarchy(
    index: &Index,
    class_query: &str,
    up_only: bool,
    down_only: bool,
    depth: usize,
    limit: usize,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let cid = match resolve_class(index, class_query) {
        ResolveClassResult::Unique(c) => c,
        ResolveClassResult::Ambiguous(list) => {
            let cands: Vec<String> = list
                .into_iter()
                .map(|c| format_java_class(index.class_name(c)))
                .collect();
            return emit_ambiguous(class_query, &cands, as_json);
        }
        ResolveClassResult::NotFound => {
            return Err(format!("class not found: '{class_query}'").into());
        }
    };

    let include_up = !down_only;
    let include_down = !up_only;
    let res = query_hierarchy(index, cid, include_up, include_down, depth, limit);
    if as_json {
        outln!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    let mut tags = Vec::new();
    if res.is_interface {
        tags.push("interface");
    } else if res.is_abstract {
        tags.push("abstract");
    }
    if res.instantiated {
        tags.push("new");
    }
    if !res.defined {
        tags.push("external");
    }
    let tag_str = if tags.is_empty() {
        String::new()
    } else {
        format!(" [{}]", tags.join(","))
    };
    let src_str = res
        .source
        .as_deref()
        .map(|s| format!("  ({s})"))
        .unwrap_or_default();
    outln!("{}{}{}", res.target, tag_str, src_str);

    if include_up {
        outln!("\nsupertypes ({}):", res.supertypes.len());
        if res.supertypes.is_empty() {
            outln!("  (none)");
        } else {
            for n in &res.supertypes {
                let indent = "  ".repeat(n.depth);
                outln!("{indent}^ [{}] {}", n.relation, n.class_name);
            }
        }
    }

    if include_down {
        outln!(
            "\nsubtypes / implementors ({} shown / {} total):",
            res.subtypes.len(),
            res.total_subtypes
        );
        if res.subtypes.is_empty() {
            outln!("  (none)");
        } else {
            for n in &res.subtypes {
                let indent = "  ".repeat(n.depth);
                let mut ntags = Vec::new();
                if n.instantiated {
                    ntags.push("new");
                }
                if n.is_interface {
                    ntags.push("interface");
                } else if n.is_abstract {
                    ntags.push("abstract");
                }
                let ntag_str = if ntags.is_empty() {
                    String::new()
                } else {
                    format!(" [{}]", ntags.join(","))
                };
                let nsrc = n
                    .source
                    .as_deref()
                    .map(|s| format!("  ({s})"))
                    .unwrap_or_default();
                outln!(
                    "{indent}v [{}] {}{}{}",
                    n.relation, n.class_name, ntag_str, nsrc
                );
            }
        }
        if res.subtypes_truncated {
            outln!(
                "  ... (+{} more; pass --limit N)",
                res.total_subtypes - res.subtypes.len()
            );
        }
    }
    Ok(())
}

fn cmd_nav_refs(
    index: &Index,
    target: &str,
    limit: usize,
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let trimmed = target.trim();

    let res = if trimmed.starts_with('@') {
        match resolve_class(index, trimmed) {
            ResolveClassResult::Unique(cid) => query_annotation_refs(index, cid, limit),
            ResolveClassResult::Ambiguous(list) => {
                let cands: Vec<String> = list
                    .into_iter()
                    .map(|c| format!("@{}", format_java_class(index.class_name(c))))
                    .collect();
                return emit_ambiguous(trimmed, &cands, as_json);
            }
            ResolveClassResult::NotFound => {
                return Err(format!("annotation not found: '{trimmed}'").into());
            }
        }
    } else if trimmed.contains('#') {
        match resolve_field(index, trimmed) {
            ResolveFieldResult::Unique(fid) => query_field_refs(index, fid, limit),
            ResolveFieldResult::Ambiguous(list) => {
                let cands: Vec<String> = list
                    .into_iter()
                    .map(|f| format_field_display(index, f))
                    .collect();
                return emit_ambiguous(trimmed, &cands, as_json);
            }
            ResolveFieldResult::NotFound => {
                let owner_hint = trimmed
                    .rsplit_once('#')
                    .map(|(o, _)| format!(" (tip: inspect fields with `jprism nav outline {o}`)"))
                    .unwrap_or_default();
                return Err(format!("field not found: '{trimmed}'{owner_hint}").into());
            }
        }
    } else {
        // Try class first; if not found as class, try field (`com.foo.Bar.field`)!
        match resolve_class(index, trimmed) {
            ResolveClassResult::Unique(cid) => query_class_refs(index, cid, limit),
            ResolveClassResult::Ambiguous(list) => {
                let cands: Vec<String> = list
                    .into_iter()
                    .map(|c| format_java_class(index.class_name(c)))
                    .collect();
                return emit_ambiguous(trimmed, &cands, as_json);
            }
            ResolveClassResult::NotFound => match resolve_field(index, trimmed) {
                ResolveFieldResult::Unique(fid) => query_field_refs(index, fid, limit),
                ResolveFieldResult::Ambiguous(list) => {
                    let cands: Vec<String> = list
                        .into_iter()
                        .map(|f| format_field_display(index, f))
                        .collect();
                    return emit_ambiguous(trimmed, &cands, as_json);
                }
                ResolveFieldResult::NotFound => {
                    let fuzzy = query_find(index, trimmed, FindKind::All, false, 5);
                    if fuzzy.hits.is_empty() {
                        return Err(format!(
                            "class or field not found: '{trimmed}' (tip: try `jprism nav find \"*{trimmed}*\"` for fuzzy symbol search)"
                        )
                        .into());
                    }
                    let suggestions: Vec<String> = fuzzy
                        .hits
                        .iter()
                        .map(|h| format!("  [{}] {}", h.kind, h.symbol))
                        .collect();
                    return Err(format!(
                        "class or field not found: '{trimmed}'\nclosest symbols (tip: try `jprism nav find \"*{trimmed}*\"`):\n{}",
                        suggestions.join("\n")
                    )
                    .into());
                }
            },
        }
    };

    if as_json {
        outln!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    outln!(
        "references to {} [{}] ({} shown / {} total):",
        res.target,
        res.target_kind,
        res.hits.len(),
        res.total_refs
    );
    if res.hits.is_empty() {
        outln!("  (none)");
    } else {
        for h in &res.hits {
            let detail = h
                .detail
                .as_deref()
                .map(|d| format!("  ({d})"))
                .unwrap_or_default();
            let src = h
                .source
                .as_deref()
                .map(|s| format!("  [{s}]"))
                .unwrap_or_default();
            outln!("  [{:<10}] {}{}{}", h.kind, h.site, detail, src);
        }
    }
    if res.truncated {
        outln!(
            "  ... (+{} more; pass --limit N)",
            res.total_refs - res.hits.len()
        );
    }
    Ok(())
}

struct RenderedShow {
    payload: ShowJson,
    selected_count: usize,
    distinct_method_names: usize,
}

fn decompile_one_show_target(
    index: &Index,
    idx_path: &Path,
    target: &str,
    as_json: bool,
) -> Result<Option<RenderedShow>, Box<dyn std::error::Error>> {
    let trimmed = target.trim();

    // Determine whether target is a class or a method (`Class#method`, `Class#*glob*`, or `Class.method(params)`).
    let (cid, selected_methods): (ClassId, Vec<MethodId>) =
        if trimmed.contains('#') || trimmed.contains('(') {
            match resolve_method(index, trimmed) {
                ResolveMethodResult::Matched(ms) => (index.method(ms[0]).owner, ms),
                ResolveMethodResult::Ambiguous(list) => {
                    let cands: Vec<String> = list
                        .into_iter()
                        .map(|m| format_method_display(index, m))
                        .collect();
                    emit_ambiguous(trimmed, &cands, as_json)?;
                    return Ok(None);
                }
                ResolveMethodResult::NotFound => {
                    return Err(format!("method not found: '{trimmed}'").into());
                }
            }
        } else {
            match resolve_class(index, trimmed) {
                ResolveClassResult::Unique(c) => (c, Vec::new()),
                ResolveClassResult::Ambiguous(list) => {
                    let cands: Vec<String> = list
                        .into_iter()
                        .map(|c| format_java_class(index.class_name(c)))
                        .collect();
                    emit_ambiguous(trimmed, &cands, as_json)?;
                    return Ok(None);
                }
                ResolveClassResult::NotFound => match resolve_method(index, trimmed) {
                    ResolveMethodResult::Matched(ms) => (index.method(ms[0]).owner, ms),
                    ResolveMethodResult::Ambiguous(list) => {
                        let cands: Vec<String> = list
                            .into_iter()
                            .map(|m| format_method_display(index, m))
                            .collect();
                        emit_ambiguous(trimmed, &cands, as_json)?;
                        return Ok(None);
                    }
                    ResolveMethodResult::NotFound => {
                        return Err(format!("class or method not found: '{trimmed}'").into());
                    }
                },
            }
        };

    let rec = index.class(cid);
    if !rec.is_defined() || !rec.source_id.is_valid() || !rec.entry_path.is_valid() {
        return Err(format!(
            "class '{}' is external (not defined in indexed archives; add its JAR/dir via `jprism index --add <jar-or-dir> -o {}`)",
            format_java_class(index.class_name(cid)),
            idx_path.display()
        )
        .into());
    }
    let (main_bytes, inner_bytes) = if matches!(
        index.source(rec.source_id).kind,
        SourceKind::Apk | SourceKind::Aab | SourceKind::Apks | SourceKind::Dex
    ) {
        let src_path = Path::new(index.str(index.source(rec.source_id).path));
        let main_entry = index.str(rec.entry_path);
        let main_name = index.class_name(cid);
        let inner_prefix = format!("{main_name}$");
        let converted = convert_android_path(src_path, &LowerOptions { strict: false })?;
        let mut main_b = None;
        let mut inners_b = Vec::new();
        for (ep, data) in converted.classes {
            if ep == main_entry {
                main_b = Some(data);
            } else if ep.starts_with(&inner_prefix) && ep.ends_with(".class") {
                inners_b.push(data);
            }
        }
        let mb = main_b.ok_or_else(|| {
            format!(
                "entry '{main_entry}' not found in Android source {}",
                src_path.display()
            )
        })?;
        (mb, inners_b)
    } else {
        extract_class_bundle_bytes(index, cid)?
    };
    let main_cf = ClassFile::parse(&main_bytes)?;
    let mut inner_cfs = Vec::with_capacity(inner_bytes.len());
    for b in &inner_bytes {
        if let Ok(icf) = ClassFile::parse(b) {
            inner_cfs.push(icf);
        }
    }
    let inner_refs: Vec<&ClassFile<'_>> = inner_cfs.iter().collect();
    let opts = DecompileOptions::default();

    let src_name = if rec.source_id.is_valid() {
        let p = index.str(index.source(rec.source_id).path);
        Some(p.rsplit(['/', '\\']).next().unwrap_or(p).to_owned())
    } else {
        None
    };
    let entry_path = index.strings.get_opt(rec.entry_path).map(str::to_owned);
    let class_display = format_java_class(index.class_name(cid));

    if selected_methods.is_empty() {
        let code = decompile_class_with_inners(&main_cf, &inner_refs, &opts)?;
        Ok(Some(RenderedShow {
            payload: ShowJson {
                class_name: class_display,
                source: src_name,
                entry_path,
                methods: Vec::new(),
                code,
                stub_methods: Vec::new(),
            },
            selected_count: 0,
            distinct_method_names: 0,
        }))
    } else {
        let pairs: Vec<(String, String)> = selected_methods
            .iter()
            .map(|&mid| {
                (
                    index.method_name(mid).to_owned(),
                    index.method_desc(mid).to_owned(),
                )
            })
            .collect();
        let distinct_method_names: HashSet<&str> = selected_methods
            .iter()
            .map(|&mid| index.method_name(mid))
            .collect();
        let res = decompile_methods_with_inners(&main_cf, &inner_refs, &pairs, &opts)?;
        let method_names: Vec<String> = selected_methods
            .iter()
            .map(|&mid| format_method_display(index, mid))
            .collect();
        Ok(Some(RenderedShow {
            payload: ShowJson {
                class_name: class_display,
                source: src_name,
                entry_path,
                methods: method_names,
                code: res.source,
                stub_methods: res.stub_methods,
            },
            selected_count: selected_methods.len(),
            distinct_method_names: distinct_method_names.len(),
        }))
    }
}

fn cmd_nav_show(
    index: &Index,
    idx_path: &Path,
    targets: &[String],
    as_json: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if targets.len() == 1 {
        let Some(rendered) = decompile_one_show_target(index, idx_path, &targets[0], as_json)?
        else {
            return Ok(());
        };
        if as_json {
            outln!("{}", serde_json::to_string_pretty(&rendered.payload)?);
            return Ok(());
        }
        print_rendered_show(&rendered)?;
        return Ok(());
    }

    let mut payloads = Vec::with_capacity(targets.len());
    for (idx, target) in targets.iter().enumerate() {
        let Some(rendered) = decompile_one_show_target(index, idx_path, target, as_json)? else {
            return Ok(());
        };
        if as_json {
            payloads.push(rendered.payload);
        } else {
            if idx > 0 {
                outln!();
            }
            print_rendered_show(&rendered)?;
        }
    }
    if as_json {
        outln!("{}", serde_json::to_string_pretty(&payloads)?);
    }
    Ok(())
}

fn print_rendered_show(rendered: &RenderedShow) -> Result<(), Box<dyn std::error::Error>> {
    let from_str = rendered
        .payload
        .source
        .as_deref()
        .map(|s| format!(" (from {s})"))
        .unwrap_or_default();
    let count_str = if rendered.selected_count > 1 {
        if rendered.distinct_method_names <= 1 {
            format!(" ({} overloads)", rendered.selected_count)
        } else {
            format!(" ({} methods)", rendered.selected_count)
        }
    } else {
        String::new()
    };
    if !from_str.is_empty() || !rendered.payload.methods.is_empty() {
        outln!("// {}{from_str}{count_str}", rendered.payload.class_name);
    }
    out!("{}", rendered.payload.code);
    Ok(())
}
