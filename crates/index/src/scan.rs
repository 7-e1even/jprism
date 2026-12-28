//! Parallel pure-bytecode fact scanner and deterministic `IndexBuilder`.
//!
//! Uses `std::thread::scope` + `AtomicUsize` (zero `Arc`/`Mutex`, zero SSA/decompiler dependency).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use jprism_classfile::attribute::{Annotation, Attribute, BootstrapMethod, ElementValue};
use jprism_classfile::bytecode::{InstructionIter, Operand};
use jprism_classfile::cp::CpEntry;
use jprism_classfile::ClassFile;
use jprism_container::{
    detect_path, walk_path, EntryKind, InputKind, JImageReader, WalkOptions,
};
use zip::ZipArchive;

use crate::error::{IndexError, Result};
use crate::model::{
    build_csr, class_meta, field_access, field_meta, method_meta, type_ref_flags, AnnItem,
    AnnUsage, CallKind, ClassId, ClassRecord, Csr, FieldId, FieldRecord, Index, MethodId,
    MethodRecord, PackedAnnTarget, PackedCallEdge, PackedFieldRef, SourceEntry, SourceId,
    SourceKind, StrId, StringInterner, TypeRef,
};

/// Options controlling bytecode index construction.
#[derive(Debug, Clone)]
pub struct BuildOptions {
    /// Recurse into nested JAR/WAR/EAR archives inside archives and directories.
    pub recurse_nested: bool,
    /// Optional JEP 238 Multi-Release JAR target release (e.g. `17`, `21`).
    pub target_release: Option<u16>,
    /// Optional JImage module filter (e.g. `Some("java.base")`).
    pub module_filter: Option<String>,
    /// Number of parallel worker threads (`0` = auto-detect CPU count).
    pub jobs: usize,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            recurse_nested: true,
            target_release: None,
            module_filter: None,
            jobs: 0,
        }
    }
}

/// Summary report returned alongside a newly built `Index`.
#[derive(Debug, Clone, Default)]
pub struct BuildReport {
    pub sources_scanned: usize,
    pub classes_parsed: usize,
    pub duplicate_classes_skipped: usize,
    pub skipped_files: Vec<(String, String)>,
    pub parse_errors: Vec<(String, String)>,
}

/// Extracted raw bytecode facts for a single parsed `.class` file (no raw bytes retained).
#[derive(Debug, Clone)]
struct ExtractedClass {
    source_id: u32,
    entry_path: String,
    name: String,
    super_name: Option<String>,
    interfaces: Vec<String>,
    access_flags: u16,
    major_version: u16,
    source_file: Option<String>,
    has_runtime_ann: bool,
    annotations: Vec<(String, Option<String>)>,
    fields: Vec<ExtractedField>,
    methods: Vec<ExtractedMethod>,
    instantiated_classes: Vec<String>,
    ldc_classes: Vec<String>,
}

#[derive(Debug, Clone)]
struct ExtractedField {
    name: String,
    desc: String,
    access_flags: u16,
    annotations: Vec<(String, Option<String>)>,
}

#[derive(Debug, Clone)]
struct ExtractedMethod {
    name: String,
    desc: String,
    access_flags: u16,
    has_code: bool,
    code_bytes: u32,
    annotations: Vec<(String, Option<String>)>,
    calls: Vec<(String, String, String, CallKind)>,
    field_refs: Vec<(String, String, String, u8)>,
    type_refs: Vec<(String, u8)>,
}

/// Discovered concrete archive or loose `.class` source.
#[derive(Debug, Clone)]
struct DiscoveredSource {
    path: PathBuf,
    kind: SourceKind,
    file_size: u64,
}

/// Builder that accumulates bytecode facts from archives, directories, or raw `.class` bytes
/// and deterministically compiles them into a compact CSR `Index`.
pub struct IndexBuilder {
    sources: Vec<DiscoveredSource>,
    extracted: Vec<ExtractedClass>,
    skipped_files: Vec<(String, String)>,
    parse_errors: Vec<(String, String)>,
}

impl Default for IndexBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl IndexBuilder {
    pub fn new() -> Self {
        Self {
            sources: Vec::new(),
            extracted: Vec::new(),
            skipped_files: Vec::new(),
            parse_errors: Vec::new(),
        }
    }

    /// Register a source (e.g., an archive or converted DEX container) and return its `SourceId`.
    pub fn register_source(&mut self, path: PathBuf, kind: SourceKind, file_size: u64) -> SourceId {
        let abs = fs::canonicalize(&path).unwrap_or(path);
        let id = SourceId(self.sources.len() as u32);
        self.sources.push(DiscoveredSource {
            path: abs,
            kind,
            file_size,
        });
        id
    }

    /// Parse and extract structural facts from raw `.class` bytes into this builder.
    pub fn add_class_bytes(
        &mut self,
        source_id: SourceId,
        entry_path: String,
        bytes: &[u8],
    ) {
        match ClassFile::parse(bytes) {
            Ok(cf) => match extract_class_facts(&cf, source_id.0, entry_path.clone()) {
                Ok(ec) => self.extracted.push(ec),
                Err(e) => self.parse_errors.push((entry_path, e.to_string())),
            },
            Err(e) => self.parse_errors.push((entry_path, e.to_string())),
        }
    }

    /// Discover and scan one or more input paths (`.class`, `.jar`, `.war`, `.ear`, `.aar`,
    /// `.jmod`, `.jimage`, or directories containing them) in parallel.
    pub fn scan_paths(&mut self, paths: &[PathBuf], opts: &BuildOptions) -> Result<()> {
        let start_source_idx = self.sources.len();
        let mut loose_dirs: Vec<(u32, Vec<(String, PathBuf)>)> = Vec::new();
        let mut archive_sources: Vec<(u32, DiscoveredSource)> = Vec::new();
        let mut seen_archives: HashSet<PathBuf> = self
            .sources
            .iter()
            .filter(|s| s.kind != SourceKind::Directory)
            .map(|s| s.path.clone())
            .collect();

        for p in paths {
            if p.is_dir() {
                let abs_root = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                let mut dir_archives = Vec::new();
                let mut dir_classes = Vec::new();
                discover_dir_recursive(
                    &abs_root,
                    &abs_root,
                    &mut dir_archives,
                    &mut dir_classes,
                    &mut self.skipped_files,
                )?;
                for arch in dir_archives {
                    if !seen_archives.insert(arch.path.clone()) {
                        continue;
                    }
                    let sid = self.sources.len() as u32;
                    self.sources.push(arch.clone());
                    archive_sources.push((sid, arch));
                }
                if !dir_classes.is_empty() {
                    let sid = self.sources.len() as u32;
                    self.sources.push(DiscoveredSource {
                        path: abs_root,
                        kind: SourceKind::Directory,
                        file_size: 0,
                    });
                    loose_dirs.push((sid, dir_classes));
                }
            } else {
                let kind = detect_path(p)?;
                let abs = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
                let file_size = fs::metadata(&abs).map(|m| m.len()).unwrap_or(0);
                if kind == InputKind::Class {
                    if !seen_archives.insert(abs.clone()) {
                        continue;
                    }
                    let sid = self.sources.len() as u32;
                    let file_name = abs
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("input.class")
                        .to_string();
                    self.sources.push(DiscoveredSource {
                        path: abs.clone(),
                        kind: SourceKind::Class,
                        file_size,
                    });
                    loose_dirs.push((sid, vec![(file_name, abs)]));
                } else if is_indexable_archive(kind) {
                    if !seen_archives.insert(abs.clone()) {
                        continue;
                    }
                    if !file_has_valid_magic(&abs, kind) {
                        self.skipped_files.push((
                            abs.display().to_string(),
                            format!("invalid/corrupt {} header", kind.as_str()),
                        ));
                        continue;
                    }
                    let sid = self.sources.len() as u32;
                    let src = DiscoveredSource {
                        path: abs,
                        kind: SourceKind::from_input_kind(kind),
                        file_size,
                    };
                    self.sources.push(src.clone());
                    archive_sources.push((sid, src));
                } else {
                    self.skipped_files.push((
                        abs.display().to_string(),
                        format!("unsupported format ({})", kind.as_str()),
                    ));
                }
            }
        }

        let workers = effective_jobs(opts.jobs);

        // Scan loose `.class` files in parallel.
        let mut flat_loose: Vec<(u32, String, PathBuf)> = Vec::new();
        for (sid, list) in loose_dirs {
            for (rel, path) in list {
                flat_loose.push((sid, rel, path));
            }
        }
        if !flat_loose.is_empty() {
            let (classes, errs) = scan_loose_classes_parallel(&flat_loose, workers);
            self.extracted.extend(classes);
            self.parse_errors.extend(errs);
        }

        // Scan archives in parallel:
        // - Multiple archives: each worker streams whole archives directly (minimal RAM).
        // - Single archive (e.g. fat JAR / JImage): batch raw `.class` bytes and parse in parallel!
        if archive_sources.len() > 1 && workers > 1 {
            let next_idx = AtomicUsize::new(0);
            let total = archive_sources.len();
            let worker_count = workers.min(total);
            let sources_ref = &archive_sources;

            let results: Vec<(Vec<ExtractedClass>, Vec<(String, String)>)> =
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(worker_count);
                    for _ in 0..worker_count {
                        let h = s.spawn(|| {
                            let mut local_classes = Vec::new();
                            let mut local_errs = Vec::new();
                            loop {
                                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                                if i >= total {
                                    break;
                                }
                                let (sid, ref src) = sources_ref[i];
                                scan_single_archive_streaming(
                                    sid,
                                    src,
                                    opts,
                                    &mut local_classes,
                                    &mut local_errs,
                                );
                            }
                            (local_classes, local_errs)
                        });
                        handles.push(h);
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("index scanner worker panicked"))
                        .collect()
                });

            for (classes, errs) in results {
                self.extracted.extend(classes);
                self.parse_errors.extend(errs);
            }
        } else {
            for (sid, src) in &archive_sources {
                scan_single_archive_batched_parallel(
                    *sid,
                    src,
                    opts,
                    workers,
                    &mut self.extracted,
                    &mut self.parse_errors,
                );
            }
        }

        let _ = start_source_idx;
        Ok(())
    }

    /// Deterministically intern, sort, and compact all accumulated facts into an `Index`.
    pub fn finish(mut self) -> Result<(Index, BuildReport)> {
        let mut report = BuildReport {
            sources_scanned: self.sources.len(),
            classes_parsed: 0,
            duplicate_classes_skipped: 0,
            skipped_files: self.skipped_files,
            parse_errors: self.parse_errors,
        };

        // 1. Deterministic ordering before deduplication (first archive/entry wins).
        self.extracted.sort_by(|a, b| {
            a.source_id
                .cmp(&b.source_id)
                .then_with(|| a.entry_path.cmp(&b.entry_path))
                .then_with(|| a.name.cmp(&b.name))
        });

        let mut unique_extracted: Vec<ExtractedClass> = Vec::with_capacity(self.extracted.len());
        let mut defined_seen: HashSet<String> = HashSet::with_capacity(self.extracted.len());
        for ec in self.extracted {
            if defined_seen.insert(ec.name.clone()) {
                unique_extracted.push(ec);
            } else {
                report.duplicate_classes_skipped += 1;
            }
        }
        report.classes_parsed = unique_extracted.len();

        // 2. Collect ALL class names (defined + referenced) so external classes get stable `ClassId`s.
        let mut all_class_names: HashSet<&str> = HashSet::with_capacity(unique_extracted.len() * 2);
        for ec in &unique_extracted {
            all_class_names.insert(ec.name.as_str());
            if let Some(ref sup) = ec.super_name {
                all_class_names.insert(sup.as_str());
            }
            for iface in &ec.interfaces {
                all_class_names.insert(iface.as_str());
            }
            for (ann, _) in &ec.annotations {
                all_class_names.insert(ann.as_str());
            }
            for cls in &ec.instantiated_classes {
                all_class_names.insert(cls.as_str());
            }
            for cls in &ec.ldc_classes {
                all_class_names.insert(cls.as_str());
            }
            for f in &ec.fields {
                for (ann, _) in &f.annotations {
                    all_class_names.insert(ann.as_str());
                }
            }
            for m in &ec.methods {
                for (ann, _) in &m.annotations {
                    all_class_names.insert(ann.as_str());
                }
                for (owner, _, _, _) in &m.calls {
                    all_class_names.insert(owner.as_str());
                }
                for (owner, _, _, _) in &m.field_refs {
                    all_class_names.insert(owner.as_str());
                }
                for (tcls, _) in &m.type_refs {
                    all_class_names.insert(tcls.as_str());
                }
            }
        }

        let mut sorted_class_names: Vec<String> =
            all_class_names.into_iter().map(|s| s.to_owned()).collect();
        sorted_class_names.sort_unstable();

        if sorted_class_names.len() > PackedAnnTarget::MAX_TARGET_ID as usize {
            return Err(IndexError::LimitExceeded(format!(
                "class count {} exceeds packed limit",
                sorted_class_names.len()
            )));
        }

        let mut interner = StringInterner::new();

        // Intern sources.
        let mut sources = Vec::with_capacity(self.sources.len());
        for s in &self.sources {
            let path_id = interner.intern(&s.path.to_string_lossy());
            sources.push(SourceEntry {
                path: path_id,
                kind: s.kind,
                file_size: s.file_size,
            });
        }

        // Assign sorted ClassIds and build exact lookup map during construction.
        let class_count = sorted_class_names.len();
        let mut class_name_to_id: HashMap<&str, ClassId> = HashMap::with_capacity(class_count);
        let mut classes: Vec<ClassRecord> = Vec::with_capacity(class_count);
        for (idx, cname) in sorted_class_names.iter().enumerate() {
            let cid = ClassId(idx as u32);
            let name_id = interner.intern(cname);
            class_name_to_id.insert(cname.as_str(), cid);
            classes.push(ClassRecord {
                name: name_id,
                super_class: ClassId::INVALID,
                access_flags: 0,
                meta_flags: 0,
                source_id: SourceId::INVALID,
                entry_path: StrId::INVALID,
                source_file: StrId::INVALID,
                major_version: 0,
            });
        }

        // Populate defined ClassRecords + hierarchy raw pairs + class metadata flags.
        let mut iface_pairs: Vec<(u32, ClassId)> = Vec::new();
        let mut sub_pairs: Vec<(u32, ClassId)> = Vec::new();
        let mut impl_pairs: Vec<(u32, ClassId)> = Vec::new();

        // Method key: (owner: ClassId, name: StrId, desc: StrId) -> temp info
        let mut method_key_map: HashMap<(ClassId, StrId, StrId), usize> =
            HashMap::with_capacity(unique_extracted.len() * 8);
        let mut temp_methods: Vec<MethodRecord> = Vec::with_capacity(unique_extracted.len() * 8);

        // Field key: (owner: ClassId, name: StrId, desc: StrId) -> temp info
        let mut field_key_map: HashMap<(ClassId, StrId, StrId), usize> =
            HashMap::with_capacity(unique_extracted.len() * 3);
        let mut temp_fields: Vec<FieldRecord> = Vec::with_capacity(unique_extracted.len() * 3);

        // First pass: register all defined classes, methods, fields, and RTA/LDC flags.
        for ec in &unique_extracted {
            let cid = class_name_to_id[ec.name.as_str()];
            let rec = &mut classes[cid.0 as usize];
            rec.access_flags = ec.access_flags;
            rec.meta_flags |= class_meta::DEFINED;
            if ec.has_runtime_ann {
                rec.meta_flags |= class_meta::HAS_RUNTIME_ANN;
            }
            rec.source_id = SourceId(ec.source_id);
            rec.entry_path = interner.intern(&ec.entry_path);
            if let Some(ref sf) = ec.source_file {
                rec.source_file = interner.intern(sf);
            }
            rec.major_version = ec.major_version;

            if let Some(ref sup) = ec.super_name {
                let sup_id = class_name_to_id[sup.as_str()];
                classes[cid.0 as usize].super_class = sup_id;
                sub_pairs.push((sup_id.0, cid));
            }
            for iface in &ec.interfaces {
                let iid = class_name_to_id[iface.as_str()];
                iface_pairs.push((cid.0, iid));
                impl_pairs.push((iid.0, cid));
            }
            for inst in &ec.instantiated_classes {
                let icid = class_name_to_id[inst.as_str()];
                classes[icid.0 as usize].meta_flags |= class_meta::NEW_SEEN;
            }
            for ldc_cls in &ec.ldc_classes {
                let lcid = class_name_to_id[ldc_cls.as_str()];
                classes[lcid.0 as usize].meta_flags |= class_meta::LDC_CLASS_SEEN;
            }

            // Defined fields
            for f in &ec.fields {
                let name_id = interner.intern(&f.name);
                let desc_id = interner.intern(&f.desc);
                let key = (cid, name_id, desc_id);
                if let Some(&idx) = field_key_map.get(&key) {
                    let existing = &mut temp_fields[idx];
                    existing.access_flags = f.access_flags;
                    existing.meta_flags |= field_meta::DEFINED;
                } else {
                    let idx = temp_fields.len();
                    field_key_map.insert(key, idx);
                    temp_fields.push(FieldRecord {
                        owner: cid,
                        name: name_id,
                        desc: desc_id,
                        access_flags: f.access_flags,
                        meta_flags: field_meta::DEFINED,
                    });
                }
            }

            // Defined methods
            for m in &ec.methods {
                let name_id = interner.intern(&m.name);
                let desc_id = interner.intern(&m.desc);
                let key = (cid, name_id, desc_id);
                let mut mflags = method_meta::DEFINED;
                if m.has_code {
                    mflags |= method_meta::HAS_CODE;
                }
                if let Some(&idx) = method_key_map.get(&key) {
                    let existing = &mut temp_methods[idx];
                    existing.access_flags = m.access_flags;
                    existing.meta_flags |= mflags;
                    existing.code_bytes = m.code_bytes;
                } else {
                    let idx = temp_methods.len();
                    method_key_map.insert(key, idx);
                    temp_methods.push(MethodRecord {
                        owner: cid,
                        name: name_id,
                        desc: desc_id,
                        access_flags: m.access_flags,
                        meta_flags: mflags,
                        code_bytes: m.code_bytes,
                    });
                }
            }
        }

        // Second pass: register all referenced (possibly external) methods & fields from calls/field_refs.
        for ec in &unique_extracted {
            for m in &ec.methods {
                for (owner, name, desc, _) in &m.calls {
                    let owner_id = class_name_to_id[owner.as_str()];
                    let name_id = interner.intern(name);
                    let desc_id = interner.intern(desc);
                    let key = (owner_id, name_id, desc_id);
                    if !method_key_map.contains_key(&key) {
                        let idx = temp_methods.len();
                        method_key_map.insert(key, idx);
                        temp_methods.push(MethodRecord {
                            owner: owner_id,
                            name: name_id,
                            desc: desc_id,
                            access_flags: 0,
                            meta_flags: 0,
                            code_bytes: 0,
                        });
                    }
                }
                for (owner, name, desc, _) in &m.field_refs {
                    let owner_id = class_name_to_id[owner.as_str()];
                    let name_id = interner.intern(name);
                    let desc_id = interner.intern(desc);
                    let key = (owner_id, name_id, desc_id);
                    if !field_key_map.contains_key(&key) {
                        let idx = temp_fields.len();
                        field_key_map.insert(key, idx);
                        temp_fields.push(FieldRecord {
                            owner: owner_id,
                            name: name_id,
                            desc: desc_id,
                            access_flags: 0,
                            meta_flags: 0,
                        });
                    }
                }
            }
        }

        if temp_methods.len() > PackedCallEdge::MAX_METHOD_ID as usize {
            return Err(IndexError::LimitExceeded(format!(
                "method count {} exceeds packed 29-bit limit",
                temp_methods.len()
            )));
        }
        if temp_fields.len() > PackedAnnTarget::MAX_TARGET_ID as usize {
            return Err(IndexError::LimitExceeded(format!(
                "field count {} exceeds packed limit",
                temp_fields.len()
            )));
        }

        // 3. Intern all annotation value strings before freezing StringPool.
        // We collect raw annotation value strings now so StringInterner can freeze before sorting!
        // Sort methods by (owner, name_str, desc_str) and fields by (owner, name_str, desc_str)
        // so per-class member slices are binary-searchable!
        let mut class_ann_raw: Vec<(u32, AnnItem)> = Vec::new();
        let mut method_ann_raw_old: Vec<(usize, AnnItem)> = Vec::new();
        let mut field_ann_raw_old: Vec<(usize, AnnItem)> = Vec::new();
        let mut call_edges_old: Vec<(usize, usize, CallKind)> = Vec::new();
        let mut field_ref_old: Vec<(usize, usize, u8)> = Vec::new();
        let mut type_ref_old: Vec<(u32, usize, u8)> = Vec::new();

        for ec in &unique_extracted {
            let cid = class_name_to_id[ec.name.as_str()];
            for (ann_name, val_opt) in &ec.annotations {
                let ann_cid = class_name_to_id[ann_name.as_str()];
                let val_id = val_opt
                    .as_deref()
                    .map(|v| interner.intern(v))
                    .unwrap_or(StrId::INVALID);
                class_ann_raw.push((
                    cid.0,
                    AnnItem {
                        ann_class: ann_cid,
                        value: val_id,
                    },
                ));
            }
            for f in &ec.fields {
                if f.annotations.is_empty() {
                    continue;
                }
                let name_id = interner.intern(&f.name);
                let desc_id = interner.intern(&f.desc);
                let old_fid = field_key_map[&(cid, name_id, desc_id)];
                for (ann_name, val_opt) in &f.annotations {
                    let ann_cid = class_name_to_id[ann_name.as_str()];
                    let val_id = val_opt
                        .as_deref()
                        .map(|v| interner.intern(v))
                        .unwrap_or(StrId::INVALID);
                    field_ann_raw_old.push((
                        old_fid,
                        AnnItem {
                            ann_class: ann_cid,
                            value: val_id,
                        },
                    ));
                }
            }
            for m in &ec.methods {
                let name_id = interner.intern(&m.name);
                let desc_id = interner.intern(&m.desc);
                let old_mid = method_key_map[&(cid, name_id, desc_id)];

                for (ann_name, val_opt) in &m.annotations {
                    let ann_cid = class_name_to_id[ann_name.as_str()];
                    let val_id = val_opt
                        .as_deref()
                        .map(|v| interner.intern(v))
                        .unwrap_or(StrId::INVALID);
                    method_ann_raw_old.push((
                        old_mid,
                        AnnItem {
                            ann_class: ann_cid,
                            value: val_id,
                        },
                    ));
                }
                for (owner, tname, tdesc, kind) in &m.calls {
                    let t_owner = class_name_to_id[owner.as_str()];
                    let t_name = interner.intern(tname);
                    let t_desc = interner.intern(tdesc);
                    let target_old_mid = method_key_map[&(t_owner, t_name, t_desc)];
                    call_edges_old.push((old_mid, target_old_mid, *kind));
                }
                for (owner, fname, fdesc, access) in &m.field_refs {
                    let f_owner = class_name_to_id[owner.as_str()];
                    let f_name = interner.intern(fname);
                    let f_desc = interner.intern(fdesc);
                    let target_old_fid = field_key_map[&(f_owner, f_name, f_desc)];
                    field_ref_old.push((target_old_fid, old_mid, *access));
                }
                for (tcls, flags) in &m.type_refs {
                    let t_cid = class_name_to_id[tcls.as_str()];
                    type_ref_old.push((t_cid.0, old_mid, *flags));
                }
            }
        }

        // Release hash maps early to free RAM before CSR compaction!
        drop(method_key_map);
        drop(field_key_map);
        drop(class_name_to_id);
        drop(unique_extracted);

        let strings = interner.into_pool();

        // 4. Sort methods by `(owner, name_str, desc_str)` and remap old -> new MethodId.
        let method_count = temp_methods.len();
        let mut method_order: Vec<usize> = (0..method_count).collect();
        method_order.sort_unstable_by(|&a, &b| {
            let ma = &temp_methods[a];
            let mb = &temp_methods[b];
            ma.owner
                .cmp(&mb.owner)
                .then_with(|| strings.get(ma.name).cmp(strings.get(mb.name)))
                .then_with(|| strings.get(ma.desc).cmp(strings.get(mb.desc)))
        });
        let mut old_to_new_method = vec![0u32; method_count];
        let mut methods = Vec::with_capacity(method_count);
        for (new_idx, &old_idx) in method_order.iter().enumerate() {
            old_to_new_method[old_idx] = new_idx as u32;
            methods.push(temp_methods[old_idx]);
        }
        drop(temp_methods);
        drop(method_order);

        // Sort fields by `(owner, name_str, desc_str)` and remap old -> new FieldId.
        let field_count = temp_fields.len();
        let mut field_order: Vec<usize> = (0..field_count).collect();
        field_order.sort_unstable_by(|&a, &b| {
            let fa = &temp_fields[a];
            let fb = &temp_fields[b];
            fa.owner
                .cmp(&fb.owner)
                .then_with(|| strings.get(fa.name).cmp(strings.get(fb.name)))
                .then_with(|| strings.get(fa.desc).cmp(strings.get(fb.desc)))
        });
        let mut old_to_new_field = vec![0u32; field_count];
        let mut fields = Vec::with_capacity(field_count);
        for (new_idx, &old_idx) in field_order.iter().enumerate() {
            old_to_new_field[old_idx] = new_idx as u32;
            fields.push(temp_fields[old_idx]);
        }
        drop(temp_fields);
        drop(field_order);

        // 5. Build class_methods & class_fields CSR directly (already grouped & sorted by owner!).
        let class_methods = build_sorted_owner_csr(class_count, &methods, |m| m.owner.0, MethodId);
        let class_fields = build_sorted_owner_csr(class_count, &fields, |f| f.owner.0, FieldId);

        // 6. Build hierarchy CSRs.
        let class_ifaces = build_csr(class_count, &iface_pairs);
        let class_subclasses = build_csr(class_count, &sub_pairs);
        let class_implementors = build_csr(class_count, &impl_pairs);

        // 7. Build forward & reverse call graph CSRs.
        let mut call_out_pairs = Vec::with_capacity(call_edges_old.len());
        let mut call_in_pairs = Vec::with_capacity(call_edges_old.len());
        for (old_caller, old_target, kind) in call_edges_old {
            let caller = old_to_new_method[old_caller];
            let target = old_to_new_method[old_target];
            call_out_pairs.push((caller, PackedCallEdge::new(MethodId(target), kind)));
            call_in_pairs.push((target, PackedCallEdge::new(MethodId(caller), kind)));
        }
        let call_out = build_csr(method_count, &call_out_pairs);
        let call_in = build_csr(method_count, &call_in_pairs);
        drop(call_out_pairs);
        drop(call_in_pairs);

        // 8. Coalesce & build field_refs CSR (`(field_id, method_id)` -> OR access bits).
        let mut field_ref_remapped: Vec<(u32, u32, u8)> = field_ref_old
            .into_iter()
            .map(|(old_f, old_m, acc)| (old_to_new_field[old_f], old_to_new_method[old_m], acc))
            .collect();
        field_ref_remapped.sort_unstable_by_key(|&(f, m, _)| (f, m));
        let mut field_ref_pairs: Vec<(u32, PackedFieldRef)> =
            Vec::with_capacity(field_ref_remapped.len());
        for (f, m, acc) in field_ref_remapped {
            if let Some(last) = field_ref_pairs.last_mut() {
                if last.0 == f && last.1.method().0 == m {
                    last.1 = PackedFieldRef::new(MethodId(m), last.1.access() | acc);
                    continue;
                }
            }
            field_ref_pairs.push((f, PackedFieldRef::new(MethodId(m), acc)));
        }
        let field_refs = build_csr(field_count, &field_ref_pairs);
        drop(field_ref_pairs);

        // 9. Build forward & reverse annotation CSRs.
        let mut ann_usage_pairs: Vec<(u32, AnnUsage)> = Vec::with_capacity(
            class_ann_raw.len() + method_ann_raw_old.len() + field_ann_raw_old.len(),
        );
        for &(cid, item) in &class_ann_raw {
            ann_usage_pairs.push((
                item.ann_class.0,
                AnnUsage {
                    target: PackedAnnTarget::class(ClassId(cid)),
                    value: item.value,
                },
            ));
        }
        let mut method_ann_raw = Vec::with_capacity(method_ann_raw_old.len());
        for (old_m, item) in method_ann_raw_old {
            let mid = old_to_new_method[old_m];
            method_ann_raw.push((mid, item));
            ann_usage_pairs.push((
                item.ann_class.0,
                AnnUsage {
                    target: PackedAnnTarget::method(MethodId(mid)),
                    value: item.value,
                },
            ));
        }
        let mut field_ann_raw = Vec::with_capacity(field_ann_raw_old.len());
        for (old_f, item) in field_ann_raw_old {
            let fid = old_to_new_field[old_f];
            field_ann_raw.push((fid, item));
            ann_usage_pairs.push((
                item.ann_class.0,
                AnnUsage {
                    target: PackedAnnTarget::field(FieldId(fid)),
                    value: item.value,
                },
            ));
        }
        let class_anns = build_csr(class_count, &class_ann_raw);
        let method_anns = build_csr(method_count, &method_ann_raw);
        let field_anns = build_csr(field_count, &field_ann_raw);
        let ann_usages = build_csr(class_count, &ann_usage_pairs);

        // 10. Coalesce & build type_refs CSR (`(class_id, method_id)` -> OR flags).
        let mut type_ref_remapped: Vec<(u32, u32, u8)> = type_ref_old
            .into_iter()
            .map(|(cid, old_m, fl)| (cid, old_to_new_method[old_m], fl))
            .collect();
        type_ref_remapped.sort_unstable_by_key(|&(c, m, _)| (c, m));
        let mut type_ref_pairs: Vec<(u32, TypeRef)> = Vec::with_capacity(type_ref_remapped.len());
        for (c, m, fl) in type_ref_remapped {
            if let Some(last) = type_ref_pairs.last_mut() {
                if last.0 == c && last.1.method.0 == m {
                    last.1.flags |= fl;
                    continue;
                }
            }
            type_ref_pairs.push((
                c,
                TypeRef {
                    method: MethodId(m),
                    flags: fl,
                },
            ));
        }
        let type_refs = build_csr(class_count, &type_ref_pairs);

        let index = Index {
            strings,
            sources,
            classes,
            methods,
            fields,
            class_ifaces,
            class_subclasses,
            class_implementors,
            class_methods,
            class_fields,
            call_out,
            call_in,
            field_refs,
            class_anns,
            method_anns,
            field_anns,
            ann_usages,
            type_refs,
        };
        Ok((index, report))
    }
}

/// Convenience one-shot helper: scan `paths` and build an `Index`.
pub fn build_index(paths: &[PathBuf], opts: &BuildOptions) -> Result<(Index, BuildReport)> {
    let mut builder = IndexBuilder::new();
    builder.scan_paths(paths, opts)?;
    builder.finish()
}

fn build_sorted_owner_csr<R, T, F, G>(
    owner_count: usize,
    items: &[R],
    owner_of: F,
    make_id: G,
) -> Csr<T>
where
    F: Fn(&R) -> u32,
    G: Fn(u32) -> T,
{
    let mut offsets = vec![0u32; owner_count + 1];
    let mut values = Vec::with_capacity(items.len());
    let mut cur_owner = 0usize;
    for (idx, item) in items.iter().enumerate() {
        let owner = owner_of(item) as usize;
        while cur_owner < owner {
            cur_owner += 1;
            offsets[cur_owner] = values.len() as u32;
        }
        values.push(make_id(idx as u32));
    }
    while cur_owner < owner_count {
        cur_owner += 1;
        offsets[cur_owner] = values.len() as u32;
    }
    Csr { offsets, values }
}

fn effective_jobs(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    }
}

fn is_indexable_archive(kind: InputKind) -> bool {
    matches!(
        kind,
        InputKind::Jar
            | InputKind::War
            | InputKind::Ear
            | InputKind::Aar
            | InputKind::Jmod
            | InputKind::Jimage
            | InputKind::Zip
    )
}

fn file_has_valid_magic(path: &Path, kind: InputKind) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    let Ok(n) = f.read(&mut magic) else {
        return false;
    };
    if n < 4 {
        return false;
    }
    match kind {
        InputKind::Jmod => &magic == b"JM\x01\x00",
        InputKind::Jimage => {
            matches!(&magic, [0xCA, 0xFE, 0xDA, 0xDA] | [0xDA, 0xDA, 0xFE, 0xCA])
        }
        InputKind::Jar
        | InputKind::War
        | InputKind::Ear
        | InputKind::Aar
        | InputKind::Zip => matches!(
            &magic,
            [b'P', b'K', 0x03, 0x04] | [b'P', b'K', 0x05, 0x06] | [b'P', b'K', 0x07, 0x08]
        ),
        _ => false,
    }
}

fn discover_dir_recursive(
    root: &Path,
    dir: &Path,
    archives: &mut Vec<DiscoveredSource>,
    loose_classes: &mut Vec<(String, PathBuf)>,
    skipped_files: &mut Vec<(String, String)>,
) -> Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            discover_dir_recursive(root, &p, archives, loose_classes, skipped_files)?;
        } else if ft.is_file() {
            let Ok(kind) = detect_path(&p) else {
                continue;
            };
            if kind == InputKind::Class {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                loose_classes.push((rel, p));
            } else if is_indexable_archive(kind) {
                if !file_has_valid_magic(&p, kind) {
                    skipped_files.push((
                        p.display().to_string(),
                        format!("invalid/corrupt {} header", kind.as_str()),
                    ));
                    continue;
                }
                let file_size = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                archives.push(DiscoveredSource {
                    path: p,
                    kind: SourceKind::from_input_kind(kind),
                    file_size,
                });
            }
        }
    }
    Ok(())
}

fn scan_loose_classes_parallel(
    items: &[(u32, String, PathBuf)],
    workers: usize,
) -> (Vec<ExtractedClass>, Vec<(String, String)>) {
    let worker_count = workers.max(1).min(items.len());
    if worker_count <= 1 || items.len() <= 8 {
        let mut classes = Vec::with_capacity(items.len());
        let mut errs = Vec::new();
        for (sid, rel, path) in items {
            match fs::read(path) {
                Ok(bytes) => match ClassFile::parse(&bytes) {
                    Ok(cf) => match extract_class_facts(&cf, *sid, rel.clone()) {
                        Ok(ec) => classes.push(ec),
                        Err(e) => errs.push((rel.clone(), e.to_string())),
                    },
                    Err(e) => errs.push((rel.clone(), e.to_string())),
                },
                Err(e) => errs.push((path.display().to_string(), e.to_string())),
            }
        }
        return (classes, errs);
    }

    let next_idx = AtomicUsize::new(0);
    let total = items.len();
    let per_worker: Vec<(Vec<ExtractedClass>, Vec<(String, String)>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(s.spawn(|| {
                let mut local_c = Vec::new();
                let mut local_e = Vec::new();
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= total {
                        break;
                    }
                    let (sid, ref rel, ref path) = items[i];
                    match fs::read(path) {
                        Ok(bytes) => match ClassFile::parse(&bytes) {
                            Ok(cf) => match extract_class_facts(&cf, sid, rel.clone()) {
                                Ok(ec) => local_c.push(ec),
                                Err(e) => local_e.push((rel.clone(), e.to_string())),
                            },
                            Err(e) => local_e.push((rel.clone(), e.to_string())),
                        },
                        Err(e) => local_e.push((path.display().to_string(), e.to_string())),
                    }
                }
                (local_c, local_e)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("loose class worker panicked"))
            .collect()
    });

    let mut classes = Vec::with_capacity(items.len());
    let mut errs = Vec::new();
    for (c, e) in per_worker {
        classes.extend(c);
        errs.extend(e);
    }
    (classes, errs)
}

fn scan_single_archive_streaming(
    sid: u32,
    src: &DiscoveredSource,
    opts: &BuildOptions,
    out_classes: &mut Vec<ExtractedClass>,
    out_errs: &mut Vec<(String, String)>,
) {
    let walk_opts = WalkOptions {
        recurse_nested_archives: opts.recurse_nested,
        target_release: opts.target_release,
        module_filter: opts.module_filter.clone(),
        include_resources: false,
        ..WalkOptions::default()
    };
    let res = walk_path(&src.path, &walk_opts, |entry| {
        if entry.kind == EntryKind::Class {
            match ClassFile::parse(&entry.data) {
                Ok(cf) => match extract_class_facts(&cf, sid, entry.virtual_path.clone()) {
                    Ok(ec) => out_classes.push(ec),
                    Err(e) => out_errs.push((
                        format!("{}!/{}", src.path.display(), entry.virtual_path),
                        e.to_string(),
                    )),
                },
                Err(e) => out_errs.push((
                    format!("{}!/{}", src.path.display(), entry.virtual_path),
                    e.to_string(),
                )),
            }
        }
        Ok(())
    });
    if let Err(e) = res {
        out_errs.push((src.path.display().to_string(), e.to_string()));
    }
}

fn scan_single_archive_batched_parallel(
    sid: u32,
    src: &DiscoveredSource,
    opts: &BuildOptions,
    workers: usize,
    out_classes: &mut Vec<ExtractedClass>,
    out_errs: &mut Vec<(String, String)>,
) {
    if workers <= 1 {
        scan_single_archive_streaming(sid, src, opts, out_classes, out_errs);
        return;
    }

    const BATCH_SIZE: usize = 512;
    let mut batch: Vec<(String, Vec<u8>)> = Vec::with_capacity(BATCH_SIZE);
    let src_display = src.path.display().to_string();

    let flush_batch = |batch: &mut Vec<(String, Vec<u8>)>,
                       out_classes: &mut Vec<ExtractedClass>,
                       out_errs: &mut Vec<(String, String)>| {
        if batch.is_empty() {
            return;
        }
        let total = batch.len();
        let wcount = workers.min(total);
        let next_idx = AtomicUsize::new(0);
        let batch_ref = batch.as_slice();
        let src_ref = src_display.as_str();

        let results: Vec<(Vec<ExtractedClass>, Vec<(String, String)>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(wcount);
            for _ in 0..wcount {
                handles.push(s.spawn(|| {
                    let mut local_c = Vec::new();
                    let mut local_e = Vec::new();
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= total {
                            break;
                        }
                        let (ref vpath, ref data) = batch_ref[i];
                        match ClassFile::parse(data) {
                            Ok(cf) => match extract_class_facts(&cf, sid, vpath.clone()) {
                                Ok(ec) => local_c.push(ec),
                                Err(e) => {
                                    local_e.push((format!("{src_ref}!/{vpath}"), e.to_string()))
                                }
                            },
                            Err(e) => local_e.push((format!("{src_ref}!/{vpath}"), e.to_string())),
                        }
                    }
                    (local_c, local_e)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("batch class worker panicked"))
                .collect()
        });

        for (c, e) in results {
            out_classes.extend(c);
            out_errs.extend(e);
        }
        batch.clear();
    };

    let walk_opts = WalkOptions {
        recurse_nested_archives: opts.recurse_nested,
        target_release: opts.target_release,
        module_filter: opts.module_filter.clone(),
        include_resources: false,
        ..WalkOptions::default()
    };
    let res = walk_path(&src.path, &walk_opts, |entry| {
        if entry.kind == EntryKind::Class {
            batch.push((entry.virtual_path, entry.data));
            if batch.len() >= BATCH_SIZE {
                flush_batch(&mut batch, out_classes, out_errs);
            }
        }
        Ok(())
    });
    flush_batch(&mut batch, out_classes, out_errs);
    if let Err(e) = res {
        out_errs.push((src.path.display().to_string(), e.to_string()));
    }
}

/// Extract structural bytecode facts from a parsed `ClassFile`.
fn extract_class_facts(
    cf: &ClassFile<'_>,
    source_id: u32,
    entry_path: String,
) -> Result<ExtractedClass> {
    let cp = &cf.constant_pool;
    let name = cf.this_class_name()?.into_owned();
    let super_name = cf.super_class_name().map(|s| s.into_owned());
    let mut interfaces = Vec::with_capacity(cf.interfaces.len());
    for &idx in &cf.interfaces {
        if let Ok(iname) = cp.get_class_name(idx) {
            interfaces.push(iname.into_owned());
        }
    }

    let source_file = cf.attributes.iter().find_map(|a| match *a {
        Attribute::SourceFile(idx) => cp.get_str(idx).ok().map(|s| s.into_owned()),
        _ => None,
    });

    let bootstrap_methods: &[BootstrapMethod] = cf
        .attributes
        .iter()
        .find_map(|a| match a {
            Attribute::BootstrapMethods(v) => Some(v.as_slice()),
            _ => None,
        })
        .unwrap_or(&[]);

    let (class_anns, has_runtime_ann) = extract_annotations(&cf.attributes, cf);

    let mut fields = Vec::with_capacity(cf.fields.len());
    for f in &cf.fields {
        let Ok(fname) = cp.get_str(f.name_index) else {
            continue;
        };
        let Ok(fdesc) = cp.get_str(f.descriptor_index) else {
            continue;
        };
        let (f_anns, _) = extract_annotations(&f.attributes, cf);
        fields.push(ExtractedField {
            name: fname.into_owned(),
            desc: fdesc.into_owned(),
            access_flags: f.access_flags.0,
            annotations: f_anns,
        });
    }

    let mut inst_set: HashSet<String> = HashSet::new();
    let mut ldc_set: HashSet<String> = HashSet::new();
    let mut methods = Vec::with_capacity(cf.methods.len());

    for m in &cf.methods {
        let Ok(mname) = cp.get_str(m.name_index) else {
            continue;
        };
        let Ok(mdesc) = cp.get_str(m.descriptor_index) else {
            continue;
        };
        let (m_anns, _) = extract_annotations(&m.attributes, cf);
        let code_attr = m.attributes.iter().find_map(|a| match a {
            Attribute::Code(c) => Some(c),
            _ => None,
        });

        let mut call_set: HashSet<(String, String, String, CallKind)> = HashSet::new();
        let mut fref_map: HashMap<(String, String, String), u8> = HashMap::new();
        let mut tref_map: HashMap<String, u8> = HashMap::new();

        let (has_code, code_bytes) = if let Some(code) = code_attr {
            // Catch types from exception table
            for ex in &code.exception_table {
                if ex.catch_type != 0 {
                    if let Ok(cname) = cp.get_class_name(ex.catch_type) {
                        if let Some(elem) = extract_element_class(&cname) {
                            *tref_map.entry(elem.to_owned()).or_insert(0) |= type_ref_flags::CATCH;
                        }
                    }
                }
            }

            // Stream opcodes with zero SSA / allocation overhead
            let mut iter = InstructionIter::new(code.code);
            while let Ok(Some(ins)) = iter.next_instruction() {
                match (ins.opcode, ins.operand) {
                    // getstatic / getfield
                    (0xB2 | 0xB4, Operand::U16(idx)) => {
                        if let Ok((owner, fname, fdesc)) = cp.get_member_ref(idx) {
                            let norm_owner = normalize_member_owner(&owner);
                            *fref_map
                                .entry((norm_owner.into_owned(), fname.into_owned(), fdesc.into_owned()))
                                .or_insert(0) |= field_access::READ;
                        }
                    }
                    // putstatic / putfield
                    (0xB3 | 0xB5, Operand::U16(idx)) => {
                        if let Ok((owner, fname, fdesc)) = cp.get_member_ref(idx) {
                            let norm_owner = normalize_member_owner(&owner);
                            *fref_map
                                .entry((norm_owner.into_owned(), fname.into_owned(), fdesc.into_owned()))
                                .or_insert(0) |= field_access::WRITE;
                        }
                    }
                    // invokevirtual / invokespecial / invokestatic
                    (0xB6 | 0xB7 | 0xB8, Operand::U16(idx)) => {
                        if let Ok((owner, cname, cdesc)) = cp.get_member_ref(idx) {
                            let kind = match ins.opcode {
                                0xB8 => CallKind::Static,
                                0xB7 => CallKind::Special,
                                _ => CallKind::Virtual,
                            };
                            let norm_owner = normalize_member_owner(&owner);
                            call_set.insert((
                                norm_owner.into_owned(),
                                cname.into_owned(),
                                cdesc.into_owned(),
                                kind,
                            ));
                        }
                    }
                    // invokeinterface
                    (0xB9, Operand::InvokeInterface { index, .. }) => {
                        if let Ok((owner, cname, cdesc)) = cp.get_member_ref(index) {
                            let norm_owner = normalize_member_owner(&owner);
                            call_set.insert((
                                norm_owner.into_owned(),
                                cname.into_owned(),
                                cdesc.into_owned(),
                                CallKind::Interface,
                            ));
                        }
                    }
                    // invokedynamic: resolve LambdaMetafactory & MethodHandle bootstrap targets
                    (0xBA, Operand::InvokeDynamic { index }) => {
                        resolve_invokedynamic(
                            cf,
                            index,
                            bootstrap_methods,
                            &mut call_set,
                            &mut inst_set,
                            &mut tref_map,
                        );
                    }
                    // new
                    (0xBB, Operand::U16(idx)) => {
                        if let Ok(cname) = cp.get_class_name(idx) {
                            if let Some(elem) = extract_element_class(&cname) {
                                inst_set.insert(elem.to_owned());
                                *tref_map.entry(elem.to_owned()).or_insert(0) |=
                                    type_ref_flags::NEW;
                            }
                        }
                    }
                    // anewarray / multianewarray
                    (0xBD, Operand::U16(idx)) | (0xC5, Operand::MultiANewArray { index: idx, .. }) => {
                        if let Ok(cname) = cp.get_class_name(idx) {
                            if let Some(elem) = extract_element_class(&cname) {
                                *tref_map.entry(elem.to_owned()).or_insert(0) |=
                                    type_ref_flags::ARRAY;
                            }
                        }
                    }
                    // checkcast / instanceof
                    (0xC0 | 0xC1, Operand::U16(idx)) => {
                        if let Ok(cname) = cp.get_class_name(idx) {
                            if let Some(elem) = extract_element_class(&cname) {
                                let flag = if ins.opcode == 0xC0 {
                                    type_ref_flags::CAST
                                } else {
                                    type_ref_flags::INSTANCEOF
                                };
                                *tref_map.entry(elem.to_owned()).or_insert(0) |= flag;
                            }
                        }
                    }
                    // ldc / ldc_w -> Class literal or MethodHandle
                    (0x12, Operand::U8(idx)) => {
                        scan_ldc_constant(
                            cf,
                            idx as u16,
                            &mut call_set,
                            &mut inst_set,
                            &mut ldc_set,
                            &mut tref_map,
                        );
                    }
                    (0x13, Operand::U16(idx)) => {
                        scan_ldc_constant(
                            cf,
                            idx,
                            &mut call_set,
                            &mut inst_set,
                            &mut ldc_set,
                            &mut tref_map,
                        );
                    }
                    _ => {}
                }
            }

            (true, code.code.len() as u32)
        } else {
            (false, 0)
        };

        let calls = call_set.into_iter().collect();
        let field_refs = fref_map
            .into_iter()
            .map(|((o, n, d), acc)| (o, n, d, acc))
            .collect();
        let type_refs = tref_map.into_iter().collect();

        methods.push(ExtractedMethod {
            name: mname.into_owned(),
            desc: mdesc.into_owned(),
            access_flags: m.access_flags.0,
            has_code,
            code_bytes,
            annotations: m_anns,
            calls,
            field_refs,
            type_refs,
        });
    }

    Ok(ExtractedClass {
        source_id,
        entry_path,
        name,
        super_name,
        interfaces,
        access_flags: cf.access_flags.0,
        major_version: cf.major_version,
        source_file,
        has_runtime_ann,
        annotations: class_anns,
        fields,
        methods,
        instantiated_classes: inst_set.into_iter().collect(),
        ldc_classes: ldc_set.into_iter().collect(),
    })
}

fn scan_ldc_constant(
    cf: &ClassFile<'_>,
    idx: u16,
    call_set: &mut HashSet<(String, String, String, CallKind)>,
    inst_set: &mut HashSet<String>,
    ldc_set: &mut HashSet<String>,
    tref_map: &mut HashMap<String, u8>,
) {
    let cp = &cf.constant_pool;
    let Ok(entry) = cp.get(idx) else {
        return;
    };
    match *entry {
        CpEntry::Class { name_index } => {
            if let Ok(cname) = cp.get_str(name_index) {
                if let Some(elem) = extract_element_class(&cname) {
                    ldc_set.insert(elem.to_owned());
                    *tref_map.entry(elem.to_owned()).or_insert(0) |= type_ref_flags::CLASS_LIT;
                }
            }
        }
        CpEntry::MethodHandle {
            reference_kind,
            reference_index,
        } => {
            record_method_handle(
                cf,
                reference_kind,
                reference_index,
                CallKind::MethodHandle,
                call_set,
                inst_set,
                tref_map,
            );
        }
        _ => {}
    }
}

fn resolve_invokedynamic(
    cf: &ClassFile<'_>,
    cp_index: u16,
    bootstrap_methods: &[BootstrapMethod],
    call_set: &mut HashSet<(String, String, String, CallKind)>,
    inst_set: &mut HashSet<String>,
    tref_map: &mut HashMap<String, u8>,
) {
    let cp = &cf.constant_pool;
    let Ok(&CpEntry::InvokeDynamic {
        bootstrap_method_attr_index,
        ..
    }) = cp.get(cp_index)
    else {
        return;
    };
    let Some(bsm) = bootstrap_methods.get(bootstrap_method_attr_index as usize) else {
        return;
    };
    let bsm_owner = match cp.get(bsm.method_ref) {
        Ok(&CpEntry::MethodHandle {
            reference_index, ..
        }) => cp
            .get_member_ref(reference_index)
            .ok()
            .map(|(o, _, _)| o.into_owned()),
        _ => None,
    };

    if bsm_owner.as_deref() == Some("java/lang/invoke/LambdaMetafactory") {
        // arguments[1] is the target MethodHandle (lambda$... or method reference)
        if let Some(&arg_idx) = bsm.arguments.get(1) {
            if let Ok(&CpEntry::MethodHandle {
                reference_kind,
                reference_index,
            }) = cp.get(arg_idx)
            {
                record_method_handle(
                    cf,
                    reference_kind,
                    reference_index,
                    CallKind::Lambda,
                    call_set,
                    inst_set,
                    tref_map,
                );
            }
        }
        return;
    }

    if bsm_owner.as_deref() == Some("java/lang/invoke/StringConcatFactory") {
        return;
    }

    // Other bootstrap methods: record any MethodHandle arguments referencing methods.
    for &arg_idx in &bsm.arguments {
        if let Ok(&CpEntry::MethodHandle {
            reference_kind,
            reference_index,
        }) = cp.get(arg_idx)
        {
            record_method_handle(
                cf,
                reference_kind,
                reference_index,
                CallKind::MethodHandle,
                call_set,
                inst_set,
                tref_map,
            );
        }
    }
}

fn record_method_handle(
    cf: &ClassFile<'_>,
    reference_kind: u8,
    reference_index: u16,
    call_kind: CallKind,
    call_set: &mut HashSet<(String, String, String, CallKind)>,
    inst_set: &mut HashSet<String>,
    tref_map: &mut HashMap<String, u8>,
) {
    // JVMS §5.4.3.5: 5=invokeVirtual, 6=invokeStatic, 7=invokeSpecial, 8=newInvokeSpecial, 9=invokeInterface
    if !(5..=9).contains(&reference_kind) {
        return;
    }
    if let Ok((owner, name, desc)) = cf.constant_pool.get_member_ref(reference_index) {
        let norm = normalize_member_owner(&owner);
        if reference_kind == 8 {
            inst_set.insert(norm.to_string());
            *tref_map.entry(norm.to_string()).or_insert(0) |= type_ref_flags::NEW;
        }
        call_set.insert((
            norm.into_owned(),
            name.into_owned(),
            desc.into_owned(),
            call_kind,
        ));
    }
}

/// Normalize member-call owner: JVM array classes like `[Ljava/lang/String;` inherit from `java/lang/Object`.
fn normalize_member_owner<'a>(owner: &'a str) -> std::borrow::Cow<'a, str> {
    if owner.starts_with('[') {
        std::borrow::Cow::Borrowed("java/lang/Object")
    } else {
        std::borrow::Cow::Borrowed(owner)
    }
}

/// Extract underlying class internal name from a class name or array descriptor (`[Lcom/foo/Bar;` -> `Some("com/foo/Bar")`).
/// Returns `None` for primitive arrays like `[I` or `[[B`.
fn extract_element_class(raw: &str) -> Option<&str> {
    if !raw.starts_with('[') {
        if raw.is_empty() {
            return None;
        }
        return Some(raw);
    }
    let stripped = raw.trim_start_matches('[');
    if let Some(inner) = stripped.strip_prefix('L').and_then(|s| s.strip_suffix(';')) {
        if !inner.is_empty() {
            return Some(inner);
        }
    }
    None
}

fn extract_annotations(
    attrs: &[Attribute<'_>],
    cf: &ClassFile<'_>,
) -> (Vec<(String, Option<String>)>, bool) {
    let mut out = Vec::new();
    let mut has_runtime = false;
    for attr in attrs {
        let (list, is_vis): (&[Annotation], bool) = match attr {
            Attribute::RuntimeVisibleAnnotations(v) => (v, true),
            Attribute::RuntimeInvisibleAnnotations(v) => (v, false),
            _ => continue,
        };
        if is_vis && !list.is_empty() {
            has_runtime = true;
        }
        for ann in list {
            if let Ok(desc) = cf.constant_pool.get_str(ann.type_index) {
                let internal = desc
                    .strip_prefix('L')
                    .and_then(|s| s.strip_suffix(';'))
                    .unwrap_or(&desc);
                let val_summary = extract_annotation_value_summary(ann, cf);
                out.push((internal.to_owned(), val_summary));
            }
        }
    }
    (out, has_runtime)
}

/// Generic, framework-agnostic summary of primary annotation values (e.g. `value`/`path`/`urlPatterns`).
fn extract_annotation_value_summary(ann: &Annotation, cf: &ClassFile<'_>) -> Option<String> {
    if ann.elements.is_empty() {
        return None;
    }
    let cp = &cf.constant_pool;
    let preferred = ["value", "path", "urlPatterns", "name"];
    let mut chosen: Option<&ElementValue> = None;
    for key in preferred {
        for (name_idx, ev) in &ann.elements {
            if let Ok(k) = cp.get_str(*name_idx) {
                if k == key {
                    chosen = Some(ev);
                    break;
                }
            }
        }
        if chosen.is_some() {
            break;
        }
    }
    if chosen.is_none() && ann.elements.len() == 1 {
        chosen = Some(&ann.elements[0].1);
    }
    let ev = chosen?;
    let raw = format_element_value_compact(ev, cf)?;
    if raw.is_empty() {
        return None;
    }
    Some(truncate_utf8(&raw, 120))
}

fn format_element_value_compact(ev: &ElementValue, cf: &ClassFile<'_>) -> Option<String> {
    let cp = &cf.constant_pool;
    match ev {
        ElementValue::Const {
            tag: b's',
            const_value_index,
        } => {
            let s = cp.get_str(*const_value_index).ok()?;
            Some(format!("\"{}\"", s.replace('\n', "\\n").replace('\r', "")))
        }
        ElementValue::Enum {
            const_name_index, ..
        } => cp.get_str(*const_name_index).ok().map(|s| s.into_owned()),
        ElementValue::Class { class_info_index } => {
            let desc = cp.get_str(*class_info_index).ok()?;
            let cls = desc
                .strip_prefix('L')
                .and_then(|s| s.strip_suffix(';'))
                .unwrap_or(&desc);
            let simple = cls.rsplit('/').next().unwrap_or(cls);
            Some(format!("{simple}.class"))
        }
        ElementValue::Array(items) => {
            let mut parts = Vec::new();
            for item in items.iter().take(4) {
                if let Some(s) = format_element_value_compact(item, cf) {
                    parts.push(s);
                }
            }
            if parts.is_empty() {
                None
            } else {
                let mut joined = parts.join(", ");
                if items.len() > 4 {
                    joined.push_str(&format!(", +{}", items.len() - 4));
                }
                Some(joined)
            }
        }
        _ => None,
    }
}

fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes.saturating_sub(3);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = s[..end].to_owned();
    out.push_str("...");
    out
}

/// Extract raw `.class` bytes for `class_id` AND its nested `$*` inner classes directly from
/// its recorded source archive/file on disk (O(1) central-directory lookup for JAR/ZIP).
pub fn extract_class_bundle_bytes(
    index: &Index,
    class_id: ClassId,
) -> Result<(Vec<u8>, Vec<Vec<u8>>)> {
    let rec = index.class(class_id);
    if !rec.is_defined() || !rec.source_id.is_valid() || !rec.entry_path.is_valid() {
        return Err(IndexError::Extract(format!(
            "class '{}' is external (not defined in indexed archives)",
            index.class_name(class_id).replace('/', ".")
        )));
    }
    let src = index.source(rec.source_id);
    let src_path = Path::new(index.str(src.path));
    let main_entry = index.str(rec.entry_path);

    // Collect nested `$*` inner classes via O(log C) binary search, grouped by `source_id`
    // (handles inner classes in the same JAR/WAR as well as separate loose `.class` files).
    let main_name = index.class_name(class_id);
    let inner_prefix = format!("{main_name}$");
    let start_idx = index
        .classes
        .partition_point(|c| index.str(c.name) < inner_prefix.as_str());

    let mut per_source_entries: BTreeMap<u32, Vec<&str>> = BTreeMap::new();
    per_source_entries
        .entry(rec.source_id.0)
        .or_default()
        .push(main_entry);

    let mut inner_keys: Vec<(u32, &str)> = Vec::new();
    for c in &index.classes[start_idx..] {
        let cname = index.str(c.name);
        if !cname.starts_with(&inner_prefix) {
            break;
        }
        if c.is_defined() && c.source_id.is_valid() && c.entry_path.is_valid() {
            let ep = index.str(c.entry_path);
            per_source_entries
                .entry(c.source_id.0)
                .or_default()
                .push(ep);
            inner_keys.push((c.source_id.0, ep));
        }
    }

    let mut extracted_by_src: BTreeMap<u32, BTreeMap<String, Vec<u8>>> = BTreeMap::new();
    for (sid, entries) in per_source_entries {
        let s = index.source(SourceId(sid));
        let sp = Path::new(index.str(s.path));
        if let Ok(map) = extract_entries_from_source(sp, s.kind, &entries) {
            extracted_by_src.insert(sid, map);
        } else if sid == rec.source_id.0 {
            // Propagate error if the primary class source itself failed to extract.
            let _ = extract_entries_from_source(sp, s.kind, &entries)?;
        }
    }

    let main_bytes = extracted_by_src
        .get(&rec.source_id.0)
        .and_then(|m| m.get(main_entry))
        .cloned()
        .ok_or_else(|| {
            IndexError::Extract(format!(
                "entry '{main_entry}' not found in {}",
                src_path.display()
            ))
        })?;
    let mut inner_bytes = Vec::new();
    for (sid, ep) in inner_keys {
        if let Some(b) = extracted_by_src.get(&sid).and_then(|m| m.get(ep)) {
            inner_bytes.push(b.clone());
        }
    }
    Ok((main_bytes, inner_bytes))
}

fn extract_entries_from_source(
    src_path: &Path,
    kind: SourceKind,
    entries: &[&str],
) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut out = BTreeMap::new();
    match kind {
        SourceKind::Class => {
            if let Some(&ep) = entries.first() {
                out.insert(ep.to_owned(), fs::read(src_path)?);
            }
        }
        SourceKind::Directory => {
            for &ep in entries {
                let p = src_path.join(ep);
                if p.is_file() {
                    out.insert(ep.to_owned(), fs::read(p)?);
                }
            }
        }
        SourceKind::Jimage => {
            let mut reader = JImageReader::open_file(src_path)?;
            let want_set: HashSet<&str> = entries.iter().copied().collect();
            let all = reader.entries().to_vec();
            for e in all {
                if e.directory {
                    continue;
                }
                let vpath = e.archive_name().unwrap_or_else(|| e.name().to_string());
                if want_set.contains(vpath.as_str()) {
                    let data = reader.read_entry(&e)?;
                    out.insert(vpath, data);
                }
            }
        }
        SourceKind::Jmod => {
            let bytes = fs::read(src_path)?;
            if bytes.len() <= 4 {
                return Err(IndexError::Extract(format!(
                    "truncated jmod: {}",
                    src_path.display()
                )));
            }
            extract_from_zip_reader(Cursor::new(&bytes[4..]), entries, &mut out)?;
        }
        SourceKind::Jar
        | SourceKind::War
        | SourceKind::Ear
        | SourceKind::Aar
        | SourceKind::Zip => {
            let file = File::open(src_path)?;
            extract_from_zip_reader(file, entries, &mut out)?;
        }
        _ => {
            return Err(IndexError::Extract(format!(
                "direct bytecode extraction unsupported for {} source '{}'",
                kind.as_str(),
                src_path.display()
            )));
        }
    }
    Ok(out)
}

fn extract_from_zip_reader<R: Read + std::io::Seek>(
    reader: R,
    entries: &[&str],
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<()> {
    let mut archive = ZipArchive::new(reader)
        .map_err(|e| IndexError::Extract(format!("ZIP open error: {e}")))?;

    // Partition direct entries vs nested-archive entries (`inner.jar!/foo/Bar.class`).
    let mut nested_groups: BTreeMap<&str, Vec<(&str, &str)>> = BTreeMap::new();
    for &ep in entries {
        if let Some((outer, rest)) = ep.split_once("!/") {
            nested_groups.entry(outer).or_default().push((ep, rest));
            continue;
        }
        let direct_bytes = match archive.by_name(ep) {
            Ok(mut f) => {
                let mut buf = Vec::with_capacity(f.size() as usize);
                f.read_to_end(&mut buf)?;
                Some(buf)
            }
            Err(_) => None,
        };
        if let Some(buf) = direct_bytes {
            out.insert(ep.to_owned(), buf);
            continue;
        }
        // JEP 238 Multi-Release JAR fallback: find highest `META-INF/versions/<N>/<ep>`
        let mut best: Option<(u16, String)> = None;
        for name in archive.file_names() {
            if let Some(rest) = name.strip_prefix("META-INF/versions/") {
                if let Some((ver_str, rel)) = rest.split_once('/') {
                    if rel == ep {
                        if let Ok(ver) = ver_str.parse::<u16>() {
                            if best.as_ref().map_or(true, |(bv, _)| ver > *bv) {
                                best = Some((ver, name.to_owned()));
                            }
                        }
                    }
                }
            }
        }
        if let Some((_, actual)) = best {
            if let Ok(mut f) = archive.by_name(&actual) {
                let mut buf = Vec::with_capacity(f.size() as usize);
                f.read_to_end(&mut buf)?;
                out.insert(ep.to_owned(), buf);
            }
        }
    }

    for (outer_jar, sub_entries) in nested_groups {
        if let Ok(mut f) = archive.by_name(outer_jar) {
            let mut jar_bytes = Vec::with_capacity(f.size() as usize);
            f.read_to_end(&mut jar_bytes)?;
            let slice = if jar_bytes.starts_with(b"JM\x01\x00") {
                &jar_bytes[4..]
            } else {
                &jar_bytes[..]
            };
            let rest_list: Vec<&str> = sub_entries.iter().map(|&(_, r)| r).collect();
            let mut sub_out = BTreeMap::new();
            extract_from_zip_reader(Cursor::new(slice), &rest_list, &mut sub_out)?;
            for (full_ep, rest) in sub_entries {
                if let Some(b) = sub_out.remove(rest) {
                    out.insert(full_ep.to_owned(), b);
                }
            }
        }
    }

    Ok(())
}
