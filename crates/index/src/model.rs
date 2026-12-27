//! Arena + `u32` handle + CSR flat data model for bytecode structural navigation.
//!
//! Strictly flat value types and contiguous vectors (zero `Rc`/`RefCell`/`Arc`/`Mutex`).

use std::collections::HashMap;

use jprism_container::InputKind;
use serde::Serialize;

/// Sentinel value indicating an absent handle in packed `u32` fields.
pub const INVALID_ID: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct StrId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct SourceId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct ClassId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct MethodId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct FieldId(pub u32);

impl StrId {
    pub const INVALID: Self = Self(INVALID_ID);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != INVALID_ID
    }
}

impl SourceId {
    pub const INVALID: Self = Self(INVALID_ID);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != INVALID_ID
    }
}

impl ClassId {
    pub const INVALID: Self = Self(INVALID_ID);

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != INVALID_ID
    }
}

/// Contiguous UTF-8 Arena string pool with `O(1)` lookup by `StrId`.
#[derive(Debug, Clone, Default)]
pub struct StringPool {
    /// Byte offsets into `bytes`; `offsets.len() == len() + 1`.
    pub offsets: Vec<u32>,
    pub bytes: Vec<u8>,
}

impl StringPool {
    pub fn new() -> Self {
        Self {
            offsets: vec![0],
            bytes: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, id: StrId) -> &str {
        if !id.is_valid() {
            return "";
        }
        let idx = id.0 as usize;
        if idx + 1 >= self.offsets.len() {
            return "";
        }
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        std::str::from_utf8(&self.bytes[start..end]).unwrap_or("")
    }

    #[inline]
    pub fn get_opt(&self, id: StrId) -> Option<&str> {
        if id.is_valid() {
            Some(self.get(id))
        } else {
            None
        }
    }
}

/// Mutable interner used while building a `StringPool`.
#[derive(Debug, Default)]
pub(crate) struct StringInterner {
    pool: StringPool,
    map: HashMap<String, StrId>,
}

impl StringInterner {
    pub fn new() -> Self {
        Self {
            pool: StringPool::new(),
            map: HashMap::new(),
        }
    }

    pub fn intern(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = StrId(self.pool.len() as u32);
        self.pool.bytes.extend_from_slice(s.as_bytes());
        self.pool.offsets.push(self.pool.bytes.len() as u32);
        self.map.insert(s.to_owned(), id);
        id
    }

    #[allow(dead_code)]
    pub fn get(&self, id: StrId) -> &str {
        self.pool.get(id)
    }

    pub fn into_pool(self) -> StringPool {
        self.pool
    }
}

/// Compressed Sparse Row (CSR) adjacency table: `offsets.len() == num_nodes + 1`.
#[derive(Debug, Clone)]
pub struct Csr<T> {
    pub offsets: Vec<u32>,
    pub values: Vec<T>,
}

impl<T> Default for Csr<T> {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            values: Vec::new(),
        }
    }
}

impl<T> Csr<T> {
    pub fn empty_for(node_count: usize) -> Self {
        Self {
            offsets: vec![0; node_count + 1],
            values: Vec::new(),
        }
    }

    #[inline]
    pub fn node_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn edge_count(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn slice(&self, node: u32) -> &[T] {
        let idx = node as usize;
        if idx + 1 >= self.offsets.len() {
            return &[];
        }
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.values[start..end]
    }
}

/// Build a deduplicated, sorted CSR from `(src_node, value)` pairs in `O(V + E)` + per-node sort.
pub(crate) fn build_csr<T: Copy + Ord>(node_count: usize, pairs: &[(u32, T)]) -> Csr<T> {
    let mut counts = vec![0u32; node_count];
    for &(src, _) in pairs {
        if (src as usize) < node_count {
            counts[src as usize] += 1;
        }
    }
    let mut offsets = Vec::with_capacity(node_count + 1);
    let mut acc = 0u32;
    for &c in &counts {
        offsets.push(acc);
        acc += c;
    }
    offsets.push(acc);

    if acc == 0 {
        return Csr {
            offsets,
            values: Vec::new(),
        };
    }

    let first_val = pairs[0].1;
    let mut buf = vec![first_val; acc as usize];
    let mut write_pos = offsets[..node_count].to_vec();
    for &(src, val) in pairs {
        let s = src as usize;
        if s < node_count {
            let p = write_pos[s] as usize;
            buf[p] = val;
            write_pos[s] += 1;
        }
    }

    // Sort and deduplicate each node's slice in-place, compacting into final `values`.
    let mut final_offsets = Vec::with_capacity(node_count + 1);
    let mut final_values = Vec::with_capacity(buf.len());
    for i in 0..node_count {
        final_offsets.push(final_values.len() as u32);
        let start = offsets[i] as usize;
        let end = offsets[i + 1] as usize;
        if start < end {
            let slice = &mut buf[start..end];
            slice.sort_unstable();
            let mut prev = slice[0];
            final_values.push(prev);
            for &v in &slice[1..] {
                if v != prev {
                    final_values.push(v);
                    prev = v;
                }
            }
        }
    }
    final_offsets.push(final_values.len() as u32);

    Csr {
        offsets: final_offsets,
        values: final_values,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SourceKind {
    Class = 0,
    Jar = 1,
    War = 2,
    Ear = 3,
    Aar = 4,
    Jmod = 5,
    Jimage = 6,
    Apk = 7,
    Aab = 8,
    Apks = 9,
    Dex = 10,
    Zip = 11,
    Directory = 12,
    Unknown = 13,
}

impl SourceKind {
    pub fn from_input_kind(k: InputKind) -> Self {
        match k {
            InputKind::Class => Self::Class,
            InputKind::Jar => Self::Jar,
            InputKind::War => Self::War,
            InputKind::Ear => Self::Ear,
            InputKind::Aar => Self::Aar,
            InputKind::Jmod => Self::Jmod,
            InputKind::Jimage => Self::Jimage,
            InputKind::Apk => Self::Apk,
            InputKind::Aab => Self::Aab,
            InputKind::Apks => Self::Apks,
            InputKind::Dex => Self::Dex,
            InputKind::Zip => Self::Zip,
            InputKind::Directory => Self::Directory,
            InputKind::ObjectStream | InputKind::Unknown => Self::Unknown,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Class),
            1 => Some(Self::Jar),
            2 => Some(Self::War),
            3 => Some(Self::Ear),
            4 => Some(Self::Aar),
            5 => Some(Self::Jmod),
            6 => Some(Self::Jimage),
            7 => Some(Self::Apk),
            8 => Some(Self::Aab),
            9 => Some(Self::Apks),
            10 => Some(Self::Dex),
            11 => Some(Self::Zip),
            12 => Some(Self::Directory),
            13 => Some(Self::Unknown),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Class => "class",
            Self::Jar => "jar",
            Self::War => "war",
            Self::Ear => "ear",
            Self::Aar => "aar",
            Self::Jmod => "jmod",
            Self::Jimage => "jimage",
            Self::Apk => "apk",
            Self::Aab => "aab",
            Self::Apks => "apks",
            Self::Dex => "dex",
            Self::Zip => "zip",
            Self::Directory => "directory",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceEntry {
    pub path: StrId,
    pub kind: SourceKind,
    pub file_size: u64,
}

/// Bitflags for `ClassRecord.meta_flags`.
pub mod class_meta {
    /// Class bytecode was parsed from an indexed input (as opposed to external reference).
    pub const DEFINED: u16 = 1 << 0;
    /// Concrete `new <Class>` (or `Class::new` lambda) was seen in indexed bytecode (RTA).
    pub const NEW_SEEN: u16 = 1 << 1;
    /// `ldc <Class>` class literal was seen in indexed bytecode.
    pub const LDC_CLASS_SEEN: u16 = 1 << 2;
    /// Class declares at least one runtime-visible annotation.
    pub const HAS_RUNTIME_ANN: u16 = 1 << 3;
}

/// Bitflags for `MethodRecord.meta_flags`.
pub mod method_meta {
    /// Method declaration was parsed from an indexed `.class` file.
    pub const DEFINED: u16 = 1 << 0;
    /// Method has a `Code` attribute (concrete implementation, not abstract/native).
    pub const HAS_CODE: u16 = 1 << 1;
}

/// Bitflags for `FieldRecord.meta_flags`.
pub mod field_meta {
    /// Field declaration was parsed from an indexed `.class` file.
    pub const DEFINED: u16 = 1 << 0;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassRecord {
    pub name: StrId,
    pub super_class: ClassId,
    pub access_flags: u16,
    pub meta_flags: u16,
    pub source_id: SourceId,
    pub entry_path: StrId,
    pub source_file: StrId,
    pub major_version: u16,
}

impl ClassRecord {
    #[inline]
    pub const fn is_defined(&self) -> bool {
        (self.meta_flags & class_meta::DEFINED) != 0
    }

    #[inline]
    pub const fn is_instantiated(&self) -> bool {
        (self.meta_flags & class_meta::NEW_SEEN) != 0
    }

    #[inline]
    pub const fn is_interface(&self) -> bool {
        (self.access_flags & jprism_classfile::flags::ClassFlags::INTERFACE) != 0
    }

    #[inline]
    pub const fn is_abstract(&self) -> bool {
        (self.access_flags & jprism_classfile::flags::ClassFlags::ABSTRACT) != 0
    }

    #[inline]
    pub const fn is_concrete(&self) -> bool {
        self.is_defined() && !self.is_interface() && !self.is_abstract()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MethodRecord {
    pub owner: ClassId,
    pub name: StrId,
    pub desc: StrId,
    pub access_flags: u16,
    pub meta_flags: u16,
    pub code_bytes: u32,
}

impl MethodRecord {
    #[inline]
    pub const fn is_defined(&self) -> bool {
        (self.meta_flags & method_meta::DEFINED) != 0
    }

    #[inline]
    pub const fn has_code(&self) -> bool {
        (self.meta_flags & method_meta::HAS_CODE) != 0
    }

    #[inline]
    pub const fn is_static(&self) -> bool {
        (self.access_flags & jprism_classfile::flags::MethodFlags::STATIC) != 0
    }

    #[inline]
    pub const fn is_private(&self) -> bool {
        (self.access_flags & jprism_classfile::flags::MethodFlags::PRIVATE) != 0
    }

    #[inline]
    pub const fn is_abstract(&self) -> bool {
        (self.access_flags & jprism_classfile::flags::MethodFlags::ABSTRACT) != 0
    }

    #[inline]
    pub const fn is_final(&self) -> bool {
        (self.access_flags & jprism_classfile::flags::MethodFlags::FINAL) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FieldRecord {
    pub owner: ClassId,
    pub name: StrId,
    pub desc: StrId,
    pub access_flags: u16,
    pub meta_flags: u16,
}

impl FieldRecord {
    #[inline]
    pub const fn is_defined(&self) -> bool {
        (self.meta_flags & field_meta::DEFINED) != 0
    }
}

/// Kind of JVM invocation recorded on a call edge (fits in 3 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CallKind {
    Static = 0,
    Special = 1,
    Virtual = 2,
    Interface = 3,
    Lambda = 4,
    MethodHandle = 5,
}

impl CallKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Static,
            1 => Self::Special,
            2 => Self::Virtual,
            3 => Self::Interface,
            4 => Self::Lambda,
            _ => Self::MethodHandle,
        }
    }

    #[inline]
    pub const fn is_polymorphic(self) -> bool {
        matches!(self, Self::Virtual | Self::Interface)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Special => "special",
            Self::Virtual => "virtual",
            Self::Interface => "interface",
            Self::Lambda => "lambda",
            Self::MethodHandle => "methodhandle",
        }
    }
}

/// Packed `(MethodId [29 bits] | CallKind [3 bits])` in 4 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedCallEdge(pub u32);

impl PackedCallEdge {
    pub const MAX_METHOD_ID: u32 = (1u32 << 29) - 1;

    #[inline]
    pub const fn new(method: MethodId, kind: CallKind) -> Self {
        Self(((method.0 & Self::MAX_METHOD_ID) << 3) | ((kind as u32) & 0x7))
    }

    #[inline]
    pub const fn method(self) -> MethodId {
        MethodId(self.0 >> 3)
    }

    #[inline]
    pub const fn kind(self) -> CallKind {
        CallKind::from_u8((self.0 & 0x7) as u8)
    }
}

/// Read/write bitflags for field references (2 bits).
pub mod field_access {
    pub const READ: u8 = 1 << 0;
    pub const WRITE: u8 = 1 << 1;
}

/// Packed `(MethodId [30 bits] | field_access [2 bits])` in 4 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedFieldRef(pub u32);

impl PackedFieldRef {
    pub const MAX_METHOD_ID: u32 = (1u32 << 30) - 1;

    #[inline]
    pub const fn new(method: MethodId, access: u8) -> Self {
        Self(((method.0 & Self::MAX_METHOD_ID) << 2) | ((access as u32) & 0x3))
    }

    #[inline]
    pub const fn method(self) -> MethodId {
        MethodId(self.0 >> 2)
    }

    #[inline]
    pub const fn access(self) -> u8 {
        (self.0 & 0x3) as u8
    }

    #[inline]
    pub const fn is_read(self) -> bool {
        (self.access() & field_access::READ) != 0
    }

    #[inline]
    pub const fn is_write(self) -> bool {
        (self.access() & field_access::WRITE) != 0
    }
}

/// Target kind for reverse annotation usage lookup (2 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AnnTargetKind {
    Class = 0,
    Method = 1,
    Field = 2,
}

impl AnnTargetKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Class,
            1 => Self::Method,
            _ => Self::Field,
        }
    }
}

/// Packed `(target_id [30 bits] | AnnTargetKind [2 bits])` in 4 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackedAnnTarget(pub u32);

impl PackedAnnTarget {
    pub const MAX_TARGET_ID: u32 = (1u32 << 30) - 1;

    #[inline]
    pub const fn class(id: ClassId) -> Self {
        Self(((id.0 & Self::MAX_TARGET_ID) << 2) | (AnnTargetKind::Class as u32))
    }

    #[inline]
    pub const fn method(id: MethodId) -> Self {
        Self(((id.0 & Self::MAX_TARGET_ID) << 2) | (AnnTargetKind::Method as u32))
    }

    #[inline]
    pub const fn field(id: FieldId) -> Self {
        Self(((id.0 & Self::MAX_TARGET_ID) << 2) | (AnnTargetKind::Field as u32))
    }

    #[inline]
    pub const fn kind(self) -> AnnTargetKind {
        AnnTargetKind::from_u8((self.0 & 0x3) as u8)
    }

    #[inline]
    pub const fn raw_id(self) -> u32 {
        self.0 >> 2
    }
}

/// Forward annotation entry attached to a class, method, or field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnnItem {
    pub ann_class: ClassId,
    /// Optional concise value summary (e.g. `"/api/login"`), or `StrId::INVALID`.
    pub value: StrId,
}

/// Reverse annotation usage entry indexed by `ann_class: ClassId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AnnUsage {
    pub target: PackedAnnTarget,
    pub value: StrId,
}

/// Bytecode type reference bitflags.
pub mod type_ref_flags {
    pub const NEW: u8 = 1 << 0;
    pub const CAST: u8 = 1 << 1;
    pub const INSTANCEOF: u8 = 1 << 2;
    pub const CATCH: u8 = 1 << 3;
    pub const CLASS_LIT: u8 = 1 << 4;
    pub const ARRAY: u8 = 1 << 5;
}

/// Reverse type reference entry: `referenced_class -> (referencing_method, flags)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TypeRef {
    pub method: MethodId,
    pub flags: u8,
}

/// Flat, self-contained bytecode structural index.
///
/// Invariant: `classes` is sorted strictly by `strings.get(c.name)` (UTF-8 byte order),
/// allowing zero-allocation `O(log N)` exact lookup without building hash maps on load.
#[derive(Debug, Clone, Default)]
pub struct Index {
    pub strings: StringPool,
    pub sources: Vec<SourceEntry>,
    pub classes: Vec<ClassRecord>,
    pub methods: Vec<MethodRecord>,
    pub fields: Vec<FieldRecord>,

    /// Direct interfaces implemented/extended by each `ClassId`.
    pub class_ifaces: Csr<ClassId>,
    /// Direct subclasses whose `super_class == ClassId`.
    pub class_subclasses: Csr<ClassId>,
    /// Direct classes/sub-interfaces listing `ClassId` in their `interfaces`.
    pub class_implementors: Csr<ClassId>,

    /// Methods owned by each `ClassId` (sorted by `(name, desc)`).
    pub class_methods: Csr<MethodId>,
    /// Fields owned by each `ClassId` (sorted by `(name, desc)`).
    pub class_fields: Csr<FieldId>,

    /// Forward raw bytecode call graph (`caller -> (declared_target, CallKind)`).
    pub call_out: Csr<PackedCallEdge>,
    /// Reverse raw bytecode call graph (`declared_target -> (caller, CallKind)`).
    pub call_in: Csr<PackedCallEdge>,

    /// Reverse field references (`FieldId -> (caller_method, read/write)`).
    pub field_refs: Csr<PackedFieldRef>,

    /// Forward annotations on classes, methods, and fields.
    pub class_anns: Csr<AnnItem>,
    pub method_anns: Csr<AnnItem>,
    pub field_anns: Csr<AnnItem>,
    /// Reverse annotation usages (`ann_class: ClassId -> AnnUsage`).
    pub ann_usages: Csr<AnnUsage>,

    /// Reverse type references (`target_class: ClassId -> TypeRef`).
    pub type_refs: Csr<TypeRef>,
}

/// High-level summary counts for reporting and JSON metadata.
#[derive(Debug, Clone, Serialize)]
pub struct IndexStats {
    pub sources: usize,
    pub defined_classes: usize,
    pub total_classes: usize,
    pub instantiated_classes: usize,
    pub defined_methods: usize,
    pub total_methods: usize,
    pub defined_fields: usize,
    pub total_fields: usize,
    pub call_edges: usize,
    pub field_ref_edges: usize,
    pub annotation_usages: usize,
    pub type_ref_edges: usize,
    pub strings: usize,
    pub string_bytes: usize,
}

impl Index {
    #[inline]
    pub fn str(&self, id: StrId) -> &str {
        self.strings.get(id)
    }

    #[inline]
    pub fn class(&self, id: ClassId) -> &ClassRecord {
        &self.classes[id.0 as usize]
    }

    #[inline]
    pub fn method(&self, id: MethodId) -> &MethodRecord {
        &self.methods[id.0 as usize]
    }

    #[inline]
    pub fn field(&self, id: FieldId) -> &FieldRecord {
        &self.fields[id.0 as usize]
    }

    #[inline]
    pub fn source(&self, id: SourceId) -> &SourceEntry {
        &self.sources[id.0 as usize]
    }

    #[inline]
    pub fn class_name(&self, id: ClassId) -> &str {
        self.strings.get(self.classes[id.0 as usize].name)
    }

    #[inline]
    pub fn method_name(&self, id: MethodId) -> &str {
        self.strings.get(self.methods[id.0 as usize].name)
    }

    #[inline]
    pub fn method_desc(&self, id: MethodId) -> &str {
        self.strings.get(self.methods[id.0 as usize].desc)
    }

    #[inline]
    pub fn field_name(&self, id: FieldId) -> &str {
        self.strings.get(self.fields[id.0 as usize].name)
    }

    #[inline]
    pub fn field_desc(&self, id: FieldId) -> &str {
        self.strings.get(self.fields[id.0 as usize].desc)
    }

    /// Exact `O(log C)` lookup of a class by JVM internal name (e.g. `java/lang/String`).
    pub fn lookup_class(&self, internal_name: &str) -> Option<ClassId> {
        self.classes
            .binary_search_by(|c| self.strings.get(c.name).cmp(internal_name))
            .ok()
            .map(|idx| ClassId(idx as u32))
    }

    /// Exact `O(log M_class)` lookup of a method on a specific `ClassId`.
    pub fn lookup_method(&self, owner: ClassId, name: &str, desc: &str) -> Option<MethodId> {
        let slice = self.class_methods.slice(owner.0);
        slice
            .binary_search_by(|&mid| {
                let m = self.method(mid);
                self.str(m.name)
                    .cmp(name)
                    .then_with(|| self.str(m.desc).cmp(desc))
            })
            .ok()
            .map(|pos| slice[pos])
    }

    /// Exact lookup of a field on a specific `ClassId` by name (first match if descriptor omitted).
    pub fn lookup_field(&self, owner: ClassId, name: &str, desc: Option<&str>) -> Option<FieldId> {
        let slice = self.class_fields.slice(owner.0);
        if let Some(d) = desc {
            slice
                .binary_search_by(|&fid| {
                    let f = self.field(fid);
                    self.str(f.name)
                        .cmp(name)
                        .then_with(|| self.str(f.desc).cmp(d))
                })
                .ok()
                .map(|pos| slice[pos])
        } else {
            let start = slice.partition_point(|&fid| self.str(self.field(fid).name) < name);
            slice
                .get(start)
                .copied()
                .filter(|&fid| self.str(self.field(fid).name) == name)
        }
    }

    /// Compute summary statistics of this index.
    pub fn stats(&self) -> IndexStats {
        let defined_classes = self.classes.iter().filter(|c| c.is_defined()).count();
        let instantiated_classes = self
            .classes
            .iter()
            .filter(|c| c.is_instantiated())
            .count();
        let defined_methods = self.methods.iter().filter(|m| m.is_defined()).count();
        let defined_fields = self.fields.iter().filter(|f| f.is_defined()).count();
        IndexStats {
            sources: self.sources.len(),
            defined_classes,
            total_classes: self.classes.len(),
            instantiated_classes,
            defined_methods,
            total_methods: self.methods.len(),
            defined_fields,
            total_fields: self.fields.len(),
            call_edges: self.call_out.edge_count(),
            field_ref_edges: self.field_refs.edge_count(),
            annotation_usages: self.ann_usages.edge_count(),
            type_ref_edges: self.type_refs.edge_count(),
            strings: self.strings.len(),
            string_bytes: self.strings.bytes.len(),
        }
    }
}
