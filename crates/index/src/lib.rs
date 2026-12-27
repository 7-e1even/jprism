//! Pure-Rust bytecode structural navigation & call-graph index (`.jidx`).
//!
//! Built with Arena + `u32` handles + flat CSR adjacency arrays (zero `Rc`/`RefCell`/`Arc`/`Mutex`,
//! zero external DB, zero full-text search index — stays cleanly decoupled from `rg`).

pub mod codec;
pub mod error;
pub mod model;
pub mod query;
pub mod resolve;
pub mod scan;

pub use codec::{JIDX_MAGIC, JIDX_VERSION};
pub use error::{IndexError, Result};
pub use model::{
    AnnItem, AnnTargetKind, AnnUsage, CallKind, ClassId, ClassRecord, Csr, FieldId, FieldRecord,
    Index, IndexStats, MethodId, MethodRecord, PackedAnnTarget, PackedCallEdge, PackedFieldRef,
    SourceEntry, SourceId, SourceKind, StrId, StringPool, TypeRef, INVALID_ID,
};
pub use query::{
    query_annotation_refs, query_callees, query_callers, query_class_refs, query_field_refs,
    query_find, query_hierarchy, query_outline, query_paths, CallHit, CallPath, CallQueryResult,
    ClassOutline, DispatchMode, FindHit, FindKind, FindResult, HierarchyNode, HierarchyResult,
    OutlineAnnotation, OutlineField, OutlineMethod, PathQueryResult, PathStep, RefHit, RefsResult,
};
pub use resolve::{
    format_field_display, format_java_class, format_method_desc, format_method_display,
    format_method_params, format_method_raw, format_method_return, format_type_desc, glob_match,
    resolve_class, resolve_field, resolve_method, simple_class_name, ResolveClassResult,
    ResolveFieldResult, ResolveMethodResult,
};
pub use scan::{
    build_index, extract_class_bundle_bytes, BuildOptions, BuildReport, IndexBuilder,
};
