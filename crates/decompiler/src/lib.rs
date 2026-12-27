//! Arena-backed SSA IR, type inference, structured CFG recovery, and Java source emitter.
//!
//! Pipeline:
//! `jprism-classfile` bytecode → Stack-to-SSA Lifter (w/ StackMapTable + jsr/ret) →
//! Type Inference & Cross-Class Resolver → Syntax Sugar & Order-Preserving De-SSA →
//! Structured CFG (`if`/`else`/`while`/`do-while`/`for`/`switch`/`try-catch`/`synchronized`) →
//! Java source generation (with fail-closed method stubs and diagnostics).

pub mod cfg;
pub mod descriptor;
pub mod emit;
pub mod error;
pub mod ir;
pub mod lifter;
pub mod resolver;
pub mod signature;
pub mod structure;
pub mod sugar;
pub mod types;

use jprism_classfile::attribute::Attribute;
use jprism_classfile::{ClassFile, MethodInfo};

use crate::emit::{emit_class_file_with_index, emit_selected_methods, group_class_bundles};
use crate::error::Result;
use crate::ir::MethodIr;
use crate::lifter::lift_method;
use crate::resolver::ClassIndex;
use crate::structure::structure_cfg;
use crate::sugar::run_sugar_and_dessa_with_index;
use crate::types::infer_types_with_index;

pub use emit::{sanitized_java_rel_path, DecompileDiagnostic, DecompileOptions, DecompileResult};
pub use error::DecompileError;

/// Decompile only specific `(name, descriptor)` methods of a `ClassFile` (with optional inner classes).
pub fn decompile_methods_with_inners(
    cf: &ClassFile<'_>,
    inner_classes: &[&ClassFile<'_>],
    selected: &[(String, String)],
    opts: &DecompileOptions,
) -> Result<DecompileResult> {
    emit_selected_methods(cf, inner_classes, selected, opts)
}

/// Decompile a single `.class` file into Java source code.
pub fn decompile_class(cf: &ClassFile<'_>) -> Result<String> {
    let index = ClassIndex::from_class_files(std::slice::from_ref(cf));
    Ok(emit_class_file_with_index(cf, &[], &index, &DecompileOptions::default())?.source)
}

/// Decompile a single `.class` file with full options & diagnostic/stub reporting.
pub fn decompile_class_with_options(
    cf: &ClassFile<'_>,
    opts: &DecompileOptions,
) -> Result<DecompileResult> {
    let index = ClassIndex::from_class_files(std::slice::from_ref(cf));
    emit_class_file_with_index(cf, &[], &index, opts)
}

/// Decompile a single `.class` file along with any nested inner classes into one `.java` compilation unit.
pub fn decompile_class_with_inners(
    cf: &ClassFile<'_>,
    inner_classes: &[&ClassFile<'_>],
    opts: &DecompileOptions,
) -> Result<String> {
    let mut all_refs = Vec::with_capacity(1 + inner_classes.len());
    all_refs.push(cf);
    all_refs.extend(inner_classes.iter().copied());
    let index = ClassIndex::from_class_file_refs(&all_refs);
    Ok(emit_class_file_with_index(cf, inner_classes, &index, opts)?.source)
}

/// Decompile a batch of `.class` files, building a cross-class `ClassIndex` and automatically
/// nesting inner classes inside their enclosing top-level `.java` compilation units.
pub fn decompile_bundle(
    classes: &[ClassFile<'_>],
    opts: &DecompileOptions,
) -> Result<Vec<(String, String)>> {
    let detailed = decompile_bundle_detailed(classes, opts)?;
    Ok(detailed
        .into_iter()
        .map(|(name, res)| (name, res.source))
        .collect())
}

/// Detailed bundle decompilation returning per-unit `DecompileResult` (source + stubs + diagnostics).
pub fn decompile_bundle_detailed(
    classes: &[ClassFile<'_>],
    opts: &DecompileOptions,
) -> Result<Vec<(String, DecompileResult)>> {
    decompile_bundle_parallel(classes, opts, 1)
}

/// Parallel, deterministic, lock-free bundle decompilation using `std::thread::scope` + `AtomicUsize`.
/// Zero `Arc`/`Mutex` required because `ClassFile`, `ClassIndex`, and `DecompileOptions` are pure `Sync`.
pub fn decompile_bundle_parallel(
    classes: &[ClassFile<'_>],
    opts: &DecompileOptions,
    jobs: usize,
) -> Result<Vec<(String, DecompileResult)>> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let index = ClassIndex::from_class_files(classes);
    let bundles = group_class_bundles(classes);
    let total = bundles.len();

    let workers = jobs.max(1).min(total.max(1));
    if workers <= 1 || total <= 2 {
        let mut out = Vec::with_capacity(total);
        for (top, inners) in bundles {
            let name = top.this_class_name()?.into_owned();
            let res = emit_class_file_with_index(top, &inners, &index, opts)?;
            out.push((name, res));
        }
        return Ok(out);
    }

    let next_idx = AtomicUsize::new(0);
    let index_ref = &index;
    let bundles_ref = &bundles;

    let per_worker: Vec<Vec<(usize, Result<(String, DecompileResult)>)>> =
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let h = std::thread::Builder::new()
                    .stack_size(16 * 1024 * 1024)
                    .spawn_scoped(s, || {
                        let mut local = Vec::new();
                        loop {
                            let i = next_idx.fetch_add(1, Ordering::Relaxed);
                            if i >= total {
                                break;
                            }
                            let (top, ref inners) = bundles_ref[i];
                            let item = (|| -> Result<(String, DecompileResult)> {
                                let name = top.this_class_name()?.into_owned();
                                let res = emit_class_file_with_index(top, inners, index_ref, opts)?;
                                Ok((name, res))
                            })();
                            local.push((i, item));
                        }
                        local
                    })
                    .expect("failed to spawn decompiler worker thread");
                handles.push(h);
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("decompiler worker thread panicked"))
                .collect()
        });

    let mut indexed: Vec<(usize, (String, DecompileResult))> = Vec::with_capacity(total);
    for chunk in per_worker {
        for (i, item) in chunk {
            indexed.push((i, item?));
        }
    }
    indexed.sort_by_key(|(i, _)| *i);
    Ok(indexed.into_iter().map(|(_, v)| v).collect())
}

/// Run the full SSA + type inference + sugar + structured CFG pipeline on a single method,
/// returning the Arena-backed `MethodIr` (useful for inspection and unit testing).
pub fn decompile_method_ir(cf: &ClassFile<'_>, method: &MethodInfo<'_>) -> Result<Option<MethodIr>> {
    let Some(code) = method.attributes.iter().find_map(|a| match a {
        Attribute::Code(c) => Some(c),
        _ => None,
    }) else {
        return Ok(None);
    };
    let index = ClassIndex::from_class_files(std::slice::from_ref(cf));
    let mut ir = lift_method(cf, method, code)?;
    infer_types_with_index(&mut ir, &index);
    run_sugar_and_dessa_with_index(&mut ir, &index);
    structure_cfg(&mut ir);
    Ok(Some(ir))
}
