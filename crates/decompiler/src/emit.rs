//! Java source code emitter from Arena-backed `MethodIr` + `ClassFile` metadata.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;

use jprism_classfile::attribute::{Annotation, Attribute, ElementValue, ModuleAttribute};
use jprism_classfile::cp::CpEntry;
use jprism_classfile::flags::{ClassFlags, FieldFlags, MethodFlags};
use jprism_classfile::{ClassFile, FieldInfo, MethodInfo};

use crate::descriptor::{parse_field_descriptor, parse_method_descriptor, split_package_and_name, JType};
use crate::error::Result;
use crate::ir::{
    BinOp, InvokeKind, Literal, LoopKind, MethodIr, Region, RegionId, ResolvedIndy, Stmt, StmtId,
    SwitchCaseKey, SwitchCaseRegion, SwitchLabel, Terminator, UnaryOp, ValueId, ValueOp, VarId,
    VarKind,
};
use crate::lifter::lift_method;
use crate::resolver::ClassIndex;
use crate::signature::{
    format_class_type_sig, format_type_params, format_type_sig, parse_class_signature,
    parse_field_signature, parse_method_signature, ClassTypeSig, JavaTypeSig, TypeArg, TypeParam,
};
use crate::structure::structure_cfg;
use crate::sugar::{is_java_keyword, run_sugar_and_dessa_with_index};
use crate::types::infer_types_with_index;

/// Options controlling Java source code generation.
#[derive(Debug, Clone)]
pub struct DecompileOptions {
    /// Emit bytecode/IR debug comments above methods when true.
    pub emit_debug_comments: bool,
    /// When true, abort on the first failing method instead of emitting a compilable fail-closed stub.
    pub fail_fast: bool,
}

impl Default for DecompileOptions {
    fn default() -> Self {
        Self {
            emit_debug_comments: false,
            fail_fast: false,
        }
    }
}

/// Structured diagnostic emitted during decompilation (e.g. method stubbing).
#[derive(Debug, Clone)]
pub struct DecompileDiagnostic {
    pub class_name: String,
    pub method_name: String,
    pub message: String,
}

/// Result of decompiling a compilation unit, including fail-closed stub tracking.
#[derive(Debug, Clone)]
pub struct DecompileResult {
    pub source: String,
    pub stub_methods: Vec<String>,
    pub diagnostics: Vec<DecompileDiagnostic>,
}

/// Decompile a single parsed `ClassFile` (with optional nested inner `ClassFile`s) to Java source.
pub fn emit_class_file(
    cf: &ClassFile<'_>,
    inner_classes: &[&ClassFile<'_>],
    opts: &DecompileOptions,
) -> Result<String> {
    let mut all_refs: Vec<ClassFile<'_>> = Vec::new();
    let _ = &mut all_refs;
    let res = emit_class_file_with_index(cf, inner_classes, &ClassIndex::empty(), opts)?;
    Ok(res.source)
}

/// Decompile a compilation unit with a cross-class `ClassIndex` and full diagnostic reporting.
pub fn emit_class_file_with_index(
    cf: &ClassFile<'_>,
    inner_classes: &[&ClassFile<'_>],
    index: &ClassIndex,
    opts: &DecompileOptions,
) -> Result<DecompileResult> {
    // Special case: Java 9+ JPMS `module-info.class`
    if let Some(mod_attr) = cf.attributes.iter().find_map(|a| match a {
        Attribute::Module(m) => Some(m),
        _ => None,
    }) {
        let src = emit_module_info(cf, mod_attr)?;
        return Ok(DecompileResult {
            source: src,
            stub_methods: Vec::new(),
            diagnostics: Vec::new(),
        });
    }

    let this_name = cf.this_class_name()?.into_owned();
    let (pkg, _) = split_package_and_name(&this_name);

    let mut inner_map: HashMap<String, &ClassFile<'_>> = HashMap::new();
    for icf in inner_classes {
        if let Ok(iname) = icf.this_class_name() {
            inner_map.insert(iname.into_owned(), *icf);
        }
    }

    let inlineable_anons = build_inlineable_anons(cf, &inner_map, index);
    let (enum_switch_maps, synth_switchmap_holders) = build_enum_switch_maps(cf, &inner_map, index);
    let imports = build_import_table(cf, &inner_map, pkg.as_deref(), index);

    let mut body_out = String::new();
    let mut diagnostics = Vec::new();
    let mut stub_methods = Vec::new();
    let mut emitted_classes = HashSet::new();
    let ctx = EmitContext {
        current_package: pkg.clone(),
        top_level_internal: this_name,
        inner_map: &inner_map,
        inlineable_anons,
        enum_switch_maps,
        synth_switchmap_holders,
        imports,
        index,
        opts,
    };
    let empty_tvs = HashSet::new();
    ctx.emit_type_decl(
        cf,
        None,
        None,
        &empty_tvs,
        0,
        &mut body_out,
        false,
        &mut emitted_classes,
        &mut stub_methods,
        &mut diagnostics,
    )?;

    // Assemble final compilation unit: `package` + only actually-used sorted `import`s + body!
    let mut out = String::with_capacity(body_out.len() + 512);
    if let Some(ref p) = pkg {
        let _ = writeln!(out, "package {p};\n");
    }
    let used_imports = collect_used_imports(&ctx.imports, &body_out);
    if !used_imports.is_empty() {
        for fqn in &used_imports {
            let _ = writeln!(out, "import {fqn};");
        }
        out.push('\n');
    }
    out.push_str(&body_out);

    Ok(DecompileResult {
        source: out,
        stub_methods,
        diagnostics,
    })
}

/// Decompile only the selected `(name, descriptor)` methods of `cf` (with optional inner classes
/// for anonymous/lambda inlining), skipping all other methods for fast, token-frugal inspection.
pub fn emit_selected_methods(
    cf: &ClassFile<'_>,
    inner_classes: &[&ClassFile<'_>],
    selected: &[(String, String)],
    opts: &DecompileOptions,
) -> Result<DecompileResult> {
    let cp = &cf.constant_pool;
    let this_name = cf.this_class_name()?.into_owned();
    let (pkg, raw_simple) = split_package_and_name(&this_name);
    let simple_name = sanitize_type_ident(&raw_simple);

    let mut all_cfs: Vec<&ClassFile<'_>> = Vec::with_capacity(1 + inner_classes.len());
    all_cfs.push(cf);
    all_cfs.extend(inner_classes.iter().copied());
    let index = ClassIndex::from_class_file_refs(&all_cfs);

    let mut inner_map: HashMap<String, &ClassFile<'_>> = HashMap::new();
    for icf in inner_classes {
        if let Ok(iname) = icf.this_class_name() {
            inner_map.insert(iname.into_owned(), *icf);
        }
    }

    let inlineable_anons = build_inlineable_anons(cf, &inner_map, &index);
    let (enum_switch_maps, synth_switchmap_holders) = build_enum_switch_maps(cf, &inner_map, &index);
    let imports = build_import_table(cf, &inner_map, pkg.as_deref(), &index);

    let ctx = EmitContext {
        current_package: pkg.clone(),
        top_level_internal: this_name.clone(),
        inner_map: &inner_map,
        inlineable_anons,
        enum_switch_maps,
        synth_switchmap_holders,
        imports,
        index: &index,
        opts,
    };

    // Collect class-level generic type variables & field generic type signatures.
    let mut class_type_vars: HashSet<String> = HashSet::new();
    if let Some(sig) = cf.attributes.iter().find_map(|a| match *a {
        Attribute::Signature(idx) => cp.get_str(idx).ok(),
        _ => None,
    }) {
        if let Some(cs) = parse_class_signature(&sig) {
            for tp in &cs.type_params {
                class_type_vars.insert(tp.name.clone());
            }
        }
    }
    let mut field_type_sigs: HashMap<String, JavaTypeSig> = HashMap::new();
    for f in &cf.fields {
        let fsig = f.attributes.iter().find_map(|a| match *a {
            Attribute::Signature(idx) => cp.get_str(idx).ok(),
            _ => None,
        });
        if let (Ok(fname), Some(fsig)) = (cp.get_str(f.name_index), fsig) {
            if let Some(ts) = parse_field_signature(&fsig) {
                field_type_sigs.insert(fname.into_owned(), ts);
            }
        }
    }

    // Pre-lift synthetic lambda methods so lambdas inside selected methods inline cleanly.
    let mut lambda_irs: HashMap<(String, String), MethodIr> = HashMap::new();
    for m in &cf.methods {
        let Ok(mname) = cp.get_str(m.name_index) else {
            continue;
        };
        let Ok(mdesc) = cp.get_str(m.descriptor_index) else {
            continue;
        };
        if m.access_flags.contains(MethodFlags::SYNTHETIC)
            || mname.starts_with("lambda$")
            || mname.contains("$lambda")
        {
            if let Some(code) = find_code_attr(&m.attributes) {
                if let Ok(mut ir) = lift_method(cf, m, code) {
                    infer_types_with_index(&mut ir, &index);
                    run_sugar_and_dessa_with_index(&mut ir, &index);
                    structure_cfg(&mut ir);
                    lambda_irs.insert((mname.into_owned(), mdesc.into_owned()), ir);
                }
            }
        }
    }

    let is_interface = cf.access_flags.contains(ClassFlags::INTERFACE);
    let is_annotation = cf.access_flags.contains(ClassFlags::ANNOTATION);
    let is_enum = cf.access_flags.contains(ClassFlags::ENUM);
    let is_record = cf.attributes.iter().any(|a| matches!(a, Attribute::Record(_)));
    let enum_ctor_count = if is_enum {
        cf.methods
            .iter()
            .filter(|m| cp.get_str(m.name_index).ok().as_deref() == Some("<init>"))
            .count()
    } else {
        0
    };

    let want: HashSet<(&str, &str)> = selected
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_str()))
        .collect();

    let mut body_out = String::new();
    let mut stub_methods = Vec::new();
    let mut diagnostics = Vec::new();

    for m in &cf.methods {
        let Ok(mname) = cp.get_str(m.name_index) else {
            continue;
        };
        let Ok(mdesc) = cp.get_str(m.descriptor_index) else {
            continue;
        };
        if !want.contains(&(mname.as_ref(), mdesc.as_ref())) {
            continue;
        }
        if !body_out.is_empty() {
            body_out.push('\n');
        }
        ctx.emit_method(
            cf,
            m,
            &simple_name,
            None,
            &class_type_vars,
            &field_type_sigs,
            is_interface,
            is_annotation,
            is_enum,
            is_record,
            false,
            enum_ctor_count,
            false,
            &lambda_irs,
            0,
            &mut body_out,
            &mut stub_methods,
            &mut diagnostics,
        )?;
    }

    let mut out = String::with_capacity(body_out.len() + 256);
    if let Some(ref p) = pkg {
        let _ = writeln!(out, "package {p};");
    }
    let used_imports = collect_used_imports(&ctx.imports, &body_out);
    if !used_imports.is_empty() {
        for fqn in &used_imports {
            let _ = writeln!(out, "import {fqn};");
        }
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(&body_out);

    Ok(DecompileResult {
        source: out,
        stub_methods,
        diagnostics,
    })
}

fn emit_module_info(cf: &ClassFile<'_>, m: &ModuleAttribute) -> Result<String> {
    let cp = &cf.constant_pool;
    let mod_name = match cp.get(m.module_name_index) {
        Ok(CpEntry::Module { name_index }) => cp.get_str(*name_index)?.into_owned(),
        _ => "unnamed".to_string(),
    };
    let mut out = String::new();
    if (m.module_flags & 0x0020) != 0 {
        out.push_str("open ");
    }
    let _ = writeln!(out, "module {mod_name} {{");

    for req in &m.requires {
        if (req.requires_flags & 0x1000) != 0 || (req.requires_flags & 0x8000) != 0 {
            continue; // skip synthetic / mandated (`requires java.base`)
        }
        let rname = match cp.get(req.requires_index) {
            Ok(CpEntry::Module { name_index }) => cp.get_str(*name_index)?.into_owned(),
            _ => continue,
        };
        out.push_str("    requires ");
        if (req.requires_flags & 0x0020) != 0 {
            out.push_str("transitive ");
        }
        if (req.requires_flags & 0x0040) != 0 {
            out.push_str("static ");
        }
        let _ = writeln!(out, "{rname};");
    }

    for exp in &m.exports {
        let pname = match cp.get(exp.exports_index) {
            Ok(CpEntry::Package { name_index }) => cp.get_str(*name_index)?.replace('/', "."),
            _ => continue,
        };
        if exp.exports_to.is_empty() {
            let _ = writeln!(out, "    exports {pname};");
        } else {
            let targets: Vec<String> = exp
                .exports_to
                .iter()
                .filter_map(|&idx| match cp.get(idx).ok()? {
                    CpEntry::Module { name_index } => cp.get_str(*name_index).ok().map(|s| s.into_owned()),
                    _ => None,
                })
                .collect();
            let _ = writeln!(out, "    exports {pname} to {};", targets.join(", "));
        }
    }

    for op in &m.opens {
        let pname = match cp.get(op.opens_index) {
            Ok(CpEntry::Package { name_index }) => cp.get_str(*name_index)?.replace('/', "."),
            _ => continue,
        };
        if op.opens_to.is_empty() {
            let _ = writeln!(out, "    opens {pname};");
        } else {
            let targets: Vec<String> = op
                .opens_to
                .iter()
                .filter_map(|&idx| match cp.get(idx).ok()? {
                    CpEntry::Module { name_index } => cp.get_str(*name_index).ok().map(|s| s.into_owned()),
                    _ => None,
                })
                .collect();
            let _ = writeln!(out, "    opens {pname} to {};", targets.join(", "));
        }
    }

    for &u_idx in &m.uses {
        if let Ok(cname) = cp.get_class_name(u_idx) {
            let _ = writeln!(out, "    uses {};", cname.replace('/', ".").replace('$', "."));
        }
    }

    for prov in &m.provides {
        let Ok(svc) = cp.get_class_name(prov.provides_index) else {
            continue;
        };
        let impls: Vec<String> = prov
            .provides_with
            .iter()
            .filter_map(|&idx| cp.get_class_name(idx).ok().map(|s| s.replace('/', ".").replace('$', ".")))
            .collect();
        if !impls.is_empty() {
            let _ = writeln!(
                out,
                "    provides {} with {};",
                svc.replace('/', ".").replace('$', "."),
                impls.join(", ")
            );
        }
    }

    out.push_str("}\n");
    Ok(out)
}

#[derive(Debug, Clone)]
enum AnonSuperArg {
    Param(usize),
    Literal(Literal),
}

#[derive(Debug)]
struct AnonClassPlan {
    /// Superclass or single interface internal name to instantiate after `new `.
    super_type: String,
    /// Optional generic signature of `super_type` (e.g. `Comparator<EncryptionKey>`).
    super_type_sig: Option<ClassTypeSig>,
    ctor_param_count: usize,
    /// Synthetic captured field name (`this$0`, `val$...`) -> `(ctor_param_idx, is_this0)`.
    field_captures: HashMap<String, (usize, bool)>,
    /// Arguments forwarded to `super(...)`.
    super_args: Vec<(AnonSuperArg, JType)>,
    /// Optional structured instance-initializer IR when `<init>` has statements beyond
    /// `super(...)` and synthetic captures (e.g. double-brace `new HashMap<>() {{ put(...); }}`).
    init_ir: Option<MethodIr>,
}

#[derive(Debug, Clone)]
struct EnumSwitchTable {
    enum_class: String,
    case_to_const: HashMap<i32, String>,
}

struct EmitContext<'a, 'b> {
    current_package: Option<String>,
    top_level_internal: String,
    inner_map: &'b HashMap<String, &'b ClassFile<'a>>,
    inlineable_anons: HashMap<String, AnonClassPlan>,
    /// Pre-computed `(holder_internal, field_or_method_name) -> EnumSwitchTable` for javac `$SwitchMap$`
    /// & ECJ `$SWITCH_TABLE$`, PLUS `(enum_internal, "<ordinal>") -> EnumSwitchTable` for JDK 21+ same-CU `e.ordinal()` switches!
    enum_switch_maps: HashMap<(String, String), EnumSwitchTable>,
    /// Pure synthetic `$SwitchMap$` holder classes that can be omitted when unreferenced in output.
    synth_switchmap_holders: HashSet<String>,
    /// Unambiguous top-level external class internal name -> short simple name (e.g. `java/util/List` -> `List`).
    imports: HashMap<String, String>,
    index: &'b ClassIndex,
    opts: &'b DecompileOptions,
}

impl<'a, 'b> EmitContext<'a, 'b> {
    #[allow(clippy::too_many_arguments)]
    fn emit_type_decl(
        &self,
        cf: &ClassFile<'a>,
        inner_meta: Option<(String, u16)>,
        enclosing_simple: Option<&str>,
        outer_type_vars: &HashSet<String>,
        indent: usize,
        out: &mut String,
        parent_is_sealed: bool,
        emitted_classes: &mut HashSet<String>,
        stub_methods: &mut Vec<String>,
        diagnostics: &mut Vec<DecompileDiagnostic>,
    ) -> Result<()> {
        let cp = &cf.constant_pool;
        let full_name = cf.this_class_name()?.into_owned();
        emitted_classes.insert(full_name.clone());
        let raw_simple_name = match &inner_meta {
            Some((name, _)) => name.clone(),
            // Top-level compilation unit: keep `$` intact when an inner class is decompiled standalone
            // so the declared class name matches the emitted `.java` filename (JLS §7.6).
            None => full_name.rsplit('/').next().unwrap_or(&full_name).to_string(),
        };
        let simple_name = sanitize_type_ident(&raw_simple_name);

        let is_annotation = cf.access_flags.contains(ClassFlags::ANNOTATION);
        let is_interface = cf.access_flags.contains(ClassFlags::INTERFACE);
        let is_enum = cf.access_flags.contains(ClassFlags::ENUM);
        let record_components = cf.attributes.iter().find_map(|a| match a {
            Attribute::Record(comps) => Some(comps.as_slice()),
            _ => None,
        });
        let is_record = record_components.is_some()
            && cf.super_class_name().as_deref() == Some("java/lang/Record");
        let permitted_subclasses: Vec<String> = cf
            .attributes
            .iter()
            .find_map(|a| match a {
                Attribute::PermittedSubclasses(list) => Some(
                    list.iter()
                        .filter_map(|&idx| cp.get_class_name(idx).ok().map(|s| s.into_owned()))
                        .collect::<Vec<_>>(),
                ),
                _ => None,
            })
            .unwrap_or_default();
        // JLS §8.9: enums with constant-specific class bodies have PermittedSubclasses in bytecode,
        // but Java source syntax forbids `sealed` and `permits` on `enum` declarations!
        let is_sealed = !is_enum && !permitted_subclasses.is_empty();

        // Check whether this is a non-static inner class with synthetic `this$0`/`this$1`...
        let has_this0_field = cf.fields.iter().any(|f| {
            f.access_flags.contains(FieldFlags::SYNTHETIC)
                && cp
                    .get_str(f.name_index)
                    .ok()
                    .map_or(false, |s| is_synth_outer_this_field(&s))
        });
        let is_non_static_inner = inner_meta.as_ref().map_or(false, |&(_, flags)| {
            (flags & 0x0008) == 0 && !is_interface && !is_enum && !is_record
        }) && (has_this0_field || self.index.non_static_enclosing(&full_name).is_some());

        // Non-static inner classes inherit their enclosing class's in-scope type variables (JLS §8.1.3).
        let inherited_tvs: HashSet<String> = if is_non_static_inner {
            outer_type_vars.clone()
        } else {
            HashSet::new()
        };

        // Parse optional ClassSignature for generic type params + `extends`/`implements`
        // (e.g. `class Box<T extends Comparable<T>> implements Iterable<T>`).
        let class_sig = if !is_enum && !is_annotation {
            cf.attributes
                .iter()
                .find_map(|a| match *a {
                    Attribute::Signature(idx) => cp.get_str(idx).ok().map(|s| s.into_owned()),
                    _ => None,
                })
                .and_then(|s| parse_class_signature(&s))
                .filter(|cs| {
                    let mut declared: HashSet<&str> =
                        inherited_tvs.iter().map(|s| s.as_str()).collect();
                    for tp in &cs.type_params {
                        declared.insert(tp.name.as_str());
                    }
                    let mut ok = type_params_use_only(&cs.type_params, &declared)
                        && class_type_sig_uses_only(&cs.super_class, &declared);
                    for iface in &cs.interfaces {
                        if !class_type_sig_uses_only(iface, &declared) {
                            ok = false;
                        }
                    }
                    ok
                })
        } else {
            None
        };

        let mut class_type_vars: HashSet<String> = inherited_tvs;
        if let Some(ref cs) = class_sig {
            for tp in &cs.type_params {
                class_type_vars.insert(tp.name.clone());
            }
        }

        // Emit class-level annotations
        self.emit_annotations(cf, &cf.attributes, indent, out)?;

        // Modifiers
        push_indent(out, indent);
        let flags_bits = inner_meta
            .as_ref()
            .map(|&(_, flags)| flags)
            .unwrap_or(cf.access_flags.0);
        if (flags_bits & 0x0001) != 0 {
            out.push_str("public ");
        } else if (flags_bits & 0x0002) != 0 {
            out.push_str("private ");
        } else if (flags_bits & 0x0004) != 0 {
            out.push_str("protected ");
        }
        if inner_meta.is_some()
            && (flags_bits & 0x0008) != 0
            && !is_interface
            && !is_enum
            && !is_record
        {
            out.push_str("static ");
        }
        // Check whether this class/interface directly extends or implements a `sealed` supertype
        // (across sibling files via `ClassIndex`, not just syntactic lexical nesting!).
        let direct_super_is_sealed = cf
            .super_class_name()
            .as_deref()
            .map_or(false, |s| self.index.is_sealed(s))
            || cf.interfaces.iter().any(|&idx| {
                cp.get_class_name(idx)
                    .ok()
                    .map_or(false, |s| self.index.is_sealed(&s))
            });
        let _ = parent_is_sealed;
        if is_sealed {
            out.push_str("sealed ");
        } else if direct_super_is_sealed
            && !is_record
            && !is_enum
            && !is_annotation
            && (is_interface || (flags_bits & ClassFlags::FINAL) == 0)
        {
            out.push_str("non-sealed ");
        }
        if !is_interface && !is_enum && !is_record {
            if (flags_bits & ClassFlags::ABSTRACT) != 0 {
                out.push_str("abstract ");
            }
            if (flags_bits & ClassFlags::FINAL) != 0 {
                out.push_str("final ");
            }
        }

        let tp = class_sig
            .as_ref()
            .map(|cs| format_type_params(&cs.type_params, &|s| self.format_class_ref(s)))
            .unwrap_or_default();

        // Kind keyword + name
        if is_annotation {
            let _ = write!(out, "@interface {simple_name}");
        } else if is_interface {
            let _ = write!(out, "interface {simple_name}{tp}");
        } else if is_enum {
            let _ = write!(out, "enum {simple_name}");
        } else if is_record {
            let class_tv_refs: HashSet<&str> = class_type_vars.iter().map(|s| s.as_str()).collect();
            let _ = write!(out, "record {simple_name}{tp}(");
            if let Some(comps) = record_components {
                for (i, comp) in comps.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let cty_str = comp
                        .attributes
                        .iter()
                        .find_map(|a| match *a {
                            Attribute::Signature(idx) => cp.get_str(idx).ok(),
                            _ => None,
                        })
                        .and_then(|sig| parse_field_signature(&sig))
                        .filter(|fs| type_sig_uses_only(fs, &class_tv_refs))
                        .map(|fs| format_type_sig(&fs, &|s| self.format_class_ref(s)));
                    let ty_rendered = match cty_str {
                        Some(s) => s,
                        None => {
                            let cdesc = cp.get_str(comp.descriptor_index)?;
                            let cty = parse_field_descriptor(&cdesc)?;
                            self.format_type(&cty)
                        }
                    };
                    let cname = sanitize_member_ident(&cp.get_str(comp.name_index)?);
                    let _ = write!(out, "{ty_rendered} {cname}");
                }
            }
            out.push(')');
        } else {
            let _ = write!(out, "class {simple_name}{tp}");
        }

        // extends clause
        if !is_interface && !is_enum && !is_record && !is_annotation {
            if let Some(ref cs) = class_sig {
                if cs.super_class.base_internal != "java/lang/Object" {
                    let _ = write!(
                        out,
                        " extends {}",
                        format_class_type_sig(&cs.super_class, &|s| self.format_class_ref(s))
                    );
                }
            } else if let Some(sup) = cf.super_class_name() {
                if sup != "java/lang/Object" {
                    let _ = write!(out, " extends {}", self.format_class_ref(&sup));
                }
            }
        }

        // implements / interface extends clause
        if !is_annotation && !cf.interfaces.is_empty() {
            let ifaces: Vec<String> = if let Some(ref cs) = class_sig {
                if cs.interfaces.len() == cf.interfaces.len() {
                    cs.interfaces
                        .iter()
                        .map(|it| format_class_type_sig(it, &|s| self.format_class_ref(s)))
                        .collect()
                } else {
                    cf.interfaces
                        .iter()
                        .filter_map(|&idx| cp.get_class_name(idx).ok())
                        .map(|s| self.format_class_ref(&s))
                        .collect()
                }
            } else {
                cf.interfaces
                    .iter()
                    .filter_map(|&idx| cp.get_class_name(idx).ok())
                    .map(|s| self.format_class_ref(&s))
                    .collect()
            };
            if !ifaces.is_empty() {
                let kw = if is_interface { "extends" } else { "implements" };
                let _ = write!(out, " {kw} {}", ifaces.join(", "));
            }
        }

        // permits clause (never on enums)
        if is_sealed && !permitted_subclasses.is_empty() {
            let list: Vec<String> = permitted_subclasses
                .iter()
                .map(|s| self.format_class_ref(s))
                .collect();
            let _ = write!(out, " permits {}", list.join(", "));
        }

        out.push_str(" {\n");

        // Pre-decompile synthetic lambda methods (including Kotlin `$lambda` methods) in this class.
        let mut lambda_irs: HashMap<(String, String), MethodIr> = HashMap::new();
        for m in &cf.methods {
            let mname = cp.get_str(m.name_index)?.into_owned();
            let mdesc = cp.get_str(m.descriptor_index)?.into_owned();
            if m.access_flags.contains(MethodFlags::SYNTHETIC)
                || mname.starts_with("lambda$")
                || mname.contains("$lambda")
            {
                if let Some(code) = find_code_attr(&m.attributes) {
                    if let Ok(mut ir) = lift_method(cf, m, code) {
                        infer_types_with_index(&mut ir, self.index);
                        run_sugar_and_dessa_with_index(&mut ir, self.index);
                        structure_cfg(&mut ir);
                        lambda_irs.insert((mname, mdesc), ir);
                    }
                }
            }
        }

        // Record component names (their private final fields and canonical accessors are implicit in Java records).
        let record_comp_names: HashSet<String> = record_components
            .map(|comps| {
                comps
                    .iter()
                    .filter_map(|c| cp.get_str(c.name_index).ok().map(|s| s.into_owned()))
                    .collect()
            })
            .unwrap_or_default();

        // For interfaces, extract static field initializers from `<clinit>` because Java forbids `static {}` in interfaces!
        let interface_field_inits = if is_interface {
            self.extract_interface_clinit_inits(cf, &full_name, &lambda_irs)
        } else {
            HashMap::new()
        };

        // Enum constants extraction (if enum)
        let mut enum_const_names: Vec<String> = Vec::new();
        let mut inlined_enum_subclasses: HashSet<String> = HashSet::new();
        if is_enum {
            for f in &cf.fields {
                if f.access_flags.contains(FieldFlags::ENUM) {
                    enum_const_names.push(cp.get_str(f.name_index)?.into_owned());
                }
            }
            if !enum_const_names.is_empty() {
                let enum_inits = self.extract_enum_const_args(cf, &full_name, &enum_const_names);
                push_indent(out, indent + 1);
                for (i, cname) in enum_const_names.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&sanitize_member_ident(cname));
                    if let Some((args_str, subclass_opt)) = enum_inits.get(cname) {
                        if !args_str.is_empty() {
                            let _ = write!(out, "({args_str})");
                        }
                        if let Some(sub_name) = subclass_opt {
                            if let Some(&sub_cf) = self.inner_map.get(sub_name.as_str()) {
                                inlined_enum_subclasses.insert(sub_name.clone());
                                out.push_str(" {\n");
                                self.emit_anonymous_body_members(
                                    sub_cf,
                                    indent + 2,
                                    out,
                                    stub_methods,
                                    diagnostics,
                                )?;
                                push_indent(out, indent + 1);
                                out.push('}');
                            }
                        }
                    }
                }
                out.push_str(";\n\n");
            } else {
                // Empty enum with fields/methods MUST start with a semicolon `;` (JLS §8.9.1)!
                push_indent(out, indent + 1);
                out.push_str(";\n\n");
            }
        }

        let has_clinit = cf
            .methods
            .iter()
            .any(|m| cp.get_str(m.name_index).ok().as_deref() == Some("<clinit>"));

        let class_tv_refs: HashSet<&str> = class_type_vars.iter().map(|s| s.as_str()).collect();
        let empty_tv_refs: HashSet<&str> = HashSet::new();
        let mut field_type_sigs: HashMap<String, JavaTypeSig> = HashMap::new();

        // Emit fields
        let mut emitted_any_field = false;
        for f in &cf.fields {
            if f.access_flags.contains(FieldFlags::ENUM) {
                continue;
            }
            let fname = cp.get_str(f.name_index)?;
            let is_synth = f.access_flags.contains(FieldFlags::SYNTHETIC);
            if is_enum && (fname == "$VALUES" || fname == "ENUM$VALUES") {
                continue;
            }
            if is_non_static_inner && is_synth_outer_this_field(&fname) {
                continue;
            }
            // Keep `$assertionsDisabled` (needed by Java `assert` statements!), `$SwitchMap$*`
            // (synthetic enum-switch tables), and synthetic captured fields (`val$...`, `this$0`
            // on non-inlined anonymous/local classes) so references inside method bodies compile.
            if is_synth
                && fname != "$assertionsDisabled"
                && !fname.starts_with("val$")
                && !fname.starts_with("this$")
                && !fname.starts_with("$SwitchMap$")
            {
                continue;
            }
            if is_record
                && !f.access_flags.contains(FieldFlags::STATIC)
                && record_comp_names.contains(fname.as_ref())
            {
                continue;
            }
            let synth_assert_init = if fname == "$assertionsDisabled" && !has_clinit && !is_interface {
                Some(format!("!{simple_name}.class.desiredAssertionStatus()"))
            } else {
                None
            };
            let fallback_init = interface_field_inits
                .get(fname.as_ref())
                .map(|s| s.as_str())
                .or(synth_assert_init.as_deref());
            let visible_tvs = if f.access_flags.contains(FieldFlags::STATIC) || is_interface {
                &empty_tv_refs
            } else {
                &class_tv_refs
            };
            let field_sig = f
                .attributes
                .iter()
                .find_map(|a| match *a {
                    Attribute::Signature(idx) => cp.get_str(idx).ok(),
                    _ => None,
                })
                .and_then(|s| parse_field_signature(&s))
                .filter(|fs| type_sig_uses_only(fs, visible_tvs));
            if let Some(ref fs) = field_sig {
                field_type_sigs.insert(fname.to_string(), fs.clone());
            }
            self.emit_field(cf, f, is_interface, fallback_init, field_sig.as_ref(), indent + 1, out)?;
            emitted_any_field = true;
        }
        if emitted_any_field {
            out.push('\n');
        }

        // Deduplicate methods by `(name, param_descriptors)` to avoid covariant/bridge erased clashes!
        let mut seen_method_sigs: HashSet<(String, Vec<JType>)> = HashSet::new();
        let has_inlined_enum_bodies = !inlined_enum_subclasses.is_empty();
        let enum_ctor_count = if is_enum {
            cf.methods
                .iter()
                .filter(|m| {
                    !m.access_flags.contains(MethodFlags::SYNTHETIC)
                        && !m.access_flags.contains(MethodFlags::BRIDGE)
                        && cp.get_str(m.name_index).ok().as_deref() == Some("<init>")
                })
                .count()
        } else {
            0
        };

        // Emit methods
        for m in &cf.methods {
            let mname = cp.get_str(m.name_index)?;
            let mdesc = cp.get_str(m.descriptor_index)?;

            if m.access_flags.contains(MethodFlags::BRIDGE) {
                continue;
            }
            if m.access_flags.contains(MethodFlags::SYNTHETIC) {
                // Keep synthetic `access$...` bridge helpers (used by JDK 8 inner classes),
                // skip synthetic lambdas, `$values`, `$jacocoInit`, `$deserializeLambda$`.
                if !mname.starts_with("access$") {
                    continue;
                }
            }

            // Skip Kotlin `$lambda` methods that were inlined into lambdas
            if mname.contains("$lambda") {
                continue;
            }
            // Skip `<clinit>` in interfaces (already hoisted into field initializers!)
            if is_interface && mname == "<clinit>" {
                continue;
            }
            // Skip enum compiler-generated boilerplate
            if is_enum
                && (mname == "values"
                    || mname == "$values"
                    || (mname == "valueOf" && mdesc.starts_with("(Ljava/lang/String;)")))
            {
                continue;
            }
            // Skip record compiler-generated boilerplate
            if is_record
                && self.should_skip_record_method(cf, m, &mname, &mdesc, &record_comp_names)
            {
                continue;
            }
            if let Ok(md) = parse_method_descriptor(&mdesc) {
                if mname != "<clinit>" && !seen_method_sigs.insert((mname.to_string(), md.params)) {
                    continue;
                }
            }

            self.emit_method(
                cf,
                m,
                &simple_name,
                if is_non_static_inner { enclosing_simple } else { None },
                &class_type_vars,
                &field_type_sigs,
                is_interface,
                is_annotation,
                is_enum,
                is_record,
                has_inlined_enum_bodies,
                enum_ctor_count,
                is_non_static_inner,
                &lambda_irs,
                indent + 1,
                out,
                stub_methods,
                diagnostics,
            )?;
        }

        // Emit nested named inner classes belonging directly to `full_name`
        let direct_inners = self.find_direct_inners(cf, &full_name);
        for (inner_cf, iname, iflags) in direct_inners {
            let inner_full = inner_cf.this_class_name().map(|s| s.into_owned()).unwrap_or_default();
            if inlined_enum_subclasses.contains(&inner_full)
                || self.inlineable_anons.contains_key(&inner_full)
                || emitted_classes.contains(&inner_full)
            {
                continue;
            }
            out.push('\n');
            self.emit_type_decl(
                inner_cf,
                Some((iname, iflags)),
                Some(&simple_name),
                &class_type_vars,
                indent + 1,
                out,
                is_sealed,
                emitted_classes,
                stub_methods,
                diagnostics,
            )?;
        }

        // At top-level compilation unit, emit any remaining non-inlined anonymous / local classes
        // from `inner_map` as `private static` nested classes so JEP 181 private-member accesses
        // into the outer NestHost compile cleanly! Emit synthetic `$SwitchMap$` holders LAST and
        // omit them whenever all their switches were cleanly restored to `switch (enumExpr)`.
        if inner_meta.is_none() {
            let mut extra_keys: Vec<String> = self.inner_map.keys().cloned().collect();
            extra_keys.sort();
            let mut deferred_holders: Vec<String> = Vec::new();
            for key in extra_keys {
                if emitted_classes.contains(&key)
                    || inlined_enum_subclasses.contains(&key)
                    || self.inlineable_anons.contains_key(&key)
                {
                    continue;
                }
                if self.synth_switchmap_holders.contains(&key) {
                    deferred_holders.push(key);
                    continue;
                }
                let icf = self.inner_map[&key];
                let raw_name = key.rsplit('/').next().unwrap_or(&key).to_string();
                let flags = (icf.access_flags.0 & !0x0007) | 0x0008; // package/static nested
                out.push('\n');
                self.emit_type_decl(
                    icf,
                    Some((raw_name, flags)),
                    Some(&simple_name),
                    &class_type_vars,
                    indent + 1,
                    out,
                    is_sealed,
                    emitted_classes,
                    stub_methods,
                    diagnostics,
                )?;
            }
            for key in deferred_holders {
                if emitted_classes.contains(&key) {
                    continue;
                }
                let raw_name = key.rsplit('/').next().unwrap_or(&key).to_string();
                let decl_name = sanitize_type_ident(&raw_name);
                // Only emit synthetic `$SwitchMap$` holder if a fallback reference to it survives in `out`!
                if !out.contains(&decl_name) {
                    continue;
                }
                let icf = self.inner_map[&key];
                let flags = (icf.access_flags.0 & !0x0007) | 0x0008;
                out.push('\n');
                self.emit_type_decl(
                    icf,
                    Some((raw_name, flags)),
                    Some(&simple_name),
                    &class_type_vars,
                    indent + 1,
                    out,
                    is_sealed,
                    emitted_classes,
                    stub_methods,
                    diagnostics,
                )?;
            }
        }

        push_indent(out, indent);
        out.push_str("}\n");
        Ok(())
    }

    fn find_direct_inners(
        &self,
        cf: &ClassFile<'a>,
        full_name: &str,
    ) -> Vec<(&'b ClassFile<'a>, String, u16)> {
        let cp = &cf.constant_pool;
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        // 1. Check `cf`'s own InnerClasses attribute (resolving strings against `cf`'s CP!)
        for attr in &cf.attributes {
            if let Attribute::InnerClasses(list) = attr {
                for &ii in list {
                    if ii.outer_class_info_index == 0 || ii.inner_name_index == 0 {
                        continue;
                    }
                    let Ok(outer_name) = cp.get_class_name(ii.outer_class_info_index) else {
                        continue;
                    };
                    if outer_name.as_ref() != full_name {
                        continue;
                    }
                    let Ok(inner_full) = cp.get_class_name(ii.inner_class_info_index) else {
                        continue;
                    };
                    let Ok(simple) = cp.get_str(ii.inner_name_index) else {
                        continue;
                    };
                    if inner_full.as_ref() == full_name || !seen.insert(inner_full.to_string()) {
                        continue;
                    }
                    if let Some(&icf) = self.inner_map.get(inner_full.as_ref()) {
                        out.push((icf, simple.into_owned(), ii.inner_class_access_flags));
                    }
                }
            }
        }

        // 2. Also check each inner class's own InnerClasses attribute in case outer omitted it
        let mut extra_keys: Vec<&String> = self.inner_map.keys().collect();
        extra_keys.sort();
        for key in extra_keys {
            if seen.contains(key) || key == full_name {
                continue;
            }
            let icf = self.inner_map[key];
            let icp = &icf.constant_pool;
            for attr in &icf.attributes {
                if let Attribute::InnerClasses(list) = attr {
                    for &ii in list {
                        if ii.outer_class_info_index == 0 || ii.inner_name_index == 0 {
                            continue;
                        }
                        let Ok(inner_full) = icp.get_class_name(ii.inner_class_info_index) else {
                            continue;
                        };
                        let Ok(outer_name) = icp.get_class_name(ii.outer_class_info_index) else {
                            continue;
                        };
                        if inner_full.as_ref() == key.as_str() && outer_name.as_ref() == full_name {
                            if let Ok(simple) = icp.get_str(ii.inner_name_index) {
                                if seen.insert(key.clone()) {
                                    out.push((icf, simple.into_owned(), ii.inner_class_access_flags));
                                }
                            }
                        }
                    }
                }
            }
        }

        out
    }

    fn should_skip_record_method(
        &self,
        cf: &ClassFile<'_>,
        m: &MethodInfo<'_>,
        mname: &str,
        mdesc: &str,
        comp_names: &HashSet<String>,
    ) -> bool {
        if mname == "<init>" {
            // Skip trivial canonical constructor that only assigns component fields
            if let Some(code) = find_code_attr(&m.attributes) {
                if let Ok(ir) = lift_method(cf, m, code) {
                    let only_super_and_puts = ir.blocks.len() == 1
                        && ir.blocks[0].stmts.iter().all(|&sid| match &ir.stmt(sid).stmt {
                            Stmt::SuperOrThisInit { is_super: true, args, .. } if args.is_empty() => true,
                            Stmt::PutField { name, .. } if comp_names.contains(name) => true,
                            Stmt::Nop => true,
                            _ => false,
                        });
                    if only_super_and_puts {
                        return true;
                    }
                }
            }
        }
        if comp_names.contains(mname) && mdesc.starts_with("()") {
            return true;
        }
        if matches!(mname, "equals" | "hashCode" | "toString") {
            // Check if method uses ObjectMethods.bootstrap invokedynamic
            if let Some(code) = find_code_attr(&m.attributes) {
                if code.code.contains(&0xBA) {
                    return true;
                }
            }
        }
        false
    }

    fn emit_anonymous_body_members(
        &self,
        sub_cf: &ClassFile<'a>,
        indent: usize,
        out: &mut String,
        stub_methods: &mut Vec<String>,
        diagnostics: &mut Vec<DecompileDiagnostic>,
    ) -> Result<()> {
        let cp = &sub_cf.constant_pool;
        let empty_lambdas = HashMap::new();
        let empty_tvs = HashSet::new();
        let empty_field_sigs = HashMap::new();
        for f in &sub_cf.fields {
            if f.access_flags.contains(FieldFlags::SYNTHETIC) {
                continue;
            }
            self.emit_field(sub_cf, f, false, None, None, indent, out)?;
        }
        for m in &sub_cf.methods {
            if m.access_flags.contains(MethodFlags::SYNTHETIC)
                || m.access_flags.contains(MethodFlags::BRIDGE)
            {
                continue;
            }
            let mname = cp.get_str(m.name_index)?;
            if mname == "<init>" || mname == "<clinit>" {
                continue;
            }
            self.emit_method(
                sub_cf,
                m,
                "",
                None,
                &empty_tvs,
                &empty_field_sigs,
                false,
                false,
                false,
                false,
                false,
                0,
                false,
                &empty_lambdas,
                indent,
                out,
                stub_methods,
                diagnostics,
            )?;
        }
        Ok(())
    }

    fn extract_interface_clinit_inits(
        &self,
        cf: &ClassFile<'_>,
        iface_name: &str,
        lambda_irs: &HashMap<(String, String), MethodIr>,
    ) -> HashMap<String, String> {
        let mut map = HashMap::new();
        let cp = &cf.constant_pool;
        let clinit = cf
            .methods
            .iter()
            .find(|m| cp.get_str(m.name_index).ok().as_deref() == Some("<clinit>"));
        let Some(clinit) = clinit else { return map };
        let Some(code) = find_code_attr(&clinit.attributes) else {
            return map;
        };
        let Ok(mut ir) = lift_method(cf, clinit, code) else {
            return map;
        };
        infer_types_with_index(&mut ir, self.index);
        run_sugar_and_dessa_with_index(&mut ir, self.index);
        let meth_emit = MethodEmitter::new(self, &ir, lambda_irs);
        for bb in &ir.blocks {
            for &sid in &bb.stmts {
                if let Stmt::PutStatic {
                    owner,
                    name,
                    field_type,
                    value,
                } = &ir.stmt(sid).stmt
                {
                    if owner == iface_name && !map.contains_key(name) {
                        // Only inline expressions that don't depend on hoisted local variables!
                        let mut used_vars = BTreeSet::new();
                        meth_emit.collect_value_vars(*value, &mut used_vars);
                        if used_vars.is_empty() {
                            let rhs = meth_emit.emit_coerced_expr(*value, field_type, 0);
                            map.insert(name.clone(), rhs);
                        }
                    }
                }
            }
        }
        map
    }

    fn extract_enum_const_args(
        &self,
        cf: &ClassFile<'_>,
        enum_class: &str,
        const_names: &[String],
    ) -> HashMap<String, (String, Option<String>)> {
        let mut map = HashMap::new();
        let cp = &cf.constant_pool;
        let clinit = cf.methods.iter().find(|m| {
            cp.get_str(m.name_index).ok().as_deref() == Some("<clinit>")
        });
        let Some(clinit) = clinit else { return map };
        let Some(code) = find_code_attr(&clinit.attributes) else {
            return map;
        };
        let Ok(mut ir) = lift_method(cf, clinit, code) else {
            return map;
        };
        infer_types_with_index(&mut ir, self.index);
        run_sugar_and_dessa_with_index(&mut ir, self.index);
        let empty_lambdas = HashMap::new();
        let meth_emit = MethodEmitter::new(self, &ir, &empty_lambdas);

        for bb in &ir.blocks {
            for &sid in &bb.stmts {
                if let Stmt::PutStatic {
                    owner, name, value, ..
                } = &ir.stmt(sid).stmt
                {
                    if owner == enum_class && const_names.contains(name) {
                        if let ValueOp::NewObject {
                            class_name,
                            args,
                            arg_types,
                        } = &ir.val(*value).op
                        {
                            let args_str = if args.len() > 2 {
                                let parts: Vec<String> = args[2..]
                                    .iter()
                                    .zip(arg_types[2..].iter())
                                    .map(|(&a, ty)| meth_emit.emit_coerced_arg(a, ty, true))
                                    .collect();
                                parts.join(", ")
                            } else {
                                String::new()
                            };
                            let sub_opt = if class_name != enum_class {
                                Some(class_name.clone())
                            } else {
                                None
                            };
                            map.insert(name.clone(), (args_str, sub_opt));
                        }
                    }
                }
            }
        }
        map
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_field(
        &self,
        cf: &ClassFile<'_>,
        f: &FieldInfo<'_>,
        in_interface: bool,
        clinit_init: Option<&str>,
        field_sig: Option<&JavaTypeSig>,
        indent: usize,
        out: &mut String,
    ) -> Result<()> {
        let cp = &cf.constant_pool;
        self.emit_annotations(cf, &f.attributes, indent, out)?;
        push_indent(out, indent);

        if !in_interface {
            if f.access_flags.contains(FieldFlags::PUBLIC) {
                out.push_str("public ");
            } else if f.access_flags.contains(FieldFlags::PRIVATE) {
                out.push_str("private ");
            } else if f.access_flags.contains(FieldFlags::PROTECTED) {
                out.push_str("protected ");
            }
            if f.access_flags.contains(FieldFlags::STATIC) {
                out.push_str("static ");
            }
            if f.access_flags.contains(FieldFlags::FINAL) {
                out.push_str("final ");
            }
            if f.access_flags.contains(FieldFlags::VOLATILE) {
                out.push_str("volatile ");
            }
            if f.access_flags.contains(FieldFlags::TRANSIENT) {
                out.push_str("transient ");
            }
        }

        let desc = cp.get_str(f.descriptor_index)?;
        let ty = parse_field_descriptor(&desc)?;
        let ty_str = match field_sig {
            Some(sig) => format_type_sig(sig, &|s| self.format_class_ref(s)),
            None => self.format_type(&ty),
        };
        let name = sanitize_member_ident(&cp.get_str(f.name_index)?);
        let _ = write!(out, "{ty_str} {name}");

        // Per JVMS §4.7.2, the JVM only initializes `static` fields from `ConstantValue`;
        // non-static `final` fields are always assigned inside `<init>`, so emitting `= lit`
        // on an instance field would double-assign a `final` field in recompiled Java!
        if f.access_flags.contains(FieldFlags::STATIC) {
            if let Some(cv_idx) = f.attributes.iter().find_map(|a| match *a {
                Attribute::ConstantValue(i) => Some(i),
                _ => None,
            }) {
                if let Some(lit) = self.format_cp_constant(cf, cv_idx, &ty) {
                    let _ = write!(out, " = {lit}");
                }
            } else if let Some(init_expr) = clinit_init {
                let _ = write!(out, " = {init_expr}");
            } else if in_interface {
                // JLS §9.3: interface fields are implicitly `public static final` and MUST have an initializer!
                let _ = write!(out, " = {}", ty.default_literal());
            }
        } else if let Some(init_expr) = clinit_init {
            let _ = write!(out, " = {init_expr}");
        } else if in_interface {
            let _ = write!(out, " = {}", ty.default_literal());
        }

        out.push_str(";\n");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_method(
        &self,
        cf: &ClassFile<'_>,
        m: &MethodInfo<'_>,
        simple_class_name: &str,
        enclosing_simple: Option<&str>,
        class_type_vars: &HashSet<String>,
        field_type_sigs: &HashMap<String, JavaTypeSig>,
        in_interface: bool,
        in_annotation: bool,
        in_enum: bool,
        in_record: bool,
        enum_has_inlined_bodies: bool,
        enum_ctor_count: usize,
        is_non_static_inner: bool,
        lambda_irs: &HashMap<(String, String), MethodIr>,
        indent: usize,
        out: &mut String,
        stub_methods: &mut Vec<String>,
        diagnostics: &mut Vec<DecompileDiagnostic>,
    ) -> Result<()> {
        let cp = &cf.constant_pool;
        let raw_mname = cp.get_str(m.name_index)?.into_owned();
        let mname = if raw_mname == "<init>" || raw_mname == "<clinit>" {
            raw_mname.clone()
        } else {
            sanitize_member_ident(&raw_mname)
        };
        let mdesc = cp.get_str(m.descriptor_index)?.into_owned();
        let md = parse_method_descriptor(&mdesc)?;
        let code_opt = find_code_attr(&m.attributes);

        // Lift & structure method body with fail-closed recovery on error!
        let mut failed_reason: Option<String> = None;
        let ir_opt = if let Some(code) = code_opt {
            match lift_method(cf, m, code) {
                Ok(mut ir) => {
                    infer_types_with_index(&mut ir, self.index);
                    run_sugar_and_dessa_with_index(&mut ir, self.index);
                    structure_cfg(&mut ir);
                    if let Some(msg) = ir.structure_error.take() {
                        let cls = cf.this_class_name().map(|s| s.into_owned()).unwrap_or_default();
                        if self.opts.fail_fast {
                            return Err(crate::error::DecompileError::Unsupported {
                                method: format!("{cls}.{raw_mname}{mdesc}"),
                                detail: msg,
                            });
                        }
                        stub_methods.push(format!("{cls}.{raw_mname}{mdesc}"));
                        diagnostics.push(DecompileDiagnostic {
                            class_name: cls,
                            method_name: format!("{raw_mname}{mdesc}"),
                            message: msg.clone(),
                        });
                        failed_reason = Some(msg);
                        None
                    } else {
                        Some(ir)
                    }
                }
                Err(e) => {
                    if self.opts.fail_fast {
                        return Err(e);
                    }
                    let cls = cf.this_class_name().map(|s| s.into_owned()).unwrap_or_default();
                    let msg = e.to_string();
                    stub_methods.push(format!("{cls}.{raw_mname}{mdesc}"));
                    diagnostics.push(DecompileDiagnostic {
                        class_name: cls,
                        method_name: format!("{raw_mname}{mdesc}"),
                        message: msg.clone(),
                    });
                    failed_reason = Some(msg);
                    None
                }
            }
        } else {
            None
        };

        // Static initializer `<clinit>`
        if mname == "<clinit>" {
            if let Some(reason) = failed_reason {
                push_indent(out, indent);
                let _ = writeln!(out, "static {{ /* jprism stub: {reason} */ }}\n");
                return Ok(());
            }
            let Some(mut ir) = ir_opt else {
                return Ok(());
            };
            if in_enum {
                strip_enum_clinit_stmts(cf, &mut ir, &cf.this_class_name()?);
            }
            let Some(root) = ir.root_region else {
                return Ok(());
            };
            if is_effectively_empty(&ir, root) {
                return Ok(());
            }
            push_indent(out, indent);
            out.push_str("static {\n");
            let mut emitter = MethodEmitter::new(self, &ir, lambda_irs);
            emitter.emit_method_body(root, false, indent + 1, out);
            push_indent(out, indent);
            out.push_str("}\n\n");
            return Ok(());
        }

        // Enum default constructor skip if empty AND it is the sole constructor
        if in_enum && mname == "<init>" && enum_ctor_count <= 1 {
            if let Some(ref ir) = ir_opt {
                if md.params.len() == 2 {
                    if let Some(root) = ir.root_region {
                        if is_only_super_init(ir, root) {
                            return Ok(());
                        }
                    }
                }
            }
        }

        self.emit_annotations(cf, &m.attributes, indent, out)?;
        push_indent(out, indent);

        let is_ctor = mname == "<init>";
        let is_abstract = m.access_flags.contains(MethodFlags::ABSTRACT);
        // Standalone enum without constant subclasses cannot compile with `abstract` methods;
        // degrade abstract enum method to a concrete stub body when constant bodies aren't available.
        let stub_standalone_abstract_enum = in_enum && is_abstract && !enum_has_inlined_bodies;
        let is_static = m.access_flags.contains(MethodFlags::STATIC);
        let is_native = m.access_flags.contains(MethodFlags::NATIVE);
        let is_varargs = m.access_flags.contains(MethodFlags::VARARGS);

        if in_interface && !in_annotation {
            if is_static {
                if m.access_flags.contains(MethodFlags::PRIVATE) {
                    out.push_str("private ");
                } else {
                    out.push_str("public ");
                }
                out.push_str("static ");
            } else if !is_abstract && !m.access_flags.contains(MethodFlags::PRIVATE) {
                out.push_str("default ");
            } else if m.access_flags.contains(MethodFlags::PRIVATE) {
                out.push_str("private ");
            }
        } else if !in_annotation {
            if !(is_ctor && in_enum) {
                // JLS §8.9.2: enum constructors may NEVER be `public` or `protected`!
                if m.access_flags.contains(MethodFlags::PUBLIC) {
                    out.push_str("public ");
                } else if m.access_flags.contains(MethodFlags::PRIVATE) {
                    out.push_str("private ");
                } else if m.access_flags.contains(MethodFlags::PROTECTED) {
                    out.push_str("protected ");
                }
            }
            if is_static {
                out.push_str("static ");
            }
            if m.access_flags.contains(MethodFlags::FINAL) {
                out.push_str("final ");
            }
            if m.access_flags.contains(MethodFlags::SYNCHRONIZED) {
                out.push_str("synchronized ");
            }
            if is_abstract && !stub_standalone_abstract_enum {
                out.push_str("abstract ");
            }
            if is_native {
                out.push_str("native ");
            }
        }

        // Parameters (strip first 2 synthetic params for enum <init>, or first synthetic outer param for non-static inner <init>)
        let skip_params = if is_ctor && in_enum && md.params.len() >= 2 {
            2
        } else if is_ctor && is_non_static_inner && !md.params.is_empty() {
            1
        } else {
            0
        };
        let visible_params = md.params.len().saturating_sub(skip_params);

        // Parse optional generic MethodSignature (JVMS §4.7.9.1) when all referenced type variables are in scope
        let method_sig_with_offset: Option<(crate::signature::MethodSignature, usize)> = if !in_annotation {
            m.attributes
                .iter()
                .find_map(|a| match *a {
                    Attribute::Signature(idx) => cp.get_str(idx).ok(),
                    _ => None,
                })
                .and_then(|s| parse_method_signature(&s))
                .and_then(|ms| {
                    let offset = if ms.params.len() == visible_params {
                        0usize
                    } else if ms.params.len() == md.params.len() {
                        skip_params
                    } else {
                        return None;
                    };
                    let mut declared: HashSet<&str> = if is_static {
                        HashSet::new()
                    } else {
                        class_type_vars.iter().map(|s| s.as_str()).collect()
                    };
                    for tp in &ms.type_params {
                        declared.insert(tp.name.as_str());
                    }
                    let ok = type_params_use_only(&ms.type_params, &declared)
                        && ms.params.iter().all(|p| type_sig_uses_only(p, &declared))
                        && type_sig_uses_only(&ms.return_type, &declared)
                        && ms.throws.iter().all(|t| type_sig_uses_only(t, &declared));
                    if ok {
                        Some((ms, offset))
                    } else {
                        None
                    }
                })
        } else {
            None
        };

        if let Some((ref ms, _)) = method_sig_with_offset {
            if !ms.type_params.is_empty() {
                let tp_s = format_type_params(&ms.type_params, &|s| self.format_class_ref(s));
                let _ = write!(out, "{tp_s} ");
            }
        }

        if is_ctor {
            out.push_str(simple_class_name);
        } else if let Some((ref ms, _)) = method_sig_with_offset {
            let ret_s = format_type_sig(&ms.return_type, &|s| self.format_class_ref(s));
            let _ = write!(out, "{ret_s} {mname}");
        } else {
            let _ = write!(out, "{} {}", self.format_type(&md.return_type), mname);
        }

        out.push('(');
        for (vi, pi) in (skip_params..md.params.len()).enumerate() {
            if vi > 0 {
                out.push_str(", ");
            }
            let pty = &md.params[pi];
            let pname = ir_opt
                .as_ref()
                .and_then(|ir| ir.param_vars.get(pi))
                .map(|&vid| ir_opt.as_ref().unwrap().var(vid).name.clone())
                .unwrap_or_else(|| format!("p{pi}"));
            let is_last = vi + 1 == visible_params;
            if let Some((ref ms, offset)) = method_sig_with_offset {
                let psig = &ms.params[offset + vi];
                if is_varargs && is_last {
                    if let JavaTypeSig::Array(inner) = psig {
                        let _ = write!(
                            out,
                            "{}... {}",
                            format_type_sig(inner, &|s| self.format_class_ref(s)),
                            pname
                        );
                        continue;
                    }
                }
                let _ = write!(
                    out,
                    "{} {}",
                    format_type_sig(psig, &|s| self.format_class_ref(s)),
                    pname
                );
                continue;
            }
            if is_varargs && is_last {
                if let Some(comp) = pty.array_component() {
                    let _ = write!(out, "{}... {}", self.format_type(&comp), pname);
                    continue;
                }
            }
            let _ = write!(out, "{} {}", self.format_type(pty), pname);
        }
        out.push(')');

        // throws clause (prefer generic throws from MethodSignature when present)
        let emitted_generic_throws = if let Some((ref ms, _)) = method_sig_with_offset {
            if !ms.throws.is_empty() {
                let names: Vec<String> = ms
                    .throws
                    .iter()
                    .map(|t| format_type_sig(t, &|s| self.format_class_ref(s)))
                    .collect();
                let _ = write!(out, " throws {}", names.join(", "));
                true
            } else {
                false
            }
        } else {
            false
        };
        if !emitted_generic_throws {
            if let Some(exc_list) = m.attributes.iter().find_map(|a| match a {
                Attribute::Exceptions(v) => Some(v),
                _ => None,
            }) {
                let names: Vec<String> = exc_list
                    .iter()
                    .filter_map(|&idx| cp.get_class_name(idx).ok())
                    .map(|s| self.format_class_ref(&s))
                    .collect();
                if !names.is_empty() {
                    let _ = write!(out, " throws {}", names.join(", "));
                }
            }
        }

        // Annotation default value
        if in_annotation {
            if let Some(def_val) = m.attributes.iter().find_map(|a| match a {
                Attribute::AnnotationDefault(v) => Some(v),
                _ => None,
            }) {
                let _ = write!(out, " default {}", self.format_element_value(cf, def_val));
            }
            out.push_str(";\n");
            return Ok(());
        }

        if let Some(reason) = failed_reason {
            out.push_str(" {\n");
            push_indent(out, indent + 1);
            let _ = writeln!(
                out,
                "throw new UnsupportedOperationException({});",
                format_string_literal(&format!("jprism stub: {reason}"))
            );
            push_indent(out, indent);
            out.push_str("}\n\n");
            return Ok(());
        }

        if stub_standalone_abstract_enum {
            out.push_str(" {\n");
            push_indent(out, indent + 1);
            out.push_str("throw new UnsupportedOperationException();\n");
            push_indent(out, indent);
            out.push_str("}\n\n");
            return Ok(());
        }

        let Some(ir) = ir_opt else {
            out.push_str(";\n\n");
            return Ok(());
        };

        out.push_str(" {\n");
        if let Some(root) = ir.root_region {
            let mut emitter = MethodEmitter::new(self, &ir, lambda_irs);
            emitter.enclosing_simple = enclosing_simple.map(|s| s.to_string());
            emitter.field_type_sigs = Some(field_type_sigs);
            emitter.in_scope_type_vars = class_type_vars.clone();
            emitter.has_class_type_vars = !is_static && !class_type_vars.is_empty();
            if let Some((ref ms, offset)) = method_sig_with_offset {
                for tp in &ms.type_params {
                    emitter.in_scope_type_vars.insert(tp.name.clone());
                }
                if !is_ctor {
                    if type_sig_needs_return_cast(&ms.return_type) {
                        emitter.generic_return_cast =
                            Some(format_type_sig(&ms.return_type, &|s| self.format_class_ref(s)));
                    } else if matches!(&ms.return_type, JavaTypeSig::Class(ct) if !ct.base_args.is_empty()) {
                        emitter.generic_return_raw_erased = Some(self.format_type(&md.return_type));
                    }
                }
                if ms.throws.iter().any(type_sig_has_tv_or_wildcard) {
                    emitter.method_has_tv_throws = true;
                }
                for (vi, pi) in (skip_params..md.params.len()).enumerate() {
                    if let Some(&pvid) = ir.param_vars.get(pi) {
                        if let Some(psig) = ms.params.get(offset + vi) {
                            emitter.param_type_sigs.insert(pvid, psig.clone());
                            if type_sig_has_tv_or_wildcard(psig) {
                                emitter.tv_or_wildcard_vars.insert(pvid);
                            }
                        }
                    }
                }
            }
            if is_ctor && is_non_static_inner && skip_params == 1 {
                if let Some(&p0) = ir.param_vars.first() {
                    emitter.outer_this_param_var = Some(p0);
                    if let Some(enc) = enclosing_simple {
                        emitter.param_overrides.insert(p0, format!("{enc}.this"));
                    }
                }
            }
            emitter.emit_method_body(root, is_ctor && (in_enum || in_record), indent + 1, out);
        }
        push_indent(out, indent);
        out.push_str("}\n\n");
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_anon_method(
        &self,
        cf: &ClassFile<'_>,
        m: &MethodInfo<'_>,
        enclosing_simple: Option<&str>,
        field_overrides: &HashMap<String, String>,
        active_anons: &HashSet<String>,
        lambda_irs: &HashMap<(String, String), MethodIr>,
        in_scope_type_vars: &HashSet<String>,
        indent: usize,
        out: &mut String,
    ) -> Result<()> {
        let cp = &cf.constant_pool;
        let raw_mname = cp.get_str(m.name_index)?.into_owned();
        let mname = sanitize_member_ident(&raw_mname);
        let mdesc = cp.get_str(m.descriptor_index)?.into_owned();
        let md = parse_method_descriptor(&mdesc)?;
        let Some(code) = find_code_attr(&m.attributes) else {
            return Ok(());
        };
        let mut ir = lift_method(cf, m, code)?;
        infer_types_with_index(&mut ir, self.index);
        run_sugar_and_dessa_with_index(&mut ir, self.index);
        structure_cfg(&mut ir);

        self.emit_annotations(cf, &m.attributes, indent, out)?;
        push_indent(out, indent);
        if m.access_flags.contains(MethodFlags::PUBLIC) {
            out.push_str("public ");
        } else if m.access_flags.contains(MethodFlags::PROTECTED) {
            out.push_str("protected ");
        } else if m.access_flags.contains(MethodFlags::PRIVATE) {
            out.push_str("private ");
        }
        if m.access_flags.contains(MethodFlags::SYNCHRONIZED) {
            out.push_str("synchronized ");
        }
        let anon_tv_refs: HashSet<&str> = in_scope_type_vars.iter().map(|s| s.as_str()).collect();
        let anon_ret_sig: Option<JavaTypeSig> = m
            .attributes
            .iter()
            .find_map(|a| match *a {
                Attribute::Signature(idx) => cp.get_str(idx).ok(),
                _ => None,
            })
            .and_then(|s| parse_method_signature(&s))
            .filter(|ms| ms.type_params.is_empty() && type_sig_uses_only(&ms.return_type, &anon_tv_refs))
            .map(|ms| ms.return_type);
        let _ = write!(
            out,
            "{} {}(",
            anon_ret_sig
                .as_ref()
                .map(|rs| format_type_sig(rs, &|s| self.format_class_ref(s)))
                .unwrap_or_else(|| self.format_type(&md.return_type)),
            mname
        );
        let is_varargs = m.access_flags.contains(MethodFlags::VARARGS);
        // Rename any param/local colliding with a captured outer identifier in `field_overrides`
        let captured_idents: HashSet<&str> = field_overrides
            .values()
            .filter(|v| v.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$'))
            .map(|s| s.as_str())
            .collect();
        let mut param_renames: HashMap<VarId, String> = HashMap::new();
        for (pi, pty) in md.params.iter().enumerate() {
            if pi > 0 {
                out.push_str(", ");
            }
            let raw_pname = ir
                .param_vars
                .get(pi)
                .map(|&vid| ir.var(vid).name.clone())
                .unwrap_or_else(|| format!("p{pi}"));
            let pname = if captured_idents.contains(raw_pname.as_str()) {
                let renamed = format!("a_{raw_pname}_{pi}");
                if let Some(&vid) = ir.param_vars.get(pi) {
                    param_renames.insert(vid, renamed.clone());
                }
                renamed
            } else {
                raw_pname
            };
            if is_varargs && pi + 1 == md.params.len() {
                if let Some(comp) = pty.array_component() {
                    let _ = write!(out, "{}... {}", self.format_type(&comp), pname);
                    continue;
                }
            }
            let _ = write!(out, "{} {}", self.format_type(pty), pname);
        }
        out.push_str(")");
        if let Some(exc_list) = m.attributes.iter().find_map(|a| match a {
            Attribute::Exceptions(v) => Some(v),
            _ => None,
        }) {
            let names: Vec<String> = exc_list
                .iter()
                .filter_map(|&idx| cp.get_class_name(idx).ok())
                .map(|s| self.format_class_ref(&s))
                .collect();
            if !names.is_empty() {
                let _ = write!(out, " throws {}", names.join(", "));
            }
        }
        // Also rename any local/temp/catch var inside the anonymous method that collides with a captured outer identifier!
        for vd in &ir.vars {
            if matches!(vd.kind, VarKind::This | VarKind::Param)
                || param_renames.contains_key(&vd.id)
            {
                continue;
            }
            if captured_idents.contains(vd.name.as_str()) {
                param_renames.insert(vd.id, format!("a_{}_{}", vd.name, vd.id.0));
            }
        }
        out.push_str(" {\n");
        if let Some(root) = ir.root_region {
            let mut emitter = MethodEmitter::new(self, &ir, lambda_irs);
            emitter.enclosing_simple = enclosing_simple.map(|s| s.to_string());
            emitter.field_overrides = field_overrides.clone();
            emitter.param_overrides = param_renames;
            emitter.active_anons = active_anons.clone();
            emitter.in_scope_type_vars = in_scope_type_vars.clone();
            if let Some(ref rs) = anon_ret_sig {
                if type_sig_needs_return_cast(rs) {
                    emitter.generic_return_cast =
                        Some(format_type_sig(rs, &|s| self.format_class_ref(s)));
                }
            }
            emitter.emit_method_body(root, false, indent + 1, out);
        }
        push_indent(out, indent);
        out.push_str("}\n");
        Ok(())
    }

    fn emit_annotations(
        &self,
        cf: &ClassFile<'_>,
        attrs: &[Attribute<'_>],
        indent: usize,
        out: &mut String,
    ) -> Result<()> {
        for attr in attrs {
            let list = match attr {
                Attribute::RuntimeVisibleAnnotations(v) => v,
                _ => continue,
            };
            for ann in list {
                push_indent(out, indent);
                out.push_str(&self.format_annotation(cf, ann));
                out.push('\n');
            }
        }
        Ok(())
    }

    fn format_annotation(&self, cf: &ClassFile<'_>, ann: &Annotation) -> String {
        let cp = &cf.constant_pool;
        let ty_str = cp
            .get_str(ann.type_index)
            .ok()
            .and_then(|d| parse_field_descriptor(&d).ok())
            .map(|t| self.format_type(&t))
            .unwrap_or_else(|| "Annotation".to_string());
        if ann.elements.is_empty() {
            return format!("@{ty_str}");
        }
        let mut parts = Vec::with_capacity(ann.elements.len());
        for (name_idx, val) in &ann.elements {
            let name = cp
                .get_str(*name_idx)
                .map(|s| s.into_owned())
                .unwrap_or_default();
            let vstr = self.format_element_value(cf, val);
            if ann.elements.len() == 1 && name == "value" {
                parts.push(vstr);
            } else {
                parts.push(format!("{name} = {vstr}"));
            }
        }
        format!("@{ty_str}({})", parts.join(", "))
    }

    fn format_element_value(&self, cf: &ClassFile<'_>, val: &ElementValue) -> String {
        let cp = &cf.constant_pool;
        match val {
            ElementValue::Const {
                tag,
                const_value_index,
            } => {
                let ty = match *tag {
                    b'Z' => JType::Boolean,
                    b'B' => JType::Byte,
                    b'C' => JType::Char,
                    b'S' => JType::Short,
                    b'I' => JType::Int,
                    b'J' => JType::Long,
                    b'F' => JType::Float,
                    b'D' => JType::Double,
                    b's' => JType::java_lang_string(),
                    _ => JType::Int,
                };
                self.format_cp_constant(cf, *const_value_index, &ty)
                    .unwrap_or_else(|| "null".to_string())
            }
            ElementValue::Enum {
                type_name_index,
                const_name_index,
            } => {
                let ty = cp
                    .get_str(*type_name_index)
                    .ok()
                    .and_then(|d| parse_field_descriptor(&d).ok())
                    .map(|t| self.format_type(&t))
                    .unwrap_or_default();
                let cname = cp
                    .get_str(*const_name_index)
                    .map(|s| s.into_owned())
                    .unwrap_or_default();
                format!("{ty}.{cname}")
            }
            ElementValue::Class { class_info_index } => {
                let desc = cp
                    .get_str(*class_info_index)
                    .map(|s| s.into_owned())
                    .unwrap_or_default();
                let ty = parse_field_descriptor(&desc)
                    .map(|t| self.format_type(&t))
                    .unwrap_or_else(|_| "Object".to_string());
                format!("{ty}.class")
            }
            ElementValue::Annotation(ann) => self.format_annotation(cf, ann),
            ElementValue::Array(items) => {
                let inner: Vec<String> = items
                    .iter()
                    .map(|v| self.format_element_value(cf, v))
                    .collect();
                format!("{{{}}}", inner.join(", "))
            }
        }
    }

    fn format_cp_constant(&self, cf: &ClassFile<'_>, idx: u16, target_ty: &JType) -> Option<String> {
        let cp = &cf.constant_pool;
        match *cp.get(idx).ok()? {
            CpEntry::Integer(n) => Some(match target_ty {
                JType::Boolean => if n != 0 { "true" } else { "false" }.to_string(),
                JType::Byte => format!("(byte) {n}"),
                JType::Short => format!("(short) {n}"),
                JType::Char => format_char_literal(n as u16),
                _ => format_int_literal(n),
            }),
            CpEntry::Long(l) => Some(format_long_literal(l)),
            CpEntry::Float(f) => Some(format_float_literal(f)),
            CpEntry::Double(d) => Some(format_double_literal(d)),
            CpEntry::String { string_index } => {
                let s = cp.get_str(string_index).ok()?;
                Some(format_string_literal(&s))
            }
            CpEntry::Utf8(s) => Some(format_string_literal(&s.decode())),
            _ => None,
        }
    }

    fn format_type(&self, ty: &JType) -> String {
        match ty {
            JType::Void => "void".to_string(),
            JType::Boolean => "boolean".to_string(),
            JType::Byte => "byte".to_string(),
            JType::Char => "char".to_string(),
            JType::Short => "short".to_string(),
            JType::Int => "int".to_string(),
            JType::Long => "long".to_string(),
            JType::Float => "float".to_string(),
            JType::Double => "double".to_string(),
            JType::Null | JType::Unknown => "Object".to_string(),
            JType::Object(internal) => self.format_class_ref(internal),
            JType::Array { elem, dims } => {
                let mut s = self.format_type(elem);
                for _ in 0..*dims {
                    s.push_str("[]");
                }
                s
            }
        }
    }

    fn format_class_ref(&self, internal: &str) -> String {
        if let Some(plan) = self.inlineable_anons.get(internal) {
            return self.format_class_ref(&plan.super_type);
        }
        if internal.starts_with('[') {
            if let Ok(t) = parse_field_descriptor(internal) {
                return self.format_type(&t);
            }
        }
        if internal == self.top_level_internal {
            let base = internal.rsplit('/').next().unwrap_or(internal);
            return sanitize_type_ident(base);
        }
        let normalized = normalize_nested_name(internal);
        let (pkg, raw_name) = split_package_and_name(&normalized);
        let name: String = raw_name
            .split('.')
            .map(sanitize_type_ident)
            .collect::<Vec<_>>()
            .join(".");
        match (&pkg, &self.current_package) {
            (Some(p), _) if p == "java.lang" => name,
            (Some(p), Some(cur)) if p == cur => name,
            (None, _) => name,
            (Some(p), _) => {
                // Check if the top-level outer class is unambiguously imported!
                let top_internal = top_level_internal_of(internal);
                if self.imports.contains_key(top_internal) {
                    name
                } else {
                    format!("{p}.{name}")
                }
            }
        }
    }
}

struct MethodEmitter<'a, 'b, 'c> {
    ctx: &'b EmitContext<'a, 'b>,
    ir: &'c MethodIr,
    lambda_irs: &'b HashMap<(String, String), MethodIr>,
    /// Enclosing class simple name when inside a non-static member inner class (`this$0` -> `Outer.this`).
    enclosing_simple: Option<String>,
    /// Synthetic `this$0` parameter `VarId` in a non-static member inner class constructor.
    outer_this_param_var: Option<VarId>,
    /// Synthetic field overrides when emitting an inlined anonymous inner class (`val$x` -> captured expr, `this$0` -> outer expr).
    field_overrides: HashMap<String, String>,
    /// Recursion guard for nested anonymous class inlining.
    active_anons: HashSet<String>,
    /// Variable substitution map used when emitting inlined lambda bodies (captured args + non-shadowing renames).
    param_overrides: HashMap<VarId, String>,
    /// All variable names already bound in enclosing method(s), to prevent Java lambda shadowing errors!
    enclosing_names: HashSet<String>,
    /// Variables declared inline at their first unconditional assignment inside their enclosing block scope.
    inline_decl_vars: HashSet<VarId>,
    /// Exact statement IDs where inline variable declarations (`Type x = expr;`) are emitted.
    inline_decl_stmts: HashSet<StmtId>,
    /// True while at the start of a constructor before any non-super statement has been emitted.
    ctor_before_first_stmt: bool,
    /// Variables declared inline inside a `for (int i = ...; ...)` header.
    for_decl_vars: HashSet<VarId>,
    /// Variables guaranteed effectively final in the emitted Java method body.
    effectively_final_vars: HashSet<VarId>,
    /// Temporary `final` alias overrides for non-effectively-final vars captured by a lambda/anon in the current statement.
    cap_overrides: HashMap<VarId, String>,
    /// Temporary `final` alias overrides for complex non-variable expressions captured by an inlined anonymous class.
    cap_val_overrides: HashMap<ValueId, String>,
    /// Catch exception variables that escape their `catch` block (e.g. via loop Phi back-edges after inlined `finally`),
    /// requiring a hoisted method-level variable (`ExType e = null; ... catch (ExType _ex_e) { e = _ex_e; ... }`).
    escaped_catch_vars: HashSet<VarId>,
    /// Generic return cast string (e.g. `T` or `T[]`) when a method returns a type variable.
    generic_return_cast: Option<String>,
    /// Erased raw return type (e.g. `List`) when a method has a parameterized return type (e.g. `List<Attribute>`).
    generic_return_raw_erased: Option<String>,
    /// Generic field signatures of the current class (to insert `(T)` cast on writes to TypeVar fields).
    field_type_sigs: Option<&'c HashMap<String, JavaTypeSig>>,
    /// Generic parameter signatures of the current method (used for typed `for-each` recovery).
    param_type_sigs: HashMap<VarId, JavaTypeSig>,
    /// In-scope generic type variables (class + method) for anonymous class generic instantiation.
    in_scope_type_vars: HashSet<String>,
    /// Parameters/vars whose emitted generic type contains a TypeVar or Wildcard (requiring raw receiver on calls).
    tv_or_wildcard_vars: HashSet<VarId>,
    /// True if this method's generic `throws` clause contains a TypeVar (e.g. `throws E`), where raw-casting a callback receiver would widen throws to `Throwable`.
    method_has_tv_throws: bool,
    /// True if this instance method lives in a generic class declaring class-level type parameters.
    has_class_type_vars: bool,
    /// Monotonic counter for unique `_ef_` capture alias names.
    cap_counter: usize,
}

impl<'a, 'b, 'c> MethodEmitter<'a, 'b, 'c> {
    fn new(
        ctx: &'b EmitContext<'a, 'b>,
        ir: &'c MethodIr,
        lambda_irs: &'b HashMap<(String, String), MethodIr>,
    ) -> Self {
        Self {
            ctx,
            ir,
            lambda_irs,
            enclosing_simple: None,
            outer_this_param_var: None,
            field_overrides: HashMap::new(),
            active_anons: HashSet::new(),
            param_overrides: HashMap::new(),
            enclosing_names: HashSet::new(),
            inline_decl_vars: HashSet::new(),
            inline_decl_stmts: HashSet::new(),
            ctor_before_first_stmt: ir.is_constructor,
            for_decl_vars: HashSet::new(),
            effectively_final_vars: HashSet::new(),
            cap_overrides: HashMap::new(),
            cap_val_overrides: HashMap::new(),
            escaped_catch_vars: HashSet::new(),
            generic_return_cast: None,
            generic_return_raw_erased: None,
            field_type_sigs: None,
            param_type_sigs: HashMap::new(),
            in_scope_type_vars: HashSet::new(),
            tv_or_wildcard_vars: HashSet::new(),
            method_has_tv_throws: false,
            has_class_type_vars: false,
            cap_counter: 0,
        }
    }

    fn is_this_value(&self, v: ValueId) -> bool {
        matches!(self.ir.val(v).op, ValueOp::Param { slot: 0, is_this: true })
            || self
                .ir
                .val(v)
                .bound_var
                .map_or(false, |vid| self.ir.var(vid).kind == VarKind::This)
            || matches!(self.ir.val(v).op, ValueOp::Var(vid) if self.ir.var(vid).kind == VarKind::This)
    }

    fn is_outer_this_value(&self, v: ValueId) -> bool {
        let Some(p0) = self.outer_this_param_var else {
            return false;
        };
        self.ir.val(v).bound_var == Some(p0)
            || matches!(self.ir.val(v).op, ValueOp::Var(vid) if vid == p0)
            || matches!(self.ir.val(v).op, ValueOp::Param { slot, is_this: false } if self.ir.var(p0).slot_hint == Some(slot))
    }

    /// True if `v` is `this`, `outer_this_param_var`, or a synthetic `this$N` outer-enclosing chain from `this`.
    fn is_outer_this_chain(&self, v: ValueId) -> bool {
        let mut cur = v;
        for _ in 0..16 {
            if self.is_this_value(cur) || self.is_outer_this_value(cur) {
                return true;
            }
            if let ValueOp::GetField { object, name, .. } = &self.ir.val(cur).op {
                if is_synth_outer_this_field(name) {
                    cur = *object;
                    continue;
                }
            }
            return false;
        }
        false
    }

    fn should_skip_stmt(&self, sid: StmtId) -> bool {
        match &self.ir.stmt(sid).stmt {
            Stmt::PutField { object, name, .. } => {
                is_synth_outer_this_field(name)
                    && self.enclosing_simple.is_some()
                    && self.is_this_value(*object)
            }
            Stmt::Eval(v) if self.ir.is_constructor && self.outer_this_param_var.is_some() => {
                // Skip JDK 22+ synthetic `Objects.requireNonNull(this$0)` before `super(...)` in non-static inner ctors
                matches!(
                    &self.ir.val(*v).op,
                    ValueOp::Invoke {
                        kind: InvokeKind::Static,
                        owner,
                        name,
                        args,
                        ..
                    } if owner == "java/util/Objects"
                        && name == "requireNonNull"
                        && args.len() == 1
                        && self.is_outer_this_value(args[0])
                )
            }
            _ => false,
        }
    }

    fn var_name(&self, var: VarId) -> String {
        if let Some(ov) = self.param_overrides.get(&var) {
            return ov.clone();
        }
        self.ir.var(var).name.clone()
    }

    fn emit_method_body(
        &mut self,
        root: RegionId,
        skip_enum_super: bool,
        indent: usize,
        out: &mut String,
    ) {
        // Analyze variable usage to decide inline vs hoisted declarations.
        let mut all_used: BTreeSet<VarId> = BTreeSet::new();
        let mut write_counts: HashMap<VarId, usize> = HashMap::new();
        let mut catch_vars: HashSet<VarId> = HashSet::new();
        let mut stmt_counts: HashMap<StmtId, usize> = HashMap::new();
        self.collect_region_vars(root, &mut all_used, &mut write_counts, &mut catch_vars);
        self.count_region_stmts(root, &mut stmt_counts);

        // Check `for` loop vars across the tree
        self.find_inline_for_vars(root, &all_used);

        // Recursively declare variables inline inside their innermost enclosing `{ ... }` block scope
        // (top-level method body, `if`/`else`, loop body, `try`/`catch`/`finally`, `synchronized`, labeled block).
        self.find_scoped_inline_decls(root, root, &catch_vars, &stmt_counts);

        // Compute effectively final variables (This, unmodified Params/CatchExceptions, and single-write inline decls)
        // so lambdas and inlined anonymous classes capturing mutable/hoisted vars get a `final` copy.
        for vd in &self.ir.vars {
            let writes = write_counts.get(&vd.id).copied().unwrap_or(0);
            let is_ef = match vd.kind {
                VarKind::This => true,
                VarKind::Param | VarKind::CatchException => writes == 0,
                _ => {
                    (self.inline_decl_vars.contains(&vd.id) || self.for_decl_vars.contains(&vd.id))
                        && writes == 1
                }
            };
            if is_ef {
                self.effectively_final_vars.insert(vd.id);
            }
        }

        // Detect any `catch` exception variable referenced outside its `catch` body (e.g. via loop-header
        // Phi edge-copies emitted after an inlined `finally`), so we hoist it and bind `catch (T _ex_v) { v = _ex_v; }`!
        self.find_escaped_catch_vars(root, root);

        // Remaining local/temp variables (plus any escaped catch vars) must be hoisted and initialized
        // at the top of the method (or right after `super(...)` / `this(...)` inside a constructor!).
        let hoisted_vars: Vec<VarId> = all_used
            .into_iter()
            .filter(|&v| {
                if self.escaped_catch_vars.contains(&v) {
                    return true;
                }
                let k = self.ir.var(v).kind;
                !matches!(k, VarKind::This | VarKind::Param | VarKind::CatchException)
                    && !catch_vars.contains(&v)
                    && !self.inline_decl_vars.contains(&v)
                    && !self.for_decl_vars.contains(&v)
            })
            .collect();

        // Check if constructor begins with SuperOrThisInit so hoisted decls are placed AFTER it!
        let mut deferred_hoisted = if self.ir.is_constructor && !hoisted_vars.is_empty() {
            Some(hoisted_vars)
        } else {
            for v in hoisted_vars {
                self.emit_hoisted_var_decl(v, indent, out);
            }
            None
        };

        self.emit_region(root, indent, true, skip_enum_super, &mut deferred_hoisted, out);

        // If constructor had no SuperOrThisInit (or deferred wasn't flushed yet), nothing left to use them.
        let _ = deferred_hoisted;
    }

    fn count_region_stmts(&self, rid: RegionId, counts: &mut HashMap<StmtId, usize>) {
        match self.ir.region(rid) {
            Region::Block { stmts } => {
                for &sid in stmts {
                    *counts.entry(sid).or_insert(0) += 1;
                }
            }
            Region::Seq(items) => {
                for &r in items {
                    self.count_region_stmts(r, counts);
                }
            }
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                self.count_region_stmts(*then_region, counts);
                if let Some(e) = else_region {
                    self.count_region_stmts(*e, counts);
                }
            }
            Region::Loop { kind, body, .. } => {
                if let LoopKind::For { init, update, .. } = kind {
                    if let Some(i) = init {
                        *counts.entry(*i).or_insert(0) += 1;
                    }
                    if let Some(u) = update {
                        *counts.entry(*u).or_insert(0) += 1;
                    }
                }
                self.count_region_stmts(*body, counts);
            }
            Region::Switch { cases, .. } => {
                for c in cases {
                    self.count_region_stmts(c.body, counts);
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
                self.count_region_stmts(*try_body, counts);
                for c in catches {
                    self.count_region_stmts(c.body, counts);
                }
                if let Some(f) = finally_body {
                    self.count_region_stmts(*f, counts);
                }
            }
            Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
                self.count_region_stmts(*body, counts);
            }
            Region::Empty
            | Region::Break(_)
            | Region::Continue(_)
            | Region::Return(_)
            | Region::Throw(_) => {}
        }
    }

    /// Analyze a `{ ... }` block scope `scope_rid`, declaring any variable whose entire usage lies
    /// inside `scope_rid` inline at its first unconditional assignment in `scope_rid`'s top-level sequence.
    fn find_scoped_inline_decls(
        &mut self,
        root: RegionId,
        scope_rid: RegionId,
        catch_vars: &HashSet<VarId>,
        stmt_counts: &HashMap<StmtId, usize>,
    ) {
        let mut outside_vars: Option<BTreeSet<VarId>> = None;
        let mut seen_in_scope: HashSet<VarId> = HashSet::new();
        self.walk_scope_seq(
            root,
            scope_rid,
            scope_rid,
            catch_vars,
            stmt_counts,
            &mut seen_in_scope,
            &mut outside_vars,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_scope_seq(
        &mut self,
        root: RegionId,
        scope_rid: RegionId,
        cur_rid: RegionId,
        catch_vars: &HashSet<VarId>,
        stmt_counts: &HashMap<StmtId, usize>,
        seen_in_scope: &mut HashSet<VarId>,
        outside_vars: &mut Option<BTreeSet<VarId>>,
    ) {
        match self.ir.region(cur_rid) {
            Region::Empty | Region::Break(_) | Region::Continue(_) => {}
            Region::Return(Some(v)) | Region::Throw(v) => {
                let mut tmp = BTreeSet::new();
                self.collect_value_vars(*v, &mut tmp);
                seen_in_scope.extend(tmp);
            }
            Region::Return(None) => {}
            Region::Seq(items) => {
                for &r in items {
                    self.walk_scope_seq(
                        root,
                        scope_rid,
                        r,
                        catch_vars,
                        stmt_counts,
                        seen_in_scope,
                        outside_vars,
                    );
                }
            }
            Region::Block { stmts } => {
                for &sid in stmts {
                    if self.should_skip_stmt(sid) || matches!(self.ir.stmt(sid).stmt, Stmt::Nop) {
                        continue;
                    }
                    if let Stmt::AssignVar { var, value } = self.ir.stmt(sid).stmt {
                        let mut rhs_reads = HashSet::new();
                        self.collect_value_vars_for_assign(var, value, &mut rhs_reads);
                        let kind = self.ir.var(var).kind;
                        if !matches!(kind, VarKind::This | VarKind::Param | VarKind::CatchException)
                            && !catch_vars.contains(&var)
                            && !self.for_decl_vars.contains(&var)
                            && !self.inline_decl_vars.contains(&var)
                            && !seen_in_scope.contains(&var)
                            && !rhs_reads.contains(&var)
                            && stmt_counts.get(&sid).copied().unwrap_or(0) == 1
                        {
                            let used_outside = if scope_rid == root {
                                false
                            } else {
                                let ov = outside_vars.get_or_insert_with(|| {
                                    let mut s = BTreeSet::new();
                                    self.collect_vars_excluding_region(root, scope_rid, &mut s);
                                    s
                                });
                                ov.contains(&var)
                            };
                            if !used_outside {
                                self.inline_decl_vars.insert(var);
                                self.inline_decl_stmts.insert(sid);
                            }
                        }
                        seen_in_scope.insert(var);
                        seen_in_scope.extend(rhs_reads);
                    } else {
                        self.collect_stmt_read_vars(sid, seen_in_scope);
                    }
                }
            }
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                // Record all vars used in this sub-region into `seen_in_scope` so a later
                // assignment in `scope_rid` never falsely declares a previously referenced var!
                let mut sub_all = BTreeSet::new();
                let mut dw = HashMap::new();
                let mut dc = HashSet::new();
                self.collect_region_vars(cur_rid, &mut sub_all, &mut dw, &mut dc);
                seen_in_scope.extend(sub_all);
                let _ = cond;

                // Recurse into `{ ... }` branches (handling `else if` chains cleanly!)
                self.find_scoped_inline_decls(root, *then_region, catch_vars, stmt_counts);
                let mut cur_else = *else_region;
                while let Some(er) = cur_else {
                    if let Region::If {
                        then_region: ethen,
                        else_region: eelse,
                        ..
                    } = self.ir.region(er)
                    {
                        self.find_scoped_inline_decls(root, *ethen, catch_vars, stmt_counts);
                        cur_else = *eelse;
                    } else {
                        self.find_scoped_inline_decls(root, er, catch_vars, stmt_counts);
                        cur_else = None;
                    }
                }
            }
            Region::Loop { body, .. } => {
                let mut sub_all = BTreeSet::new();
                let mut dw = HashMap::new();
                let mut dc = HashSet::new();
                self.collect_region_vars(cur_rid, &mut sub_all, &mut dw, &mut dc);
                seen_in_scope.extend(sub_all);
                self.find_scoped_inline_decls(root, *body, catch_vars, stmt_counts);
            }
            Region::Switch { cases, .. } => {
                let mut sub_all = BTreeSet::new();
                let mut dw = HashMap::new();
                let mut dc = HashSet::new();
                self.collect_region_vars(cur_rid, &mut sub_all, &mut dw, &mut dc);
                seen_in_scope.extend(sub_all);
                // Do NOT declare directly inside switch case scopes (fallthrough hazard),
                // but DO recurse into nested `{ ... }` blocks inside each case body!
                for c in cases {
                    self.recurse_nested_scopes_only(root, c.body, catch_vars, stmt_counts);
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
                let mut sub_all = BTreeSet::new();
                let mut dw = HashMap::new();
                let mut dc = HashSet::new();
                self.collect_region_vars(cur_rid, &mut sub_all, &mut dw, &mut dc);
                seen_in_scope.extend(sub_all);
                self.find_scoped_inline_decls(root, *try_body, catch_vars, stmt_counts);
                for c in catches {
                    self.find_scoped_inline_decls(root, c.body, catch_vars, stmt_counts);
                }
                if let Some(fb) = finally_body {
                    self.find_scoped_inline_decls(root, *fb, catch_vars, stmt_counts);
                }
            }
            Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
                let mut sub_all = BTreeSet::new();
                let mut dw = HashMap::new();
                let mut dc = HashSet::new();
                self.collect_region_vars(cur_rid, &mut sub_all, &mut dw, &mut dc);
                seen_in_scope.extend(sub_all);
                self.find_scoped_inline_decls(root, *body, catch_vars, stmt_counts);
            }
        }
    }

    /// Recurse inside a `switch` case body purely to reach nested `{ ... }` scopes (`if`/`loop`/`try`/etc.).
    fn recurse_nested_scopes_only(
        &mut self,
        root: RegionId,
        rid: RegionId,
        catch_vars: &HashSet<VarId>,
        stmt_counts: &HashMap<StmtId, usize>,
    ) {
        match self.ir.region(rid) {
            Region::Seq(items) => {
                for &r in items {
                    self.recurse_nested_scopes_only(root, r, catch_vars, stmt_counts);
                }
            }
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                self.find_scoped_inline_decls(root, *then_region, catch_vars, stmt_counts);
                let mut cur_else = *else_region;
                while let Some(er) = cur_else {
                    if let Region::If {
                        then_region: ethen,
                        else_region: eelse,
                        ..
                    } = self.ir.region(er)
                    {
                        self.find_scoped_inline_decls(root, *ethen, catch_vars, stmt_counts);
                        cur_else = *eelse;
                    } else {
                        self.find_scoped_inline_decls(root, er, catch_vars, stmt_counts);
                        cur_else = None;
                    }
                }
            }
            Region::Loop { body, .. }
            | Region::Synchronized { body, .. }
            | Region::LabeledBlock { body, .. } => {
                self.find_scoped_inline_decls(root, *body, catch_vars, stmt_counts);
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
                self.find_scoped_inline_decls(root, *try_body, catch_vars, stmt_counts);
                for c in catches {
                    self.find_scoped_inline_decls(root, c.body, catch_vars, stmt_counts);
                }
                if let Some(fb) = finally_body {
                    self.find_scoped_inline_decls(root, *fb, catch_vars, stmt_counts);
                }
            }
            Region::Switch { cases, .. } => {
                for c in cases {
                    self.recurse_nested_scopes_only(root, c.body, catch_vars, stmt_counts);
                }
            }
            _ => {}
        }
    }

    fn find_escaped_catch_vars(&mut self, root: RegionId, rid: RegionId) {
        match self.ir.region(rid) {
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
                self.find_escaped_catch_vars(root, *try_body);
                for c in catches {
                    let mut outside = BTreeSet::new();
                    self.collect_vars_excluding_catches_of(root, c.exception_var, &mut outside);
                    if outside.contains(&c.exception_var) {
                        self.escaped_catch_vars.insert(c.exception_var);
                    }
                    self.find_escaped_catch_vars(root, c.body);
                }
                if let Some(f) = finally_body {
                    self.find_escaped_catch_vars(root, *f);
                }
            }
            Region::Seq(items) => {
                for &r in items {
                    self.find_escaped_catch_vars(root, r);
                }
            }
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                self.find_escaped_catch_vars(root, *then_region);
                if let Some(e) = else_region {
                    self.find_escaped_catch_vars(root, *e);
                }
            }
            Region::Loop { body, .. }
            | Region::Synchronized { body, .. }
            | Region::LabeledBlock { body, .. } => self.find_escaped_catch_vars(root, *body),
            Region::Switch { cases, .. } => {
                for c in cases {
                    self.find_escaped_catch_vars(root, c.body);
                }
            }
            _ => {}
        }
    }

    /// Collect all variables referenced in `rid` while skipping every `catch` clause that binds `target_ev`.
    fn collect_vars_excluding_catches_of(
        &self,
        rid: RegionId,
        target_ev: VarId,
        out: &mut BTreeSet<VarId>,
    ) {
        let mut dummy_w = HashMap::new();
        let mut dummy_c = HashSet::new();
        match self.ir.region(rid) {
            Region::Seq(items) => {
                for &r in items {
                    self.collect_vars_excluding_catches_of(r, target_ev, out);
                }
            }
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                self.collect_value_vars(*cond, out);
                self.collect_vars_excluding_catches_of(*then_region, target_ev, out);
                if let Some(e) = else_region {
                    self.collect_vars_excluding_catches_of(*e, target_ev, out);
                }
            }
            Region::Loop { kind, body, .. } => {
                match kind {
                    LoopKind::While { cond } | LoopKind::DoWhile { cond } => {
                        self.collect_value_vars(*cond, out);
                    }
                    LoopKind::For { init, cond, update } => {
                        if let Some(i) = init {
                            self.collect_stmt_vars(*i, out, &mut dummy_w);
                        }
                        self.collect_value_vars(*cond, out);
                        if let Some(u) = update {
                            self.collect_stmt_vars(*u, out, &mut dummy_w);
                        }
                    }
                    LoopKind::ForEach {
                        elem_var,
                        iterable,
                        iter_var,
                    } => {
                        out.insert(*elem_var);
                        self.collect_value_vars(*iterable, out);
                        if !self.can_emit_foreach_syntax(*elem_var, *iterable, *iter_var) {
                            if let Some(iv) = iter_var {
                                out.insert(*iv);
                            }
                        }
                    }
                    LoopKind::Infinite => {}
                }
                self.collect_vars_excluding_catches_of(*body, target_ev, out);
            }
            Region::Switch {
                selector, cases, ..
            } => {
                self.collect_value_vars(*selector, out);
                for c in cases {
                    self.collect_vars_excluding_catches_of(c.body, target_ev, out);
                }
            }
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            } => {
                self.collect_vars_excluding_catches_of(*try_body, target_ev, out);
                for c in catches {
                    if c.exception_var != target_ev {
                        self.collect_vars_excluding_catches_of(c.body, target_ev, out);
                    }
                }
                if let Some(f) = finally_body {
                    self.collect_vars_excluding_catches_of(*f, target_ev, out);
                }
            }
            Region::TryWithResources {
                resources,
                try_body,
                catches,
                finally_body,
            } => {
                for &(rv, init) in resources {
                    out.insert(rv);
                    self.collect_value_vars(init, out);
                }
                self.collect_vars_excluding_catches_of(*try_body, target_ev, out);
                for c in catches {
                    if c.exception_var != target_ev {
                        self.collect_vars_excluding_catches_of(c.body, target_ev, out);
                    }
                }
                if let Some(f) = finally_body {
                    self.collect_vars_excluding_catches_of(*f, target_ev, out);
                }
            }
            Region::Synchronized { monitor, body } => {
                self.collect_value_vars(*monitor, out);
                self.collect_vars_excluding_catches_of(*body, target_ev, out);
            }
            Region::LabeledBlock { body, .. } => {
                self.collect_vars_excluding_catches_of(*body, target_ev, out);
            }
            _ => self.collect_region_vars(rid, out, &mut dummy_w, &mut dummy_c),
        }
    }

    fn emit_hoisted_var_decl(&self, v: VarId, indent: usize, out: &mut String) {
        let vd = self.ir.var(v);
        push_indent(out, indent);
        let _ = writeln!(
            out,
            "{} {} = {};",
            self.ctx.format_type(&vd.ty),
            self.var_name(v),
            vd.ty.default_literal()
        );
    }

    fn find_inline_for_vars(&mut self, rid: RegionId, _all_used: &BTreeSet<VarId>) {
        // Simple & safe: keep `for` init variables inline ONLY if they are never referenced outside that `for` region.
        let mut outside_check: Vec<(RegionId, VarId)> = Vec::new();
        self.gather_for_loops(rid, &mut outside_check);
        for (loop_rid, iv) in outside_check {
            if matches!(
                self.ir.var(iv).kind,
                VarKind::This | VarKind::Param | VarKind::CatchException
            ) {
                continue;
            }
            let mut outside_vars = BTreeSet::new();
            self.collect_vars_excluding_region(rid, loop_rid, &mut outside_vars);
            if !outside_vars.contains(&iv) {
                self.for_decl_vars.insert(iv);
            }
        }
    }

    fn can_emit_foreach_syntax(
        &self,
        elem_var: VarId,
        iterable: ValueId,
        iter_var: Option<VarId>,
    ) -> bool {
        if iter_var.is_none() {
            return matches!(self.ir.val(iterable).ty, JType::Array { .. });
        }
        let JType::Object(iter_cls) = &self.ir.val(iterable).ty else {
            return false;
        };
        if !is_known_iterable_class(iter_cls, self.ctx.index) {
            return false;
        }
        let elem_ty = &self.ir.var(elem_var).ty;
        if *elem_ty == JType::java_lang_object() {
            return true;
        }
        if let Some(inferred_elem) = self.infer_emitted_iterable_elem_type(iterable) {
            if inferred_elem == *elem_ty {
                return true;
            }
        }
        false
    }

    fn infer_emitted_iterable_elem_type(&self, iterable: ValueId) -> Option<JType> {
        let lookup_sig = |v: ValueId| -> Option<&JavaTypeSig> {
            if let Some(bv) = self.ir.val(v).bound_var {
                if let Some(s) = self.param_type_sigs.get(&bv) {
                    return Some(s);
                }
            }
            match &self.ir.val(v).op {
                ValueOp::Var(vid) => self.param_type_sigs.get(vid),
                ValueOp::GetField {
                    object,
                    owner,
                    name,
                    ..
                } if owner == &self.ir.class_name && self.is_this_value(*object) => {
                    self.field_type_sigs.and_then(|m| m.get(name.as_str()))
                }
                ValueOp::GetStatic { owner, name, .. } if owner == &self.ir.class_name => {
                    self.field_type_sigs.and_then(|m| m.get(name.as_str()))
                }
                _ => None,
            }
        };

        if let Some(sig) = lookup_sig(iterable) {
            return extract_single_arg_iterable_elem(sig);
        }
        if self.ir.val(iterable).bound_var.is_none() {
            if let ValueOp::Invoke {
                name,
                receiver: Some(recv),
                args,
                ..
            } = &self.ir.val(iterable).op
            {
                if args.is_empty() {
                    if let Some(JavaTypeSig::Class(ct)) = lookup_sig(*recv) {
                        if ct.suffixes.is_empty()
                            && ct.base_args.len() == 2
                            && is_known_map_class(&ct.base_internal)
                        {
                            return match name.as_str() {
                                "keySet" => type_arg_to_concrete_jtype(&ct.base_args[0]),
                                "values" => type_arg_to_concrete_jtype(&ct.base_args[1]),
                                "entrySet" => Some(JType::Object("java/util/Map$Entry".to_string())),
                                _ => None,
                            };
                        }
                    }
                }
            }
        }
        None
    }

    fn gather_for_loops(&self, rid: RegionId, out: &mut Vec<(RegionId, VarId)>) {
        match self.ir.region(rid) {
            Region::Loop { kind, body, .. } => {
                match kind {
                    LoopKind::For {
                        init: Some(init_sid),
                        ..
                    } => {
                        if let Stmt::AssignVar { var, .. } = self.ir.stmt(*init_sid).stmt {
                            out.push((rid, var));
                        }
                    }
                    LoopKind::ForEach {
                        elem_var,
                        iterable,
                        iter_var,
                    } => {
                        out.push((rid, *elem_var));
                        if !self.can_emit_foreach_syntax(*elem_var, *iterable, *iter_var) {
                            if let Some(iv) = iter_var {
                                out.push((rid, *iv));
                            }
                        }
                    }
                    _ => {}
                }
                self.gather_for_loops(*body, out);
            }
            Region::Seq(items) => {
                for &r in items {
                    self.gather_for_loops(r, out);
                }
            }
            Region::If {
                then_region,
                else_region,
                ..
            } => {
                self.gather_for_loops(*then_region, out);
                if let Some(e) = else_region {
                    self.gather_for_loops(*e, out);
                }
            }
            Region::Synchronized { body, .. }
            | Region::LabeledBlock { body, .. } => self.gather_for_loops(*body, out),
            Region::Switch { cases, .. } => {
                for c in cases {
                    self.gather_for_loops(c.body, out);
                }
            }
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            } => {
                self.gather_for_loops(*try_body, out);
                for c in catches {
                    self.gather_for_loops(c.body, out);
                }
                if let Some(f) = finally_body {
                    self.gather_for_loops(*f, out);
                }
            }
            Region::TryWithResources {
                resources,
                try_body,
                catches,
                finally_body,
            } => {
                for &(rv, _) in resources {
                    out.push((rid, rv));
                }
                self.gather_for_loops(*try_body, out);
                for c in catches {
                    self.gather_for_loops(c.body, out);
                }
                if let Some(f) = finally_body {
                    self.gather_for_loops(*f, out);
                }
            }
            _ => {}
        }
    }

    fn collect_vars_excluding_region(
        &self,
        rid: RegionId,
        skip: RegionId,
        out: &mut BTreeSet<VarId>,
    ) {
        if rid == skip {
            return;
        }
        let mut dummy_w = HashMap::new();
        let mut dummy_c = HashSet::new();
        match self.ir.region(rid) {
            Region::Seq(items) => {
                for &r in items {
                    self.collect_vars_excluding_region(r, skip, out);
                }
            }
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                self.collect_value_vars(*cond, out);
                self.collect_vars_excluding_region(*then_region, skip, out);
                if let Some(e) = else_region {
                    self.collect_vars_excluding_region(*e, skip, out);
                }
            }
            Region::Loop { kind, body, .. } => {
                match kind {
                    LoopKind::While { cond } | LoopKind::DoWhile { cond } => {
                        self.collect_value_vars(*cond, out);
                    }
                    LoopKind::For { init, cond, update } => {
                        if let Some(i) = init {
                            self.collect_stmt_vars(*i, out, &mut dummy_w);
                        }
                        self.collect_value_vars(*cond, out);
                        if let Some(u) = update {
                            self.collect_stmt_vars(*u, out, &mut dummy_w);
                        }
                    }
                    LoopKind::ForEach {
                        elem_var,
                        iterable,
                        iter_var,
                    } => {
                        out.insert(*elem_var);
                        self.collect_value_vars(*iterable, out);
                        if !self.can_emit_foreach_syntax(*elem_var, *iterable, *iter_var) {
                            if let Some(iv) = iter_var {
                                out.insert(*iv);
                            }
                        }
                    }
                    LoopKind::Infinite => {}
                }
                self.collect_vars_excluding_region(*body, skip, out);
            }
            Region::Switch {
                selector, cases, ..
            } => {
                self.collect_value_vars(*selector, out);
                for c in cases {
                    self.collect_vars_excluding_region(c.body, skip, out);
                }
            }
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            } => {
                self.collect_vars_excluding_region(*try_body, skip, out);
                for c in catches {
                    self.collect_vars_excluding_region(c.body, skip, out);
                }
                if let Some(f) = finally_body {
                    self.collect_vars_excluding_region(*f, skip, out);
                }
            }
            Region::TryWithResources {
                resources,
                try_body,
                catches,
                finally_body,
            } => {
                for &(rv, init) in resources {
                    out.insert(rv);
                    self.collect_value_vars(init, out);
                }
                self.collect_vars_excluding_region(*try_body, skip, out);
                for c in catches {
                    self.collect_vars_excluding_region(c.body, skip, out);
                }
                if let Some(f) = finally_body {
                    self.collect_vars_excluding_region(*f, skip, out);
                }
            }
            Region::Synchronized { monitor, body } => {
                self.collect_value_vars(*monitor, out);
                self.collect_vars_excluding_region(*body, skip, out);
            }
            Region::LabeledBlock { body, .. } => {
                self.collect_vars_excluding_region(*body, skip, out);
            }
            _ => self.collect_region_vars(rid, out, &mut dummy_w, &mut dummy_c),
        }
    }

    fn collect_region_vars(
        &self,
        rid: RegionId,
        all: &mut BTreeSet<VarId>,
        writes: &mut HashMap<VarId, usize>,
        catch_vars: &mut HashSet<VarId>,
    ) {
        match self.ir.region(rid) {
            Region::Empty | Region::Break(_) | Region::Continue(_) => {}
            Region::Block { stmts } => {
                for &sid in stmts {
                    self.collect_stmt_vars(sid, all, writes);
                }
            }
            Region::Seq(items) => {
                for &r in items {
                    self.collect_region_vars(r, all, writes, catch_vars);
                }
            }
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                self.collect_value_vars(*cond, all);
                self.collect_region_vars(*then_region, all, writes, catch_vars);
                if let Some(e) = else_region {
                    self.collect_region_vars(*e, all, writes, catch_vars);
                }
            }
            Region::Loop { kind, body, .. } => {
                match kind {
                    LoopKind::Infinite => {}
                    LoopKind::While { cond } | LoopKind::DoWhile { cond } => {
                        self.collect_value_vars(*cond, all);
                    }
                    LoopKind::For { init, cond, update } => {
                        if let Some(i) = init {
                            self.collect_stmt_vars(*i, all, writes);
                        }
                        self.collect_value_vars(*cond, all);
                        if let Some(u) = update {
                            self.collect_stmt_vars(*u, all, writes);
                        }
                    }
                    LoopKind::ForEach {
                        elem_var,
                        iterable,
                        iter_var,
                    } => {
                        all.insert(*elem_var);
                        *writes.entry(*elem_var).or_insert(0) += 1;
                        self.collect_value_vars(*iterable, all);
                        if !self.can_emit_foreach_syntax(*elem_var, *iterable, *iter_var) {
                            if let Some(iv) = iter_var {
                                all.insert(*iv);
                                *writes.entry(*iv).or_insert(0) += 1;
                            }
                        }
                    }
                }
                self.collect_region_vars(*body, all, writes, catch_vars);
            }
            Region::Switch {
                selector, cases, ..
            } => {
                self.collect_value_vars(*selector, all);
                for c in cases {
                    self.collect_region_vars(c.body, all, writes, catch_vars);
                }
            }
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            } => {
                self.collect_region_vars(*try_body, all, writes, catch_vars);
                for c in catches {
                    catch_vars.insert(c.exception_var);
                    self.collect_region_vars(c.body, all, writes, catch_vars);
                }
                if let Some(f) = finally_body {
                    self.collect_region_vars(*f, all, writes, catch_vars);
                }
            }
            Region::TryWithResources {
                resources,
                try_body,
                catches,
                finally_body,
            } => {
                for &(rv, init) in resources {
                    all.insert(rv);
                    *writes.entry(rv).or_insert(0) += 1;
                    self.collect_value_vars(init, all);
                }
                self.collect_region_vars(*try_body, all, writes, catch_vars);
                for c in catches {
                    catch_vars.insert(c.exception_var);
                    self.collect_region_vars(c.body, all, writes, catch_vars);
                }
                if let Some(f) = finally_body {
                    self.collect_region_vars(*f, all, writes, catch_vars);
                }
            }
            Region::Synchronized { monitor, body } => {
                self.collect_value_vars(*monitor, all);
                self.collect_region_vars(*body, all, writes, catch_vars);
            }
            Region::LabeledBlock { body, .. } => {
                self.collect_region_vars(*body, all, writes, catch_vars);
            }
            Region::Return(Some(v)) | Region::Throw(v) => self.collect_value_vars(*v, all),
            Region::Return(None) => {}
        }
    }

    fn collect_stmt_vars(
        &self,
        sid: StmtId,
        all: &mut BTreeSet<VarId>,
        writes: &mut HashMap<VarId, usize>,
    ) {
        match &self.ir.stmt(sid).stmt {
            Stmt::AssignVar { var, value } => {
                all.insert(*var);
                *writes.entry(*var).or_insert(0) += 1;
                if self.ir.val(*value).bound_var == Some(*var) {
                    for c in MethodIr::value_operands(&self.ir.val(*value).op) {
                        self.collect_value_vars(c, all);
                    }
                } else {
                    self.collect_value_vars(*value, all);
                }
            }
            Stmt::CompoundAssign { var, rhs, .. } => {
                all.insert(*var);
                *writes.entry(*var).or_insert(0) += 1;
                self.collect_value_vars(*rhs, all);
            }
            Stmt::IncDec { var, .. } => {
                all.insert(*var);
                *writes.entry(*var).or_insert(0) += 1;
            }
            Stmt::Eval(v) => {
                for c in MethodIr::value_operands(&self.ir.val(*v).op) {
                    self.collect_value_vars(c, all);
                }
            }
            Stmt::PutStatic { value, .. }
            | Stmt::MonitorEnter(value)
            | Stmt::MonitorExit(value) => self.collect_value_vars(*value, all),
            Stmt::PutField { object, value, .. } => {
                self.collect_value_vars(*object, all);
                self.collect_value_vars(*value, all);
            }
            Stmt::ArrayStore {
                array,
                index,
                value,
                ..
            } => {
                self.collect_value_vars(*array, all);
                self.collect_value_vars(*index, all);
                self.collect_value_vars(*value, all);
            }
            Stmt::SuperOrThisInit { args, .. } => {
                for &a in args {
                    self.collect_value_vars(a, all);
                }
            }
            Stmt::StoreSlot { .. } | Stmt::Nop => {}
        }
    }

    fn collect_stmt_read_vars(&self, sid: StmtId, out: &mut HashSet<VarId>) {
        let mut tmp = BTreeSet::new();
        let mut dummy = HashMap::new();
        self.collect_stmt_vars(sid, &mut tmp, &mut dummy);
        out.extend(tmp);
    }

    fn collect_value_vars_for_assign(&self, dst: VarId, val: ValueId, out: &mut HashSet<VarId>) {
        let mut tmp = BTreeSet::new();
        if self.ir.val(val).bound_var == Some(dst) {
            for c in MethodIr::value_operands(&self.ir.val(val).op) {
                self.collect_value_vars(c, &mut tmp);
            }
        } else {
            self.collect_value_vars(val, &mut tmp);
        }
        out.extend(tmp);
    }

    fn collect_value_vars(&self, root: ValueId, out: &mut BTreeSet<VarId>) {
        let mut stack = vec![root];
        let mut seen = HashSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some(bv) = self.ir.val(v).bound_var {
                out.insert(bv);
                continue;
            }
            match &self.ir.val(v).op {
                ValueOp::Var(vid) => {
                    out.insert(*vid);
                }
                ValueOp::Phi { .. } => {}
                op => {
                    for c in MethodIr::value_operands(op) {
                        stack.push(c);
                    }
                }
            }
        }
    }

    fn collect_captured_non_final_vars(&self, roots: &[ValueId], out: &mut BTreeSet<VarId>) {
        let mut stack: Vec<ValueId> = roots.to_vec();
        let mut seen = HashSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if self.ir.val(v).bound_var.is_some() {
                continue;
            }
            match &self.ir.val(v).op {
                ValueOp::InvokeDynamic {
                    args,
                    resolved: Some(ResolvedIndy::Lambda { .. }),
                    ..
                } => {
                    for &a in args {
                        let mut vars = BTreeSet::new();
                        self.collect_value_vars(a, &mut vars);
                        for vid in vars {
                            if !self.effectively_final_vars.contains(&vid)
                                && !self.param_overrides.contains_key(&vid)
                                && !self.cap_overrides.contains_key(&vid)
                            {
                                out.insert(vid);
                            }
                        }
                        stack.push(a);
                    }
                }
                ValueOp::NewObject {
                    class_name, args, ..
                } if self.ctx.inlineable_anons.contains_key(class_name) => {
                    for &a in args {
                        let mut vars = BTreeSet::new();
                        self.collect_value_vars(a, &mut vars);
                        for vid in vars {
                            if !self.effectively_final_vars.contains(&vid)
                                && !self.param_overrides.contains_key(&vid)
                                && !self.cap_overrides.contains_key(&vid)
                            {
                                out.insert(vid);
                            }
                        }
                        stack.push(a);
                    }
                }
                op => {
                    for c in MethodIr::value_operands(op) {
                        stack.push(c);
                    }
                }
            }
        }
    }

    fn collect_anon_complex_captures(&self, roots: &[ValueId], out: &mut Vec<ValueId>) {
        let mut stack: Vec<ValueId> = roots.to_vec();
        let mut seen = HashSet::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            if self.ir.val(v).bound_var.is_some() {
                continue;
            }
            match &self.ir.val(v).op {
                ValueOp::NewObject {
                    class_name, args, ..
                } if self.ctx.inlineable_anons.contains_key(class_name) => {
                    let plan = &self.ctx.inlineable_anons[class_name];
                    for (_, &(pidx, is_this0)) in &plan.field_captures {
                        if let Some(&a) = args.get(pidx) {
                            if is_this0 && self.is_this_value(a) {
                                continue;
                            }
                            let is_atomic = self.ir.val(a).bound_var.is_some()
                                || matches!(
                                    self.ir.val(a).op,
                                    ValueOp::Var(_) | ValueOp::Const(_) | ValueOp::Param { .. }
                                );
                            if !is_atomic
                                && !self.cap_val_overrides.contains_key(&a)
                                && !out.contains(&a)
                            {
                                out.push(a);
                            }
                        }
                    }
                    for &a in args {
                        stack.push(a);
                    }
                }
                op => {
                    for c in MethodIr::value_operands(op) {
                        stack.push(c);
                    }
                }
            }
        }
    }

    fn hoist_non_final_captures(
        &mut self,
        roots: &[ValueId],
        indent: usize,
        out: &mut String,
    ) -> (Vec<VarId>, Vec<ValueId>) {
        let mut complex_vals = Vec::new();
        self.collect_anon_complex_captures(roots, &mut complex_vals);
        let mut added_vals = Vec::with_capacity(complex_vals.len());
        for val_id in complex_vals {
            let cap_name = format!("_cap_{}", self.cap_counter);
            self.cap_counter += 1;
            let ty = self.ctx.format_type(&self.ir.val(val_id).ty);
            let rhs = reindent_multiline(&self.emit_expr(val_id, 0), indent);
            push_indent(out, indent);
            let _ = writeln!(out, "final {ty} {cap_name} = {rhs};");
            self.cap_val_overrides.insert(val_id, cap_name);
            added_vals.push(val_id);
        }

        let mut needed = BTreeSet::new();
        self.collect_captured_non_final_vars(roots, &mut needed);
        let mut added_vars = Vec::with_capacity(needed.len());
        for vid in needed {
            let vname = self.var_name(vid);
            let cap_name = format!("_ef_{}_{}", vname, self.cap_counter);
            self.cap_counter += 1;
            let ty = self.ctx.format_type(&self.ir.var(vid).ty);
            push_indent(out, indent);
            let _ = writeln!(out, "final {ty} {cap_name} = {vname};");
            self.cap_overrides.insert(vid, cap_name);
            added_vars.push(vid);
        }
        (added_vars, added_vals)
    }

    fn release_non_final_captures(&mut self, added: &(Vec<VarId>, Vec<ValueId>)) {
        for vid in &added.0 {
            self.cap_overrides.remove(vid);
        }
        for val_id in &added.1 {
            self.cap_val_overrides.remove(val_id);
        }
    }

    fn stmt_value_roots(&self, sid: StmtId) -> Vec<ValueId> {
        match &self.ir.stmt(sid).stmt {
            Stmt::Eval(v) => MethodIr::value_operands(&self.ir.val(*v).op)
                .into_iter()
                .chain(std::iter::once(*v))
                .collect(),
            Stmt::AssignVar { var, value } => {
                if self.ir.val(*value).bound_var == Some(*var) {
                    let mut roots = MethodIr::value_operands(&self.ir.val(*value).op);
                    if let ValueOp::InvokeDynamic { args, .. } | ValueOp::NewObject { args, .. } =
                        &self.ir.val(*value).op
                    {
                        roots.extend(args.iter().copied());
                    }
                    roots
                } else {
                    vec![*value]
                }
            }
            Stmt::CompoundAssign { rhs, .. }
            | Stmt::PutStatic { value: rhs, .. }
            | Stmt::MonitorEnter(rhs)
            | Stmt::MonitorExit(rhs) => vec![*rhs],
            Stmt::PutField { object, value, .. } => vec![*object, *value],
            Stmt::ArrayStore {
                array,
                index,
                value,
                ..
            } => vec![*array, *index, *value],
            Stmt::SuperOrThisInit { args, .. } => args.clone(),
            Stmt::StoreSlot { .. } | Stmt::IncDec { .. } | Stmt::Nop => Vec::new(),
        }
    }

    fn collect_stmt_non_final_captures(&self, sid: StmtId, out: &mut BTreeSet<VarId>) {
        let direct_v = match self.ir.stmt(sid).stmt {
            Stmt::Eval(v) => Some(v),
            Stmt::AssignVar { var, value } if self.ir.val(value).bound_var == Some(var) => Some(value),
            _ => None,
        };
        if let Some(dv) = direct_v {
            match &self.ir.val(dv).op {
                ValueOp::InvokeDynamic {
                    args,
                    resolved: Some(ResolvedIndy::Lambda { .. }),
                    ..
                } => {
                    for &a in args {
                        let mut vars = BTreeSet::new();
                        self.collect_value_vars(a, &mut vars);
                        for vid in vars {
                            if !self.effectively_final_vars.contains(&vid)
                                && !self.param_overrides.contains_key(&vid)
                                && !self.cap_overrides.contains_key(&vid)
                            {
                                out.insert(vid);
                            }
                        }
                    }
                }
                ValueOp::NewObject {
                    class_name, args, ..
                } if self.ctx.inlineable_anons.contains_key(class_name) => {
                    for &a in args {
                        let mut vars = BTreeSet::new();
                        self.collect_value_vars(a, &mut vars);
                        for vid in vars {
                            if !self.effectively_final_vars.contains(&vid)
                                && !self.param_overrides.contains_key(&vid)
                                && !self.cap_overrides.contains_key(&vid)
                            {
                                out.insert(vid);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let roots = self.stmt_value_roots(sid);
        self.collect_captured_non_final_vars(&roots, out);
    }

    fn emit_region(
        &mut self,
        rid: RegionId,
        indent: usize,
        is_tail_of_void: bool,
        skip_enum_super: bool,
        deferred_hoisted: &mut Option<Vec<VarId>>,
        out: &mut String,
    ) {
        let ir = self.ir;
        match ir.region(rid) {
            Region::Empty => {}
            Region::Block { stmts } => {
                for &sid in stmts {
                    if self.should_skip_stmt(sid) || matches!(ir.stmt(sid).stmt, Stmt::Nop) {
                        continue;
                    }
                    let is_super_or_this = matches!(ir.stmt(sid).stmt, Stmt::SuperOrThisInit { .. });
                    let is_super_only =
                        matches!(ir.stmt(sid).stmt, Stmt::SuperOrThisInit { is_super: true, .. });
                    let is_implicit_empty_super = matches!(
                        &ir.stmt(sid).stmt,
                        Stmt::SuperOrThisInit {
                            is_super: true,
                            args,
                            ..
                        } if args.is_empty()
                    );
                    if (is_super_only && skip_enum_super) || is_implicit_empty_super {
                        // Enum/record constructors forbid explicit `super(...)`, and raw 0-arg `super();`
                        // at the start of a constructor is implicit per JLS §8.8.7.
                        self.ctor_before_first_stmt = false;
                        if let Some(hoisted) = deferred_hoisted.take() {
                            for v in hoisted {
                                self.emit_hoisted_var_decl(v, indent, out);
                            }
                        }
                        continue;
                    }
                    if !is_super_or_this {
                        self.ctor_before_first_stmt = false;
                        // If a constructor didn't emit SuperOrThisInit before first stmt, flush hoisted vars
                        if let Some(hoisted) = deferred_hoisted.take() {
                            for v in hoisted {
                                self.emit_hoisted_var_decl(v, indent, out);
                            }
                        }
                    }
                    self.emit_stmt(sid, indent, out);
                    if is_super_or_this {
                        self.ctor_before_first_stmt = false;
                        if let Some(hoisted) = deferred_hoisted.take() {
                            for v in hoisted {
                                self.emit_hoisted_var_decl(v, indent, out);
                            }
                        }
                    }
                }
            }
            Region::Seq(items) => {
                for (i, &r) in items.iter().enumerate() {
                    let tail = is_tail_of_void && i + 1 == items.len();
                    self.emit_region(r, indent, tail, skip_enum_super, deferred_hoisted, out);
                }
            }
            Region::If {
                cond,
                then_region,
                else_region,
            } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                let added = self.hoist_non_final_captures(&[*cond], indent, out);
                let cond_s = reindent_multiline(&self.emit_bool_expr(*cond), indent);
                self.release_non_final_captures(&added);
                push_indent(out, indent);
                let _ = writeln!(out, "if ({cond_s}) {{");
                self.emit_region(*then_region, indent + 1, is_tail_of_void, false, deferred_hoisted, out);
                let mut cur_else = *else_region;
                while let Some(er) = cur_else {
                    if let Region::If {
                        cond: econd,
                        then_region: ethen,
                        else_region: eelse,
                    } = ir.region(er)
                    {
                        let mut needed = BTreeSet::new();
                        self.collect_captured_non_final_vars(&[*econd], &mut needed);
                        if needed.is_empty() {
                            push_indent(out, indent);
                            let econd_s = reindent_multiline(&self.emit_bool_expr(*econd), indent);
                            let _ = writeln!(out, "}} else if ({econd_s}) {{");
                            self.emit_region(*ethen, indent + 1, is_tail_of_void, false, deferred_hoisted, out);
                            cur_else = *eelse;
                            continue;
                        }
                    }
                    push_indent(out, indent);
                    out.push_str("} else {\n");
                    self.emit_region(er, indent + 1, is_tail_of_void, false, deferred_hoisted, out);
                    cur_else = None;
                }
                push_indent(out, indent);
                out.push_str("}\n");
            }
            Region::Loop { label, kind, body } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                if let LoopKind::ForEach {
                    elem_var,
                    iterable,
                    iter_var,
                } = kind
                {
                    let elem_ty_s = self.ctx.format_type(&ir.var(*elem_var).ty);
                    let elem_name = self.var_name(*elem_var);
                    let added = self.hoist_non_final_captures(&[*iterable], indent, out);
                    if self.can_emit_foreach_syntax(*elem_var, *iterable, *iter_var) {
                        let iter_s = reindent_multiline(&self.emit_expr(*iterable, 0), indent);
                        self.release_non_final_captures(&added);
                        push_indent(out, indent);
                        if let Some(l) = label {
                            let _ = write!(out, "L{l}: ");
                        }
                        let _ = writeln!(out, "for ({elem_ty_s} {elem_name} : {iter_s}) {{");
                        self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                        push_indent(out, indent);
                        out.push_str("}\n");
                    } else {
                        // Raw/erased Iterable with concrete element subtype: emit safe Iterator loop!
                        let iv = iter_var.unwrap();
                        let it_name = self.var_name(iv);
                        let it_ty_s = self.ctx.format_type(&ir.var(iv).ty);
                        let iter_s = reindent_multiline(&self.emit_expr(*iterable, 14), indent);
                        self.release_non_final_captures(&added);
                        push_indent(out, indent);
                        if self.for_decl_vars.contains(&iv) {
                            let _ = writeln!(out, "{it_ty_s} {it_name} = {iter_s}.iterator();");
                        } else {
                            let _ = writeln!(out, "{it_name} = {iter_s}.iterator();");
                        }
                        push_indent(out, indent);
                        if let Some(l) = label {
                            let _ = write!(out, "L{l}: ");
                        }
                        let _ = writeln!(out, "while ({it_name}.hasNext()) {{");
                        push_indent(out, indent + 1);
                        let next_expr = if ir.var(*elem_var).ty == JType::java_lang_object() {
                            format!("{it_name}.next()")
                        } else {
                            format!("({elem_ty_s}) {it_name}.next()")
                        };
                        if self.for_decl_vars.contains(elem_var) {
                            let _ = writeln!(out, "{elem_ty_s} {elem_name} = {next_expr};");
                        } else {
                            let _ = writeln!(out, "{elem_name} = {next_expr};");
                        }
                        self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                        push_indent(out, indent);
                        out.push_str("}\n");
                    }
                    return;
                }
                push_indent(out, indent);
                if let Some(l) = label {
                    let _ = write!(out, "L{l}: ");
                }
                match kind {
                    LoopKind::Infinite => {
                        out.push_str("while (true) {\n");
                        self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                        push_indent(out, indent);
                        out.push_str("}\n");
                    }
                    LoopKind::While { cond } => {
                        let _ = writeln!(out, "while ({}) {{", self.emit_bool_expr(*cond));
                        self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                        push_indent(out, indent);
                        out.push_str("}\n");
                    }
                    LoopKind::DoWhile { cond } => {
                        out.push_str("do {\n");
                        self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                        push_indent(out, indent);
                        let _ = writeln!(out, "}} while ({});", self.emit_bool_expr(*cond));
                    }
                    LoopKind::For { init, cond, update } => {
                        let init_s = init
                            .map(|s| self.format_for_clause_stmt(s, true))
                            .unwrap_or_default();
                        let cond_s = self.emit_bool_expr(*cond);
                        let upd_s = update
                            .map(|s| self.format_for_clause_stmt(s, false))
                            .unwrap_or_default();
                        let _ = writeln!(out, "for ({init_s}; {cond_s}; {upd_s}) {{");
                        self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                        push_indent(out, indent);
                        out.push_str("}\n");
                    }
                    LoopKind::ForEach { .. } => unreachable!(),
                }
            }
            Region::Switch {
                label,
                selector,
                cases,
            } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                // Check for javac `$SwitchMap$` / ECJ `$SWITCH_TABLE$` enum switch restoration!
                if let Some((enum_expr, table)) = self.try_match_enum_switch(*selector, cases) {
                    let added = self.hoist_non_final_captures(&[enum_expr], indent, out);
                    let sel_s = reindent_multiline(&self.emit_expr(enum_expr, 0), indent);
                    self.release_non_final_captures(&added);
                    push_indent(out, indent);
                    if let Some(l) = label {
                        let _ = write!(out, "L{l}: ");
                    }
                    let _ = writeln!(out, "switch ({sel_s}) {{");
                    for c in cases {
                        for k in &c.keys {
                            if let SwitchCaseKey::Int(ci) = *k {
                                if let Some(cname) = table.case_to_const.get(&ci) {
                                    push_indent(out, indent + 1);
                                    let _ = writeln!(out, "case {}:", sanitize_member_ident(cname));
                                }
                            }
                        }
                        if c.is_default {
                            push_indent(out, indent + 1);
                            out.push_str("default:\n");
                        }
                        self.emit_region(c.body, indent + 2, false, false, deferred_hoisted, out);
                    }
                    push_indent(out, indent);
                    out.push_str("}\n");
                    return;
                }
                let added = self.hoist_non_final_captures(&[*selector], indent, out);
                let sel_s = reindent_multiline(&self.emit_expr(*selector, 0), indent);
                self.release_non_final_captures(&added);
                push_indent(out, indent);
                if let Some(l) = label {
                    let _ = write!(out, "L{l}: ");
                }
                let _ = writeln!(out, "switch ({sel_s}) {{");
                for c in cases {
                    for k in &c.keys {
                        push_indent(out, indent + 1);
                        match k {
                            SwitchCaseKey::Int(n) => {
                                let _ = writeln!(out, "case {}:", format_int_literal(*n));
                            }
                            SwitchCaseKey::String(s) => {
                                let _ = writeln!(out, "case {}:", format_string_literal(s));
                            }
                        }
                    }
                    if c.is_default {
                        push_indent(out, indent + 1);
                        out.push_str("default:\n");
                    }
                    self.emit_region(c.body, indent + 2, false, false, deferred_hoisted, out);
                }
                push_indent(out, indent);
                out.push_str("}\n");
            }
            Region::TryCatch {
                try_body,
                catches,
                finally_body,
            } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                let try_tail = is_tail_of_void && finally_body.is_none();
                push_indent(out, indent);
                out.push_str("try {\n");
                self.emit_region(*try_body, indent + 1, try_tail, false, deferred_hoisted, out);
                for c in catches {
                    let ct = c
                        .catch_type
                        .as_deref()
                        .map(|s| self.ctx.format_class_ref(s))
                        .unwrap_or_else(|| "Throwable".to_string());
                    let vname = self.var_name(c.exception_var);
                    push_indent(out, indent);
                    if self.escaped_catch_vars.contains(&c.exception_var) {
                        let tmp_ex = format!("_ex_{vname}");
                        let _ = writeln!(out, "}} catch ({ct} {tmp_ex}) {{");
                        push_indent(out, indent + 1);
                        let _ = writeln!(out, "{vname} = {tmp_ex};");
                    } else {
                        let _ = writeln!(out, "}} catch ({ct} {vname}) {{");
                    }
                    self.emit_region(c.body, indent + 1, try_tail, false, deferred_hoisted, out);
                }
                if let Some(fb) = finally_body {
                    push_indent(out, indent);
                    out.push_str("} finally {\n");
                    self.emit_region(*fb, indent + 1, false, false, deferred_hoisted, out);
                }
                push_indent(out, indent);
                out.push_str("}\n");
            }
            Region::TryWithResources {
                resources,
                try_body,
                catches,
                finally_body,
            } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                let init_roots: Vec<ValueId> = resources.iter().map(|&(_, init)| init).collect();
                let added = self.hoist_non_final_captures(&init_roots, indent, out);
                let mut res_decls = Vec::with_capacity(resources.len());
                for &(rv, init) in resources {
                    let ty_s = self.ctx.format_type(&ir.var(rv).ty);
                    let rname = self.var_name(rv);
                    let rhs = reindent_multiline(&self.emit_assign_rhs(rv, init), indent);
                    res_decls.push(format!("{ty_s} {rname} = {rhs}"));
                }
                self.release_non_final_captures(&added);
                let try_tail = is_tail_of_void && finally_body.is_none();
                push_indent(out, indent);
                if res_decls.len() == 1 {
                    let _ = writeln!(out, "try ({}) {{", res_decls[0]);
                } else {
                    out.push_str("try (");
                    for (ri, decl) in res_decls.iter().enumerate() {
                        if ri > 0 {
                            out.push_str(";\n");
                            push_indent(out, indent);
                            out.push_str("     ");
                        }
                        out.push_str(decl);
                    }
                    out.push_str(") {\n");
                }
                self.emit_region(*try_body, indent + 1, try_tail, false, deferred_hoisted, out);
                for c in catches {
                    let ct = c
                        .catch_type
                        .as_deref()
                        .map(|s| self.ctx.format_class_ref(s))
                        .unwrap_or_else(|| "Throwable".to_string());
                    let vname = self.var_name(c.exception_var);
                    push_indent(out, indent);
                    if self.escaped_catch_vars.contains(&c.exception_var) {
                        let tmp_ex = format!("_ex_{vname}");
                        let _ = writeln!(out, "}} catch ({ct} {tmp_ex}) {{");
                        push_indent(out, indent + 1);
                        let _ = writeln!(out, "{vname} = {tmp_ex};");
                    } else {
                        let _ = writeln!(out, "}} catch ({ct} {vname}) {{");
                    }
                    self.emit_region(c.body, indent + 1, try_tail, false, deferred_hoisted, out);
                }
                if let Some(fb) = finally_body {
                    push_indent(out, indent);
                    out.push_str("} finally {\n");
                    self.emit_region(*fb, indent + 1, false, false, deferred_hoisted, out);
                }
                push_indent(out, indent);
                out.push_str("}\n");
            }
            Region::Synchronized { monitor, body } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                let added = self.hoist_non_final_captures(&[*monitor], indent, out);
                let mon_s = reindent_multiline(&self.emit_expr(*monitor, 0), indent);
                self.release_non_final_captures(&added);
                push_indent(out, indent);
                let _ = writeln!(out, "synchronized ({mon_s}) {{");
                self.emit_region(*body, indent + 1, is_tail_of_void, false, deferred_hoisted, out);
                push_indent(out, indent);
                out.push_str("}\n");
            }
            Region::LabeledBlock { label, body } => {
                if let Some(hoisted) = deferred_hoisted.take() {
                    for v in hoisted {
                        self.emit_hoisted_var_decl(v, indent, out);
                    }
                }
                push_indent(out, indent);
                let _ = writeln!(out, "L{label}: {{");
                self.emit_region(*body, indent + 1, false, false, deferred_hoisted, out);
                push_indent(out, indent);
                out.push_str("}\n");
            }
            Region::Break(label) => {
                push_indent(out, indent);
                match label {
                    Some(l) => { let _ = writeln!(out, "break L{l};"); }
                    None => out.push_str("break;\n"),
                }
            }
            Region::Continue(label) => {
                push_indent(out, indent);
                match label {
                    Some(l) => { let _ = writeln!(out, "continue L{l};"); }
                    None => out.push_str("continue;\n"),
                }
            }
            Region::Return(opt_val) => match opt_val {
                Some(v) => {
                    let added = self.hoist_non_final_captures(&[*v], indent, out);
                    let raw_expr = self.emit_coerced_expr(*v, &ir.return_type, 0);
                    let expr = if let Some(ref cast_ty) = self.generic_return_cast {
                        if matches!(ir.val(*v).op, ValueOp::Const(Literal::Null)) {
                            raw_expr
                        } else {
                            format!("({cast_ty}) ({raw_expr})")
                        }
                    } else if let Some(ref raw_ret) = self.generic_return_raw_erased {
                        let needs_raw_ret_cast = self.is_this_value(*v)
                            || self.receiver_has_tv_or_wildcard(*v)
                            || matches!(
                                &ir.val(*v).op,
                                ValueOp::Invoke {
                                    owner, name, args, ..
                                } if args.iter().any(|&a| self.receiver_has_tv_or_wildcard(a))
                                    || self.ctx.index.method_has_tv_or_wildcard_param(
                                        owner,
                                        name,
                                        args.len(),
                                    )
                            );
                        if needs_raw_ret_cast {
                            format!("({raw_ret}) ({raw_expr})")
                        } else {
                            raw_expr
                        }
                    } else {
                        raw_expr
                    };
                    let expr = reindent_multiline(&expr, indent);
                    self.release_non_final_captures(&added);
                    push_indent(out, indent);
                    let _ = writeln!(out, "return {expr};");
                }
                None => {
                    if !(is_tail_of_void && ir.return_type == JType::Void) && !ir.is_clinit {
                        push_indent(out, indent);
                        out.push_str("return;\n");
                    }
                }
            },
            Region::Throw(ex) => {
                let added = self.hoist_non_final_captures(&[*ex], indent, out);
                push_indent(out, indent);
                let ex_val = ir.val(*ex);
                let expr = if matches!(ex_val.op, ValueOp::Const(Literal::Null)) {
                    "null".to_string()
                } else if ex_val.ty == JType::java_lang_object()
                    || ex_val.ty == JType::Null
                    || ex_val.ty == JType::Unknown
                {
                    format!("(RuntimeException) {}", self.emit_expr(*ex, 12))
                } else {
                    self.emit_expr(*ex, 0)
                };
                self.release_non_final_captures(&added);
                let expr = reindent_multiline(&expr, indent);
                let _ = writeln!(out, "throw {expr};");
            }
        }
    }

    fn try_match_enum_switch(
        &self,
        selector: ValueId,
        cases: &[SwitchCaseRegion],
    ) -> Option<(ValueId, &'b EnumSwitchTable)> {
        if self.ctx.enum_switch_maps.is_empty() || self.ir.val(selector).bound_var.is_some() {
            return None;
        }
        let (enum_expr, table) = match &self.ir.val(selector).op {
            // Pattern A: javac `$SwitchMap$[e.ordinal()]` / ECJ `$SWITCH_TABLE$()[e.ordinal()]`
            ValueOp::ArrayLoad { array, index, .. } => {
                if self.ir.val(*array).bound_var.is_some() || self.ir.val(*index).bound_var.is_some()
                {
                    return None;
                }
                let table_key = match &self.ir.val(*array).op {
                    ValueOp::GetStatic { owner, name, .. } => (owner.clone(), name.clone()),
                    ValueOp::Invoke {
                        kind: InvokeKind::Static,
                        owner,
                        name,
                        args,
                        ..
                    } if args.is_empty() => (owner.clone(), name.clone()),
                    _ => return None,
                };
                let table = self.ctx.enum_switch_maps.get(&table_key)?;
                let ValueOp::Invoke {
                    name: ord_name,
                    receiver: Some(enum_expr),
                    args: ord_args,
                    ..
                } = &self.ir.val(*index).op
                else {
                    return None;
                };
                if ord_name != "ordinal" || !ord_args.is_empty() {
                    return None;
                }
                (*enum_expr, table)
            }
            // Pattern B: JDK 21+ javac same-compilation-unit `switch (e.ordinal())`
            ValueOp::Invoke {
                name: ord_name,
                receiver: Some(enum_expr),
                args: ord_args,
                ..
            } if ord_name == "ordinal" && ord_args.is_empty() => {
                let JType::Object(ecls) = &self.ir.val(*enum_expr).ty else {
                    return None;
                };
                let table = self
                    .ctx
                    .enum_switch_maps
                    .get(&(ecls.clone(), "<ordinal>".to_string()))?;
                (*enum_expr, table)
            }
            _ => return None,
        };
        // Ensure the selector expression has exact static type equal to `table.enum_class`!
        if self.ir.val(enum_expr).ty != JType::Object(table.enum_class.clone()) {
            return None;
        }
        // Verify every case key maps cleanly to a unique enum constant name in `table`
        let mut seen_consts = HashSet::new();
        let mut has_any_key = false;
        for c in cases {
            for k in &c.keys {
                let SwitchCaseKey::Int(ci) = *k else {
                    return None;
                };
                let cname = table.case_to_const.get(&ci)?;
                if !seen_consts.insert(cname.as_str()) {
                    return None;
                }
                has_any_key = true;
            }
        }
        if !has_any_key {
            return None;
        }
        Some((enum_expr, table))
    }

    fn format_for_clause_stmt(&self, sid: StmtId, is_init: bool) -> String {
        match &self.ir.stmt(sid).stmt {
            Stmt::AssignVar { var, value } => {
                let vd = self.ir.var(*var);
                let vname = self.var_name(*var);
                let rhs = self.emit_assign_rhs(*var, *value);
                if is_init && self.for_decl_vars.contains(var) {
                    format!("{} {vname} = {rhs}", self.ctx.format_type(&vd.ty))
                } else {
                    format!("{vname} = {rhs}")
                }
            }
            Stmt::IncDec { var, delta } => {
                let name = self.var_name(*var);
                if *delta == 1 {
                    format!("{name}++")
                } else if *delta == -1 {
                    format!("{name}--")
                } else if *delta > 0 {
                    format!("{name} += {delta}")
                } else {
                    format!("{name} -= {}", -delta)
                }
            }
            Stmt::CompoundAssign { var, op, rhs } => {
                let name = self.var_name(*var);
                format!("{name} {}= {}", binop_str(*op), self.emit_expr(*rhs, 0))
            }
            _ => String::new(),
        }
    }

    fn emit_stmt(&mut self, sid: StmtId, indent: usize, out: &mut String) {
        if self.should_skip_stmt(sid) {
            return;
        }
        // Hoist `final` copies for any complex captured anon args & non-effectively-final locals in this stmt
        // (never before `SuperOrThisInit` in a constructor, where statements before `super(...)` are forbidden).
        let added = if !matches!(self.ir.stmt(sid).stmt, Stmt::SuperOrThisInit { .. }) {
            let mut stmt_roots = self.stmt_value_roots(sid);
            match self.ir.stmt(sid).stmt {
                Stmt::Eval(v) => stmt_roots.push(v),
                Stmt::AssignVar { var, value } if self.ir.val(value).bound_var == Some(var) => {
                    stmt_roots.push(value);
                }
                _ => {}
            }
            let mut complex_vals = Vec::new();
            for &r in &stmt_roots {
                if let ValueOp::NewObject {
                    class_name, args, ..
                } = &self.ir.val(r).op
                {
                    if let Some(plan) = self.ctx.inlineable_anons.get(class_name) {
                        for (_, &(pidx, is_this0)) in &plan.field_captures {
                            if let Some(&a) = args.get(pidx) {
                                if is_this0 && self.is_this_value(a) {
                                    continue;
                                }
                                let is_atomic = self.ir.val(a).bound_var.is_some()
                                    || matches!(
                                        self.ir.val(a).op,
                                        ValueOp::Var(_) | ValueOp::Const(_) | ValueOp::Param { .. }
                                    );
                                if !is_atomic
                                    && !self.cap_val_overrides.contains_key(&a)
                                    && !complex_vals.contains(&a)
                                {
                                    complex_vals.push(a);
                                }
                            }
                        }
                    }
                }
            }
            self.collect_anon_complex_captures(&stmt_roots, &mut complex_vals);
            let mut added_vals = Vec::with_capacity(complex_vals.len());
            for val_id in complex_vals {
                let cap_name = format!("_cap_{}", self.cap_counter);
                self.cap_counter += 1;
                let ty = self.ctx.format_type(&self.ir.val(val_id).ty);
                let rhs = reindent_multiline(&self.emit_expr(val_id, 0), indent);
                push_indent(out, indent);
                let _ = writeln!(out, "final {ty} {cap_name} = {rhs};");
                self.cap_val_overrides.insert(val_id, cap_name);
                added_vals.push(val_id);
            }

            let mut needed = BTreeSet::new();
            self.collect_stmt_non_final_captures(sid, &mut needed);
            let mut added_vars = Vec::with_capacity(needed.len());
            for vid in needed {
                let vname = self.var_name(vid);
                let cap_name = format!("_ef_{}_{}", vname, self.cap_counter);
                self.cap_counter += 1;
                let ty = self.ctx.format_type(&self.ir.var(vid).ty);
                push_indent(out, indent);
                let _ = writeln!(out, "final {ty} {cap_name} = {vname};");
                self.cap_overrides.insert(vid, cap_name);
                added_vars.push(vid);
            }
            (added_vars, added_vals)
        } else {
            (Vec::new(), Vec::new())
        };

        let ir = self.ir;
        match &ir.stmt(sid).stmt {
            Stmt::Nop | Stmt::StoreSlot { .. } => {}
            Stmt::Eval(v) => {
                // Only valid Java expression statements can stand alone; wrap casts/non-stmt exprs if needed.
                let is_valid_expr_stmt = matches!(
                    ir.val(*v).op,
                    ValueOp::Invoke { .. }
                        | ValueOp::NewObject { .. }
                        | ValueOp::InvokeDynamic { .. }
                );
                let is_poly_cast = matches!(
                    &ir.val(*v).op,
                    ValueOp::Invoke {
                        owner, ret_type, ..
                    } if (owner == "java/lang/invoke/VarHandle"
                        || owner == "java/lang/invoke/MethodHandle")
                        && *ret_type != JType::Void
                        && *ret_type != JType::java_lang_object()
                        && *ret_type != JType::Unknown
                );
                let expr = reindent_multiline(&self.emit_value_op(*v, 0), indent);
                push_indent(out, indent);
                if (is_valid_expr_stmt && !is_poly_cast) || ir.val(*v).ty == JType::Void {
                    let _ = writeln!(out, "{expr};");
                } else {
                    // Preserve side-effecting non-call or cast-wrapped expression (e.g. VarHandle compareAndSet / checkcast)
                    let ty = self.ctx.format_type(&ir.val(*v).ty);
                    let _ = writeln!(out, "{ty} _unused_{} = {expr};", sid.0);
                }
            }
            Stmt::AssignVar { var, value } => {
                let vd = ir.var(*var);
                let vname = self.var_name(*var);
                let rhs = reindent_multiline(&self.emit_assign_rhs(*var, *value), indent);
                push_indent(out, indent);
                if self.inline_decl_stmts.contains(&sid) {
                    let _ = writeln!(out, "{} {vname} = {rhs};", self.ctx.format_type(&vd.ty));
                } else {
                    let _ = writeln!(out, "{vname} = {rhs};");
                }
            }
            Stmt::CompoundAssign { var, op, rhs } => {
                let name = self.var_name(*var);
                let var_ty = &ir.var(*var).ty;
                let rhs_s = if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor) {
                    reindent_multiline(&self.emit_coerced_expr(*rhs, var_ty, 0), indent)
                } else {
                    reindent_multiline(&self.emit_expr(*rhs, 0), indent)
                };
                push_indent(out, indent);
                let _ = writeln!(out, "{name} {}= {rhs_s};", binop_str(*op));
            }
            Stmt::IncDec { var, delta } => {
                let name = self.var_name(*var);
                push_indent(out, indent);
                if *delta == 1 {
                    let _ = writeln!(out, "{name}++;");
                } else if *delta == -1 {
                    let _ = writeln!(out, "{name}--;");
                } else if *delta > 0 {
                    let _ = writeln!(out, "{name} += {delta};");
                } else {
                    let _ = writeln!(out, "{name} -= {};", -delta);
                }
            }
            Stmt::PutStatic {
                owner,
                name,
                field_type,
                value,
            } => {
                let sname = sanitize_member_ident(name);
                let lhs = if owner == &ir.class_name && ir.is_clinit {
                    sname
                } else if owner == &ir.class_name {
                    format!("{}.{sname}", self_class_decl_name(owner))
                } else {
                    format!("{}.{sname}", self.ctx.format_class_ref(owner))
                };
                let rhs = reindent_multiline(&self.emit_coerced_expr(*value, field_type, 0), indent);
                push_indent(out, indent);
                let _ = writeln!(out, "{lhs} = {rhs};");
            }
            Stmt::PutField {
                object,
                owner,
                name,
                field_type,
                value,
            } => {
                let recv = reindent_multiline(&self.emit_receiver(*object, owner), indent);
                let mut rhs = self.emit_coerced_expr(*value, field_type, 0);
                if owner == &ir.class_name && !matches!(ir.val(*value).op, ValueOp::Const(Literal::Null)) {
                    if let Some(fs) = self.field_type_sigs.and_then(|m| m.get(name.as_str())) {
                        if type_sig_needs_return_cast(fs) {
                            let cast_s = format_type_sig(fs, &|s| self.ctx.format_class_ref(s));
                            rhs = format!("({cast_s}) ({rhs})");
                        } else if matches!(fs, JavaTypeSig::Class(ct) if !ct.base_args.is_empty())
                            && (self.receiver_has_tv_or_wildcard(*value)
                                || matches!(ir.val(*value).op, ValueOp::Invoke { .. }))
                        {
                            let raw_s = self.ctx.format_type(field_type);
                            rhs = format!("({raw_s}) ({rhs})");
                        }
                    }
                }
                let rhs = reindent_multiline(&rhs, indent);
                push_indent(out, indent);
                let _ = writeln!(out, "{recv}.{} = {rhs};", sanitize_member_ident(name));
            }
            Stmt::ArrayStore {
                array,
                index,
                elem_type,
                value,
            } => {
                let arr_s = self.emit_array_ref(*array, elem_type);
                let idx_s = self.emit_expr(*index, 0);
                let val_s = reindent_multiline(&self.emit_coerced_expr(*value, elem_type, 0), indent);
                push_indent(out, indent);
                let _ = writeln!(out, "{arr_s}[{idx_s}] = {val_s};");
            }
            Stmt::SuperOrThisInit {
                is_super,
                args,
                arg_types,
            } => {
                push_indent(out, indent);
                let kw = if *is_super { "super" } else { "this" };
                let target_cls = if *is_super {
                    ir.super_name.as_deref()
                } else {
                    Some(ir.class_name.as_str())
                };
                // Strip synthetic enclosing-instance first arg (`this$0`) when invoking a non-static
                // inner class's `super(...)` or `this(...)` constructor (JLS §8.8.7.1).
                let mut start_idx = 0usize;
                let mut qualifier: Option<String> = None;
                if let Some(tcls) = target_cls {
                    if let Some(enclosing) = self.ctx.index.non_static_enclosing(tcls) {
                        if !args.is_empty()
                            && arg_types.first() == Some(&JType::Object(enclosing.to_string()))
                        {
                            start_idx = 1;
                            let is_implicit_outer = self.is_outer_this_value(args[0])
                                || (self.is_this_value(args[0]) && ir.class_name == enclosing);
                            if *is_super && !is_implicit_outer {
                                qualifier = Some(self.emit_expr(args[0], 14));
                            }
                        }
                    }
                }
                let ctor_indexed = target_cls.map_or(false, |tcls| self.ctx.index.has_class(tcls));
                let ctor_varargs = target_cls.map_or(false, |tcls| {
                    self.ctx.index.is_varargs(tcls, "<init>", args.len())
                });
                let arg_list: Vec<String> = args[start_idx..]
                    .iter()
                    .zip(arg_types[start_idx..].iter())
                    .enumerate()
                    .map(|(off, (&a, ty))| {
                        let pi = start_idx + off;
                        let is_vararg_pos = ctor_varargs && pi + 1 == args.len();
                        let ambig = target_cls.map_or(true, |tcls| {
                            self.ctx.index.param_is_ambiguous(tcls, "<init>", args.len(), pi)
                        });
                        let cast_null = ambig
                            || is_vararg_pos
                            || (!ctor_indexed && *ty != JType::java_lang_object());
                        self.emit_coerced_arg(a, ty, cast_null)
                    })
                    .collect();
                let rendered = if let Some(q) = qualifier {
                    format!("{q}.{kw}({});", arg_list.join(", "))
                } else {
                    format!("{kw}({});", arg_list.join(", "))
                };
                let _ = writeln!(out, "{}", reindent_multiline(&rendered, indent));
            }
            Stmt::MonitorEnter(_) | Stmt::MonitorExit(_) => {
                // Unstructured monitor ops omitted to preserve compilability if not matched as synchronized
            }
        }
        self.release_non_final_captures(&added);
    }

    fn emit_assign_rhs(&self, dst: VarId, value: ValueId) -> String {
        let target_ty = &self.ir.var(dst).ty;
        if self.ir.val(value).bound_var == Some(dst) {
            // Defining statement for `dst`: emit the underlying operation, NOT `dst`'s own name!
            let raw = self.emit_value_op(value, 0);
            self.coerce_rendered(raw, &self.ir.val(value).ty, target_ty, value, 0)
        } else {
            self.emit_coerced_expr(value, target_ty, 0)
        }
    }

    fn emit_bool_expr(&self, v: ValueId) -> String {
        self.emit_coerced_expr(v, &JType::Boolean, 0)
    }

    fn emit_coerced_arg(&self, v: ValueId, target_ty: &JType, cast_null: bool) -> String {
        if matches!(self.ir.val(v).op, ValueOp::Const(Literal::Null))
            && target_ty.is_reference()
            && *target_ty != JType::Null
        {
            if cast_null {
                return format!("({}) null", self.ctx.format_type(target_ty));
            }
            return "null".to_string();
        }
        self.emit_coerced_expr(v, target_ty, 0)
    }

    fn emit_coerced_expr(&self, v: ValueId, target_ty: &JType, parent_prec: u8) -> String {
        let src_ty = &self.ir.val(v).ty;
        if *target_ty == JType::Boolean {
            if *src_ty == JType::Boolean {
                return self.emit_expr(v, parent_prec);
            }
            if let ValueOp::Const(Literal::Int(n)) = self.ir.val(v).op {
                return if n != 0 { "true" } else { "false" }.to_string();
            }
            let inner = self.emit_expr(v, 7);
            let res = format!("{inner} != 0");
            return wrap_prec(res, 7, parent_prec);
        }
        let raw = self.emit_expr(v, parent_prec);
        self.coerce_rendered(raw, src_ty, target_ty, v, parent_prec)
    }

    fn coerce_rendered(
        &self,
        raw: String,
        src_ty: &JType,
        target_ty: &JType,
        v: ValueId,
        parent_prec: u8,
    ) -> String {
        if src_ty == target_ty || *target_ty == JType::Unknown || *target_ty == JType::Void {
            return raw;
        }
        if *target_ty == JType::Boolean {
            if let ValueOp::Const(Literal::Int(n)) = self.ir.val(v).op {
                return if n != 0 { "true" } else { "false" }.to_string();
            }
            return wrap_prec(format!("{raw} != 0"), 7, parent_prec);
        }
        if *src_ty == JType::Boolean && target_ty.is_primitive() {
            let expr = format!("({raw} ? 1 : 0)");
            if target_ty.is_sub_int() {
                return wrap_prec(format!("({}) {expr}", self.ctx.format_type(target_ty)), 12, parent_prec);
            }
            return expr;
        }
        if target_ty.is_sub_int() {
            if let ValueOp::Const(Literal::Int(n)) = self.ir.val(v).op {
                if *target_ty == JType::Char {
                    return format_char_literal(n as u16);
                }
            }
            let inner = if self.ir.val(v).bound_var.is_some()
                || matches!(
                    self.ir.val(v).op,
                    ValueOp::Const(_) | ValueOp::Param { .. } | ValueOp::Var(_)
                ) {
                raw
            } else {
                format!("({raw})")
            };
            return wrap_prec(
                format!("({}) {inner}", self.ctx.format_type(target_ty)),
                12,
                parent_prec,
            );
        }
        // Narrowing from Object to specific ref type if checkcast was absent
        if *src_ty == JType::java_lang_object()
            && target_ty.is_reference()
            && *target_ty != JType::java_lang_object()
            && *target_ty != JType::Null
        {
            return wrap_prec(
                format!("({}) ({raw})", self.ctx.format_type(target_ty)),
                12,
                parent_prec,
            );
        }
        raw
    }

    fn receiver_has_tv_or_wildcard(&self, obj: ValueId) -> bool {
        self.receiver_has_tv_or_wildcard_inner(obj, 0)
    }

    fn receiver_has_tv_or_wildcard_inner(&self, obj: ValueId, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        if let Some(bv) = self.ir.val(obj).bound_var {
            if self.tv_or_wildcard_vars.contains(&bv) {
                return true;
            }
        }
        match &self.ir.val(obj).op {
            ValueOp::Var(vid) => self.tv_or_wildcard_vars.contains(vid),
            ValueOp::GetField { owner, name, .. } | ValueOp::GetStatic { owner, name, .. } => {
                if owner == &self.ir.class_name {
                    if let Some(fs) = self.field_type_sigs.and_then(|m| m.get(name.as_str())) {
                        if type_sig_has_tv_or_wildcard(fs) {
                            return true;
                        }
                    }
                }
                self.ctx.index.field_has_tv_or_wildcard(owner, name)
            }
            ValueOp::Invoke {
                owner,
                name,
                args,
                receiver,
                ..
            } => {
                self.ctx
                    .index
                    .method_return_has_tv_or_wildcard(owner, name, args.len())
                    || receiver.map_or(false, |r| self.receiver_has_tv_or_wildcard_inner(r, depth + 1))
            }
            _ => false,
        }
    }

    /// True if `v` is a generic static factory call (e.g. `Box.of(rawObj)`) or an instance call
    /// chain rooted at one (e.g. `Node.empty().assoc(rawK, rawV)`), whose inferred type arguments
    /// can default to `Object` and conflict with an enclosing parameterized formal under JLS §18.5.2.
    fn is_generic_static_factory_or_chain(&self, v: ValueId) -> bool {
        let mut cur = v;
        for _ in 0..8 {
            match &self.ir.val(cur).op {
                ValueOp::Invoke {
                    kind: InvokeKind::Static,
                    owner,
                    name,
                    args,
                    ..
                } => {
                    return self.ctx.index.method_has_type_params(owner, name, args.len());
                }
                ValueOp::Invoke {
                    receiver: Some(r), ..
                } => {
                    cur = *r;
                }
                _ => return false,
            }
        }
        false
    }

    fn emit_receiver(&self, obj: ValueId, owner: &str) -> String {
        let obj_ty = &self.ir.val(obj).ty;
        let needs_cast = owner != "java/lang/Object"
            && matches!(obj_ty, JType::Object(c) if c == "java/lang/Object")
            || matches!(obj_ty, JType::Null | JType::Unknown);
        if needs_cast {
            format!(
                "(({}) {})",
                self.ctx.format_class_ref(owner),
                self.emit_expr(obj, 12)
            )
        } else {
            self.emit_expr(obj, 14)
        }
    }

    fn emit_array_ref(&self, arr: ValueId, elem_type: &JType) -> String {
        let ty = &self.ir.val(arr).ty;
        if matches!(ty, JType::Array { .. }) {
            self.emit_expr(arr, 14)
        } else {
            let arr_ty = JType::array_of(elem_type.clone(), 1);
            format!(
                "(({}) {})",
                self.ctx.format_type(&arr_ty),
                self.emit_expr(arr, 12)
            )
        }
    }

    fn emit_captured_expr(&self, v: ValueId, parent_prec: u8) -> String {
        if let Some(cap) = self.cap_val_overrides.get(&v) {
            return cap.clone();
        }
        if let Some(bv) = self.ir.val(v).bound_var {
            if let Some(cap) = self.cap_overrides.get(&bv) {
                return cap.clone();
            }
        }
        if let ValueOp::Var(vid) = self.ir.val(v).op {
            if let Some(cap) = self.cap_overrides.get(&vid) {
                return cap.clone();
            }
        }
        if !self.cap_overrides.is_empty() {
            let mut merged = self.param_overrides.clone();
            for (&k, val) in &self.cap_overrides {
                merged.insert(k, val.clone());
            }
            let view = MethodEmitter {
                ctx: self.ctx,
                ir: self.ir,
                lambda_irs: self.lambda_irs,
                enclosing_simple: self.enclosing_simple.clone(),
                outer_this_param_var: self.outer_this_param_var,
                field_overrides: self.field_overrides.clone(),
                active_anons: self.active_anons.clone(),
                param_overrides: merged,
                enclosing_names: self.enclosing_names.clone(),
                inline_decl_vars: HashSet::new(),
                inline_decl_stmts: HashSet::new(),
                ctor_before_first_stmt: false,
                for_decl_vars: HashSet::new(),
                effectively_final_vars: HashSet::new(),
                cap_overrides: HashMap::new(),
                cap_val_overrides: HashMap::new(),
                escaped_catch_vars: HashSet::new(),
                generic_return_cast: None,
                generic_return_raw_erased: None,
                field_type_sigs: None,
                param_type_sigs: HashMap::new(),
                in_scope_type_vars: self.in_scope_type_vars.clone(),
                tv_or_wildcard_vars: self.tv_or_wildcard_vars.clone(),
                method_has_tv_throws: self.method_has_tv_throws,
                has_class_type_vars: self.has_class_type_vars,
                cap_counter: 0,
            };
            return view.emit_expr(v, parent_prec);
        }
        self.emit_expr(v, parent_prec)
    }

    fn emit_expr(&self, v: ValueId, parent_prec: u8) -> String {
        if let Some(bv) = self.ir.val(v).bound_var {
            return self.format_var(bv);
        }
        self.emit_value_op(v, parent_prec)
    }

    fn format_var(&self, var: VarId) -> String {
        if let Some(ov) = self.param_overrides.get(&var) {
            return ov.clone();
        }
        self.ir.var(var).name.clone()
    }

    fn emit_value_op(&self, v: ValueId, parent_prec: u8) -> String {
        let vd = self.ir.val(v);
        match &vd.op {
            ValueOp::Param { is_this: true, .. } => "this".to_string(),
            ValueOp::Param { .. } | ValueOp::CaughtException { .. } | ValueOp::Phi { .. } => vd
                .bound_var
                .map(|bv| self.format_var(bv))
                .unwrap_or_else(|| format!("_v{}", v.0)),
            ValueOp::Var(vid) => self.format_var(*vid),
            ValueOp::LoadSlot { slot } => format!("_slot{slot}"),
            ValueOp::Const(lit) => match lit {
                Literal::Null => "null".to_string(),
                Literal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
                Literal::Int(n) => {
                    if vd.ty == JType::Boolean {
                        if *n != 0 { "true" } else { "false" }.to_string()
                    } else if vd.ty == JType::Char {
                        format_char_literal(*n as u16)
                    } else {
                        format_int_literal(*n)
                    }
                }
                Literal::Long(l) => format_long_literal(*l),
                Literal::Float(f) => format_float_literal(*f),
                Literal::Double(d) => format_double_literal(*d),
                Literal::String(s) => format_string_literal(s),
                Literal::Class(cty) => format!("{}.class", self.ctx.format_type(cty)),
            },
            ValueOp::Unary { op, operand } => match op {
                UnaryOp::Neg => {
                    let inner = self.emit_expr(*operand, 12);
                    let res = if inner.starts_with('-') {
                        format!("-({inner})")
                    } else {
                        format!("-{inner}")
                    };
                    wrap_prec(res, 12, parent_prec)
                }
                UnaryOp::Not => {
                    let inner = self.emit_coerced_expr(*operand, &JType::Boolean, 12);
                    wrap_prec(format!("!{inner}"), 12, parent_prec)
                }
                UnaryOp::BitNot => {
                    let inner = self.emit_expr(*operand, 12);
                    wrap_prec(format!("~{inner}"), 12, parent_prec)
                }
            },
            ValueOp::Binary { op, lhs, rhs } => {
                // Standalone lcmp/fcmpl/fcmpg (when result wasn't consumed by a branch)
                if matches!(op, BinOp::LCmp | BinOp::CmpL | BinOp::CmpG) {
                    let ls = self.emit_expr(*lhs, 0);
                    let rs = self.emit_expr(*rhs, 0);
                    let res = match op {
                        BinOp::LCmp => format!("Long.compare({ls}, {rs})"),
                        BinOp::CmpL => format!("({ls} == {rs} ? 0 : ({ls} > {rs} ? 1 : -1))"),
                        BinOp::CmpG => format!("({ls} == {rs} ? 0 : ({ls} < {rs} ? -1 : 1))"),
                        _ => unreachable!(),
                    };
                    return wrap_prec(res, 14, parent_prec);
                }
                let prec = binop_prec(*op);
                let lhs_ty = &self.ir.val(*lhs).ty;
                let rhs_ty = &self.ir.val(*rhs).ty;
                let (ls, rs) = if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                    (
                        self.emit_coerced_expr(*lhs, &JType::Boolean, prec),
                        self.emit_coerced_expr(*rhs, &JType::Boolean, prec + 1),
                    )
                } else if matches!(op, BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor)
                    && (*lhs_ty == JType::Boolean || *rhs_ty == JType::Boolean)
                {
                    // Avoid `boolean & int` Java compile error: align both operands to Boolean or Int!
                    if vd.ty == JType::Boolean {
                        (
                            self.emit_coerced_expr(*lhs, &JType::Boolean, prec),
                            self.emit_coerced_expr(*rhs, &JType::Boolean, prec + 1),
                        )
                    } else {
                        (
                            self.emit_coerced_expr(*lhs, &JType::Int, prec),
                            self.emit_coerced_expr(*rhs, &JType::Int, prec + 1),
                        )
                    }
                } else if matches!(op, BinOp::Eq | BinOp::Ne)
                    && (*lhs_ty == JType::Boolean || *rhs_ty == JType::Boolean)
                {
                    (
                        self.emit_coerced_expr(*lhs, &JType::Boolean, prec),
                        self.emit_coerced_expr(*rhs, &JType::Boolean, prec + 1),
                    )
                } else {
                    (self.emit_expr(*lhs, prec), self.emit_expr(*rhs, prec + 1))
                };
                wrap_prec(format!("{ls} {} {rs}", binop_str(*op)), prec, parent_prec)
            }
            ValueOp::Cast {
                operand,
                to,
                is_checkcast,
            } => {
                let op_val = self.ir.val(*operand);
                let is_redundant_checkcast = *is_checkcast
                    && op_val.ty == *to
                    && *to != JType::java_lang_object()
                    && !self.receiver_has_tv_or_wildcard(*operand)
                    && (matches!(op_val.op, ValueOp::Const(Literal::String(_)))
                        || matches!(
                            &op_val.op,
                            ValueOp::NewObject { class_name, .. }
                                if !self.ctx.inlineable_anons.contains_key(class_name)
                        )
                        || op_val.bound_var.map_or(false, |bv| {
                            self.ir.var(bv).ty == *to
                                && matches!(
                                    self.ir.var(bv).kind,
                                    VarKind::Local | VarKind::Temp | VarKind::CatchException
                                )
                        })
                        || matches!(op_val.op, ValueOp::Var(vid) if self.ir.var(vid).ty == *to
                            && matches!(
                                self.ir.var(vid).kind,
                                VarKind::Local | VarKind::Temp | VarKind::CatchException
                            )));
                if is_redundant_checkcast {
                    self.emit_expr(*operand, parent_prec)
                } else {
                    let inner = self.emit_expr(*operand, 12);
                    let res = format!("({}) {inner}", self.ctx.format_type(to));
                    wrap_prec(res, 12, parent_prec)
                }
            }
            ValueOp::InstanceOf { operand, ty } => {
                let inner = self.emit_expr(*operand, 8);
                let res = format!("{inner} instanceof {}", self.ctx.format_type(ty));
                wrap_prec(res, 8, parent_prec)
            }
            ValueOp::ArrayLength { array } => {
                let arr_s = self.emit_array_ref(*array, &JType::java_lang_object());
                wrap_prec(format!("{arr_s}.length"), 14, parent_prec)
            }
            ValueOp::ArrayLoad {
                array,
                index,
                elem_type,
            } => {
                let arr_s = self.emit_array_ref(*array, elem_type);
                let idx_s = self.emit_expr(*index, 0);
                wrap_prec(format!("{arr_s}[{idx_s}]"), 14, parent_prec)
            }
            ValueOp::GetStatic { owner, name, .. } => {
                let sname = sanitize_member_ident(name);
                let cls = if owner == &self.ir.class_name {
                    self_class_decl_name(owner)
                } else {
                    self.ctx.format_class_ref(owner)
                };
                wrap_prec(format!("{cls}.{sname}"), 14, parent_prec)
            }
            ValueOp::GetField { object, owner, name, .. } => {
                if self.is_this_value(*object) && owner == &self.ir.class_name {
                    if let Some(ov) = self.field_overrides.get(name.as_str()) {
                        return wrap_prec(ov.clone(), 14, parent_prec);
                    }
                    if is_synth_outer_this_field(name) {
                        if let Some(ref outer_simple) = self.enclosing_simple {
                            return wrap_prec(format!("{outer_simple}.this"), 14, parent_prec);
                        }
                    }
                }
                // Multi-level synthetic outer-enclosing chain: `this.this$1.this$0` -> `Outer.this`!
                // Only valid when currently inside a non-static inner class (never a `static` nested fallback).
                if is_synth_outer_this_field(name)
                    && self.enclosing_simple.is_some()
                    && self.is_outer_this_chain(*object)
                {
                    if let Some(enclosing) = self.ctx.index.non_static_enclosing(owner) {
                        return wrap_prec(
                            format!("{}.this", self_class_decl_name(enclosing)),
                            14,
                            parent_prec,
                        );
                    }
                }
                let recv = self.emit_receiver(*object, owner);
                wrap_prec(format!("{recv}.{}", sanitize_member_ident(name)), 14, parent_prec)
            }
            ValueOp::New { class_name } => {
                format!("new {}()", self.ctx.format_class_ref(class_name))
            }
            ValueOp::NewObject {
                class_name,
                args,
                arg_types,
            } => {
                // 1. Try inlining anonymous inner class (`new Runnable() { ... }`)
                if let Some(inlined) = self.try_emit_anonymous_class(class_name, args, arg_types) {
                    return wrap_prec(inlined, 12, parent_prec);
                }
                // 2. Strip synthetic enclosing-instance first arg (`this$0`) on non-static inner classes!
                let emit_ctor_arg = |pi: usize, a: ValueId, ty: &JType| -> String {
                    let base = self.emit_coerced_arg(a, ty, true);
                    if ty.is_reference()
                        && *ty != JType::java_lang_object()
                        && *ty != JType::Null
                        && !matches!(self.ir.val(a).op, ValueOp::Const(Literal::Null))
                        && (self.receiver_has_tv_or_wildcard(a)
                            || self.is_generic_static_factory_or_chain(a))
                        && self.ctx.index.method_param_is_parameterized(
                            class_name,
                            "<init>",
                            args.len(),
                            pi,
                        )
                    {
                        format!("(({}) ({base}))", self.ctx.format_type(ty))
                    } else {
                        base
                    }
                };
                if let Some(enclosing) = self.ctx.index.non_static_enclosing(class_name) {
                    if !args.is_empty()
                        && arg_types.first() == Some(&JType::Object(enclosing.to_string()))
                    {
                        let rest_args: Vec<String> = args[1..]
                            .iter()
                            .zip(arg_types[1..].iter())
                            .enumerate()
                            .map(|(idx, (&a, ty))| emit_ctor_arg(idx + 1, a, ty))
                            .collect();
                        if self.is_this_value(args[0]) && self.ir.class_name == enclosing {
                            return wrap_prec(
                                format!(
                                    "new {}({})",
                                    self.ctx.format_class_ref(class_name),
                                    rest_args.join(", ")
                                ),
                                12,
                                parent_prec,
                            );
                        } else {
                            let outer_expr = self.emit_expr(args[0], 14);
                            let inner_simple = self_class_decl_name(class_name);
                            return wrap_prec(
                                format!("{outer_expr}.new {inner_simple}({})", rest_args.join(", ")),
                                12,
                                parent_prec,
                            );
                        }
                    }
                }
                let arg_list: Vec<String> = args
                    .iter()
                    .zip(arg_types.iter())
                    .enumerate()
                    .map(|(pi, (&a, ty))| emit_ctor_arg(pi, a, ty))
                    .collect();
                wrap_prec(
                    format!(
                        "new {}({})",
                        self.ctx.format_class_ref(class_name),
                        arg_list.join(", ")
                    ),
                    12,
                    parent_prec,
                )
            }
            ValueOp::NewArray { elem_type, counts } => {
                // Handle `new int[3][4]` and `new String[3][]`
                let (base_ty, extra_empty_dims) = match elem_type {
                    JType::Array { elem, dims } => ((**elem).clone(), *dims as usize),
                    other => (other.clone(), 0),
                };
                let mut s = format!("new {}", self.ctx.format_type(&base_ty));
                for &c in counts {
                    let _ = write!(s, "[{}]", self.emit_expr(c, 0));
                }
                for _ in 0..extra_empty_dims {
                    s.push_str("[]");
                }
                wrap_prec(s, 12, parent_prec)
            }
            ValueOp::NewArrayInit {
                elem_type,
                elements,
            } => {
                let elems: Vec<String> = elements
                    .iter()
                    .map(|&e| self.emit_coerced_expr(e, elem_type, 0))
                    .collect();
                let arr_ty = JType::array_of(elem_type.clone(), 1);
                wrap_prec(
                    format!("new {}{{{}}}", self.ctx.format_type(&arr_ty), elems.join(", ")),
                    12,
                    parent_prec,
                )
            }
            ValueOp::Invoke {
                kind,
                owner,
                name,
                receiver,
                args,
                arg_types,
                ret_type,
            } => {
                let overloaded = self.ctx.index.is_overloaded(owner, name, args.len());
                let owner_indexed = self.ctx.index.has_class(owner);
                let is_va = self.ctx.index.is_varargs(owner, name, args.len());
                let arg_list: Vec<String> = args
                    .iter()
                    .zip(arg_types.iter())
                    .enumerate()
                    .map(|(pi, (&a, ty))| {
                        // Only cast `null` when this exact parameter position differs across overloads,
                        // is a varargs array position, or is an unindexed non-Object parameter!
                        let ambig = self.ctx.index.param_is_ambiguous(owner, name, args.len(), pi);
                        let is_vararg_pos = (is_va || !owner_indexed)
                            && pi + 1 == args.len()
                            && matches!(ty, JType::Array { .. });
                        let cast_null = ambig
                            || is_vararg_pos
                            || (!owner_indexed && *ty != JType::java_lang_object());
                        let base = self.emit_coerced_arg(a, ty, cast_null);
                        let a_ty = &self.ir.val(a).ty;
                        // Avoid upcasting specific subtypes to `(Object)` / `(Object[])` on overloaded generic methods
                        // like `Arrays.sort(T[], Comparator)` or `String.valueOf(Object)` (except `char[]` -> `(Object)`!).
                        let needs_overload_cast = overloaded
                            && ambig
                            && ty.is_reference()
                            && *a_ty != *ty
                            && *ty != JType::Null
                            && !matches!(self.ir.val(a).op, ValueOp::Const(Literal::Null))
                            && !(*ty == JType::java_lang_object()
                                && *a_ty != JType::array_of(JType::Char, 1))
                            && !(*ty == JType::array_of(JType::java_lang_object(), 1)
                                && matches!(a_ty, JType::Array { elem, dims: 1 } if elem.is_reference()));
                        if needs_overload_cast {
                            // Prefer an exact parameterized widening cast when casting `this` to a
                            // known generic supertype (e.g. `(Seq<E>) this`) so JLS §15.12.2.6 does
                            // not erase the invocation's generic return type to raw.
                            let param_cast_ty = if self.is_this_value(a) {
                                if let JType::Object(param_internal) = ty {
                                    self.ctx
                                        .index
                                        .class_super_type_sig(&self.ir.class_name, param_internal)
                                        .filter(|ct| {
                                            let decl: HashSet<&str> = self
                                                .in_scope_type_vars
                                                .iter()
                                                .map(|s| s.as_str())
                                                .collect();
                                            class_type_sig_uses_only(ct, &decl)
                                        })
                                        .map(|ct| {
                                            format_class_type_sig(ct, &|s| {
                                                self.ctx.format_class_ref(s)
                                            })
                                        })
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            let cast_ty = param_cast_ty.unwrap_or_else(|| self.ctx.format_type(ty));
                            format!("(({cast_ty}) ({base}))")
                        } else if !matches!(self.ir.val(a).op, ValueOp::Const(Literal::Null))
                            && ty.is_reference()
                            && *ty != JType::java_lang_object()
                            && *ty != JType::Null
                            && (self.receiver_has_tv_or_wildcard(a)
                                || self.is_generic_static_factory_or_chain(a))
                            && self.ctx.index.method_param_is_parameterized(
                                owner,
                                name,
                                args.len(),
                                pi,
                            )
                        {
                            // Bridge wildcard-captured args or erased static generic factory calls
                            // (`Box.of(raw)`, `Node.empty().assoc(...)`) through their raw erasure
                            // when passed to a parameterized formal (JLS §18.5.2).
                            format!("(({}) ({base}))", self.ctx.format_type(ty))
                        } else if !matches!(self.ir.val(a).op, ValueOp::Const(Literal::Null))
                            && *ty == JType::java_lang_object()
                            && *a_ty == JType::java_lang_object()
                            && self
                                .ctx
                                .index
                                .method_param_bounded_tv_upper_bound(owner, name, args.len(), pi)
                                .map_or(false, |b| self.in_scope_type_vars.contains(b))
                        {
                            // Narrow erased `Object` argument to in-scope upper-bound TypeVar `K`
                            // for `<M extends K> ...(M)` calls (zero runtime checkcast cost).
                            let bound = self
                                .ctx
                                .index
                                .method_param_bounded_tv_upper_bound(owner, name, args.len(), pi)
                                .unwrap();
                            format!("(({bound}) ({base}))")
                        } else {
                            base
                        }
                    })
                    .collect();
                let sname = sanitize_member_ident(name);
                let mut res = match kind {
                    InvokeKind::Static => {
                        let cls = if owner == &self.ir.class_name {
                            self_class_decl_name(owner)
                        } else {
                            self.ctx.format_class_ref(owner)
                        };
                        format!("{cls}.{sname}({})", arg_list.join(", "))
                    }
                    InvokeKind::Special
                        if self.ir.super_name.as_deref() == Some(owner.as_str())
                            && receiver.map_or(false, |r| {
                                matches!(self.ir.val(r).op, ValueOp::Param { is_this: true, .. })
                            }) =>
                    {
                        format!("super.{sname}({})", arg_list.join(", "))
                    }
                    _ => {
                        let recv = match receiver {
                            Some(r) => {
                                // If invoking a parameterized method with reference args on a receiver whose generic
                                // signature carries a TypeVar or Wildcard (e.g. `MBeanIntrospector<M>`,
                                // `Subscriber<? super List<ByteBuffer>>`, `CompletableFuture<T>`), erase
                                // the receiver via a raw cast so erased local args always typecheck!
                                // Parameterize raw `Optional` receiver on `orElseThrow(Supplier<X>)` so javac
                                // infers `X` from `Supplier<UncheckedIOException>` instead of raw `Throwable`!
                                if owner == "java/util/Optional"
                                    && name == "orElseThrow"
                                    && args.len() == 1
                                {
                                    format!(
                                        "(({}<?>) ({}))",
                                        self.ctx.format_class_ref(owner),
                                        self.emit_expr(*r, 12)
                                    )
                                } else if !self.method_has_tv_throws
                                    && arg_types.iter().any(|t| t.is_reference())
                                    && owner != "java/lang/Object"
                                    && (self.receiver_has_tv_or_wildcard(*r)
                                        || (self.has_class_type_vars
                                            && self.is_this_value(*r)
                                            && owner == &self.ir.class_name
                                            && self.ctx.index.method_has_tv_or_wildcard_param(
                                                owner,
                                                name,
                                                args.len(),
                                            )))
                                {
                                    format!(
                                        "(({}) ({}))",
                                        self.ctx.format_class_ref(owner),
                                        self.emit_expr(*r, 12)
                                    )
                                } else {
                                    self.emit_receiver(*r, owner)
                                }
                            }
                            None => "this".to_string(),
                        };
                        format!("{recv}.{sname}({})", arg_list.join(", "))
                    }
                };
                // JLS §15.12.3: @PolymorphicSignature calls (`VarHandle`, `MethodHandle`) require an
                // explicit return-type cast so javac infers the callsite return type!
                if (owner == "java/lang/invoke/VarHandle" || owner == "java/lang/invoke/MethodHandle")
                    && *ret_type != JType::Void
                    && *ret_type != JType::java_lang_object()
                    && *ret_type != JType::Unknown
                {
                    res = format!("({}) {res}", self.ctx.format_type(ret_type));
                    return wrap_prec(res, 12, parent_prec);
                }
                wrap_prec(res, 14, parent_prec)
            }
            ValueOp::InvokeDynamic {
                args,
                ret_type,
                resolved,
                ..
            } => {
                if let Some(ResolvedIndy::Lambda {
                    sam_params,
                    sam_return,
                    impl_kind,
                    impl_owner,
                    impl_name,
                    impl_descriptor,
                    is_same_class_synthetic,
                    is_serializable,
                    marker_interfaces,
                    ..
                }) = resolved
                {
                    let lam = self.emit_lambda(
                        args,
                        ret_type,
                        sam_params,
                        sam_return,
                        *impl_kind,
                        impl_owner,
                        impl_name,
                        impl_descriptor,
                        *is_same_class_synthetic,
                        *is_serializable,
                        marker_interfaces,
                    );
                    return wrap_prec(lam, 12, parent_prec);
                }
                if let Some(ResolvedIndy::TypeSwitch {
                    is_enum_switch,
                    enum_class,
                    labels,
                }) = resolved
                {
                    let sw = self.emit_type_switch_indy(
                        args,
                        *is_enum_switch,
                        enum_class.as_deref(),
                        labels,
                    );
                    return wrap_prec(sw, 1, parent_prec);
                }
                format!("{} /* invokedynamic */", ret_type.default_literal())
            }
            ValueOp::Ternary {
                cond,
                then_val,
                else_val,
            } => {
                let cs = self.emit_bool_expr(*cond);
                let ts = self.emit_coerced_expr(*then_val, &vd.ty, 1);
                let es = self.emit_coerced_expr(*else_val, &vd.ty, 1);
                wrap_prec(format!("{cs} ? {ts} : {es}"), 1, parent_prec)
            }
            ValueOp::StringConcat { parts } => {
                if parts.is_empty() {
                    return "\"\"".to_string();
                }
                if parts.len() == 1 {
                    let p0 = parts[0];
                    if matches!(self.ir.val(p0).op, ValueOp::Const(Literal::String(_))) {
                        return self.emit_expr(p0, parent_prec);
                    }
                    return format!("String.valueOf({})", self.emit_expr(p0, 0));
                }
                let mut rendered = Vec::with_capacity(parts.len() + 1);
                let first_two_has_string = self.ir.val(parts[0]).ty.is_string()
                    || self.ir.val(parts[1]).ty.is_string();
                if !first_two_has_string {
                    rendered.push("\"\"".to_string());
                }
                for &p in parts {
                    rendered.push(self.emit_expr(p, 11));
                }
                wrap_prec(rendered.join(" + "), 10, parent_prec)
            }
        }
    }

    fn try_emit_anonymous_class(
        &self,
        class_name: &str,
        args: &[ValueId],
        arg_types: &[JType],
    ) -> Option<String> {
        let plan = self.ctx.inlineable_anons.get(class_name)?;
        if args.len() != plan.ctor_param_count || self.active_anons.contains(class_name) {
            return None;
        }
        let anon_cf = *self.ctx.inner_map.get(class_name)?;
        let cp = &anon_cf.constant_pool;

        // Build field overrides for synthetic `this$0` and `val$...` captures
        let mut field_overrides = HashMap::new();
        let outer_simple = self_class_decl_name(&self.ir.class_name);
        for (fname, &(pidx, is_this0)) in &plan.field_captures {
            let &arg_val = args.get(pidx)?;
            let expr = if is_this0 && self.is_this_value(arg_val) {
                format!("{outer_simple}.this")
            } else {
                let raw = self.emit_captured_expr(arg_val, 14);
                // Parenthesize non-atomic expressions so `val$x.foo()` works safely
                if raw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.') {
                    raw
                } else {
                    format!("({raw})")
                }
            };
            field_overrides.insert(fname.clone(), expr);
        }

        // Format `super(...)` arguments
        let mut super_arg_strs = Vec::with_capacity(plan.super_args.len());
        for (sa, expected_ty) in &plan.super_args {
            match sa {
                AnonSuperArg::Param(pi) => {
                    let &av = args.get(*pi)?;
                    let aty = arg_types.get(*pi).unwrap_or(expected_ty);
                    let _ = aty;
                    super_arg_strs.push(self.emit_coerced_arg(av, expected_ty, true));
                }
                AnonSuperArg::Literal(lit) => {
                    super_arg_strs.push(format_literal(lit, self.ctx));
                }
            }
        }

        // Emit anonymous class body at relative indent 0; outer statement re-indents every line to exact depth!
        let base_indent = 0usize;
        let member_indent = 1usize;
        let mut next_active = self.active_anons.clone();
        next_active.insert(class_name.to_string());
        let mut anon_lambdas: HashMap<(String, String), MethodIr> = HashMap::new();
        for m in &anon_cf.methods {
            if m.access_flags.contains(MethodFlags::SYNTHETIC) {
                if let (Ok(mname), Ok(mdesc)) = (
                    cp.get_str(m.name_index),
                    cp.get_str(m.descriptor_index),
                ) {
                    if mname.starts_with("lambda$") || mname.contains("$lambda") {
                        if let Some(code) = find_code_attr(&m.attributes) {
                            if let Ok(mut ir) = lift_method(anon_cf, m, code) {
                                infer_types_with_index(&mut ir, self.ctx.index);
                                run_sugar_and_dessa_with_index(&mut ir, self.ctx.index);
                                structure_cfg(&mut ir);
                                anon_lambdas.insert((mname.into_owned(), mdesc.into_owned()), ir);
                            }
                        }
                    }
                }
            }
        }

        let mut out = String::new();
        let tv_refs: HashSet<&str> = self.in_scope_type_vars.iter().map(|s| s.as_str()).collect();
        let super_type_rendered = match &plan.super_type_sig {
            Some(sig) if class_type_sig_uses_only(sig, &tv_refs) => {
                format_class_type_sig(sig, &|s| self.ctx.format_class_ref(s))
            }
            _ => self.ctx.format_class_ref(&plan.super_type),
        };
        let _ = writeln!(
            out,
            "new {}({}) {{",
            super_type_rendered,
            super_arg_strs.join(", ")
        );

        // Emit non-synthetic instance fields of the anonymous class
        for f in &anon_cf.fields {
            if f.access_flags.contains(FieldFlags::SYNTHETIC)
                || f.access_flags.contains(FieldFlags::STATIC)
            {
                continue;
            }
            let _ = self.ctx.emit_field(anon_cf, f, false, None, None, member_indent, &mut out);
        }

        // Emit optional instance initializer `{ ... }` (e.g. double-brace `new HashMap<>() {{ put(...); }}`)
        if let Some(ref init_ir) = plan.init_ir {
            if let Some(root) = init_ir.root_region {
                let mut init_param_overrides: HashMap<VarId, String> = HashMap::new();
                for (pi, &pv) in init_ir.param_vars.iter().enumerate() {
                    let Some(&arg_val) = args.get(pi) else {
                        continue;
                    };
                    let is_this0 = plan
                        .field_captures
                        .values()
                        .any(|&(idx, is_t0)| idx == pi && is_t0)
                        || (pi == 0
                            && self.is_this_value(arg_val)
                            && matches!(&init_ir.var(pv).ty, JType::Object(c) if c == &self.ir.class_name));
                    let expr = if is_this0 && self.is_this_value(arg_val) {
                        format!("{outer_simple}.this")
                    } else {
                        let raw = self.emit_captured_expr(arg_val, 14);
                        if raw
                            .chars()
                            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.')
                        {
                            raw
                        } else {
                            format!("({raw})")
                        }
                    };
                    init_param_overrides.insert(pv, expr);
                }

                // Rename any local/temp/catch var inside the initializer that collides with captured outer identifiers.
                let mut captured_idents: HashSet<String> = HashSet::new();
                for expr in field_overrides.values().chain(init_param_overrides.values()) {
                    if expr
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
                    {
                        captured_idents.insert(expr.clone());
                    }
                }
                for vd in &init_ir.vars {
                    if matches!(vd.kind, VarKind::This | VarKind::Param)
                        || init_param_overrides.contains_key(&vd.id)
                    {
                        continue;
                    }
                    if captured_idents.contains(vd.name.as_str()) {
                        init_param_overrides
                            .insert(vd.id, format!("a_{}_{}", vd.name, vd.id.0));
                    }
                }

                push_indent(&mut out, member_indent);
                out.push_str("{\n");
                let mut emitter = MethodEmitter::new(self.ctx, init_ir, &anon_lambdas);
                emitter.enclosing_simple = Some(outer_simple.clone());
                emitter.field_overrides = field_overrides.clone();
                emitter.param_overrides = init_param_overrides;
                emitter.active_anons = next_active.clone();
                emitter.in_scope_type_vars = self.in_scope_type_vars.clone();
                emitter.emit_method_body(root, false, member_indent + 1, &mut out);
                push_indent(&mut out, member_indent);
                out.push_str("}\n");
            }
        }

        // Emit non-synthetic non-constructor methods (deduped by erased signature)
        let mut seen_sigs: HashSet<(String, Vec<JType>)> = HashSet::new();
        for m in &anon_cf.methods {
            if m.access_flags.contains(MethodFlags::SYNTHETIC)
                || m.access_flags.contains(MethodFlags::BRIDGE)
            {
                continue;
            }
            let Ok(mname) = cp.get_str(m.name_index) else {
                continue;
            };
            if mname == "<init>" || mname == "<clinit>" || mname.contains("$lambda") {
                continue;
            }
            let Ok(mdesc) = cp.get_str(m.descriptor_index) else {
                continue;
            };
            if let Ok(md) = parse_method_descriptor(&mdesc) {
                if !seen_sigs.insert((mname.to_string(), md.params)) {
                    continue;
                }
            }
            let _ = self.ctx.emit_anon_method(
                anon_cf,
                m,
                Some(&outer_simple),
                &field_overrides,
                &next_active,
                &anon_lambdas,
                &self.in_scope_type_vars,
                member_indent,
                &mut out,
            );
        }

        push_indent(&mut out, base_indent);
        out.push('}');
        Some(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_lambda(
        &self,
        captured_args: &[ValueId],
        ret_type: &JType,
        sam_params: &[JType],
        sam_return: &JType,
        impl_kind: u8,
        impl_owner: &str,
        impl_name: &str,
        impl_descriptor: &str,
        is_same_class_synthetic: bool,
        is_serializable: bool,
        marker_interfaces: &[String],
    ) -> String {
        // Preserve concrete generic return type on `Supplier<R>` so calls like
        // `Optional.orElseThrow((Supplier<ProtocolException>) () -> new ProtocolException(...))`
        // preserve checked exception inference in `javac`!
        let base_iface_ty = if matches!(ret_type, JType::Object(c) if c == "java/util/function/Supplier")
            && sam_return.is_reference()
            && *sam_return != JType::java_lang_object()
            && *sam_return != JType::java_lang_throwable()
            && *sam_return != JType::Null
            && *sam_return != JType::Unknown
        {
            format!(
                "{}<{}>",
                self.ctx.format_type(ret_type),
                self.ctx.format_type(sam_return)
            )
        } else {
            self.ctx.format_type(ret_type)
        };
        // Preserve `LambdaMetafactory.altMetafactory` intersection types (`FLAG_SERIALIZABLE` and
        // `FLAG_MARKERS`), e.g. `(Function & Serializable) (...) -> ...`, so serializable lambdas
        // remain `instanceof Serializable` at runtime instead of failing with `ClassCastException`!
        let mut intersection_parts = vec![base_iface_ty];
        let mut seen_markers: Vec<&str> = Vec::new();
        if let JType::Object(ref c) = ret_type {
            seen_markers.push(c.as_str());
        }
        if is_serializable && !seen_markers.contains(&"java/io/Serializable") {
            seen_markers.push("java/io/Serializable");
            intersection_parts.push(self.ctx.format_class_ref("java/io/Serializable"));
        }
        for marker in marker_interfaces {
            if !seen_markers.contains(&marker.as_str()) {
                seen_markers.push(marker.as_str());
                intersection_parts.push(self.ctx.format_class_ref(marker));
            }
        }
        let iface_ty = intersection_parts.join(" & ");

        // Collect all variable names bound in enclosing method(s) so lambda params & locals NEVER shadow them!
        let mut forbidden: HashSet<String> = self.enclosing_names.clone();
        for vd in &self.ir.vars {
            forbidden.insert(vd.name.clone());
        }
        for v in self.param_overrides.values() {
            forbidden.insert(v.clone());
        }

        // Case 1: Inline same-class synthetic lambda$... method body directly!
        if is_same_class_synthetic {
            if let Some(lam_ir) = self.lambda_irs.get(&(impl_name.to_string(), impl_descriptor.to_string())) {
                if let Some(root) = lam_ir.root_region {
                    let mut overrides = HashMap::new();
                    let cap_offset = if !lam_ir.is_static {
                        if let (Some(tv), Some(&c0)) = (lam_ir.this_var, captured_args.first()) {
                            overrides.insert(tv, self.emit_captured_expr(c0, 14));
                        }
                        1usize
                    } else {
                        0usize
                    };
                    let num_captured_params = captured_args.len().saturating_sub(cap_offset);
                    let mut lam_tv_or_wc_vars = HashSet::new();
                    for i in 0..num_captured_params {
                        if let Some(&pv) = lam_ir.param_vars.get(i) {
                            let cap_v = captured_args[cap_offset + i];
                            if self.receiver_has_tv_or_wildcard(cap_v) {
                                lam_tv_or_wc_vars.insert(pv);
                            }
                            overrides.insert(pv, self.emit_captured_expr(cap_v, 14));
                        }
                    }

                    // Rename ALL non-captured lambda vars (SAM params + locals + catch vars) that collide with `forbidden`!
                    let mut used_in_lam = forbidden.clone();
                    let alloc_safe_name = |raw: &str, used: &mut HashSet<String>| -> String {
                        let mut cand = raw.to_string();
                        if !used.contains(&cand) {
                            used.insert(cand.clone());
                            return cand;
                        }
                        let mut k = 0u32;
                        loop {
                            cand = format!("l_{raw}_{k}");
                            if used.insert(cand.clone()) {
                                return cand;
                            }
                            k += 1;
                        }
                    };

                    let mut param_names = Vec::new();
                    for (si, pty) in sam_params.iter().enumerate() {
                        let raw_name = lam_ir
                            .param_vars
                            .get(num_captured_params + si)
                            .map(|&pv| lam_ir.var(pv).name.clone())
                            .unwrap_or_else(|| format!("lp{si}"));
                        let pname = alloc_safe_name(&raw_name, &mut used_in_lam);
                        if let Some(&pv) = lam_ir.param_vars.get(num_captured_params + si) {
                            if pty.is_reference()
                                && *pty != JType::java_lang_object()
                                && *pty != JType::Null
                            {
                                overrides.insert(
                                    pv,
                                    format!("(({}) {pname})", self.ctx.format_type(pty)),
                                );
                            } else if pname != raw_name {
                                overrides.insert(pv, pname.clone());
                            }
                        }
                        param_names.push(pname);
                    }

                    // Rename any local/temp/catch VarId inside `lam_ir` that collides with enclosing names!
                    for vd in &lam_ir.vars {
                        if vd.kind == VarKind::This || vd.kind == VarKind::Param || overrides.contains_key(&vd.id) {
                            continue;
                        }
                        if forbidden.contains(&vd.name) {
                            let safe = alloc_safe_name(&vd.name, &mut used_in_lam);
                            overrides.insert(vd.id, safe);
                        } else {
                            used_in_lam.insert(vd.name.clone());
                        }
                    }

                    let mut sub_emitter = MethodEmitter {
                        ctx: self.ctx,
                        ir: lam_ir,
                        lambda_irs: self.lambda_irs,
                        enclosing_simple: self.enclosing_simple.clone(),
                        outer_this_param_var: None,
                        field_overrides: self.field_overrides.clone(),
                        active_anons: self.active_anons.clone(),
                        param_overrides: overrides,
                        enclosing_names: used_in_lam,
                        inline_decl_vars: HashSet::new(),
                        inline_decl_stmts: HashSet::new(),
                        ctor_before_first_stmt: false,
                        for_decl_vars: HashSet::new(),
                        effectively_final_vars: HashSet::new(),
                        cap_overrides: HashMap::new(),
                        cap_val_overrides: HashMap::new(),
                        escaped_catch_vars: HashSet::new(),
                        generic_return_cast: None,
                        generic_return_raw_erased: None,
                        field_type_sigs: self.field_type_sigs,
                        param_type_sigs: HashMap::new(),
                        in_scope_type_vars: self.in_scope_type_vars.clone(),
                        tv_or_wildcard_vars: lam_tv_or_wc_vars,
                        method_has_tv_throws: self.method_has_tv_throws,
                        has_class_type_vars: self.has_class_type_vars,
                        cap_counter: 0,
                    };
                    let mut body_buf = String::new();
                    sub_emitter.emit_method_body(root, false, 0, &mut body_buf);
                    let compact_body = body_buf
                        .lines()
                        .map(|l| l.trim())
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join(" ");
                    return format!("(({iface_ty}) ({}) -> {{ {compact_body} }})", param_names.join(", "));
                }
            }
        }

        // Case 2: Method reference / general LambdaMetafactory target
        let owner_s = self.ctx.format_class_ref(impl_owner);
        let safe_impl = sanitize_member_ident(impl_name);
        if let Ok(impl_md) = parse_method_descriptor(impl_descriptor) {
            let params_erased_compatible = impl_md
                .params
                .iter()
                .enumerate()
                .all(|(i, t)| {
                    *t == JType::java_lang_object()
                        || (t.is_primitive() && sam_params.get(i) == Some(t))
                });
            // 2a. Zero-arg constructor reference: `TreeSet::new`, `HashMap::new`
            if impl_kind == 8
                && captured_args.is_empty()
                && sam_params.is_empty()
                && impl_md.params.is_empty()
            {
                return format!("(({iface_ty}) {owner_s}::new)");
            }
            // 2b. Unambiguous static method reference (zero-arg or raw-SAM compatible params, e.g. `Objects::nonNull`)
            if impl_kind == 6
                && captured_args.is_empty()
                && impl_md.params.len() == sam_params.len()
                && params_erased_compatible
                && !self.ctx.index.is_overloaded(impl_owner, impl_name, impl_md.params.len())
            {
                return format!("(({iface_ty}) {owner_s}::{safe_impl})");
            }
            // 2c. Bound 0-arg instance method reference (e.g. `path::toAbsolutePath`)
            if impl_kind != 6
                && impl_kind != 8
                && captured_args.len() == 1
                && sam_params.is_empty()
                && impl_md.params.is_empty()
                && !self.ctx.index.is_overloaded(impl_owner, impl_name, 0)
            {
                let recv = self.emit_captured_expr(captured_args[0], 14);
                let is_clean_recv = !recv.is_empty()
                    && recv != "null"
                    && recv
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$' || c == '.');
                if is_clean_recv {
                    return format!("(({iface_ty}) {recv}::{safe_impl})");
                }
            }
        }

        let mut used_in_ref = forbidden;
        let mut param_names: Vec<String> = Vec::with_capacity(sam_params.len());
        for i in 0..sam_params.len() {
            let mut cand = format!("lp{i}");
            let mut k = 0u32;
            while !used_in_ref.insert(cand.clone()) {
                cand = format!("lp{i}_{k}");
                k += 1;
            }
            param_names.push(cand);
        }
        let typed_param_exprs: Vec<String> = sam_params
            .iter()
            .enumerate()
            .map(|(i, ty)| {
                let pn = &param_names[i];
                if ty.is_reference() && *ty != JType::java_lang_object() && *ty != JType::Null {
                    format!("(({}) {pn})", self.ctx.format_type(ty))
                } else {
                    pn.clone()
                }
            })
            .collect();
        let cap_exprs: Vec<String> = captured_args
            .iter()
            .map(|&a| self.emit_captured_expr(a, 0))
            .collect();

        let call = match impl_kind {
            6 => {
                let mut all = cap_exprs;
                all.extend(typed_param_exprs);
                format!("{owner_s}.{safe_impl}({})", all.join(", "))
            }
            8 => {
                let mut all = cap_exprs;
                all.extend(typed_param_exprs);
                format!("new {owner_s}({})", all.join(", "))
            }
            _ => {
                if !cap_exprs.is_empty() {
                    let recv = &cap_exprs[0];
                    let mut all: Vec<String> = cap_exprs[1..].to_vec();
                    all.extend(typed_param_exprs);
                    format!("({recv}).{safe_impl}({})", all.join(", "))
                } else if !typed_param_exprs.is_empty() {
                    let recv = &typed_param_exprs[0];
                    let rest = &typed_param_exprs[1..];
                    format!("{recv}.{safe_impl}({})", rest.join(", "))
                } else {
                    format!("this.{safe_impl}()")
                }
            }
        };

        let _ = sam_return;
        format!("(({iface_ty}) ({}) -> {call})", param_names.join(", "))
    }

    fn emit_type_switch_indy(
        &self,
        args: &[ValueId],
        is_enum_switch: bool,
        enum_class: Option<&str>,
        labels: &[SwitchLabel],
    ) -> String {
        let Some(&target_v) = args.first() else {
            return "0".to_string();
        };
        let target_s = self.emit_expr(target_v, 14);
        let restart_const = args.get(1).and_then(|&rv| match self.ir.val(rv).op {
            ValueOp::Const(Literal::Int(n)) => Some(n),
            _ => None,
        });
        let restart_s = args.get(1).map(|&rv| self.emit_expr(rv, 8));

        let mut acc = labels.len().to_string();
        for (i, lbl) in labels.iter().enumerate().rev() {
            let idx = i as i32;
            if let Some(rc) = restart_const {
                if idx < rc {
                    continue;
                }
            }
            let cond = match lbl {
                SwitchLabel::String(s) => {
                    format!("{}.equals({target_s})", format_string_literal(s))
                }
                SwitchLabel::Int(n) => {
                    format!("Integer.valueOf({}).equals({target_s})", format_int_literal(*n))
                }
                SwitchLabel::Class(ty) => {
                    format!("({target_s} instanceof {})", self.ctx.format_type(ty))
                }
                SwitchLabel::EnumConst(cname) => {
                    if let Some(ecls) = enum_class {
                        format!(
                            "({target_s} == {}.{})",
                            self.ctx.format_class_ref(ecls),
                            sanitize_member_ident(cname)
                        )
                    } else {
                        format!("{}.equals(String.valueOf({target_s}))", format_string_literal(cname))
                    }
                }
            };
            let full_cond = if restart_const.is_none() && idx > 0 {
                if let Some(ref rs) = restart_s {
                    format!("({rs} <= {idx} && {cond})")
                } else {
                    cond
                }
            } else {
                cond
            };
            acc = format!("({full_cond} ? {idx} : {acc})");
        }
        let _ = is_enum_switch;
        format!("({target_s} == null ? -1 : {acc})")
    }
}

fn is_known_iterable_class(cls: &str, index: &ClassIndex) -> bool {
    matches!(
        cls,
        "java/lang/Iterable"
            | "java/util/Collection"
            | "java/util/List"
            | "java/util/Set"
            | "java/util/SortedSet"
            | "java/util/NavigableSet"
            | "java/util/Queue"
            | "java/util/Deque"
            | "java/util/AbstractCollection"
            | "java/util/AbstractList"
            | "java/util/AbstractSet"
            | "java/util/AbstractSequentialList"
            | "java/util/AbstractQueue"
            | "java/util/ArrayList"
            | "java/util/LinkedList"
            | "java/util/HashSet"
            | "java/util/LinkedHashSet"
            | "java/util/TreeSet"
            | "java/util/Vector"
            | "java/util/Stack"
            | "java/util/ArrayDeque"
            | "java/util/PriorityQueue"
            | "java/util/EnumSet"
            | "java/util/concurrent/CopyOnWriteArrayList"
            | "java/util/concurrent/CopyOnWriteArraySet"
            | "java/util/concurrent/ConcurrentLinkedQueue"
            | "java/util/concurrent/ConcurrentLinkedDeque"
            | "java/util/concurrent/ConcurrentSkipListSet"
            | "java/util/concurrent/BlockingQueue"
            | "java/util/concurrent/BlockingDeque"
            | "java/util/concurrent/LinkedBlockingQueue"
            | "java/util/concurrent/ArrayBlockingQueue"
            | "java/util/concurrent/PriorityBlockingQueue"
            | "java/util/concurrent/DelayQueue"
            | "java/util/concurrent/SynchronousQueue"
            | "java/util/concurrent/LinkedTransferQueue"
    ) || index.is_subtype_of(cls, "java/lang/Iterable")
}

fn is_known_map_class(cls: &str) -> bool {
    matches!(
        cls,
        "java/util/Map"
            | "java/util/SortedMap"
            | "java/util/NavigableMap"
            | "java/util/AbstractMap"
            | "java/util/HashMap"
            | "java/util/LinkedHashMap"
            | "java/util/TreeMap"
            | "java/util/WeakHashMap"
            | "java/util/IdentityHashMap"
            | "java/util/Hashtable"
            | "java/util/EnumMap"
            | "java/util/concurrent/ConcurrentMap"
            | "java/util/concurrent/ConcurrentNavigableMap"
            | "java/util/concurrent/ConcurrentHashMap"
            | "java/util/concurrent/ConcurrentSkipListMap"
    )
}

fn type_arg_to_concrete_jtype(arg: &TypeArg) -> Option<JType> {
    let inner = match arg {
        TypeArg::Exact(t) | TypeArg::Extends(t) => t,
        TypeArg::Any | TypeArg::Super(_) => return None,
    };
    java_type_sig_to_jtype(inner)
}

fn java_type_sig_to_jtype(sig: &JavaTypeSig) -> Option<JType> {
    match sig {
        JavaTypeSig::Primitive(_) | JavaTypeSig::TypeVar(_) => None,
        JavaTypeSig::Class(ct) => {
            if ct.suffixes.is_empty() {
                Some(JType::Object(ct.base_internal.clone()))
            } else {
                let mut full = ct.base_internal.clone();
                for s in &ct.suffixes {
                    full.push('$');
                    full.push_str(&s.name);
                }
                Some(JType::Object(full))
            }
        }
        JavaTypeSig::Array(inner) => {
            let mut dims = 1u8;
            let mut cur = inner.as_ref();
            while let JavaTypeSig::Array(next) = cur {
                dims = dims.saturating_add(1);
                cur = next.as_ref();
            }
            let base = match cur {
                JavaTypeSig::Primitive(jt) => jt.clone(),
                other => java_type_sig_to_jtype(other)?,
            };
            Some(JType::array_of(base, dims))
        }
    }
}

fn extract_single_arg_iterable_elem(sig: &JavaTypeSig) -> Option<JType> {
    let JavaTypeSig::Class(ct) = sig else {
        return None;
    };
    if !ct.suffixes.is_empty() || ct.base_args.len() != 1 {
        return None;
    }
    let is_single_elem_iterable = matches!(
        ct.base_internal.as_str(),
        "java/lang/Iterable"
            | "java/util/Collection"
            | "java/util/List"
            | "java/util/Set"
            | "java/util/SortedSet"
            | "java/util/NavigableSet"
            | "java/util/Queue"
            | "java/util/Deque"
            | "java/util/AbstractCollection"
            | "java/util/AbstractList"
            | "java/util/AbstractSet"
            | "java/util/AbstractSequentialList"
            | "java/util/AbstractQueue"
            | "java/util/ArrayList"
            | "java/util/LinkedList"
            | "java/util/HashSet"
            | "java/util/LinkedHashSet"
            | "java/util/TreeSet"
            | "java/util/Vector"
            | "java/util/Stack"
            | "java/util/ArrayDeque"
            | "java/util/PriorityQueue"
            | "java/util/EnumSet"
            | "java/util/concurrent/CopyOnWriteArrayList"
            | "java/util/concurrent/CopyOnWriteArraySet"
            | "java/util/concurrent/ConcurrentLinkedQueue"
            | "java/util/concurrent/ConcurrentLinkedDeque"
            | "java/util/concurrent/ConcurrentSkipListSet"
            | "java/util/concurrent/BlockingQueue"
            | "java/util/concurrent/BlockingDeque"
            | "java/util/concurrent/LinkedBlockingQueue"
            | "java/util/concurrent/ArrayBlockingQueue"
            | "java/util/concurrent/PriorityBlockingQueue"
            | "java/util/concurrent/DelayQueue"
            | "java/util/concurrent/SynchronousQueue"
            | "java/util/concurrent/LinkedTransferQueue"
    );
    if !is_single_elem_iterable {
        return None;
    }
    type_arg_to_concrete_jtype(&ct.base_args[0])
}

fn find_code_attr<'a>(attrs: &'a [Attribute<'a>]) -> Option<&'a jprism_classfile::attribute::CodeAttribute<'a>> {
    attrs.iter().find_map(|a| match a {
        Attribute::Code(c) => Some(c),
        _ => None,
    })
}

fn is_effectively_empty(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Empty | Region::Return(None) => true,
        Region::Block { stmts } => stmts.iter().all(|&s| matches!(ir.stmt(s).stmt, Stmt::Nop)),
        Region::Seq(items) => items.iter().all(|&r| is_effectively_empty(ir, r)),
        _ => false,
    }
}

fn is_only_super_init(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Empty | Region::Return(None) => true,
        Region::Block { stmts } => stmts
            .iter()
            .all(|&s| matches!(ir.stmt(s).stmt, Stmt::Nop | Stmt::SuperOrThisInit { .. })),
        Region::Seq(items) => items.iter().all(|&r| is_only_super_init(ir, r)),
        _ => false,
    }
}

fn strip_enum_clinit_stmts(cf: &ClassFile<'_>, ir: &mut MethodIr, enum_class: &str) {
    let enum_fields: HashSet<String> = cf
        .fields
        .iter()
        .filter(|f| f.access_flags.contains(FieldFlags::ENUM))
        .filter_map(|f| cf.constant_pool.get_str(f.name_index).ok().map(|s| s.into_owned()))
        .collect();
    let values = &ir.values;
    for s in &mut ir.stmts {
        if let Stmt::PutStatic { owner, .. } = &s.stmt {
            if owner == enum_class {
                let is_enum_boilerplate = match &s.stmt {
                    Stmt::PutStatic { name, value, .. } => {
                        name == "$VALUES"
                            || name == "ENUM$VALUES"
                            || enum_fields.contains(name.as_str())
                            || matches!(&values[value.index()].op, ValueOp::NewObject { class_name, .. } if class_name == enum_class)
                    }
                    _ => false,
                };
                if is_enum_boilerplate {
                    s.stmt = Stmt::Nop;
                }
            }
        }
    }
}

/// Compute the sanitized relative `.java` path matching the emitted top-level class declaration
/// (e.g. `okio/-DeprecatedUtf8` -> `okio/_DeprecatedUtf8.java`, `pkg/Outer$Inner` -> `pkg/Outer$Inner.java`,
/// while preserving special JPMS/package filenames `module-info.java` and `package-info.java`).
pub fn sanitized_java_rel_path(internal_name: &str) -> String {
    match internal_name.rfind('/') {
        Some(pos) => {
            let pkg = &internal_name[..pos];
            let raw_cls = &internal_name[pos + 1..];
            if raw_cls == "module-info" || raw_cls == "package-info" {
                format!("{pkg}/{raw_cls}.java")
            } else {
                let cls = sanitize_type_ident(raw_cls);
                format!("{pkg}/{cls}.java")
            }
        }
        None => {
            if internal_name == "module-info" || internal_name == "package-info" {
                format!("{internal_name}.java")
            } else {
                format!("{}.java", sanitize_type_ident(internal_name))
            }
        }
    }
}

fn type_params_use_only(params: &[TypeParam], declared: &HashSet<&str>) -> bool {
    params.iter().all(|tp| {
        tp.class_bound
            .as_ref()
            .map_or(true, |b| type_sig_uses_only(b, declared))
            && tp
                .interface_bounds
                .iter()
                .all(|b| type_sig_uses_only(b, declared))
    })
}

fn type_sig_needs_return_cast(t: &JavaTypeSig) -> bool {
    match t {
        JavaTypeSig::TypeVar(_) => true,
        JavaTypeSig::Array(inner) => type_sig_needs_return_cast(inner),
        _ => false,
    }
}

fn type_sig_has_tv_or_wildcard(t: &JavaTypeSig) -> bool {
    match t {
        JavaTypeSig::Primitive(_) => false,
        JavaTypeSig::TypeVar(_) => true,
        JavaTypeSig::Array(inner) => type_sig_has_tv_or_wildcard(inner),
        JavaTypeSig::Class(ct) => {
            let check = |a: &TypeArg| match a {
                TypeArg::Any | TypeArg::Extends(_) | TypeArg::Super(_) => true,
                TypeArg::Exact(inner) => type_sig_has_tv_or_wildcard(inner),
            };
            ct.base_args.iter().any(check)
                || ct.suffixes.iter().any(|s| s.type_args.iter().any(check))
        }
    }
}

fn is_synth_outer_this_field(name: &str) -> bool {
    match name.strip_prefix("this$") {
        Some(rest) => !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()),
        None => false,
    }
}

fn class_type_sig_uses_only(
    ct: &crate::signature::ClassTypeSig,
    declared: &HashSet<&str>,
) -> bool {
    let check_arg = |a: &crate::signature::TypeArg| -> bool {
        match a {
            crate::signature::TypeArg::Any => true,
            crate::signature::TypeArg::Exact(t)
            | crate::signature::TypeArg::Extends(t)
            | crate::signature::TypeArg::Super(t) => type_sig_uses_only(t, declared),
        }
    };
    ct.base_args.iter().all(check_arg)
        && ct
            .suffixes
            .iter()
            .all(|seg| seg.type_args.iter().all(check_arg))
}

fn type_sig_uses_only(t: &crate::signature::JavaTypeSig, declared: &HashSet<&str>) -> bool {
    match t {
        crate::signature::JavaTypeSig::Primitive(_) => true,
        crate::signature::JavaTypeSig::TypeVar(n) => declared.contains(n.as_str()),
        crate::signature::JavaTypeSig::Array(inner) => type_sig_uses_only(inner, declared),
        crate::signature::JavaTypeSig::Class(ct) => class_type_sig_uses_only(ct, declared),
    }
}

fn sanitize_type_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    for (i, ch) in raw.chars().enumerate() {
        let valid = if i == 0 {
            ch.is_ascii_alphabetic() || ch == '_' || ch == '$'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'
        };
        if valid {
            out.push(ch);
        } else if i == 0 && ch.is_ascii_digit() {
            out.push('_');
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || is_java_keyword(&out) {
        format!("_{out}")
    } else {
        out
    }
}

fn sanitize_member_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    for (i, ch) in raw.chars().enumerate() {
        let valid = if i == 0 {
            ch.is_ascii_alphabetic() || ch == '_' || ch == '$'
        } else {
            ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'
        };
        if valid {
            out.push(ch);
        } else if i == 0 && ch.is_ascii_digit() {
            out.push('_');
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || is_java_keyword(&out) {
        format!("_{out}")
    } else {
        out
    }
}

/// Return the declared simple class name matching `emit_type_decl` (keeps `Outer$1` intact for
/// anonymous/local/synthetic numeric `$N` nested classes instead of truncating to `_1`).
fn self_class_decl_name(internal: &str) -> String {
    let base = internal.rsplit('/').next().unwrap_or(internal);
    let tail = base.rsplit('$').next().unwrap_or(base);
    if tail.chars().next().map_or(true, |c| c.is_ascii_digit()) {
        sanitize_type_ident(base)
    } else {
        sanitize_type_ident(tail)
    }
}

fn reindent_multiline(s: &str, indent: usize) -> String {
    if !s.contains('\n') || indent == 0 {
        return s.to_string();
    }
    let pad = "    ".repeat(indent);
    let mut out = String::with_capacity(s.len() + pad.len() * 8);
    for (i, line) in s.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
            if !line.is_empty() {
                out.push_str(&pad);
            }
        }
        out.push_str(line);
    }
    out
}

fn normalize_nested_name(internal: &str) -> String {
    let (pkg_prefix, class_part) = match internal.rfind('/') {
        Some(pos) => (&internal[..=pos], &internal[pos + 1..]),
        None => ("", internal),
    };
    if !class_part.contains('$') {
        return internal.to_string();
    }
    let parts: Vec<&str> = class_part.split('$').collect();
    if parts.iter().skip(1).all(|p| {
        p.chars()
            .next()
            .map_or(false, |c| c.is_ascii_alphabetic() || c == '_')
    }) {
        format!("{pkg_prefix}{}", parts.join("."))
    } else {
        internal.to_string()
    }
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("    ");
    }
}

fn wrap_prec(s: String, my_prec: u8, parent_prec: u8) -> String {
    if my_prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}

fn binop_prec(op: BinOp) -> u8 {
    match op {
        BinOp::LogOr => 2,
        BinOp::LogAnd => 3,
        BinOp::BitOr => 4,
        BinOp::BitXor => 5,
        BinOp::BitAnd => 6,
        BinOp::Eq | BinOp::Ne => 7,
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 8,
        BinOp::Shl | BinOp::Shr | BinOp::Ushr => 9,
        BinOp::Add | BinOp::Sub => 10,
        BinOp::Mul | BinOp::Div | BinOp::Rem => 11,
        BinOp::LCmp | BinOp::CmpL | BinOp::CmpG => 14,
    }
}

fn binop_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::Shl => "<<",
        BinOp::Shr => ">>",
        BinOp::Ushr => ">>>",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::LogAnd => "&&",
        BinOp::LogOr => "||",
        BinOp::LCmp | BinOp::CmpL | BinOp::CmpG => "==",
    }
}

fn format_int_literal(n: i32) -> String {
    if n == i32::MIN {
        "Integer.MIN_VALUE".to_string()
    } else {
        n.to_string()
    }
}

fn format_long_literal(n: i64) -> String {
    if n == i64::MIN {
        "Long.MIN_VALUE".to_string()
    } else {
        format!("{n}L")
    }
}

fn format_float_literal(f: f32) -> String {
    if f.is_nan() {
        "Float.NaN".to_string()
    } else if f.is_infinite() {
        if f.is_sign_positive() {
            "Float.POSITIVE_INFINITY".to_string()
        } else {
            "Float.NEGATIVE_INFINITY".to_string()
        }
    } else if f == 0.0 && f.is_sign_negative() {
        "-0.0f".to_string()
    } else {
        let s = format!("{f}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            format!("{s}f")
        } else {
            format!("{s}.0f")
        }
    }
}

fn format_double_literal(d: f64) -> String {
    if d.is_nan() {
        "Double.NaN".to_string()
    } else if d.is_infinite() {
        if d.is_sign_positive() {
            "Double.POSITIVE_INFINITY".to_string()
        } else {
            "Double.NEGATIVE_INFINITY".to_string()
        }
    } else if d == 0.0 && d.is_sign_negative() {
        "-0.0d".to_string()
    } else {
        let s = format!("{d}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            format!("{s}d")
        } else {
            format!("{s}.0d")
        }
    }
}

fn format_char_literal(code_unit: u16) -> String {
    match code_unit {
        0 => "'\\000'".to_string(),
        0x08 => "'\\b'".to_string(),
        0x09 => "'\\t'".to_string(),
        0x0A => "'\\n'".to_string(),
        0x0C => "'\\f'".to_string(),
        0x0D => "'\\r'".to_string(),
        0x27 => "'\\''".to_string(),
        0x5C => "'\\\\'".to_string(),
        0x20..=0x7E => format!("'{}'", code_unit as u8 as char),
        _ => format!("(char) 0x{code_unit:04X}"),
    }
}

/// Format a Java string literal safely (never emitting lexer-breaking `\u000a`/`\u000d`,
/// using 3-digit octal `\000` for NUL and `\uXXXX` surrogate pairs for non-ASCII so compilation
/// is independent of host `javac -encoding`).
pub fn format_string_literal(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\0' => out.push_str("\\000"),
            c if (c as u32) >= 0x20 && (c as u32) <= 0x7E => out.push(c),
            c => {
                // Encode via UTF-16 `\uXXXX` escapes (safe for surrogate pairs and all encodings)
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04X}", *u);
                }
            }
        }
    }
    out.push('"');
    out
}

fn format_literal(lit: &Literal, ctx: &EmitContext<'_, '_>) -> String {
    match lit {
        Literal::Null => "null".to_string(),
        Literal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Literal::Int(n) => format_int_literal(*n),
        Literal::Long(n) => format_long_literal(*n),
        Literal::Float(f) => format_float_literal(*f),
        Literal::Double(d) => format_double_literal(*d),
        Literal::String(s) => format_string_literal(s),
        Literal::Class(ty) => format!("{}.class", ctx.format_type(ty)),
    }
}

fn is_anonymous_class_name(internal: &str) -> bool {
    let base = internal.rsplit('/').next().unwrap_or(internal);
    match base.rsplit_once('$') {
        Some((_, suffix)) => !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()),
        None => false,
    }
}

fn top_level_internal_of(internal: &str) -> &str {
    let slash_pos = internal.rfind('/').map(|p| p + 1).unwrap_or(0);
    if let Some(dollar_off) = internal[slash_pos..].find('$') {
        &internal[..slash_pos + dollar_off]
    } else {
        internal
    }
}

const JAVA_LANG_SIMPLE_NAMES: &[&str] = &[
    "Object", "String", "Class", "Thread", "Throwable", "Exception", "RuntimeException", "Error",
    "System", "Math", "StrictMath", "Number", "Integer", "Long", "Double", "Float", "Short",
    "Byte", "Boolean", "Character", "Void", "Enum", "Record", "Module", "ModuleLayer", "Package",
    "Process", "ProcessBuilder", "ProcessHandle", "Runtime", "SecurityManager", "Compiler",
    "ClassLoader", "StringBuilder", "StringBuffer", "CharSequence", "Appendable", "Comparable",
    "Iterable", "Readable", "Runnable", "AutoCloseable", "Cloneable", "Override", "Deprecated",
    "SuppressWarnings", "FunctionalInterface", "SafeVarargs", "StackTraceElement", "StackWalker",
    "ThreadGroup", "ThreadLocal", "InheritableThreadLocal", "AssertionError",
    "IllegalArgumentException", "IllegalStateException", "NullPointerException",
    "IndexOutOfBoundsException", "ArrayIndexOutOfBoundsException", "StringIndexOutOfBoundsException",
    "UnsupportedOperationException", "ArithmeticException", "ClassCastException",
    "NumberFormatException", "SecurityException", "InterruptedException",
    "CloneNotSupportedException", "ClassNotFoundException", "NoSuchMethodException",
    "NoSuchFieldException", "IllegalAccessException", "InstantiationException",
    "ReflectiveOperationException", "LinkageError", "NoClassDefFoundError", "NoSuchMethodError",
    "NoSuchFieldError", "OutOfMemoryError", "StackOverflowError", "VirtualMachineError",
    "InternalError", "UnknownError", "BootstrapMethodError", "ExceptionInInitializerError",
    "IncompatibleClassChangeError", "AbstractMethodError", "UnsatisfiedLinkError", "VerifyError",
    "NegativeArraySizeException", "ArrayStoreException", "EnumConstantNotPresentException",
    "TypeNotPresentException", "IllegalMonitorStateException", "IllegalThreadStateException",
    "IllegalCallerException", "LayerInstantiationException", "MatchException",
    "WrongThreadException", "ScopedValue", "StableValue", "ClassValue",
];

/// Pre-compute an unambiguous, collision-free `ImportTable` mapping top-level external JVM internal
/// names (e.g. `java/util/List`) to their short simple names (`List`).
fn build_import_table(
    top_cf: &ClassFile<'_>,
    inner_map: &HashMap<String, &ClassFile<'_>>,
    current_pkg: Option<&str>,
    index: &ClassIndex,
) -> HashMap<String, String> {
    let mut forbidden: HashSet<String> = JAVA_LANG_SIMPLE_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect();

    // Forbid all same-package top-level classes in `index` in O(1) so imports NEVER shadow same-package classes!
    let cur_pkg_slash = current_pkg.map(|p| p.replace('.', "/"));
    for simple in index.same_package_simples(cur_pkg_slash.as_deref().unwrap_or("")) {
        forbidden.insert(simple.clone());
    }

    let mut candidates: BTreeSet<String> = BTreeSet::new();

    let add_internal = |raw: &str, cands: &mut BTreeSet<String>, forb: &mut HashSet<String>| {
        let clean = raw.trim_start_matches('[');
        let clean = if clean.starts_with('L') && clean.ends_with(';') {
            &clean[1..clean.len() - 1]
        } else {
            clean
        };
        if !clean.contains('/') {
            return; // primitive or default package (cannot be imported in Java)
        }
        let top = top_level_internal_of(clean);
        let Some((pkg_slash, simple)) = top.rsplit_once('/') else {
            return;
        };
        if simple.is_empty()
            || !simple.as_bytes()[0].is_ascii_uppercase()
            || !simple.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || is_java_keyword(simple)
        {
            return;
        }
        if pkg_slash == "java/lang" {
            forb.insert(simple.to_string());
            return;
        }
        if cur_pkg_slash.as_deref() == Some(pkg_slash) {
            forb.insert(simple.to_string());
            return;
        }
        cands.insert(top.to_string());
    };

    let add_jtype = |ty: &JType, cands: &mut BTreeSet<String>, forb: &mut HashSet<String>| {
        let mut cur = ty;
        while let JType::Array { elem, .. } = cur {
            cur = elem;
        }
        if let JType::Object(internal) = cur {
            add_internal(internal, cands, forb);
        }
    };

    fn scan_type_sig(
        sig: &JavaTypeSig,
        cands: &mut BTreeSet<String>,
        forb: &mut HashSet<String>,
        cur_pkg_slash: Option<&str>,
    ) {
        match sig {
            JavaTypeSig::Primitive(_) | JavaTypeSig::TypeVar(_) => {}
            JavaTypeSig::Array(inner) => scan_type_sig(inner, cands, forb, cur_pkg_slash),
            JavaTypeSig::Class(ct) => scan_class_sig(ct, cands, forb, cur_pkg_slash),
        }
    }
    fn scan_class_sig(
        ct: &ClassTypeSig,
        cands: &mut BTreeSet<String>,
        forb: &mut HashSet<String>,
        cur_pkg_slash: Option<&str>,
    ) {
        let top = top_level_internal_of(&ct.base_internal);
        if let Some((pkg_slash, simple)) = top.rsplit_once('/') {
            if !simple.is_empty()
                && simple.as_bytes()[0].is_ascii_uppercase()
                && simple.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                && !is_java_keyword(simple)
            {
                if pkg_slash == "java/lang" || cur_pkg_slash == Some(pkg_slash) {
                    forb.insert(simple.to_string());
                } else {
                    cands.insert(top.to_string());
                }
            }
        }
        let mut scan_arg = |a: &TypeArg| match a {
            TypeArg::Any => {}
            TypeArg::Exact(t) | TypeArg::Extends(t) | TypeArg::Super(t) => {
                scan_type_sig(t, cands, forb, cur_pkg_slash);
            }
        };
        for a in &ct.base_args {
            scan_arg(a);
        }
        for seg in &ct.suffixes {
            for a in &seg.type_args {
                scan_arg(a);
            }
        }
    }

    let mut scan_cf = |cf: &ClassFile<'_>| {
        let cp = &cf.constant_pool;
        if let Ok(this_name) = cf.this_class_name() {
            let base = this_name.rsplit('/').next().unwrap_or(this_name.as_ref());
            for part in base.split('$') {
                if !part.is_empty() {
                    forbidden.insert(part.to_string());
                }
            }
        }
        // Forbid all nested simple names in InnerClasses and type params in Signatures
        for attr in &cf.attributes {
            match attr {
                Attribute::InnerClasses(list) => {
                    for ii in list {
                        if ii.inner_name_index != 0 {
                            if let Ok(iname) = cp.get_str(ii.inner_name_index) {
                                forbidden.insert(iname.into_owned());
                            }
                        }
                    }
                }
                Attribute::Signature(idx) => {
                    if let Ok(sig) = cp.get_str(*idx) {
                        if let Some(cs) = parse_class_signature(&sig) {
                            for tp in &cs.type_params {
                                forbidden.insert(tp.name.clone());
                                if let Some(ref cb) = tp.class_bound {
                                    scan_type_sig(cb, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                                }
                                for ib in &tp.interface_bounds {
                                    scan_type_sig(ib, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                                }
                            }
                            scan_class_sig(&cs.super_class, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                            for iface in &cs.interfaces {
                                scan_class_sig(iface, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // Forbid field names (prevents `FieldName.x` colliding with `import pkg.FieldName`)
        for f in &cf.fields {
            if let Ok(fname) = cp.get_str(f.name_index) {
                forbidden.insert(fname.into_owned());
            }
            if let Ok(desc) = cp.get_str(f.descriptor_index) {
                if let Ok(ty) = parse_field_descriptor(&desc) {
                    add_jtype(&ty, &mut candidates, &mut forbidden);
                }
            }
            for attr in &f.attributes {
                if let Attribute::Signature(idx) = attr {
                    if let Ok(sig) = cp.get_str(*idx) {
                        if let Some(fs) = parse_field_signature(&sig) {
                            scan_type_sig(&fs, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                        }
                    }
                }
            }
        }
        // Method descriptors, signatures, and type parameters
        for m in &cf.methods {
            if let Ok(desc) = cp.get_str(m.descriptor_index) {
                if let Ok(md) = parse_method_descriptor(&desc) {
                    for p in &md.params {
                        add_jtype(p, &mut candidates, &mut forbidden);
                    }
                    add_jtype(&md.return_type, &mut candidates, &mut forbidden);
                }
            }
            for attr in &m.attributes {
                if let Attribute::Signature(idx) = attr {
                    if let Ok(sig) = cp.get_str(*idx) {
                        if let Some(ms) = parse_method_signature(&sig) {
                            for tp in &ms.type_params {
                                forbidden.insert(tp.name.clone());
                                if let Some(ref cb) = tp.class_bound {
                                    scan_type_sig(cb, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                                }
                                for ib in &tp.interface_bounds {
                                    scan_type_sig(ib, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                                }
                            }
                            for p in &ms.params {
                                scan_type_sig(p, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                            }
                            scan_type_sig(&ms.return_type, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                            for th in &ms.throws {
                                scan_type_sig(th, &mut candidates, &mut forbidden, cur_pkg_slash.as_deref());
                            }
                        }
                    }
                }
            }
        }
        // Scan all CP Class & NameAndType entries (covers annotations, casts, catch types, invokes, lambdas!)
        for idx in 1..cp.len() {
            match cp.get(idx as u16) {
                Ok(CpEntry::Class { name_index }) => {
                    if let Ok(cname) = cp.get_str(*name_index) {
                        add_internal(&cname, &mut candidates, &mut forbidden);
                    }
                }
                Ok(CpEntry::NameAndType { descriptor_index, .. }) => {
                    if let Ok(desc) = cp.get_str(*descriptor_index) {
                        if desc.starts_with('(') {
                            if let Ok(md) = parse_method_descriptor(&desc) {
                                for p in &md.params {
                                    add_jtype(p, &mut candidates, &mut forbidden);
                                }
                                add_jtype(&md.return_type, &mut candidates, &mut forbidden);
                            }
                        } else if let Ok(ty) = parse_field_descriptor(&desc) {
                            add_jtype(&ty, &mut candidates, &mut forbidden);
                        }
                    }
                }
                Ok(CpEntry::Utf8(s)) => {
                    let dec = s.decode();
                    if dec.starts_with('L') && dec.ends_with(';') && dec.contains('/') {
                        add_internal(&dec, &mut candidates, &mut forbidden);
                    }
                }
                _ => {}
            }
        }
    };

    scan_cf(top_cf);
    for icf in inner_map.values() {
        scan_cf(icf);
    }

    // Group candidates by simple name; only import unambiguous, non-forbidden simple names!
    let mut by_simple: HashMap<String, Vec<String>> = HashMap::new();
    for top in candidates {
        if let Some((_, simple)) = top.rsplit_once('/') {
            if !forbidden.contains(simple) {
                by_simple.entry(simple.to_string()).or_default().push(top);
            }
        }
    }

    let mut imports = HashMap::new();
    for (simple, list) in by_simple {
        if list.len() == 1 {
            imports.insert(list.into_iter().next().unwrap(), simple);
        }
    }
    imports
}

/// Filter `imports` to only those whose short simple name actually appears as a standalone
/// identifier (not preceded by `.`) in the emitted `body`, returning sorted Java dotted FQNs.
fn collect_used_imports(imports: &HashMap<String, String>, body: &str) -> Vec<String> {
    if imports.is_empty() {
        return Vec::new();
    }
    // Single-pass identifier scan over `body` (skipping string/char literals)
    let mut seen_idents: HashSet<&str> = HashSet::new();
    let bytes = body.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let b = bytes[i];
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if b.is_ascii_uppercase() {
            let prev_is_ident_or_dot = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'$'
                    || bytes[i - 1] == b'.');
            let start = i;
            i += 1;
            while i < n
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            if !prev_is_ident_or_dot {
                if let Ok(tok) = std::str::from_utf8(&bytes[start..i]) {
                    seen_idents.insert(tok);
                }
            }
            continue;
        }
        i += 1;
    }

    let mut used: Vec<String> = imports
        .iter()
        .filter(|(_, simple)| seen_idents.contains(simple.as_str()))
        .map(|(internal, _)| internal.replace('/', "."))
        .collect();
    used.sort();
    used
}

/// Pre-scan `top_cf` and `inner_map` for javac `$SwitchMap$` static initializers and ECJ
/// `$SWITCH_TABLE$` methods so `switch ($SwitchMap$[e.ordinal()])` restores cleanly to `switch (e)`.
fn build_enum_switch_maps(
    top_cf: &ClassFile<'_>,
    inner_map: &HashMap<String, &ClassFile<'_>>,
    index: &ClassIndex,
) -> (HashMap<(String, String), EnumSwitchTable>, HashSet<String>) {
    let mut tables: HashMap<(String, String), EnumSwitchTable> = HashMap::new();
    let mut holders: HashSet<String> = HashSet::new();

    let mut scan_cf = |cf: &ClassFile<'_>, is_inner: bool| {
        let Ok(cf_name) = cf.this_class_name() else {
            return;
        };
        let cf_name = cf_name.into_owned();
        let cp = &cf.constant_pool;

        // 0. If `cf` itself is an `enum`, record its 0-based constant ordinals for JDK 21+ `e.ordinal()` switches!
        if cf.access_flags.contains(ClassFlags::ENUM) {
            let mut case_to_const = HashMap::new();
            let mut ord = 0i32;
            for f in &cf.fields {
                if f.access_flags.contains(FieldFlags::ENUM) {
                    if let Ok(fname) = cp.get_str(f.name_index) {
                        case_to_const.insert(ord, fname.into_owned());
                        ord += 1;
                    }
                }
            }
            if !case_to_const.is_empty() {
                tables.insert(
                    (cf_name.clone(), "<ordinal>".to_string()),
                    EnumSwitchTable {
                        enum_class: cf_name.clone(),
                        case_to_const,
                    },
                );
            }
        }

        // 1. Collect `$SwitchMap$` static int[] fields on `cf`
        let mut switchmap_fields: Vec<String> = Vec::new();
        for f in &cf.fields {
            if f.access_flags.contains(FieldFlags::STATIC) {
                if let (Ok(fname), Ok(fdesc)) =
                    (cp.get_str(f.name_index), cp.get_str(f.descriptor_index))
                {
                    if fdesc.as_ref() == "[I"
                        && (fname.starts_with("$SwitchMap$") || fname.starts_with("$SWITCH_TABLE$"))
                    {
                        switchmap_fields.push(fname.into_owned());
                    }
                }
            }
        }

        if !switchmap_fields.is_empty() {
            if let Some(clinit) = cf
                .methods
                .iter()
                .find(|m| cp.get_str(m.name_index).ok().as_deref() == Some("<clinit>"))
            {
                if let Some(code) = find_code_attr(&clinit.attributes) {
                    if let Ok(mut ir) = lift_method(cf, clinit, code) {
                        infer_types_with_index(&mut ir, index);
                        run_sugar_and_dessa_with_index(&mut ir, index);
                        extract_switchmap_entries_from_ir(&ir, None, &mut tables);
                    }
                }
            }
        }

        // 2. Also scan ECJ synthetic static `$SWITCH_TABLE$*()` methods returning `int[]`
        for m in &cf.methods {
            if m.access_flags.contains(MethodFlags::STATIC) {
                if let (Ok(mname), Ok(mdesc)) =
                    (cp.get_str(m.name_index), cp.get_str(m.descriptor_index))
                {
                    if mname.starts_with("$SWITCH_TABLE$") && mdesc.as_ref() == "()[I" {
                        if let Some(code) = find_code_attr(&m.attributes) {
                            if let Ok(mut ir) = lift_method(cf, m, code) {
                                infer_types_with_index(&mut ir, index);
                                run_sugar_and_dessa_with_index(&mut ir, index);
                                extract_switchmap_entries_from_ir(
                                    &ir,
                                    Some((cf_name.clone(), mname.into_owned())),
                                    &mut tables,
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3. Check if `cf` is a pure synthetic `$SwitchMap$` holder class (e.g., `Preferences$3`)
        if is_inner
            && is_anonymous_class_name(&cf_name)
            && !switchmap_fields.is_empty()
            && cf.fields.len() == switchmap_fields.len()
            && switchmap_fields
                .iter()
                .all(|fnm| tables.contains_key(&(cf_name.clone(), fnm.clone())))
            && cf.methods.iter().all(|m| {
                m.access_flags.contains(MethodFlags::SYNTHETIC)
                    || cp.get_str(m.name_index).ok().as_deref() == Some("<clinit>")
            })
        {
            holders.insert(cf_name);
        }
    };

    scan_cf(top_cf, false);
    for icf in inner_map.values() {
        scan_cf(icf, true);
    }
    (tables, holders)
}

fn extract_switchmap_entries_from_ir(
    ir: &MethodIr,
    fixed_key: Option<(String, String)>,
    out: &mut HashMap<(String, String), EnumSwitchTable>,
) {
    // Map local vars bound to a static `$SwitchMap$` field via `PutStatic` or `AssignVar`
    let mut var_to_field: HashMap<VarId, (String, String)> = HashMap::new();
    let mut var_to_val: HashMap<VarId, ValueId> = HashMap::new();
    for s in &ir.stmts {
        match &s.stmt {
            Stmt::AssignVar { var, value } => {
                var_to_val.insert(*var, *value);
                if let ValueOp::GetStatic { owner, name, .. } = &ir.val(*value).op {
                    var_to_field.insert(*var, (owner.clone(), name.clone()));
                }
            }
            Stmt::PutStatic {
                owner, name, value, ..
            } => {
                if let Some(bv) = ir.val(*value).bound_var {
                    var_to_field.insert(bv, (owner.clone(), name.clone()));
                } else if let ValueOp::Var(v) = ir.val(*value).op {
                    var_to_field.insert(v, (owner.clone(), name.clone()));
                }
            }
            _ => {}
        }
    }

    let resolve_val = |mut v: ValueId| -> ValueId {
        for _ in 0..4 {
            if let Some(bv) = ir.val(v).bound_var {
                if let Some(&next) = var_to_val.get(&bv) {
                    if next != v {
                        v = next;
                        continue;
                    }
                }
            } else if let ValueOp::Var(vid) = ir.val(v).op {
                if let Some(&next) = var_to_val.get(&vid) {
                    if next != v {
                        v = next;
                        continue;
                    }
                }
            }
            break;
        }
        v
    };

    for s in &ir.stmts {
        let Stmt::ArrayStore {
            array,
            index,
            value,
            ..
        } = s.stmt
        else {
            continue;
        };
        let ValueOp::Const(Literal::Int(case_num)) = ir.val(value).op else {
            continue;
        };
        let idx_v = resolve_val(index);
        let ValueOp::Invoke {
            name: ord_name,
            receiver: Some(enum_const_raw),
            args: ord_args,
            ..
        } = &ir.val(idx_v).op
        else {
            continue;
        };
        if ord_name != "ordinal" || !ord_args.is_empty() {
            continue;
        }
        let enum_const_v = resolve_val(*enum_const_raw);
        let ValueOp::GetStatic {
            owner: enum_cls,
            name: const_name,
            ..
        } = &ir.val(enum_const_v).op
        else {
            continue;
        };

        let key_opt = if let Some(ref fk) = fixed_key {
            Some(fk.clone())
        } else {
            match &ir.val(array).op {
                ValueOp::GetStatic { owner, name, .. } => Some((owner.clone(), name.clone())),
                ValueOp::Var(v) => var_to_field.get(v).cloned(),
                _ => ir
                    .val(array)
                    .bound_var
                    .and_then(|bv| var_to_field.get(&bv).cloned()),
            }
        };
        let Some(key) = key_opt else {
            continue;
        };
        let entry = out.entry(key).or_insert_with(|| EnumSwitchTable {
            enum_class: enum_cls.clone(),
            case_to_const: HashMap::new(),
        });
        if entry.enum_class == *enum_cls {
            entry.case_to_const.insert(case_num, const_name.clone());
        }
    }
}

/// Pre-analyze anonymous inner classes in `inner_map` to determine which ones can be cleanly
/// inlined at their `new Outer$N(...)` call sites (preserving pure immutable `EmitContext` with zero `RefCell`).
fn build_inlineable_anons(
    top_cf: &ClassFile<'_>,
    inner_map: &HashMap<String, &ClassFile<'_>>,
    index: &ClassIndex,
) -> HashMap<String, AnonClassPlan> {
    let mut out = HashMap::new();
    if inner_map.is_empty() {
        return out;
    }

    // Collect enum class names in this bundle so we never steal enum constant anonymous subclasses
    let mut enum_classes: HashSet<String> = HashSet::new();
    if top_cf.access_flags.contains(ClassFlags::ENUM) {
        if let Ok(n) = top_cf.this_class_name() {
            enum_classes.insert(n.into_owned());
        }
    }
    for (name, icf) in inner_map {
        if icf.access_flags.contains(ClassFlags::ENUM) {
            enum_classes.insert(name.clone());
        }
    }

    // Track anonymous class constructor refs and any external direct field/method refs on `anon`
    // (if external code invokes custom non-inherited members on `Outer$N`, don't inline it).
    let mut ctor_referenced: HashSet<String> = HashSet::new();
    let mut external_member_referenced: HashSet<String> = HashSet::new();
    let mut scan_cp_refs = |cf: &ClassFile<'_>| {
        let self_cls = cf.this_class_name().map(|s| s.into_owned()).unwrap_or_default();
        let cp = &cf.constant_pool;
        for idx in 1..cp.len() {
            match cp.get(idx as u16) {
                Ok(CpEntry::Methodref {
                    class_index,
                    name_and_type_index,
                }) => {
                    if let (Ok(cls), Ok((mname, _))) = (
                        cp.get_class_name(*class_index),
                        cp.get_name_and_type(*name_and_type_index),
                    ) {
                        if mname.as_ref() == "<init>" {
                            ctor_referenced.insert(cls.into_owned());
                        } else if cls.as_ref() != self_cls {
                            external_member_referenced.insert(cls.into_owned());
                        }
                    }
                }
                Ok(CpEntry::Fieldref { class_index, .. }) => {
                    if let Ok(cls) = cp.get_class_name(*class_index) {
                        if cls.as_ref() != self_cls {
                            external_member_referenced.insert(cls.into_owned());
                        }
                    }
                }
                _ => {}
            }
        }
    };
    scan_cp_refs(top_cf);
    for icf in inner_map.values() {
        scan_cp_refs(icf);
    }

    for (name, &anon_cf) in inner_map {
        if !is_anonymous_class_name(name)
            || !ctor_referenced.contains(name)
            || external_member_referenced.contains(name)
        {
            continue;
        }
        if anon_cf.access_flags.contains(ClassFlags::INTERFACE)
            || anon_cf.access_flags.contains(ClassFlags::ENUM)
            || anon_cf.access_flags.contains(ClassFlags::ANNOTATION)
        {
            continue;
        }
        let super_name = anon_cf
            .super_class_name()
            .map(|s| s.into_owned())
            .unwrap_or_else(|| "java/lang/Object".to_string());
        if enum_classes.contains(&super_name) {
            continue;
        }
        let cp = &anon_cf.constant_pool;
        let interfaces: Vec<String> = anon_cf
            .interfaces
            .iter()
            .filter_map(|&idx| cp.get_class_name(idx).ok().map(|s| s.into_owned()))
            .collect();

        // Java anonymous class syntax supports either `new Interface() {}` (super=Object, 1 iface)
        // or `new SuperClass(args) {}` (0 interfaces).
        let (super_type, is_iface_anon) = if super_name == "java/lang/Object" && interfaces.len() == 1 {
            (interfaces[0].clone(), true)
        } else if interfaces.is_empty() {
            (super_name.clone(), false)
        } else {
            continue;
        };

        // Extract optional generic ClassSignature for `new Comparator<Foo>() {}`
        let super_type_sig = anon_cf
            .attributes
            .iter()
            .find_map(|a| match *a {
                Attribute::Signature(idx) => cp.get_str(idx).ok(),
                _ => None,
            })
            .and_then(|s| parse_class_signature(&s))
            .and_then(|cs| {
                if is_iface_anon {
                    cs.interfaces.into_iter().next()
                } else {
                    Some(cs.super_class)
                }
            })
            .filter(|ct| ct.base_internal == super_type && !ct.base_args.is_empty());

        // Must have no static fields/methods or `<clinit>` (Java 8 anonymous classes disallow non-const statics)
        let has_static_member = anon_cf
            .fields
            .iter()
            .any(|f| f.access_flags.contains(FieldFlags::STATIC))
            || anon_cf.methods.iter().any(|m| {
                m.access_flags.contains(MethodFlags::STATIC)
                    && !m.access_flags.contains(MethodFlags::SYNTHETIC)
            })
            || anon_cf
                .methods
                .iter()
                .any(|m| cp.get_str(m.name_index).ok().as_deref() == Some("<clinit>"));
        if has_static_member {
            continue;
        }

        // Must have exactly 1 `<init>` method
        let ctors: Vec<&MethodInfo<'_>> = anon_cf
            .methods
            .iter()
            .filter(|m| cp.get_str(m.name_index).ok().as_deref() == Some("<init>"))
            .collect();
        if ctors.len() != 1 {
            continue;
        }
        let ctor = ctors[0];
        let Ok(cdesc) = cp.get_str(ctor.descriptor_index) else {
            continue;
        };
        let Ok(cmd) = parse_method_descriptor(&cdesc) else {
            continue;
        };
        let Some(code) = find_code_attr(&ctor.attributes) else {
            continue;
        };
        let Ok(mut ir) = lift_method(anon_cf, ctor, code) else {
            continue;
        };
        infer_types_with_index(&mut ir, index);
        run_sugar_and_dessa_with_index(&mut ir, index);

        // Parse constructor preamble (`SuperOrThisInit { is_super: true }` + synthetic
        // `this$0`/`val$...` captures + JDK 22+ `Objects.requireNonNull(this$0)`).
        // Any remaining statements/blocks after `super(...)` become an instance initializer `{ ... }`
        // (supporting double-brace `new ArrayList<>() {{ add(...); }}` and similar patterns),
        // provided the structured body is valid inside a Java instance initializer (no interior `return;`).
        let mut field_captures: HashMap<String, (usize, bool)> = HashMap::new();
        let mut super_args: Option<Vec<(AnonSuperArg, JType)>> = None;
        let mut clean = true;
        let mut seen_init_stmt = false;
        let mut preamble_indices: Vec<usize> = Vec::new();

        // Map `VarId` of each constructor param (slot index) -> 0-based param index
        let mut param_var_to_idx: HashMap<VarId, usize> = HashMap::new();
        for (pi, &pv) in ir.param_vars.iter().enumerate() {
            param_var_to_idx.insert(pv, pi);
        }
        let value_to_param_idx = |ir: &MethodIr, v: ValueId| -> Option<usize> {
            if let Some(bv) = ir.val(v).bound_var {
                if let Some(&pi) = param_var_to_idx.get(&bv) {
                    return Some(pi);
                }
            }
            match ir.val(v).op {
                ValueOp::Var(vid) => param_var_to_idx.get(&vid).copied(),
                ValueOp::Param { slot, is_this: false } => {
                    ir.param_vars
                        .iter()
                        .position(|&pv| ir.var(pv).slot_hint == Some(slot))
                }
                _ => None,
            }
        };

        let entry_stmt_ids = ir.block(ir.entry).stmts.clone();
        for (si, &sid) in entry_stmt_ids.iter().enumerate() {
            match &ir.stmt(sid).stmt {
                Stmt::Nop => {}
                Stmt::SuperOrThisInit {
                    is_super: true,
                    args,
                    arg_types,
                } if !seen_init_stmt && super_args.is_none() => {
                    let mut parsed_args = Vec::with_capacity(args.len());
                    for (&a, ty) in args.iter().zip(arg_types.iter()) {
                        if let Some(pi) = value_to_param_idx(&ir, a) {
                            parsed_args.push((AnonSuperArg::Param(pi), ty.clone()));
                        } else if let ValueOp::Const(lit) = &ir.val(a).op {
                            parsed_args.push((AnonSuperArg::Literal(lit.clone()), ty.clone()));
                        } else {
                            clean = false;
                            break;
                        }
                    }
                    if !clean {
                        break;
                    }
                    super_args = Some(parsed_args);
                    preamble_indices.push(si);
                }
                Stmt::SuperOrThisInit { .. } => {
                    clean = false;
                    break;
                }
                Stmt::Eval(v)
                    if !seen_init_stmt
                        && matches!(
                            &ir.val(*v).op,
                            ValueOp::Invoke {
                                kind: InvokeKind::Static,
                                owner,
                                name,
                                args,
                                ..
                            } if owner == "java/util/Objects"
                                && name == "requireNonNull"
                                && args.len() == 1
                                && value_to_param_idx(&ir, args[0]).is_some()
                        ) =>
                {
                    // JDK 22+ synthetic `Objects.requireNonNull(this$0)` before `super(...)` in anon ctors
                    preamble_indices.push(si);
                }
                Stmt::PutField {
                    name: fname,
                    owner,
                    value,
                    ..
                } if !seen_init_stmt
                    && owner == name
                    && (is_synth_outer_this_field(fname) || fname.starts_with("val$")) =>
                {
                    if let Some(pi) = value_to_param_idx(&ir, *value) {
                        field_captures
                            .insert(fname.clone(), (pi, is_synth_outer_this_field(fname)));
                        preamble_indices.push(si);
                    } else {
                        clean = false;
                        break;
                    }
                }
                _ => {
                    // Any non-preamble statement before `super(...)` cannot be represented as `{ ... }`
                    if super_args.is_none() {
                        clean = false;
                        break;
                    }
                    seen_init_stmt = true;
                }
            }
        }

        if !clean {
            continue;
        }
        let Some(sargs) = super_args else {
            continue;
        };

        let has_init_body =
            seen_init_stmt || !matches!(ir.block(ir.entry).terminator, Terminator::Return(None));

        let init_ir = if has_init_body {
            // Strip constructor preamble (`super(...)`, synthetic captures, `requireNonNull`) so
            // only the instance-initializer body remains.
            for si in preamble_indices {
                let sid = entry_stmt_ids[si];
                ir.stmt_mut(sid).stmt = Stmt::Nop;
            }
            ir.is_constructor = false;
            structure_cfg(&mut ir);
            let Some(root) = ir.root_region else {
                continue;
            };
            // Java instance initializers forbid `return;` statements (JLS §8.6), constructor
            // calls, and assignments to captured outer parameters.
            if region_emits_return(&ir, root, true)
                || region_has_super_or_this_init(&ir, root)
                || region_mutates_any_param(&ir, root)
            {
                continue;
            }
            Some(ir)
        } else {
            None
        };

        out.insert(
            name.clone(),
            AnonClassPlan {
                super_type,
                super_type_sig,
                ctor_param_count: cmd.params.len(),
                field_captures,
                super_args: sargs,
                init_ir,
            },
        );
    }

    out
}

/// True if `emit_region` would emit any explicit `return` statement inside `rid` (forbidden in `{ ... }` initializers).
fn region_emits_return(ir: &MethodIr, rid: RegionId, is_tail_of_void: bool) -> bool {
    match ir.region(rid) {
        Region::Empty | Region::Block { .. } | Region::Break(_) | Region::Continue(_) | Region::Throw(_) => false,
        Region::Return(Some(_)) => true,
        Region::Return(None) => !is_tail_of_void,
        Region::Seq(items) => items.iter().enumerate().any(|(i, &r)| {
            let tail = is_tail_of_void && i + 1 == items.len();
            region_emits_return(ir, r, tail)
        }),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            region_emits_return(ir, *then_region, is_tail_of_void)
                || else_region.is_some_and(|e| region_emits_return(ir, e, is_tail_of_void))
        }
        Region::Synchronized { body, .. } => region_emits_return(ir, *body, is_tail_of_void),
        Region::Loop { body, .. } | Region::LabeledBlock { body, .. } => {
            region_emits_return(ir, *body, false)
        }
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| region_emits_return(ir, c.body, false)),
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
            region_emits_return(ir, *try_body, false)
                || catches.iter().any(|c| region_emits_return(ir, c.body, false))
                || finally_body.is_some_and(|f| region_emits_return(ir, f, false))
        }
    }
}

/// True if any statement inside `rid` is a `SuperOrThisInit`.
fn region_has_super_or_this_init(ir: &MethodIr, rid: RegionId) -> bool {
    match ir.region(rid) {
        Region::Block { stmts } => stmts
            .iter()
            .any(|&sid| matches!(ir.stmt(sid).stmt, Stmt::SuperOrThisInit { .. })),
        Region::Seq(items) => items
            .iter()
            .any(|&r| region_has_super_or_this_init(ir, r)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            region_has_super_or_this_init(ir, *then_region)
                || else_region.is_some_and(|e| region_has_super_or_this_init(ir, e))
        }
        Region::Loop { body, .. }
        | Region::Synchronized { body, .. }
        | Region::LabeledBlock { body, .. } => region_has_super_or_this_init(ir, *body),
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| region_has_super_or_this_init(ir, c.body)),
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
            region_has_super_or_this_init(ir, *try_body)
                || catches
                    .iter()
                    .any(|c| region_has_super_or_this_init(ir, c.body))
                || finally_body.is_some_and(|f| region_has_super_or_this_init(ir, f))
        }
        Region::Empty
        | Region::Break(_)
        | Region::Continue(_)
        | Region::Return(_)
        | Region::Throw(_) => false,
    }
}

/// True if any statement inside `rid` assigns to a constructor parameter `VarId`.
fn region_mutates_any_param(ir: &MethodIr, rid: RegionId) -> bool {
    let stmt_mutates = |sid: StmtId| -> bool {
        match ir.stmt(sid).stmt {
            Stmt::AssignVar { var, .. }
            | Stmt::CompoundAssign { var, .. }
            | Stmt::IncDec { var, .. } => ir.param_vars.contains(&var),
            _ => false,
        }
    };
    match ir.region(rid) {
        Region::Block { stmts } => stmts.iter().any(|&sid| stmt_mutates(sid)),
        Region::Seq(items) => items.iter().any(|&r| region_mutates_any_param(ir, r)),
        Region::If {
            then_region,
            else_region,
            ..
        } => {
            region_mutates_any_param(ir, *then_region)
                || else_region.is_some_and(|e| region_mutates_any_param(ir, e))
        }
        Region::Loop { kind, body, .. } => {
            let head_mut = match kind {
                LoopKind::For { init, update, .. } => {
                    init.is_some_and(stmt_mutates) || update.is_some_and(stmt_mutates)
                }
                LoopKind::ForEach { elem_var, .. } => ir.param_vars.contains(elem_var),
                _ => false,
            };
            head_mut || region_mutates_any_param(ir, *body)
        }
        Region::Synchronized { body, .. } | Region::LabeledBlock { body, .. } => {
            region_mutates_any_param(ir, *body)
        }
        Region::Switch { cases, .. } => cases
            .iter()
            .any(|c| region_mutates_any_param(ir, c.body)),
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
            region_mutates_any_param(ir, *try_body)
                || catches
                    .iter()
                    .any(|c| region_mutates_any_param(ir, c.body))
                || finally_body.is_some_and(|f| region_mutates_any_param(ir, f))
        }
        Region::Empty
        | Region::Break(_)
        | Region::Continue(_)
        | Region::Return(_)
        | Region::Throw(_) => false,
    }
}

/// Group a collection of parsed `ClassFile`s into `(top_level_class, nested_classes)` bundles.
/// Handles named member inner classes (`InnerClasses`), anonymous/local classes (`EnclosingMethod`),
/// Java 11+ JEP 181 nestmates (`NestHost`), and `$`-prefix fallback.
pub fn group_class_bundles<'a>(
    classes: &'a [ClassFile<'a>],
) -> Vec<(&'a ClassFile<'a>, Vec<&'a ClassFile<'a>>)> {
    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, cf) in classes.iter().enumerate() {
        if let Ok(name) = cf.this_class_name() {
            name_to_idx.insert(name.into_owned(), i);
        }
    }

    // Find which classes are nested inside another class present in `classes`.
    let mut parent_of: HashMap<usize, usize> = HashMap::new();
    for (i, cf) in classes.iter().enumerate() {
        let Ok(this_name) = cf.this_class_name() else {
            continue;
        };
        let mut found_parent = false;
        // 1. Named member inner class via `InnerClasses`
        for attr in &cf.attributes {
            if let Attribute::InnerClasses(list) = attr {
                for ii in list {
                    if ii.outer_class_info_index == 0 || ii.inner_name_index == 0 {
                        continue;
                    }
                    let Ok(iname) = cf.constant_pool.get_class_name(ii.inner_class_info_index) else {
                        continue;
                    };
                    let Ok(oname) = cf.constant_pool.get_class_name(ii.outer_class_info_index) else {
                        continue;
                    };
                    if iname == this_name && oname != this_name {
                        if let Some(&pidx) = name_to_idx.get(oname.as_ref()) {
                            parent_of.insert(i, pidx);
                            found_parent = true;
                        }
                    }
                }
            }
        }
        // 2. Anonymous / local class via `EnclosingMethod`
        if !found_parent {
            for attr in &cf.attributes {
                if let Attribute::EnclosingMethod { class_index, .. } = attr {
                    if let Ok(oname) = cf.constant_pool.get_class_name(*class_index) {
                        if oname != this_name {
                            if let Some(&pidx) = name_to_idx.get(oname.as_ref()) {
                                parent_of.insert(i, pidx);
                                found_parent = true;
                            }
                        }
                    }
                }
            }
        }
        // 3. Java 11+ JEP 181 `NestHost`
        if !found_parent {
            for attr in &cf.attributes {
                if let Attribute::NestHost(host_idx) = attr {
                    if let Ok(oname) = cf.constant_pool.get_class_name(*host_idx) {
                        if oname != this_name {
                            if let Some(&pidx) = name_to_idx.get(oname.as_ref()) {
                                parent_of.insert(i, pidx);
                                found_parent = true;
                            }
                        }
                    }
                }
            }
        }
        // 4. `$`-prefix fallback for anonymous/nested classes lacking EnclosingMethod/NestHost
        if !found_parent {
            if let Some((prefix, _)) = this_name.rsplit_once('$') {
                if let Some(&pidx) = name_to_idx.get(prefix) {
                    if pidx != i {
                        parent_of.insert(i, pidx);
                    }
                }
            }
        }
    }

    // Map each class to its top-level root ancestor present in `classes`.
    let mut bundles: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..classes.len() {
        let mut root = i;
        let mut guard = 0;
        while let Some(&p) = parent_of.get(&root) {
            if p == root || guard > 32 {
                break;
            }
            root = p;
            guard += 1;
        }
        if root == i {
            bundles.entry(i).or_default();
        } else {
            bundles.entry(root).or_default().push(i);
        }
    }

    bundles
        .into_iter()
        .map(|(root, inners)| {
            (
                &classes[root],
                inners.into_iter().map(|idx| &classes[idx]).collect(),
            )
        })
        .collect()
}
