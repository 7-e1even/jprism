//! Dalvik register-VM to JVM stack-VM compiler with dataflow type inference,
//! category-partitioned local slots, Dalvik system annotation lowering, and fail-closed recovery.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::classwriter::{
    build_code_attr, BuiltField, BuiltMethod, BytecodeBuf, ClassWriter, ConstPoolBuilder,
    ExceptionEntry, RawAttr,
};
use crate::dalvik::{
    decode_fill_array_data, decode_insns, decode_packed_switch, decode_sparse_switch, BinOp,
    CmpKind, DalvikOp, DecodedInsn, FieldWidth, FpCmpOp, InvokeKind, LitBinOp, UnOp,
};
use crate::error::{DexError, Result};
use crate::format::{
    desc_to_internal, AnnotationItem, ClassDef, CodeItem, DexFile, EncodedAnnotation,
    EncodedField, EncodedMethod, EncodedValue, ProtoId,
};

/// JVM slot category for category-partitioned local variable allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum JvmCat {
    Int,
    Float,
    Long,
    Double,
    Ref,
}

impl JvmCat {
    fn is_wide(self) -> bool {
        matches!(self, JvmCat::Long | JvmCat::Double)
    }

    fn bit(self) -> u8 {
        match self {
            JvmCat::Int => 1 << 0,
            JvmCat::Float => 1 << 1,
            JvmCat::Long => 1 << 2,
            JvmCat::Double => 1 << 3,
            JvmCat::Ref => 1 << 4,
        }
    }

    fn from_desc(desc: &str) -> Self {
        match desc.as_bytes().first().copied() {
            Some(b'F') => JvmCat::Float,
            Some(b'J') => JvmCat::Long,
            Some(b'D') => JvmCat::Double,
            Some(b'L') | Some(b'[') => JvmCat::Ref,
            _ => JvmCat::Int,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayElem {
    Unknown,
    Boolean,
    Byte,
    Char,
    Short,
    Int,
    Float,
    Long,
    Double,
    Object,
}

impl ArrayElem {
    fn from_array_desc(desc: &str) -> Self {
        match desc.strip_prefix('[').and_then(|s| s.as_bytes().first().copied()) {
            Some(b'Z') => ArrayElem::Boolean,
            Some(b'B') => ArrayElem::Byte,
            Some(b'C') => ArrayElem::Char,
            Some(b'S') => ArrayElem::Short,
            Some(b'I') => ArrayElem::Int,
            Some(b'F') => ArrayElem::Float,
            Some(b'J') => ArrayElem::Long,
            Some(b'D') => ArrayElem::Double,
            Some(b'L') | Some(b'[') => ArrayElem::Object,
            _ => ArrayElem::Unknown,
        }
    }
}

/// Diagnostic produced during DEX -> JVM conversion.
#[derive(Debug, Clone)]
pub struct DexDiagnostic {
    pub location: String,
    pub message: String,
}

/// Options controlling DEX-to-JVM lowering.
#[derive(Debug, Clone, Default)]
pub struct LowerOptions {
    /// When true, abort on the first method lowering error instead of emitting a stub body.
    pub strict: bool,
}

/// Cross-DEX class hierarchy table used during bytecode lowering (e.g. for JVMS §4.10.1.9
/// `invokespecial` receiver assignability checks across multi-DEX APKs).
#[derive(Debug, Default)]
pub struct DexHierarchy {
    classes: HashMap<String, (Option<String>, Vec<String>)>,
}

impl DexHierarchy {
    pub fn from_dex(dex: &DexFile) -> Self {
        let mut h = Self::default();
        h.add_dex(dex);
        h
    }

    pub fn add_dex(&mut self, dex: &DexFile) {
        for cdef in &dex.class_defs {
            let Some(class_desc) = dex.get_type(cdef.class_idx) else {
                continue;
            };
            let internal = desc_to_internal(class_desc);
            if internal.is_empty() || internal.starts_with('[') {
                continue;
            }
            let super_internal = cdef
                .super_idx
                .and_then(|idx| dex.get_type(idx))
                .map(|s| desc_to_internal(s).to_string());
            let ifaces: Vec<String> = cdef
                .interfaces
                .iter()
                .filter_map(|&idx| dex.get_type(idx).map(|s| desc_to_internal(s).to_string()))
                .collect();
            self.classes
                .entry(internal.to_string())
                .or_insert((super_internal, ifaces));
        }
    }

    /// True if `sub` is provably assignable to `target` (class or interface) per the DEX hierarchy.
    pub fn is_assignable_to(&self, sub: &str, target: &str, target_is_interface: bool) -> bool {
        if target == "java/lang/Object" {
            return true;
        }
        if sub.is_empty() || sub == "java/lang/Object" || sub.starts_with('[') {
            return false;
        }
        if sub == target {
            return true;
        }
        let mut seen = HashSet::new();
        let mut cur = Some(sub);
        for _ in 0..64 {
            let Some(c) = cur else { break };
            if !seen.insert(c) {
                break;
            }
            if c == target {
                return true;
            }
            cur = self.classes.get(c).and_then(|(s, _)| s.as_deref());
        }
        if !target_is_interface {
            return false;
        }
        let mut visited = HashSet::new();
        let mut stack = vec![sub];
        while let Some(c) = stack.pop() {
            if visited.len() >= 256 || !visited.insert(c) {
                continue;
            }
            if let Some((sup, ifaces)) = self.classes.get(c) {
                if let Some(s) = sup.as_deref() {
                    if s == target {
                        return true;
                    }
                    stack.push(s);
                }
                for iface in ifaces {
                    if iface == target {
                        return true;
                    }
                    stack.push(iface.as_str());
                }
            }
        }
        false
    }
}

/// Convert every `ClassDef` in a parsed `DexFile` into `(jvm_entry_path, class_bytes)` pairs.
pub fn lower_dex_file(
    dex: &DexFile,
    opts: &LowerOptions,
) -> Result<(Vec<(String, Vec<u8>)>, Vec<DexDiagnostic>)> {
    let hierarchy = DexHierarchy::from_dex(dex);
    lower_dex_file_with_hierarchy(dex, &hierarchy, opts)
}

/// Convert every `ClassDef` in a parsed `DexFile` using a shared multi-DEX hierarchy table.
pub fn lower_dex_file_with_hierarchy(
    dex: &DexFile,
    hierarchy: &DexHierarchy,
    opts: &LowerOptions,
) -> Result<(Vec<(String, Vec<u8>)>, Vec<DexDiagnostic>)> {
    let mut classes = Vec::with_capacity(dex.class_defs.len());
    let mut diagnostics = Vec::new();
    for cdef in &dex.class_defs {
        let Some(class_desc) = dex.get_type(cdef.class_idx) else {
            continue;
        };
        let internal = desc_to_internal(class_desc);
        if internal.is_empty() || internal.starts_with('[') {
            continue;
        }
        match lower_class(dex, cdef, hierarchy, opts, &mut diagnostics) {
            Ok(bytes) => {
                classes.push((format!("{internal}.class"), bytes));
            }
            Err(e) => {
                if opts.strict {
                    return Err(e);
                }
                diagnostics.push(DexDiagnostic {
                    location: internal.to_string(),
                    message: e.to_string(),
                });
            }
        }
    }
    Ok((classes, diagnostics))
}

fn lower_class(
    dex: &DexFile,
    cdef: &ClassDef,
    hierarchy: &DexHierarchy,
    opts: &LowerOptions,
    diagnostics: &mut Vec<DexDiagnostic>,
) -> Result<Vec<u8>> {
    let this_desc = dex
        .get_type(cdef.class_idx)
        .ok_or_else(|| DexError::IndexOutOfRange("class_idx".into()))?;
    let this_internal = desc_to_internal(this_desc);
    let super_internal = cdef
        .super_idx
        .and_then(|idx| dex.get_type(idx))
        .map(desc_to_internal);

    let mut class_flags = (cdef.access_flags as u16) & 0x7631;
    if (class_flags & 0x0200) == 0 {
        // Non-interface classes should set ACC_SUPER (0x0020)
        class_flags |= 0x0020;
    }

    let mut cw = ClassWriter::new(class_flags, this_internal, super_internal);
    for &iface_idx in &cdef.interfaces {
        if let Some(id) = dex.get_type(iface_idx) {
            cw.add_interface(desc_to_internal(id));
        }
    }

    if let Some(ref sf) = cdef.source_file {
        let idx = cw.cp.utf8(sf);
        cw.add_attr("SourceFile", idx.to_be_bytes().to_vec());
    }

    // Class-level annotations (extract Dalvik system annotations + emit runtime/build annotations)
    emit_class_annotations(dex, cdef, this_internal, &mut cw);

    // Map field_idx -> annotations
    let field_ann_map: HashMap<u32, &[AnnotationItem]> = cdef
        .annotations
        .field_annotations
        .iter()
        .map(|(idx, list)| (*idx, list.as_slice()))
        .collect();

    // Static fields (+ static_values -> ConstantValue!)
    for (i, ef) in cdef.static_fields.iter().enumerate() {
        let init_val = cdef.static_values.get(i);
        emit_field(dex, ef, init_val, field_ann_map.get(&ef.field_idx).copied(), &mut cw)?;
    }
    // Instance fields
    for ef in &cdef.instance_fields {
        emit_field(dex, ef, None, field_ann_map.get(&ef.field_idx).copied(), &mut cw)?;
    }

    // Map method_idx -> annotations / param annotations
    let method_ann_map: HashMap<u32, &[AnnotationItem]> = cdef
        .annotations
        .method_annotations
        .iter()
        .map(|(idx, list)| (*idx, list.as_slice()))
        .collect();
    let param_ann_map: HashMap<u32, &[Vec<AnnotationItem>]> = cdef
        .annotations
        .param_annotations
        .iter()
        .map(|(idx, list)| (*idx, list.as_slice()))
        .collect();

    let this_is_interface = (class_flags & 0x0200) != 0;
    for em in cdef.direct_methods.iter().chain(cdef.virtual_methods.iter()) {
        emit_method(
            dex,
            this_internal,
            this_is_interface,
            hierarchy,
            em,
            method_ann_map.get(&em.method_idx).copied(),
            param_ann_map.get(&em.method_idx).copied(),
            opts,
            diagnostics,
            &mut cw,
        )?;
    }

    Ok(cw.finish())
}

fn emit_field(
    dex: &DexFile,
    ef: &EncodedField,
    static_init: Option<&EncodedValue>,
    anns: Option<&[AnnotationItem]>,
    cw: &mut ClassWriter,
) -> Result<()> {
    let f = dex
        .get_field(ef.field_idx)
        .ok_or_else(|| DexError::IndexOutOfRange(format!("field {}", ef.field_idx)))?;
    let flags = (ef.access_flags as u16) & 0x50DF;
    let name_idx = cw.cp.utf8(&f.name);
    let desc_idx = cw.cp.utf8(&f.type_desc);
    let mut attrs = Vec::new();

    if let Some(ev) = static_init {
        if let Some(cp_idx) = encode_constant_value(dex, &f.type_desc, ev, &mut cw.cp) {
            attrs.push(cw.build_attr("ConstantValue", cp_idx.to_be_bytes().to_vec()));
        }
    }

    if let Some(ann_list) = anns {
        if let Some(sig) = extract_dalvik_signature(dex, ann_list) {
            let s_idx = cw.cp.utf8(&sig);
            attrs.push(cw.build_attr("Signature", s_idx.to_be_bytes().to_vec()));
        }
        append_runtime_annotations(dex, ann_list, &mut attrs, cw);
    }

    cw.fields.push(BuiltField {
        access_flags: flags,
        name_idx,
        desc_idx,
        attrs,
    });
    Ok(())
}

fn encode_constant_value(
    dex: &DexFile,
    field_desc: &str,
    ev: &EncodedValue,
    cp: &mut ConstPoolBuilder,
) -> Option<u16> {
    match ev {
        EncodedValue::Boolean(b) => Some(cp.integer(if *b { 1 } else { 0 })),
        EncodedValue::Byte(v) => Some(cp.integer(*v as i32)),
        EncodedValue::Short(v) => Some(cp.integer(*v as i32)),
        EncodedValue::Char(v) => Some(cp.integer(*v as i32)),
        EncodedValue::Int(v) => Some(cp.integer(*v)),
        EncodedValue::Long(v) => Some(cp.long(*v)),
        EncodedValue::Float(v) => Some(cp.float(*v)),
        EncodedValue::Double(v) => Some(cp.double(*v)),
        EncodedValue::String(idx) if field_desc == "Ljava/lang/String;" => {
            dex.get_str(*idx).map(|s| cp.string(s))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_method(
    dex: &DexFile,
    this_internal: &str,
    this_is_interface: bool,
    hierarchy: &DexHierarchy,
    em: &EncodedMethod,
    anns: Option<&[AnnotationItem]>,
    param_anns: Option<&[Vec<AnnotationItem>]>,
    opts: &LowerOptions,
    diagnostics: &mut Vec<DexDiagnostic>,
    cw: &mut ClassWriter,
) -> Result<()> {
    let m = dex
        .get_method(em.method_idx)
        .ok_or_else(|| DexError::IndexOutOfRange(format!("method {}", em.method_idx)))?;
    let proto = dex
        .get_proto(m.proto_idx)
        .ok_or_else(|| DexError::IndexOutOfRange(format!("proto {}", m.proto_idx)))?;
    let mdesc = proto.jvm_descriptor();

    let mut flags = (em.access_flags as u16) & 0x1DFF;
    if (em.access_flags & 0x20000) != 0 {
        // ACC_DECLARED_SYNCHRONIZED -> JVM ACC_SYNCHRONIZED
        flags |= 0x0020;
    }

    let name_idx = cw.cp.utf8(&m.name);
    let desc_idx = cw.cp.utf8(&mdesc);
    let mut attrs = Vec::new();

    if let Some(ann_list) = anns {
        if let Some(sig) = extract_dalvik_signature(dex, ann_list) {
            let s_idx = cw.cp.utf8(&sig);
            attrs.push(cw.build_attr("Signature", s_idx.to_be_bytes().to_vec()));
        }
        let throws = extract_dalvik_throws(dex, ann_list);
        if !throws.is_empty() {
            let mut info = Vec::with_capacity(2 + throws.len() * 2);
            info.extend_from_slice(&(throws.len() as u16).to_be_bytes());
            for t in throws {
                let ci = cw.cp.class(&t);
                info.extend_from_slice(&ci.to_be_bytes());
            }
            attrs.push(cw.build_attr("Exceptions", info));
        }
        append_runtime_annotations(dex, ann_list, &mut attrs, cw);
    }

    if let Some(p_anns) = param_anns {
        append_param_annotations(dex, p_anns, &mut attrs, cw);
    }

    if let Some(ref code) = em.code {
        let is_static = (flags & 0x0008) != 0;
        let loc = format!("{this_internal}.{}{mdesc}", m.name);
        match lower_code_item(
            dex,
            this_internal,
            this_is_interface,
            hierarchy,
            &m.name,
            proto,
            is_static,
            code,
            &mut cw.cp,
        ) {
            Ok(code_info) => {
                attrs.push(cw.build_attr("Code", code_info));
            }
            Err(e) => {
                if opts.strict {
                    return Err(DexError::Lower {
                        location: loc,
                        message: e.to_string(),
                    });
                }
                diagnostics.push(DexDiagnostic {
                    location: loc.clone(),
                    message: e.to_string(),
                });
                let stub = build_stub_code(&loc, &e.to_string(), proto, is_static, &mut cw.cp);
                attrs.push(cw.build_attr("Code", stub));
            }
        }
    }

    cw.methods.push(BuiltMethod {
        access_flags: flags,
        name_idx,
        desc_idx,
        attrs,
    });
    Ok(())
}

/// Fail-closed throwing stub body (`throw new UnsupportedOperationException("...")`).
fn build_stub_code(
    location: &str,
    reason: &str,
    proto: &ProtoId,
    is_static: bool,
    cp: &mut ConstPoolBuilder,
) -> Vec<u8> {
    let mut bc = BytecodeBuf::default();
    let cls_idx = cp.class("java/lang/UnsupportedOperationException");
    let msg_idx = cp.string(&format!("jprism-dex stub for {location}: {reason}"));
    let init_idx = cp.methodref(
        "java/lang/UnsupportedOperationException",
        "<init>",
        "(Ljava/lang/String;)V",
    );
    bc.u8(0xBB); // new
    bc.u16(cls_idx);
    bc.u8(0x59); // dup
    bc.ldc(msg_idx);
    bc.u8(0xB7); // invokespecial
    bc.u16(init_idx);
    bc.u8(0xBF); // athrow

    let mut locals = if is_static { 0u16 } else { 1u16 };
    for p in &proto.params {
        locals += if matches!(p.as_str(), "J" | "D") { 2 } else { 1 };
    }
    build_code_attr(4, locals.max(1), &bc.bytes, &[], &[])
}

// ---------------------------------------------------------------------------
// Dalvik Register Type Inference + Category-Partitioned JVM Bytecode Lowering
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum PendingFixup {
    Jump16 {
        op_pc: usize,
        patch_pos: usize,
        target_dal: u32,
    },
    Jump32 {
        op_pc: usize,
        patch_pos: usize,
        target_dal: u32,
    },
    TableSwitch {
        op_pc: usize,
        default_pos: usize,
        default_dal: u32,
        targets: Vec<(usize, u32)>,
    },
    LookupSwitch {
        op_pc: usize,
        default_pos: usize,
        default_dal: u32,
        targets: Vec<(usize, u32)>,
    },
}

/// Per-register inferred usage across a method, plus per-instruction category decisions.
struct MethodTypeInfo {
    /// Bitmask of `JvmCat::bit()` ever needed by Dalvik register `r`.
    reg_cats: Vec<u8>,
    /// Array element type hint for register `r` (for `aget`/`aput`/`fill-array-data`).
    reg_array_elem: Vec<ArrayElem>,
    /// Per-instruction inferred category for untyped ops (`move`, `if-eq`, `aget`, `aput`, `const`, `return`).
    insn_cat: Vec<JvmCat>,
    /// Per-instruction multi-cat mask for polymorphic constants (`Const32(0)`, `Const32(bits)`, `Const64(bits)`).
    const_masks: Vec<u8>,
}

fn infer_method_types(
    dex: &DexFile,
    proto: &ProtoId,
    is_static: bool,
    code: &CodeItem,
    insns: &[DecodedInsn],
) -> MethodTypeInfo {
    let nregs = (code.registers_size as usize).max(code.ins_size as usize).max(1);
    let ninsns = insns.len();

    // Map incoming parameter registers -> initial category and array element type
    let mut reg_cats = vec![0u8; nregs];
    let mut reg_array_elem = vec![ArrayElem::Unknown; nregs];
    let mut param_base = nregs.saturating_sub(code.ins_size as usize);
    if !is_static && param_base < nregs {
        reg_cats[param_base] |= JvmCat::Ref.bit();
        param_base += 1;
    }
    for p in &proto.params {
        let cat = JvmCat::from_desc(p);
        if param_base < nregs {
            reg_cats[param_base] |= cat.bit();
            if p.starts_with('[') {
                reg_array_elem[param_base] = ArrayElem::from_array_desc(p);
            }
        }
        param_base += if cat.is_wide() { 2 } else { 1 };
    }

    // Track definite producer & consumer categories per register across multiple passes.
    let mut insn_cat = vec![JvmCat::Int; ninsns];
    let mut const_masks = vec![0u8; ninsns];

    // Map Dalvik addr -> insn index for move-result association
    let mut prev_invoke_ret: Vec<Option<String>> = vec![None; ninsns];
    for (i, ins) in insns.iter().enumerate() {
        let ret_desc = match &ins.op {
            DalvikOp::Invoke { method_idx, .. } => dex
                .get_method(*method_idx)
                .and_then(|m| dex.get_proto(m.proto_idx))
                .map(|p| p.return_type.clone()),
            DalvikOp::InvokePolymorphic { proto_idx, .. } => {
                dex.get_proto(*proto_idx).map(|p| p.return_type.clone())
            }
            DalvikOp::InvokeCustom { call_site_idx, .. } => dex
                .call_sites
                .get(*call_site_idx as usize)
                .and_then(|cs| match cs.values.get(2) {
                    Some(EncodedValue::MethodType(pidx)) => {
                        dex.get_proto(*pidx).map(|p| p.return_type.clone())
                    }
                    _ => None,
                }),
            DalvikOp::FilledNewArray { type_idx, .. } => {
                dex.get_type(*type_idx).map(|s| s.to_string())
            }
            _ => None,
        };
        if let Some(rd) = ret_desc {
            if i + 1 < ninsns {
                prev_invoke_ret[i + 1] = Some(rd);
            }
        }
    }

    let mark = |r: u16, cat: JvmCat, cats: &mut [u8]| {
        if (r as usize) < cats.len() {
            cats[r as usize] |= cat.bit();
        }
    };

    // Pass 1: Seed from all strongly-typed producers & consumers
    for (i, ins) in insns.iter().enumerate() {
        match &ins.op {
            DalvikOp::MoveObject { dst, src } => {
                mark(*dst, JvmCat::Ref, &mut reg_cats);
                mark(*src, JvmCat::Ref, &mut reg_cats);
                insn_cat[i] = JvmCat::Ref;
            }
            DalvikOp::MoveResultObject { dst } | DalvikOp::MoveException { dst } => {
                mark(*dst, JvmCat::Ref, &mut reg_cats);
                if let Some(ref rd) = prev_invoke_ret[i] {
                    if rd.starts_with('[') && (*dst as usize) < nregs {
                        reg_array_elem[*dst as usize] = ArrayElem::from_array_desc(rd);
                    }
                }
                insn_cat[i] = JvmCat::Ref;
            }
            DalvikOp::MoveResult { dst } => {
                let c = prev_invoke_ret[i]
                    .as_deref()
                    .map(JvmCat::from_desc)
                    .unwrap_or(JvmCat::Int);
                mark(*dst, c, &mut reg_cats);
                insn_cat[i] = c;
            }
            DalvikOp::MoveResultWide { dst } => {
                let c = prev_invoke_ret[i]
                    .as_deref()
                    .map(JvmCat::from_desc)
                    .unwrap_or(JvmCat::Long);
                mark(*dst, c, &mut reg_cats);
                insn_cat[i] = c;
            }
            DalvikOp::Return { src } => {
                let c = JvmCat::from_desc(&proto.return_type);
                mark(*src, c, &mut reg_cats);
                insn_cat[i] = c;
            }
            DalvikOp::ReturnWide { src } => {
                let c = JvmCat::from_desc(&proto.return_type);
                mark(*src, c, &mut reg_cats);
                insn_cat[i] = c;
            }
            DalvikOp::ReturnObject { src } => {
                mark(*src, JvmCat::Ref, &mut reg_cats);
                insn_cat[i] = JvmCat::Ref;
            }
            DalvikOp::ConstString { dst, .. }
            | DalvikOp::ConstClass { dst, .. }
            | DalvikOp::ConstMethodHandle { dst, .. }
            | DalvikOp::ConstMethodType { dst, .. }
            | DalvikOp::NewInstance { dst, .. } => {
                mark(*dst, JvmCat::Ref, &mut reg_cats);
                insn_cat[i] = JvmCat::Ref;
            }
            DalvikOp::NewArray {
                dst,
                size,
                type_idx,
            } => {
                mark(*dst, JvmCat::Ref, &mut reg_cats);
                mark(*size, JvmCat::Int, &mut reg_cats);
                if let Some(td) = dex.get_type(*type_idx) {
                    if (*dst as usize) < nregs {
                        reg_array_elem[*dst as usize] = ArrayElem::from_array_desc(td);
                    }
                }
                insn_cat[i] = JvmCat::Ref;
            }
            DalvikOp::FilledNewArray { type_idx, args } => {
                let elem_cat = dex
                    .get_type(*type_idx)
                    .and_then(|t| t.strip_prefix('['))
                    .map(JvmCat::from_desc)
                    .unwrap_or(JvmCat::Int);
                for &r in args {
                    mark(r, elem_cat, &mut reg_cats);
                }
                insn_cat[i] = elem_cat;
            }
            DalvikOp::FillArrayData { arr, .. }
            | DalvikOp::MonitorEnter { reg: arr }
            | DalvikOp::MonitorExit { reg: arr }
            | DalvikOp::CheckCast { reg: arr, .. }
            | DalvikOp::Throw { reg: arr } => {
                mark(*arr, JvmCat::Ref, &mut reg_cats);
                if let DalvikOp::CheckCast { type_idx, .. } = &ins.op {
                    if let Some(td) = dex.get_type(*type_idx) {
                        if td.starts_with('[') && (*arr as usize) < nregs {
                            reg_array_elem[*arr as usize] = ArrayElem::from_array_desc(td);
                        }
                    }
                }
            }
            DalvikOp::InstanceOf { dst, obj, .. } | DalvikOp::ArrayLength { dst, arr: obj } => {
                mark(*dst, JvmCat::Int, &mut reg_cats);
                mark(*obj, JvmCat::Ref, &mut reg_cats);
            }
            DalvikOp::PackedSwitch { reg, .. } | DalvikOp::SparseSwitch { reg, .. } => {
                mark(*reg, JvmCat::Int, &mut reg_cats);
            }
            DalvikOp::Cmp { op, dst, lhs, rhs } => {
                mark(*dst, JvmCat::Int, &mut reg_cats);
                let c = match op {
                    FpCmpOp::CmplFloat | FpCmpOp::CmpgFloat => JvmCat::Float,
                    FpCmpOp::CmplDouble | FpCmpOp::CmpgDouble => JvmCat::Double,
                    FpCmpOp::CmpLong => JvmCat::Long,
                };
                mark(*lhs, c, &mut reg_cats);
                mark(*rhs, c, &mut reg_cats);
            }
            DalvikOp::IfCmp { kind, a, b, .. } => {
                if !matches!(kind, CmpKind::Eq | CmpKind::Ne) {
                    mark(*a, JvmCat::Int, &mut reg_cats);
                    mark(*b, JvmCat::Int, &mut reg_cats);
                    insn_cat[i] = JvmCat::Int;
                }
            }
            DalvikOp::IfCmpZ { kind, a, .. } => {
                if !matches!(kind, CmpKind::Eq | CmpKind::Ne) {
                    mark(*a, JvmCat::Int, &mut reg_cats);
                    insn_cat[i] = JvmCat::Int;
                }
            }
            DalvikOp::AGet {
                width,
                dst,
                arr,
                idx,
            } => {
                mark(*arr, JvmCat::Ref, &mut reg_cats);
                mark(*idx, JvmCat::Int, &mut reg_cats);
                match width {
                    FieldWidth::Object => {
                        mark(*dst, JvmCat::Ref, &mut reg_cats);
                        insn_cat[i] = JvmCat::Ref;
                    }
                    FieldWidth::Boolean | FieldWidth::Byte | FieldWidth::Char | FieldWidth::Short => {
                        mark(*dst, JvmCat::Int, &mut reg_cats);
                        insn_cat[i] = JvmCat::Int;
                    }
                    FieldWidth::Int | FieldWidth::Wide => {}
                }
            }
            DalvikOp::APut {
                width,
                src,
                arr,
                idx,
            } => {
                mark(*arr, JvmCat::Ref, &mut reg_cats);
                mark(*idx, JvmCat::Int, &mut reg_cats);
                match width {
                    FieldWidth::Object => {
                        mark(*src, JvmCat::Ref, &mut reg_cats);
                        insn_cat[i] = JvmCat::Ref;
                    }
                    FieldWidth::Boolean | FieldWidth::Byte | FieldWidth::Char | FieldWidth::Short => {
                        mark(*src, JvmCat::Int, &mut reg_cats);
                        insn_cat[i] = JvmCat::Int;
                    }
                    FieldWidth::Int | FieldWidth::Wide => {}
                }
            }
            DalvikOp::IGet {
                dst,
                obj,
                field_idx,
                ..
            } => {
                mark(*obj, JvmCat::Ref, &mut reg_cats);
                if let Some(f) = dex.get_field(*field_idx) {
                    let c = JvmCat::from_desc(&f.type_desc);
                    mark(*dst, c, &mut reg_cats);
                    if f.type_desc.starts_with('[') && (*dst as usize) < nregs {
                        reg_array_elem[*dst as usize] = ArrayElem::from_array_desc(&f.type_desc);
                    }
                    insn_cat[i] = c;
                }
            }
            DalvikOp::IPut {
                src,
                obj,
                field_idx,
                ..
            } => {
                mark(*obj, JvmCat::Ref, &mut reg_cats);
                if let Some(f) = dex.get_field(*field_idx) {
                    let c = JvmCat::from_desc(&f.type_desc);
                    mark(*src, c, &mut reg_cats);
                    insn_cat[i] = c;
                }
            }
            DalvikOp::SGet { dst, field_idx, .. } => {
                if let Some(f) = dex.get_field(*field_idx) {
                    let c = JvmCat::from_desc(&f.type_desc);
                    mark(*dst, c, &mut reg_cats);
                    if f.type_desc.starts_with('[') && (*dst as usize) < nregs {
                        reg_array_elem[*dst as usize] = ArrayElem::from_array_desc(&f.type_desc);
                    }
                    insn_cat[i] = c;
                }
            }
            DalvikOp::SPut { src, field_idx, .. } => {
                if let Some(f) = dex.get_field(*field_idx) {
                    let c = JvmCat::from_desc(&f.type_desc);
                    mark(*src, c, &mut reg_cats);
                    insn_cat[i] = c;
                }
            }
            DalvikOp::Invoke {
                kind,
                method_idx,
                args,
            } => {
                if let Some(m) = dex.get_method(*method_idx) {
                    if let Some(p) = dex.get_proto(m.proto_idx) {
                        let mut cur = 0usize;
                        if *kind != InvokeKind::Static {
                            if let Some(&r) = args.get(cur) {
                                mark(r, JvmCat::Ref, &mut reg_cats);
                            }
                            cur += 1;
                        }
                        for pd in &p.params {
                            let c = JvmCat::from_desc(pd);
                            if let Some(&r) = args.get(cur) {
                                mark(r, c, &mut reg_cats);
                            }
                            cur += if c.is_wide() { 2 } else { 1 };
                        }
                    }
                }
            }
            DalvikOp::InvokePolymorphic { proto_idx, args, .. } => {
                if let Some(p) = dex.get_proto(*proto_idx) {
                    let mut cur = 0usize;
                    if let Some(&r) = args.get(cur) {
                        mark(r, JvmCat::Ref, &mut reg_cats);
                    }
                    cur += 1;
                    for pd in &p.params {
                        let c = JvmCat::from_desc(pd);
                        if let Some(&r) = args.get(cur) {
                            mark(r, c, &mut reg_cats);
                        }
                        cur += if c.is_wide() { 2 } else { 1 };
                    }
                }
            }
            DalvikOp::InvokeCustom {
                call_site_idx,
                args,
            } => {
                if let Some(cs) = dex.call_sites.get(*call_site_idx as usize) {
                    if let Some(EncodedValue::MethodType(pidx)) = cs.values.get(2) {
                        if let Some(p) = dex.get_proto(*pidx) {
                            let mut cur = 0usize;
                            for pd in &p.params {
                                let c = JvmCat::from_desc(pd);
                                if let Some(&r) = args.get(cur) {
                                    mark(r, c, &mut reg_cats);
                                }
                                cur += if c.is_wide() { 2 } else { 1 };
                            }
                        }
                    }
                }
            }
            DalvikOp::Unary { op, dst, src } => {
                let (sc, dc) = unary_cats(*op);
                mark(*src, sc, &mut reg_cats);
                mark(*dst, dc, &mut reg_cats);
            }
            DalvikOp::Binary { op, dst, lhs, rhs } => {
                let (lc, rc, dc) = binary_cats(*op);
                mark(*lhs, lc, &mut reg_cats);
                mark(*rhs, rc, &mut reg_cats);
                mark(*dst, dc, &mut reg_cats);
            }
            DalvikOp::BinaryLit { dst, lhs, .. } => {
                mark(*lhs, JvmCat::Int, &mut reg_cats);
                mark(*dst, JvmCat::Int, &mut reg_cats);
            }
            _ => {}
        }
    }

    // Pass 2: Fixed-point propagation across `Move`, `MoveWide`, `MoveObject`, `AGet`, `APut`, `IfCmp`, `IfCmpZ`
    for _ in 0..8 {
        let mut changed = false;
        for (i, ins) in insns.iter().enumerate() {
            match &ins.op {
                DalvikOp::Move { dst, src } => {
                    let s = reg_cats.get(*src as usize).copied().unwrap_or(0)
                        & (JvmCat::Int.bit() | JvmCat::Float.bit());
                    let d = reg_cats.get(*dst as usize).copied().unwrap_or(0)
                        & (JvmCat::Int.bit() | JvmCat::Float.bit());
                    let merged = s | d;
                    if (*dst as usize) < nregs && (reg_cats[*dst as usize] & merged) != merged {
                        reg_cats[*dst as usize] |= merged;
                        changed = true;
                    }
                    if (*src as usize) < nregs && (reg_cats[*src as usize] & merged) != merged {
                        reg_cats[*src as usize] |= merged;
                        changed = true;
                    }
                }
                DalvikOp::MoveWide { dst, src } => {
                    let s = reg_cats.get(*src as usize).copied().unwrap_or(0)
                        & (JvmCat::Long.bit() | JvmCat::Double.bit());
                    let d = reg_cats.get(*dst as usize).copied().unwrap_or(0)
                        & (JvmCat::Long.bit() | JvmCat::Double.bit());
                    let merged = s | d;
                    if (*dst as usize) < nregs && (reg_cats[*dst as usize] & merged) != merged {
                        reg_cats[*dst as usize] |= merged;
                        changed = true;
                    }
                    if (*src as usize) < nregs && (reg_cats[*src as usize] & merged) != merged {
                        reg_cats[*src as usize] |= merged;
                        changed = true;
                    }
                }
                DalvikOp::MoveObject { dst, src } => {
                    let elem = reg_array_elem.get(*src as usize).copied().unwrap_or(ArrayElem::Unknown);
                    if elem != ArrayElem::Unknown
                        && (*dst as usize) < nregs
                        && reg_array_elem[*dst as usize] == ArrayElem::Unknown
                    {
                        reg_array_elem[*dst as usize] = elem;
                        changed = true;
                    }
                }
                DalvikOp::AGet {
                    width: FieldWidth::Int,
                    dst,
                    arr,
                    ..
                } => {
                    let arr_is_float =
                        reg_array_elem.get(*arr as usize).copied() == Some(ArrayElem::Float);
                    let dst_is_float = (reg_cats.get(*dst as usize).copied().unwrap_or(0)
                        & JvmCat::Float.bit())
                        != 0
                        && (reg_cats.get(*dst as usize).copied().unwrap_or(0) & JvmCat::Int.bit())
                            == 0;
                    let c = if arr_is_float || dst_is_float {
                        JvmCat::Float
                    } else {
                        JvmCat::Int
                    };
                    if (*dst as usize) < nregs && (reg_cats[*dst as usize] & c.bit()) == 0 {
                        reg_cats[*dst as usize] |= c.bit();
                        changed = true;
                    }
                    insn_cat[i] = c;
                }
                DalvikOp::AGet {
                    width: FieldWidth::Wide,
                    dst,
                    arr,
                    ..
                } => {
                    let arr_is_double =
                        reg_array_elem.get(*arr as usize).copied() == Some(ArrayElem::Double);
                    let dst_is_double = (reg_cats.get(*dst as usize).copied().unwrap_or(0)
                        & JvmCat::Double.bit())
                        != 0
                        && (reg_cats.get(*dst as usize).copied().unwrap_or(0) & JvmCat::Long.bit())
                            == 0;
                    let c = if arr_is_double || dst_is_double {
                        JvmCat::Double
                    } else {
                        JvmCat::Long
                    };
                    if (*dst as usize) < nregs && (reg_cats[*dst as usize] & c.bit()) == 0 {
                        reg_cats[*dst as usize] |= c.bit();
                        changed = true;
                    }
                    insn_cat[i] = c;
                }
                DalvikOp::APut {
                    width: FieldWidth::Int,
                    src,
                    arr,
                    ..
                } => {
                    let arr_is_float =
                        reg_array_elem.get(*arr as usize).copied() == Some(ArrayElem::Float);
                    let src_is_float = (reg_cats.get(*src as usize).copied().unwrap_or(0)
                        & JvmCat::Float.bit())
                        != 0
                        && (reg_cats.get(*src as usize).copied().unwrap_or(0) & JvmCat::Int.bit())
                            == 0;
                    let c = if arr_is_float || src_is_float {
                        JvmCat::Float
                    } else {
                        JvmCat::Int
                    };
                    if (*src as usize) < nregs && (reg_cats[*src as usize] & c.bit()) == 0 {
                        reg_cats[*src as usize] |= c.bit();
                        changed = true;
                    }
                    insn_cat[i] = c;
                }
                DalvikOp::APut {
                    width: FieldWidth::Wide,
                    src,
                    arr,
                    ..
                } => {
                    let arr_is_double =
                        reg_array_elem.get(*arr as usize).copied() == Some(ArrayElem::Double);
                    let src_is_double = (reg_cats.get(*src as usize).copied().unwrap_or(0)
                        & JvmCat::Double.bit())
                        != 0
                        && (reg_cats.get(*src as usize).copied().unwrap_or(0) & JvmCat::Long.bit())
                            == 0;
                    let c = if arr_is_double || src_is_double {
                        JvmCat::Double
                    } else {
                        JvmCat::Long
                    };
                    if (*src as usize) < nregs && (reg_cats[*src as usize] & c.bit()) == 0 {
                        reg_cats[*src as usize] |= c.bit();
                        changed = true;
                    }
                    insn_cat[i] = c;
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }

    // Pass 3: Resolve polymorphic `Const32`, `Const64`, `IfCmp(Eq/Ne)`, `IfCmpZ(Eq/Ne)` with local flow tracking!
    // Track the most recently written category per register along linear instruction order (plus reg_cats)
    // so `const/4 v0, 0` writes every category `v0` actually consumes (Int/Float/Ref)!
    let mut live_cat: Vec<Option<JvmCat>> = vec![None; nregs];
    let mut pcur = nregs.saturating_sub(code.ins_size as usize);
    if !is_static && pcur < nregs {
        live_cat[pcur] = Some(JvmCat::Ref);
        pcur += 1;
    }
    for p in &proto.params {
        let c = JvmCat::from_desc(p);
        if pcur < nregs {
            live_cat[pcur] = Some(c);
        }
        pcur += if c.is_wide() { 2 } else { 1 };
    }

    // Pre-collect branch targets so we reset linear `live_cat` cleanly at merge points?
    // Actually `reg_cats` already knows all categories each register uses; combining linear def with `reg_cats`
    // cleanly distinguishes `if-eqz` on a Ref vs Int!
    for (i, ins) in insns.iter().enumerate() {
        match &ins.op {
            DalvikOp::Const32 { dst, value } => {
                let d_cats = reg_cats.get(*dst as usize).copied().unwrap_or(0);
                let mut mask = d_cats & (JvmCat::Int.bit() | JvmCat::Float.bit());
                if *value == 0 && (d_cats & JvmCat::Ref.bit()) != 0 {
                    mask |= JvmCat::Ref.bit();
                }
                if mask == 0 {
                    mask = JvmCat::Int.bit();
                    if (*dst as usize) < nregs {
                        reg_cats[*dst as usize] |= mask;
                    }
                }
                const_masks[i] = mask;
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = if mask == JvmCat::Ref.bit() {
                        Some(JvmCat::Ref)
                    } else if mask == JvmCat::Float.bit() {
                        Some(JvmCat::Float)
                    } else {
                        Some(JvmCat::Int)
                    };
                }
            }
            DalvikOp::Const64 { dst, .. } => {
                let d_cats = reg_cats.get(*dst as usize).copied().unwrap_or(0);
                let mut mask = d_cats & (JvmCat::Long.bit() | JvmCat::Double.bit());
                if mask == 0 {
                    mask = JvmCat::Long.bit();
                    if (*dst as usize) < nregs {
                        reg_cats[*dst as usize] |= mask;
                    }
                }
                const_masks[i] = mask;
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = if mask == JvmCat::Double.bit() {
                        Some(JvmCat::Double)
                    } else {
                        Some(JvmCat::Long)
                    };
                }
            }
            DalvikOp::Move { dst, src } => {
                let c = live_cat
                    .get(*src as usize)
                    .copied()
                    .flatten()
                    .filter(|c| matches!(c, JvmCat::Int | JvmCat::Float))
                    .unwrap_or_else(|| {
                        let m = reg_cats.get(*src as usize).copied().unwrap_or(0)
                            | reg_cats.get(*dst as usize).copied().unwrap_or(0);
                        if (m & JvmCat::Float.bit()) != 0 && (m & JvmCat::Int.bit()) == 0 {
                            JvmCat::Float
                        } else {
                            JvmCat::Int
                        }
                    });
                insn_cat[i] = c;
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(c);
                    reg_cats[*dst as usize] |= c.bit();
                }
                if (*src as usize) < nregs {
                    reg_cats[*src as usize] |= c.bit();
                }
            }
            DalvikOp::MoveWide { dst, src } => {
                let c = live_cat
                    .get(*src as usize)
                    .copied()
                    .flatten()
                    .filter(|c| matches!(c, JvmCat::Long | JvmCat::Double))
                    .unwrap_or_else(|| {
                        let m = reg_cats.get(*src as usize).copied().unwrap_or(0)
                            | reg_cats.get(*dst as usize).copied().unwrap_or(0);
                        if (m & JvmCat::Double.bit()) != 0 && (m & JvmCat::Long.bit()) == 0 {
                            JvmCat::Double
                        } else {
                            JvmCat::Long
                        }
                    });
                insn_cat[i] = c;
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(c);
                    reg_cats[*dst as usize] |= c.bit();
                }
                if (*src as usize) < nregs {
                    reg_cats[*src as usize] |= c.bit();
                }
            }
            DalvikOp::MoveObject { dst, .. }
            | DalvikOp::MoveResultObject { dst }
            | DalvikOp::MoveException { dst }
            | DalvikOp::ConstString { dst, .. }
            | DalvikOp::ConstClass { dst, .. }
            | DalvikOp::ConstMethodHandle { dst, .. }
            | DalvikOp::ConstMethodType { dst, .. }
            | DalvikOp::NewInstance { dst, .. }
            | DalvikOp::NewArray { dst, .. } => {
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(JvmCat::Ref);
                }
            }
            DalvikOp::MoveResult { dst }
            | DalvikOp::MoveResultWide { dst }
            | DalvikOp::AGet { dst, .. }
            | DalvikOp::IGet { dst, .. }
            | DalvikOp::SGet { dst, .. } => {
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(insn_cat[i]);
                }
            }
            DalvikOp::InstanceOf { dst, .. }
            | DalvikOp::ArrayLength { dst, .. }
            | DalvikOp::Cmp { dst, .. }
            | DalvikOp::BinaryLit { dst, .. } => {
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(JvmCat::Int);
                }
            }
            DalvikOp::Unary { op, dst, .. } => {
                let (_, dc) = unary_cats(*op);
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(dc);
                }
            }
            DalvikOp::Binary { op, dst, .. } => {
                let (_, _, dc) = binary_cats(*op);
                if (*dst as usize) < nregs {
                    live_cat[*dst as usize] = Some(dc);
                }
            }
            DalvikOp::IfCmp {
                kind: CmpKind::Eq | CmpKind::Ne,
                a,
                b,
                ..
            } => {
                let la = live_cat.get(*a as usize).copied().flatten();
                let lb = live_cat.get(*b as usize).copied().flatten();
                let ca = reg_cats.get(*a as usize).copied().unwrap_or(0);
                let cb = reg_cats.get(*b as usize).copied().unwrap_or(0);
                let is_ref = la == Some(JvmCat::Ref)
                    || lb == Some(JvmCat::Ref)
                    || ((ca & JvmCat::Ref.bit()) != 0 && (ca & JvmCat::Int.bit()) == 0)
                    || ((cb & JvmCat::Ref.bit()) != 0 && (cb & JvmCat::Int.bit()) == 0);
                let c = if is_ref { JvmCat::Ref } else { JvmCat::Int };
                insn_cat[i] = c;
                if (*a as usize) < nregs {
                    reg_cats[*a as usize] |= c.bit();
                }
                if (*b as usize) < nregs {
                    reg_cats[*b as usize] |= c.bit();
                }
            }
            DalvikOp::IfCmpZ {
                kind: CmpKind::Eq | CmpKind::Ne,
                a,
                ..
            } => {
                let la = live_cat.get(*a as usize).copied().flatten();
                let ca = reg_cats.get(*a as usize).copied().unwrap_or(0);
                let is_ref = la == Some(JvmCat::Ref)
                    || ((ca & JvmCat::Ref.bit()) != 0 && (ca & JvmCat::Int.bit()) == 0);
                let c = if is_ref { JvmCat::Ref } else { JvmCat::Int };
                insn_cat[i] = c;
                if (*a as usize) < nregs {
                    reg_cats[*a as usize] |= c.bit();
                }
            }
            _ => {}
        }
    }

    // Re-sync `const_masks` in case Pass 3 added `Ref` or `Int` to a register from `IfCmp`/`IfCmpZ`!
    for (i, ins) in insns.iter().enumerate() {
        if let DalvikOp::Const32 { dst, value } = &ins.op {
            let d_cats = reg_cats.get(*dst as usize).copied().unwrap_or(0);
            let mut mask = d_cats & (JvmCat::Int.bit() | JvmCat::Float.bit());
            if *value == 0 && (d_cats & JvmCat::Ref.bit()) != 0 {
                mask |= JvmCat::Ref.bit();
            }
            if mask == 0 {
                mask = JvmCat::Int.bit();
            }
            const_masks[i] = mask;
        }
    }

    MethodTypeInfo {
        reg_cats,
        reg_array_elem,
        insn_cat,
        const_masks,
    }
}

/// Allocates category-partitioned JVM local variable slots so NO JVM local slot ever mixes
/// `Int`, `Float`, `Long`, `Double`, and `Ref`.
struct SlotAllocator {
    map: HashMap<(u16, JvmCat), u16>,
    next_slot: u16,
    param_slots: Vec<(u16, JvmCat, String)>,
}

impl SlotAllocator {
    fn new(
        this_internal: &str,
        proto: &ProtoId,
        is_static: bool,
        code: &CodeItem,
        type_info: &MethodTypeInfo,
    ) -> Self {
        let mut map = HashMap::new();
        let mut param_slots = Vec::new();
        let nregs = (code.registers_size as usize).max(code.ins_size as usize);
        let mut dal_r = nregs.saturating_sub(code.ins_size as usize) as u16;
        let mut jvm_s = 0u16;

        if !is_static {
            map.insert((dal_r, JvmCat::Ref), jvm_s);
            param_slots.push((jvm_s, JvmCat::Ref, this_internal.to_string()));
            dal_r += 1;
            jvm_s += 1;
        }
        for p in &proto.params {
            let cat = JvmCat::from_desc(p);
            map.insert((dal_r, cat), jvm_s);
            let cls = if p.starts_with('[') {
                p.clone()
            } else if p.starts_with('L') {
                desc_to_internal(p).to_string()
            } else {
                String::new()
            };
            param_slots.push((jvm_s, cat, cls));
            let w = if cat.is_wide() { 2 } else { 1 };
            dal_r += w;
            jvm_s += w;
        }

        // Pre-allocate dedicated slots for every `(reg, cat)` used in the method!
        for (r, &mask) in type_info.reg_cats.iter().enumerate() {
            for cat in [
                JvmCat::Int,
                JvmCat::Float,
                JvmCat::Long,
                JvmCat::Double,
                JvmCat::Ref,
            ] {
                if (mask & cat.bit()) != 0 {
                    map.entry((r as u16, cat)).or_insert_with(|| {
                        let s = jvm_s;
                        jvm_s += if cat.is_wide() { 2 } else { 1 };
                        s
                    });
                }
            }
        }

        Self {
            map,
            next_slot: jvm_s,
            param_slots,
        }
    }

    fn slot(&mut self, reg: u16, cat: JvmCat) -> u16 {
        if let Some(&s) = self.map.get(&(reg, cat)) {
            return s;
        }
        let s = self.next_slot;
        self.next_slot += if cat.is_wide() { 2 } else { 1 };
        self.map.insert((reg, cat), s);
        s
    }

    fn max_locals(&self) -> u16 {
        self.next_slot.max(1)
    }

    /// Build a slot-indexed table of categories for StackMapTable generation.
    fn slot_categories(&self) -> Vec<Option<JvmCat>> {
        let mut cats = vec![None; self.next_slot as usize];
        for (&(_, cat), &slot) in &self.map {
            if (slot as usize) < cats.len() {
                cats[slot as usize] = Some(cat);
            }
        }
        cats
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_code_item(
    dex: &DexFile,
    this_internal: &str,
    this_is_interface: bool,
    hierarchy: &DexHierarchy,
    method_name: &str,
    proto: &ProtoId,
    is_static: bool,
    code: &CodeItem,
    cp: &mut ConstPoolBuilder,
) -> Result<Vec<u8>> {
    let insns = decode_insns(&code.insns)?;
    let type_info = infer_method_types(dex, proto, is_static, code, &insns);
    let mut slots = SlotAllocator::new(this_internal, proto, is_static, code, &type_info);

    // Collect all branch & handler target Dalvik addresses so we never fuse `move-result` across a target!
    let mut target_addrs: HashSet<u32> = HashSet::new();
    let mut handler_addrs: HashSet<u32> = HashSet::new();
    for ins in &insns {
        match &ins.op {
            DalvikOp::Goto { target }
            | DalvikOp::IfCmp { target, .. }
            | DalvikOp::IfCmpZ { target, .. } => {
                if *target >= 0 {
                    target_addrs.insert(*target as u32);
                }
            }
            DalvikOp::PackedSwitch { payload_target, .. } => {
                if let Ok(ps) = decode_packed_switch(&code.insns, *payload_target) {
                    for rel in ps.targets {
                        target_addrs.insert((ins.addr as i32).wrapping_add(rel) as u32);
                    }
                }
                target_addrs.insert(ins.addr + ins.len_units);
            }
            DalvikOp::SparseSwitch { payload_target, .. } => {
                if let Ok(ss) = decode_sparse_switch(&code.insns, *payload_target) {
                    for (_, rel) in ss.pairs {
                        target_addrs.insert((ins.addr as i32).wrapping_add(rel) as u32);
                    }
                }
                target_addrs.insert(ins.addr + ins.len_units);
            }
            _ => {}
        }
    }
    for t in &code.tries {
        for h in &t.handlers {
            target_addrs.insert(h.addr);
            handler_addrs.insert(h.addr);
        }
        if let Some(ca) = t.catch_all_addr {
            target_addrs.insert(ca);
            handler_addrs.insert(ca);
        }
    }

    // Track which Dalvik addresses start with `MoveException`
    let mut move_ex_addrs: HashSet<u32> = HashSet::new();
    for ins in &insns {
        if matches!(ins.op, DalvikOp::MoveException { .. }) {
            move_ex_addrs.insert(ins.addr);
        }
    }

    // Initialize every non-parameter category-partitioned local slot to a safe default value at method
    // entry ONLY if the method has branches/loops/handlers (guarantees definite assignment across all
    // control paths for BOTH Java 5 type-inference verifier AND Java 8 StackMapTable!).
    let mut bc = BytecodeBuf::default();
    let param_slot_set: HashSet<u16> = slots.param_slots.iter().map(|(s, _, _)| *s).collect();
    if !target_addrs.is_empty() {
        let mut init_list: Vec<(u16, JvmCat)> = slots
            .map
            .iter()
            .filter(|(_, &s)| !param_slot_set.contains(&s))
            .map(|(&(_, c), &s)| (s, c))
            .collect();
        init_list.sort_by_key(|(s, _)| *s);
        init_list.dedup_by_key(|(s, _)| *s);
        for (s, cat) in init_list {
            match cat {
                JvmCat::Int => {
                    bc.u8(0x03); // iconst_0
                    bc.istore(s);
                }
                JvmCat::Float => {
                    bc.u8(0x0B); // fconst_0
                    bc.fstore(s);
                }
                JvmCat::Long => {
                    bc.u8(0x09); // lconst_0
                    bc.lstore(s);
                }
                JvmCat::Double => {
                    bc.u8(0x0E); // dconst_0
                    bc.dstore(s);
                }
                JvmCat::Ref => {
                    bc.u8(0x01); // aconst_null
                    bc.astore(s);
                }
            }
        }
    }

    let use_wide_goto = insns.len() > 2500;
    let mut dal_to_jvm: BTreeMap<u32, usize> = BTreeMap::new();
    let mut fixups: Vec<PendingFixup> = Vec::new();
    let mut consumed = vec![false; insns.len()];
    let mut max_stack: u16 = 8;

    let emit_load = |bc: &mut BytecodeBuf, slots: &mut SlotAllocator, reg: u16, cat: JvmCat| {
        let s = slots.slot(reg, cat);
        match cat {
            JvmCat::Int => bc.iload(s),
            JvmCat::Float => bc.fload(s),
            JvmCat::Long => bc.lload(s),
            JvmCat::Double => bc.dload(s),
            JvmCat::Ref => bc.aload(s),
        }
    };
    let emit_store = |bc: &mut BytecodeBuf, slots: &mut SlotAllocator, reg: u16, cat: JvmCat| {
        let s = slots.slot(reg, cat);
        match cat {
            JvmCat::Int => bc.istore(s),
            JvmCat::Float => bc.fstore(s),
            JvmCat::Long => bc.lstore(s),
            JvmCat::Double => bc.dstore(s),
            JvmCat::Ref => bc.astore(s),
        }
    };

    // Track reference types of unmodified parameter registers and intra-block def/cast results
    // so non-`<init>` `invokespecial` emits `CHECKCAST <this_internal>` whenever the JVM verifier
    // cannot prove the receiver is assignable to the current class (JVMS §4.10.1.9).
    let mut written_ref_regs: HashSet<u16> = HashSet::new();
    for ins in &insns {
        match &ins.op {
            DalvikOp::MoveObject { dst, .. }
            | DalvikOp::MoveResultObject { dst }
            | DalvikOp::MoveException { dst }
            | DalvikOp::Const32 { dst, .. }
            | DalvikOp::ConstString { dst, .. }
            | DalvikOp::ConstClass { dst, .. }
            | DalvikOp::ConstMethodHandle { dst, .. }
            | DalvikOp::ConstMethodType { dst, .. }
            | DalvikOp::NewInstance { dst, .. }
            | DalvikOp::NewArray { dst, .. }
            | DalvikOp::AGet { dst, .. }
            | DalvikOp::IGet { dst, .. }
            | DalvikOp::SGet { dst, .. } => {
                written_ref_regs.insert(*dst);
            }
            DalvikOp::CheckCast { reg, .. } => {
                written_ref_regs.insert(*reg);
            }
            _ => {}
        }
    }
    let mut unmodified_param_refs: HashMap<u16, String> = HashMap::new();
    {
        let nregs = (code.registers_size as usize).max(code.ins_size as usize);
        let mut dal_r = nregs.saturating_sub(code.ins_size as usize) as u16;
        if !is_static {
            if !written_ref_regs.contains(&dal_r) {
                unmodified_param_refs.insert(dal_r, this_internal.to_string());
            }
            dal_r += 1;
        }
        for p in &proto.params {
            let cat = JvmCat::from_desc(p);
            if cat == JvmCat::Ref && p.starts_with('L') && !written_ref_regs.contains(&dal_r) {
                unmodified_param_refs.insert(dal_r, desc_to_internal(p).to_string());
            }
            dal_r += if cat.is_wide() { 2 } else { 1 };
        }
    }
    let mut known_ref_types: HashMap<u16, String> = unmodified_param_refs.clone();

    for (i, ins) in insns.iter().enumerate() {
        dal_to_jvm.insert(ins.addr, bc.pc());
        if target_addrs.contains(&ins.addr) {
            known_ref_types = unmodified_param_refs.clone();
        }
        if consumed[i] {
            continue;
        }
        let next_is_fallthrough_target = insns
            .get(i + 1)
            .map_or(true, |n| target_addrs.contains(&n.addr));

        match &ins.op {
            DalvikOp::Nop => {
                bc.u8(0x00);
            }
            DalvikOp::Move { dst, src } => {
                let c = type_info.insn_cat[i];
                emit_load(&mut bc, &mut slots, *src, c);
                emit_store(&mut bc, &mut slots, *dst, c);
            }
            DalvikOp::MoveWide { dst, src } => {
                let c = type_info.insn_cat[i];
                emit_load(&mut bc, &mut slots, *src, c);
                emit_store(&mut bc, &mut slots, *dst, c);
            }
            DalvikOp::MoveObject { dst, src } => {
                emit_load(&mut bc, &mut slots, *src, JvmCat::Ref);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                if let Some(t) = known_ref_types.get(src).cloned() {
                    known_ref_types.insert(*dst, t);
                } else {
                    known_ref_types.remove(dst);
                }
            }
            DalvikOp::MoveResult { .. }
            | DalvikOp::MoveResultWide { .. }
            | DalvikOp::MoveResultObject { .. } => {
                // Standalone unconsumed move-result (unreachable or odd bytecode): ignore cleanly
                bc.u8(0x00);
            }
            DalvikOp::MoveException { dst } => {
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                known_ref_types.remove(dst);
            }
            DalvikOp::ReturnVoid => {
                bc.u8(0xB1);
            }
            DalvikOp::Return { src } => {
                let c = JvmCat::from_desc(&proto.return_type);
                emit_load(&mut bc, &mut slots, *src, c);
                bc.u8(if c == JvmCat::Float { 0xAE } else { 0xAC });
            }
            DalvikOp::ReturnWide { src } => {
                let c = JvmCat::from_desc(&proto.return_type);
                emit_load(&mut bc, &mut slots, *src, c);
                bc.u8(if c == JvmCat::Double { 0xAF } else { 0xAD });
            }
            DalvikOp::ReturnObject { src } => {
                emit_load(&mut bc, &mut slots, *src, JvmCat::Ref);
                bc.u8(0xB0);
            }
            DalvikOp::Const32 { dst, value } => {
                let mask = type_info.const_masks[i];
                if (mask & JvmCat::Int.bit()) != 0 {
                    bc.push_int(cp, *value);
                    emit_store(&mut bc, &mut slots, *dst, JvmCat::Int);
                }
                if (mask & JvmCat::Float.bit()) != 0 {
                    bc.push_float(cp, f32::from_bits(*value as u32));
                    emit_store(&mut bc, &mut slots, *dst, JvmCat::Float);
                }
                if (mask & JvmCat::Ref.bit()) != 0 && *value == 0 {
                    bc.u8(0x01); // aconst_null
                    emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                    known_ref_types.remove(dst);
                }
            }
            DalvikOp::Const64 { dst, value } => {
                let mask = type_info.const_masks[i];
                if (mask & JvmCat::Long.bit()) != 0 {
                    bc.push_long(cp, *value);
                    emit_store(&mut bc, &mut slots, *dst, JvmCat::Long);
                }
                if (mask & JvmCat::Double.bit()) != 0 {
                    bc.push_double(cp, f64::from_bits(*value as u64));
                    emit_store(&mut bc, &mut slots, *dst, JvmCat::Double);
                }
            }
            DalvikOp::ConstString { dst, string_idx } => {
                let s = dex
                    .get_str(*string_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("string {string_idx}")))?;
                let ci = cp.string(s);
                bc.ldc(ci);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                known_ref_types.insert(*dst, "java/lang/String".to_string());
            }
            DalvikOp::ConstClass { dst, type_idx } => {
                let td = dex
                    .get_type(*type_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("type {type_idx}")))?;
                emit_const_class(td, &mut bc, cp);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                known_ref_types.insert(*dst, "java/lang/Class".to_string());
            }
            DalvikOp::ConstMethodHandle { dst, mh_idx } => {
                let ci = resolve_method_handle_cp(dex, *mh_idx as u32, cp)?;
                bc.ldc(ci);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                known_ref_types.remove(dst);
            }
            DalvikOp::ConstMethodType { dst, proto_idx } => {
                let p = dex
                    .get_proto(*proto_idx as u32)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("proto {proto_idx}")))?;
                let ci = cp.method_type(&p.jvm_descriptor());
                bc.ldc(ci);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                known_ref_types.remove(dst);
            }
            DalvikOp::MonitorEnter { reg } => {
                emit_load(&mut bc, &mut slots, *reg, JvmCat::Ref);
                bc.u8(0xC2);
            }
            DalvikOp::MonitorExit { reg } => {
                emit_load(&mut bc, &mut slots, *reg, JvmCat::Ref);
                bc.u8(0xC3);
            }
            DalvikOp::CheckCast { reg, type_idx } => {
                let td = dex
                    .get_type(*type_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("type {type_idx}")))?;
                let target_internal = desc_to_internal(td);
                let cls_idx = cp.class(target_internal);
                emit_load(&mut bc, &mut slots, *reg, JvmCat::Ref);
                bc.u8(0xC0);
                bc.u16(cls_idx);
                emit_store(&mut bc, &mut slots, *reg, JvmCat::Ref);
                if td.starts_with('L') {
                    known_ref_types.insert(*reg, target_internal.to_string());
                } else {
                    known_ref_types.remove(reg);
                }
            }
            DalvikOp::InstanceOf { dst, obj, type_idx } => {
                let td = dex
                    .get_type(*type_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("type {type_idx}")))?;
                let cls_idx = cp.class(desc_to_internal(td));
                emit_load(&mut bc, &mut slots, *obj, JvmCat::Ref);
                bc.u8(0xC1);
                bc.u16(cls_idx);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Int);
            }
            DalvikOp::ArrayLength { dst, arr } => {
                emit_load(&mut bc, &mut slots, *arr, JvmCat::Ref);
                bc.u8(0xBE);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Int);
            }
            DalvikOp::NewInstance { dst, type_idx } => {
                let td = dex
                    .get_type(*type_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("type {type_idx}")))?;
                let target_internal = desc_to_internal(td);
                let cls_idx = cp.class(target_internal);
                bc.u8(0xBB);
                bc.u16(cls_idx);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                if td.starts_with('L') {
                    known_ref_types.insert(*dst, target_internal.to_string());
                } else {
                    known_ref_types.remove(dst);
                }
            }
            DalvikOp::NewArray {
                dst,
                size,
                type_idx,
            } => {
                let td = dex
                    .get_type(*type_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("type {type_idx}")))?;
                emit_load(&mut bc, &mut slots, *size, JvmCat::Int);
                emit_new_array_op(td, &mut bc, cp);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Ref);
                known_ref_types.remove(dst);
            }
            DalvikOp::FilledNewArray { type_idx, args } => {
                let td = dex
                    .get_type(*type_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("type {type_idx}")))?;
                let elem_desc = td.strip_prefix('[').unwrap_or("I");
                let elem_cat = JvmCat::from_desc(elem_desc);
                bc.push_int(cp, args.len() as i32);
                emit_new_array_op(td, &mut bc, cp);
                let store_op = array_store_opcode(elem_desc);
                for (k, &r) in args.iter().enumerate() {
                    bc.u8(0x59); // dup
                    bc.push_int(cp, k as i32);
                    emit_load(&mut bc, &mut slots, r, elem_cat);
                    bc.u8(store_op);
                }
                if let Some(dst) = consume_move_result(
                    &insns,
                    i,
                    next_is_fallthrough_target,
                    Some(td),
                    &mut consumed,
                    &mut bc,
                    &mut slots,
                ) {
                    known_ref_types.remove(&dst);
                }
            }
            DalvikOp::FillArrayData {
                arr,
                payload_target,
            } => {
                let payload = decode_fill_array_data(&code.insns, *payload_target)?;
                let elem_hint = type_info
                    .reg_array_elem
                    .get(*arr as usize)
                    .copied()
                    .unwrap_or(ArrayElem::Unknown);
                let arr_slot = slots.slot(*arr, JvmCat::Ref);
                for k in 0..payload.elem_count as usize {
                    bc.aload(arr_slot);
                    bc.push_int(cp, k as i32);
                    match payload.elem_width {
                        1 => {
                            let v = payload.raw_bytes[k] as i8 as i32;
                            bc.push_int(cp, v);
                            bc.u8(0x54); // bastore
                        }
                        2 => {
                            let raw = u16::from_le_bytes([
                                payload.raw_bytes[k * 2],
                                payload.raw_bytes[k * 2 + 1],
                            ]);
                            if elem_hint == ArrayElem::Char {
                                bc.push_int(cp, raw as i32);
                                bc.u8(0x55); // castore
                            } else {
                                bc.push_int(cp, raw as i16 as i32);
                                bc.u8(0x56); // sastore
                            }
                        }
                        4 => {
                            let raw = u32::from_le_bytes([
                                payload.raw_bytes[k * 4],
                                payload.raw_bytes[k * 4 + 1],
                                payload.raw_bytes[k * 4 + 2],
                                payload.raw_bytes[k * 4 + 3],
                            ]);
                            if elem_hint == ArrayElem::Float {
                                bc.push_float(cp, f32::from_bits(raw));
                                bc.u8(0x51); // fastore
                            } else {
                                bc.push_int(cp, raw as i32);
                                bc.u8(0x4F); // iastore
                            }
                        }
                        8 => {
                            let raw = u64::from_le_bytes([
                                payload.raw_bytes[k * 8],
                                payload.raw_bytes[k * 8 + 1],
                                payload.raw_bytes[k * 8 + 2],
                                payload.raw_bytes[k * 8 + 3],
                                payload.raw_bytes[k * 8 + 4],
                                payload.raw_bytes[k * 8 + 5],
                                payload.raw_bytes[k * 8 + 6],
                                payload.raw_bytes[k * 8 + 7],
                            ]);
                            if elem_hint == ArrayElem::Double {
                                bc.push_double(cp, f64::from_bits(raw));
                                bc.u8(0x52); // dastore
                            } else {
                                bc.push_long(cp, raw as i64);
                                bc.u8(0x50); // lastore
                            }
                        }
                        _ => {
                            return Err(DexError::Decode {
                                offset: ins.addr,
                                message: format!(
                                    "unsupported fill-array-data elem_width {}",
                                    payload.elem_width
                                ),
                            });
                        }
                    }
                }
            }
            DalvikOp::Throw { reg } => {
                emit_load(&mut bc, &mut slots, *reg, JvmCat::Ref);
                bc.u8(0xBF);
            }
            DalvikOp::Goto { target } => {
                let op_pc = bc.pc();
                if use_wide_goto {
                    bc.u8(0xC8); // goto_w
                    let patch_pos = bc.pc();
                    bc.i32(0);
                    fixups.push(PendingFixup::Jump32 {
                        op_pc,
                        patch_pos,
                        target_dal: *target as u32,
                    });
                } else {
                    bc.u8(0xA7); // goto
                    let patch_pos = bc.pc();
                    bc.i16(0);
                    fixups.push(PendingFixup::Jump16 {
                        op_pc,
                        patch_pos,
                        target_dal: *target as u32,
                    });
                }
            }
            DalvikOp::PackedSwitch {
                reg,
                payload_target,
            } => {
                let ps = decode_packed_switch(&code.insns, *payload_target)?;
                let default_dal = ins.addr + ins.len_units;
                if ps.targets.is_empty() {
                    // Empty switch: fall through
                } else {
                    emit_load(&mut bc, &mut slots, *reg, JvmCat::Int);
                    let op_pc = bc.pc();
                    bc.u8(0xAA); // tableswitch
                    while bc.pc() % 4 != 0 {
                        bc.u8(0);
                    }
                    let default_pos = bc.pc();
                    bc.i32(0);
                    let low = ps.first_key;
                    let high = low.wrapping_add((ps.targets.len() as i32) - 1);
                    bc.i32(low);
                    bc.i32(high);
                    let mut targets = Vec::with_capacity(ps.targets.len());
                    for rel in ps.targets {
                        let tpos = bc.pc();
                        bc.i32(0);
                        targets.push((tpos, (ins.addr as i32).wrapping_add(rel) as u32));
                    }
                    fixups.push(PendingFixup::TableSwitch {
                        op_pc,
                        default_pos,
                        default_dal,
                        targets,
                    });
                }
            }
            DalvikOp::SparseSwitch {
                reg,
                payload_target,
            } => {
                let mut ss = decode_sparse_switch(&code.insns, *payload_target)?;
                ss.pairs.sort_by_key(|&(k, _)| k);
                ss.pairs.dedup_by_key(|(k, _)| *k);
                let default_dal = ins.addr + ins.len_units;
                emit_load(&mut bc, &mut slots, *reg, JvmCat::Int);
                let op_pc = bc.pc();
                bc.u8(0xAB); // lookupswitch
                while bc.pc() % 4 != 0 {
                    bc.u8(0);
                }
                let default_pos = bc.pc();
                bc.i32(0);
                bc.i32(ss.pairs.len() as i32);
                let mut targets = Vec::with_capacity(ss.pairs.len());
                for (key, rel) in ss.pairs {
                    bc.i32(key);
                    let tpos = bc.pc();
                    bc.i32(0);
                    targets.push((tpos, (ins.addr as i32).wrapping_add(rel) as u32));
                }
                fixups.push(PendingFixup::LookupSwitch {
                    op_pc,
                    default_pos,
                    default_dal,
                    targets,
                });
            }
            DalvikOp::Cmp { op, dst, lhs, rhs } => {
                let (cat, jop) = match op {
                    FpCmpOp::CmplFloat => (JvmCat::Float, 0x95),
                    FpCmpOp::CmpgFloat => (JvmCat::Float, 0x96),
                    FpCmpOp::CmplDouble => (JvmCat::Double, 0x97),
                    FpCmpOp::CmpgDouble => (JvmCat::Double, 0x98),
                    FpCmpOp::CmpLong => (JvmCat::Long, 0x94),
                };
                emit_load(&mut bc, &mut slots, *lhs, cat);
                emit_load(&mut bc, &mut slots, *rhs, cat);
                bc.u8(jop);
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Int);
            }
            DalvikOp::IfCmp { kind, a, b, target } => {
                let is_ref = matches!(kind, CmpKind::Eq | CmpKind::Ne)
                    && type_info.insn_cat[i] == JvmCat::Ref;
                let c = if is_ref { JvmCat::Ref } else { JvmCat::Int };
                emit_load(&mut bc, &mut slots, *a, c);
                emit_load(&mut bc, &mut slots, *b, c);
                let op_pc = bc.pc();
                let jop = if is_ref {
                    if *kind == CmpKind::Eq { 0xA5 } else { 0xA6 }
                } else {
                    match kind {
                        CmpKind::Eq => 0x9F,
                        CmpKind::Ne => 0xA0,
                        CmpKind::Lt => 0xA1,
                        CmpKind::Ge => 0xA2,
                        CmpKind::Gt => 0xA3,
                        CmpKind::Le => 0xA4,
                    }
                };
                bc.u8(jop);
                let patch_pos = bc.pc();
                bc.i16(0);
                fixups.push(PendingFixup::Jump16 {
                    op_pc,
                    patch_pos,
                    target_dal: *target as u32,
                });
            }
            DalvikOp::IfCmpZ { kind, a, target } => {
                let is_ref = matches!(kind, CmpKind::Eq | CmpKind::Ne)
                    && type_info.insn_cat[i] == JvmCat::Ref;
                let c = if is_ref { JvmCat::Ref } else { JvmCat::Int };
                emit_load(&mut bc, &mut slots, *a, c);
                let op_pc = bc.pc();
                let jop = if is_ref {
                    if *kind == CmpKind::Eq { 0xC6 } else { 0xC7 }
                } else {
                    match kind {
                        CmpKind::Eq => 0x99,
                        CmpKind::Ne => 0x9A,
                        CmpKind::Lt => 0x9B,
                        CmpKind::Ge => 0x9C,
                        CmpKind::Gt => 0x9D,
                        CmpKind::Le => 0x9E,
                    }
                };
                bc.u8(jop);
                let patch_pos = bc.pc();
                bc.i16(0);
                fixups.push(PendingFixup::Jump16 {
                    op_pc,
                    patch_pos,
                    target_dal: *target as u32,
                });
            }
            DalvikOp::AGet {
                width,
                dst,
                arr,
                idx,
            } => {
                emit_load(&mut bc, &mut slots, *arr, JvmCat::Ref);
                emit_load(&mut bc, &mut slots, *idx, JvmCat::Int);
                let (jop, dcat) = match width {
                    FieldWidth::Int => {
                        if type_info.insn_cat[i] == JvmCat::Float {
                            (0x30, JvmCat::Float) // faload
                        } else {
                            (0x2E, JvmCat::Int) // iaload
                        }
                    }
                    FieldWidth::Wide => {
                        if type_info.insn_cat[i] == JvmCat::Double {
                            (0x31, JvmCat::Double) // daload
                        } else {
                            (0x2F, JvmCat::Long) // laload
                        }
                    }
                    FieldWidth::Object => (0x32, JvmCat::Ref),
                    FieldWidth::Boolean | FieldWidth::Byte => (0x33, JvmCat::Int),
                    FieldWidth::Char => (0x34, JvmCat::Int),
                    FieldWidth::Short => (0x35, JvmCat::Int),
                };
                bc.u8(jop);
                emit_store(&mut bc, &mut slots, *dst, dcat);
                if dcat == JvmCat::Ref {
                    known_ref_types.remove(dst);
                }
            }
            DalvikOp::APut {
                width,
                src,
                arr,
                idx,
            } => {
                emit_load(&mut bc, &mut slots, *arr, JvmCat::Ref);
                emit_load(&mut bc, &mut slots, *idx, JvmCat::Int);
                let (jop, scat) = match width {
                    FieldWidth::Int => {
                        if type_info.insn_cat[i] == JvmCat::Float {
                            (0x51, JvmCat::Float) // fastore
                        } else {
                            (0x4F, JvmCat::Int) // iastore
                        }
                    }
                    FieldWidth::Wide => {
                        if type_info.insn_cat[i] == JvmCat::Double {
                            (0x52, JvmCat::Double) // dastore
                        } else {
                            (0x50, JvmCat::Long) // lastore
                        }
                    }
                    FieldWidth::Object => (0x53, JvmCat::Ref),
                    FieldWidth::Boolean | FieldWidth::Byte => (0x54, JvmCat::Int),
                    FieldWidth::Char => (0x55, JvmCat::Int),
                    FieldWidth::Short => (0x56, JvmCat::Int),
                };
                emit_load(&mut bc, &mut slots, *src, scat);
                bc.u8(jop);
            }
            DalvikOp::IGet {
                dst,
                obj,
                field_idx,
                ..
            } => {
                let f = dex
                    .get_field(*field_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("field {field_idx}")))?;
                let fref = cp.fieldref(desc_to_internal(&f.class_desc), &f.name, &f.type_desc);
                emit_load(&mut bc, &mut slots, *obj, JvmCat::Ref);
                bc.u8(0xB4); // getfield
                bc.u16(fref);
                let fcat = JvmCat::from_desc(&f.type_desc);
                emit_store(&mut bc, &mut slots, *dst, fcat);
                if fcat == JvmCat::Ref {
                    if f.type_desc.starts_with('L') {
                        known_ref_types.insert(*dst, desc_to_internal(&f.type_desc).to_string());
                    } else {
                        known_ref_types.remove(dst);
                    }
                }
            }
            DalvikOp::IPut {
                src,
                obj,
                field_idx,
                ..
            } => {
                let f = dex
                    .get_field(*field_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("field {field_idx}")))?;
                let fref = cp.fieldref(desc_to_internal(&f.class_desc), &f.name, &f.type_desc);
                emit_load(&mut bc, &mut slots, *obj, JvmCat::Ref);
                emit_load(&mut bc, &mut slots, *src, JvmCat::from_desc(&f.type_desc));
                bc.u8(0xB5); // putfield
                bc.u16(fref);
            }
            DalvikOp::SGet { dst, field_idx, .. } => {
                let f = dex
                    .get_field(*field_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("field {field_idx}")))?;
                let fref = cp.fieldref(desc_to_internal(&f.class_desc), &f.name, &f.type_desc);
                bc.u8(0xB2); // getstatic
                bc.u16(fref);
                let fcat = JvmCat::from_desc(&f.type_desc);
                emit_store(&mut bc, &mut slots, *dst, fcat);
                if fcat == JvmCat::Ref {
                    if f.type_desc.starts_with('L') {
                        known_ref_types.insert(*dst, desc_to_internal(&f.type_desc).to_string());
                    } else {
                        known_ref_types.remove(dst);
                    }
                }
            }
            DalvikOp::SPut { src, field_idx, .. } => {
                let f = dex
                    .get_field(*field_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("field {field_idx}")))?;
                let fref = cp.fieldref(desc_to_internal(&f.class_desc), &f.name, &f.type_desc);
                emit_load(&mut bc, &mut slots, *src, JvmCat::from_desc(&f.type_desc));
                bc.u8(0xB3); // putstatic
                bc.u16(fref);
            }
            DalvikOp::Invoke {
                kind,
                method_idx,
                args,
            } => {
                let m = dex
                    .get_method(*method_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("method {method_idx}")))?;
                let p = dex
                    .get_proto(m.proto_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("proto {}", m.proto_idx)))?;
                let desc = p.jvm_descriptor();
                let owner = desc_to_internal(&m.class_desc);

                let mut cur = 0usize;
                let mut stack_words = 0u16;
                if *kind != InvokeKind::Static {
                    let r = *args.get(cur).ok_or_else(|| {
                        DexError::Decode {
                            offset: ins.addr,
                            message: "missing receiver register".into(),
                        }
                    })?;
                    emit_load(&mut bc, &mut slots, r, JvmCat::Ref);
                    // JVMS §4.10.1.9.invokespecial: non-`<init>` invokespecial (`invoke-super`
                    // and private `invoke-direct`) requires the receiver on the operand stack to
                    // be assignable to the current class, not merely the callee's superclass.
                    if matches!(kind, InvokeKind::Super | InvokeKind::Direct) && m.name != "<init>"
                    {
                        let assignable = known_ref_types.get(&r).map_or(false, |recv| {
                            hierarchy.is_assignable_to(recv, this_internal, this_is_interface)
                        });
                        if !assignable {
                            let cls_idx = cp.class(this_internal);
                            bc.u8(0xC0); // checkcast
                            bc.u16(cls_idx);
                        }
                    }
                    cur += 1;
                    stack_words += 1;
                }
                for pd in &p.params {
                    let c = JvmCat::from_desc(pd);
                    let r = *args.get(cur).ok_or_else(|| DexError::Decode {
                        offset: ins.addr,
                        message: "missing argument register".into(),
                    })?;
                    emit_load(&mut bc, &mut slots, r, c);
                    let w = if c.is_wide() { 2 } else { 1 };
                    cur += w as usize;
                    stack_words += w;
                }
                max_stack = max_stack.max(stack_words + 4);

                match kind {
                    InvokeKind::Virtual => {
                        let mr = cp.methodref(owner, &m.name, &desc);
                        bc.u8(0xB6);
                        bc.u16(mr);
                    }
                    InvokeKind::Super | InvokeKind::Direct => {
                        let mr = cp.methodref(owner, &m.name, &desc);
                        bc.u8(0xB7);
                        bc.u16(mr);
                    }
                    InvokeKind::Static => {
                        let mr = cp.methodref(owner, &m.name, &desc);
                        bc.u8(0xB8);
                        bc.u16(mr);
                    }
                    InvokeKind::Interface => {
                        let imr = cp.interface_methodref(owner, &m.name, &desc);
                        bc.u8(0xB9);
                        bc.u16(imr);
                        bc.u8(stack_words as u8);
                        bc.u8(0);
                    }
                }

                if p.return_type != "V" {
                    if let Some(dst) = consume_move_result(
                        &insns,
                        i,
                        next_is_fallthrough_target,
                        Some(&p.return_type),
                        &mut consumed,
                        &mut bc,
                        &mut slots,
                    ) {
                        if JvmCat::from_desc(&p.return_type) == JvmCat::Ref {
                            if p.return_type.starts_with('L') {
                                known_ref_types
                                    .insert(dst, desc_to_internal(&p.return_type).to_string());
                            } else {
                                known_ref_types.remove(&dst);
                            }
                        }
                    }
                }
            }
            DalvikOp::InvokePolymorphic {
                method_idx,
                proto_idx,
                args,
            } => {
                let m = dex
                    .get_method(*method_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("method {method_idx}")))?;
                let p = dex
                    .get_proto(*proto_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange(format!("proto {proto_idx}")))?;
                let desc = p.jvm_descriptor();
                let owner = desc_to_internal(&m.class_desc);
                let mut cur = 0usize;
                let mut stack_words = 0u16;
                if let Some(&r) = args.get(cur) {
                    emit_load(&mut bc, &mut slots, r, JvmCat::Ref);
                    cur += 1;
                    stack_words += 1;
                }
                for pd in &p.params {
                    let c = JvmCat::from_desc(pd);
                    if let Some(&r) = args.get(cur) {
                        emit_load(&mut bc, &mut slots, r, c);
                    }
                    let w = if c.is_wide() { 2 } else { 1 };
                    cur += w as usize;
                    stack_words += w;
                }
                max_stack = max_stack.max(stack_words + 4);
                let mr = cp.methodref(owner, &m.name, &desc);
                bc.u8(0xB6); // invokevirtual
                bc.u16(mr);
                if p.return_type != "V" {
                    if let Some(dst) = consume_move_result(
                        &insns,
                        i,
                        next_is_fallthrough_target,
                        Some(&p.return_type),
                        &mut consumed,
                        &mut bc,
                        &mut slots,
                    ) {
                        if JvmCat::from_desc(&p.return_type) == JvmCat::Ref {
                            if p.return_type.starts_with('L') {
                                known_ref_types
                                    .insert(dst, desc_to_internal(&p.return_type).to_string());
                            } else {
                                known_ref_types.remove(&dst);
                            }
                        }
                    }
                }
            }
            DalvikOp::InvokeCustom {
                call_site_idx,
                args,
            } => {
                let cs = dex.call_sites.get(*call_site_idx as usize).ok_or_else(|| {
                    DexError::IndexOutOfRange(format!("call_site {call_site_idx}"))
                })?;
                let bsm_mh = match cs.values.first() {
                    Some(EncodedValue::MethodHandle(mh)) => resolve_method_handle_cp(dex, *mh, cp)?,
                    _ => return Err(DexError::Format("call_site missing bootstrap handle".into())),
                };
                let dyn_name = match cs.values.get(1) {
                    Some(EncodedValue::String(sidx)) => dex
                        .get_str(*sidx)
                        .ok_or_else(|| DexError::IndexOutOfRange("call_site name".into()))?
                        .to_string(),
                    _ => return Err(DexError::Format("call_site missing method name".into())),
                };
                let proto_idx = match cs.values.get(2) {
                    Some(EncodedValue::MethodType(pidx)) => *pidx,
                    _ => return Err(DexError::Format("call_site missing method type".into())),
                };
                let p = dex
                    .get_proto(proto_idx)
                    .ok_or_else(|| DexError::IndexOutOfRange("call_site proto".into()))?;
                let mut bsm_args = Vec::new();
                for ev in cs.values.iter().skip(3) {
                    if let Some(a_cp) = resolve_bsm_arg_cp(dex, ev, cp)? {
                        bsm_args.push(a_cp);
                    }
                }
                let bsm_idx = cp.add_bootstrap_method(bsm_mh, bsm_args);
                let indy_cp = cp.invoke_dynamic(bsm_idx, &dyn_name, &p.jvm_descriptor());

                let mut cur = 0usize;
                let mut stack_words = 0u16;
                for pd in &p.params {
                    let c = JvmCat::from_desc(pd);
                    if let Some(&r) = args.get(cur) {
                        emit_load(&mut bc, &mut slots, r, c);
                    }
                    let w = if c.is_wide() { 2 } else { 1 };
                    cur += w as usize;
                    stack_words += w;
                }
                max_stack = max_stack.max(stack_words + 4);
                bc.u8(0xBA); // invokedynamic
                bc.u16(indy_cp);
                bc.u8(0);
                bc.u8(0);

                if p.return_type != "V" {
                    if let Some(dst) = consume_move_result(
                        &insns,
                        i,
                        next_is_fallthrough_target,
                        Some(&p.return_type),
                        &mut consumed,
                        &mut bc,
                        &mut slots,
                    ) {
                        if JvmCat::from_desc(&p.return_type) == JvmCat::Ref {
                            if p.return_type.starts_with('L') {
                                known_ref_types
                                    .insert(dst, desc_to_internal(&p.return_type).to_string());
                            } else {
                                known_ref_types.remove(&dst);
                            }
                        }
                    }
                }
            }
            DalvikOp::Unary { op, dst, src } => {
                let (sc, dc) = unary_cats(*op);
                emit_load(&mut bc, &mut slots, *src, sc);
                match op {
                    UnOp::NegInt => bc.u8(0x74),
                    UnOp::NotInt => {
                        bc.u8(0x02); // iconst_m1
                        bc.u8(0x82); // ixor
                    }
                    UnOp::NegLong => bc.u8(0x75),
                    UnOp::NotLong => {
                        bc.push_long(cp, -1);
                        bc.u8(0x83); // lxor
                    }
                    UnOp::NegFloat => bc.u8(0x76),
                    UnOp::NegDouble => bc.u8(0x77),
                    UnOp::IntToLong => bc.u8(0x85),
                    UnOp::IntToFloat => bc.u8(0x86),
                    UnOp::IntToDouble => bc.u8(0x87),
                    UnOp::LongToInt => bc.u8(0x88),
                    UnOp::LongToFloat => bc.u8(0x89),
                    UnOp::LongToDouble => bc.u8(0x8A),
                    UnOp::FloatToInt => bc.u8(0x8B),
                    UnOp::FloatToLong => bc.u8(0x8C),
                    UnOp::FloatToDouble => bc.u8(0x8D),
                    UnOp::DoubleToInt => bc.u8(0x8E),
                    UnOp::DoubleToLong => bc.u8(0x8F),
                    UnOp::DoubleToFloat => bc.u8(0x90),
                    UnOp::IntToByte => bc.u8(0x91),
                    UnOp::IntToChar => bc.u8(0x92),
                    UnOp::IntToShort => bc.u8(0x93),
                }
                emit_store(&mut bc, &mut slots, *dst, dc);
            }
            DalvikOp::Binary { op, dst, lhs, rhs } => {
                let (lc, rc, dc) = binary_cats(*op);
                emit_load(&mut bc, &mut slots, *lhs, lc);
                emit_load(&mut bc, &mut slots, *rhs, rc);
                bc.u8(binary_jvm_opcode(*op));
                emit_store(&mut bc, &mut slots, *dst, dc);
            }
            DalvikOp::BinaryLit { op, dst, lhs, lit } => {
                if *op == LitBinOp::Rsub {
                    bc.push_int(cp, *lit as i32);
                    emit_load(&mut bc, &mut slots, *lhs, JvmCat::Int);
                    bc.u8(0x64); // isub
                } else {
                    emit_load(&mut bc, &mut slots, *lhs, JvmCat::Int);
                    bc.push_int(cp, *lit as i32);
                    bc.u8(match op {
                        LitBinOp::Add => 0x60,
                        LitBinOp::Rsub => 0x64,
                        LitBinOp::Mul => 0x68,
                        LitBinOp::Div => 0x6C,
                        LitBinOp::Rem => 0x70,
                        LitBinOp::And => 0x7E,
                        LitBinOp::Or => 0x80,
                        LitBinOp::Xor => 0x82,
                        LitBinOp::Shl => 0x78,
                        LitBinOp::Shr => 0x7A,
                        LitBinOp::Ushr => 0x7C,
                    });
                }
                emit_store(&mut bc, &mut slots, *dst, JvmCat::Int);
            }
        }
    }

    let end_jvm_pc = bc.pc();
    let end_dal_addr = code.insns.len() as u32;
    dal_to_jvm.entry(end_dal_addr).or_insert(end_jvm_pc);

    // Emit `pop; goto target` trampolines for any exception handler that does NOT begin with `move-exception`
    // so operand stack height is guaranteed 0 at every non-MoveException basic block entry!
    let mut handler_trampolines: HashMap<u32, usize> = HashMap::new();
    for &h_addr in &handler_addrs {
        if !move_ex_addrs.contains(&h_addr) {
            if let Some(&target_pc) = resolve_dal_pc(&dal_to_jvm, h_addr) {
                let tramp_pc = bc.pc();
                bc.u8(0x57); // pop thrown exception
                let op_pc = bc.pc();
                bc.u8(0xC8); // goto_w
                let delta = (target_pc as i64) - (op_pc as i64);
                bc.i32(delta as i32);
                handler_trampolines.insert(h_addr, tramp_pc);
            }
        }
    }

    // Patch all branch & switch offsets!
    for fix in fixups {
        match fix {
            PendingFixup::Jump16 {
                op_pc,
                patch_pos,
                target_dal,
            } => {
                let target_pc = *resolve_dal_pc(&dal_to_jvm, target_dal).ok_or_else(|| {
                    DexError::Decode {
                        offset: target_dal,
                        message: "unresolved jump target".into(),
                    }
                })?;
                let delta = (target_pc as i64) - (op_pc as i64);
                let d16 = i16::try_from(delta).map_err(|_| DexError::Lower {
                    location: method_name.to_string(),
                    message: format!("16-bit branch delta overflow ({delta})"),
                })?;
                bc.patch_i16(patch_pos, d16);
            }
            PendingFixup::Jump32 {
                op_pc,
                patch_pos,
                target_dal,
            } => {
                let target_pc = *resolve_dal_pc(&dal_to_jvm, target_dal).ok_or_else(|| {
                    DexError::Decode {
                        offset: target_dal,
                        message: "unresolved wide jump target".into(),
                    }
                })?;
                let delta = (target_pc as i64) - (op_pc as i64);
                bc.patch_i32(patch_pos, delta as i32);
            }
            PendingFixup::TableSwitch {
                op_pc,
                default_pos,
                default_dal,
                targets,
            }
            | PendingFixup::LookupSwitch {
                op_pc,
                default_pos,
                default_dal,
                targets,
            } => {
                let def_pc = *resolve_dal_pc(&dal_to_jvm, default_dal).unwrap_or(&end_jvm_pc);
                bc.patch_i32(default_pos, ((def_pc as i64) - (op_pc as i64)) as i32);
                for (tpos, tdal) in targets {
                    let tpc = *resolve_dal_pc(&dal_to_jvm, tdal).unwrap_or(&def_pc);
                    bc.patch_i32(tpos, ((tpc as i64) - (op_pc as i64)) as i32);
                }
            }
        }
    }

    if bc.bytes.len() > 65535 {
        return Err(DexError::Lower {
            location: method_name.to_string(),
            message: format!("JVM bytecode length {} exceeds 65535-byte limit", bc.bytes.len()),
        });
    }

    // Build JVM exception table
    let mut exceptions = Vec::new();
    let mut handler_catch_map: BTreeMap<usize, Option<String>> = BTreeMap::new();
    for t in &code.tries {
        let Some(&start_pc) = resolve_dal_pc(&dal_to_jvm, t.start_addr) else {
            continue;
        };
        let end_dal = t.start_addr.saturating_add(t.insn_count as u32);
        let end_pc = *resolve_dal_pc(&dal_to_jvm, end_dal).unwrap_or(&end_jvm_pc);
        if start_pc >= end_pc || end_pc > 65535 {
            continue;
        }
        for h in &t.handlers {
            let h_pc = handler_trampolines
                .get(&h.addr)
                .copied()
                .or_else(|| resolve_dal_pc(&dal_to_jvm, h.addr).copied());
            let Some(hpc) = h_pc else { continue };
            let ct = dex.get_type(h.type_idx).map(desc_to_internal).unwrap_or("java/lang/Throwable");
            let ct_idx = cp.class(ct);
            exceptions.push(ExceptionEntry {
                start_pc: start_pc as u16,
                end_pc: end_pc as u16,
                handler_pc: hpc as u16,
                catch_type: ct_idx,
            });
            handler_catch_map.entry(hpc).or_insert_with(|| Some(ct.to_string()));
        }
        if let Some(ca_addr) = t.catch_all_addr {
            let h_pc = handler_trampolines
                .get(&ca_addr)
                .copied()
                .or_else(|| resolve_dal_pc(&dal_to_jvm, ca_addr).copied());
            if let Some(hpc) = h_pc {
                exceptions.push(ExceptionEntry {
                    start_pc: start_pc as u16,
                    end_pc: end_pc as u16,
                    handler_pc: hpc as u16,
                    catch_type: 0,
                });
                handler_catch_map.insert(hpc, None);
            }
        }
    }

    // Optional sub-attributes: LineNumberTable + StackMapTable (required when class uses Java 8 features!)
    let mut sub_attrs: Vec<RawAttr> = Vec::new();
    if let Some(ref dbg) = code.debug_info {
        let mut lnt_entries = Vec::new();
        for &(dal_addr, line) in &dbg.line_numbers {
            if let Some(&jpc) = resolve_dal_pc(&dal_to_jvm, dal_addr) {
                if jpc <= 65535 && line <= 65535 {
                    lnt_entries.push((jpc as u16, line as u16));
                }
            }
        }
        if !lnt_entries.is_empty() {
            let mut lnt = Vec::with_capacity(2 + lnt_entries.len() * 4);
            lnt.extend_from_slice(&(lnt_entries.len() as u16).to_be_bytes());
            for (pc, line) in lnt_entries {
                lnt.extend_from_slice(&pc.to_be_bytes());
                lnt.extend_from_slice(&line.to_be_bytes());
            }
            let name_idx = cp.utf8("LineNumberTable");
            sub_attrs.push(RawAttr {
                name_idx,
                info: lnt,
            });
        }
    }

    // Emit StackMapTable whenever the class needs Java 8 (v52) and this method has branch/handler targets!
    if cp.needs_java8 && (!target_addrs.is_empty() || !exceptions.is_empty()) {
        let smt = build_stack_map_table(
            &target_addrs,
            &dal_to_jvm,
            &handler_trampolines,
            &handler_catch_map,
            &slots,
            bc.bytes.len(),
            cp,
        );
        if let Some(smt_info) = smt {
            let name_idx = cp.utf8("StackMapTable");
            sub_attrs.push(RawAttr {
                name_idx,
                info: smt_info,
            });
        }
    }

    Ok(build_code_attr(
        max_stack,
        slots.max_locals(),
        &bc.bytes,
        &exceptions,
        &sub_attrs,
    ))
}

fn build_stack_map_table(
    target_addrs: &HashSet<u32>,
    dal_to_jvm: &BTreeMap<u32, usize>,
    handler_trampolines: &HashMap<u32, usize>,
    handler_catch_map: &BTreeMap<usize, Option<String>>,
    slots: &SlotAllocator,
    code_len: usize,
    cp: &mut ConstPoolBuilder,
) -> Option<Vec<u8>> {
    let mut pcs: BTreeSet<usize> = BTreeSet::new();
    for &t in target_addrs {
        if let Some(&jpc) = resolve_dal_pc(dal_to_jvm, t) {
            if jpc > 0 && jpc < code_len {
                pcs.insert(jpc);
            }
        }
    }
    for &tramp in handler_trampolines.values() {
        if tramp > 0 && tramp < code_len {
            pcs.insert(tramp);
        }
    }
    if pcs.is_empty() {
        return None;
    }

    let slot_cats = slots.slot_categories();
    let param_ref_types: HashMap<u16, String> = slots
        .param_slots
        .iter()
        .filter(|(_, c, cls)| *c == JvmCat::Ref && !cls.is_empty())
        .map(|(s, _, cls)| (*s, cls.clone()))
        .collect();
    let obj_cp = cp.class("java/lang/Object");
    let thr_cp = cp.class("java/lang/Throwable");

    // Pre-encode locals verification types once (constant across method thanks to category-partitioned slots!)
    let mut local_entries: Vec<(u8, Option<u16>)> = Vec::new();
    let mut s = 0usize;
    while s < slot_cats.len() {
        match slot_cats[s] {
            Some(JvmCat::Int) => {
                local_entries.push((1, None));
                s += 1;
            }
            Some(JvmCat::Float) => {
                local_entries.push((2, None));
                s += 1;
            }
            Some(JvmCat::Double) => {
                local_entries.push((3, None));
                s += 2;
            }
            Some(JvmCat::Long) => {
                local_entries.push((4, None));
                s += 2;
            }
            Some(JvmCat::Ref) => {
                let cls_cp = param_ref_types
                    .get(&(s as u16))
                    .map(|c| cp.class(c))
                    .unwrap_or(obj_cp);
                local_entries.push((7, Some(cls_cp)));
                s += 1;
            }
            None => {
                local_entries.push((0, None));
                s += 1;
            }
        }
    }

    let mut out = Vec::new();
    out.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
    let mut prev_pc: Option<usize> = None;

    for pc in pcs {
        let delta = match prev_pc {
            None => pc as u16,
            Some(p) => (pc - p - 1) as u16,
        };
        prev_pc = Some(pc);

        // full_frame (tag 255)
        out.push(255);
        out.extend_from_slice(&delta.to_be_bytes());
        out.extend_from_slice(&(local_entries.len() as u16).to_be_bytes());
        for &(tag, cp_opt) in &local_entries {
            out.push(tag);
            if let Some(ci) = cp_opt {
                out.extend_from_slice(&ci.to_be_bytes());
            }
        }
        if let Some(catch_opt) = handler_catch_map.get(&pc) {
            out.extend_from_slice(&1u16.to_be_bytes());
            out.push(7);
            let ci = catch_opt
                .as_deref()
                .map(|c| cp.class(c))
                .unwrap_or(thr_cp);
            out.extend_from_slice(&ci.to_be_bytes());
        } else {
            out.extend_from_slice(&0u16.to_be_bytes());
        }
    }

    Some(out)
}

fn resolve_dal_pc(dal_to_jvm: &BTreeMap<u32, usize>, addr: u32) -> Option<&usize> {
    dal_to_jvm
        .get(&addr)
        .or_else(|| dal_to_jvm.range(addr..).next().map(|(_, v)| v))
}

fn consume_move_result(
    insns: &[DecodedInsn],
    cur_idx: usize,
    next_is_target: bool,
    ret_desc: Option<&str>,
    consumed: &mut [bool],
    bc: &mut BytecodeBuf,
    slots: &mut SlotAllocator,
) -> Option<u16> {
    let ret_cat = ret_desc.map(JvmCat::from_desc).unwrap_or(JvmCat::Ref);
    if !next_is_target {
        if let Some(next) = insns.get(cur_idx + 1) {
            match next.op {
                DalvikOp::MoveResult { dst }
                | DalvikOp::MoveResultWide { dst }
                | DalvikOp::MoveResultObject { dst } => {
                    consumed[cur_idx + 1] = true;
                    let s = slots.slot(dst, ret_cat);
                    match ret_cat {
                        JvmCat::Int => bc.istore(s),
                        JvmCat::Float => bc.fstore(s),
                        JvmCat::Long => bc.lstore(s),
                        JvmCat::Double => bc.dstore(s),
                        JvmCat::Ref => bc.astore(s),
                    }
                    return Some(dst);
                }
                _ => {}
            }
        }
    }
    // Unused return value: discard cleanly
    bc.u8(if ret_cat.is_wide() { 0x58 } else { 0x57 }); // pop2 / pop
    None
}

fn emit_const_class(td: &str, bc: &mut BytecodeBuf, cp: &mut ConstPoolBuilder) {
    let prim_wrapper = match td {
        "Z" => Some("java/lang/Boolean"),
        "B" => Some("java/lang/Byte"),
        "C" => Some("java/lang/Character"),
        "S" => Some("java/lang/Short"),
        "I" => Some("java/lang/Integer"),
        "J" => Some("java/lang/Long"),
        "F" => Some("java/lang/Float"),
        "D" => Some("java/lang/Double"),
        "V" => Some("java/lang/Void"),
        _ => None,
    };
    if let Some(w) = prim_wrapper {
        let fref = cp.fieldref(w, "TYPE", "Ljava/lang/Class;");
        bc.u8(0xB2); // getstatic
        bc.u16(fref);
    } else {
        let cls = cp.class(desc_to_internal(td));
        bc.ldc(cls);
    }
}

fn emit_new_array_op(array_desc: &str, bc: &mut BytecodeBuf, cp: &mut ConstPoolBuilder) {
    let elem = array_desc.strip_prefix('[').unwrap_or(array_desc);
    let prim_code = match elem {
        "Z" => Some(4u8),
        "C" => Some(5),
        "F" => Some(6),
        "D" => Some(7),
        "B" => Some(8),
        "S" => Some(9),
        "I" => Some(10),
        "J" => Some(11),
        _ => None,
    };
    if let Some(atype) = prim_code {
        bc.u8(0xBC); // newarray
        bc.u8(atype);
    } else {
        let cls = cp.class(desc_to_internal(elem));
        bc.u8(0xBD); // anewarray
        bc.u16(cls);
    }
}

fn array_store_opcode(elem_desc: &str) -> u8 {
    match elem_desc.as_bytes().first().copied() {
        Some(b'Z') | Some(b'B') => 0x54, // bastore
        Some(b'C') => 0x55,              // castore
        Some(b'S') => 0x56,              // sastore
        Some(b'I') => 0x4F,              // iastore
        Some(b'J') => 0x50,              // lastore
        Some(b'F') => 0x51,              // fastore
        Some(b'D') => 0x52,              // dastore
        _ => 0x53,                       // aastore
    }
}

fn resolve_method_handle_cp(
    dex: &DexFile,
    mh_idx: u32,
    cp: &mut ConstPoolBuilder,
) -> Result<u16> {
    let mh = dex
        .method_handles
        .get(mh_idx as usize)
        .ok_or_else(|| DexError::IndexOutOfRange(format!("method_handle {mh_idx}")))?;
    let (jvm_kind, ref_cp) = match mh.handle_type {
        0..=3 => {
            let f = dex
                .get_field(mh.field_or_method_id as u32)
                .ok_or_else(|| DexError::IndexOutOfRange("method_handle field".into()))?;
            let fref = cp.fieldref(desc_to_internal(&f.class_desc), &f.name, &f.type_desc);
            let kind = match mh.handle_type {
                0 => 2, // REF_putStatic
                1 => 1, // REF_getStatic
                2 => 4, // REF_putField
                _ => 3, // REF_getField
            };
            (kind, fref)
        }
        4..=8 => {
            let m = dex
                .get_method(mh.field_or_method_id as u32)
                .ok_or_else(|| DexError::IndexOutOfRange("method_handle method".into()))?;
            let p = dex
                .get_proto(m.proto_idx)
                .ok_or_else(|| DexError::IndexOutOfRange("method_handle proto".into()))?;
            let owner = desc_to_internal(&m.class_desc);
            let desc = p.jvm_descriptor();
            let (kind, mref) = match mh.handle_type {
                4 => (6, cp.methodref(owner, &m.name, &desc)), // REF_invokeStatic
                5 => (5, cp.methodref(owner, &m.name, &desc)), // REF_invokeVirtual
                6 => (8, cp.methodref(owner, &m.name, &desc)), // REF_newInvokeSpecial
                7 => (7, cp.methodref(owner, &m.name, &desc)), // REF_invokeSpecial
                _ => (9, cp.interface_methodref(owner, &m.name, &desc)), // REF_invokeInterface
            };
            (kind, mref)
        }
        other => {
            return Err(DexError::Format(format!(
                "unsupported DEX method handle type {other}"
            )));
        }
    };
    Ok(cp.method_handle(jvm_kind, ref_cp))
}

fn resolve_bsm_arg_cp(
    dex: &DexFile,
    ev: &EncodedValue,
    cp: &mut ConstPoolBuilder,
) -> Result<Option<u16>> {
    let idx = match ev {
        EncodedValue::Int(v) => cp.integer(*v),
        EncodedValue::Long(v) => cp.long(*v),
        EncodedValue::Float(v) => cp.float(*v),
        EncodedValue::Double(v) => cp.double(*v),
        EncodedValue::String(sidx) => {
            let s = dex.get_str(*sidx).unwrap_or("");
            cp.string(s)
        }
        EncodedValue::Type(tidx) => {
            let t = dex.get_type(*tidx).unwrap_or("Ljava/lang/Object;");
            cp.class(desc_to_internal(t))
        }
        EncodedValue::MethodType(pidx) => {
            let p = dex
                .get_proto(*pidx)
                .ok_or_else(|| DexError::IndexOutOfRange("bsm method_type".into()))?;
            cp.method_type(&p.jvm_descriptor())
        }
        EncodedValue::MethodHandle(mh_idx) => resolve_method_handle_cp(dex, *mh_idx, cp)?,
        _ => return Ok(None),
    };
    Ok(Some(idx))
}

fn unary_cats(op: UnOp) -> (JvmCat, JvmCat) {
    match op {
        UnOp::NegInt | UnOp::NotInt | UnOp::IntToByte | UnOp::IntToChar | UnOp::IntToShort => {
            (JvmCat::Int, JvmCat::Int)
        }
        UnOp::NegLong | UnOp::NotLong => (JvmCat::Long, JvmCat::Long),
        UnOp::NegFloat => (JvmCat::Float, JvmCat::Float),
        UnOp::NegDouble => (JvmCat::Double, JvmCat::Double),
        UnOp::IntToLong => (JvmCat::Int, JvmCat::Long),
        UnOp::IntToFloat => (JvmCat::Int, JvmCat::Float),
        UnOp::IntToDouble => (JvmCat::Int, JvmCat::Double),
        UnOp::LongToInt => (JvmCat::Long, JvmCat::Int),
        UnOp::LongToFloat => (JvmCat::Long, JvmCat::Float),
        UnOp::LongToDouble => (JvmCat::Long, JvmCat::Double),
        UnOp::FloatToInt => (JvmCat::Float, JvmCat::Int),
        UnOp::FloatToLong => (JvmCat::Float, JvmCat::Long),
        UnOp::FloatToDouble => (JvmCat::Float, JvmCat::Double),
        UnOp::DoubleToInt => (JvmCat::Double, JvmCat::Int),
        UnOp::DoubleToLong => (JvmCat::Double, JvmCat::Long),
        UnOp::DoubleToFloat => (JvmCat::Double, JvmCat::Float),
    }
}

fn binary_cats(op: BinOp) -> (JvmCat, JvmCat, JvmCat) {
    match op {
        BinOp::AddInt
        | BinOp::SubInt
        | BinOp::MulInt
        | BinOp::DivInt
        | BinOp::RemInt
        | BinOp::AndInt
        | BinOp::OrInt
        | BinOp::XorInt
        | BinOp::ShlInt
        | BinOp::ShrInt
        | BinOp::UshrInt => (JvmCat::Int, JvmCat::Int, JvmCat::Int),
        BinOp::ShlLong | BinOp::ShrLong | BinOp::UshrLong => {
            (JvmCat::Long, JvmCat::Int, JvmCat::Long)
        }
        BinOp::AddLong
        | BinOp::SubLong
        | BinOp::MulLong
        | BinOp::DivLong
        | BinOp::RemLong
        | BinOp::AndLong
        | BinOp::OrLong
        | BinOp::XorLong => (JvmCat::Long, JvmCat::Long, JvmCat::Long),
        BinOp::AddFloat | BinOp::SubFloat | BinOp::MulFloat | BinOp::DivFloat | BinOp::RemFloat => {
            (JvmCat::Float, JvmCat::Float, JvmCat::Float)
        }
        BinOp::AddDouble
        | BinOp::SubDouble
        | BinOp::MulDouble
        | BinOp::DivDouble
        | BinOp::RemDouble => (JvmCat::Double, JvmCat::Double, JvmCat::Double),
    }
}

fn binary_jvm_opcode(op: BinOp) -> u8 {
    match op {
        BinOp::AddInt => 0x60,
        BinOp::SubInt => 0x64,
        BinOp::MulInt => 0x68,
        BinOp::DivInt => 0x6C,
        BinOp::RemInt => 0x70,
        BinOp::AndInt => 0x7E,
        BinOp::OrInt => 0x80,
        BinOp::XorInt => 0x82,
        BinOp::ShlInt => 0x78,
        BinOp::ShrInt => 0x7A,
        BinOp::UshrInt => 0x7C,
        BinOp::AddLong => 0x61,
        BinOp::SubLong => 0x65,
        BinOp::MulLong => 0x69,
        BinOp::DivLong => 0x6D,
        BinOp::RemLong => 0x71,
        BinOp::AndLong => 0x7F,
        BinOp::OrLong => 0x81,
        BinOp::XorLong => 0x83,
        BinOp::ShlLong => 0x79,
        BinOp::ShrLong => 0x7B,
        BinOp::UshrLong => 0x7D,
        BinOp::AddFloat => 0x62,
        BinOp::SubFloat => 0x66,
        BinOp::MulFloat => 0x6A,
        BinOp::DivFloat => 0x6E,
        BinOp::RemFloat => 0x72,
        BinOp::AddDouble => 0x63,
        BinOp::SubDouble => 0x67,
        BinOp::MulDouble => 0x6B,
        BinOp::DivDouble => 0x6F,
        BinOp::RemDouble => 0x73,
    }
}

// ---------------------------------------------------------------------------
// Dalvik System & Runtime Annotations -> JVM Attributes
// ---------------------------------------------------------------------------

fn emit_class_annotations(
    dex: &DexFile,
    cdef: &ClassDef,
    this_internal: &str,
    cw: &mut ClassWriter,
) {
    let anns = &cdef.annotations.class_annotations;
    if anns.is_empty() {
        return;
    }

    if let Some(sig) = extract_dalvik_signature(dex, anns) {
        let s_idx = cw.cp.utf8(&sig);
        cw.add_attr("Signature", s_idx.to_be_bytes().to_vec());
    }

    // Extract EnclosingClass / InnerClass -> InnerClasses attribute
    let mut inner_name: Option<String> = None;
    let mut inner_flags: Option<u16> = None;
    let mut enclosing_class: Option<String> = None;

    for a in anns {
        let Some(ty) = dex.get_type(a.annotation.type_idx) else {
            continue;
        };
        match ty {
            "Ldalvik/annotation/InnerClass;" => {
                for &(nidx, ref val) in &a.annotation.elements {
                    match dex.get_str(nidx) {
                        Some("name") => {
                            if let EncodedValue::String(si) = val {
                                inner_name = dex.get_str(*si).map(|s| s.to_string());
                            }
                        }
                        Some("accessFlags") => {
                            if let EncodedValue::Int(fl) = val {
                                inner_flags = Some((*fl as u16) & 0x761F);
                            }
                        }
                        _ => {}
                    }
                }
            }
            "Ldalvik/annotation/EnclosingClass;" => {
                for &(nidx, ref val) in &a.annotation.elements {
                    if dex.get_str(nidx) == Some("value") {
                        if let EncodedValue::Type(ti) = val {
                            enclosing_class = dex.get_type(*ti).map(|s| desc_to_internal(s).to_string());
                        }
                    }
                }
            }
            "Ldalvik/annotation/EnclosingMethod;" => {
                for &(nidx, ref val) in &a.annotation.elements {
                    if dex.get_str(nidx) == Some("value") {
                        if let EncodedValue::Method(mi) = val {
                            if let Some(m) = dex.get_method(*mi) {
                                if let Some(p) = dex.get_proto(m.proto_idx) {
                                    let c_idx = cw.cp.class(desc_to_internal(&m.class_desc));
                                    let nt_idx = cw.cp.name_and_type(&m.name, &p.jvm_descriptor());
                                    let mut info = Vec::with_capacity(4);
                                    info.extend_from_slice(&c_idx.to_be_bytes());
                                    info.extend_from_slice(&nt_idx.to_be_bytes());
                                    cw.add_attr("EnclosingMethod", info);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(flags) = inner_flags {
        let inner_cp = cw.cp.class(this_internal);
        let outer_cp = enclosing_class
            .as_deref()
            .map(|o| cw.cp.class(o))
            .unwrap_or(0);
        let name_cp = inner_name.as_deref().map(|n| cw.cp.utf8(n)).unwrap_or(0);
        let mut info = Vec::with_capacity(10);
        info.extend_from_slice(&1u16.to_be_bytes());
        info.extend_from_slice(&inner_cp.to_be_bytes());
        info.extend_from_slice(&outer_cp.to_be_bytes());
        info.extend_from_slice(&name_cp.to_be_bytes());
        info.extend_from_slice(&flags.to_be_bytes());
        cw.add_attr("InnerClasses", info);
    }

    let mut extra_attrs = Vec::new();
    append_runtime_annotations(dex, anns, &mut extra_attrs, cw);
    cw.attrs.extend(extra_attrs);
}

fn extract_dalvik_signature(dex: &DexFile, anns: &[AnnotationItem]) -> Option<String> {
    for a in anns {
        if dex.get_type(a.annotation.type_idx) == Some("Ldalvik/annotation/Signature;") {
            for &(nidx, ref val) in &a.annotation.elements {
                if dex.get_str(nidx) == Some("value") {
                    if let EncodedValue::Array(items) = val {
                        let mut s = String::new();
                        for it in items {
                            if let EncodedValue::String(si) = it {
                                if let Some(part) = dex.get_str(*si) {
                                    s.push_str(part);
                                }
                            }
                        }
                        if !s.is_empty() {
                            return Some(s);
                        }
                    }
                }
            }
        }
    }
    None
}

fn extract_dalvik_throws(dex: &DexFile, anns: &[AnnotationItem]) -> Vec<String> {
    let mut out = Vec::new();
    for a in anns {
        if dex.get_type(a.annotation.type_idx) == Some("Ldalvik/annotation/Throws;") {
            for &(nidx, ref val) in &a.annotation.elements {
                if dex.get_str(nidx) == Some("value") {
                    if let EncodedValue::Array(items) = val {
                        for it in items {
                            if let EncodedValue::Type(ti) = it {
                                if let Some(td) = dex.get_type(*ti) {
                                    out.push(desc_to_internal(td).to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn append_runtime_annotations(
    dex: &DexFile,
    anns: &[AnnotationItem],
    attrs: &mut Vec<RawAttr>,
    cw: &mut ClassWriter,
) {
    let mut vis: Vec<&EncodedAnnotation> = Vec::new();
    let mut invis: Vec<&EncodedAnnotation> = Vec::new();
    for a in anns {
        let Some(ty) = dex.get_type(a.annotation.type_idx) else {
            continue;
        };
        if ty.starts_with("Ldalvik/annotation/") {
            continue;
        }
        match a.visibility {
            1 => vis.push(&a.annotation),
            0 => invis.push(&a.annotation),
            _ => {}
        }
    }
    if !vis.is_empty() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(vis.len() as u16).to_be_bytes());
        for ann in vis {
            encode_jvm_annotation(dex, ann, &mut cw.cp, &mut buf);
        }
        attrs.push(cw.build_attr("RuntimeVisibleAnnotations", buf));
    }
    if !invis.is_empty() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(invis.len() as u16).to_be_bytes());
        for ann in invis {
            encode_jvm_annotation(dex, ann, &mut cw.cp, &mut buf);
        }
        attrs.push(cw.build_attr("RuntimeInvisibleAnnotations", buf));
    }
}

fn append_param_annotations(
    dex: &DexFile,
    p_anns: &[Vec<AnnotationItem>],
    attrs: &mut Vec<RawAttr>,
    cw: &mut ClassWriter,
) {
    let has_vis = p_anns
        .iter()
        .any(|list| list.iter().any(|a| a.visibility == 1));
    if !has_vis || p_anns.len() > 255 {
        return;
    }
    let mut buf = Vec::new();
    buf.push(p_anns.len() as u8);
    for list in p_anns {
        let vis: Vec<&EncodedAnnotation> = list
            .iter()
            .filter(|a| a.visibility == 1)
            .map(|a| &a.annotation)
            .collect();
        buf.extend_from_slice(&(vis.len() as u16).to_be_bytes());
        for ann in vis {
            encode_jvm_annotation(dex, ann, &mut cw.cp, &mut buf);
        }
    }
    attrs.push(cw.build_attr("RuntimeVisibleParameterAnnotations", buf));
}

fn encode_jvm_annotation(
    dex: &DexFile,
    ann: &EncodedAnnotation,
    cp: &mut ConstPoolBuilder,
    out: &mut Vec<u8>,
) {
    let desc = dex
        .get_type(ann.type_idx)
        .unwrap_or("Ljava/lang/annotation/Annotation;");
    let type_idx = cp.utf8(desc);
    out.extend_from_slice(&type_idx.to_be_bytes());

    let mut enc_pairs = Vec::new();
    for &(nidx, ref val) in &ann.elements {
        if let Some(name) = dex.get_str(nidx) {
            let mut vbuf = Vec::new();
            if encode_jvm_element_value(dex, val, cp, &mut vbuf) {
                let n_cp = cp.utf8(name);
                enc_pairs.push((n_cp, vbuf));
            }
        }
    }
    out.extend_from_slice(&(enc_pairs.len() as u16).to_be_bytes());
    for (n_cp, vbuf) in enc_pairs {
        out.extend_from_slice(&n_cp.to_be_bytes());
        out.extend_from_slice(&vbuf);
    }
}

fn encode_jvm_element_value(
    dex: &DexFile,
    val: &EncodedValue,
    cp: &mut ConstPoolBuilder,
    out: &mut Vec<u8>,
) -> bool {
    match val {
        EncodedValue::Byte(v) => {
            out.push(b'B');
            out.extend_from_slice(&cp.integer(*v as i32).to_be_bytes());
        }
        EncodedValue::Char(v) => {
            out.push(b'C');
            out.extend_from_slice(&cp.integer(*v as i32).to_be_bytes());
        }
        EncodedValue::Short(v) => {
            out.push(b'S');
            out.extend_from_slice(&cp.integer(*v as i32).to_be_bytes());
        }
        EncodedValue::Int(v) => {
            out.push(b'I');
            out.extend_from_slice(&cp.integer(*v).to_be_bytes());
        }
        EncodedValue::Long(v) => {
            out.push(b'J');
            out.extend_from_slice(&cp.long(*v).to_be_bytes());
        }
        EncodedValue::Float(v) => {
            out.push(b'F');
            out.extend_from_slice(&cp.float(*v).to_be_bytes());
        }
        EncodedValue::Double(v) => {
            out.push(b'D');
            out.extend_from_slice(&cp.double(*v).to_be_bytes());
        }
        EncodedValue::Boolean(b) => {
            out.push(b'Z');
            out.extend_from_slice(&cp.integer(if *b { 1 } else { 0 }).to_be_bytes());
        }
        EncodedValue::String(sidx) => {
            let s = dex.get_str(*sidx).unwrap_or("");
            out.push(b's');
            out.extend_from_slice(&cp.utf8(s).to_be_bytes());
        }
        EncodedValue::Type(tidx) => {
            let t = dex.get_type(*tidx).unwrap_or("Ljava/lang/Object;");
            out.push(b'c');
            out.extend_from_slice(&cp.utf8(t).to_be_bytes());
        }
        EncodedValue::Enum(fidx) => {
            let Some(f) = dex.get_field(*fidx) else {
                return false;
            };
            out.push(b'e');
            out.extend_from_slice(&cp.utf8(&f.type_desc).to_be_bytes());
            out.extend_from_slice(&cp.utf8(&f.name).to_be_bytes());
        }
        EncodedValue::Annotation(a) => {
            out.push(b'@');
            encode_jvm_annotation(dex, a, cp, out);
        }
        EncodedValue::Array(items) => {
            out.push(b'[');
            let mut enc = Vec::new();
            for it in items {
                let mut tmp = Vec::new();
                if encode_jvm_element_value(dex, it, cp, &mut tmp) {
                    enc.push(tmp);
                }
            }
            out.extend_from_slice(&(enc.len() as u16).to_be_bytes());
            for e in enc {
                out.extend_from_slice(&e);
            }
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        ClassAnnotations, ClassDef, CodeItem, DexFile, DexHeader, EncodedMethod, MethodId, ProtoId,
    };

    fn parse_method_checkcast_before_invokespecial(raw: &[u8], method_name: &str) -> (bool, String) {
        // Minimal JVM classfile reader for test verification of emitted CHECKCAST before INVOKESPECIAL.
        let cf = jprism_classfile::ClassFile::parse(raw).expect("ClassFile::parse");
        let cp = &cf.constant_pool;
        for m in &cf.methods {
            if cp.get_str(m.name_index).ok().as_deref() != Some(method_name) {
                continue;
            }
            for attr in &m.attributes {
                if let jprism_classfile::attribute::Attribute::Code(code) = attr {
                    let mut iter = jprism_classfile::bytecode::InstructionIter::new(code.code);
                    let mut prev_cast: Option<String> = None;
                    while let Ok(Some(insn)) = iter.next_instruction() {
                        match insn.opcode {
                            0xC0 => {
                                if let jprism_classfile::bytecode::Operand::U16(idx) = insn.operand {
                                    prev_cast = cp.get_class_name(idx).ok().map(|s| s.into_owned());
                                }
                            }
                            0xB7 => {
                                return match prev_cast {
                                    Some(t) => (true, t),
                                    None => (false, String::new()),
                                };
                            }
                            _ => {
                                prev_cast = None;
                            }
                        }
                    }
                }
            }
        }
        panic!("method {method_name} did not emit INVOKESPECIAL");
    }

    #[test]
    fn special_invoke_receiver_checkcast_for_super_and_interface() {
        let base = "Ldex/spec/Base;";
        let sub = "Ldex/spec/Sub;";
        let grand = "Ldex/spec/GrandChild;";
        let super_iface = "Ldex/spec/SuperIface;";
        let iface = "Ldex/spec/Iface;";
        let impl_cls = "Ldex/spec/Impl;";
        let obj = "Ljava/lang/Object;";

        let types = vec![
            base.to_string(),        // 0
            sub.to_string(),         // 1
            grand.to_string(),       // 2
            super_iface.to_string(), // 3
            iface.to_string(),       // 4
            impl_cls.to_string(),    // 5
            obj.to_string(),         // 6
        ];
        let protos = vec![
            ProtoId { shorty: "I".into(), return_type: "I".into(), params: vec![] },                    // 0: ()I
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![base.into()] },        // 1: (Base)I
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![grand.into()] },       // 2: (GrandChild)I
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![obj.into()] },         // 3: (Object)I
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![impl_cls.into()] },    // 4: (Impl)I
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![super_iface.into()] }, // 5: (SuperIface)I
        ];
        let methods = vec![
            MethodId { class_desc: base.into(), proto_idx: 0, name: "helper".into() },                // 0
            MethodId { class_desc: obj.into(), proto_idx: 0, name: "hashCode".into() },               // 1
            MethodId { class_desc: sub.into(), proto_idx: 1, name: "callWithSuper".into() },          // 2
            MethodId { class_desc: sub.into(), proto_idx: 0, name: "callWithThis".into() },           // 3
            MethodId { class_desc: sub.into(), proto_idx: 2, name: "callWithGrandChild".into() },     // 4
            MethodId { class_desc: sub.into(), proto_idx: 3, name: "callSuperOnObject".into() },      // 5
            MethodId { class_desc: super_iface.into(), proto_idx: 0, name: "ping".into() },           // 6
            MethodId { class_desc: iface.into(), proto_idx: 4, name: "callSuperOnImpl".into() },      // 7
            MethodId { class_desc: iface.into(), proto_idx: 5, name: "callSuperOnSuperIface".into() },// 8
        ];
        let const_zero_ret = CodeItem {
            registers_size: 2,
            ins_size: 1,
            outs_size: 0,
            insns: vec![0x0012, 0x000f],
            tries: vec![],
            debug_info: None,
        };
        let make_invoke_super = |regs: u16, ins: u16, mid: u16, recv_reg: u16| CodeItem {
            registers_size: regs,
            ins_size: ins,
            outs_size: 1,
            insns: vec![0x106f, mid, recv_reg, 0x000a, 0x000f],
            tries: vec![],
            debug_info: None,
        };
        let empty_ann = ClassAnnotations::default();
        let class_defs = vec![
            ClassDef {
                class_idx: 0,
                access_flags: 0x0001,
                super_idx: Some(6),
                interfaces: vec![],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![EncodedMethod {
                    method_idx: 0,
                    access_flags: 0x0001,
                    code: Some(const_zero_ret.clone()),
                }],
                static_values: vec![],
                annotations: empty_ann.clone(),
            },
            ClassDef {
                class_idx: 1,
                access_flags: 0x0001,
                super_idx: Some(0),
                interfaces: vec![],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![
                    EncodedMethod { method_idx: 2, access_flags: 0x0001, code: Some(make_invoke_super(3, 2, 0, 2)) },
                    EncodedMethod { method_idx: 3, access_flags: 0x0001, code: Some(make_invoke_super(2, 1, 0, 1)) },
                    EncodedMethod { method_idx: 4, access_flags: 0x0001, code: Some(make_invoke_super(3, 2, 0, 2)) },
                    EncodedMethod { method_idx: 5, access_flags: 0x0001, code: Some(make_invoke_super(3, 2, 1, 2)) },
                ],
                static_values: vec![],
                annotations: empty_ann.clone(),
            },
            ClassDef {
                class_idx: 2,
                access_flags: 0x0001,
                super_idx: Some(1),
                interfaces: vec![],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![],
                static_values: vec![],
                annotations: empty_ann.clone(),
            },
            ClassDef {
                class_idx: 3,
                access_flags: 0x0601, // public abstract interface
                super_idx: Some(6),
                interfaces: vec![],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![EncodedMethod {
                    method_idx: 6,
                    access_flags: 0x0001,
                    code: Some(const_zero_ret),
                }],
                static_values: vec![],
                annotations: empty_ann.clone(),
            },
            ClassDef {
                class_idx: 4,
                access_flags: 0x0601,
                super_idx: Some(6),
                interfaces: vec![3],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![
                    EncodedMethod { method_idx: 7, access_flags: 0x0009, code: Some(make_invoke_super(2, 1, 6, 1)) },
                    EncodedMethod { method_idx: 8, access_flags: 0x0009, code: Some(make_invoke_super(2, 1, 6, 1)) },
                ],
                virtual_methods: vec![],
                static_values: vec![],
                annotations: empty_ann.clone(),
            },
            ClassDef {
                class_idx: 5,
                access_flags: 0x0001,
                super_idx: Some(6),
                interfaces: vec![4],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![],
                static_values: vec![],
                annotations: empty_ann,
            },
        ];
        let dex = DexFile {
            header: DexHeader {
                version: *b"035",
                file_size: 0,
                header_size: 112,
                endian_tag: 0x1234_5678,
                string_ids_size: 0,
                string_ids_off: 0,
                type_ids_size: types.len() as u32,
                type_ids_off: 0,
                proto_ids_size: protos.len() as u32,
                proto_ids_off: 0,
                field_ids_size: 0,
                field_ids_off: 0,
                method_ids_size: methods.len() as u32,
                method_ids_off: 0,
                class_defs_size: class_defs.len() as u32,
                class_defs_off: 0,
                map_off: 0,
            },
            strings: vec![],
            types,
            protos,
            fields: vec![],
            methods,
            class_defs,
            call_sites: vec![],
            method_handles: vec![],
        };
        let (classes, diags) = lower_dex_file(&dex, &LowerOptions { strict: true }).expect("lower_dex_file");
        assert!(diags.is_empty());

        let sub_bytes = &classes.iter().find(|(n, _)| n == "dex/spec/Sub.class").unwrap().1;
        assert_eq!(parse_method_checkcast_before_invokespecial(sub_bytes, "callWithSuper"), (true, "dex/spec/Sub".to_string()));
        assert_eq!(parse_method_checkcast_before_invokespecial(sub_bytes, "callWithThis"), (false, String::new()));
        assert_eq!(parse_method_checkcast_before_invokespecial(sub_bytes, "callWithGrandChild"), (false, String::new()));
        assert_eq!(parse_method_checkcast_before_invokespecial(sub_bytes, "callSuperOnObject"), (true, "dex/spec/Sub".to_string()));

        let iface_bytes = &classes.iter().find(|(n, _)| n == "dex/spec/Iface.class").unwrap().1;
        assert_eq!(parse_method_checkcast_before_invokespecial(iface_bytes, "callSuperOnImpl"), (false, String::new()));
        assert_eq!(parse_method_checkcast_before_invokespecial(iface_bytes, "callSuperOnSuperIface"), (true, "dex/spec/Iface".to_string()));
    }
}
