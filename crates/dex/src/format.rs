//! Flat, Arena-friendly data model for parsed Android DEX 035–041 files.

#[derive(Debug, Clone)]
pub struct DexHeader {
    pub version: [u8; 3],
    pub file_size: u32,
    pub header_size: u32,
    pub endian_tag: u32,
    pub string_ids_size: u32,
    pub string_ids_off: u32,
    pub type_ids_size: u32,
    pub type_ids_off: u32,
    pub proto_ids_size: u32,
    pub proto_ids_off: u32,
    pub field_ids_size: u32,
    pub field_ids_off: u32,
    pub method_ids_size: u32,
    pub method_ids_off: u32,
    pub class_defs_size: u32,
    pub class_defs_off: u32,
    pub map_off: u32,
}

#[derive(Debug, Clone)]
pub struct ProtoId {
    pub shorty: String,
    pub return_type: String,
    pub params: Vec<String>,
}

impl ProtoId {
    pub fn jvm_descriptor(&self) -> String {
        let mut s = String::from("(");
        for p in &self.params {
            s.push_str(p);
        }
        s.push(')');
        s.push_str(&self.return_type);
        s
    }
}

#[derive(Debug, Clone)]
pub struct FieldId {
    pub class_desc: String,
    pub type_desc: String,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct MethodId {
    pub class_desc: String,
    pub proto_idx: u32,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct MethodHandleItem {
    pub handle_type: u16,
    pub field_or_method_id: u16,
}

#[derive(Debug, Clone)]
pub struct CallSiteItem {
    pub values: Vec<EncodedValue>,
}

#[derive(Debug, Clone)]
pub enum EncodedValue {
    Byte(i8),
    Short(i16),
    Char(u16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    MethodType(u32),
    MethodHandle(u32),
    String(u32),
    Type(u32),
    Field(u32),
    Method(u32),
    Enum(u32),
    Array(Vec<EncodedValue>),
    Annotation(EncodedAnnotation),
    Null,
    Boolean(bool),
}

#[derive(Debug, Clone)]
pub struct EncodedAnnotation {
    pub type_idx: u32,
    pub elements: Vec<(u32, EncodedValue)>,
}

#[derive(Debug, Clone)]
pub struct AnnotationItem {
    /// 0 = build, 1 = runtime, 2 = system
    pub visibility: u8,
    pub annotation: EncodedAnnotation,
}

#[derive(Debug, Clone, Default)]
pub struct ClassAnnotations {
    pub class_annotations: Vec<AnnotationItem>,
    pub field_annotations: Vec<(u32, Vec<AnnotationItem>)>,
    pub method_annotations: Vec<(u32, Vec<AnnotationItem>)>,
    pub param_annotations: Vec<(u32, Vec<Vec<AnnotationItem>>)>,
}

#[derive(Debug, Clone)]
pub struct EncodedField {
    pub field_idx: u32,
    pub access_flags: u32,
}

#[derive(Debug, Clone)]
pub struct EncodedMethod {
    pub method_idx: u32,
    pub access_flags: u32,
    pub code: Option<CodeItem>,
}

#[derive(Debug, Clone)]
pub struct CodeItem {
    pub registers_size: u16,
    pub ins_size: u16,
    pub outs_size: u16,
    pub insns: Vec<u16>,
    pub tries: Vec<TryItem>,
    pub debug_info: Option<DebugInfo>,
}

#[derive(Debug, Clone)]
pub struct TryItem {
    pub start_addr: u32,
    pub insn_count: u16,
    pub handlers: Vec<CatchHandler>,
    pub catch_all_addr: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct CatchHandler {
    pub type_idx: u32,
    pub addr: u32,
}

#[derive(Debug, Clone, Default)]
pub struct DebugInfo {
    pub param_names: Vec<Option<String>>,
    /// `(code_unit_addr, line_number)` pairs
    pub line_numbers: Vec<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct ClassDef {
    pub class_idx: u32,
    pub access_flags: u32,
    pub super_idx: Option<u32>,
    pub interfaces: Vec<u32>,
    pub source_file: Option<String>,
    pub annotations: ClassAnnotations,
    pub static_fields: Vec<EncodedField>,
    pub instance_fields: Vec<EncodedField>,
    pub direct_methods: Vec<EncodedMethod>,
    pub virtual_methods: Vec<EncodedMethod>,
    pub static_values: Vec<EncodedValue>,
}

/// Fully parsed DEX file in flat Vec pools (zero Rc/RefCell).
#[derive(Debug, Clone)]
pub struct DexFile {
    pub header: DexHeader,
    pub strings: Vec<String>,
    pub types: Vec<String>,
    pub protos: Vec<ProtoId>,
    pub fields: Vec<FieldId>,
    pub methods: Vec<MethodId>,
    pub call_sites: Vec<CallSiteItem>,
    pub method_handles: Vec<MethodHandleItem>,
    pub class_defs: Vec<ClassDef>,
}

impl DexFile {
    pub fn get_str(&self, idx: u32) -> Option<&str> {
        self.strings.get(idx as usize).map(|s| s.as_str())
    }

    pub fn get_type(&self, idx: u32) -> Option<&str> {
        self.types.get(idx as usize).map(|s| s.as_str())
    }

    pub fn get_proto(&self, idx: u32) -> Option<&ProtoId> {
        self.protos.get(idx as usize)
    }

    pub fn get_field(&self, idx: u32) -> Option<&FieldId> {
        self.fields.get(idx as usize)
    }

    pub fn get_method(&self, idx: u32) -> Option<&MethodId> {
        self.methods.get(idx as usize)
    }
}

/// Convert a DEX class descriptor (`"Lcom/example/Foo;"`) to JVM internal name (`"com/example/Foo"`).
pub fn desc_to_internal(desc: &str) -> &str {
    desc.strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .unwrap_or(desc)
}
