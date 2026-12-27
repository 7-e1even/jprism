//! Pure-Rust JVM `.class` binary writer (JVMS §4) with deduplicated constant pool,
//! MUTF-8 encoding, branch-offset patching, and `BootstrapMethods` / `StackMapTable` support.

use std::collections::HashMap;

/// Encode a Rust `&str` into JVM Modified UTF-8 (CESU-8 + `0xC0 0x80` for NUL).
pub fn encode_mutf8(s: &str) -> Vec<u8> {
    if s.is_ascii() && !s.as_bytes().contains(&0) {
        return s.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(s.len());
    for u in s.encode_utf16() {
        if u >= 0x0001 && u <= 0x007F {
            out.push(u as u8);
        } else if u == 0x0000 || u <= 0x07FF {
            out.push((0xC0 | ((u >> 6) & 0x1F)) as u8);
            out.push((0x80 | (u & 0x3F)) as u8);
        } else {
            out.push((0xE0 | ((u >> 12) & 0x0F)) as u8);
            out.push((0x80 | ((u >> 6) & 0x3F)) as u8);
            out.push((0x80 | (u & 0x3F)) as u8);
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CpKey {
    Utf8(String),
    Integer(i32),
    Float(u32),
    Long(i64),
    Double(u64),
    Class(u16),
    String(u16),
    Fieldref(u16, u16),
    Methodref(u16, u16),
    InterfaceMethodref(u16, u16),
    NameAndType(u16, u16),
    MethodHandle(u8, u16),
    MethodType(u16),
    InvokeDynamic(u16, u16),
}

#[derive(Debug, Clone)]
pub struct BootstrapMethod {
    pub handle_cp: u16,
    pub args_cp: Vec<u16>,
}

/// Deduplicated JVM Constant Pool builder (1-based indices; Long/Double occupy 2 slots).
#[derive(Debug, Default)]
pub struct ConstPoolBuilder {
    entries: Vec<Vec<u8>>,
    next_index: u16,
    dedup: HashMap<CpKey, u16>,
    pub bootstrap_methods: Vec<BootstrapMethod>,
    pub needs_java8: bool,
}

impl ConstPoolBuilder {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_index: 1,
            dedup: HashMap::new(),
            bootstrap_methods: Vec::new(),
            needs_java8: false,
        }
    }

    fn insert(&mut self, key: CpKey, raw: Vec<u8>, wide: bool) -> u16 {
        if let Some(&idx) = self.dedup.get(&key) {
            return idx;
        }
        let idx = self.next_index;
        self.next_index = self.next_index.saturating_add(if wide { 2 } else { 1 });
        self.entries.push(raw);
        self.dedup.insert(key, idx);
        idx
    }

    pub fn utf8(&mut self, s: &str) -> u16 {
        let key = CpKey::Utf8(s.to_string());
        if let Some(&idx) = self.dedup.get(&key) {
            return idx;
        }
        let encoded = encode_mutf8(s);
        let len = encoded.len().min(0xFFFF);
        let mut raw = Vec::with_capacity(3 + len);
        raw.push(1);
        raw.extend_from_slice(&(len as u16).to_be_bytes());
        raw.extend_from_slice(&encoded[..len]);
        self.insert(key, raw, false)
    }

    pub fn integer(&mut self, v: i32) -> u16 {
        let mut raw = Vec::with_capacity(5);
        raw.push(3);
        raw.extend_from_slice(&v.to_be_bytes());
        self.insert(CpKey::Integer(v), raw, false)
    }

    pub fn float(&mut self, v: f32) -> u16 {
        let bits = v.to_bits();
        let mut raw = Vec::with_capacity(5);
        raw.push(4);
        raw.extend_from_slice(&bits.to_be_bytes());
        self.insert(CpKey::Float(bits), raw, false)
    }

    pub fn long(&mut self, v: i64) -> u16 {
        let mut raw = Vec::with_capacity(9);
        raw.push(5);
        raw.extend_from_slice(&v.to_be_bytes());
        self.insert(CpKey::Long(v), raw, true)
    }

    pub fn double(&mut self, v: f64) -> u16 {
        let bits = v.to_bits();
        let mut raw = Vec::with_capacity(9);
        raw.push(6);
        raw.extend_from_slice(&bits.to_be_bytes());
        self.insert(CpKey::Double(bits), raw, true)
    }

    pub fn class(&mut self, internal_name: &str) -> u16 {
        let name_idx = self.utf8(internal_name);
        let mut raw = Vec::with_capacity(3);
        raw.push(7);
        raw.extend_from_slice(&name_idx.to_be_bytes());
        self.insert(CpKey::Class(name_idx), raw, false)
    }

    pub fn string(&mut self, s: &str) -> u16 {
        let u_idx = self.utf8(s);
        let mut raw = Vec::with_capacity(3);
        raw.push(8);
        raw.extend_from_slice(&u_idx.to_be_bytes());
        self.insert(CpKey::String(u_idx), raw, false)
    }

    pub fn name_and_type(&mut self, name: &str, desc: &str) -> u16 {
        let n = self.utf8(name);
        let d = self.utf8(desc);
        let mut raw = Vec::with_capacity(5);
        raw.push(12);
        raw.extend_from_slice(&n.to_be_bytes());
        raw.extend_from_slice(&d.to_be_bytes());
        self.insert(CpKey::NameAndType(n, d), raw, false)
    }

    pub fn fieldref(&mut self, owner: &str, name: &str, desc: &str) -> u16 {
        let c = self.class(owner);
        let nt = self.name_and_type(name, desc);
        let mut raw = Vec::with_capacity(5);
        raw.push(9);
        raw.extend_from_slice(&c.to_be_bytes());
        raw.extend_from_slice(&nt.to_be_bytes());
        self.insert(CpKey::Fieldref(c, nt), raw, false)
    }

    pub fn methodref(&mut self, owner: &str, name: &str, desc: &str) -> u16 {
        let c = self.class(owner);
        let nt = self.name_and_type(name, desc);
        let mut raw = Vec::with_capacity(5);
        raw.push(10);
        raw.extend_from_slice(&c.to_be_bytes());
        raw.extend_from_slice(&nt.to_be_bytes());
        self.insert(CpKey::Methodref(c, nt), raw, false)
    }

    pub fn interface_methodref(&mut self, owner: &str, name: &str, desc: &str) -> u16 {
        let c = self.class(owner);
        let nt = self.name_and_type(name, desc);
        let mut raw = Vec::with_capacity(5);
        raw.push(11);
        raw.extend_from_slice(&c.to_be_bytes());
        raw.extend_from_slice(&nt.to_be_bytes());
        self.insert(CpKey::InterfaceMethodref(c, nt), raw, false)
    }

    pub fn method_handle(&mut self, ref_kind: u8, ref_idx: u16) -> u16 {
        self.needs_java8 = true;
        let mut raw = Vec::with_capacity(4);
        raw.push(15);
        raw.push(ref_kind);
        raw.extend_from_slice(&ref_idx.to_be_bytes());
        self.insert(CpKey::MethodHandle(ref_kind, ref_idx), raw, false)
    }

    pub fn method_type(&mut self, desc: &str) -> u16 {
        self.needs_java8 = true;
        let d = self.utf8(desc);
        let mut raw = Vec::with_capacity(3);
        raw.push(16);
        raw.extend_from_slice(&d.to_be_bytes());
        self.insert(CpKey::MethodType(d), raw, false)
    }

    pub fn invoke_dynamic(&mut self, bsm_idx: u16, name: &str, desc: &str) -> u16 {
        self.needs_java8 = true;
        let nt = self.name_and_type(name, desc);
        let mut raw = Vec::with_capacity(5);
        raw.push(18);
        raw.extend_from_slice(&bsm_idx.to_be_bytes());
        raw.extend_from_slice(&nt.to_be_bytes());
        self.insert(CpKey::InvokeDynamic(bsm_idx, nt), raw, false)
    }

    pub fn add_bootstrap_method(&mut self, handle_cp: u16, args_cp: Vec<u16>) -> u16 {
        self.needs_java8 = true;
        let idx = self.bootstrap_methods.len() as u16;
        self.bootstrap_methods.push(BootstrapMethod { handle_cp, args_cp });
        idx
    }

    pub fn write_to(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.next_index.to_be_bytes());
        for raw in &self.entries {
            out.extend_from_slice(raw);
        }
    }
}

#[derive(Debug, Clone)]
pub struct RawAttr {
    pub name_idx: u16,
    pub info: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct BuiltField {
    pub access_flags: u16,
    pub name_idx: u16,
    pub desc_idx: u16,
    pub attrs: Vec<RawAttr>,
}

#[derive(Debug, Clone)]
pub struct BuiltMethod {
    pub access_flags: u16,
    pub name_idx: u16,
    pub desc_idx: u16,
    pub attrs: Vec<RawAttr>,
}

#[derive(Debug, Clone)]
pub struct ExceptionEntry {
    pub start_pc: u16,
    pub end_pc: u16,
    pub handler_pc: u16,
    pub catch_type: u16,
}

/// Complete JVM `.class` assembler.
pub struct ClassWriter {
    pub cp: ConstPoolBuilder,
    pub access_flags: u16,
    pub this_class: u16,
    pub super_class: u16,
    pub interfaces: Vec<u16>,
    pub fields: Vec<BuiltField>,
    pub methods: Vec<BuiltMethod>,
    pub attrs: Vec<RawAttr>,
}

impl ClassWriter {
    pub fn new(access_flags: u16, this_internal: &str, super_internal: Option<&str>) -> Self {
        let mut cp = ConstPoolBuilder::new();
        let this_class = cp.class(this_internal);
        let super_class = super_internal.map(|s| cp.class(s)).unwrap_or(0);
        Self {
            cp,
            access_flags,
            this_class,
            super_class,
            interfaces: Vec::new(),
            fields: Vec::new(),
            methods: Vec::new(),
            attrs: Vec::new(),
        }
    }

    pub fn add_interface(&mut self, internal: &str) {
        let idx = self.cp.class(internal);
        self.interfaces.push(idx);
    }

    pub fn add_attr(&mut self, name: &str, info: Vec<u8>) {
        let name_idx = self.cp.utf8(name);
        self.attrs.push(RawAttr { name_idx, info });
    }

    pub fn build_attr(&mut self, name: &str, info: Vec<u8>) -> RawAttr {
        let name_idx = self.cp.utf8(name);
        RawAttr { name_idx, info }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if !self.cp.bootstrap_methods.is_empty() {
            let mut bsm_info = Vec::new();
            bsm_info.extend_from_slice(&(self.cp.bootstrap_methods.len() as u16).to_be_bytes());
            for b in &self.cp.bootstrap_methods {
                bsm_info.extend_from_slice(&b.handle_cp.to_be_bytes());
                bsm_info.extend_from_slice(&(b.args_cp.len() as u16).to_be_bytes());
                for &a in &b.args_cp {
                    bsm_info.extend_from_slice(&a.to_be_bytes());
                }
            }
            self.add_attr("BootstrapMethods", bsm_info);
        }

        let major: u16 = if self.cp.needs_java8 { 52 } else { 49 };
        let mut out = Vec::with_capacity(1024);
        out.extend_from_slice(&0xCAFE_BABEu32.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes()); // minor
        out.extend_from_slice(&major.to_be_bytes());
        self.cp.write_to(&mut out);

        out.extend_from_slice(&self.access_flags.to_be_bytes());
        out.extend_from_slice(&self.this_class.to_be_bytes());
        out.extend_from_slice(&self.super_class.to_be_bytes());

        out.extend_from_slice(&(self.interfaces.len() as u16).to_be_bytes());
        for &iface in &self.interfaces {
            out.extend_from_slice(&iface.to_be_bytes());
        }

        out.extend_from_slice(&(self.fields.len() as u16).to_be_bytes());
        for f in &self.fields {
            out.extend_from_slice(&f.access_flags.to_be_bytes());
            out.extend_from_slice(&f.name_idx.to_be_bytes());
            out.extend_from_slice(&f.desc_idx.to_be_bytes());
            write_attrs(&f.attrs, &mut out);
        }

        out.extend_from_slice(&(self.methods.len() as u16).to_be_bytes());
        for m in &self.methods {
            out.extend_from_slice(&m.access_flags.to_be_bytes());
            out.extend_from_slice(&m.name_idx.to_be_bytes());
            out.extend_from_slice(&m.desc_idx.to_be_bytes());
            write_attrs(&m.attrs, &mut out);
        }

        write_attrs(&self.attrs, &mut out);
        out
    }
}

fn write_attrs(attrs: &[RawAttr], out: &mut Vec<u8>) {
    out.extend_from_slice(&(attrs.len() as u16).to_be_bytes());
    for a in attrs {
        out.extend_from_slice(&a.name_idx.to_be_bytes());
        out.extend_from_slice(&(a.info.len() as u32).to_be_bytes());
        out.extend_from_slice(&a.info);
    }
}

/// Helper for emitting JVM bytecode into a `Vec<u8>` with typed load/store/const helpers.
#[derive(Debug, Default)]
pub struct BytecodeBuf {
    pub bytes: Vec<u8>,
}

impl BytecodeBuf {
    pub fn pc(&self) -> usize {
        self.bytes.len()
    }

    pub fn u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    pub fn i8(&mut self, v: i8) {
        self.bytes.push(v as u8);
    }

    pub fn u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_be_bytes());
    }

    pub fn i16(&mut self, v: i16) {
        self.bytes.extend_from_slice(&v.to_be_bytes());
    }

    pub fn i32(&mut self, v: i32) {
        self.bytes.extend_from_slice(&v.to_be_bytes());
    }

    pub fn patch_i16(&mut self, pos: usize, val: i16) {
        let b = val.to_be_bytes();
        self.bytes[pos] = b[0];
        self.bytes[pos + 1] = b[1];
    }

    pub fn patch_i32(&mut self, pos: usize, val: i32) {
        let b = val.to_be_bytes();
        self.bytes[pos..pos + 4].copy_from_slice(&b);
    }

    pub fn ldc(&mut self, cp_idx: u16) {
        if cp_idx <= 0xFF {
            self.u8(0x12); // ldc
            self.u8(cp_idx as u8);
        } else {
            self.u8(0x13); // ldc_w
            self.u16(cp_idx);
        }
    }

    pub fn ldc2_w(&mut self, cp_idx: u16) {
        self.u8(0x14);
        self.u16(cp_idx);
    }

    pub fn push_int(&mut self, cp: &mut ConstPoolBuilder, v: i32) {
        match v {
            -1 => self.u8(0x02),
            0 => self.u8(0x03),
            1 => self.u8(0x04),
            2 => self.u8(0x05),
            3 => self.u8(0x06),
            4 => self.u8(0x07),
            5 => self.u8(0x08),
            -128..=127 => {
                self.u8(0x10); // bipush
                self.i8(v as i8);
            }
            -32768..=32767 => {
                self.u8(0x11); // sipush
                self.i16(v as i16);
            }
            _ => {
                let idx = cp.integer(v);
                self.ldc(idx);
            }
        }
    }

    pub fn push_long(&mut self, cp: &mut ConstPoolBuilder, v: i64) {
        match v {
            0 => self.u8(0x09),
            1 => self.u8(0x0A),
            _ => {
                let idx = cp.long(v);
                self.ldc2_w(idx);
            }
        }
    }

    pub fn push_float(&mut self, cp: &mut ConstPoolBuilder, v: f32) {
        if v.to_bits() == 0.0f32.to_bits() {
            self.u8(0x0B);
        } else if v.to_bits() == 1.0f32.to_bits() {
            self.u8(0x0C);
        } else if v.to_bits() == 2.0f32.to_bits() {
            self.u8(0x0D);
        } else {
            let idx = cp.float(v);
            self.ldc(idx);
        }
    }

    pub fn push_double(&mut self, cp: &mut ConstPoolBuilder, v: f64) {
        if v.to_bits() == 0.0f64.to_bits() {
            self.u8(0x0E);
        } else if v.to_bits() == 1.0f64.to_bits() {
            self.u8(0x0F);
        } else {
            let idx = cp.double(v);
            self.ldc2_w(idx);
        }
    }

    pub fn iload(&mut self, slot: u16) {
        self.var_op(0x15, 0x1A, slot);
    }

    pub fn lload(&mut self, slot: u16) {
        self.var_op(0x16, 0x1E, slot);
    }

    pub fn fload(&mut self, slot: u16) {
        self.var_op(0x17, 0x22, slot);
    }

    pub fn dload(&mut self, slot: u16) {
        self.var_op(0x18, 0x26, slot);
    }

    pub fn aload(&mut self, slot: u16) {
        self.var_op(0x19, 0x2A, slot);
    }

    pub fn istore(&mut self, slot: u16) {
        self.var_op(0x36, 0x3B, slot);
    }

    pub fn lstore(&mut self, slot: u16) {
        self.var_op(0x37, 0x3F, slot);
    }

    pub fn fstore(&mut self, slot: u16) {
        self.var_op(0x38, 0x43, slot);
    }

    pub fn dstore(&mut self, slot: u16) {
        self.var_op(0x39, 0x47, slot);
    }

    pub fn astore(&mut self, slot: u16) {
        self.var_op(0x3A, 0x4B, slot);
    }

    fn var_op(&mut self, base_op: u8, short_base: u8, slot: u16) {
        if slot <= 3 {
            self.u8(short_base + slot as u8);
        } else if slot <= 0xFF {
            self.u8(base_op);
            self.u8(slot as u8);
        } else {
            self.u8(0xC4); // wide
            self.u8(base_op);
            self.u16(slot);
        }
    }
}

/// Assemble a `Code` attribute payload.
pub fn build_code_attr(
    max_stack: u16,
    max_locals: u16,
    code: &[u8],
    exceptions: &[ExceptionEntry],
    sub_attrs: &[RawAttr],
) -> Vec<u8> {
    let mut info = Vec::with_capacity(12 + code.len() + exceptions.len() * 8);
    info.extend_from_slice(&max_stack.to_be_bytes());
    info.extend_from_slice(&max_locals.to_be_bytes());
    info.extend_from_slice(&(code.len() as u32).to_be_bytes());
    info.extend_from_slice(code);
    info.extend_from_slice(&(exceptions.len() as u16).to_be_bytes());
    for e in exceptions {
        info.extend_from_slice(&e.start_pc.to_be_bytes());
        info.extend_from_slice(&e.end_pc.to_be_bytes());
        info.extend_from_slice(&e.handler_pc.to_be_bytes());
        info.extend_from_slice(&e.catch_type.to_be_bytes());
    }
    write_attrs(sub_attrs, &mut info);
    info
}
