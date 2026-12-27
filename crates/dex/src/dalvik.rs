//! Complete Dalvik bytecode decoder (`0x00..=0xFF`) + switch/fill-array payload decoders.

use crate::error::{DexError, Result};

/// One decoded Dalvik instruction at a 16-bit code-unit offset.
#[derive(Debug, Clone)]
pub struct DecodedInsn {
    pub addr: u32,
    pub len_units: u32,
    pub op: DalvikOp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpKind {
    Eq,
    Ne,
    Lt,
    Ge,
    Gt,
    Le,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldWidth {
    Int,
    Wide,
    Object,
    Boolean,
    Byte,
    Char,
    Short,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvokeKind {
    Virtual,
    Super,
    Direct,
    Static,
    Interface,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    NegInt,
    NotInt,
    NegLong,
    NotLong,
    NegFloat,
    NegDouble,
    IntToLong,
    IntToFloat,
    IntToDouble,
    LongToInt,
    LongToFloat,
    LongToDouble,
    FloatToInt,
    FloatToLong,
    FloatToDouble,
    DoubleToInt,
    DoubleToLong,
    DoubleToFloat,
    IntToByte,
    IntToChar,
    IntToShort,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    AddInt,
    SubInt,
    MulInt,
    DivInt,
    RemInt,
    AndInt,
    OrInt,
    XorInt,
    ShlInt,
    ShrInt,
    UshrInt,
    AddLong,
    SubLong,
    MulLong,
    DivLong,
    RemLong,
    AndLong,
    OrLong,
    XorLong,
    ShlLong,
    ShrLong,
    UshrLong,
    AddFloat,
    SubFloat,
    MulFloat,
    DivFloat,
    RemFloat,
    AddDouble,
    SubDouble,
    MulDouble,
    DivDouble,
    RemDouble,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LitBinOp {
    Add,
    Rsub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Ushr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FpCmpOp {
    CmplFloat,
    CmpgFloat,
    CmplDouble,
    CmpgDouble,
    CmpLong,
}

#[derive(Debug, Clone)]
pub enum DalvikOp {
    Nop,
    Move { dst: u16, src: u16 },
    MoveWide { dst: u16, src: u16 },
    MoveObject { dst: u16, src: u16 },
    MoveResult { dst: u16 },
    MoveResultWide { dst: u16 },
    MoveResultObject { dst: u16 },
    MoveException { dst: u16 },
    ReturnVoid,
    Return { src: u16 },
    ReturnWide { src: u16 },
    ReturnObject { src: u16 },
    Const32 { dst: u16, value: i32 },
    Const64 { dst: u16, value: i64 },
    ConstString { dst: u16, string_idx: u32 },
    ConstClass { dst: u16, type_idx: u32 },
    ConstMethodHandle { dst: u16, mh_idx: u16 },
    ConstMethodType { dst: u16, proto_idx: u16 },
    MonitorEnter { reg: u16 },
    MonitorExit { reg: u16 },
    CheckCast { reg: u16, type_idx: u32 },
    InstanceOf { dst: u16, obj: u16, type_idx: u32 },
    ArrayLength { dst: u16, arr: u16 },
    NewInstance { dst: u16, type_idx: u32 },
    NewArray { dst: u16, size: u16, type_idx: u32 },
    FilledNewArray { type_idx: u32, args: Vec<u16> },
    FillArrayData { arr: u16, payload_target: i32 },
    Throw { reg: u16 },
    Goto { target: i32 },
    PackedSwitch { reg: u16, payload_target: i32 },
    SparseSwitch { reg: u16, payload_target: i32 },
    Cmp { op: FpCmpOp, dst: u16, lhs: u16, rhs: u16 },
    IfCmp { kind: CmpKind, a: u16, b: u16, target: i32 },
    IfCmpZ { kind: CmpKind, a: u16, target: i32 },
    AGet { width: FieldWidth, dst: u16, arr: u16, idx: u16 },
    APut { width: FieldWidth, src: u16, arr: u16, idx: u16 },
    IGet { width: FieldWidth, dst: u16, obj: u16, field_idx: u32 },
    IPut { width: FieldWidth, src: u16, obj: u16, field_idx: u32 },
    SGet { width: FieldWidth, dst: u16, field_idx: u32 },
    SPut { width: FieldWidth, src: u16, field_idx: u32 },
    Invoke { kind: InvokeKind, method_idx: u32, args: Vec<u16> },
    InvokePolymorphic { method_idx: u32, proto_idx: u32, args: Vec<u16> },
    InvokeCustom { call_site_idx: u32, args: Vec<u16> },
    Unary { op: UnOp, dst: u16, src: u16 },
    Binary { op: BinOp, dst: u16, lhs: u16, rhs: u16 },
    BinaryLit { op: LitBinOp, dst: u16, lhs: u16, lit: i16 },
}

#[derive(Debug, Clone)]
pub struct PackedSwitchPayload {
    pub first_key: i32,
    pub targets: Vec<i32>,
}

#[derive(Debug, Clone)]
pub struct SparseSwitchPayload {
    pub pairs: Vec<(i32, i32)>,
}

#[derive(Debug, Clone)]
pub struct ArrayDataPayload {
    pub elem_width: u16,
    pub elem_count: u32,
    pub raw_bytes: Vec<u8>,
}

/// Decode all Dalvik instructions in a `CodeItem`'s `insns` slice, skipping pseudo-payloads cleanly.
pub fn decode_insns(insns: &[u16]) -> Result<Vec<DecodedInsn>> {
    let mut out = Vec::new();
    let mut pc = 0usize;
    while pc < insns.len() {
        let u0 = insns[pc];
        let opcode = (u0 & 0xFF) as u8;
        let addr = pc as u32;

        // Check pseudo-instruction payloads (0x0100 packed-switch, 0x0200 sparse-switch, 0x0300 fill-array-data)
        if opcode == 0x00 {
            match u0 {
                0x0100 => {
                    // packed-switch-payload: size = (size * 2) + 4 code units
                    let size = *insns.get(pc + 1).ok_or_else(|| dec_err(addr, "truncated packed-switch payload"))? as usize;
                    let len = 4 + size * 2;
                    pc += len.min(insns.len() - pc);
                    continue;
                }
                0x0200 => {
                    // sparse-switch-payload: size = (size * 4) + 2 code units
                    let size = *insns.get(pc + 1).ok_or_else(|| dec_err(addr, "truncated sparse-switch payload"))? as usize;
                    let len = 2 + size * 4;
                    pc += len.min(insns.len() - pc);
                    continue;
                }
                0x0300 => {
                    // fill-array-data-payload: 4 + ceil((elem_width * size) / 2) code units
                    if pc + 4 > insns.len() {
                        break;
                    }
                    let elem_width = insns[pc + 1] as usize;
                    let size = u32_from_units(insns, pc + 2)? as usize;
                    let bytes = elem_width.saturating_mul(size);
                    let data_units = (bytes + 1) / 2;
                    let len = 4 + data_units;
                    pc += len.min(insns.len() - pc);
                    continue;
                }
                _ => {
                    out.push(DecodedInsn { addr, len_units: 1, op: DalvikOp::Nop });
                    pc += 1;
                    continue;
                }
            }
        }

        let aa = (u0 >> 8) as u16;
        let a4 = ((u0 >> 8) & 0x0F) as u16;
        let b4 = ((u0 >> 12) & 0x0F) as u16;

        let (len, op) = match opcode {
            // Moves
            0x01 => (1, DalvikOp::Move { dst: a4, src: b4 }),
            0x02 => (2, DalvikOp::Move { dst: aa, src: u16_at(insns, pc + 1, addr)? }),
            0x03 => (3, DalvikOp::Move { dst: u16_at(insns, pc + 1, addr)?, src: u16_at(insns, pc + 2, addr)? }),
            0x04 => (1, DalvikOp::MoveWide { dst: a4, src: b4 }),
            0x05 => (2, DalvikOp::MoveWide { dst: aa, src: u16_at(insns, pc + 1, addr)? }),
            0x06 => (3, DalvikOp::MoveWide { dst: u16_at(insns, pc + 1, addr)?, src: u16_at(insns, pc + 2, addr)? }),
            0x07 => (1, DalvikOp::MoveObject { dst: a4, src: b4 }),
            0x08 => (2, DalvikOp::MoveObject { dst: aa, src: u16_at(insns, pc + 1, addr)? }),
            0x09 => (3, DalvikOp::MoveObject { dst: u16_at(insns, pc + 1, addr)?, src: u16_at(insns, pc + 2, addr)? }),
            0x0A => (1, DalvikOp::MoveResult { dst: aa }),
            0x0B => (1, DalvikOp::MoveResultWide { dst: aa }),
            0x0C => (1, DalvikOp::MoveResultObject { dst: aa }),
            0x0D => (1, DalvikOp::MoveException { dst: aa }),

            // Returns
            0x0E => (1, DalvikOp::ReturnVoid),
            0x0F => (1, DalvikOp::Return { src: aa }),
            0x10 => (1, DalvikOp::ReturnWide { src: aa }),
            0x11 => (1, DalvikOp::ReturnObject { src: aa }),

            // Constants
            0x12 => {
                // const/4 vA, #+B (4-bit signed)
                let raw = (b4 as i8) << 4 >> 4;
                (1, DalvikOp::Const32 { dst: a4, value: raw as i32 })
            }
            0x13 => {
                let lit = u16_at(insns, pc + 1, addr)? as i16 as i32;
                (2, DalvikOp::Const32 { dst: aa, value: lit })
            }
            0x14 => {
                let lit = u32_from_units(insns, pc + 1)? as i32;
                (3, DalvikOp::Const32 { dst: aa, value: lit })
            }
            0x15 => {
                let hi = (u16_at(insns, pc + 1, addr)? as u32) << 16;
                (2, DalvikOp::Const32 { dst: aa, value: hi as i32 })
            }
            0x16 => {
                let lit = u16_at(insns, pc + 1, addr)? as i16 as i64;
                (2, DalvikOp::Const64 { dst: aa, value: lit })
            }
            0x17 => {
                let lit = u32_from_units(insns, pc + 1)? as i32 as i64;
                (3, DalvikOp::Const64 { dst: aa, value: lit })
            }
            0x18 => {
                let lit = u64_from_units(insns, pc + 1)? as i64;
                (5, DalvikOp::Const64 { dst: aa, value: lit })
            }
            0x19 => {
                let hi = (u16_at(insns, pc + 1, addr)? as u64) << 48;
                (2, DalvikOp::Const64 { dst: aa, value: hi as i64 })
            }
            0x1A => (2, DalvikOp::ConstString { dst: aa, string_idx: u16_at(insns, pc + 1, addr)? as u32 }),
            0x1B => (3, DalvikOp::ConstString { dst: aa, string_idx: u32_from_units(insns, pc + 1)? }),
            0x1C => (2, DalvikOp::ConstClass { dst: aa, type_idx: u16_at(insns, pc + 1, addr)? as u32 }),

            // Monitors, types, arrays
            0x1D => (1, DalvikOp::MonitorEnter { reg: aa }),
            0x1E => (1, DalvikOp::MonitorExit { reg: aa }),
            0x1F => (2, DalvikOp::CheckCast { reg: aa, type_idx: u16_at(insns, pc + 1, addr)? as u32 }),
            0x20 => (2, DalvikOp::InstanceOf { dst: a4, obj: b4, type_idx: u16_at(insns, pc + 1, addr)? as u32 }),
            0x21 => (1, DalvikOp::ArrayLength { dst: a4, arr: b4 }),
            0x22 => (2, DalvikOp::NewInstance { dst: aa, type_idx: u16_at(insns, pc + 1, addr)? as u32 }),
            0x23 => (2, DalvikOp::NewArray { dst: a4, size: b4, type_idx: u16_at(insns, pc + 1, addr)? as u32 }),
            0x24 => {
                let (type_idx, args) = decode_35c(insns, pc, addr)?;
                (3, DalvikOp::FilledNewArray { type_idx, args })
            }
            0x25 => {
                let (type_idx, args) = decode_3rc(insns, pc, addr)?;
                (3, DalvikOp::FilledNewArray { type_idx, args })
            }
            0x26 => {
                let off = u32_from_units(insns, pc + 1)? as i32;
                (3, DalvikOp::FillArrayData { arr: aa, payload_target: (addr as i32).wrapping_add(off) })
            }
            0x27 => (1, DalvikOp::Throw { reg: aa }),

            // Branches & switches
            0x28 => {
                let off = (aa as u8) as i8 as i32;
                (1, DalvikOp::Goto { target: (addr as i32).wrapping_add(off) })
            }
            0x29 => {
                let off = u16_at(insns, pc + 1, addr)? as i16 as i32;
                (2, DalvikOp::Goto { target: (addr as i32).wrapping_add(off) })
            }
            0x2A => {
                let off = u32_from_units(insns, pc + 1)? as i32;
                (3, DalvikOp::Goto { target: (addr as i32).wrapping_add(off) })
            }
            0x2B => {
                let off = u32_from_units(insns, pc + 1)? as i32;
                (3, DalvikOp::PackedSwitch { reg: aa, payload_target: (addr as i32).wrapping_add(off) })
            }
            0x2C => {
                let off = u32_from_units(insns, pc + 1)? as i32;
                (3, DalvikOp::SparseSwitch { reg: aa, payload_target: (addr as i32).wrapping_add(off) })
            }

            // Cmp ops (23x)
            0x2D..=0x31 => {
                let u1 = u16_at(insns, pc + 1, addr)?;
                let cop = match opcode {
                    0x2D => FpCmpOp::CmplFloat,
                    0x2E => FpCmpOp::CmpgFloat,
                    0x2F => FpCmpOp::CmplDouble,
                    0x30 => FpCmpOp::CmpgDouble,
                    _ => FpCmpOp::CmpLong,
                };
                (2, DalvikOp::Cmp { op: cop, dst: aa, lhs: u1 & 0xFF, rhs: u1 >> 8 })
            }

            // If-test (22t)
            0x32..=0x37 => {
                let off = u16_at(insns, pc + 1, addr)? as i16 as i32;
                let kind = cmp_kind_from_offset(opcode - 0x32);
                (2, DalvikOp::IfCmp { kind, a: a4, b: b4, target: (addr as i32).wrapping_add(off) })
            }

            // If-testz (21t)
            0x38..=0x3D => {
                let off = u16_at(insns, pc + 1, addr)? as i16 as i32;
                let kind = cmp_kind_from_offset(opcode - 0x38);
                (2, DalvikOp::IfCmpZ { kind, a: aa, target: (addr as i32).wrapping_add(off) })
            }

            // Array get/put (23x)
            0x44..=0x4A => {
                let u1 = u16_at(insns, pc + 1, addr)?;
                (2, DalvikOp::AGet { width: field_width(opcode - 0x44), dst: aa, arr: u1 & 0xFF, idx: u1 >> 8 })
            }
            0x4B..=0x51 => {
                let u1 = u16_at(insns, pc + 1, addr)?;
                (2, DalvikOp::APut { width: field_width(opcode - 0x4B), src: aa, arr: u1 & 0xFF, idx: u1 >> 8 })
            }

            // Instance field get/put (22c)
            0x52..=0x58 => {
                let fidx = u16_at(insns, pc + 1, addr)? as u32;
                (2, DalvikOp::IGet { width: field_width(opcode - 0x52), dst: a4, obj: b4, field_idx: fidx })
            }
            0x59..=0x5F => {
                let fidx = u16_at(insns, pc + 1, addr)? as u32;
                (2, DalvikOp::IPut { width: field_width(opcode - 0x59), src: a4, obj: b4, field_idx: fidx })
            }

            // Static field get/put (21c)
            0x60..=0x66 => {
                let fidx = u16_at(insns, pc + 1, addr)? as u32;
                (2, DalvikOp::SGet { width: field_width(opcode - 0x60), dst: aa, field_idx: fidx })
            }
            0x67..=0x6D => {
                let fidx = u16_at(insns, pc + 1, addr)? as u32;
                (2, DalvikOp::SPut { width: field_width(opcode - 0x67), src: aa, field_idx: fidx })
            }

            // Invoke (35c)
            0x6E..=0x72 => {
                let (midx, args) = decode_35c(insns, pc, addr)?;
                (3, DalvikOp::Invoke { kind: invoke_kind(opcode - 0x6E), method_idx: midx, args })
            }
            // Invoke/range (3rc)
            0x74..=0x78 => {
                let (midx, args) = decode_3rc(insns, pc, addr)?;
                (3, DalvikOp::Invoke { kind: invoke_kind(opcode - 0x74), method_idx: midx, args })
            }

            // Unary ops (12x)
            0x7B..=0x8F => {
                let uop = unary_op(opcode - 0x7B);
                (1, DalvikOp::Unary { op: uop, dst: a4, src: b4 })
            }

            // Binary ops (23x)
            0x90..=0xAF => {
                let u1 = u16_at(insns, pc + 1, addr)?;
                (2, DalvikOp::Binary { op: binary_op(opcode - 0x90), dst: aa, lhs: u1 & 0xFF, rhs: u1 >> 8 })
            }
            // Binary/2addr (12x)
            0xB0..=0xCF => {
                (1, DalvikOp::Binary { op: binary_op(opcode - 0xB0), dst: a4, lhs: a4, rhs: b4 })
            }
            // Binary/lit16 (22s)
            0xD0..=0xD7 => {
                let lit = u16_at(insns, pc + 1, addr)? as i16;
                (2, DalvikOp::BinaryLit { op: lit_bin_op(opcode - 0xD0), dst: a4, lhs: b4, lit })
            }
            // Binary/lit8 (22b)
            0xD8..=0xE2 => {
                let u1 = u16_at(insns, pc + 1, addr)?;
                let lhs = u1 & 0xFF;
                let lit = ((u1 >> 8) as u8) as i8 as i16;
                (2, DalvikOp::BinaryLit { op: lit_bin_op(opcode - 0xD8), dst: aa, lhs, lit })
            }

            // DEX 038+ invoke-polymorphic & invoke-custom & const-method-handle/type
            0xFA => {
                let (midx, args) = decode_35c(insns, pc, addr)?;
                let proto_idx = u16_at(insns, pc + 3, addr)? as u32;
                (4, DalvikOp::InvokePolymorphic { method_idx: midx, proto_idx, args })
            }
            0xFB => {
                let (midx, args) = decode_3rc(insns, pc, addr)?;
                let proto_idx = u16_at(insns, pc + 3, addr)? as u32;
                (4, DalvikOp::InvokePolymorphic { method_idx: midx, proto_idx, args })
            }
            0xFC => {
                let (cs_idx, args) = decode_35c(insns, pc, addr)?;
                (3, DalvikOp::InvokeCustom { call_site_idx: cs_idx, args })
            }
            0xFD => {
                let (cs_idx, args) = decode_3rc(insns, pc, addr)?;
                (3, DalvikOp::InvokeCustom { call_site_idx: cs_idx, args })
            }
            0xFE => {
                let mh_idx = u16_at(insns, pc + 1, addr)?;
                (2, DalvikOp::ConstMethodHandle { dst: aa, mh_idx })
            }
            0xFF => {
                let proto_idx = u16_at(insns, pc + 1, addr)?;
                (2, DalvikOp::ConstMethodType { dst: aa, proto_idx })
            }

            other => {
                return Err(dec_err(addr, format!("unsupported Dalvik opcode 0x{other:02x}")));
            }
        };

        out.push(DecodedInsn {
            addr,
            len_units: len as u32,
            op,
        });
        pc += len;
    }
    Ok(out)
}

pub fn decode_packed_switch(insns: &[u16], target: i32) -> Result<PackedSwitchPayload> {
    let pc = usize::try_from(target).map_err(|_| dec_err(0, "negative packed-switch target"))?;
    if pc + 4 > insns.len() || insns[pc] != 0x0100 {
        return Err(dec_err(pc as u32, "invalid packed-switch payload"));
    }
    let size = insns[pc + 1] as usize;
    let first_key = u32_from_units(insns, pc + 2)? as i32;
    let mut targets = Vec::with_capacity(size);
    for i in 0..size {
        targets.push(u32_from_units(insns, pc + 4 + i * 2)? as i32);
    }
    Ok(PackedSwitchPayload { first_key, targets })
}

pub fn decode_sparse_switch(insns: &[u16], target: i32) -> Result<SparseSwitchPayload> {
    let pc = usize::try_from(target).map_err(|_| dec_err(0, "negative sparse-switch target"))?;
    if pc + 2 > insns.len() || insns[pc] != 0x0200 {
        return Err(dec_err(pc as u32, "invalid sparse-switch payload"));
    }
    let size = insns[pc + 1] as usize;
    let mut pairs = Vec::with_capacity(size);
    let targets_base = pc + 2 + size * 2;
    for i in 0..size {
        let key = u32_from_units(insns, pc + 2 + i * 2)? as i32;
        let rel = u32_from_units(insns, targets_base + i * 2)? as i32;
        pairs.push((key, rel));
    }
    Ok(SparseSwitchPayload { pairs })
}

pub fn decode_fill_array_data(insns: &[u16], target: i32) -> Result<ArrayDataPayload> {
    let pc = usize::try_from(target).map_err(|_| dec_err(0, "negative fill-array-data target"))?;
    if pc + 4 > insns.len() || insns[pc] != 0x0300 {
        return Err(dec_err(pc as u32, "invalid fill-array-data payload"));
    }
    let elem_width = insns[pc + 1];
    let elem_count = u32_from_units(insns, pc + 2)?;
    let total_bytes = (elem_width as usize)
        .checked_mul(elem_count as usize)
        .ok_or_else(|| dec_err(pc as u32, "fill-array-data size overflow"))?;
    let units_needed = (total_bytes + 1) / 2;
    if pc + 4 + units_needed > insns.len() {
        return Err(dec_err(pc as u32, "truncated fill-array-data payload"));
    }
    let mut raw_bytes = Vec::with_capacity(units_needed * 2);
    for &u in &insns[pc + 4..pc + 4 + units_needed] {
        raw_bytes.extend_from_slice(&u.to_le_bytes());
    }
    raw_bytes.truncate(total_bytes);
    Ok(ArrayDataPayload {
        elem_width,
        elem_count,
        raw_bytes,
    })
}

fn decode_35c(insns: &[u16], pc: usize, addr: u32) -> Result<(u32, Vec<u16>)> {
    let u0 = insns[pc];
    let idx = u16_at(insns, pc + 1, addr)? as u32;
    let u2 = u16_at(insns, pc + 2, addr)?;
    let count = ((u0 >> 12) & 0x0F) as usize;
    let g = (u0 >> 8) & 0x0F;
    let regs = [
        u2 & 0x0F,
        (u2 >> 4) & 0x0F,
        (u2 >> 8) & 0x0F,
        (u2 >> 12) & 0x0F,
        g,
    ];
    let mut args = Vec::with_capacity(count.min(5));
    for &r in regs.iter().take(count.min(5)) {
        args.push(r);
    }
    Ok((idx, args))
}

fn decode_3rc(insns: &[u16], pc: usize, addr: u32) -> Result<(u32, Vec<u16>)> {
    let count = (insns[pc] >> 8) as usize;
    let idx = u16_at(insns, pc + 1, addr)? as u32;
    let first = u16_at(insns, pc + 2, addr)?;
    let mut args = Vec::with_capacity(count);
    for i in 0..count {
        args.push(first.wrapping_add(i as u16));
    }
    Ok((idx, args))
}

fn u16_at(insns: &[u16], idx: usize, addr: u32) -> Result<u16> {
    insns
        .get(idx)
        .copied()
        .ok_or_else(|| dec_err(addr, "truncated instruction"))
}

fn u32_from_units(insns: &[u16], idx: usize) -> Result<u32> {
    if idx + 2 > insns.len() {
        return Err(dec_err(idx as u32, "truncated 32-bit operand"));
    }
    Ok((insns[idx] as u32) | ((insns[idx + 1] as u32) << 16))
}

fn u64_from_units(insns: &[u16], idx: usize) -> Result<u64> {
    if idx + 4 > insns.len() {
        return Err(dec_err(idx as u32, "truncated 64-bit operand"));
    }
    let lo = u32_from_units(insns, idx)? as u64;
    let hi = u32_from_units(insns, idx + 2)? as u64;
    Ok(lo | (hi << 32))
}

fn cmp_kind_from_offset(o: u8) -> CmpKind {
    match o {
        0 => CmpKind::Eq,
        1 => CmpKind::Ne,
        2 => CmpKind::Lt,
        3 => CmpKind::Ge,
        4 => CmpKind::Gt,
        _ => CmpKind::Le,
    }
}

fn field_width(o: u8) -> FieldWidth {
    match o {
        0 => FieldWidth::Int,
        1 => FieldWidth::Wide,
        2 => FieldWidth::Object,
        3 => FieldWidth::Boolean,
        4 => FieldWidth::Byte,
        5 => FieldWidth::Char,
        _ => FieldWidth::Short,
    }
}

fn invoke_kind(o: u8) -> InvokeKind {
    match o {
        0 => InvokeKind::Virtual,
        1 => InvokeKind::Super,
        2 => InvokeKind::Direct,
        3 => InvokeKind::Static,
        _ => InvokeKind::Interface,
    }
}

fn unary_op(o: u8) -> UnOp {
    match o {
        0 => UnOp::NegInt,
        1 => UnOp::NotInt,
        2 => UnOp::NegLong,
        3 => UnOp::NotLong,
        4 => UnOp::NegFloat,
        5 => UnOp::NegDouble,
        6 => UnOp::IntToLong,
        7 => UnOp::IntToFloat,
        8 => UnOp::IntToDouble,
        9 => UnOp::LongToInt,
        10 => UnOp::LongToFloat,
        11 => UnOp::LongToDouble,
        12 => UnOp::FloatToInt,
        13 => UnOp::FloatToLong,
        14 => UnOp::FloatToDouble,
        15 => UnOp::DoubleToInt,
        16 => UnOp::DoubleToLong,
        17 => UnOp::DoubleToFloat,
        18 => UnOp::IntToByte,
        19 => UnOp::IntToChar,
        _ => UnOp::IntToShort,
    }
}

fn binary_op(o: u8) -> BinOp {
    match o {
        0 => BinOp::AddInt,
        1 => BinOp::SubInt,
        2 => BinOp::MulInt,
        3 => BinOp::DivInt,
        4 => BinOp::RemInt,
        5 => BinOp::AndInt,
        6 => BinOp::OrInt,
        7 => BinOp::XorInt,
        8 => BinOp::ShlInt,
        9 => BinOp::ShrInt,
        10 => BinOp::UshrInt,
        11 => BinOp::AddLong,
        12 => BinOp::SubLong,
        13 => BinOp::MulLong,
        14 => BinOp::DivLong,
        15 => BinOp::RemLong,
        16 => BinOp::AndLong,
        17 => BinOp::OrLong,
        18 => BinOp::XorLong,
        19 => BinOp::ShlLong,
        20 => BinOp::ShrLong,
        21 => BinOp::UshrLong,
        22 => BinOp::AddFloat,
        23 => BinOp::SubFloat,
        24 => BinOp::MulFloat,
        25 => BinOp::DivFloat,
        26 => BinOp::RemFloat,
        27 => BinOp::AddDouble,
        28 => BinOp::SubDouble,
        29 => BinOp::MulDouble,
        30 => BinOp::DivDouble,
        _ => BinOp::RemDouble,
    }
}

fn lit_bin_op(o: u8) -> LitBinOp {
    match o {
        0 => LitBinOp::Add,
        1 => LitBinOp::Rsub,
        2 => LitBinOp::Mul,
        3 => LitBinOp::Div,
        4 => LitBinOp::Rem,
        5 => LitBinOp::And,
        6 => LitBinOp::Or,
        7 => LitBinOp::Xor,
        8 => LitBinOp::Shl,
        9 => LitBinOp::Shr,
        _ => LitBinOp::Ushr,
    }
}

fn dec_err(offset: u32, msg: impl Into<String>) -> DexError {
    DexError::Decode {
        offset,
        message: msg.into(),
    }
}
