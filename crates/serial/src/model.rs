use serde::{Deserialize, Serialize};

pub const STREAM_MAGIC: u16 = 0xACED;
pub const STREAM_VERSION: u16 = 0x0005;
pub const BASE_WIRE_HANDLE: u32 = 0x007E_0000;

pub const TC_NULL: u8 = 0x70;
pub const TC_REFERENCE: u8 = 0x71;
pub const TC_CLASSDESC: u8 = 0x72;
pub const TC_OBJECT: u8 = 0x73;
pub const TC_STRING: u8 = 0x74;
pub const TC_ARRAY: u8 = 0x75;
pub const TC_CLASS: u8 = 0x76;
pub const TC_BLOCKDATA: u8 = 0x77;
pub const TC_ENDBLOCKDATA: u8 = 0x78;
pub const TC_RESET: u8 = 0x79;
pub const TC_BLOCKDATALONG: u8 = 0x7A;
pub const TC_EXCEPTION: u8 = 0x7B;
pub const TC_LONGSTRING: u8 = 0x7C;
pub const TC_PROXYCLASSDESC: u8 = 0x7D;
pub const TC_ENUM: u8 = 0x7E;

pub const SC_WRITE_METHOD: u8 = 0x01;
pub const SC_SERIALIZABLE: u8 = 0x02;
pub const SC_EXTERNALIZABLE: u8 = 0x04;
pub const SC_BLOCK_DATA: u8 = 0x08;
pub const SC_ENUM: u8 = 0x10;

/// Top-level Java ObjectStream wire representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stream {
    pub magic: u16,
    pub version: u16,
    pub contents: Vec<Content>,
}

/// Lossless MUTF-8 wire string.
///
/// Uses plain UTF-8 `value` when round-trip lossless, and falls back to `raw_hex`
/// when non-standard surrogates or raw MUTF-8 sequences must be preserved byte-for-byte.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireString {
    Text(String),
    Raw {
        text: String,
        raw_hex: String,
    },
}

impl WireString {
    pub fn as_lossy_str(&self) -> &str {
        match self {
            Self::Text(s) => s.as_str(),
            Self::Raw { text, .. } => text.as_str(),
        }
    }
}

/// Lossless f32 value (handles NaN/Inf bit patterns cleanly in RFC 8259 JSON).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireFloat {
    Finite(f32),
    Bits { bits_hex: String },
}

/// Lossless f64 value (handles NaN/Inf bit patterns cleanly in RFC 8259 JSON).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum WireDouble {
    Finite(f64),
    Bits { bits_hex: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Content {
    Null,
    Reference {
        handle: u32,
    },
    String {
        #[serde(skip_serializing_if = "Option::is_none")]
        handle: Option<u32>,
        value: WireString,
    },
    LongString {
        #[serde(skip_serializing_if = "Option::is_none")]
        handle: Option<u32>,
        value: WireString,
    },
    ClassDesc(ClassDesc),
    ProxyClassDesc(ProxyClassDesc),
    Object(SerializedObject),
    Array(SerializedArray),
    Class {
        #[serde(skip_serializing_if = "Option::is_none")]
        handle: Option<u32>,
        class_desc: Box<ClassDescRef>,
    },
    Enum {
        #[serde(skip_serializing_if = "Option::is_none")]
        handle: Option<u32>,
        class_desc: Box<ClassDescRef>,
        constant_name: Box<Content>,
    },
    BlockData {
        hex: String,
    },
    BlockDataLong {
        hex: String,
    },
    Reset,
    Exception {
        exception: Box<Content>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClassDescRef {
    Null,
    Reference { handle: u32 },
    ClassDesc(ClassDesc),
    ProxyClassDesc(ProxyClassDesc),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassDesc {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handle: Option<u32>,
    pub name: WireString,
    pub serial_version_uid: i64,
    pub flags: u8,
    pub fields: Vec<FieldDesc>,
    pub class_annotation: Vec<Content>,
    pub super_class: Box<ClassDescRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProxyClassDesc {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handle: Option<u32>,
    pub interfaces: Vec<WireString>,
    pub class_annotation: Vec<Content>,
    pub super_class: Box<ClassDescRef>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDesc {
    pub type_code: String,
    pub name: WireString,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_name: Option<Box<Content>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedObject {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handle: Option<u32>,
    pub class_desc: Box<ClassDescRef>,
    pub class_data: Vec<ClassData>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassData {
    pub class_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub values: Vec<FieldValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotation: Option<Vec<Content>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_external_hex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldValue {
    pub name: String,
    pub value: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "val", rename_all = "snake_case")]
pub enum Value {
    Byte(i8),
    Char(u16),
    Double(WireDouble),
    Float(WireFloat),
    Int(i32),
    Long(i64),
    Short(i16),
    Boolean(bool),
    Object(Content),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SerializedArray {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handle: Option<u32>,
    pub class_desc: Box<ClassDescRef>,
    pub elements: ArrayElements,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "elem_kind", content = "items", rename_all = "snake_case")]
pub enum ArrayElements {
    ByteHex(String),
    Char(Vec<u16>),
    Double(Vec<WireDouble>),
    Float(Vec<WireFloat>),
    Int(Vec<i32>),
    Long(Vec<i64>),
    Short(Vec<i16>),
    Boolean(Vec<bool>),
    Object(Vec<Content>),
}

/// Convert UTF-8 string into JVM Modified UTF-8 bytes.
pub fn encode_mutf8(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let code = ch as u32;
        if code == 0 {
            out.push(0xC0);
            out.push(0x80);
        } else if code <= 0x7F {
            out.push(code as u8);
        } else if code <= 0x7FF {
            out.push((0xC0 | ((code >> 6) & 0x1F)) as u8);
            out.push((0x80 | (code & 0x3F)) as u8);
        } else if code <= 0xFFFF {
            out.push((0xE0 | ((code >> 12) & 0x0F)) as u8);
            out.push((0x80 | ((code >> 6) & 0x3F)) as u8);
            out.push((0x80 | (code & 0x3F)) as u8);
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                let u = *unit as u32;
                out.push((0xE0 | ((u >> 12) & 0x0F)) as u8);
                out.push((0x80 | ((u >> 6) & 0x3F)) as u8);
                out.push((0x80 | (u & 0x3F)) as u8);
            }
        }
    }
    out
}

/// Decode JVM Modified UTF-8 bytes into a lossless `WireString`.
pub fn decode_mutf8_lossless(bytes: &[u8]) -> WireString {
    if bytes.iter().all(|&b| (0x01..=0x7F).contains(&b)) {
        // SAFETY: pure 0x01..=0x7F ASCII is valid UTF-8 and round-trips identically in MUTF-8.
        let s = unsafe { std::str::from_utf8_unchecked(bytes) };
        return WireString::Text(s.to_string());
    }
    let mut utf16 = Vec::with_capacity(bytes.len());
    let mut i = 0;
    let mut clean = true;
    while i < bytes.len() {
        let b0 = bytes[i];
        if (0x01..=0x7F).contains(&b0) {
            utf16.push(b0 as u16);
            i += 1;
        } else if (b0 & 0xE0) == 0xC0 && i + 1 < bytes.len() {
            let b1 = bytes[i + 1];
            utf16.push((((b0 & 0x1F) as u16) << 6) | ((b1 & 0x3F) as u16));
            i += 2;
        } else if (b0 & 0xF0) == 0xE0 && i + 2 < bytes.len() {
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            utf16.push(
                (((b0 & 0x0F) as u16) << 12)
                    | (((b1 & 0x3F) as u16) << 6)
                    | ((b2 & 0x3F) as u16),
            );
            i += 3;
        } else {
            clean = false;
            utf16.push(0xFFFD);
            i += 1;
        }
    }

    if clean {
        if let Ok(text) = String::from_utf16(&utf16) {
            if encode_mutf8(&text) == bytes {
                return WireString::Text(text);
            }
            return WireString::Raw {
                text,
                raw_hex: hex::encode(bytes),
            };
        }
    }
    WireString::Raw {
        text: String::from_utf16_lossy(&utf16),
        raw_hex: hex::encode(bytes),
    }
}
