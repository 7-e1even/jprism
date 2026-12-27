use thiserror::Error;

#[derive(Debug, Error)]
pub enum SerialError {
    #[error("invalid stream magic: expected 0xACED, got 0x{0:04X}")]
    InvalidMagic(u16),

    #[error("unsupported stream version: {0}")]
    UnsupportedVersion(u16),

    #[error("unexpected end of stream at offset {offset} (needed {needed}, remaining {remaining})")]
    UnexpectedEof {
        offset: usize,
        needed: usize,
        remaining: usize,
    },

    #[error("unknown typecode 0x{tag:02X} at offset {offset}")]
    UnknownTypeCode { tag: u8, offset: usize },

    #[error("unexpected typecode 0x{tag:02X} at offset {offset} (expected {expected})")]
    UnexpectedTypeCode {
        tag: u8,
        offset: usize,
        expected: &'static str,
    },

    #[error("invalid handle reference 0x{handle:08X} at offset {offset}")]
    InvalidHandle { handle: u32, offset: usize },

    #[error("invalid field typecode 0x{code:02X} at offset {offset}")]
    InvalidFieldType { code: u8, offset: usize },

    #[error("invalid array descriptor '{descriptor}' at offset {offset}")]
    InvalidArrayDescriptor { descriptor: String, offset: usize },

    #[error("negative length {len} at offset {offset}")]
    NegativeLength { len: i32, offset: usize },

    #[error("exceeded safety limit: {0}")]
    LimitExceeded(&'static str),

    #[error("invalid hex data: {0}")]
    InvalidHex(#[from] hex::FromHexError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("encode error: {0}")]
    Encode(String),
}

pub type Result<T> = std::result::Result<T, SerialError>;
