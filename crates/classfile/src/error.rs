use thiserror::Error;

#[derive(Debug, Error)]
pub enum ClassFileError {
    #[error("invalid classfile magic: expected 0xCAFEBABE, got 0x{0:08X}")]
    InvalidMagic(u32),

    #[error("unexpected end of input at offset {offset} (needed {needed} bytes, remaining {remaining})")]
    UnexpectedEof {
        offset: usize,
        needed: usize,
        remaining: usize,
    },

    #[error("unknown constant pool tag {tag} at index {index} (offset {offset})")]
    UnknownCpTag {
        tag: u8,
        index: u16,
        offset: usize,
    },

    #[error("invalid constant pool index {index} (pool size {pool_len})")]
    InvalidCpIndex { index: u16, pool_len: usize },

    #[error("constant pool index {index} has unexpected entry kind (expected {expected})")]
    UnexpectedCpKind { index: u16, expected: &'static str },

    #[error("malformed attribute '{name}' at offset {offset}: {detail}")]
    MalformedAttribute {
        name: String,
        offset: usize,
        detail: &'static str,
    },

    #[error("invalid annotation element value tag 0x{tag:02X} at offset {offset}")]
    InvalidAnnotationTag { tag: u8, offset: usize },

    #[error("exceeded maximum recursion depth ({limit}) at offset {offset}")]
    RecursionLimit { limit: usize, offset: usize },
}

pub type Result<T> = std::result::Result<T, ClassFileError>;
