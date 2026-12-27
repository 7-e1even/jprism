//! Error types for pure-Rust DEX parsing and JVM bytecode lowering.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum DexError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("invalid DEX format: {0}")]
    Format(String),

    #[error("DEX index out of range: {0}")]
    IndexOutOfRange(String),

    #[error("Dalvik decode error at unit {offset}: {message}")]
    Decode { offset: u32, message: String },

    #[error("DEX-to-JVM lowering error in {location}: {message}")]
    Lower { location: String, message: String },
}

pub type Result<T> = std::result::Result<T, DexError>;
