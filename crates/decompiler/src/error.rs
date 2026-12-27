use jprism_classfile::error::ClassFileError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DecompileError {
    #[error("classfile error: {0}")]
    ClassFile(#[from] ClassFileError),

    #[error("invalid JVM descriptor '{0}'")]
    InvalidDescriptor(String),

    #[error("bytecode lifting failed in {method} at pc {pc}: {detail}")]
    LiftError {
        method: String,
        pc: u32,
        detail: String,
    },

    #[error("unsupported construct in {method}: {detail}")]
    Unsupported { method: String, detail: String },
}

pub type Result<T> = std::result::Result<T, DecompileError>;
