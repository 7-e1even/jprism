use thiserror::Error;

#[derive(Debug, Error)]
pub enum IndexError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("container error: {0}")]
    Container(#[from] jprism_container::ContainerError),

    #[error("classfile error: {0}")]
    ClassFile(#[from] jprism_classfile::error::ClassFileError),

    #[error("invalid .jidx index file: {0}")]
    InvalidFormat(String),

    #[error("unsupported .jidx format version {0} (expected {expected})", expected = crate::codec::JIDX_VERSION)]
    UnsupportedVersion(u32),

    #[error("index capacity limit exceeded: {0}")]
    LimitExceeded(String),

    #[error("archive extraction error: {0}")]
    Extract(String),
}

pub type Result<T> = std::result::Result<T, IndexError>;
