//! Byte-faithful Java Object Serialization Stream (`ObjectStream`) decoder, encoder,
//! and JSON converter.

pub mod decode;
pub mod encode;
pub mod error;
pub mod model;

pub use decode::decode_stream;
pub use encode::encode_stream;
pub use error::{Result, SerialError};
pub use model::*;

/// Convert raw Java serialized bytes directly into pretty-printed JSON.
pub fn to_json_pretty(bytes: &[u8]) -> Result<String> {
    let stream = decode_stream(bytes)?;
    Ok(serde_json::to_string_pretty(&stream)?)
}

/// Parse JSON back into byte-faithful Java serialized bytes.
pub fn from_json(json: &str) -> Result<Vec<u8>> {
    let stream: Stream = serde_json::from_str(json)?;
    encode_stream(&stream)
}
