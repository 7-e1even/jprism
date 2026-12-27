use crate::error::{Result, SerialError};
use crate::model::*;

pub fn encode_stream(stream: &Stream) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(&stream.magic.to_be_bytes());
    out.extend_from_slice(&stream.version.to_be_bytes());
    for item in &stream.contents {
        write_content(&mut out, item)?;
    }
    Ok(out)
}

fn wire_string_bytes(s: &WireString) -> Result<Vec<u8>> {
    match s {
        WireString::Text(t) => Ok(encode_mutf8(t)),
        WireString::Raw { raw_hex, .. } => Ok(hex::decode(raw_hex)?),
    }
}

fn write_utf(out: &mut Vec<u8>, s: &WireString) -> Result<()> {
    let bytes = wire_string_bytes(s)?;
    let len = u16::try_from(bytes.len())
        .map_err(|_| SerialError::Encode(format!("UTF string too long ({} bytes)", bytes.len())))?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&bytes);
    Ok(())
}

fn write_long_utf(out: &mut Vec<u8>, s: &WireString) -> Result<()> {
    let bytes = wire_string_bytes(s)?;
    let len = bytes.len() as u64;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&bytes);
    Ok(())
}

fn write_wire_float(out: &mut Vec<u8>, f: &WireFloat) -> Result<()> {
    match f {
        WireFloat::Finite(v) => out.extend_from_slice(&v.to_bits().to_be_bytes()),
        WireFloat::Bits { bits_hex } => {
            let b = hex::decode(bits_hex)?;
            if b.len() != 4 {
                return Err(SerialError::Encode("float bits_hex must be 4 bytes".into()));
            }
            out.extend_from_slice(&b);
        }
    }
    Ok(())
}

fn write_wire_double(out: &mut Vec<u8>, d: &WireDouble) -> Result<()> {
    match d {
        WireDouble::Finite(v) => out.extend_from_slice(&v.to_bits().to_be_bytes()),
        WireDouble::Bits { bits_hex } => {
            let b = hex::decode(bits_hex)?;
            if b.len() != 8 {
                return Err(SerialError::Encode("double bits_hex must be 8 bytes".into()));
            }
            out.extend_from_slice(&b);
        }
    }
    Ok(())
}

fn write_content(out: &mut Vec<u8>, item: &Content) -> Result<()> {
    match item {
        Content::Null => out.push(TC_NULL),
        Content::Reference { handle } => {
            out.push(TC_REFERENCE);
            out.extend_from_slice(&handle.to_be_bytes());
        }
        Content::String { value, .. } => {
            out.push(TC_STRING);
            write_utf(out, value)?;
        }
        Content::LongString { value, .. } => {
            out.push(TC_LONGSTRING);
            write_long_utf(out, value)?;
        }
        Content::ClassDesc(cd) => {
            out.push(TC_CLASSDESC);
            write_class_desc(out, cd)?;
        }
        Content::ProxyClassDesc(pcd) => {
            out.push(TC_PROXYCLASSDESC);
            write_proxy_class_desc(out, pcd)?;
        }
        Content::Object(obj) => {
            out.push(TC_OBJECT);
            write_class_desc_ref(out, &obj.class_desc)?;
            for cd in &obj.class_data {
                for fv in &cd.values {
                    write_value(out, &fv.value)?;
                }
                if let Some(ann) = &cd.annotation {
                    write_annotations(out, ann)?;
                }
                if let Some(raw_hex) = &cd.raw_external_hex {
                    out.extend_from_slice(&hex::decode(raw_hex)?);
                }
            }
        }
        Content::Array(arr) => {
            out.push(TC_ARRAY);
            write_class_desc_ref(out, &arr.class_desc)?;
            match &arr.elements {
                ArrayElements::ByteHex(h) => {
                    let bytes = hex::decode(h)?;
                    out.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                    out.extend_from_slice(&bytes);
                }
                ArrayElements::Char(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for &c in items {
                        out.extend_from_slice(&c.to_be_bytes());
                    }
                }
                ArrayElements::Double(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for d in items {
                        write_wire_double(out, d)?;
                    }
                }
                ArrayElements::Float(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for f in items {
                        write_wire_float(out, f)?;
                    }
                }
                ArrayElements::Int(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for &v in items {
                        out.extend_from_slice(&v.to_be_bytes());
                    }
                }
                ArrayElements::Long(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for &v in items {
                        out.extend_from_slice(&v.to_be_bytes());
                    }
                }
                ArrayElements::Short(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for &v in items {
                        out.extend_from_slice(&v.to_be_bytes());
                    }
                }
                ArrayElements::Boolean(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for &b in items {
                        out.push(u8::from(b));
                    }
                }
                ArrayElements::Object(items) => {
                    out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                    for item in items {
                        write_content(out, item)?;
                    }
                }
            }
        }
        Content::Class { class_desc, .. } => {
            out.push(TC_CLASS);
            write_class_desc_ref(out, class_desc)?;
        }
        Content::Enum {
            class_desc,
            constant_name,
            ..
        } => {
            out.push(TC_ENUM);
            write_class_desc_ref(out, class_desc)?;
            write_content(out, constant_name)?;
        }
        Content::BlockData { hex: h } => {
            let bytes = hex::decode(h)?;
            let len = u8::try_from(bytes.len()).map_err(|_| {
                SerialError::Encode(format!(
                    "block_data exceeds 255 bytes ({}); use block_data_long",
                    bytes.len()
                ))
            })?;
            out.push(TC_BLOCKDATA);
            out.push(len);
            out.extend_from_slice(&bytes);
        }
        Content::BlockDataLong { hex: h } => {
            let bytes = hex::decode(h)?;
            let len = i32::try_from(bytes.len())
                .map_err(|_| SerialError::Encode("block_data_long exceeds i32::MAX".into()))?;
            out.push(TC_BLOCKDATALONG);
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(&bytes);
        }
        Content::Reset => out.push(TC_RESET),
        Content::Exception { exception } => {
            out.push(TC_EXCEPTION);
            write_content(out, exception)?;
        }
    }
    Ok(())
}

fn write_class_desc_ref(out: &mut Vec<u8>, r: &ClassDescRef) -> Result<()> {
    match r {
        ClassDescRef::Null => out.push(TC_NULL),
        ClassDescRef::Reference { handle } => {
            out.push(TC_REFERENCE);
            out.extend_from_slice(&handle.to_be_bytes());
        }
        ClassDescRef::ClassDesc(cd) => {
            out.push(TC_CLASSDESC);
            write_class_desc(out, cd)?;
        }
        ClassDescRef::ProxyClassDesc(pcd) => {
            out.push(TC_PROXYCLASSDESC);
            write_proxy_class_desc(out, pcd)?;
        }
    }
    Ok(())
}

fn write_class_desc(out: &mut Vec<u8>, cd: &ClassDesc) -> Result<()> {
    write_utf(out, &cd.name)?;
    out.extend_from_slice(&cd.serial_version_uid.to_be_bytes());
    out.push(cd.flags);
    let field_count = u16::try_from(cd.fields.len())
        .map_err(|_| SerialError::Encode("too many fields in class_desc".into()))?;
    out.extend_from_slice(&field_count.to_be_bytes());
    for f in &cd.fields {
        let code = f
            .type_code
            .as_bytes()
            .first()
            .copied()
            .ok_or_else(|| SerialError::Encode("empty field type_code".into()))?;
        out.push(code);
        write_utf(out, &f.name)?;
        if matches!(code, b'L' | b'[') {
            let cn = f
                .class_name
                .as_deref()
                .ok_or_else(|| SerialError::Encode("object field missing class_name".into()))?;
            write_content(out, cn)?;
        }
    }
    write_annotations(out, &cd.class_annotation)?;
    write_class_desc_ref(out, &cd.super_class)?;
    Ok(())
}

fn write_proxy_class_desc(out: &mut Vec<u8>, pcd: &ProxyClassDesc) -> Result<()> {
    let count = i32::try_from(pcd.interfaces.len())
        .map_err(|_| SerialError::Encode("too many proxy interfaces".into()))?;
    out.extend_from_slice(&count.to_be_bytes());
    for iface in &pcd.interfaces {
        write_utf(out, iface)?;
    }
    write_annotations(out, &pcd.class_annotation)?;
    write_class_desc_ref(out, &pcd.super_class)?;
    Ok(())
}

fn write_annotations(out: &mut Vec<u8>, items: &[Content]) -> Result<()> {
    for item in items {
        write_content(out, item)?;
    }
    out.push(TC_ENDBLOCKDATA);
    Ok(())
}

fn write_value(out: &mut Vec<u8>, val: &Value) -> Result<()> {
    match val {
        Value::Byte(v) => out.push(*v as u8),
        Value::Char(v) => out.extend_from_slice(&v.to_be_bytes()),
        Value::Double(v) => write_wire_double(out, v)?,
        Value::Float(v) => write_wire_float(out, v)?,
        Value::Int(v) => out.extend_from_slice(&v.to_be_bytes()),
        Value::Long(v) => out.extend_from_slice(&v.to_be_bytes()),
        Value::Short(v) => out.extend_from_slice(&v.to_be_bytes()),
        Value::Boolean(v) => out.push(u8::from(*v)),
        Value::Object(c) => write_content(out, c)?,
    }
    Ok(())
}
