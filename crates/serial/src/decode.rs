use crate::error::{Result, SerialError};
use crate::model::*;

const MAX_DEPTH: usize = 256;
const MAX_ELEMENTS: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
enum HandleEntry {
    ClassDesc(ResolvedClassDesc),
    ProxyClassDesc { super_handle: Option<u32> },
    Other,
}

#[derive(Debug, Clone)]
struct ResolvedClassDesc {
    name: String,
    flags: u8,
    fields: Vec<(u8, String)>,
    super_handle: Option<u32>,
}

struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    handles: Vec<HandleEntry>,
}

pub fn decode_stream(bytes: &[u8]) -> Result<Stream> {
    let mut d = Decoder {
        data: bytes,
        pos: 0,
        handles: Vec::new(),
    };
    let magic = d.read_u16()?;
    if magic != STREAM_MAGIC {
        return Err(SerialError::InvalidMagic(magic));
    }
    let version = d.read_u16()?;
    if version != STREAM_VERSION {
        return Err(SerialError::UnsupportedVersion(version));
    }
    let mut contents = Vec::new();
    while d.pos < d.data.len() {
        contents.push(d.read_content(0)?);
    }
    Ok(Stream {
        magic,
        version,
        contents,
    })
}

impl<'a> Decoder<'a> {
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(SerialError::UnexpectedEof {
                offset: self.pos,
                needed: len,
                remaining: self.remaining(),
            })?;
        if end > self.data.len() {
            return Err(SerialError::UnexpectedEof {
                offset: self.pos,
                needed: len,
                remaining: self.remaining(),
            });
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn peek_u8(&self) -> Result<u8> {
        self.data
            .get(self.pos)
            .copied()
            .ok_or(SerialError::UnexpectedEof {
                offset: self.pos,
                needed: 1,
                remaining: 0,
            })
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_slice(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_slice(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        Ok(self.read_u16()? as i16)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_slice(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        Ok(self.read_u32()? as i32)
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_slice(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        Ok(self.read_u64()? as i64)
    }

    fn read_wire_float(&mut self) -> Result<WireFloat> {
        let bits = self.read_u32()?;
        let f = f32::from_bits(bits);
        if f.is_finite() && f.to_bits() == bits {
            Ok(WireFloat::Finite(f))
        } else {
            Ok(WireFloat::Bits {
                bits_hex: format!("{bits:08x}"),
            })
        }
    }

    fn read_wire_double(&mut self) -> Result<WireDouble> {
        let bits = self.read_u64()?;
        let d = f64::from_bits(bits);
        if d.is_finite() && d.to_bits() == bits {
            Ok(WireDouble::Finite(d))
        } else {
            Ok(WireDouble::Bits {
                bits_hex: format!("{bits:016x}"),
            })
        }
    }

    fn read_utf(&mut self) -> Result<WireString> {
        let len = self.read_u16()? as usize;
        let bytes = self.read_slice(len)?;
        Ok(decode_mutf8_lossless(bytes))
    }

    fn read_long_utf(&mut self) -> Result<WireString> {
        let len = self.read_u64()?;
        let len_usize = usize::try_from(len)
            .map_err(|_| SerialError::LimitExceeded("long string exceeds platform usize"))?;
        let bytes = self.read_slice(len_usize)?;
        Ok(decode_mutf8_lossless(bytes))
    }

    fn assign_handle(&mut self, entry: HandleEntry) -> u32 {
        let handle = BASE_WIRE_HANDLE + self.handles.len() as u32;
        self.handles.push(entry);
        handle
    }

    fn update_handle(&mut self, handle: u32, entry: HandleEntry) {
        if let Some(idx) = handle.checked_sub(BASE_WIRE_HANDLE) {
            if let Some(slot) = self.handles.get_mut(idx as usize) {
                *slot = entry;
            }
        }
    }

    fn get_handle(&self, handle: u32, offset: usize) -> Result<&HandleEntry> {
        let idx = handle
            .checked_sub(BASE_WIRE_HANDLE)
            .ok_or(SerialError::InvalidHandle { handle, offset })?;
        self.handles
            .get(idx as usize)
            .ok_or(SerialError::InvalidHandle { handle, offset })
    }

    fn read_content(&mut self, depth: usize) -> Result<Content> {
        if depth > MAX_DEPTH {
            return Err(SerialError::LimitExceeded("maximum nesting depth exceeded"));
        }
        let offset = self.pos;
        let tag = self.read_u8()?;
        match tag {
            TC_NULL => Ok(Content::Null),
            TC_REFERENCE => {
                let handle = self.read_u32()?;
                let _ = self.get_handle(handle, offset)?;
                Ok(Content::Reference { handle })
            }
            TC_STRING => {
                let value = self.read_utf()?;
                let handle = self.assign_handle(HandleEntry::Other);
                Ok(Content::String {
                    handle: Some(handle),
                    value,
                })
            }
            TC_LONGSTRING => {
                let value = self.read_long_utf()?;
                let handle = self.assign_handle(HandleEntry::Other);
                Ok(Content::LongString {
                    handle: Some(handle),
                    value,
                })
            }
            TC_CLASSDESC => Ok(Content::ClassDesc(self.read_non_proxy_class_desc(depth + 1)?.0)),
            TC_PROXYCLASSDESC => Ok(Content::ProxyClassDesc(
                self.read_proxy_class_desc(depth + 1)?.0,
            )),
            TC_OBJECT => Ok(Content::Object(self.read_object(depth + 1)?)),
            TC_ARRAY => Ok(Content::Array(self.read_array(depth + 1)?)),
            TC_CLASS => {
                let (cd, _) = self.read_class_desc_ref(depth + 1)?;
                let handle = self.assign_handle(HandleEntry::Other);
                Ok(Content::Class {
                    handle: Some(handle),
                    class_desc: Box::new(cd),
                })
            }
            TC_ENUM => {
                let (cd, _) = self.read_class_desc_ref(depth + 1)?;
                let handle = self.assign_handle(HandleEntry::Other);
                let constant_name = self.read_string_content(depth + 1)?;
                Ok(Content::Enum {
                    handle: Some(handle),
                    class_desc: Box::new(cd),
                    constant_name: Box::new(constant_name),
                })
            }
            TC_BLOCKDATA => {
                let len = self.read_u8()? as usize;
                let data = self.read_slice(len)?;
                Ok(Content::BlockData {
                    hex: hex::encode(data),
                })
            }
            TC_BLOCKDATALONG => {
                let len = self.read_i32()?;
                if len < 0 {
                    return Err(SerialError::NegativeLength { len, offset });
                }
                let data = self.read_slice(len as usize)?;
                Ok(Content::BlockDataLong {
                    hex: hex::encode(data),
                })
            }
            TC_RESET => {
                self.handles.clear();
                Ok(Content::Reset)
            }
            TC_EXCEPTION => {
                self.handles.clear();
                let ex = self.read_content(depth + 1)?;
                self.handles.clear();
                Ok(Content::Exception {
                    exception: Box::new(ex),
                })
            }
            _ => Err(SerialError::UnknownTypeCode { tag, offset }),
        }
    }

    fn read_string_content(&mut self, depth: usize) -> Result<Content> {
        let offset = self.pos;
        let tag = self.peek_u8()?;
        match tag {
            TC_STRING | TC_LONGSTRING | TC_REFERENCE | TC_NULL => self.read_content(depth),
            _ => Err(SerialError::UnexpectedTypeCode {
                tag,
                offset,
                expected: "TC_STRING/TC_LONGSTRING/TC_REFERENCE/TC_NULL",
            }),
        }
    }

    fn read_class_desc_ref(&mut self, depth: usize) -> Result<(ClassDescRef, Option<u32>)> {
        if depth > MAX_DEPTH {
            return Err(SerialError::LimitExceeded("maximum classdesc depth exceeded"));
        }
        let offset = self.pos;
        let tag = self.read_u8()?;
        match tag {
            TC_NULL => Ok((ClassDescRef::Null, None)),
            TC_REFERENCE => {
                let handle = self.read_u32()?;
                let _ = self.get_handle(handle, offset)?;
                Ok((ClassDescRef::Reference { handle }, Some(handle)))
            }
            TC_CLASSDESC => {
                let (cd, handle) = self.read_non_proxy_class_desc(depth + 1)?;
                Ok((ClassDescRef::ClassDesc(cd), Some(handle)))
            }
            TC_PROXYCLASSDESC => {
                let (pcd, handle) = self.read_proxy_class_desc(depth + 1)?;
                Ok((ClassDescRef::ProxyClassDesc(pcd), Some(handle)))
            }
            _ => Err(SerialError::UnexpectedTypeCode {
                tag,
                offset,
                expected: "TC_NULL/TC_REFERENCE/TC_CLASSDESC/TC_PROXYCLASSDESC",
            }),
        }
    }

    fn read_non_proxy_class_desc(&mut self, depth: usize) -> Result<(ClassDesc, u32)> {
        let name = self.read_utf()?;
        let serial_version_uid = self.read_i64()?;
        let handle = self.assign_handle(HandleEntry::Other);
        let flags = self.read_u8()?;
        let field_count = self.read_u16()? as usize;

        let mut fields = Vec::with_capacity(field_count.min(256));
        let mut resolved_fields = Vec::with_capacity(field_count.min(256));
        for _ in 0..field_count {
            let f_offset = self.pos;
            let code = self.read_u8()?;
            let fname = self.read_utf()?;
            let class_name = match code {
                b'B' | b'C' | b'D' | b'F' | b'I' | b'J' | b'S' | b'Z' => None,
                b'[' | b'L' => Some(Box::new(self.read_string_content(depth + 1)?)),
                _ => {
                    return Err(SerialError::InvalidFieldType {
                        code,
                        offset: f_offset,
                    });
                }
            };
            resolved_fields.push((code, fname.as_lossy_str().to_string()));
            fields.push(FieldDesc {
                type_code: (code as char).to_string(),
                name: fname,
                class_name,
            });
        }

        let class_annotation = self.read_annotations(depth + 1)?;
        let (super_class, super_handle) = self.read_class_desc_ref(depth + 1)?;

        self.update_handle(
            handle,
            HandleEntry::ClassDesc(ResolvedClassDesc {
                name: name.as_lossy_str().to_string(),
                flags,
                fields: resolved_fields,
                super_handle,
            }),
        );

        Ok((
            ClassDesc {
                handle: Some(handle),
                name,
                serial_version_uid,
                flags,
                fields,
                class_annotation,
                super_class: Box::new(super_class),
            },
            handle,
        ))
    }

    fn read_proxy_class_desc(&mut self, depth: usize) -> Result<(ProxyClassDesc, u32)> {
        let handle = self.assign_handle(HandleEntry::Other);
        let offset = self.pos;
        let count = self.read_i32()?;
        if count < 0 || count as usize > MAX_ELEMENTS {
            return Err(SerialError::NegativeLength { len: count, offset });
        }
        let mut interfaces = Vec::with_capacity((count as usize).min(256));
        for _ in 0..count {
            interfaces.push(self.read_utf()?);
        }
        let class_annotation = self.read_annotations(depth + 1)?;
        let (super_class, super_handle) = self.read_class_desc_ref(depth + 1)?;
        self.update_handle(handle, HandleEntry::ProxyClassDesc { super_handle });
        Ok((
            ProxyClassDesc {
                handle: Some(handle),
                interfaces,
                class_annotation,
                super_class: Box::new(super_class),
            },
            handle,
        ))
    }

    fn read_annotations(&mut self, depth: usize) -> Result<Vec<Content>> {
        let mut items = Vec::new();
        loop {
            let tag = self.peek_u8()?;
            if tag == TC_ENDBLOCKDATA {
                self.pos += 1;
                break;
            }
            items.push(self.read_content(depth + 1)?);
        }
        Ok(items)
    }

    fn collect_hierarchy(&self, leaf_handle: Option<u32>, offset: usize) -> Result<Vec<ResolvedClassDesc>> {
        let mut chain = Vec::new();
        let mut cur = leaf_handle;
        let mut hops = 0usize;
        while let Some(h) = cur {
            hops += 1;
            if hops > MAX_DEPTH {
                return Err(SerialError::LimitExceeded("cyclic class descriptor hierarchy"));
            }
            match self.get_handle(h, offset)? {
                HandleEntry::ClassDesc(cd) => {
                    chain.push(cd.clone());
                    cur = cd.super_handle;
                }
                HandleEntry::ProxyClassDesc { super_handle } => {
                    cur = *super_handle;
                }
                HandleEntry::Other => {
                    return Err(SerialError::InvalidHandle { handle: h, offset });
                }
            }
        }
        chain.reverse();
        Ok(chain)
    }

    fn read_object(&mut self, depth: usize) -> Result<SerializedObject> {
        let offset = self.pos;
        let (class_desc, cd_handle) = self.read_class_desc_ref(depth + 1)?;
        let handle = self.assign_handle(HandleEntry::Other);
        let hierarchy = self.collect_hierarchy(cd_handle, offset)?;

        let mut class_data = Vec::with_capacity(hierarchy.len());
        for desc in hierarchy {
            let is_serial = (desc.flags & SC_SERIALIZABLE) != 0;
            let is_ext = (desc.flags & SC_EXTERNALIZABLE) != 0;
            let has_write_method = (desc.flags & SC_WRITE_METHOD) != 0;
            let has_block_data = (desc.flags & SC_BLOCK_DATA) != 0;

            if is_serial {
                let mut values = Vec::with_capacity(desc.fields.len());
                for (code, fname) in &desc.fields {
                    let val = self.read_field_value(*code, depth + 1)?;
                    values.push(FieldValue {
                        name: fname.clone(),
                        value: val,
                    });
                }
                let annotation = if has_write_method {
                    Some(self.read_annotations(depth + 1)?)
                } else {
                    None
                };
                class_data.push(ClassData {
                    class_name: desc.name,
                    values,
                    annotation,
                    raw_external_hex: None,
                });
            } else if is_ext {
                if has_block_data {
                    let annotation = Some(self.read_annotations(depth + 1)?);
                    class_data.push(ClassData {
                        class_name: desc.name,
                        values: Vec::new(),
                        annotation,
                        raw_external_hex: None,
                    });
                } else {
                    // PROTOCOL_VERSION_1 unframed externalContents: preserve remaining bytes verbatim.
                    let rest = self.read_slice(self.remaining())?;
                    class_data.push(ClassData {
                        class_name: desc.name,
                        values: Vec::new(),
                        annotation: None,
                        raw_external_hex: Some(hex::encode(rest)),
                    });
                }
            }
        }

        Ok(SerializedObject {
            handle: Some(handle),
            class_desc: Box::new(class_desc),
            class_data,
        })
    }

    fn read_field_value(&mut self, code: u8, depth: usize) -> Result<Value> {
        let offset = self.pos;
        match code {
            b'B' => Ok(Value::Byte(self.read_i8()?)),
            b'C' => Ok(Value::Char(self.read_u16()?)),
            b'D' => Ok(Value::Double(self.read_wire_double()?)),
            b'F' => Ok(Value::Float(self.read_wire_float()?)),
            b'I' => Ok(Value::Int(self.read_i32()?)),
            b'J' => Ok(Value::Long(self.read_i64()?)),
            b'S' => Ok(Value::Short(self.read_i16()?)),
            b'Z' => Ok(Value::Boolean(self.read_u8()? != 0)),
            b'[' | b'L' => Ok(Value::Object(self.read_content(depth + 1)?)),
            _ => Err(SerialError::InvalidFieldType { code, offset }),
        }
    }

    fn read_array(&mut self, depth: usize) -> Result<SerializedArray> {
        let offset = self.pos;
        let (class_desc, cd_handle) = self.read_class_desc_ref(depth + 1)?;
        let handle = self.assign_handle(HandleEntry::Other);

        let desc_name = match cd_handle {
            Some(h) => match self.get_handle(h, offset)? {
                HandleEntry::ClassDesc(cd) => cd.name.clone(),
                _ => {
                    return Err(SerialError::InvalidArrayDescriptor {
                        descriptor: "<non-classdesc>".to_string(),
                        offset,
                    });
                }
            },
            None => {
                return Err(SerialError::InvalidArrayDescriptor {
                    descriptor: "<null>".to_string(),
                    offset,
                });
            }
        };

        let len = self.read_i32()?;
        if len < 0 || len as usize > MAX_ELEMENTS {
            return Err(SerialError::NegativeLength { len, offset });
        }
        let n = len as usize;
        let elem_code = desc_name
            .as_bytes()
            .get(1)
            .copied()
            .filter(|_| desc_name.starts_with('['))
            .ok_or_else(|| SerialError::InvalidArrayDescriptor {
                descriptor: desc_name.clone(),
                offset,
            })?;

        let elements = match elem_code {
            b'B' => {
                let bytes = self.read_slice(n)?;
                ArrayElements::ByteHex(hex::encode(bytes))
            }
            b'C' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_u16()?);
                }
                ArrayElements::Char(v)
            }
            b'D' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_wire_double()?);
                }
                ArrayElements::Double(v)
            }
            b'F' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_wire_float()?);
                }
                ArrayElements::Float(v)
            }
            b'I' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_i32()?);
                }
                ArrayElements::Int(v)
            }
            b'J' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_i64()?);
                }
                ArrayElements::Long(v)
            }
            b'S' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_i16()?);
                }
                ArrayElements::Short(v)
            }
            b'Z' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_u8()? != 0);
                }
                ArrayElements::Boolean(v)
            }
            b'L' | b'[' => {
                let mut v = Vec::with_capacity(n.min(4096));
                for _ in 0..n {
                    v.push(self.read_content(depth + 1)?);
                }
                ArrayElements::Object(v)
            }
            _ => {
                return Err(SerialError::InvalidArrayDescriptor {
                    descriptor: desc_name,
                    offset,
                });
            }
        };

        Ok(SerializedArray {
            handle: Some(handle),
            class_desc: Box::new(class_desc),
            elements,
        })
    }
}
