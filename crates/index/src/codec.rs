//! Compact, versioned little-endian binary codec for `.jidx` files.

use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use crate::error::{IndexError, Result};
use crate::model::{
    AnnItem, AnnUsage, ClassId, ClassRecord, Csr, FieldId, FieldRecord, Index, MethodId,
    MethodRecord, PackedAnnTarget, PackedCallEdge, PackedFieldRef, SourceEntry, SourceId,
    SourceKind, StrId, StringPool, TypeRef,
};

pub const JIDX_MAGIC: &[u8; 4] = b"JIDX";
pub const JIDX_VERSION: u32 = 1;

impl Index {
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        self.write_to(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::read_from_bytes(&bytes)
    }

    pub fn read_from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut cursor = std::io::Cursor::new(bytes);
        Self::read_from(&mut cursor)
    }

    pub fn write_to<W: Write>(&self, w: &mut W) -> Result<()> {
        w.write_all(JIDX_MAGIC)?;
        write_u32(w, JIDX_VERSION)?;

        // 1. StringPool
        write_u32_vec(w, &self.strings.offsets)?;
        write_u32(w, self.strings.bytes.len() as u32)?;
        w.write_all(&self.strings.bytes)?;

        // 2. Sources
        write_u32(w, self.sources.len() as u32)?;
        for s in &self.sources {
            write_u32(w, s.path.0)?;
            write_u8(w, s.kind as u8)?;
            write_u64(w, s.file_size)?;
        }

        // 3. Classes
        write_u32(w, self.classes.len() as u32)?;
        for c in &self.classes {
            write_u32(w, c.name.0)?;
            write_u32(w, c.super_class.0)?;
            write_u16(w, c.access_flags)?;
            write_u16(w, c.meta_flags)?;
            write_u32(w, c.source_id.0)?;
            write_u32(w, c.entry_path.0)?;
            write_u32(w, c.source_file.0)?;
            write_u16(w, c.major_version)?;
        }

        // 4. Methods
        write_u32(w, self.methods.len() as u32)?;
        for m in &self.methods {
            write_u32(w, m.owner.0)?;
            write_u32(w, m.name.0)?;
            write_u32(w, m.desc.0)?;
            write_u16(w, m.access_flags)?;
            write_u16(w, m.meta_flags)?;
            write_u32(w, m.code_bytes)?;
        }

        // 5. Fields
        write_u32(w, self.fields.len() as u32)?;
        for f in &self.fields {
            write_u32(w, f.owner.0)?;
            write_u32(w, f.name.0)?;
            write_u32(w, f.desc.0)?;
            write_u16(w, f.access_flags)?;
            write_u16(w, f.meta_flags)?;
        }

        // 6. CSRs of u32-wrapped values
        write_csr_u32(w, &self.class_ifaces, |c| c.0)?;
        write_csr_u32(w, &self.class_subclasses, |c| c.0)?;
        write_csr_u32(w, &self.class_implementors, |c| c.0)?;
        write_csr_u32(w, &self.class_methods, |m| m.0)?;
        write_csr_u32(w, &self.class_fields, |f| f.0)?;
        write_csr_u32(w, &self.call_out, |e| e.0)?;
        write_csr_u32(w, &self.call_in, |e| e.0)?;
        write_csr_u32(w, &self.field_refs, |e| e.0)?;

        // 7. Annotation CSRs
        write_csr_ann_item(w, &self.class_anns)?;
        write_csr_ann_item(w, &self.method_anns)?;
        write_csr_ann_item(w, &self.field_anns)?;
        write_u32_vec(w, &self.ann_usages.offsets)?;
        write_u32(w, self.ann_usages.values.len() as u32)?;
        for u in &self.ann_usages.values {
            write_u32(w, u.target.0)?;
            write_u32(w, u.value.0)?;
        }

        // 8. TypeRef CSR
        write_u32_vec(w, &self.type_refs.offsets)?;
        write_u32(w, self.type_refs.values.len() as u32)?;
        for r in &self.type_refs.values {
            write_u32(w, r.method.0)?;
            write_u8(w, r.flags)?;
        }

        Ok(())
    }

    pub fn read_from<R: Read>(r: &mut R) -> Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != JIDX_MAGIC {
            return Err(IndexError::InvalidFormat(format!(
                "bad magic bytes {:?} (expected {:?})",
                magic, JIDX_MAGIC
            )));
        }
        let version = read_u32(r)?;
        if version != JIDX_VERSION {
            return Err(IndexError::UnsupportedVersion(version));
        }

        // 1. StringPool
        let str_offsets = read_u32_vec(r)?;
        let str_bytes_len = read_u32(r)? as usize;
        let mut str_bytes = vec![0u8; str_bytes_len];
        r.read_exact(&mut str_bytes)?;
        if str_offsets.is_empty()
            || *str_offsets.last().unwrap_or(&0) as usize != str_bytes.len()
        {
            return Err(IndexError::InvalidFormat(
                "string pool offsets mismatch".to_string(),
            ));
        }
        let strings = StringPool {
            offsets: str_offsets,
            bytes: str_bytes,
        };

        // 2. Sources
        let src_len = read_u32(r)? as usize;
        let mut sources = Vec::with_capacity(src_len);
        for _ in 0..src_len {
            let path = StrId(read_u32(r)?);
            let kind_raw = read_u8(r)?;
            let kind = SourceKind::from_u8(kind_raw).ok_or_else(|| {
                IndexError::InvalidFormat(format!("invalid source kind {kind_raw}"))
            })?;
            let file_size = read_u64(r)?;
            sources.push(SourceEntry {
                path,
                kind,
                file_size,
            });
        }

        // 3. Classes
        let class_len = read_u32(r)? as usize;
        let mut classes = Vec::with_capacity(class_len);
        for _ in 0..class_len {
            classes.push(ClassRecord {
                name: StrId(read_u32(r)?),
                super_class: ClassId(read_u32(r)?),
                access_flags: read_u16(r)?,
                meta_flags: read_u16(r)?,
                source_id: SourceId(read_u32(r)?),
                entry_path: StrId(read_u32(r)?),
                source_file: StrId(read_u32(r)?),
                major_version: read_u16(r)?,
            });
        }

        // 4. Methods
        let method_len = read_u32(r)? as usize;
        let mut methods = Vec::with_capacity(method_len);
        for _ in 0..method_len {
            methods.push(MethodRecord {
                owner: ClassId(read_u32(r)?),
                name: StrId(read_u32(r)?),
                desc: StrId(read_u32(r)?),
                access_flags: read_u16(r)?,
                meta_flags: read_u16(r)?,
                code_bytes: read_u32(r)?,
            });
        }

        // 5. Fields
        let field_len = read_u32(r)? as usize;
        let mut fields = Vec::with_capacity(field_len);
        for _ in 0..field_len {
            fields.push(FieldRecord {
                owner: ClassId(read_u32(r)?),
                name: StrId(read_u32(r)?),
                desc: StrId(read_u32(r)?),
                access_flags: read_u16(r)?,
                meta_flags: read_u16(r)?,
            });
        }

        // 6. CSRs
        let class_ifaces = read_csr_u32(r, class_len, ClassId)?;
        let class_subclasses = read_csr_u32(r, class_len, ClassId)?;
        let class_implementors = read_csr_u32(r, class_len, ClassId)?;
        let class_methods = read_csr_u32(r, class_len, MethodId)?;
        let class_fields = read_csr_u32(r, class_len, FieldId)?;
        let call_out = read_csr_u32(r, method_len, PackedCallEdge)?;
        let call_in = read_csr_u32(r, method_len, PackedCallEdge)?;
        let field_refs = read_csr_u32(r, field_len, PackedFieldRef)?;

        // 7. Annotation CSRs
        let class_anns = read_csr_ann_item(r, class_len)?;
        let method_anns = read_csr_ann_item(r, method_len)?;
        let field_anns = read_csr_ann_item(r, field_len)?;

        let ann_offsets = read_u32_vec(r)?;
        validate_csr_offsets(&ann_offsets, class_len)?;
        let ann_val_len = read_u32(r)? as usize;
        validate_csr_values(&ann_offsets, ann_val_len)?;
        let mut ann_values = Vec::with_capacity(ann_val_len);
        for _ in 0..ann_val_len {
            ann_values.push(AnnUsage {
                target: PackedAnnTarget(read_u32(r)?),
                value: StrId(read_u32(r)?),
            });
        }
        let ann_usages = Csr {
            offsets: ann_offsets,
            values: ann_values,
        };

        // 8. TypeRef CSR
        let tref_offsets = read_u32_vec(r)?;
        validate_csr_offsets(&tref_offsets, class_len)?;
        let tref_len = read_u32(r)? as usize;
        validate_csr_values(&tref_offsets, tref_len)?;
        let mut tref_values = Vec::with_capacity(tref_len);
        for _ in 0..tref_len {
            tref_values.push(TypeRef {
                method: MethodId(read_u32(r)?),
                flags: read_u8(r)?,
            });
        }
        let type_refs = Csr {
            offsets: tref_offsets,
            values: tref_values,
        };

        Ok(Self {
            strings,
            sources,
            classes,
            methods,
            fields,
            class_ifaces,
            class_subclasses,
            class_implementors,
            class_methods,
            class_fields,
            call_out,
            call_in,
            field_refs,
            class_anns,
            method_anns,
            field_anns,
            ann_usages,
            type_refs,
        })
    }
}

fn validate_csr_offsets(offsets: &[u32], expected_nodes: usize) -> Result<()> {
    if offsets.len() != expected_nodes + 1 {
        return Err(IndexError::InvalidFormat(format!(
            "CSR offset length {} != expected {}",
            offsets.len(),
            expected_nodes + 1
        )));
    }
    Ok(())
}

fn validate_csr_values(offsets: &[u32], values_len: usize) -> Result<()> {
    let last = *offsets.last().unwrap_or(&0) as usize;
    if last != values_len {
        return Err(IndexError::InvalidFormat(format!(
            "CSR final offset {last} != values length {values_len}"
        )));
    }
    Ok(())
}

#[inline]
fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<()> {
    w.write_all(&[v])?;
    Ok(())
}

#[inline]
fn write_u16<W: Write>(w: &mut W, v: u16) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

#[inline]
fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

#[inline]
fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u32_vec<W: Write>(w: &mut W, slice: &[u32]) -> Result<()> {
    write_u32(w, slice.len() as u32)?;
    let mut buf = Vec::with_capacity(slice.len().min(16384) * 4);
    for chunk in slice.chunks(16384) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_csr_u32<W: Write, T: Copy, F: Fn(T) -> u32>(
    w: &mut W,
    csr: &Csr<T>,
    to_u32: F,
) -> Result<()> {
    write_u32_vec(w, &csr.offsets)?;
    write_u32(w, csr.values.len() as u32)?;
    let mut buf = Vec::with_capacity(csr.values.len().min(16384) * 4);
    for chunk in csr.values.chunks(16384) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&to_u32(v).to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

fn write_csr_ann_item<W: Write>(w: &mut W, csr: &Csr<AnnItem>) -> Result<()> {
    write_u32_vec(w, &csr.offsets)?;
    write_u32(w, csr.values.len() as u32)?;
    for item in &csr.values {
        write_u32(w, item.ann_class.0)?;
        write_u32(w, item.value.0)?;
    }
    Ok(())
}

#[inline]
fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_u32_vec<R: Read>(r: &mut R) -> Result<Vec<u32>> {
    let len = read_u32(r)? as usize;
    let mut raw = vec![0u8; len.saturating_mul(4)];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(len);
    for chunk in raw.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn read_csr_u32<R: Read, T, F: Fn(u32) -> T>(
    r: &mut R,
    expected_nodes: usize,
    from_u32: F,
) -> Result<Csr<T>> {
    let offsets = read_u32_vec(r)?;
    validate_csr_offsets(&offsets, expected_nodes)?;
    let raw_vals = read_u32_vec(r)?;
    validate_csr_values(&offsets, raw_vals.len())?;
    let values = raw_vals.into_iter().map(from_u32).collect();
    Ok(Csr { offsets, values })
}

fn read_csr_ann_item<R: Read>(r: &mut R, expected_nodes: usize) -> Result<Csr<AnnItem>> {
    let offsets = read_u32_vec(r)?;
    validate_csr_offsets(&offsets, expected_nodes)?;
    let len = read_u32(r)? as usize;
    validate_csr_values(&offsets, len)?;
    let mut values = Vec::with_capacity(len);
    for _ in 0..len {
        values.push(AnnItem {
            ann_class: ClassId(read_u32(r)?),
            value: StrId(read_u32(r)?),
        });
    }
    Ok(Csr { offsets, values })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rejects_bad_magic_and_version() {
        let err = Index::read_from(&mut Cursor::new(b"NOPE\x01\x00\x00\x00")).unwrap_err();
        assert!(matches!(err, IndexError::InvalidFormat(_)));

        let err2 = Index::read_from(&mut Cursor::new(b"JIDX\x63\x00\x00\x00")).unwrap_err();
        assert!(matches!(err2, IndexError::UnsupportedVersion(99)));
    }
}
