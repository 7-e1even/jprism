//! Pure-Rust bounds-checked binary parser for Android DEX 035–041 files.

use std::collections::HashMap;

use crate::error::{DexError, Result};
use crate::format::{
    AnnotationItem, CallSiteItem, CatchHandler, ClassAnnotations, ClassDef, CodeItem, DebugInfo,
    DexFile, DexHeader, EncodedAnnotation, EncodedField, EncodedMethod, EncodedValue, FieldId,
    MethodHandleItem, MethodId, ProtoId, TryItem,
};

const ENDIAN_CONSTANT: u32 = 0x1234_5678;
const REVERSE_ENDIAN_CONSTANT: u32 = 0x7856_3412;
const NO_INDEX: u32 = 0xFFFF_FFFF;

const MAP_CALL_SITE_ID_ITEM: u16 = 0x0007;
const MAP_METHOD_HANDLE_ITEM: u16 = 0x0008;

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    le: bool,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], pos: usize, le: bool) -> Result<Self> {
        if pos > data.len() {
            return Err(DexError::Format(format!(
                "offset 0x{pos:x} out of range (len 0x{:x})",
                data.len()
            )));
        }
        Ok(Self { data, pos, le })
    }

    fn read_u8(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(DexError::Format("unexpected EOF reading u8".into()));
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_u16(&mut self) -> Result<u16> {
        if self.pos + 2 > self.data.len() {
            return Err(DexError::Format("unexpected EOF reading u16".into()));
        }
        let b = [self.data[self.pos], self.data[self.pos + 1]];
        self.pos += 2;
        Ok(if self.le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn read_u32(&mut self) -> Result<u32> {
        if self.pos + 4 > self.data.len() {
            return Err(DexError::Format("unexpected EOF reading u32".into()));
        }
        let b = [
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ];
        self.pos += 4;
        Ok(if self.le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn read_uleb128(&mut self) -> Result<u32> {
        let mut result = 0u32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as u32) << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(DexError::Format("malformed ULEB128 (>5 bytes)".into()))
    }

    fn read_uleb128p1(&mut self) -> Result<Option<u32>> {
        let raw = self.read_uleb128()?;
        Ok(if raw == 0 { None } else { Some(raw - 1) })
    }

    fn read_sleb128(&mut self) -> Result<i32> {
        let mut result = 0i32;
        let mut shift = 0u32;
        for _ in 0..5 {
            let b = self.read_u8()?;
            result |= ((b & 0x7F) as i32) << shift;
            shift += 7;
            if (b & 0x80) == 0 {
                if shift < 32 && (b & 0x40) != 0 {
                    result |= !0i32 << shift;
                }
                return Ok(result);
            }
        }
        Err(DexError::Format("malformed SLEB128 (>5 bytes)".into()))
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(DexError::Format("unexpected EOF reading bytes".into()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
}

/// Parse an Android DEX 035–041 binary into a flat `DexFile`.
pub fn parse_dex(data: &[u8]) -> Result<DexFile> {
    if data.len() < 112 {
        return Err(DexError::Format("DEX file smaller than 112-byte header".into()));
    }
    if &data[0..4] != b"dex\n" || data[7] != 0 {
        return Err(DexError::Format("invalid DEX magic".into()));
    }
    let version = [data[4], data[5], data[6]];
    if !version.iter().all(|b| b.is_ascii_digit()) {
        return Err(DexError::Format("non-ASCII DEX version".into()));
    }

    let raw_endian_le = u32::from_le_bytes([data[40], data[41], data[42], data[43]]);
    let le = match raw_endian_le {
        ENDIAN_CONSTANT => true,
        REVERSE_ENDIAN_CONSTANT => false,
        other => {
            return Err(DexError::Format(format!(
                "invalid DEX endian_tag 0x{other:08x}"
            )));
        }
    };

    let mut hdr = Cursor::new(data, 32, le)?;
    let file_size = hdr.read_u32()?;
    let header_size = hdr.read_u32()?;
    let endian_tag = hdr.read_u32()?;
    let _link_size = hdr.read_u32()?;
    let _link_off = hdr.read_u32()?;
    let map_off = hdr.read_u32()?;
    let string_ids_size = hdr.read_u32()?;
    let string_ids_off = hdr.read_u32()?;
    let type_ids_size = hdr.read_u32()?;
    let type_ids_off = hdr.read_u32()?;
    let proto_ids_size = hdr.read_u32()?;
    let proto_ids_off = hdr.read_u32()?;
    let field_ids_size = hdr.read_u32()?;
    let field_ids_off = hdr.read_u32()?;
    let method_ids_size = hdr.read_u32()?;
    let method_ids_off = hdr.read_u32()?;
    let class_defs_size = hdr.read_u32()?;
    let class_defs_off = hdr.read_u32()?;

    let header = DexHeader {
        version,
        file_size,
        header_size,
        endian_tag,
        string_ids_size,
        string_ids_off,
        type_ids_size,
        type_ids_off,
        proto_ids_size,
        proto_ids_off,
        field_ids_size,
        field_ids_off,
        method_ids_size,
        method_ids_off,
        class_defs_size,
        class_defs_off,
        map_off,
    };

    // 1. Parse strings
    let mut strings = Vec::with_capacity(string_ids_size.min(1_000_000) as usize);
    if string_ids_size > 0 {
        let mut sc = Cursor::new(data, string_ids_off as usize, le)?;
        for _ in 0..string_ids_size {
            let str_data_off = sc.read_u32()? as usize;
            let mut dc = Cursor::new(data, str_data_off, le)?;
            let _utf16_len = dc.read_uleb128()?;
            let start = dc.pos;
            let end = data[start..]
                .iter()
                .position(|&b| b == 0)
                .map(|p| start + p)
                .ok_or_else(|| DexError::Format("unterminated MUTF-8 string".into()))?;
            strings.push(decode_mutf8(&data[start..end]));
        }
    }

    // 2. Parse types
    let mut types = Vec::with_capacity(type_ids_size.min(500_000) as usize);
    if type_ids_size > 0 {
        let mut tc = Cursor::new(data, type_ids_off as usize, le)?;
        for _ in 0..type_ids_size {
            let desc_idx = tc.read_u32()? as usize;
            let s = strings
                .get(desc_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("type desc string {desc_idx}")))?;
            types.push(s.clone());
        }
    }

    // 3. Parse protos
    let mut protos = Vec::with_capacity(proto_ids_size.min(500_000) as usize);
    if proto_ids_size > 0 {
        let mut pc = Cursor::new(data, proto_ids_off as usize, le)?;
        for _ in 0..proto_ids_size {
            let shorty_idx = pc.read_u32()? as usize;
            let ret_idx = pc.read_u32()? as usize;
            let params_off = pc.read_u32()?;
            let shorty = strings
                .get(shorty_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("proto shorty {shorty_idx}")))?
                .clone();
            let return_type = types
                .get(ret_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("proto return {ret_idx}")))?
                .clone();
            let params = parse_type_list(data, params_off, le, &types)?;
            protos.push(ProtoId {
                shorty,
                return_type,
                params,
            });
        }
    }

    // 4. Parse fields
    let mut fields = Vec::with_capacity(field_ids_size.min(500_000) as usize);
    if field_ids_size > 0 {
        let mut fc = Cursor::new(data, field_ids_off as usize, le)?;
        for _ in 0..field_ids_size {
            let class_idx = fc.read_u16()? as usize;
            let type_idx = fc.read_u16()? as usize;
            let name_idx = fc.read_u32()? as usize;
            let class_desc = types
                .get(class_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("field class {class_idx}")))?
                .clone();
            let type_desc = types
                .get(type_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("field type {type_idx}")))?
                .clone();
            let name = strings
                .get(name_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("field name {name_idx}")))?
                .clone();
            fields.push(FieldId {
                class_desc,
                type_desc,
                name,
            });
        }
    }

    // 5. Parse methods
    let mut methods = Vec::with_capacity(method_ids_size.min(500_000) as usize);
    if method_ids_size > 0 {
        let mut mc = Cursor::new(data, method_ids_off as usize, le)?;
        for _ in 0..method_ids_size {
            let class_idx = mc.read_u16()? as usize;
            let proto_idx = mc.read_u16()? as u32;
            let name_idx = mc.read_u32()? as usize;
            let class_desc = types
                .get(class_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("method class {class_idx}")))?
                .clone();
            if (proto_idx as usize) >= protos.len() {
                return Err(DexError::IndexOutOfRange(format!("method proto {proto_idx}")));
            }
            let name = strings
                .get(name_idx)
                .ok_or_else(|| DexError::IndexOutOfRange(format!("method name {name_idx}")))?
                .clone();
            methods.push(MethodId {
                class_desc,
                proto_idx,
                name,
            });
        }
    }

    // 6. Parse map_list for DEX 038+ call_site_ids & method_handles
    let mut call_sites = Vec::new();
    let mut method_handles = Vec::new();
    if map_off != 0 && (map_off as usize) < data.len() {
        let mut map_c = Cursor::new(data, map_off as usize, le)?;
        let map_size = map_c.read_u32()?;
        for _ in 0..map_size.min(4096) {
            let item_type = map_c.read_u16()?;
            let _unused = map_c.read_u16()?;
            let size = map_c.read_u32()?;
            let offset = map_c.read_u32()?;
            match item_type {
                MAP_CALL_SITE_ID_ITEM => {
                    let mut csc = Cursor::new(data, offset as usize, le)?;
                    for _ in 0..size {
                        let cs_off = csc.read_u32()?;
                        let values = parse_encoded_array(data, cs_off, le)?;
                        call_sites.push(CallSiteItem { values });
                    }
                }
                MAP_METHOD_HANDLE_ITEM => {
                    let mut mhc = Cursor::new(data, offset as usize, le)?;
                    for _ in 0..size {
                        let handle_type = mhc.read_u16()?;
                        let _unused1 = mhc.read_u16()?;
                        let field_or_method_id = mhc.read_u16()?;
                        let _unused2 = mhc.read_u16()?;
                        method_handles.push(MethodHandleItem {
                            handle_type,
                            field_or_method_id,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    // 7. Parse class_defs
    let mut class_defs = Vec::with_capacity(class_defs_size.min(500_000) as usize);
    if class_defs_size > 0 {
        let mut cc = Cursor::new(data, class_defs_off as usize, le)?;
        for _ in 0..class_defs_size {
            let class_idx = cc.read_u32()?;
            let access_flags = cc.read_u32()?;
            let super_raw = cc.read_u32()?;
            let interfaces_off = cc.read_u32()?;
            let source_file_idx = cc.read_u32()?;
            let annotations_off = cc.read_u32()?;
            let class_data_off = cc.read_u32()?;
            let static_values_off = cc.read_u32()?;

            let super_idx = if super_raw == NO_INDEX {
                None
            } else {
                Some(super_raw)
            };
            let interfaces = parse_type_idx_list(data, interfaces_off, le)?;
            let source_file = if source_file_idx == NO_INDEX {
                None
            } else {
                strings.get(source_file_idx as usize).cloned()
            };
            let annotations = if annotations_off == 0 {
                ClassAnnotations::default()
            } else {
                parse_annotations_directory(data, annotations_off, le).unwrap_or_default()
            };
            let static_values = if static_values_off == 0 {
                Vec::new()
            } else {
                parse_encoded_array(data, static_values_off, le).unwrap_or_default()
            };
            let (static_fields, instance_fields, direct_methods, virtual_methods) =
                if class_data_off == 0 {
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new())
                } else {
                    parse_class_data(data, class_data_off, le, &strings)?
                };

            class_defs.push(ClassDef {
                class_idx,
                access_flags,
                super_idx,
                interfaces,
                source_file,
                annotations,
                static_fields,
                instance_fields,
                direct_methods,
                virtual_methods,
                static_values,
            });
        }
    }

    Ok(DexFile {
        header,
        strings,
        types,
        protos,
        fields,
        methods,
        call_sites,
        method_handles,
        class_defs,
    })
}

fn parse_type_list(data: &[u8], off: u32, le: bool, types: &[String]) -> Result<Vec<String>> {
    if off == 0 {
        return Ok(Vec::new());
    }
    let mut c = Cursor::new(data, off as usize, le)?;
    let size = c.read_u32()? as usize;
    let mut out = Vec::with_capacity(size.min(4096));
    for _ in 0..size {
        let tidx = c.read_u16()? as usize;
        let t = types
            .get(tidx)
            .ok_or_else(|| DexError::IndexOutOfRange(format!("type_list entry {tidx}")))?;
        out.push(t.clone());
    }
    Ok(out)
}

fn parse_type_idx_list(data: &[u8], off: u32, le: bool) -> Result<Vec<u32>> {
    if off == 0 {
        return Ok(Vec::new());
    }
    let mut c = Cursor::new(data, off as usize, le)?;
    let size = c.read_u32()? as usize;
    let mut out = Vec::with_capacity(size.min(4096));
    for _ in 0..size {
        out.push(c.read_u16()? as u32);
    }
    Ok(out)
}

fn parse_class_data(
    data: &[u8],
    off: u32,
    le: bool,
    strings: &[String],
) -> Result<(
    Vec<EncodedField>,
    Vec<EncodedField>,
    Vec<EncodedMethod>,
    Vec<EncodedMethod>,
)> {
    let mut c = Cursor::new(data, off as usize, le)?;
    let static_fields_size = c.read_uleb128()? as usize;
    let instance_fields_size = c.read_uleb128()? as usize;
    let direct_methods_size = c.read_uleb128()? as usize;
    let virtual_methods_size = c.read_uleb128()? as usize;

    let mut read_fields = |n: usize| -> Result<Vec<EncodedField>> {
        let mut out = Vec::with_capacity(n.min(65536));
        let mut cur_idx = 0u32;
        for _ in 0..n {
            let diff = c.read_uleb128()?;
            cur_idx = cur_idx.wrapping_add(diff);
            let access_flags = c.read_uleb128()?;
            out.push(EncodedField {
                field_idx: cur_idx,
                access_flags,
            });
        }
        Ok(out)
    };

    let static_fields = read_fields(static_fields_size)?;
    let instance_fields = read_fields(instance_fields_size)?;

    let mut read_methods = |n: usize| -> Result<Vec<EncodedMethod>> {
        let mut out = Vec::with_capacity(n.min(65536));
        let mut cur_idx = 0u32;
        for _ in 0..n {
            let diff = c.read_uleb128()?;
            cur_idx = cur_idx.wrapping_add(diff);
            let access_flags = c.read_uleb128()?;
            let code_off = c.read_uleb128()?;
            let code = if code_off == 0 {
                None
            } else {
                Some(parse_code_item(data, code_off, le, strings)?)
            };
            out.push(EncodedMethod {
                method_idx: cur_idx,
                access_flags,
                code,
            });
        }
        Ok(out)
    };

    let direct_methods = read_methods(direct_methods_size)?;
    let virtual_methods = read_methods(virtual_methods_size)?;

    Ok((static_fields, instance_fields, direct_methods, virtual_methods))
}

fn parse_code_item(data: &[u8], off: u32, le: bool, strings: &[String]) -> Result<CodeItem> {
    let mut c = Cursor::new(data, off as usize, le)?;
    let registers_size = c.read_u16()?;
    let ins_size = c.read_u16()?;
    let outs_size = c.read_u16()?;
    let tries_size = c.read_u16()?;
    let debug_info_off = c.read_u32()?;
    let insns_size = c.read_u32()? as usize;

    let mut insns = Vec::with_capacity(insns_size.min(1_000_000));
    for _ in 0..insns_size {
        insns.push(c.read_u16()?);
    }

    let mut tries = Vec::new();
    if tries_size > 0 {
        if (insns_size & 1) == 1 {
            let _padding = c.read_u16()?;
        }
        let mut raw_tries = Vec::with_capacity(tries_size as usize);
        for _ in 0..tries_size {
            let start_addr = c.read_u32()?;
            let insn_count = c.read_u16()?;
            let handler_off = c.read_u16()?;
            raw_tries.push((start_addr, insn_count, handler_off));
        }

        let handlers_base = c.pos;
        let _handlers_list_size = c.read_uleb128()?;

        // Cache decoded catch handlers by relative offset from `handlers_base`
        let mut handler_cache: HashMap<u16, (Vec<CatchHandler>, Option<u32>)> = HashMap::new();
        for (start_addr, insn_count, handler_off) in raw_tries {
            let (handlers, catch_all_addr) = if let Some(cached) = handler_cache.get(&handler_off) {
                cached.clone()
            } else {
                let mut hc = Cursor::new(data, handlers_base + handler_off as usize, le)?;
                let size = hc.read_sleb128()?;
                let count = size.unsigned_abs() as usize;
                let mut list = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    let type_idx = hc.read_uleb128()?;
                    let addr = hc.read_uleb128()?;
                    list.push(CatchHandler { type_idx, addr });
                }
                let catch_all = if size <= 0 {
                    Some(hc.read_uleb128()?)
                } else {
                    None
                };
                handler_cache.insert(handler_off, (list.clone(), catch_all));
                (list, catch_all)
            };
            tries.push(TryItem {
                start_addr,
                insn_count,
                handlers,
                catch_all_addr,
            });
        }
    }

    let debug_info = if debug_info_off == 0 {
        None
    } else {
        parse_debug_info(data, debug_info_off, le, strings).ok()
    };

    Ok(CodeItem {
        registers_size,
        ins_size,
        outs_size,
        insns,
        tries,
        debug_info,
    })
}

fn parse_debug_info(data: &[u8], off: u32, le: bool, strings: &[String]) -> Result<DebugInfo> {
    let mut c = Cursor::new(data, off as usize, le)?;
    let mut line = c.read_uleb128()? as i64;
    let params_size = c.read_uleb128()? as usize;
    let mut param_names = Vec::with_capacity(params_size.min(256));
    for _ in 0..params_size {
        let idx = c.read_uleb128p1()?;
        let name = idx.and_then(|i| strings.get(i as usize).cloned());
        param_names.push(name);
    }

    let mut addr = 0u32;
    let mut line_numbers = Vec::new();
    for _ in 0..100_000 {
        let op = c.read_u8()?;
        match op {
            0x00 => break, // DBG_END_SEQUENCE
            0x01 => addr = addr.wrapping_add(c.read_uleb128()?), // DBG_ADVANCE_PC
            0x02 => line += c.read_sleb128()? as i64, // DBG_ADVANCE_LINE
            0x03 => {
                // DBG_START_LOCAL
                let _reg = c.read_uleb128()?;
                let _name = c.read_uleb128p1()?;
                let _ty = c.read_uleb128p1()?;
            }
            0x04 => {
                // DBG_START_LOCAL_EXTENDED
                let _reg = c.read_uleb128()?;
                let _name = c.read_uleb128p1()?;
                let _ty = c.read_uleb128p1()?;
                let _sig = c.read_uleb128p1()?;
            }
            0x05 | 0x06 => {
                // DBG_END_LOCAL / DBG_RESTART_LOCAL
                let _reg = c.read_uleb128()?;
            }
            0x07 | 0x08 => {} // DBG_SET_PROLOGUE_END / DBG_SET_EPILOGUE_BEGIN
            0x09 => {
                let _file = c.read_uleb128p1()?;
            }
            special => {
                let adjusted = (special - 0x0A) as i64;
                line += -4 + (adjusted % 15);
                addr = addr.wrapping_add((adjusted / 15) as u32);
                if line > 0 {
                    line_numbers.push((addr, line as u32));
                }
            }
        }
    }

    Ok(DebugInfo {
        param_names,
        line_numbers,
    })
}

fn parse_annotations_directory(data: &[u8], off: u32, le: bool) -> Result<ClassAnnotations> {
    let mut c = Cursor::new(data, off as usize, le)?;
    let class_ann_off = c.read_u32()?;
    let fields_size = c.read_u32()? as usize;
    let methods_size = c.read_u32()? as usize;
    let params_size = c.read_u32()? as usize;

    let class_annotations = if class_ann_off == 0 {
        Vec::new()
    } else {
        parse_annotation_set(data, class_ann_off, le)?
    };

    let mut field_annotations = Vec::with_capacity(fields_size.min(4096));
    for _ in 0..fields_size {
        let fidx = c.read_u32()?;
        let aoff = c.read_u32()?;
        let set = parse_annotation_set(data, aoff, le)?;
        field_annotations.push((fidx, set));
    }

    let mut method_annotations = Vec::with_capacity(methods_size.min(4096));
    for _ in 0..methods_size {
        let midx = c.read_u32()?;
        let aoff = c.read_u32()?;
        let set = parse_annotation_set(data, aoff, le)?;
        method_annotations.push((midx, set));
    }

    let mut param_annotations = Vec::with_capacity(params_size.min(4096));
    for _ in 0..params_size {
        let midx = c.read_u32()?;
        let ref_list_off = c.read_u32()?;
        let mut rc = Cursor::new(data, ref_list_off as usize, le)?;
        let list_len = rc.read_u32()? as usize;
        let mut sets = Vec::with_capacity(list_len.min(256));
        for _ in 0..list_len {
            let set_off = rc.read_u32()?;
            if set_off == 0 {
                sets.push(Vec::new());
            } else {
                sets.push(parse_annotation_set(data, set_off, le)?);
            }
        }
        param_annotations.push((midx, sets));
    }

    Ok(ClassAnnotations {
        class_annotations,
        field_annotations,
        method_annotations,
        param_annotations,
    })
}

fn parse_annotation_set(data: &[u8], off: u32, le: bool) -> Result<Vec<AnnotationItem>> {
    if off == 0 {
        return Ok(Vec::new());
    }
    let mut c = Cursor::new(data, off as usize, le)?;
    let size = c.read_u32()? as usize;
    let mut out = Vec::with_capacity(size.min(256));
    for _ in 0..size {
        let item_off = c.read_u32()?;
        let mut ic = Cursor::new(data, item_off as usize, le)?;
        let visibility = ic.read_u8()?;
        let annotation = read_encoded_annotation(&mut ic, 0)?;
        out.push(AnnotationItem {
            visibility,
            annotation,
        });
    }
    Ok(out)
}

fn parse_encoded_array(data: &[u8], off: u32, le: bool) -> Result<Vec<EncodedValue>> {
    let mut c = Cursor::new(data, off as usize, le)?;
    read_encoded_array_inner(&mut c, 0)
}

fn read_encoded_array_inner(c: &mut Cursor<'_>, depth: usize) -> Result<Vec<EncodedValue>> {
    if depth > 32 {
        return Err(DexError::Format("encoded_array nesting depth exceeded".into()));
    }
    let size = c.read_uleb128()? as usize;
    let mut out = Vec::with_capacity(size.min(65536));
    for _ in 0..size {
        out.push(read_encoded_value(c, depth + 1)?);
    }
    Ok(out)
}

fn read_encoded_annotation(c: &mut Cursor<'_>, depth: usize) -> Result<EncodedAnnotation> {
    if depth > 32 {
        return Err(DexError::Format("encoded_annotation nesting depth exceeded".into()));
    }
    let type_idx = c.read_uleb128()?;
    let size = c.read_uleb128()? as usize;
    let mut elements = Vec::with_capacity(size.min(4096));
    for _ in 0..size {
        let name_idx = c.read_uleb128()?;
        let val = read_encoded_value(c, depth + 1)?;
        elements.push((name_idx, val));
    }
    Ok(EncodedAnnotation { type_idx, elements })
}

fn read_encoded_value(c: &mut Cursor<'_>, depth: usize) -> Result<EncodedValue> {
    if depth > 32 {
        return Err(DexError::Format("encoded_value nesting depth exceeded".into()));
    }
    let header = c.read_u8()?;
    let value_type = header & 0x1F;
    let value_arg = (header >> 5) as usize;
    let len = value_arg + 1;

    match value_type {
        0x00 => Ok(EncodedValue::Byte(read_signed_le(c, len)? as i8)),
        0x02 => Ok(EncodedValue::Short(read_signed_le(c, len)? as i16)),
        0x03 => Ok(EncodedValue::Char(read_unsigned_le(c, len)? as u16)),
        0x04 => Ok(EncodedValue::Int(read_signed_le(c, len)? as i32)),
        0x06 => Ok(EncodedValue::Long(read_signed_le(c, len)?)),
        0x10 => {
            // IEEE-754 float: right-zero-extended to 32 bits
            let bytes = c.read_bytes(len.min(4))?;
            let mut raw = [0u8; 4];
            let start = 4 - bytes.len();
            raw[start..].copy_from_slice(bytes);
            Ok(EncodedValue::Float(f32::from_bits(u32::from_le_bytes(raw))))
        }
        0x11 => {
            // IEEE-754 double: right-zero-extended to 64 bits
            let bytes = c.read_bytes(len.min(8))?;
            let mut raw = [0u8; 8];
            let start = 8 - bytes.len();
            raw[start..].copy_from_slice(bytes);
            Ok(EncodedValue::Double(f64::from_bits(u64::from_le_bytes(raw))))
        }
        0x15 => Ok(EncodedValue::MethodType(read_unsigned_le(c, len)? as u32)),
        0x16 => Ok(EncodedValue::MethodHandle(read_unsigned_le(c, len)? as u32)),
        0x17 => Ok(EncodedValue::String(read_unsigned_le(c, len)? as u32)),
        0x18 => Ok(EncodedValue::Type(read_unsigned_le(c, len)? as u32)),
        0x19 => Ok(EncodedValue::Field(read_unsigned_le(c, len)? as u32)),
        0x1a => Ok(EncodedValue::Method(read_unsigned_le(c, len)? as u32)),
        0x1b => Ok(EncodedValue::Enum(read_unsigned_le(c, len)? as u32)),
        0x1c => Ok(EncodedValue::Array(read_encoded_array_inner(c, depth + 1)?)),
        0x1d => Ok(EncodedValue::Annotation(read_encoded_annotation(c, depth + 1)?)),
        0x1e => Ok(EncodedValue::Null),
        0x1f => Ok(EncodedValue::Boolean(value_arg != 0)),
        other => Err(DexError::Format(format!(
            "unsupported encoded_value type 0x{other:02x}"
        ))),
    }
}

fn read_signed_le(c: &mut Cursor<'_>, len: usize) -> Result<i64> {
    if len == 0 || len > 8 {
        return Err(DexError::Format(format!("invalid signed value len {len}")));
    }
    let bytes = c.read_bytes(len)?;
    let mut v = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        v |= (b as u64) << (i * 8);
    }
    let shift = 64 - (len * 8);
    Ok(((v << shift) as i64) >> shift)
}

fn read_unsigned_le(c: &mut Cursor<'_>, len: usize) -> Result<u64> {
    if len == 0 || len > 8 {
        return Err(DexError::Format(format!("invalid unsigned value len {len}")));
    }
    let bytes = c.read_bytes(len)?;
    let mut v = 0u64;
    for (i, &b) in bytes.iter().enumerate() {
        v |= (b as u64) << (i * 8);
    }
    Ok(v)
}

/// Decode DEX Modified UTF-8 (CESU-8 + 0xC0 0x80 for NUL) to Rust `String`.
pub fn decode_mutf8(bytes: &[u8]) -> String {
    if bytes.is_ascii() {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    let mut units: Vec<u16> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            units.push(b0 as u16);
            i += 1;
        } else if (b0 & 0xE0) == 0xC0 && i + 1 < bytes.len() {
            let b1 = bytes[i + 1];
            units.push((((b0 & 0x1F) as u16) << 6) | ((b1 & 0x3F) as u16));
            i += 2;
        } else if (b0 & 0xF0) == 0xE0 && i + 2 < bytes.len() {
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            units.push(
                (((b0 & 0x0F) as u16) << 12)
                    | (((b1 & 0x3F) as u16) << 6)
                    | ((b2 & 0x3F) as u16),
            );
            i += 3;
        } else {
            units.push(b0 as u16);
            i += 1;
        }
    }
    String::from_utf16_lossy(&units)
}
