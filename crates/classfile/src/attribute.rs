use crate::cp::ConstantPool;
use crate::error::{ClassFileError, Result};
use crate::reader::ByteReader;

const MAX_ATTR_DEPTH: usize = 64;

#[derive(Debug, Clone)]
pub enum Attribute<'a> {
    ConstantValue(u16),
    Code(CodeAttribute<'a>),
    Exceptions(Vec<u16>),
    InnerClasses(Vec<InnerClassInfo>),
    EnclosingMethod {
        class_index: u16,
        method_index: u16,
    },
    Synthetic,
    Signature(u16),
    SourceFile(u16),
    LineNumberTable(Vec<LineNumberEntry>),
    LocalVariableTable(Vec<LocalVariableEntry>),
    LocalVariableTypeTable(Vec<LocalVariableEntry>),
    Deprecated,
    RuntimeVisibleAnnotations(Vec<Annotation>),
    RuntimeInvisibleAnnotations(Vec<Annotation>),
    RuntimeVisibleParameterAnnotations(Vec<Vec<Annotation>>),
    RuntimeInvisibleParameterAnnotations(Vec<Vec<Annotation>>),
    RuntimeVisibleTypeAnnotations(Vec<TypeAnnotation>),
    RuntimeInvisibleTypeAnnotations(Vec<TypeAnnotation>),
    AnnotationDefault(ElementValue),
    StackMapTable(Vec<StackMapFrame>),
    MethodParameters(Vec<MethodParameter>),
    Module(ModuleAttribute),
    ModulePackages(Vec<u16>),
    ModuleMainClass(u16),
    ModuleTarget(u16),
    BootstrapMethods(Vec<BootstrapMethod>),
    NestHost(u16),
    NestMembers(Vec<u16>),
    Record(Vec<RecordComponent<'a>>),
    PermittedSubclasses(Vec<u16>),
    Unknown {
        name_index: u16,
        data: &'a [u8],
    },
}

#[derive(Debug, Clone)]
pub struct CodeAttribute<'a> {
    pub max_stack: u16,
    pub max_locals: u16,
    pub code: &'a [u8],
    pub exception_table: Vec<ExceptionEntry>,
    pub attributes: Vec<Attribute<'a>>,
}

#[derive(Debug, Clone, Copy)]
pub struct ExceptionEntry {
    pub start_pc: u16,
    pub end_pc: u16,
    pub handler_pc: u16,
    pub catch_type: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct InnerClassInfo {
    pub inner_class_info_index: u16,
    pub outer_class_info_index: u16,
    pub inner_name_index: u16,
    pub inner_class_access_flags: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct LineNumberEntry {
    pub start_pc: u16,
    pub line_number: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct LocalVariableEntry {
    pub start_pc: u16,
    pub length: u16,
    pub name_index: u16,
    pub descriptor_or_signature_index: u16,
    pub index: u16,
}

#[derive(Debug, Clone)]
pub struct BootstrapMethod {
    pub method_ref: u16,
    pub arguments: Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct RecordComponent<'a> {
    pub name_index: u16,
    pub descriptor_index: u16,
    pub attributes: Vec<Attribute<'a>>,
}

#[derive(Debug, Clone)]
pub struct Annotation {
    pub type_index: u16,
    pub elements: Vec<(u16, ElementValue)>,
}

#[derive(Debug, Clone)]
pub enum ElementValue {
    Const {
        tag: u8,
        const_value_index: u16,
    },
    Enum {
        type_name_index: u16,
        const_name_index: u16,
    },
    Class {
        class_info_index: u16,
    },
    Annotation(Annotation),
    Array(Vec<ElementValue>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationTypeInfo {
    Top,
    Integer,
    Float,
    Double,
    Long,
    Null,
    UninitializedThis,
    Object(u16),
    Uninitialized(u16),
}

#[derive(Debug, Clone)]
pub enum StackMapFrame {
    Same {
        offset_delta: u16,
    },
    SameLocals1StackItem {
        offset_delta: u16,
        stack: VerificationTypeInfo,
    },
    Chop {
        offset_delta: u16,
        k: u8,
    },
    Append {
        offset_delta: u16,
        locals: Vec<VerificationTypeInfo>,
    },
    Full {
        offset_delta: u16,
        locals: Vec<VerificationTypeInfo>,
        stack: Vec<VerificationTypeInfo>,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct MethodParameter {
    pub name_index: u16,
    pub access_flags: u16,
}

#[derive(Debug, Clone)]
pub struct TypeAnnotation {
    pub target_type: u8,
    pub target_path: Vec<(u8, u8)>,
    pub annotation: Annotation,
}

#[derive(Debug, Clone)]
pub struct ModuleAttribute {
    pub module_name_index: u16,
    pub module_flags: u16,
    pub module_version_index: u16,
    pub requires: Vec<ModuleRequires>,
    pub exports: Vec<ModuleExports>,
    pub opens: Vec<ModuleOpens>,
    pub uses: Vec<u16>,
    pub provides: Vec<ModuleProvides>,
}

#[derive(Debug, Clone, Copy)]
pub struct ModuleRequires {
    pub requires_index: u16,
    pub requires_flags: u16,
    pub requires_version_index: u16,
}

#[derive(Debug, Clone)]
pub struct ModuleExports {
    pub exports_index: u16,
    pub exports_flags: u16,
    pub exports_to: Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct ModuleOpens {
    pub opens_index: u16,
    pub opens_flags: u16,
    pub opens_to: Vec<u16>,
}

#[derive(Debug, Clone)]
pub struct ModuleProvides {
    pub provides_index: u16,
    pub provides_with: Vec<u16>,
}

pub fn parse_attributes<'a>(
    reader: &mut ByteReader<'a>,
    cp: &ConstantPool<'a>,
    depth: usize,
) -> Result<Vec<Attribute<'a>>> {
    if depth > MAX_ATTR_DEPTH {
        return Err(ClassFileError::RecursionLimit {
            limit: MAX_ATTR_DEPTH,
            offset: reader.pos(),
        });
    }
    let count = reader.read_u16()? as usize;
    let mut attrs = Vec::with_capacity(count.min(256));
    for _ in 0..count {
        attrs.push(parse_attribute(reader, cp, depth)?);
    }
    Ok(attrs)
}

fn parse_attribute<'a>(
    reader: &mut ByteReader<'a>,
    cp: &ConstantPool<'a>,
    depth: usize,
) -> Result<Attribute<'a>> {
    let name_index = reader.read_u16()?;
    let length = reader.read_u32()? as usize;
    let payload_offset = reader.pos();
    let payload = reader.read_slice(length)?;

    let name = match cp.get_str(name_index) {
        Ok(s) => s,
        Err(_) => {
            return Ok(Attribute::Unknown {
                name_index,
                data: payload,
            });
        }
    };

    let mut sub = ByteReader::new(payload);
    let parsed = match name.as_ref() {
        "ConstantValue" => Ok(Attribute::ConstantValue(sub.read_u16()?)),
        "Signature" => Ok(Attribute::Signature(sub.read_u16()?)),
        "SourceFile" => Ok(Attribute::SourceFile(sub.read_u16()?)),
        "Synthetic" => Ok(Attribute::Synthetic),
        "Deprecated" => Ok(Attribute::Deprecated),
        "NestHost" => Ok(Attribute::NestHost(sub.read_u16()?)),
        "EnclosingMethod" => Ok(Attribute::EnclosingMethod {
            class_index: sub.read_u16()?,
            method_index: sub.read_u16()?,
        }),
        "Exceptions" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                list.push(sub.read_u16()?);
            }
            Ok(Attribute::Exceptions(list))
        }
        "NestMembers" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                list.push(sub.read_u16()?);
            }
            Ok(Attribute::NestMembers(list))
        }
        "PermittedSubclasses" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                list.push(sub.read_u16()?);
            }
            Ok(Attribute::PermittedSubclasses(list))
        }
        "InnerClasses" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                list.push(InnerClassInfo {
                    inner_class_info_index: sub.read_u16()?,
                    outer_class_info_index: sub.read_u16()?,
                    inner_name_index: sub.read_u16()?,
                    inner_class_access_flags: sub.read_u16()?,
                });
            }
            Ok(Attribute::InnerClasses(list))
        }
        "LineNumberTable" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(1024));
            for _ in 0..n {
                list.push(LineNumberEntry {
                    start_pc: sub.read_u16()?,
                    line_number: sub.read_u16()?,
                });
            }
            Ok(Attribute::LineNumberTable(list))
        }
        "LocalVariableTable" => {
            let list = parse_local_var_table(&mut sub)?;
            Ok(Attribute::LocalVariableTable(list))
        }
        "LocalVariableTypeTable" => {
            let list = parse_local_var_table(&mut sub)?;
            Ok(Attribute::LocalVariableTypeTable(list))
        }
        "BootstrapMethods" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                let method_ref = sub.read_u16()?;
                let num_args = sub.read_u16()? as usize;
                let mut arguments = Vec::with_capacity(num_args.min(64));
                for _ in 0..num_args {
                    arguments.push(sub.read_u16()?);
                }
                list.push(BootstrapMethod {
                    method_ref,
                    arguments,
                });
            }
            Ok(Attribute::BootstrapMethods(list))
        }
        "Record" => {
            let n = sub.read_u16()? as usize;
            let mut components = Vec::with_capacity(n.min(128));
            for _ in 0..n {
                let name_index = sub.read_u16()?;
                let descriptor_index = sub.read_u16()?;
                let attributes = parse_attributes(&mut sub, cp, depth + 1)?;
                components.push(RecordComponent {
                    name_index,
                    descriptor_index,
                    attributes,
                });
            }
            Ok(Attribute::Record(components))
        }
        "Code" => {
            let max_stack = sub.read_u16()?;
            let max_locals = sub.read_u16()?;
            let code_len = sub.read_u32()? as usize;
            let code = sub.read_slice(code_len)?;
            let ex_len = sub.read_u16()? as usize;
            let mut exception_table = Vec::with_capacity(ex_len.min(256));
            for _ in 0..ex_len {
                exception_table.push(ExceptionEntry {
                    start_pc: sub.read_u16()?,
                    end_pc: sub.read_u16()?,
                    handler_pc: sub.read_u16()?,
                    catch_type: sub.read_u16()?,
                });
            }
            let attributes = parse_attributes(&mut sub, cp, depth + 1)?;
            Ok(Attribute::Code(CodeAttribute {
                max_stack,
                max_locals,
                code,
                exception_table,
                attributes,
            }))
        }
        "RuntimeVisibleAnnotations" => {
            let anns = parse_annotations(&mut sub, depth + 1)?;
            Ok(Attribute::RuntimeVisibleAnnotations(anns))
        }
        "RuntimeInvisibleAnnotations" => {
            let anns = parse_annotations(&mut sub, depth + 1)?;
            Ok(Attribute::RuntimeInvisibleAnnotations(anns))
        }
        "RuntimeVisibleParameterAnnotations" => {
            let param_anns = parse_parameter_annotations(&mut sub, depth + 1)?;
            Ok(Attribute::RuntimeVisibleParameterAnnotations(param_anns))
        }
        "RuntimeInvisibleParameterAnnotations" => {
            let param_anns = parse_parameter_annotations(&mut sub, depth + 1)?;
            Ok(Attribute::RuntimeInvisibleParameterAnnotations(param_anns))
        }
        "RuntimeVisibleTypeAnnotations" => {
            let t_anns = parse_type_annotations(&mut sub, depth + 1)?;
            Ok(Attribute::RuntimeVisibleTypeAnnotations(t_anns))
        }
        "RuntimeInvisibleTypeAnnotations" => {
            let t_anns = parse_type_annotations(&mut sub, depth + 1)?;
            Ok(Attribute::RuntimeInvisibleTypeAnnotations(t_anns))
        }
        "AnnotationDefault" => {
            let val = parse_element_value(&mut sub, depth + 1)?;
            Ok(Attribute::AnnotationDefault(val))
        }
        "StackMapTable" => {
            let frames = parse_stack_map_table(&mut sub)?;
            Ok(Attribute::StackMapTable(frames))
        }
        "MethodParameters" => {
            let n = sub.read_u8()? as usize;
            let mut params = Vec::with_capacity(n);
            for _ in 0..n {
                params.push(MethodParameter {
                    name_index: sub.read_u16()?,
                    access_flags: sub.read_u16()?,
                });
            }
            Ok(Attribute::MethodParameters(params))
        }
        "Module" => Ok(Attribute::Module(parse_module_attr(&mut sub)?)),
        "ModulePackages" => {
            let n = sub.read_u16()? as usize;
            let mut list = Vec::with_capacity(n.min(256));
            for _ in 0..n {
                list.push(sub.read_u16()?);
            }
            Ok(Attribute::ModulePackages(list))
        }
        "ModuleMainClass" => Ok(Attribute::ModuleMainClass(sub.read_u16()?)),
        "ModuleTarget" => Ok(Attribute::ModuleTarget(sub.read_u16()?)),
        _ => Ok(Attribute::Unknown {
            name_index,
            data: payload,
        }),
    };

    parsed.map_err(|err| match err {
        ClassFileError::MalformedAttribute { .. } | ClassFileError::RecursionLimit { .. } => err,
        _ => ClassFileError::MalformedAttribute {
            name: name.into_owned(),
            offset: payload_offset,
            detail: "failed to parse attribute body",
        },
    })
}

fn parse_local_var_table(reader: &mut ByteReader<'_>) -> Result<Vec<LocalVariableEntry>> {
    let n = reader.read_u16()? as usize;
    let mut list = Vec::with_capacity(n.min(512));
    for _ in 0..n {
        list.push(LocalVariableEntry {
            start_pc: reader.read_u16()?,
            length: reader.read_u16()?,
            name_index: reader.read_u16()?,
            descriptor_or_signature_index: reader.read_u16()?,
            index: reader.read_u16()?,
        });
    }
    Ok(list)
}

fn parse_annotations(reader: &mut ByteReader<'_>, depth: usize) -> Result<Vec<Annotation>> {
    let n = reader.read_u16()? as usize;
    let mut out = Vec::with_capacity(n.min(128));
    for _ in 0..n {
        out.push(parse_annotation(reader, depth)?);
    }
    Ok(out)
}

fn parse_annotation(reader: &mut ByteReader<'_>, depth: usize) -> Result<Annotation> {
    if depth > MAX_ATTR_DEPTH {
        return Err(ClassFileError::RecursionLimit {
            limit: MAX_ATTR_DEPTH,
            offset: reader.pos(),
        });
    }
    let type_index = reader.read_u16()?;
    let pairs = reader.read_u16()? as usize;
    let mut elements = Vec::with_capacity(pairs.min(64));
    for _ in 0..pairs {
        let name_index = reader.read_u16()?;
        let val = parse_element_value(reader, depth + 1)?;
        elements.push((name_index, val));
    }
    Ok(Annotation {
        type_index,
        elements,
    })
}

fn parse_element_value(reader: &mut ByteReader<'_>, depth: usize) -> Result<ElementValue> {
    if depth > MAX_ATTR_DEPTH {
        return Err(ClassFileError::RecursionLimit {
            limit: MAX_ATTR_DEPTH,
            offset: reader.pos(),
        });
    }
    let offset = reader.pos();
    let tag = reader.read_u8()?;
    match tag {
        b'B' | b'C' | b'D' | b'F' | b'I' | b'J' | b'S' | b'Z' | b's' => Ok(ElementValue::Const {
            tag,
            const_value_index: reader.read_u16()?,
        }),
        b'e' => Ok(ElementValue::Enum {
            type_name_index: reader.read_u16()?,
            const_name_index: reader.read_u16()?,
        }),
        b'c' => Ok(ElementValue::Class {
            class_info_index: reader.read_u16()?,
        }),
        b'@' => Ok(ElementValue::Annotation(parse_annotation(reader, depth + 1)?)),
        b'[' => {
            let n = reader.read_u16()? as usize;
            let mut vals = Vec::with_capacity(n.min(128));
            for _ in 0..n {
                vals.push(parse_element_value(reader, depth + 1)?);
            }
            Ok(ElementValue::Array(vals))
        }
        _ => Err(ClassFileError::InvalidAnnotationTag { tag, offset }),
    }
}

fn parse_parameter_annotations(
    reader: &mut ByteReader<'_>,
    depth: usize,
) -> Result<Vec<Vec<Annotation>>> {
    let n = reader.read_u8()? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(parse_annotations(reader, depth + 1)?);
    }
    Ok(out)
}

fn parse_type_annotations(
    reader: &mut ByteReader<'_>,
    depth: usize,
) -> Result<Vec<TypeAnnotation>> {
    let n = reader.read_u16()? as usize;
    let mut out = Vec::with_capacity(n.min(128));
    for _ in 0..n {
        let target_type = reader.read_u8()?;
        // Skip target_info per JVMS §4.7.20.1
        match target_type {
            0x00 | 0x01 => {
                reader.skip(1)?;
            }
            0x10 => {
                reader.skip(2)?;
            }
            0x11 | 0x12 => {
                reader.skip(2)?;
            }
            0x13 | 0x14 | 0x15 => {}
            0x16 => {
                reader.skip(1)?;
            }
            0x17 => {
                reader.skip(2)?;
            }
            0x40 | 0x41 => {
                let table_len = reader.read_u16()? as usize;
                reader.skip(table_len.saturating_mul(6))?;
            }
            0x42 => {
                reader.skip(2)?;
            }
            0x43..=0x46 => {
                reader.skip(2)?;
            }
            0x47..=0x4B => {
                reader.skip(3)?;
            }
            _ => {
                return Err(ClassFileError::InvalidAnnotationTag {
                    tag: target_type,
                    offset: reader.pos(),
                });
            }
        }
        let path_len = reader.read_u8()? as usize;
        let mut target_path = Vec::with_capacity(path_len);
        for _ in 0..path_len {
            target_path.push((reader.read_u8()?, reader.read_u8()?));
        }
        let annotation = parse_annotation(reader, depth + 1)?;
        out.push(TypeAnnotation {
            target_type,
            target_path,
            annotation,
        });
    }
    Ok(out)
}

fn parse_verification_type(reader: &mut ByteReader<'_>) -> Result<VerificationTypeInfo> {
    let tag = reader.read_u8()?;
    match tag {
        0 => Ok(VerificationTypeInfo::Top),
        1 => Ok(VerificationTypeInfo::Integer),
        2 => Ok(VerificationTypeInfo::Float),
        3 => Ok(VerificationTypeInfo::Double),
        4 => Ok(VerificationTypeInfo::Long),
        5 => Ok(VerificationTypeInfo::Null),
        6 => Ok(VerificationTypeInfo::UninitializedThis),
        7 => Ok(VerificationTypeInfo::Object(reader.read_u16()?)),
        8 => Ok(VerificationTypeInfo::Uninitialized(reader.read_u16()?)),
        _ => Err(ClassFileError::MalformedAttribute {
            name: "StackMapTable".to_string(),
            offset: reader.pos(),
            detail: "invalid verification_type_info tag",
        }),
    }
}

fn parse_stack_map_table(reader: &mut ByteReader<'_>) -> Result<Vec<StackMapFrame>> {
    let n = reader.read_u16()? as usize;
    let mut frames = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let frame_type = reader.read_u8()?;
        let frame = match frame_type {
            0..=63 => StackMapFrame::Same {
                offset_delta: frame_type as u16,
            },
            64..=127 => StackMapFrame::SameLocals1StackItem {
                offset_delta: (frame_type - 64) as u16,
                stack: parse_verification_type(reader)?,
            },
            247 => StackMapFrame::SameLocals1StackItem {
                offset_delta: reader.read_u16()?,
                stack: parse_verification_type(reader)?,
            },
            248..=250 => StackMapFrame::Chop {
                offset_delta: reader.read_u16()?,
                k: 251 - frame_type,
            },
            251 => StackMapFrame::Same {
                offset_delta: reader.read_u16()?,
            },
            252..=254 => {
                let offset_delta = reader.read_u16()?;
                let count = (frame_type - 251) as usize;
                let mut locals = Vec::with_capacity(count);
                for _ in 0..count {
                    locals.push(parse_verification_type(reader)?);
                }
                StackMapFrame::Append {
                    offset_delta,
                    locals,
                }
            }
            255 => {
                let offset_delta = reader.read_u16()?;
                let n_locals = reader.read_u16()? as usize;
                let mut locals = Vec::with_capacity(n_locals.min(512));
                for _ in 0..n_locals {
                    locals.push(parse_verification_type(reader)?);
                }
                let n_stack = reader.read_u16()? as usize;
                let mut stack = Vec::with_capacity(n_stack.min(512));
                for _ in 0..n_stack {
                    stack.push(parse_verification_type(reader)?);
                }
                StackMapFrame::Full {
                    offset_delta,
                    locals,
                    stack,
                }
            }
            _ => {
                return Err(ClassFileError::MalformedAttribute {
                    name: "StackMapTable".to_string(),
                    offset: reader.pos(),
                    detail: "reserved stack map frame tag",
                });
            }
        };
        frames.push(frame);
    }
    Ok(frames)
}

fn parse_module_attr(reader: &mut ByteReader<'_>) -> Result<ModuleAttribute> {
    let module_name_index = reader.read_u16()?;
    let module_flags = reader.read_u16()?;
    let module_version_index = reader.read_u16()?;

    let req_n = reader.read_u16()? as usize;
    let mut requires = Vec::with_capacity(req_n.min(256));
    for _ in 0..req_n {
        requires.push(ModuleRequires {
            requires_index: reader.read_u16()?,
            requires_flags: reader.read_u16()?,
            requires_version_index: reader.read_u16()?,
        });
    }

    let exp_n = reader.read_u16()? as usize;
    let mut exports = Vec::with_capacity(exp_n.min(256));
    for _ in 0..exp_n {
        let exports_index = reader.read_u16()?;
        let exports_flags = reader.read_u16()?;
        let to_n = reader.read_u16()? as usize;
        let mut exports_to = Vec::with_capacity(to_n.min(64));
        for _ in 0..to_n {
            exports_to.push(reader.read_u16()?);
        }
        exports.push(ModuleExports {
            exports_index,
            exports_flags,
            exports_to,
        });
    }

    let open_n = reader.read_u16()? as usize;
    let mut opens = Vec::with_capacity(open_n.min(256));
    for _ in 0..open_n {
        let opens_index = reader.read_u16()?;
        let opens_flags = reader.read_u16()?;
        let to_n = reader.read_u16()? as usize;
        let mut opens_to = Vec::with_capacity(to_n.min(64));
        for _ in 0..to_n {
            opens_to.push(reader.read_u16()?);
        }
        opens.push(ModuleOpens {
            opens_index,
            opens_flags,
            opens_to,
        });
    }

    let uses_n = reader.read_u16()? as usize;
    let mut uses = Vec::with_capacity(uses_n.min(256));
    for _ in 0..uses_n {
        uses.push(reader.read_u16()?);
    }

    let prov_n = reader.read_u16()? as usize;
    let mut provides = Vec::with_capacity(prov_n.min(256));
    for _ in 0..prov_n {
        let provides_index = reader.read_u16()?;
        let with_n = reader.read_u16()? as usize;
        let mut provides_with = Vec::with_capacity(with_n.min(64));
        for _ in 0..with_n {
            provides_with.push(reader.read_u16()?);
        }
        provides.push(ModuleProvides {
            provides_index,
            provides_with,
        });
    }

    Ok(ModuleAttribute {
        module_name_index,
        module_flags,
        module_version_index,
        requires,
        exports,
        opens,
        uses,
        provides,
    })
}
