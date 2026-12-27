use std::borrow::Cow;

use crate::error::{ClassFileError, Result};
use crate::mutf8::Mutf8Str;
use crate::reader::ByteReader;

/// A single entry in the JVM constant pool (JVMS §4.4).
#[derive(Debug, Clone, Copy)]
pub enum CpEntry<'a> {
    /// Index 0 or the unusable second slot after `Long`/`Double`.
    Empty,
    Utf8(Mutf8Str<'a>),
    Integer(i32),
    Float(f32),
    Long(i64),
    Double(f64),
    Class {
        name_index: u16,
    },
    String {
        string_index: u16,
    },
    Fieldref {
        class_index: u16,
        name_and_type_index: u16,
    },
    Methodref {
        class_index: u16,
        name_and_type_index: u16,
    },
    InterfaceMethodref {
        class_index: u16,
        name_and_type_index: u16,
    },
    NameAndType {
        name_index: u16,
        descriptor_index: u16,
    },
    MethodHandle {
        reference_kind: u8,
        reference_index: u16,
    },
    MethodType {
        descriptor_index: u16,
    },
    Dynamic {
        bootstrap_method_attr_index: u16,
        name_and_type_index: u16,
    },
    InvokeDynamic {
        bootstrap_method_attr_index: u16,
        name_and_type_index: u16,
    },
    Module {
        name_index: u16,
    },
    Package {
        name_index: u16,
    },
}

/// 1-indexed zero-copy constant pool.
#[derive(Debug, Clone)]
pub struct ConstantPool<'a> {
    entries: Vec<CpEntry<'a>>,
}

impl<'a> ConstantPool<'a> {
    pub fn parse(reader: &mut ByteReader<'a>) -> Result<Self> {
        let count = reader.read_u16()? as usize;
        if count == 0 {
            return Ok(Self {
                entries: vec![CpEntry::Empty],
            });
        }
        let mut entries = Vec::with_capacity(count);
        entries.push(CpEntry::Empty);

        let mut i = 1usize;
        while i < count {
            let tag_offset = reader.pos();
            let tag = reader.read_u8()?;
            let entry = match tag {
                1 => {
                    let len = reader.read_u16()? as usize;
                    let bytes = reader.read_slice(len)?;
                    CpEntry::Utf8(Mutf8Str::from_bytes(bytes))
                }
                3 => CpEntry::Integer(reader.read_i32()?),
                4 => CpEntry::Float(reader.read_f32()?),
                5 => {
                    let v = reader.read_i64()?;
                    entries.push(CpEntry::Long(v));
                    if i + 1 < count {
                        entries.push(CpEntry::Empty);
                    }
                    i += 2;
                    continue;
                }
                6 => {
                    let v = reader.read_f64()?;
                    entries.push(CpEntry::Double(v));
                    if i + 1 < count {
                        entries.push(CpEntry::Empty);
                    }
                    i += 2;
                    continue;
                }
                7 => CpEntry::Class {
                    name_index: reader.read_u16()?,
                },
                8 => CpEntry::String {
                    string_index: reader.read_u16()?,
                },
                9 => CpEntry::Fieldref {
                    class_index: reader.read_u16()?,
                    name_and_type_index: reader.read_u16()?,
                },
                10 => CpEntry::Methodref {
                    class_index: reader.read_u16()?,
                    name_and_type_index: reader.read_u16()?,
                },
                11 => CpEntry::InterfaceMethodref {
                    class_index: reader.read_u16()?,
                    name_and_type_index: reader.read_u16()?,
                },
                12 => CpEntry::NameAndType {
                    name_index: reader.read_u16()?,
                    descriptor_index: reader.read_u16()?,
                },
                15 => CpEntry::MethodHandle {
                    reference_kind: reader.read_u8()?,
                    reference_index: reader.read_u16()?,
                },
                16 => CpEntry::MethodType {
                    descriptor_index: reader.read_u16()?,
                },
                17 => CpEntry::Dynamic {
                    bootstrap_method_attr_index: reader.read_u16()?,
                    name_and_type_index: reader.read_u16()?,
                },
                18 => CpEntry::InvokeDynamic {
                    bootstrap_method_attr_index: reader.read_u16()?,
                    name_and_type_index: reader.read_u16()?,
                },
                19 => CpEntry::Module {
                    name_index: reader.read_u16()?,
                },
                20 => CpEntry::Package {
                    name_index: reader.read_u16()?,
                },
                _ => {
                    return Err(ClassFileError::UnknownCpTag {
                        tag,
                        index: i as u16,
                        offset: tag_offset,
                    });
                }
            };
            entries.push(entry);
            i += 1;
        }

        Ok(Self { entries })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.len() <= 1
    }

    #[inline]
    pub fn entries(&self) -> &[CpEntry<'a>] {
        &self.entries
    }

    #[inline]
    pub fn get(&self, index: u16) -> Result<&CpEntry<'a>> {
        self.entries
            .get(index as usize)
            .ok_or(ClassFileError::InvalidCpIndex {
                index,
                pool_len: self.entries.len(),
            })
    }

    pub fn get_mutf8(&self, index: u16) -> Result<Mutf8Str<'a>> {
        match *self.get(index)? {
            CpEntry::Utf8(s) => Ok(s),
            _ => Err(ClassFileError::UnexpectedCpKind {
                index,
                expected: "Utf8",
            }),
        }
    }

    pub fn get_str(&self, index: u16) -> Result<Cow<'a, str>> {
        Ok(self.get_mutf8(index)?.decode())
    }

    pub fn get_class_name(&self, index: u16) -> Result<Cow<'a, str>> {
        match *self.get(index)? {
            CpEntry::Class { name_index } => self.get_str(name_index),
            _ => Err(ClassFileError::UnexpectedCpKind {
                index,
                expected: "Class",
            }),
        }
    }

    pub fn get_name_and_type(&self, index: u16) -> Result<(Cow<'a, str>, Cow<'a, str>)> {
        match *self.get(index)? {
            CpEntry::NameAndType {
                name_index,
                descriptor_index,
            } => Ok((self.get_str(name_index)?, self.get_str(descriptor_index)?)),
            _ => Err(ClassFileError::UnexpectedCpKind {
                index,
                expected: "NameAndType",
            }),
        }
    }

    pub fn get_member_ref(&self, index: u16) -> Result<(Cow<'a, str>, Cow<'a, str>, Cow<'a, str>)> {
        let (class_index, nat_index) = match *self.get(index)? {
            CpEntry::Fieldref {
                class_index,
                name_and_type_index,
            }
            | CpEntry::Methodref {
                class_index,
                name_and_type_index,
            }
            | CpEntry::InterfaceMethodref {
                class_index,
                name_and_type_index,
            } => (class_index, name_and_type_index),
            _ => {
                return Err(ClassFileError::UnexpectedCpKind {
                    index,
                    expected: "Fieldref/Methodref/InterfaceMethodref",
                });
            }
        };
        let owner = self.get_class_name(class_index)?;
        let (name, desc) = self.get_name_and_type(nat_index)?;
        Ok((owner, name, desc))
    }
}
