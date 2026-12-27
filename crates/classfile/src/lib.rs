//! Zero-copy JVM `.class` file parser supporting Java 1.1 through Java 27.

pub mod attribute;
pub mod bytecode;
pub mod cp;
pub mod error;
pub mod flags;
pub mod info;
pub mod mutf8;
pub mod reader;

use std::borrow::Cow;

use attribute::{parse_attributes, Attribute};
use cp::ConstantPool;
use error::{ClassFileError, Result};
use flags::{ClassFlags, FieldFlags, MethodFlags};
use reader::ByteReader;

pub const CLASS_MAGIC: u32 = 0xCAFE_BABE;

#[derive(Debug, Clone)]
pub struct ClassFile<'a> {
    pub minor_version: u16,
    pub major_version: u16,
    pub constant_pool: ConstantPool<'a>,
    pub access_flags: ClassFlags,
    pub this_class: u16,
    pub super_class: u16,
    pub interfaces: Vec<u16>,
    pub fields: Vec<FieldInfo<'a>>,
    pub methods: Vec<MethodInfo<'a>>,
    pub attributes: Vec<Attribute<'a>>,
}

#[derive(Debug, Clone)]
pub struct FieldInfo<'a> {
    pub access_flags: FieldFlags,
    pub name_index: u16,
    pub descriptor_index: u16,
    pub attributes: Vec<Attribute<'a>>,
}

#[derive(Debug, Clone)]
pub struct MethodInfo<'a> {
    pub access_flags: MethodFlags,
    pub name_index: u16,
    pub descriptor_index: u16,
    pub attributes: Vec<Attribute<'a>>,
}

impl<'a> ClassFile<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut reader = ByteReader::new(bytes);
        let magic = reader.read_u32()?;
        if magic != CLASS_MAGIC {
            return Err(ClassFileError::InvalidMagic(magic));
        }

        let minor_version = reader.read_u16()?;
        let major_version = reader.read_u16()?;
        let constant_pool = ConstantPool::parse(&mut reader)?;
        let access_flags = ClassFlags(reader.read_u16()?);
        let this_class = reader.read_u16()?;
        let super_class = reader.read_u16()?;

        let iface_count = reader.read_u16()? as usize;
        let mut interfaces = Vec::with_capacity(iface_count.min(256));
        for _ in 0..iface_count {
            interfaces.push(reader.read_u16()?);
        }

        let field_count = reader.read_u16()? as usize;
        let mut fields = Vec::with_capacity(field_count.min(512));
        for _ in 0..field_count {
            let access_flags = FieldFlags(reader.read_u16()?);
            let name_index = reader.read_u16()?;
            let descriptor_index = reader.read_u16()?;
            let attributes = parse_attributes(&mut reader, &constant_pool, 0)?;
            fields.push(FieldInfo {
                access_flags,
                name_index,
                descriptor_index,
                attributes,
            });
        }

        let method_count = reader.read_u16()? as usize;
        let mut methods = Vec::with_capacity(method_count.min(512));
        for _ in 0..method_count {
            let access_flags = MethodFlags(reader.read_u16()?);
            let name_index = reader.read_u16()?;
            let descriptor_index = reader.read_u16()?;
            let attributes = parse_attributes(&mut reader, &constant_pool, 0)?;
            methods.push(MethodInfo {
                access_flags,
                name_index,
                descriptor_index,
                attributes,
            });
        }

        let attributes = parse_attributes(&mut reader, &constant_pool, 0)?;

        Ok(Self {
            minor_version,
            major_version,
            constant_pool,
            access_flags,
            this_class,
            super_class,
            interfaces,
            fields,
            methods,
            attributes,
        })
    }

    pub fn this_class_name(&self) -> Result<Cow<'a, str>> {
        self.constant_pool.get_class_name(self.this_class)
    }

    pub fn super_class_name(&self) -> Option<Cow<'a, str>> {
        if self.super_class == 0 {
            None
        } else {
            self.constant_pool.get_class_name(self.super_class).ok()
        }
    }
}
