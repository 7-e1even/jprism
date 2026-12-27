use crate::error::{ClassFileError, Result};
use crate::reader::ByteReader;

/// Decoded JVM bytecode instruction with its byte offset (`pc`).
#[derive(Debug, Clone)]
pub struct DecodedInstruction {
    pub pc: u32,
    pub opcode: u8,
    pub operand: Operand,
}

#[derive(Debug, Clone)]
pub enum Operand {
    None,
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    I32(i32),
    Iinc { index: u16, value: i16 },
    InvokeInterface { index: u16, count: u8 },
    InvokeDynamic { index: u16 },
    MultiANewArray { index: u16, dimensions: u8 },
    TableSwitch {
        default_offset: i32,
        low: i32,
        high: i32,
        offsets: Vec<i32>,
    },
    LookupSwitch {
        default_offset: i32,
        pairs: Vec<(i32, i32)>,
    },
    Wide {
        sub_opcode: u8,
        index: u16,
        iinc_value: Option<i16>,
    },
}

/// Zero-copy streaming JVM bytecode decoder.
pub struct InstructionIter<'a> {
    reader: ByteReader<'a>,
}

impl<'a> InstructionIter<'a> {
    #[inline]
    pub const fn new(code: &'a [u8]) -> Self {
        Self {
            reader: ByteReader::new(code),
        }
    }

    pub fn next_instruction(&mut self) -> Result<Option<DecodedInstruction>> {
        if self.reader.is_empty() {
            return Ok(None);
        }
        let pc = self.reader.pos() as u32;
        let opcode = self.reader.read_u8()?;
        let operand = match opcode {
            // 1-byte signed immediate
            0x10 /* bipush */ => Operand::I8(self.reader.read_i8()?),
            // 2-byte signed immediate
            0x11 /* sipush */ => Operand::I16(self.reader.read_i16()?),
            // 1-byte unsigned immediate / local index / cp index / atype
            0x12 /* ldc */
            | 0x15..=0x19 /* iload..aload */
            | 0x36..=0x3A /* istore..astore */
            | 0xA9 /* ret */
            | 0xBC /* newarray */ => Operand::U8(self.reader.read_u8()?),
            // 2-byte cp index
            0x13 /* ldc_w */
            | 0x14 /* ldc2_w */
            | 0xB2..=0xB8 /* getstatic..invokestatic */
            | 0xBB /* new */
            | 0xBD /* anewarray */
            | 0xC0 /* checkcast */
            | 0xC1 /* instanceof */ => Operand::U16(self.reader.read_u16()?),
            // 2-byte branch offset
            0x99..=0xA8 /* ifeq..jsr */
            | 0xC6 /* ifnull */
            | 0xC7 /* ifnonnull */ => Operand::I16(self.reader.read_i16()?),
            // 4-byte branch offset
            0xC8 /* goto_w */ | 0xC9 /* jsr_w */ => Operand::I32(self.reader.read_i32()?),
            // iinc
            0x84 => Operand::Iinc {
                index: self.reader.read_u8()? as u16,
                value: self.reader.read_i8()? as i16,
            },
            // invokeinterface
            0xB9 => {
                let index = self.reader.read_u16()?;
                let count = self.reader.read_u8()?;
                let _zero = self.reader.read_u8()?;
                Operand::InvokeInterface { index, count }
            }
            // invokedynamic
            0xBA => {
                let index = self.reader.read_u16()?;
                let _zero = self.reader.read_u16()?;
                Operand::InvokeDynamic { index }
            }
            // multianewarray
            0xC5 => Operand::MultiANewArray {
                index: self.reader.read_u16()?,
                dimensions: self.reader.read_u8()?,
            },
            // tableswitch (4-byte aligned after opcode)
            0xAA => {
                let pad = (4 - (self.reader.pos() % 4)) % 4;
                self.reader.skip(pad)?;
                let default_offset = self.reader.read_i32()?;
                let low = self.reader.read_i32()?;
                let high = self.reader.read_i32()?;
                let count = high
                    .checked_sub(low)
                    .and_then(|d| d.checked_add(1))
                    .ok_or(ClassFileError::MalformedAttribute {
                        name: "Code".to_string(),
                        offset: pc as usize,
                        detail: "invalid tableswitch bounds",
                    })?;
                if count < 0 || (count as usize) * 4 > self.reader.remaining() {
                    return Err(ClassFileError::MalformedAttribute {
                        name: "Code".to_string(),
                        offset: pc as usize,
                        detail: "tableswitch count exceeds code length",
                    });
                }
                let mut offsets = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    offsets.push(self.reader.read_i32()?);
                }
                Operand::TableSwitch {
                    default_offset,
                    low,
                    high,
                    offsets,
                }
            }
            // lookupswitch (4-byte aligned after opcode)
            0xAB => {
                let pad = (4 - (self.reader.pos() % 4)) % 4;
                self.reader.skip(pad)?;
                let default_offset = self.reader.read_i32()?;
                let npairs = self.reader.read_i32()?;
                if npairs < 0 || (npairs as usize) * 8 > self.reader.remaining() {
                    return Err(ClassFileError::MalformedAttribute {
                        name: "Code".to_string(),
                        offset: pc as usize,
                        detail: "lookupswitch npairs exceeds code length",
                    });
                }
                let mut pairs = Vec::with_capacity(npairs as usize);
                for _ in 0..npairs {
                    let key = self.reader.read_i32()?;
                    let offset = self.reader.read_i32()?;
                    pairs.push((key, offset));
                }
                Operand::LookupSwitch {
                    default_offset,
                    pairs,
                }
            }
            // wide
            0xC4 => {
                let sub_opcode = self.reader.read_u8()?;
                let index = self.reader.read_u16()?;
                let iinc_value = if sub_opcode == 0x84 {
                    Some(self.reader.read_i16()?)
                } else {
                    None
                };
                Operand::Wide {
                    sub_opcode,
                    index,
                    iinc_value,
                }
            }
            _ => Operand::None,
        };
        Ok(Some(DecodedInstruction {
            pc,
            opcode,
            operand,
        }))
    }
}
