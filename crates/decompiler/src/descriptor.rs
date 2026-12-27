use crate::error::{DecompileError, Result};

/// JVM / Java type representation used throughout SSA IR, type inference, and code emission.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum JType {
    /// Unknown / unconstrained type during inference.
    Unknown,
    /// Type of the `null` literal (assignable to any reference type).
    Null,
    /// `void` (valid only as a method return type).
    Void,
    /// `boolean` (`Z`)
    Boolean,
    /// `byte` (`B`)
    Byte,
    /// `char` (`C`)
    Char,
    /// `short` (`S`)
    Short,
    /// `int` (`I`)
    Int,
    /// `long` (`J`)
    Long,
    /// `float` (`F`)
    Float,
    /// `double` (`D`)
    Double,
    /// Reference class or interface type, using JVM internal name (e.g. `"java/lang/String"`).
    Object(String),
    /// Array type with element type and nesting level (`dims >= 1`).
    /// Element is never itself `Array`.
    Array { elem: Box<JType>, dims: u8 },
}

impl JType {
    pub fn object(internal_name: impl Into<String>) -> Self {
        Self::Object(internal_name.into())
    }

    pub fn java_lang_object() -> Self {
        Self::Object("java/lang/Object".to_string())
    }

    pub fn java_lang_string() -> Self {
        Self::Object("java/lang/String".to_string())
    }

    pub fn java_lang_throwable() -> Self {
        Self::Object("java/lang/Throwable".to_string())
    }

    pub fn java_lang_class() -> Self {
        Self::Object("java/lang/Class".to_string())
    }

    /// Construct an array type, flattening nested `Array` elements into `dims`.
    pub fn array_of(elem: JType, extra_dims: u8) -> Self {
        match elem {
            JType::Array { elem: inner, dims } => JType::Array {
                elem: inner,
                dims: dims.saturating_add(extra_dims),
            },
            other => JType::Array {
                elem: Box::new(other),
                dims: extra_dims,
            },
        }
    }

    /// Element type when indexing once into an array.
    pub fn array_component(&self) -> Option<JType> {
        match self {
            JType::Array { elem, dims } if *dims > 1 => Some(JType::Array {
                elem: elem.clone(),
                dims: dims - 1,
            }),
            JType::Array { elem, dims: 1 } => Some((**elem).clone()),
            _ => None,
        }
    }

    /// JVM Category 2 computational type (`long` / `double` occupy 2 stack/local slots).
    #[inline]
    pub const fn is_wide(&self) -> bool {
        matches!(self, JType::Long | JType::Double)
    }

    /// Slot width in JVM local variable array / operand stack (1 or 2; 0 for void).
    #[inline]
    pub const fn slot_width(&self) -> u16 {
        match self {
            JType::Void => 0,
            JType::Long | JType::Double => 2,
            _ => 1,
        }
    }

    #[inline]
    pub const fn is_primitive(&self) -> bool {
        matches!(
            self,
            JType::Boolean
                | JType::Byte
                | JType::Char
                | JType::Short
                | JType::Int
                | JType::Long
                | JType::Float
                | JType::Double
        )
    }

    #[inline]
    pub const fn is_int_like(&self) -> bool {
        matches!(
            self,
            JType::Boolean | JType::Byte | JType::Char | JType::Short | JType::Int
        )
    }

    #[inline]
    pub const fn is_sub_int(&self) -> bool {
        matches!(self, JType::Byte | JType::Char | JType::Short)
    }

    #[inline]
    pub const fn is_float_or_double(&self) -> bool {
        matches!(self, JType::Float | JType::Double)
    }

    #[inline]
    pub const fn is_reference(&self) -> bool {
        matches!(self, JType::Object(_) | JType::Array { .. } | JType::Null)
    }

    pub fn is_string(&self) -> bool {
        matches!(self, JType::Object(s) if s == "java/lang/String")
    }

    /// Default Java zero/null initializer literal for definite assignment.
    pub fn default_literal(&self) -> &'static str {
        match self {
            JType::Boolean => "false",
            JType::Byte => "(byte) 0",
            JType::Char => "'\\000'",
            JType::Short => "(short) 0",
            JType::Int => "0",
            JType::Long => "0L",
            JType::Float => "0.0f",
            JType::Double => "0.0d",
            JType::Object(_) | JType::Array { .. } | JType::Null | JType::Unknown => "null",
            JType::Void => "null",
        }
    }

    /// Parse a JVM `CONSTANT_Class_info` name (either `"java/lang/String"` or `"[I"` / `"[Ljava/lang/String;"`).
    pub fn from_class_name(name: &str) -> Result<Self> {
        if name.starts_with('[') {
            parse_field_descriptor(name)
        } else {
            Ok(JType::Object(name.to_string()))
        }
    }

    /// Parse `newarray` atype code (JVMS §6.5 `newarray`).
    pub fn from_newarray_atype(atype: u8) -> Option<Self> {
        match atype {
            4 => Some(JType::Boolean),
            5 => Some(JType::Char),
            6 => Some(JType::Float),
            7 => Some(JType::Double),
            8 => Some(JType::Byte),
            9 => Some(JType::Short),
            10 => Some(JType::Int),
            11 => Some(JType::Long),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodDescriptor {
    pub params: Vec<JType>,
    pub return_type: JType,
}

pub fn parse_field_descriptor(desc: &str) -> Result<JType> {
    let (ty, rest) = parse_one_type(desc)?;
    if !rest.is_empty() {
        return Err(DecompileError::InvalidDescriptor(desc.to_string()));
    }
    Ok(ty)
}

pub fn parse_method_descriptor(desc: &str) -> Result<MethodDescriptor> {
    let mut s = desc
        .strip_prefix('(')
        .ok_or_else(|| DecompileError::InvalidDescriptor(desc.to_string()))?;
    let mut params = Vec::new();
    while !s.starts_with(')') {
        if s.is_empty() {
            return Err(DecompileError::InvalidDescriptor(desc.to_string()));
        }
        let (ty, rest) = parse_one_type(s)?;
        params.push(ty);
        s = rest;
    }
    let ret_str = &s[1..];
    let return_type = if ret_str == "V" {
        JType::Void
    } else {
        parse_field_descriptor(ret_str)?
    };
    Ok(MethodDescriptor {
        params,
        return_type,
    })
}

fn parse_one_type(s: &str) -> Result<(JType, &str)> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Err(DecompileError::InvalidDescriptor(s.to_string()));
    }
    match bytes[0] {
        b'Z' => Ok((JType::Boolean, &s[1..])),
        b'B' => Ok((JType::Byte, &s[1..])),
        b'C' => Ok((JType::Char, &s[1..])),
        b'S' => Ok((JType::Short, &s[1..])),
        b'I' => Ok((JType::Int, &s[1..])),
        b'J' => Ok((JType::Long, &s[1..])),
        b'F' => Ok((JType::Float, &s[1..])),
        b'D' => Ok((JType::Double, &s[1..])),
        b'V' => Ok((JType::Void, &s[1..])),
        b'L' => {
            let semi = s
                .find(';')
                .ok_or_else(|| DecompileError::InvalidDescriptor(s.to_string()))?;
            let name = &s[1..semi];
            Ok((JType::Object(name.to_string()), &s[semi + 1..]))
        }
        b'[' => {
            let mut dims = 0u8;
            let mut idx = 0usize;
            while idx < bytes.len() && bytes[idx] == b'[' {
                dims = dims.saturating_add(1);
                idx += 1;
            }
            let (elem, rest) = parse_one_type(&s[idx..])?;
            Ok((JType::array_of(elem, dims), rest))
        }
        _ => Err(DecompileError::InvalidDescriptor(s.to_string())),
    }
}

/// Split internal class name `"a/b/Foo"` into `(Some("a.b"), "Foo")`.
pub fn split_package_and_name(internal_name: &str) -> (Option<String>, String) {
    match internal_name.rfind('/') {
        Some(pos) => (
            Some(internal_name[..pos].replace('/', ".")),
            internal_name[pos + 1..].to_string(),
        ),
        None => (None, internal_name.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_method_and_array_descriptors() {
        let md = parse_method_descriptor("(I[Ljava/lang/String;[[DJZ)Ljava/util/List;").unwrap();
        assert_eq!(md.params.len(), 5);
        assert_eq!(md.params[0], JType::Int);
        assert_eq!(
            md.params[1],
            JType::array_of(JType::java_lang_string(), 1)
        );
        assert_eq!(md.params[2], JType::array_of(JType::Double, 2));
        assert_eq!(md.params[3], JType::Long);
        assert_eq!(md.params[4], JType::Boolean);
        assert_eq!(md.return_type, JType::object("java/util/List"));
    }
}
