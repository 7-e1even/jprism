//! JVMS §4.7.9.1 Generic Signature parser and formatter (`ClassSignature`, `MethodSignature`, `FieldSignature`).

use crate::descriptor::JType;

const MAX_SIG_DEPTH: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeParam {
    pub name: String,
    pub class_bound: Option<JavaTypeSig>,
    pub interface_bounds: Vec<JavaTypeSig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeArg {
    Any,                      // `*`
    Exact(JavaTypeSig),       // `T`
    Extends(JavaTypeSig),     // `+T`
    Super(JavaTypeSig),       // `-T`
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassTypeSegment {
    pub name: String,
    pub type_args: Vec<TypeArg>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassTypeSig {
    /// Package + first segment with `/` separators (e.g. `"java/util/Map"`).
    pub base_internal: String,
    pub base_args: Vec<TypeArg>,
    /// Inner class suffix segments (after `.` in JVMS signature).
    pub suffixes: Vec<ClassTypeSegment>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JavaTypeSig {
    Primitive(JType),
    Class(ClassTypeSig),
    TypeVar(String),
    Array(Box<JavaTypeSig>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassSignature {
    pub type_params: Vec<TypeParam>,
    pub super_class: ClassTypeSig,
    pub interfaces: Vec<ClassTypeSig>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MethodSignature {
    pub type_params: Vec<TypeParam>,
    pub params: Vec<JavaTypeSig>,
    pub return_type: JavaTypeSig,
    pub throws: Vec<JavaTypeSig>,
}

struct SigParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SigParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn eat(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn read_until(&mut self, stop: &[u8]) -> Option<String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if stop.contains(&b) {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .ok()
            .map(|s| s.to_string())
    }

    fn parse_type_params(&mut self, depth: usize) -> Option<Vec<TypeParam>> {
        if depth > MAX_SIG_DEPTH || !self.eat(b'<') {
            return Some(Vec::new());
        }
        let mut params = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'>' {
                self.pos += 1;
                return Some(params);
            }
            let name = self.read_until(b":")?;
            if !self.eat(b':') {
                return None;
            }
            // Class bound is optional if next byte is `:` (interface bound directly)
            let class_bound = if matches!(self.peek(), Some(b'L' | b'T' | b'[')) {
                Some(self.parse_ref_type(depth + 1)?)
            } else {
                None
            };
            let mut interface_bounds = Vec::new();
            while self.eat(b':') {
                interface_bounds.push(self.parse_ref_type(depth + 1)?);
            }
            params.push(TypeParam {
                name,
                class_bound,
                interface_bounds,
            });
        }
        None
    }

    fn parse_type_args(&mut self, depth: usize) -> Option<Vec<TypeArg>> {
        if depth > MAX_SIG_DEPTH || !self.eat(b'<') {
            return Some(Vec::new());
        }
        let mut args = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'>' {
                self.pos += 1;
                return Some(args);
            }
            match b {
                b'*' => {
                    self.pos += 1;
                    args.push(TypeArg::Any);
                }
                b'+' => {
                    self.pos += 1;
                    args.push(TypeArg::Extends(self.parse_ref_type(depth + 1)?));
                }
                b'-' => {
                    self.pos += 1;
                    args.push(TypeArg::Super(self.parse_ref_type(depth + 1)?));
                }
                _ => {
                    args.push(TypeArg::Exact(self.parse_ref_type(depth + 1)?));
                }
            }
        }
        None
    }

    fn parse_class_type(&mut self, depth: usize) -> Option<ClassTypeSig> {
        if depth > MAX_SIG_DEPTH || !self.eat(b'L') {
            return None;
        }
        let base_internal = self.read_until(b"<.;")?;
        let base_args = if self.peek() == Some(b'<') {
            self.parse_type_args(depth + 1)?
        } else {
            Vec::new()
        };
        let mut suffixes = Vec::new();
        while self.eat(b'.') {
            let seg_name = self.read_until(b"<.;")?;
            let type_args = if self.peek() == Some(b'<') {
                self.parse_type_args(depth + 1)?
            } else {
                Vec::new()
            };
            suffixes.push(ClassTypeSegment {
                name: seg_name,
                type_args,
            });
        }
        if !self.eat(b';') {
            return None;
        }
        Some(ClassTypeSig {
            base_internal,
            base_args,
            suffixes,
        })
    }

    fn parse_ref_type(&mut self, depth: usize) -> Option<JavaTypeSig> {
        if depth > MAX_SIG_DEPTH {
            return None;
        }
        match self.peek()? {
            b'L' => Some(JavaTypeSig::Class(self.parse_class_type(depth + 1)?)),
            b'T' => {
                self.pos += 1;
                let name = self.read_until(b";")?;
                if !self.eat(b';') {
                    return None;
                }
                Some(JavaTypeSig::TypeVar(name))
            }
            b'[' => {
                self.pos += 1;
                let elem = self.parse_java_type(depth + 1)?;
                Some(JavaTypeSig::Array(Box::new(elem)))
            }
            _ => None,
        }
    }

    fn parse_java_type(&mut self, depth: usize) -> Option<JavaTypeSig> {
        if depth > MAX_SIG_DEPTH {
            return None;
        }
        match self.peek()? {
            b'Z' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Boolean)) }
            b'B' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Byte)) }
            b'C' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Char)) }
            b'S' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Short)) }
            b'I' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Int)) }
            b'J' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Long)) }
            b'F' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Float)) }
            b'D' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Double)) }
            b'V' => { self.next_byte(); Some(JavaTypeSig::Primitive(JType::Void)) }
            _ => self.parse_ref_type(depth + 1),
        }
    }
}

pub fn parse_class_signature(sig: &str) -> Option<ClassSignature> {
    let mut p = SigParser::new(sig);
    let type_params = if p.peek() == Some(b'<') {
        p.parse_type_params(0)?
    } else {
        Vec::new()
    };
    let super_class = p.parse_class_type(0)?;
    let mut interfaces = Vec::new();
    while p.peek() == Some(b'L') {
        interfaces.push(p.parse_class_type(0)?);
    }
    Some(ClassSignature {
        type_params,
        super_class,
        interfaces,
    })
}

pub fn parse_field_signature(sig: &str) -> Option<JavaTypeSig> {
    let mut p = SigParser::new(sig);
    p.parse_java_type(0)
}

pub fn parse_method_signature(sig: &str) -> Option<MethodSignature> {
    let mut p = SigParser::new(sig);
    let type_params = if p.peek() == Some(b'<') {
        p.parse_type_params(0)?
    } else {
        Vec::new()
    };
    if !p.eat(b'(') {
        return None;
    }
    let mut params = Vec::new();
    while let Some(b) = p.peek() {
        if b == b')' {
            p.pos += 1;
            break;
        }
        params.push(p.parse_java_type(0)?);
    }
    let return_type = p.parse_java_type(0)?;
    let mut throws = Vec::new();
    while p.eat(b'^') {
        throws.push(p.parse_ref_type(0)?);
    }
    Some(MethodSignature {
        type_params,
        params,
        return_type,
        throws,
    })
}

/// Format a `TypeParam` list (`<T extends Number & Comparable<T>>`).
pub fn format_type_params<F>(params: &[TypeParam], fmt_class: &F) -> String
where
    F: Fn(&str) -> String,
{
    if params.is_empty() {
        return String::new();
    }
    let parts: Vec<String> = params
        .iter()
        .map(|tp| {
            let mut bounds = Vec::new();
            if let Some(ref cb) = tp.class_bound {
                let is_obj = matches!(
                    cb,
                    JavaTypeSig::Class(c)
                        if c.base_internal == "java/lang/Object"
                            && c.base_args.is_empty()
                            && c.suffixes.is_empty()
                );
                if !is_obj || tp.interface_bounds.is_empty() {
                    if !is_obj {
                        bounds.push(format_type_sig(cb, fmt_class));
                    }
                }
            }
            for ib in &tp.interface_bounds {
                bounds.push(format_type_sig(ib, fmt_class));
            }
            if bounds.is_empty() {
                tp.name.clone()
            } else {
                format!("{} extends {}", tp.name, bounds.join(" & "))
            }
        })
        .collect();
    format!("<{}>", parts.join(", "))
}

pub fn format_class_type_sig<F>(ct: &ClassTypeSig, fmt_class: &F) -> String
where
    F: Fn(&str) -> String,
{
    let mut s = fmt_class(&ct.base_internal);
    if !ct.base_args.is_empty() {
        let args: Vec<String> = ct
            .base_args
            .iter()
            .map(|a| format_type_arg(a, fmt_class))
            .collect();
        s.push('<');
        s.push_str(&args.join(", "));
        s.push('>');
    }
    for seg in &ct.suffixes {
        s.push('.');
        s.push_str(&seg.name);
        if !seg.type_args.is_empty() {
            let args: Vec<String> = seg
                .type_args
                .iter()
                .map(|a| format_type_arg(a, fmt_class))
                .collect();
            s.push('<');
            s.push_str(&args.join(", "));
            s.push('>');
        }
    }
    s
}

pub fn format_type_arg<F>(arg: &TypeArg, fmt_class: &F) -> String
where
    F: Fn(&str) -> String,
{
    match arg {
        TypeArg::Any => "?".to_string(),
        TypeArg::Exact(t) => format_type_sig(t, fmt_class),
        TypeArg::Extends(t) => format!("? extends {}", format_type_sig(t, fmt_class)),
        TypeArg::Super(t) => format!("? super {}", format_type_sig(t, fmt_class)),
    }
}

pub fn format_type_sig<F>(sig: &JavaTypeSig, fmt_class: &F) -> String
where
    F: Fn(&str) -> String,
{
    match sig {
        JavaTypeSig::Primitive(p) => match p {
            JType::Void => "void",
            JType::Boolean => "boolean",
            JType::Byte => "byte",
            JType::Char => "char",
            JType::Short => "short",
            JType::Int => "int",
            JType::Long => "long",
            JType::Float => "float",
            JType::Double => "double",
            _ => "Object",
        }
        .to_string(),
        JavaTypeSig::Class(c) => format_class_type_sig(c, fmt_class),
        JavaTypeSig::TypeVar(n) => n.clone(),
        JavaTypeSig::Array(inner) => format!("{}[]", format_type_sig(inner, fmt_class)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_class_and_method_generic_signatures() {
        let cs = parse_class_signature(
            "<T:Ljava/lang/Number;:Ljava/lang/Comparable<TT;>;>Ljava/lang/Object;Ljava/lang/Comparable<LFoo<TT;>;>;",
        )
        .unwrap();
        assert_eq!(cs.type_params.len(), 1);
        assert_eq!(cs.type_params[0].name, "T");
        assert_eq!(cs.interfaces.len(), 1);
        let fmt = |s: &str| s.rsplit('/').next().unwrap_or(s).to_string();
        assert_eq!(
            format_type_params(&cs.type_params, &fmt),
            "<T extends Number & Comparable<T>>"
        );
        assert_eq!(
            format_class_type_sig(&cs.interfaces[0], &fmt),
            "Comparable<Foo<T>>"
        );

        let ms = parse_method_signature(
            "<R:Ljava/lang/Object;>(Ljava/util/List<+Ljava/lang/Number;>;[TT;)Ljava/util/Map<Ljava/lang/String;TR;>;^Ljava/io/IOException;",
        )
        .unwrap();
        assert_eq!(ms.type_params.len(), 1);
        assert_eq!(ms.params.len(), 2);
        assert_eq!(ms.throws.len(), 1);
        assert_eq!(
            format_type_sig(&ms.return_type, &fmt),
            "Map<String, R>"
        );
    }
}
