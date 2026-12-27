use serde::Serialize;

use crate::attribute::{Annotation, Attribute};
use crate::ClassFile;

#[derive(Debug, Clone, Serialize)]
pub struct ClassInfo {
    pub class_name: String,
    pub super_name: Option<String>,
    pub interfaces: Vec<String>,
    pub major_version: u16,
    pub minor_version: u16,
    pub java_version: String,
    pub access_flags: Vec<&'static str>,
    pub constant_pool_count: usize,
    pub source_file: Option<String>,
    pub signature: Option<String>,
    pub annotations: Vec<String>,
    pub fields: Vec<FieldSummary>,
    pub methods: Vec<MethodSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FieldSummary {
    pub name: String,
    pub descriptor: String,
    pub signature: Option<String>,
    pub access_flags: Vec<&'static str>,
    pub annotations: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MethodSummary {
    pub name: String,
    pub descriptor: String,
    pub signature: Option<String>,
    pub access_flags: Vec<&'static str>,
    pub annotations: Vec<String>,
    pub code_bytes: Option<usize>,
}

pub fn java_version_name(major: u16) -> String {
    match major {
        45 => "Java 1.1".to_string(),
        46 => "Java 1.2".to_string(),
        47 => "Java 1.3".to_string(),
        48 => "Java 1.4".to_string(),
        49 => "Java 5".to_string(),
        50 => "Java 6".to_string(),
        51 => "Java 7".to_string(),
        52 => "Java 8".to_string(),
        n if n >= 53 => format!("Java {}", n - 44),
        n => format!("unknown({n})"),
    }
}

fn collect_annotations(attrs: &[Attribute<'_>], cf: &ClassFile<'_>) -> Vec<String> {
    let mut out = Vec::new();
    for attr in attrs {
        let list: &[Annotation] = match attr {
            Attribute::RuntimeVisibleAnnotations(v) | Attribute::RuntimeInvisibleAnnotations(v) => {
                v
            }
            _ => continue,
        };
        for ann in list {
            if let Ok(desc) = cf.constant_pool.get_str(ann.type_index) {
                let pretty = desc
                    .strip_prefix('L')
                    .and_then(|s| s.strip_suffix(';'))
                    .map(|s| s.replace('/', "."))
                    .unwrap_or_else(|| desc.into_owned());
                out.push(format!("@{pretty}"));
            }
        }
    }
    out
}

fn find_signature(attrs: &[Attribute<'_>], cf: &ClassFile<'_>) -> Option<String> {
    attrs.iter().find_map(|a| match *a {
        Attribute::Signature(idx) => cf.constant_pool.get_str(idx).ok().map(|s| s.into_owned()),
        _ => None,
    })
}

impl ClassFile<'_> {
    pub fn info(&self) -> ClassInfo {
        let class_name = self
            .this_class_name()
            .map(|s| s.into_owned())
            .unwrap_or_default();
        let super_name = self.super_class_name().map(|s| s.into_owned());
        let interfaces = self
            .interfaces
            .iter()
            .filter_map(|&idx| self.constant_pool.get_class_name(idx).ok())
            .map(|s| s.into_owned())
            .collect();
        let source_file = self.attributes.iter().find_map(|a| match *a {
            Attribute::SourceFile(idx) => {
                self.constant_pool.get_str(idx).ok().map(|s| s.into_owned())
            }
            _ => None,
        });

        let fields = self
            .fields
            .iter()
            .map(|f| FieldSummary {
                name: self
                    .constant_pool
                    .get_str(f.name_index)
                    .map(|s| s.into_owned())
                    .unwrap_or_default(),
                descriptor: self
                    .constant_pool
                    .get_str(f.descriptor_index)
                    .map(|s| s.into_owned())
                    .unwrap_or_default(),
                signature: find_signature(&f.attributes, self),
                access_flags: f.access_flags.names(),
                annotations: collect_annotations(&f.attributes, self),
            })
            .collect();

        let methods = self
            .methods
            .iter()
            .map(|m| {
                let code_bytes = m.attributes.iter().find_map(|a| match a {
                    Attribute::Code(c) => Some(c.code.len()),
                    _ => None,
                });
                MethodSummary {
                    name: self
                        .constant_pool
                        .get_str(m.name_index)
                        .map(|s| s.into_owned())
                        .unwrap_or_default(),
                    descriptor: self
                        .constant_pool
                        .get_str(m.descriptor_index)
                        .map(|s| s.into_owned())
                        .unwrap_or_default(),
                    signature: find_signature(&m.attributes, self),
                    access_flags: m.access_flags.names(),
                    annotations: collect_annotations(&m.attributes, self),
                    code_bytes,
                }
            })
            .collect();

        ClassInfo {
            class_name,
            super_name,
            interfaces,
            major_version: self.major_version,
            minor_version: self.minor_version,
            java_version: java_version_name(self.major_version),
            access_flags: self.access_flags.names(),
            constant_pool_count: self.constant_pool.len().saturating_sub(1),
            source_file,
            signature: find_signature(&self.attributes, self),
            annotations: collect_annotations(&self.attributes, self),
            fields,
            methods,
        }
    }
}
