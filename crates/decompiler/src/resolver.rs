//! Cross-class metadata index and compact offline JDK hierarchy/overload catalog.
//!
//! Enables bridged LUB type inference across sibling classes + JDK superclasses and
//! overload disambiguation without requiring a host JDK at runtime.

use std::collections::{HashMap, HashSet};

use jprism_classfile::attribute::Attribute;
use jprism_classfile::flags::{ClassFlags, FieldFlags};
use jprism_classfile::ClassFile;

use crate::descriptor::{parse_method_descriptor, JType};
use crate::signature::{
    parse_class_signature, parse_field_signature, parse_method_signature, ClassTypeSig,
    JavaTypeSig, TypeArg,
};

#[derive(Debug, Clone)]
pub struct ClassMeta {
    pub super_name: Option<String>,
    pub interfaces: Vec<String>,
    /// `(method_name, arity) -> list of parameter type lists across distinct overloads`
    pub method_overloads: HashMap<(String, usize), Vec<Vec<JType>>>,
    /// `(method_name, arity) -> whether any overload of this arity is ACC_VARARGS`
    pub method_varargs: HashSet<(String, usize)>,
    /// Whether this class/interface is `sealed` (non-empty `PermittedSubclasses` and not an enum).
    pub is_sealed: bool,
    /// If this class is a non-static member inner class (`this$0`/`this$1` synthetic outer param in `<init>`),
    /// stores the enclosing outer class's JVM internal name (e.g. `java/util/logging/LogManager`).
    pub non_static_enclosing: Option<String>,
    /// Field names on this class whose generic `FieldSignature` contains a TypeVar or Wildcard.
    pub tv_or_wildcard_fields: HashSet<String>,
    /// `(method_name, arity)` on this class whose generic `MethodSignature` has a TypeVar/Wildcard parameter.
    pub tv_or_wildcard_param_methods: HashSet<(String, usize)>,
    /// `(method_name, arity)` on this class whose generic `MethodSignature` return type has a TypeVar/Wildcard.
    pub tv_or_wildcard_return_methods: HashSet<(String, usize)>,
    /// `(method_name, arity, param_idx)` whose generic `MethodSignature` parameter is a parameterized class type.
    pub parameterized_param_positions: HashSet<(String, usize, usize)>,
    /// `(method_name, arity)` declaring method-level generic `<T, ...>` type parameters.
    pub generic_type_param_methods: HashSet<(String, usize)>,
    /// `(method_name, arity, param_idx) -> upper-bound TypeVar name` for `<M extends K> ...(M)` params.
    pub bounded_tv_param_bounds: HashMap<(String, usize, usize), String>,
    /// Direct generic `superclass` / `interfaces` signatures keyed by `base_internal` (from `ClassSignature`).
    pub class_super_sigs: HashMap<String, ClassTypeSig>,
}

fn is_synth_outer_this_name(s: &str) -> bool {
    match s.strip_prefix("this$") {
        Some(rest) => !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()),
        None => false,
    }
}

fn sig_is_parameterized_class(t: &JavaTypeSig) -> bool {
    matches!(
        t,
        JavaTypeSig::Class(ct)
            if !ct.base_args.is_empty() || ct.suffixes.iter().any(|s| !s.type_args.is_empty())
    )
}

fn sig_has_tv_or_wildcard(t: &JavaTypeSig) -> bool {
    match t {
        JavaTypeSig::Primitive(_) => false,
        JavaTypeSig::TypeVar(_) => true,
        JavaTypeSig::Array(inner) => sig_has_tv_or_wildcard(inner),
        JavaTypeSig::Class(ct) => class_sig_has_tv_or_wildcard(ct),
    }
}

fn class_sig_has_tv_or_wildcard(ct: &ClassTypeSig) -> bool {
    let check_arg = |a: &TypeArg| match a {
        TypeArg::Any | TypeArg::Extends(_) | TypeArg::Super(_) => true,
        TypeArg::Exact(t) => sig_has_tv_or_wildcard(t),
    };
    ct.base_args.iter().any(check_arg)
        || ct.suffixes.iter().any(|seg| seg.type_args.iter().any(check_arg))
}

/// Lightweight cross-class index built from a batch of `ClassFile`s (e.g. a JAR/directory).
#[derive(Debug, Default)]
pub struct ClassIndex {
    classes: HashMap<String, ClassMeta>,
    /// `package_slash -> sorted top-level simple class names` for O(1) import-shadow checks!
    package_top_simples: HashMap<String, Vec<String>>,
}

impl ClassIndex {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn from_class_files(files: &[ClassFile<'_>]) -> Self {
        let refs: Vec<&ClassFile<'_>> = files.iter().collect();
        Self::from_class_file_refs(&refs)
    }

    pub fn from_class_file_refs(files: &[&ClassFile<'_>]) -> Self {
        let mut classes = HashMap::with_capacity(files.len());
        for &cf in files {
            let Ok(name) = cf.this_class_name() else {
                continue;
            };
            let super_name = cf.super_class_name().map(|s| s.into_owned());
            let interfaces = cf
                .interfaces
                .iter()
                .filter_map(|&idx| cf.constant_pool.get_class_name(idx).ok().map(|s| s.into_owned()))
                .collect();
            let mut method_overloads: HashMap<(String, usize), Vec<Vec<JType>>> = HashMap::new();
            let mut method_varargs: HashSet<(String, usize)> = HashSet::new();
            let mut tv_or_wildcard_param_methods: HashSet<(String, usize)> = HashSet::new();
            let mut tv_or_wildcard_return_methods: HashSet<(String, usize)> = HashSet::new();
            let mut parameterized_param_positions: HashSet<(String, usize, usize)> = HashSet::new();
            let mut generic_type_param_methods: HashSet<(String, usize)> = HashSet::new();
            let mut bounded_tv_param_bounds: HashMap<(String, usize, usize), String> = HashMap::new();
            for m in &cf.methods {
                if m.access_flags.contains(jprism_classfile::flags::MethodFlags::BRIDGE) {
                    continue;
                }
                if let (Ok(mname), Ok(mdesc)) = (
                    cf.constant_pool.get_str(m.name_index),
                    cf.constant_pool.get_str(m.descriptor_index),
                ) {
                    if let Ok(md) = parse_method_descriptor(&mdesc) {
                        let key = (mname.into_owned(), md.params.len());
                        if m.access_flags.contains(jprism_classfile::flags::MethodFlags::VARARGS) {
                            method_varargs.insert(key.clone());
                        }
                        if let Some(ms) = m.attributes.iter().find_map(|a| match *a {
                            Attribute::Signature(idx) => cf
                                .constant_pool
                                .get_str(idx)
                                .ok()
                                .and_then(|s| parse_method_signature(&s)),
                            _ => None,
                        }) {
                            if ms.params.iter().any(sig_has_tv_or_wildcard) {
                                tv_or_wildcard_param_methods.insert(key.clone());
                            }
                            if sig_has_tv_or_wildcard(&ms.return_type) {
                                tv_or_wildcard_return_methods.insert(key.clone());
                            }
                            if !ms.type_params.is_empty() {
                                generic_type_param_methods.insert(key.clone());
                            }
                            // Synthetic leading params (e.g. inner-class `this$0` or enum `(String, int)`)
                            // can make `md.params.len() > ms.params.len()`. Align from the right.
                            let offset = md.params.len().saturating_sub(ms.params.len());
                            for (si, ps) in ms.params.iter().enumerate() {
                                let pi = offset + si;
                                if sig_is_parameterized_class(ps) {
                                    parameterized_param_positions.insert((
                                        key.0.clone(),
                                        key.1,
                                        pi,
                                    ));
                                }
                                if let JavaTypeSig::TypeVar(tv_name) = ps {
                                    if let Some(tp) =
                                        ms.type_params.iter().find(|tp| tp.name == *tv_name)
                                    {
                                        if tp.interface_bounds.is_empty() {
                                            if let Some(JavaTypeSig::TypeVar(bound_tv)) =
                                                &tp.class_bound
                                            {
                                                bounded_tv_param_bounds.insert(
                                                    (key.0.clone(), key.1, pi),
                                                    bound_tv.clone(),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let list = method_overloads.entry(key).or_default();
                        if !list.contains(&md.params) {
                            list.push(md.params);
                        }
                    }
                }
            }
            let mut class_super_sigs: HashMap<String, ClassTypeSig> = HashMap::new();
            if let Some(cs) = cf.attributes.iter().find_map(|a| match *a {
                Attribute::Signature(idx) => cf
                    .constant_pool
                    .get_str(idx)
                    .ok()
                    .and_then(|s| parse_class_signature(&s)),
                _ => None,
            }) {
                if !cs.super_class.base_args.is_empty()
                    || cs.super_class.suffixes.iter().any(|s| !s.type_args.is_empty())
                {
                    class_super_sigs
                        .insert(cs.super_class.base_internal.clone(), cs.super_class);
                }
                for it in cs.interfaces {
                    if !it.base_args.is_empty() || it.suffixes.iter().any(|s| !s.type_args.is_empty())
                    {
                        class_super_sigs.insert(it.base_internal.clone(), it);
                    }
                }
            }
            let is_sealed = !cf.access_flags.contains(ClassFlags::ENUM)
                && cf.attributes.iter().any(|a| match a {
                    Attribute::PermittedSubclasses(list) => !list.is_empty(),
                    _ => false,
                });
            // Detect non-static member inner class (NOT interface/enum/annotation/record, NOT anonymous)
            let is_special = cf.access_flags.contains(ClassFlags::INTERFACE)
                || cf.access_flags.contains(ClassFlags::ENUM)
                || cf.access_flags.contains(ClassFlags::ANNOTATION);
            let mut non_static_enclosing: Option<String> = None;
            if !is_special {
                for attr in &cf.attributes {
                    if let Attribute::InnerClasses(list) = attr {
                        for ii in list {
                            if ii.outer_class_info_index == 0 || ii.inner_name_index == 0 {
                                continue;
                            }
                            if let (Ok(iname), Ok(oname)) = (
                                cf.constant_pool.get_class_name(ii.inner_class_info_index),
                                cf.constant_pool.get_class_name(ii.outer_class_info_index),
                            ) {
                                if iname.as_ref() == name.as_ref()
                                    && (ii.inner_class_access_flags & 0x0008) == 0
                                {
                                    non_static_enclosing = Some(oname.into_owned());
                                    break;
                                }
                            }
                        }
                    }
                }
                // Confirm via synthetic `this$0`/`this$1`... field or ctor outer param
                if non_static_enclosing.is_some() {
                    let has_this0_or_ctor_param = cf.fields.iter().any(|f| {
                        f.access_flags.contains(FieldFlags::SYNTHETIC)
                            && cf
                                .constant_pool
                                .get_str(f.name_index)
                                .ok()
                                .map_or(false, |s| is_synth_outer_this_name(&s))
                    }) || cf.methods.iter().any(|m| {
                        cf.constant_pool.get_str(m.name_index).ok().as_deref() == Some("<init>")
                            && cf
                                .constant_pool
                                .get_str(m.descriptor_index)
                                .ok()
                                .and_then(|d| parse_method_descriptor(&d).ok())
                                .and_then(|md| md.params.first().cloned())
                                == non_static_enclosing.as_ref().map(|o| JType::Object(o.clone()))
                    });
                    if !has_this0_or_ctor_param {
                        non_static_enclosing = None;
                    }
                }
            }
            let mut tv_or_wildcard_fields = HashSet::new();
            for f in &cf.fields {
                if let Ok(fname) = cf.constant_pool.get_str(f.name_index) {
                    if let Some(sig) = f.attributes.iter().find_map(|a| match *a {
                        Attribute::Signature(idx) => cf.constant_pool.get_str(idx).ok(),
                        _ => None,
                    }) {
                        if let Some(fs) = parse_field_signature(&sig) {
                            if sig_has_tv_or_wildcard(&fs) {
                                tv_or_wildcard_fields.insert(fname.into_owned());
                            }
                        }
                    }
                }
            }
            classes.insert(
                name.into_owned(),
                ClassMeta {
                    super_name,
                    interfaces,
                    method_overloads,
                    method_varargs,
                    is_sealed,
                    non_static_enclosing,
                    tv_or_wildcard_fields,
                    tv_or_wildcard_param_methods,
                    tv_or_wildcard_return_methods,
                    parameterized_param_positions,
                    generic_type_param_methods,
                    bounded_tv_param_bounds,
                    class_super_sigs,
                },
            );
        }
        let mut pkg_sets: HashMap<String, HashSet<String>> = HashMap::new();
        for cname in classes.keys() {
            let slash_pos = cname.rfind('/').map(|p| p + 1).unwrap_or(0);
            let top = match cname[slash_pos..].find('$') {
                Some(off) => &cname[..slash_pos + off],
                None => cname.as_str(),
            };
            let (pkg_slash, simple) = match top.rfind('/') {
                Some(pos) => (&top[..pos], &top[pos + 1..]),
                None => ("", top),
            };
            pkg_sets
                .entry(pkg_slash.to_string())
                .or_default()
                .insert(simple.to_string());
        }
        let package_top_simples = pkg_sets
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect();
        Self {
            classes,
            package_top_simples,
        }
    }

    pub fn direct_super(&self, internal: &str) -> Option<&str> {
        if let Some(meta) = self.classes.get(internal) {
            if let Some(ref s) = meta.super_name {
                return Some(s.as_str());
            }
        }
        jdk_direct_super(internal)
    }

    pub fn direct_interfaces(&self, internal: &str) -> Vec<&str> {
        if let Some(meta) = self.classes.get(internal) {
            return meta.interfaces.iter().map(|s| s.as_str()).collect();
        }
        jdk_direct_interfaces(internal).to_vec()
    }

    /// Compute the closest common superclass/interface bridging sibling JAR classes into JDK hierarchy.
    pub fn common_supertype(&self, a: &str, b: &str) -> String {
        if a == b {
            return a.to_string();
        }
        if a == "java/lang/Object" || b == "java/lang/Object" {
            return "java/lang/Object".to_string();
        }

        // 1. Collect superclass chain of `a` (bridging from JAR classes into JDK catalog)
        let mut chain_a: Vec<String> = Vec::new();
        let mut set_a: HashSet<String> = HashSet::new();
        let mut cur = Some(a.to_string());
        for _ in 0..32 {
            let Some(c) = cur else { break };
            if !set_a.insert(c.clone()) {
                break;
            }
            chain_a.push(c.clone());
            cur = self.direct_super(&c).map(|s| s.to_string());
        }

        // 2. Walk superclass chain of `b` to find first common superclass!
        let mut cur_b = Some(b.to_string());
        let mut seen_b = HashSet::new();
        for _ in 0..32 {
            let Some(c) = cur_b else { break };
            if !seen_b.insert(c.clone()) {
                break;
            }
            if set_a.contains(&c) {
                if c != "java/lang/Object" {
                    return c;
                }
                break;
            }
            cur_b = self.direct_super(&c).map(|s| s.to_string());
        }

        // 3. Check direct interface subtype relation FIRST (e.g. ImmutableDescriptor implements Descriptor -> Descriptor, NOT Serializable!)
        let ifaces_a = self.collect_all_interfaces(a);
        let ifaces_b = self.collect_all_interfaces(b);
        if ifaces_b.contains(a) {
            return a.to_string();
        }
        if ifaces_a.contains(b) {
            return b.to_string();
        }
        // Then check shared ancestor interfaces (e.g. ArrayList + LinkedList -> List, HashMap + TreeMap -> Map)
        for preferred in [
            "java/util/List",
            "java/util/Set",
            "java/util/Map",
            "java/util/Queue",
            "java/util/Deque",
            "java/util/Collection",
            "java/lang/Iterable",
            "java/lang/CharSequence",
            "java/io/Closeable",
            "java/lang/AutoCloseable",
            "java/lang/Comparable",
            "java/io/Serializable",
        ] {
            if ifaces_a.contains(preferred) && ifaces_b.contains(preferred) {
                return preferred.to_string();
            }
        }
        let mut shared: Vec<String> = ifaces_a
            .iter()
            .filter(|iface| {
                ifaces_b.contains(*iface)
                    && iface.as_str() != "java/io/Serializable"
                    && iface.as_str() != "java/lang/Cloneable"
            })
            .cloned()
            .collect();
        shared.sort();
        // Keep only the MOST SPECIFIC shared interfaces (not extended by any other shared interface),
        // e.g. prefer `ResponseContent$BodyParser` over its super-interface `java/util/function/Consumer`!
        let specific: Vec<String> = shared
            .iter()
            .filter(|iface| {
                !shared.iter().any(|other| {
                    other != *iface && self.collect_all_interfaces(other).contains(*iface)
                })
            })
            .cloned()
            .collect();
        if let Some(best) = specific.first().or_else(|| shared.first()) {
            return best.clone();
        }

        "java/lang/Object".to_string()
    }

    fn collect_all_interfaces(&self, start: &str) -> HashSet<String> {
        let mut out = HashSet::new();
        out.insert(start.to_string());
        let mut stack = vec![start.to_string()];
        let mut visited = HashSet::new();
        while let Some(c) = stack.pop() {
            if !visited.insert(c.clone()) {
                continue;
            }
            if let Some(sup) = self.direct_super(&c) {
                stack.push(sup.to_string());
            }
            for iface in self.direct_interfaces(&c) {
                out.insert(iface.to_string());
                stack.push(iface.to_string());
            }
        }
        out
    }

    /// Returns true if `sub` is equal to, extends, or implements `sup` according to indexed + built-in JDK hierarchy.
    pub fn is_subtype_of(&self, sub: &str, sup: &str) -> bool {
        if sub == sup || sup == "java/lang/Object" {
            return true;
        }
        let mut cur = Some(sub.to_string());
        let mut seen = HashSet::new();
        for _ in 0..32 {
            let Some(c) = cur else { break };
            if !seen.insert(c.clone()) {
                break;
            }
            if c == sup {
                return true;
            }
            cur = self.direct_super(&c).map(|s| s.to_string());
        }
        self.collect_all_interfaces(sub).contains(sup)
    }

    /// Returns true if `internal` is present in the indexed class set.
    pub fn has_class(&self, internal: &str) -> bool {
        self.classes.contains_key(internal)
    }

    /// Return all top-level simple class names in `pkg_slash` (`""` for default package) in O(1).
    pub fn same_package_simples(&self, pkg_slash: &str) -> &[String] {
        self.package_top_simples
            .get(pkg_slash)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// If `internal` is a non-static member inner class, returns its enclosing class internal name.
    pub fn non_static_enclosing(&self, internal: &str) -> Option<&str> {
        self.classes
            .get(internal)
            .and_then(|m| m.non_static_enclosing.as_deref())
    }

    /// Returns true if `owner.name` (with `arity` params) declares a TypeVar/Wildcard parameter in its `MethodSignature`.
    pub fn method_has_tv_or_wildcard_param(
        &self,
        owner: &str,
        name: &str,
        arity: usize,
    ) -> bool {
        let mut cur = Some(owner.to_string());
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let Some(c) = cur else { break };
            if !seen.insert(c.clone()) {
                break;
            }
            if let Some(meta) = self.classes.get(&c) {
                if meta
                    .tv_or_wildcard_param_methods
                    .contains(&(name.to_string(), arity))
                {
                    return true;
                }
                cur = meta.super_name.clone();
            } else {
                break;
            }
        }
        false
    }

    /// Returns true if field `(owner, name)` has a generic `Signature` containing a TypeVar or Wildcard.
    pub fn field_has_tv_or_wildcard(&self, owner: &str, name: &str) -> bool {
        self.classes
            .get(owner)
            .map_or(false, |m| m.tv_or_wildcard_fields.contains(name))
    }

    /// Returns true if `owner.name` (with `arity` params) declares a generic return type containing
    /// a TypeVar or Wildcard.
    pub fn method_return_has_tv_or_wildcard(
        &self,
        owner: &str,
        name: &str,
        arity: usize,
    ) -> bool {
        let mut cur = Some(owner.to_string());
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let Some(c) = cur else { break };
            if !seen.insert(c.clone()) {
                break;
            }
            if let Some(meta) = self.classes.get(&c) {
                if meta
                    .tv_or_wildcard_return_methods
                    .contains(&(name.to_string(), arity))
                {
                    return true;
                }
                cur = meta.super_name.clone();
            } else {
                break;
            }
        }
        false
    }

    /// Returns true if parameter `param_idx` of `owner.name` (with `arity` params) is a
    /// parameterized class type in its generic `MethodSignature`.
    pub fn method_param_is_parameterized(
        &self,
        owner: &str,
        name: &str,
        arity: usize,
        param_idx: usize,
    ) -> bool {
        let mut cur = Some(owner.to_string());
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let Some(c) = cur else { break };
            if !seen.insert(c.clone()) {
                break;
            }
            if let Some(meta) = self.classes.get(&c) {
                if meta.parameterized_param_positions.contains(&(
                    name.to_string(),
                    arity,
                    param_idx,
                )) {
                    return true;
                }
                cur = meta.super_name.clone();
            } else {
                break;
            }
        }
        false
    }

    /// Returns true if `owner.name` (with `arity` params) declares method-level type parameters.
    pub fn method_has_type_params(&self, owner: &str, name: &str, arity: usize) -> bool {
        let mut cur = Some(owner.to_string());
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let Some(c) = cur else { break };
            if !seen.insert(c.clone()) {
                break;
            }
            if let Some(meta) = self.classes.get(&c) {
                if meta
                    .generic_type_param_methods
                    .contains(&(name.to_string(), arity))
                {
                    return true;
                }
                cur = meta.super_name.clone();
            } else {
                break;
            }
        }
        false
    }

    /// If parameter `param_idx` of `owner.name(arity)` is a method-level type variable bounded by a
    /// bare TypeVar (e.g. `<M extends K> V lookup(M)`), returns that bound TypeVar name (`"K"`).
    pub fn method_param_bounded_tv_upper_bound(
        &self,
        owner: &str,
        name: &str,
        arity: usize,
        param_idx: usize,
    ) -> Option<&str> {
        let mut cur = Some(owner.to_string());
        let mut seen = HashSet::new();
        for _ in 0..16 {
            let Some(c) = cur else { break };
            if !seen.insert(c.clone()) {
                break;
            }
            if let Some(meta) = self.classes.get(&c) {
                if let Some(b) =
                    meta.bounded_tv_param_bounds
                        .get(&(name.to_string(), arity, param_idx))
                {
                    return Some(b.as_str());
                }
                cur = meta.super_name.clone();
            } else {
                break;
            }
        }
        None
    }

    /// If `class_internal`'s `ClassSignature` directly extends/implements `target_internal` with
    /// generic type arguments, returns that `ClassTypeSig`.
    pub fn class_super_type_sig(
        &self,
        class_internal: &str,
        target_internal: &str,
    ) -> Option<&ClassTypeSig> {
        self.classes
            .get(class_internal)
            .and_then(|m| m.class_super_sigs.get(target_internal))
    }

    /// Returns true if `internal` is a `sealed` class or interface (non-enum).
    pub fn is_sealed(&self, internal: &str) -> bool {
        self.classes.get(internal).map_or(false, |m| m.is_sealed)
    }

    /// Returns true if `(owner, method_name)` has multiple overloads of the same arity
    /// (in the indexed JAR classes or known JDK overload families), meaning explicit argument
    /// casts may be needed to avoid Java overload ambiguity!
    pub fn is_overloaded(&self, owner: &str, name: &str, arity: usize) -> bool {
        if let Some(meta) = self.classes.get(owner) {
            if meta
                .method_overloads
                .get(&(name.to_string(), arity))
                .map_or(false, |v| v.len() > 1)
            {
                return true;
            }
        }
        jdk_is_overloaded(owner, name, arity)
    }

    /// Returns true if parameter `param_idx` of `(owner, name, arity)` actually differs across
    /// multiple overloads of the same arity (e.g. `foo(String, int)` vs `foo(File, int)` differs
    /// at index 0, NOT at index 1!).
    pub fn param_is_ambiguous(&self, owner: &str, name: &str, arity: usize, param_idx: usize) -> bool {
        if let Some(meta) = self.classes.get(owner) {
            if let Some(overloads) = meta.method_overloads.get(&(name.to_string(), arity)) {
                if overloads.len() <= 1 {
                    return false;
                }
                let first = overloads[0].get(param_idx);
                return overloads.iter().skip(1).any(|p| p.get(param_idx) != first);
            }
        }
        jdk_is_overloaded(owner, name, arity)
    }

    /// Returns true if `(owner, name, arity)` is known to be a varargs method.
    pub fn is_varargs(&self, owner: &str, name: &str, arity: usize) -> bool {
        if let Some(meta) = self.classes.get(owner) {
            return meta.method_varargs.contains(&(name.to_string(), arity));
        }
        false
    }

    /// Check if `ty_a` and `ty_b` share a meaningful non-Object LUB via this index.
    pub fn join_objects(&self, a: &str, b: &str) -> JType {
        JType::Object(self.common_supertype(a, b))
    }
}

/// Compact offline JDK superclass catalog (no runtime JDK needed).
pub fn jdk_direct_super(internal: &str) -> Option<&'static str> {
    Some(match internal {
        "java/lang/Object" => return None,
        // Throwable hierarchy
        "java/lang/Throwable" => "java/lang/Object",
        "java/lang/Error" | "java/lang/Exception" => "java/lang/Throwable",
        "java/lang/AssertionError"
        | "java/lang/VirtualMachineError"
        | "java/lang/LinkageError"
        | "java/lang/ExceptionInInitializerError" => "java/lang/Error",
        "java/lang/OutOfMemoryError" | "java/lang/StackOverflowError" => "java/lang/VirtualMachineError",
        "java/lang/NoClassDefFoundError"
        | "java/lang/IncompatibleClassChangeError"
        | "java/lang/UnsatisfiedLinkError"
        | "java/lang/VerifyError" => "java/lang/LinkageError",
        "java/lang/NoSuchMethodError"
        | "java/lang/NoSuchFieldError"
        | "java/lang/AbstractMethodError" => "java/lang/IncompatibleClassChangeError",
        "java/lang/RuntimeException"
        | "java/io/IOException"
        | "java/lang/ReflectiveOperationException"
        | "java/lang/InterruptedException"
        | "java/lang/CloneNotSupportedException"
        | "java/sql/SQLException"
        | "java/text/ParseException"
        | "java/net/URISyntaxException"
        | "java/security/GeneralSecurityException"
        | "java/util/concurrent/ExecutionException"
        | "java/util/concurrent/TimeoutException" => "java/lang/Exception",
        "java/lang/ClassNotFoundException"
        | "java/lang/IllegalAccessException"
        | "java/lang/InstantiationException"
        | "java/lang/NoSuchFieldException"
        | "java/lang/NoSuchMethodException"
        | "java/lang/reflect/InvocationTargetException" => "java/lang/ReflectiveOperationException",
        "java/io/FileNotFoundException"
        | "java/io/EOFException"
        | "java/io/UnsupportedEncodingException"
        | "java/io/ObjectStreamException"
        | "java/io/UTFDataFormatException"
        | "java/net/SocketException"
        | "java/net/MalformedURLException"
        | "java/net/UnknownHostException"
        | "java/nio/charset/CharacterCodingException"
        | "java/util/zip/ZipException" => "java/io/IOException",
        "java/lang/IllegalArgumentException"
        | "java/lang/IllegalStateException"
        | "java/lang/NullPointerException"
        | "java/lang/IndexOutOfBoundsException"
        | "java/lang/ArithmeticException"
        | "java/lang/ClassCastException"
        | "java/lang/UnsupportedOperationException"
        | "java/lang/SecurityException"
        | "java/lang/NegativeArraySizeException"
        | "java/lang/ArrayStoreException"
        | "java/util/NoSuchElementException"
        | "java/util/ConcurrentModificationException"
        | "java/util/MissingResourceException"
        | "java/io/UncheckedIOException" => "java/lang/RuntimeException",
        "java/lang/NumberFormatException" => "java/lang/IllegalArgumentException",
        "java/lang/ArrayIndexOutOfBoundsException"
        | "java/lang/StringIndexOutOfBoundsException" => "java/lang/IndexOutOfBoundsException",
        // Numbers & Strings
        "java/lang/Byte"
        | "java/lang/Short"
        | "java/lang/Integer"
        | "java/lang/Long"
        | "java/lang/Float"
        | "java/lang/Double"
        | "java/math/BigInteger"
        | "java/math/BigDecimal"
        | "java/util/concurrent/atomic/AtomicInteger"
        | "java/util/concurrent/atomic/AtomicLong" => "java/lang/Number",
        "java/lang/Number"
        | "java/lang/String"
        | "java/lang/StringBuilder"
        | "java/lang/StringBuffer"
        | "java/lang/Boolean"
        | "java/lang/Character"
        | "java/lang/Enum"
        | "java/lang/Record" => "java/lang/Object",
        // Reflection
        "java/lang/reflect/Method" | "java/lang/reflect/Constructor" => "java/lang/reflect/Executable",
        "java/lang/reflect/Executable" | "java/lang/reflect/Field" => "java/lang/reflect/AccessibleObject",
        // Collections
        "java/util/ArrayList" | "java/util/LinkedList" | "java/util/Vector" => "java/util/AbstractList",
        "java/util/Stack" => "java/util/Vector",
        "java/util/AbstractList" => "java/util/AbstractCollection",
        "java/util/HashSet" | "java/util/TreeSet" | "java/util/EnumSet" => "java/util/AbstractSet",
        "java/util/LinkedHashSet" => "java/util/HashSet",
        "java/util/AbstractSet" => "java/util/AbstractCollection",
        "java/util/ArrayDeque" | "java/util/PriorityQueue" => "java/util/AbstractCollection",
        "java/util/LinkedHashMap" => "java/util/HashMap",
        "java/util/HashMap"
        | "java/util/TreeMap"
        | "java/util/WeakHashMap"
        | "java/util/IdentityHashMap"
        | "java/util/EnumMap"
        | "java/util/concurrent/ConcurrentHashMap" => "java/util/AbstractMap",
        "java/util/Properties" => "java/util/Hashtable",
        "java/util/Hashtable" => "java/util/Dictionary",
        // IO streams
        "java/io/ByteArrayInputStream"
        | "java/io/FileInputStream"
        | "java/io/FilterInputStream"
        | "java/io/ObjectInputStream"
        | "java/io/PipedInputStream"
        | "java/io/SequenceInputStream" => "java/io/InputStream",
        "java/io/BufferedInputStream"
        | "java/io/DataInputStream"
        | "java/io/PushbackInputStream"
        | "java/util/zip/InflaterInputStream" => "java/io/FilterInputStream",
        "java/util/zip/GZIPInputStream" | "java/util/zip/ZipInputStream" => "java/util/zip/InflaterInputStream",
        "java/io/ByteArrayOutputStream"
        | "java/io/FileOutputStream"
        | "java/io/FilterOutputStream"
        | "java/io/ObjectOutputStream"
        | "java/io/PipedOutputStream" => "java/io/OutputStream",
        "java/io/BufferedOutputStream"
        | "java/io/DataOutputStream"
        | "java/io/PrintStream"
        | "java/util/zip/DeflaterOutputStream" => "java/io/FilterOutputStream",
        "java/util/zip/GZIPOutputStream" | "java/util/zip/ZipOutputStream" => "java/util/zip/DeflaterOutputStream",
        "java/io/BufferedReader"
        | "java/io/CharArrayReader"
        | "java/io/FilterReader"
        | "java/io/InputStreamReader"
        | "java/io/StringReader" => "java/io/Reader",
        "java/io/FileReader" => "java/io/InputStreamReader",
        "java/io/BufferedWriter"
        | "java/io/CharArrayWriter"
        | "java/io/FilterWriter"
        | "java/io/OutputStreamWriter"
        | "java/io/PrintWriter"
        | "java/io/StringWriter" => "java/io/Writer",
        "java/io/FileWriter" => "java/io/OutputStreamWriter",
        // NIO Buffers
        "java/nio/ByteBuffer"
        | "java/nio/CharBuffer"
        | "java/nio/ShortBuffer"
        | "java/nio/IntBuffer"
        | "java/nio/LongBuffer"
        | "java/nio/FloatBuffer"
        | "java/nio/DoubleBuffer" => "java/nio/Buffer",
        _ => return None,
    })
}

pub fn jdk_direct_interfaces(internal: &str) -> &'static [&'static str] {
    match internal {
        "java/lang/String" | "java/lang/StringBuilder" | "java/lang/StringBuffer" => {
            &["java/lang/CharSequence", "java/io/Serializable"]
        }
        "java/util/AbstractList" | "java/util/ArrayList" | "java/util/LinkedList" | "java/util/Vector" => {
            &["java/util/List"]
        }
        "java/util/AbstractSet" | "java/util/HashSet" | "java/util/TreeSet" => &["java/util/Set"],
        "java/util/AbstractCollection" => &["java/util/Collection"],
        "java/util/Collection" => &["java/lang/Iterable"],
        "java/util/List" | "java/util/Set" | "java/util/Queue" => &["java/util/Collection"],
        "java/util/Deque" => &["java/util/Queue"],
        "java/util/ArrayDeque" => &["java/util/Deque"],
        "java/util/AbstractMap" | "java/util/Hashtable" => &["java/util/Map"],
        "java/util/SortedMap" | "java/util/NavigableMap" | "java/util/concurrent/ConcurrentMap" => {
            &["java/util/Map"]
        }
        "java/io/InputStream" | "java/io/OutputStream" | "java/io/Reader" | "java/io/Writer" => {
            &["java/io/Closeable"]
        }
        "java/io/Closeable" => &["java/lang/AutoCloseable"],
        _ => &[],
    }
}

fn jdk_is_overloaded(owner: &str, name: &str, arity: usize) -> bool {
    matches!(
        (owner, name, arity),
        ("java/lang/String", "valueOf", 1)
            | ("java/lang/String", "indexOf", 1 | 2)
            | ("java/lang/String", "lastIndexOf", 1 | 2)
            | ("java/lang/String", "replace", 2)
            | ("java/lang/StringBuilder", "append", 1)
            | ("java/lang/StringBuffer", "append", 1)
            | ("java/io/PrintStream", "print" | "println", 1)
            | ("java/io/PrintWriter", "print" | "println", 1)
            | ("java/util/Arrays", "equals" | "fill" | "sort" | "binarySearch" | "copyOf" | "hashCode" | "toString", _)
            | ("java/lang/Math", "abs" | "min" | "max", _)
            | ("java/lang/Integer", "valueOf", 1)
            | ("java/lang/Long", "valueOf", 1)
            | ("java/lang/Double", "valueOf", 1)
            | ("java/lang/Float", "valueOf", 1)
    )
}
