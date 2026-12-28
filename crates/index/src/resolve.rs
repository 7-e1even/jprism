//! AI-friendly symbol resolution, glob matching, and readable JVM signature formatting.

use crate::model::{ClassId, FieldId, Index, MethodId};

/// Convert JVM internal class name (`com/foo/Bar`) to Java dotted name (`com.foo.Bar`).
pub fn format_java_class(internal: &str) -> String {
    internal.replace('/', ".")
}

/// Return simple class name after the last `/`.
pub fn simple_class_name(internal: &str) -> &str {
    internal.rsplit('/').next().unwrap_or(internal)
}

/// Format a single JVM field/type descriptor (`Ljava/lang/String;`, `[I`) into concise Java syntax.
pub fn format_type_desc(desc: &str) -> String {
    let (ty, _) = parse_one_type(desc);
    ty
}

/// Format a JVM method descriptor `(Ljava/lang/String;I)Z` into `(String, int) -> boolean`.
pub fn format_method_desc(desc: &str) -> String {
    let Some(rest) = desc.strip_prefix('(') else {
        return desc.to_owned();
    };
    let Some((params_raw, ret_raw)) = rest.split_once(')') else {
        return desc.to_owned();
    };
    let mut params = Vec::new();
    let mut cur = params_raw;
    while !cur.is_empty() {
        let (ty, next) = parse_one_type(cur);
        params.push(ty);
        if next.len() == cur.len() {
            break;
        }
        cur = next;
    }
    let (ret, _) = parse_one_type(ret_raw);
    format!("({}) -> {}", params.join(", "), ret)
}

/// Format a JVM method descriptor `(Ljava/lang/String;I)Z` into Java params `(String, int)`.
pub fn format_method_params(desc: &str) -> String {
    let Some(rest) = desc.strip_prefix('(') else {
        return "()".to_owned();
    };
    let Some((params_raw, _)) = rest.split_once(')') else {
        return "()".to_owned();
    };
    let mut params = Vec::new();
    let mut cur = params_raw;
    while !cur.is_empty() {
        let (ty, next) = parse_one_type(cur);
        params.push(ty);
        if next.len() == cur.len() {
            break;
        }
        cur = next;
    }
    format!("({})", params.join(", "))
}

/// Format the return type of a JVM method descriptor.
pub fn format_method_return(desc: &str) -> String {
    let Some((_, ret_raw)) = desc.split_once(')') else {
        return "void".to_owned();
    };
    let (ret, _) = parse_one_type(ret_raw);
    ret
}

/// Format a method compactly as `com.foo.Bar#baz(String, int) -> void`.
pub fn format_method_display(index: &Index, mid: MethodId) -> String {
    let m = index.method(mid);
    let owner = format_java_class(index.class_name(m.owner));
    let name = index.str(m.name);
    let desc = index.str(m.desc);
    format!("{owner}#{name}{}", format_method_desc(desc))
}

/// Format a method with raw JVM descriptor: `com.foo.Bar#baz(Ljava/lang/String;I)V`.
pub fn format_method_raw(index: &Index, mid: MethodId) -> String {
    let m = index.method(mid);
    let owner = format_java_class(index.class_name(m.owner));
    let name = index.str(m.name);
    let desc = index.str(m.desc);
    format!("{owner}#{name}{desc}")
}

/// Format a field compactly as `com.foo.Bar#field : Type`.
pub fn format_field_display(index: &Index, fid: FieldId) -> String {
    let f = index.field(fid);
    let owner = format_java_class(index.class_name(f.owner));
    let name = index.str(f.name);
    let ty = format_type_desc(index.str(f.desc));
    format!("{owner}#{name} : {ty}")
}

fn parse_one_type(s: &str) -> (String, &str) {
    let mut dims = 0usize;
    let mut rest = s;
    while let Some(r) = rest.strip_prefix('[') {
        dims += 1;
        rest = r;
    }
    let (base, next) = match rest.as_bytes().first().copied() {
        Some(b'V') => ("void".to_owned(), &rest[1..]),
        Some(b'Z') => ("boolean".to_owned(), &rest[1..]),
        Some(b'B') => ("byte".to_owned(), &rest[1..]),
        Some(b'C') => ("char".to_owned(), &rest[1..]),
        Some(b'S') => ("short".to_owned(), &rest[1..]),
        Some(b'I') => ("int".to_owned(), &rest[1..]),
        Some(b'J') => ("long".to_owned(), &rest[1..]),
        Some(b'F') => ("float".to_owned(), &rest[1..]),
        Some(b'D') => ("double".to_owned(), &rest[1..]),
        Some(b'L') => {
            if let Some(semi) = rest.find(';') {
                let internal = &rest[1..semi];
                let simple = simple_class_name(internal);
                (simple.to_owned(), &rest[semi + 1..])
            } else {
                (rest.to_owned(), "")
            }
        }
        _ => (rest.to_owned(), ""),
    };
    if dims == 0 {
        (base, next)
    } else {
        let mut out = base;
        for _ in 0..dims {
            out.push_str("[]");
        }
        (out, next)
    }
}

/// Extract the full-FQN and simple-name parameter type lists from a JVM method descriptor.
fn parse_method_param_types_both(desc: &str) -> Option<Vec<(String, String)>> {
    let rest = desc.strip_prefix('(')?;
    let (params_raw, _) = rest.split_once(')')?;
    let mut out = Vec::new();
    let mut cur = params_raw;
    while !cur.is_empty() {
        let mut dims = 0usize;
        while let Some(r) = cur.strip_prefix('[') {
            dims += 1;
            cur = r;
        }
        let (fqn, simple, next) = match cur.as_bytes().first().copied() {
            Some(b'Z') => ("boolean".to_owned(), "boolean".to_owned(), &cur[1..]),
            Some(b'B') => ("byte".to_owned(), "byte".to_owned(), &cur[1..]),
            Some(b'C') => ("char".to_owned(), "char".to_owned(), &cur[1..]),
            Some(b'S') => ("short".to_owned(), "short".to_owned(), &cur[1..]),
            Some(b'I') => ("int".to_owned(), "int".to_owned(), &cur[1..]),
            Some(b'J') => ("long".to_owned(), "long".to_owned(), &cur[1..]),
            Some(b'F') => ("float".to_owned(), "float".to_owned(), &cur[1..]),
            Some(b'D') => ("double".to_owned(), "double".to_owned(), &cur[1..]),
            Some(b'L') => {
                let semi = cur.find(';')?;
                let internal = &cur[1..semi];
                let fqn = internal.replace('/', ".");
                let simple = simple_class_name(internal).to_owned();
                (fqn, simple, &cur[semi + 1..])
            }
            _ => return None,
        };
        let suffix = "[]".repeat(dims);
        out.push((format!("{fqn}{suffix}"), format!("{simple}{suffix}")));
        cur = next;
    }
    Some(out)
}

/// Extract the full-FQN and simple-name return type from a JVM method descriptor.
fn parse_method_return_type_both(desc: &str) -> Option<(String, String)> {
    let (_, mut cur) = desc.split_once(')')?;
    let mut dims = 0usize;
    while let Some(r) = cur.strip_prefix('[') {
        dims += 1;
        cur = r;
    }
    let (fqn, simple) = match cur.as_bytes().first().copied() {
        Some(b'V') => ("void".to_owned(), "void".to_owned()),
        Some(b'Z') => ("boolean".to_owned(), "boolean".to_owned()),
        Some(b'B') => ("byte".to_owned(), "byte".to_owned()),
        Some(b'C') => ("char".to_owned(), "char".to_owned()),
        Some(b'S') => ("short".to_owned(), "short".to_owned()),
        Some(b'I') => ("int".to_owned(), "int".to_owned()),
        Some(b'J') => ("long".to_owned(), "long".to_owned()),
        Some(b'F') => ("float".to_owned(), "float".to_owned()),
        Some(b'D') => ("double".to_owned(), "double".to_owned()),
        Some(b'L') => {
            let semi = cur.find(';')?;
            let internal = &cur[1..semi];
            (
                internal.replace('/', "."),
                simple_class_name(internal).to_owned(),
            )
        }
        _ => return None,
    };
    let suffix = "[]".repeat(dims);
    Some((format!("{fqn}{suffix}"), format!("{simple}{suffix}")))
}

/// Fast iterative wildcard matcher supporting `*` and `?` (no regex / no ReDoS).
pub fn glob_match(pattern: &str, text: &str, case_insensitive: bool) -> bool {
    let p: Vec<char> = if case_insensitive {
        pattern.chars().map(|c| c.to_ascii_lowercase()).collect()
    } else {
        pattern.chars().collect()
    };
    let t: Vec<char> = if case_insensitive {
        text.chars().map(|c| c.to_ascii_lowercase()).collect()
    } else {
        text.chars().collect()
    };

    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Match a pattern against text: uses glob matching if `*`/`?` present, otherwise substring match.
pub fn pattern_matches(pattern: &str, text: &str, case_insensitive: bool) -> bool {
    if pattern.contains('*') || pattern.contains('?') {
        glob_match(pattern, text, case_insensitive)
    } else if case_insensitive {
        text.to_ascii_lowercase()
            .contains(&pattern.to_ascii_lowercase())
    } else {
        text.contains(pattern)
    }
}

#[derive(Debug, Clone)]
pub enum ResolveClassResult {
    Unique(ClassId),
    Ambiguous(Vec<ClassId>),
    NotFound,
}

#[derive(Debug, Clone)]
pub enum ResolveMethodResult {
    /// One exact method, or multiple overloads belonging to the same `(ClassId, method_name)`.
    Matched(Vec<MethodId>),
    /// Ambiguous across multiple classes or method names.
    Ambiguous(Vec<MethodId>),
    NotFound,
}

#[derive(Debug, Clone)]
pub enum ResolveFieldResult {
    Unique(FieldId),
    Ambiguous(Vec<FieldId>),
    NotFound,
}

/// Resolve a class query (`com/foo/Bar`, `com.foo.Bar`, `com.foo.Outer.Inner`, `Bar`, `@Ann`).
pub fn resolve_class(index: &Index, raw: &str) -> ResolveClassResult {
    let trimmed = raw.trim().trim_start_matches('@');
    if trimmed.is_empty() {
        return ResolveClassResult::NotFound;
    }

    // 1. Exact internal name
    if let Some(cid) = index.lookup_class(trimmed) {
        return ResolveClassResult::Unique(cid);
    }

    // 2. Dotted Java FQN (and `Outer.Inner` -> `Outer$Inner` progressive fallback!)
    if trimmed.contains('.') || trimmed.contains('/') {
        let mut candidate = trimmed.replace('.', "/");
        if let Some(cid) = index.lookup_class(&candidate) {
            return ResolveClassResult::Unique(cid);
        }
        // Try replacing rightmost `/` with `$` for nested classes like `com.foo.Outer.Inner`
        while let Some(pos) = candidate.rfind('/') {
            candidate.replace_range(pos..pos + 1, "$");
            if let Some(cid) = index.lookup_class(&candidate) {
                return ResolveClassResult::Unique(cid);
            }
        }
    }

    // 3. Simple class name match (exact case first, then case-insensitive)
    let want_inner = trimmed.replace('.', "$");
    let mut exact_matches = Vec::new();
    let mut ci_matches = Vec::new();
    let lower_want = want_inner.to_ascii_lowercase();

    for (idx, c) in index.classes.iter().enumerate() {
        let full = index.str(c.name);
        let simple = simple_class_name(full);
        if simple == trimmed || simple == want_inner {
            exact_matches.push(ClassId(idx as u32));
        } else if simple.eq_ignore_ascii_case(&lower_want) {
            ci_matches.push(ClassId(idx as u32));
        }
    }

    let chosen = if !exact_matches.is_empty() {
        exact_matches
    } else {
        ci_matches
    };

    match chosen.len() {
        0 => ResolveClassResult::NotFound,
        1 => ResolveClassResult::Unique(chosen[0]),
        _ => {
            // If exactly one defined class matches and others are external stubs, prefer defined?
            // Keep all candidates transparent so AI can see every package match!
            ResolveClassResult::Ambiguous(chosen)
        }
    }
}

/// Resolve a method query flexibly:
/// - `com.foo.Bar#baz(String, int)`
/// - `com.foo.Bar.baz(Ljava/lang/String;I)V`
/// - `com.foo.Bar#baz` / `com.foo.Bar.baz`
/// - `Bar#baz` / `Bar.baz`
/// - `Bar.<init>` / `Bar#new`
/// - `baz` (unqualified method name)
pub fn resolve_method(index: &Index, raw: &str) -> ResolveMethodResult {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ResolveMethodResult::NotFound;
    }

    // Separate optional parameter list / JVM descriptor suffix starting at first `(`.
    let (head, param_spec) = match trimmed.find('(') {
        Some(pos) => (&trimmed[..pos], Some(&trimmed[pos..])),
        None => (trimmed, None),
    };

    // Split optional owner and method name.
    let (owner_opt, method_name): (Option<&str>, &str) = if let Some((o, m)) = head.rsplit_once('#')
    {
        let o = o.trim();
        (if o.is_empty() { None } else { Some(o) }, m.trim())
    } else if let Some((o, m)) = head.rsplit_once('.') {
        let o = o.trim();
        (if o.is_empty() { None } else { Some(o) }, m.trim())
    } else {
        (None, head.trim())
    };

    if method_name.is_empty() {
        return ResolveMethodResult::NotFound;
    }

    let candidates: Vec<MethodId> = if let Some(owner_str) = owner_opt {
        let owner_classes = match resolve_class(index, owner_str) {
            ResolveClassResult::Unique(cid) => vec![cid],
            ResolveClassResult::Ambiguous(list) => list,
            ResolveClassResult::NotFound => return ResolveMethodResult::NotFound,
        };

        let mut matches = Vec::new();
        for &cid in &owner_classes {
            collect_matching_methods_on_class(index, cid, method_name, param_spec, &mut matches);
        }

        // If unique class had no direct method, walk superclass chain for inherited method.
        if matches.is_empty() && owner_classes.len() == 1 {
            let mut cur = index.class(owner_classes[0]).super_class;
            let mut hops = 0usize;
            while cur.is_valid() && hops < 64 {
                collect_matching_methods_on_class(index, cur, method_name, param_spec, &mut matches);
                if !matches.is_empty() {
                    break;
                }
                cur = index.class(cur).super_class;
                hops += 1;
            }
        }
        matches
    } else {
        // Unqualified method name search across all methods.
        let mut matches = Vec::new();
        for (idx, m) in index.methods.iter().enumerate() {
            let mname = index.str(m.name);
            if mname == method_name
                && matches_param_spec(index.str(m.desc), param_spec)
            {
                matches.push(MethodId(idx as u32));
            }
        }
        matches
    };

    if candidates.is_empty() {
        return ResolveMethodResult::NotFound;
    }

    // Same `(owner, name)` overloads — or an explicit method wildcard on a single owner class
    // (e.g. `JAXRSUtils#*Path*`) — auto-group into `Matched`!
    let has_glob = method_name.contains('*') || method_name.contains('?');
    let first = index.method(candidates[0]);
    let same_owner = candidates
        .iter()
        .all(|&mid| index.method(mid).owner == first.owner);
    let same_owner_and_name = same_owner
        && candidates
            .iter()
            .all(|&mid| index.method(mid).name == first.name);
    if same_owner_and_name || (has_glob && same_owner) {
        ResolveMethodResult::Matched(candidates)
    } else {
        ResolveMethodResult::Ambiguous(candidates)
    }
}

fn collect_matching_methods_on_class(
    index: &Index,
    cid: ClassId,
    method_name: &str,
    param_spec: Option<&str>,
    out: &mut Vec<MethodId>,
) {
    let simple_owner = simple_class_name(index.class_name(cid));
    let has_glob = method_name.contains('*') || method_name.contains('?');
    let want_ctor = !has_glob && (method_name == "new" || method_name == simple_owner);
    let want_clinit = !has_glob && (method_name == "static" || method_name == "clinit");
    for &mid in index.class_methods.slice(cid.0) {
        let m = index.method(mid);
        let mname = index.str(m.name);
        let name_ok = if has_glob {
            glob_match(method_name, mname, true)
        } else {
            mname == method_name
                || (want_ctor && mname == "<init>")
                || (want_clinit && mname == "<clinit>")
        };
        if name_ok && matches_param_spec(index.str(m.desc), param_spec) {
            out.push(mid);
        }
    }
}

fn matches_param_spec(jvm_desc: &str, spec: Option<&str>) -> bool {
    let Some(spec) = spec else {
        return true;
    };
    let spec = spec.trim();
    if jvm_desc == spec {
        return true;
    }
    // Check prefix match for JVM parameter descriptor without return type, e.g. `(Ljava/lang/String;I)`
    if let Some(paren_end) = jvm_desc.find(')') {
        if spec == &jvm_desc[..=paren_end] {
            return true;
        }
    }
    // Human-readable Java parameter list match, e.g. `(String, int)`, `()`,
    // or copy-pasted from `nav callers`/`refs` output: `(String, int) -> boolean`.
    let Some(rest) = spec.strip_prefix('(') else {
        return false;
    };
    let Some((inner_raw, after_paren)) = rest.split_once(')') else {
        return false;
    };
    let after_paren = after_paren.trim();
    if !after_paren.is_empty() {
        let Some(want_ret) = after_paren.strip_prefix("->").map(str::trim) else {
            return false;
        };
        let Some((ret_fqn, ret_simple)) = parse_method_return_type_both(jvm_desc) else {
            return false;
        };
        let want_ret_norm = want_ret.replace(' ', "");
        if want_ret_norm != ret_fqn && want_ret_norm != ret_simple {
            return false;
        }
    }
    let inner = inner_raw.trim();
    let Some(actual_params) = parse_method_param_types_both(jvm_desc) else {
        return false;
    };
    if inner.is_empty() {
        return actual_params.is_empty();
    }
    let wanted: Vec<&str> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if wanted.len() != actual_params.len() {
        return false;
    }
    for (w, (fqn, simple)) in wanted.iter().zip(actual_params.iter()) {
        let w_norm = w.replace("...", "[]").replace(' ', "");
        if &w_norm != fqn && &w_norm != simple {
            return false;
        }
    }
    true
}

/// Resolve a field query (`com.foo.Bar#field`, `com.foo.Bar.field`, `Bar#field`, or bare `field`).
pub fn resolve_field(index: &Index, raw: &str) -> ResolveFieldResult {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ResolveFieldResult::NotFound;
    }
    let split = trimmed
        .rsplit_once('#')
        .or_else(|| trimmed.rsplit_once('.'));

    let matches: Vec<FieldId> = if let Some((owner_str, field_name)) = split {
        let owner_str = owner_str.trim();
        let field_name = field_name.trim();
        if owner_str.is_empty() || field_name.is_empty() {
            return ResolveFieldResult::NotFound;
        }

        let owners = match resolve_class(index, owner_str) {
            ResolveClassResult::Unique(c) => vec![c],
            ResolveClassResult::Ambiguous(list) => list,
            ResolveClassResult::NotFound => return ResolveFieldResult::NotFound,
        };

        let mut found = Vec::new();
        for &cid in &owners {
            for &fid in index.class_fields.slice(cid.0) {
                if index.field_name(fid) == field_name {
                    found.push(fid);
                }
            }
        }
        // Walk superclass chain for inherited fields when owner class is unique.
        if found.is_empty() && owners.len() == 1 {
            let mut cur = index.class(owners[0]).super_class;
            let mut hops = 0usize;
            while cur.is_valid() && hops < 64 {
                for &fid in index.class_fields.slice(cur.0) {
                    if index.field_name(fid) == field_name {
                        found.push(fid);
                    }
                }
                if !found.is_empty() {
                    break;
                }
                cur = index.class(cur).super_class;
                hops += 1;
            }
        }
        found
    } else {
        // Bare unqualified field name: exact match first, then case-insensitive fallback.
        let mut exact = Vec::new();
        let mut ci = Vec::new();
        for (idx, f) in index.fields.iter().enumerate() {
            let fname = index.str(f.name);
            if fname == trimmed {
                exact.push(FieldId(idx as u32));
            } else if fname.eq_ignore_ascii_case(trimmed) {
                ci.push(FieldId(idx as u32));
            }
        }
        if !exact.is_empty() { exact } else { ci }
    };

    match matches.len() {
        0 => ResolveFieldResult::NotFound,
        1 => ResolveFieldResult::Unique(matches[0]),
        _ => ResolveFieldResult::Ambiguous(matches),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_and_descriptor_formatting() {
        assert!(glob_match("*Controller", "LoginController", false));
        assert!(glob_match("com.*.Foo?", "com.a.b.Foo1", false));
        assert!(!glob_match("com.*.Foo?", "com.a.b.Foo12", false));
        assert!(glob_match("*servlet*", "HttpServlet", true));

        assert_eq!(format_type_desc("Ljava/lang/String;"), "String");
        assert_eq!(format_type_desc("[[I"), "int[][]");
        assert_eq!(
            format_method_desc("(Ljava/lang/String;[Ljava/lang/String;I)Ljava/lang/Process;"),
            "(String, String[], int) -> Process"
        );
        assert!(matches_param_spec(
            "(Ljava/lang/String;I)V",
            Some("(String, int)")
        ));
        assert!(matches_param_spec(
            "(Ljava/lang/String;I)V",
            Some("(java.lang.String, int)")
        ));
        assert!(!matches_param_spec(
            "(Ljava/lang/String;I)V",
            Some("(int, String)")
        ));
        assert!(matches_param_spec(
            "(Ljava/lang/String;I)Ljava/lang/String;",
            Some("(String, int) -> String")
        ));
        assert!(matches_param_spec(
            "(Ljava/lang/String;[B)Ljava/lang/String;",
            Some("(String, byte[]) -> java.lang.String")
        ));
        assert!(!matches_param_spec(
            "(Ljava/lang/String;I)Ljava/lang/String;",
            Some("(String, int) -> void")
        ));
    }
}
