//! Pure-Rust Android DEX / APK / AAB / APKS / XAPK / APKM frontend and deterministic `dex2jar` emitter.
//!
//! Translates Dalvik bytecode (DEX 035–041) directly into verifier-clean JVM `.class` files and
//! deterministic `.jar` archives with zero external JVM or dex2jar dependencies.

pub mod classwriter;
pub mod dalvik;
pub mod error;
pub mod format;
pub mod lower;
pub mod parser;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;

use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, DateTime, ZipArchive, ZipWriter};

pub use error::{DexError, Result};
pub use format::DexFile;
pub use lower::{DexDiagnostic, LowerOptions};
pub use parser::parse_dex;

/// Result of converting an Android DEX / APK / AAB / APKS input into JVM `.class` entries.
#[derive(Debug, Clone)]
pub struct DexConvertResult {
    /// Deterministic sorted `(entry_path, class_bytes)` pairs (e.g. `com/example/Main.class`).
    pub classes: Vec<(String, Vec<u8>)>,
    /// Number of DEX streams discovered and parsed.
    pub dex_count: usize,
    /// Non-fatal method/class lowering diagnostics (in recover mode).
    pub diagnostics: Vec<DexDiagnostic>,
}

/// Extract raw DEX payloads from a `.dex`, `.apk`, `.aab`, or `.apks`/`.xapk`/`.apkm` buffer.
pub fn extract_dex_streams(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    if bytes.starts_with(b"dex\n") {
        return Ok(vec![("classes.dex".to_string(), bytes.to_vec())]);
    }
    if bytes.starts_with(b"PK\x03\x04") || bytes.starts_with(b"PK\x05\x06") {
        let mut raw = Vec::new();
        extract_dex_from_zip(bytes, "", 0, &mut raw)?;
        // Prefer standard ART/Dalvik DEX locations (`classes*.dex` at APK root or `<mod>/dex/classes*.dex`
        // in AAB/split APKs) over decoy DEX files placed in `assets/` or `res/`.
        let standard: Vec<(String, Vec<u8>)> = raw
            .iter()
            .filter(|(p, _)| is_standard_android_dex_path(p))
            .cloned()
            .collect();
        let mut out = if !standard.is_empty() { standard } else { raw };
        out.sort_by(|a, b| dex_entry_sort_key(&a.0).cmp(&dex_entry_sort_key(&b.0)));
        return Ok(out);
    }
    Err(DexError::Format(
        "input is neither a DEX file nor an APK/AAB/APKS ZIP container".into(),
    ))
}

fn extract_dex_from_zip(
    bytes: &[u8],
    prefix: &str,
    depth: usize,
    out: &mut Vec<(String, Vec<u8>)>,
) -> Result<()> {
    if depth > 3 {
        return Ok(());
    }
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut names: Vec<(usize, String)> = (0..archive.len())
        .filter_map(|i| {
            let f = archive.by_index_raw(i).ok()?;
            if f.is_dir() {
                None
            } else {
                Some((i, f.name().to_string()))
            }
        })
        .collect();
    names.sort_by(|a, b| a.1.cmp(&b.1));

    for (idx, name) in names {
        let lower = name.to_ascii_lowercase();
        let is_dex_candidate = lower.ends_with(".dex");
        let is_nested_apk = depth < 2 && lower.ends_with(".apk");
        if !is_dex_candidate && !is_nested_apk {
            continue;
        }
        let mut f = archive.by_index(idx)?;
        let mut buf = Vec::new();
        f.by_ref().take(256 * 1024 * 1024).read_to_end(&mut buf)?;
        let vpath = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}!/{name}")
        };
        if buf.starts_with(b"dex\n") {
            out.push((vpath, buf));
        } else if is_nested_apk && (buf.starts_with(b"PK\x03\x04") || buf.starts_with(b"PK\x05\x06")) {
            let _ = extract_dex_from_zip(&buf, &vpath, depth + 1, out);
        }
    }
    Ok(())
}

fn is_standard_android_dex_path(vpath: &str) -> bool {
    // Strip any outer `split.apk!/` prefix
    let inner = vpath.rsplit("!/").next().unwrap_or(vpath);
    let is_classes_dex_name = |name: &str| -> bool {
        if name == "classes.dex" {
            return true;
        }
        name.strip_prefix("classes")
            .and_then(|s| s.strip_suffix(".dex"))
            .map_or(false, |n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    // APK root: `classes.dex`, `classes2.dex`, ...
    if !inner.contains('/') {
        return is_classes_dex_name(inner);
    }
    // AAB module dex: `<module>/dex/classes*.dex`
    let parts: Vec<&str> = inner.split('/').collect();
    parts.len() == 3 && parts[1] == "dex" && is_classes_dex_name(parts[2])
}

fn dex_entry_sort_key(path: &str) -> (u8, u32, String) {
    let base = path.rsplit('/').next().unwrap_or(path);
    if base == "classes.dex" {
        return (0, 1, path.to_string());
    }
    if let Some(rest) = base.strip_prefix("classes").and_then(|s| s.strip_suffix(".dex")) {
        if let Ok(n) = rest.parse::<u32>() {
            return (0, n, path.to_string());
        }
    }
    (1, 0, path.to_string())
}

/// Convert a `.dex`, `.apk`, `.aab`, `.apks`, `.xapk`, or `.apkm` byte slice into JVM `.class` files.
pub fn convert_android_bytes(bytes: &[u8], opts: &LowerOptions) -> Result<DexConvertResult> {
    let streams = extract_dex_streams(bytes)?;
    if streams.is_empty() {
        return Err(DexError::Format("no DEX files found in Android container".into()));
    }
    let mut merged: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut diagnostics = Vec::new();
    let mut parsed_dexes = Vec::with_capacity(streams.len());

    for (vpath, dex_bytes) in streams {
        match parse_dex(&dex_bytes) {
            Ok(dex) => parsed_dexes.push(dex),
            Err(e) => {
                if opts.strict {
                    return Err(DexError::Format(format!("{vpath}: {e}")));
                }
                diagnostics.push(DexDiagnostic {
                    location: vpath,
                    message: e.to_string(),
                });
            }
        }
    }

    let dex_count = parsed_dexes.len();
    if dex_count == 0 {
        return Err(DexError::Format("failed to parse any DEX stream".into()));
    }

    let mut hierarchy = lower::DexHierarchy::default();
    for dex in &parsed_dexes {
        hierarchy.add_dex(dex);
    }

    for dex in &parsed_dexes {
        let (cls_list, diags) = lower::lower_dex_file_with_hierarchy(dex, &hierarchy, opts)?;
        diagnostics.extend(diags);
        for (name, data) in cls_list {
            merged.entry(name).or_insert(data);
        }
    }

    Ok(DexConvertResult {
        classes: merged.into_iter().collect(),
        dex_count,
        diagnostics,
    })
}

/// Convert an Android file on disk (`.dex`, `.apk`, `.aab`, `.apks`, `.xapk`, `.apkm`) to JVM `.class` files.
pub fn convert_android_path(path: &Path, opts: &LowerOptions) -> Result<DexConvertResult> {
    let bytes = fs::read(path)?;
    convert_android_bytes(&bytes, opts)
}

/// Write converted JVM `.class` files into a deterministic `.jar` archive (sorted paths, fixed DOS timestamp).
pub fn write_deterministic_jar<W: Write + Seek>(
    classes: &[(String, Vec<u8>)],
    writer: W,
) -> Result<usize> {
    let mut zw = ZipWriter::new(writer);
    let opts = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .last_modified_time(DateTime::default())
        .unix_permissions(0o644);

    let mut written = 0usize;
    for (name, data) in classes {
        zw.start_file(name, opts)?;
        zw.write_all(data)?;
        written += 1;
    }
    zw.finish()?;
    Ok(written)
}

/// End-to-end helper: convert an Android input file directly into a deterministic `.jar` on disk.
pub fn dex2jar_file(input: &Path, output_jar: &Path, opts: &LowerOptions) -> Result<DexConvertResult> {
    let res = convert_android_path(input, opts)?;
    if let Some(parent) = output_jar.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let f = File::create(output_jar)?;
    write_deterministic_jar(&res.classes, f)?;
    Ok(res)
}
