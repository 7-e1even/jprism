//! Magic-first container detection and bounded streaming traversal for Java/Android artifacts.

pub mod jimage;

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek};
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};
use thiserror::Error;
use zip::ZipArchive;

pub use jimage::{JImageEntry, JImageHeader, JImageReader};

#[derive(Debug, Error)]
pub enum ContainerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),

    #[error("unsupported or unrecognized input format")]
    UnsupportedFormat,

    #[error("container format error: {0}")]
    FormatError(String),

    #[error("container limit exceeded: {0}")]
    LimitExceeded(String),
}

pub type Result<T> = std::result::Result<T, ContainerError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum InputKind {
    Class,
    Jar,
    War,
    Ear,
    Aar,
    Jmod,
    Jimage,
    Apk,
    Aab,
    Apks,
    Dex,
    Zip,
    ObjectStream,
    Directory,
    Unknown,
}

impl InputKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Class => "class",
            Self::Jar => "jar",
            Self::War => "war",
            Self::Ear => "ear",
            Self::Aar => "aar",
            Self::Jmod => "jmod",
            Self::Jimage => "jimage",
            Self::Apk => "apk",
            Self::Aab => "aab",
            Self::Apks => "apks",
            Self::Dex => "dex",
            Self::Zip => "zip",
            Self::ObjectStream => "objectstream",
            Self::Directory => "directory",
            Self::Unknown => "unknown",
        }
    }

    pub fn is_android_dex_container(self) -> bool {
        matches!(self, Self::Dex | Self::Apk | Self::Aab | Self::Apks)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EntryKind {
    Class,
    Resource,
    NestedArchive,
}

#[derive(Debug, Clone)]
pub struct WalkOptions {
    pub recurse_nested_archives: bool,
    pub max_depth: usize,
    pub max_entry_bytes: u64,
    pub max_total_bytes: u64,
    pub max_entries: usize,
    /// Optional JEP 238 Multi-Release JAR target Java feature version (e.g. `17`, `21`).
    /// When `None`, a JAR declaring `Multi-Release: true` resolves to the highest version present.
    pub target_release: Option<u16>,
    /// Optional JImage module filter (e.g. `Some("java.base")`).
    pub module_filter: Option<String>,
    /// When false, skip reading/decompressing non-class resource entries to save I/O and RAM.
    pub include_resources: bool,
}

impl Default for WalkOptions {
    fn default() -> Self {
        Self {
            recurse_nested_archives: true,
            max_depth: 4,
            max_entry_bytes: 128 * 1024 * 1024,
            max_total_bytes: 1024 * 1024 * 1024,
            max_entries: 250_000,
            target_release: None,
            module_filter: None,
            include_resources: true,
        }
    }
}

/// Maps logical relative output paths onto case-insensitive filesystems (macOS APFS, Windows NTFS)
/// without silent overwrites by isolating case-folded collisions under `__case1/`, `__case2/`, ...
#[derive(Debug, Default)]
pub struct CaseFoldMapper {
    /// lowercase path -> original claimed path
    claimed: HashMap<String, String>,
    pub collision_count: usize,
}

impl CaseFoldMapper {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resolve(&mut self, rel_path: &str) -> String {
        let lower = rel_path.to_ascii_lowercase();
        match self.claimed.get(&lower) {
            None => {
                self.claimed.insert(lower, rel_path.to_string());
                rel_path.to_string()
            }
            Some(existing) if existing == rel_path => rel_path.to_string(),
            Some(_) => {
                self.collision_count += 1;
                let mut n = 1usize;
                loop {
                    let cand = format!("__case{n}/{rel_path}");
                    let cand_lower = cand.to_ascii_lowercase();
                    if !self.claimed.contains_key(&cand_lower) {
                        self.claimed.insert(cand_lower, cand.clone());
                        return cand;
                    }
                    n += 1;
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct VisitedEntry {
    pub virtual_path: String,
    pub kind: EntryKind,
    pub uncompressed_size: u64,
    pub data: Vec<u8>,
}

#[derive(Debug, Default)]
struct WalkBudget {
    entries: usize,
    total_bytes: u64,
}

impl WalkBudget {
    fn charge_entry(&mut self, opts: &WalkOptions) -> Result<()> {
        self.entries += 1;
        if self.entries > opts.max_entries {
            return Err(ContainerError::LimitExceeded(format!(
                "exceeded max entries ({})",
                opts.max_entries
            )));
        }
        Ok(())
    }

    fn charge_bytes(&mut self, bytes: u64, opts: &WalkOptions) -> Result<()> {
        if bytes > opts.max_entry_bytes {
            return Err(ContainerError::LimitExceeded(format!(
                "entry size {bytes} exceeds max_entry_bytes ({})",
                opts.max_entry_bytes
            )));
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        if self.total_bytes > opts.max_total_bytes {
            return Err(ContainerError::LimitExceeded(format!(
                "total extracted bytes {} exceeds max_total_bytes ({})",
                self.total_bytes, opts.max_total_bytes
            )));
        }
        Ok(())
    }
}

/// Detect artifact format by magic bytes first, ZIP structure second, and extension last.
pub fn detect_bytes(bytes: &[u8], name_hint: Option<&str>) -> InputKind {
    if bytes.len() >= 4 {
        match &bytes[..4] {
            [0xCA, 0xFE, 0xBA, 0xBE] => return InputKind::Class,
            [0xAC, 0xED, 0x00, 0x05] => return InputKind::ObjectStream,
            [b'J', b'M', 0x01, 0x00] => return InputKind::Jmod,
            [0xCA, 0xFE, 0xDA, 0xDA] | [0xDA, 0xDA, 0xFE, 0xCA] => return InputKind::Jimage,
            [b'd', b'e', b'x', b'\n'] => return InputKind::Dex,
            [b'P', b'K', 0x03, 0x04] | [b'P', b'K', 0x05, 0x06] | [b'P', b'K', 0x07, 0x08] => {
                return classify_zip(bytes, name_hint);
            }
            _ => {}
        }
    }
    classify_by_extension(name_hint)
}

pub fn detect_path(path: &Path) -> Result<InputKind> {
    let meta = fs::metadata(path)?;
    if meta.is_dir() {
        return Ok(InputKind::Directory);
    }
    let hint = path.file_name().and_then(|s| s.to_str());
    // Peek 4-byte magic first so large files (JImage, 250MB JARs, .tgz) never load into RAM!
    let mut f = File::open(path)?;
    let mut magic = [0u8; 4];
    let n = f.read(&mut magic)?;
    if n == 4 {
        match &magic {
            [0xCA, 0xFE, 0xBA, 0xBE] => return Ok(InputKind::Class),
            [0xAC, 0xED, 0x00, 0x05] => return Ok(InputKind::ObjectStream),
            [b'J', b'M', 0x01, 0x00] => return Ok(InputKind::Jmod),
            [0xCA, 0xFE, 0xDA, 0xDA] | [0xDA, 0xDA, 0xFE, 0xCA] => return Ok(InputKind::Jimage),
            [b'd', b'e', b'x', b'\n'] => return Ok(InputKind::Dex),
            [b'P', b'K', 0x03, 0x04] | [b'P', b'K', 0x05, 0x06] | [b'P', b'K', 0x07, 0x08] => {
                // Classify ZIP directly from File via central directory seek (no full-file RAM read!)
                f.seek(std::io::SeekFrom::Start(0))?;
                return Ok(classify_zip_reader(f, hint));
            }
            _ => return Ok(classify_by_extension(hint)),
        }
    }
    Ok(classify_by_extension(hint))
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn classify_zip(bytes: &[u8], name_hint: Option<&str>) -> InputKind {
    classify_zip_reader(Cursor::new(bytes), name_hint)
}

fn classify_zip_reader<R: Read + Seek>(reader: R, name_hint: Option<&str>) -> InputKind {
    let Ok(archive) = ZipArchive::new(reader) else {
        return classify_by_extension(name_hint);
    };

    let mut has_web_inf = false;
    let mut has_ear_xml = false;
    let mut has_android_manifest = false;
    let mut has_root_dex = false;
    let mut has_aab_dex = false;
    let mut has_bundle_config = false;
    let mut has_embedded_apk = false;
    let mut has_classes_jar = false;
    let mut has_manifest_mf = false;
    let mut has_class = false;

    for name in archive.file_names() {
        if name.starts_with("WEB-INF/") {
            has_web_inf = true;
        } else if name == "META-INF/application.xml" {
            has_ear_xml = true;
        } else if name == "AndroidManifest.xml" {
            has_android_manifest = true;
        } else if name == "classes.dex" {
            has_root_dex = true;
        } else if name == "BundleConfig.pb" {
            has_bundle_config = true;
        } else if name.contains("/dex/") && name.ends_with(".dex") {
            has_aab_dex = true;
        } else if name.to_ascii_lowercase().ends_with(".apk") {
            has_embedded_apk = true;
        } else if name == "classes.jar" {
            has_classes_jar = true;
        } else if name == "META-INF/MANIFEST.MF" {
            has_manifest_mf = true;
        } else if name.ends_with(".class") {
            has_class = true;
        }
    }

    if has_root_dex {
        return InputKind::Apk;
    }
    if has_bundle_config || has_aab_dex {
        return InputKind::Aab;
    }
    if has_embedded_apk {
        return InputKind::Apks;
    }
    if has_classes_jar && has_android_manifest {
        return InputKind::Aar;
    }
    if has_web_inf {
        return InputKind::War;
    }
    if has_ear_xml {
        return InputKind::Ear;
    }
    if has_manifest_mf || has_class {
        return match classify_by_extension(name_hint) {
            InputKind::War => InputKind::War,
            InputKind::Ear => InputKind::Ear,
            InputKind::Aar => InputKind::Aar,
            _ => InputKind::Jar,
        };
    }

    match classify_by_extension(name_hint) {
        InputKind::Unknown => InputKind::Zip,
        k => k,
    }
}

fn classify_by_extension(name_hint: Option<&str>) -> InputKind {
    let Some(name) = name_hint else {
        return InputKind::Unknown;
    };
    let ext = Path::new(name)
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("class") => InputKind::Class,
        Some("jar") | Some("par") => InputKind::Jar,
        Some("war") => InputKind::War,
        Some("ear") => InputKind::Ear,
        Some("aar") => InputKind::Aar,
        Some("jmod") => InputKind::Jmod,
        Some("jimage") => InputKind::Jimage,
        Some("apk") => InputKind::Apk,
        Some("aab") => InputKind::Aab,
        Some("apks") | Some("xapk") | Some("apkm") => InputKind::Apks,
        Some("dex") => InputKind::Dex,
        Some("zip") => InputKind::Zip,
        _ => InputKind::Unknown,
    }
}

fn is_nested_archive_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".jar")
        || lower.ends_with(".war")
        || lower.ends_with(".ear")
        || lower.ends_with(".aar")
        || lower.ends_with(".par")
        || lower.ends_with(".jmod")
        || lower.ends_with(".zip")
}

/// Stream-walk a path (single `.class`, directory, or Java archive with nested JARs).
pub fn walk_path<F>(path: &Path, opts: &WalkOptions, mut handler: F) -> Result<InputKind>
where
    F: FnMut(VisitedEntry) -> Result<()>,
{
    let meta = fs::metadata(path)?;
    let mut budget = WalkBudget::default();

    if meta.is_dir() {
        walk_dir_recursive(path, path, opts, &mut budget, &mut handler)?;
        return Ok(InputKind::Directory);
    }

    let kind = detect_path(path)?;
    if kind == InputKind::Jimage {
        let mut reader = JImageReader::open_file(path)?;
        let indices: Vec<usize> = (0..reader.entries().len()).collect();
        for idx in indices {
            let entry = reader.entries()[idx].clone();
            if entry.directory {
                continue;
            }
            if let Some(ref mf) = opts.module_filter {
                if entry.module != *mf {
                    continue;
                }
            }
            budget.charge_entry(opts)?;
            let data = reader.read_entry(&entry)?;
            budget.charge_bytes(data.len() as u64, opts)?;
            let ekind = if data.starts_with(&[0xCA, 0xFE, 0xBA, 0xBE]) {
                EntryKind::Class
            } else {
                EntryKind::Resource
            };
            let vpath = entry
                .archive_name()
                .unwrap_or_else(|| entry.name().to_string());
            handler(VisitedEntry {
                virtual_path: vpath,
                kind: ekind,
                uncompressed_size: data.len() as u64,
                data,
            })?;
        }
        return Ok(InputKind::Jimage);
    }

    let hint = path.file_name().and_then(|s| s.to_str());

    match kind {
        InputKind::Class => {
            let bytes = fs::read(path)?;
            budget.charge_entry(opts)?;
            budget.charge_bytes(bytes.len() as u64, opts)?;
            let vpath = hint.unwrap_or("input.class").to_string();
            handler(VisitedEntry {
                virtual_path: vpath,
                kind: EntryKind::Class,
                uncompressed_size: bytes.len() as u64,
                data: bytes,
            })?;
        }
        InputKind::Jmod => {
            let bytes = fs::read(path)?;
            if bytes.len() <= 4 {
                return Err(ContainerError::UnsupportedFormat);
            }
            walk_zip_bytes(&bytes[4..], "", 0, opts, &mut budget, &mut handler)?;
        }
        InputKind::Jar
        | InputKind::War
        | InputKind::Ear
        | InputKind::Aar
        | InputKind::Zip
        | InputKind::Apk
        | InputKind::Aab
        | InputKind::Apks => {
            let file = File::open(path)?;
            walk_zip_reader(file, "", 0, opts, &mut budget, &mut handler)?;
        }
        _ => return Err(ContainerError::UnsupportedFormat),
    }

    Ok(kind)
}

fn walk_dir_recursive<F>(
    root: &Path,
    dir: &Path,
    opts: &WalkOptions,
    budget: &mut WalkBudget,
    handler: &mut F,
) -> Result<()>
where
    F: FnMut(VisitedEntry) -> Result<()>,
{
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<std::io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let p = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            walk_dir_recursive(root, &p, opts, budget, handler)?;
        } else if ft.is_file() {
            let rel = p
                .strip_prefix(root)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/");
            let file_len = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let mut magic = [0u8; 4];
            let magic_n = File::open(&p)
                .and_then(|mut f| f.read(&mut magic))
                .unwrap_or(0);

            let is_zip_magic = magic_n == 4
                && matches!(
                    &magic,
                    [b'P', b'K', 0x03, 0x04] | [b'P', b'K', 0x05, 0x06] | [b'P', b'K', 0x07, 0x08]
                );
            let is_jmod_magic = magic_n == 4 && &magic == b"JM\x01\x00";
            let is_class_magic = magic_n == 4 && magic == [0xCA, 0xFE, 0xBA, 0xBE];

            // Recurse into JAR/WAR/EAR/AAR/JMOD/ZIP archives found inside the directory!
            if opts.recurse_nested_archives
                && is_nested_archive_name(&rel)
                && (is_zip_magic || is_jmod_magic)
            {
                budget.charge_entry(opts)?;
                handler(VisitedEntry {
                    virtual_path: rel.clone(),
                    kind: EntryKind::NestedArchive,
                    uncompressed_size: file_len,
                    data: Vec::new(),
                })?;
                if is_jmod_magic {
                    if let Ok(bytes) = fs::read(&p) {
                        if bytes.len() > 4 {
                            let _ = walk_zip_bytes(&bytes[4..], &rel, 1, opts, budget, handler);
                        }
                    }
                } else if let Ok(file) = File::open(&p) {
                    let _ = walk_zip_reader(file, &rel, 1, opts, budget, handler);
                }
                continue;
            }

            if is_class_magic {
                budget.charge_entry(opts)?;
                let data = fs::read(&p)?;
                budget.charge_bytes(data.len() as u64, opts)?;
                handler(VisitedEntry {
                    virtual_path: rel,
                    kind: EntryKind::Class,
                    uncompressed_size: data.len() as u64,
                    data,
                })?;
            } else if opts.include_resources && file_len <= opts.max_entry_bytes {
                budget.charge_entry(opts)?;
                let data = fs::read(&p)?;
                budget.charge_bytes(data.len() as u64, opts)?;
                handler(VisitedEntry {
                    virtual_path: rel,
                    kind: EntryKind::Resource,
                    uncompressed_size: data.len() as u64,
                    data,
                })?;
            }
        }
    }
    Ok(())
}

fn walk_zip_bytes<F>(
    bytes: &[u8],
    prefix: &str,
    depth: usize,
    opts: &WalkOptions,
    budget: &mut WalkBudget,
    handler: &mut F,
) -> Result<()>
where
    F: FnMut(VisitedEntry) -> Result<()>,
{
    walk_zip_reader(Cursor::new(bytes), prefix, depth, opts, budget, handler)
}

fn walk_zip_reader<R, F>(
    reader: R,
    prefix: &str,
    depth: usize,
    opts: &WalkOptions,
    budget: &mut WalkBudget,
    handler: &mut F,
) -> Result<()>
where
    R: Read + Seek,
    F: FnMut(VisitedEntry) -> Result<()>,
{
    let mut archive = ZipArchive::new(reader)?;

    let mut names: Vec<(usize, String)> = (0..archive.len())
        .filter_map(|idx| {
            let f = archive.by_index_raw(idx).ok()?;
            if f.is_dir() {
                None
            } else {
                Some((idx, f.name().to_string()))
            }
        })
        .collect();
    names.sort_by(|a, b| a.1.cmp(&b.1));

    // JEP 238 Multi-Release JAR resolution: if META-INF/MANIFEST.MF sets `Multi-Release: true`
    // or caller requested `--target-release`, resolve `META-INF/versions/<N>/<path>` overrides!
    let is_multi_release = opts.target_release.is_some()
        || archive
            .by_name("META-INF/MANIFEST.MF")
            .ok()
            .and_then(|f| {
                let mut s = String::new();
                f.take(64 * 1024).read_to_string(&mut s).ok()?;
                Some(
                    s.lines().any(|line| {
                        line.trim()
                            .eq_ignore_ascii_case("Multi-Release: true")
                    }),
                )
            })
            .unwrap_or(false);

    let effective_entries: Vec<(usize, String)> = if is_multi_release {
        let cap_ver = opts.target_release.unwrap_or(u16::MAX);
        // logical_path -> (selected_version_0_for_base, zip_index)
        let mut chosen: BTreeMap<String, (u16, usize)> = BTreeMap::new();
        for (idx, name) in names {
            if let Some(rest) = name.strip_prefix("META-INF/versions/") {
                if let Some((ver_str, rel)) = rest.split_once('/') {
                    if let Ok(ver) = ver_str.parse::<u16>() {
                        if ver >= 9 && ver <= cap_ver && !rel.is_empty() {
                            let replace = chosen
                                .get(rel)
                                .map_or(true, |&(cur_v, _)| ver > cur_v);
                            if replace {
                                chosen.insert(rel.to_string(), (ver, idx));
                            }
                        }
                        continue;
                    }
                }
            }
            // Base entry (version 0): only insert if not already overridden by a versioned entry
            chosen.entry(name).or_insert((0, idx));
        }
        chosen
            .into_iter()
            .map(|(logical_name, (_, idx))| (idx, logical_name))
            .collect()
    } else {
        names
    };

    for (idx, name) in effective_entries {
        let mut file = archive.by_index(idx)?;
        let declared_size = file.size();

        let maybe_nested = opts.recurse_nested_archives
            && depth < opts.max_depth
            && is_nested_archive_name(&name);
        let maybe_class = name.ends_with(".class");

        // Fast skip non-class, non-nested-archive resources when caller doesn't need resources!
        if !opts.include_resources && !maybe_class && !maybe_nested {
            continue;
        }
        if declared_size > opts.max_entry_bytes {
            return Err(ContainerError::LimitExceeded(format!(
                "entry '{name}' size {declared_size} exceeds limit"
            )));
        }

        let mut data = Vec::with_capacity((declared_size as usize).min(1024 * 1024));
        let limit = opts.max_entry_bytes.saturating_add(1);
        file.by_ref().take(limit).read_to_end(&mut data)?;
        if data.len() as u64 > opts.max_entry_bytes {
            return Err(ContainerError::LimitExceeded(format!(
                "entry '{name}' decompressed size exceeds limit"
            )));
        }

        let vpath = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}!/{name}")
        };

        let is_nested = maybe_nested
            && (data.starts_with(b"PK\x03\x04")
                || data.starts_with(b"PK\x05\x06")
                || data.starts_with(b"JM\x01\x00"));

        if is_nested {
            budget.charge_entry(opts)?;
            handler(VisitedEntry {
                virtual_path: vpath.clone(),
                kind: EntryKind::NestedArchive,
                uncompressed_size: data.len() as u64,
                data: Vec::new(),
            })?;
            let slice = if data.starts_with(b"JM\x01\x00") {
                &data[4..]
            } else {
                &data[..]
            };
            // Best-effort isolation: skip corrupt nested JARs without aborting parent.
            let _ = walk_zip_bytes(slice, &vpath, depth + 1, opts, budget, handler);
            continue;
        }

        budget.charge_entry(opts)?;
        budget.charge_bytes(data.len() as u64, opts)?;
        let kind = if data.starts_with(&[0xCA, 0xFE, 0xBA, 0xBE]) {
            EntryKind::Class
        } else {
            EntryKind::Resource
        };
        handler(VisitedEntry {
            virtual_path: vpath,
            kind,
            uncompressed_size: data.len() as u64,
            data,
        })?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_magic_bytes() {
        assert_eq!(detect_bytes(&[0xCA, 0xFE, 0xBA, 0xBE], None), InputKind::Class);
        assert_eq!(
            detect_bytes(&[0xAC, 0xED, 0x00, 0x05], None),
            InputKind::ObjectStream
        );
        assert_eq!(detect_bytes(b"JM\x01\x00rest", None), InputKind::Jmod);
        assert_eq!(detect_bytes(b"dex\n039\0", None), InputKind::Dex);
        assert_eq!(
            detect_bytes(&[0xCA, 0xFE, 0xDA, 0xDA], None),
            InputKind::Jimage
        );
    }

    #[test]
    fn case_fold_mapper_isolates_collisions() {
        let mut mapper = CaseFoldMapper::new();
        assert_eq!(mapper.resolve("pkg/A.java"), "pkg/A.java");
        assert_eq!(mapper.resolve("pkg/a.java"), "__case1/pkg/a.java");
        assert_eq!(mapper.resolve("PKG/A.java"), "__case2/PKG/A.java");
        assert_eq!(mapper.collision_count, 2);
    }
}
