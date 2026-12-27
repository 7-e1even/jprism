//! Pure-Rust reader for JDK 9+ JImage runtime images (`$JAVA_HOME/lib/modules`, `.jimage`).
//!
//! Supports both little-endian and big-endian JImage v1.0/v1.1 headers, random-access entry
//! reads (keeping only the index tables in memory), uncompressed resources, `"zip"` (zlib /
//! raw deflate), `"compact-cp"` (jlink constant-pool string sharing), and deterministic JAR export.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::read::{DeflateDecoder, ZlibDecoder};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, DateTime, ZipWriter};

use crate::{ContainerError, Result};

const IMAGE_MAGIC: u32 = 0xCAFE_DADA;
const RESOURCE_HEADER_MAGIC: u32 = 0xCAFE_FAFA;
const HEADER_SIZE: usize = 28;
const RESOURCE_HEADER_SIZE: usize = 29;
const MAX_TABLE_LENGTH: u32 = 1 << 24;
const DEFAULT_MAX_RESOURCE_SIZE: u64 = 256 * 1024 * 1024;
const MAX_DECOMPRESSOR_LAYERS: usize = 16;

const ATTR_MODULE: usize = 1;
const ATTR_PARENT: usize = 2;
const ATTR_BASE: usize = 3;
const ATTR_EXTENSION: usize = 4;
const ATTR_OFFSET: usize = 5;
const ATTR_COMPRESSED: usize = 6;
const ATTR_UNCOMPRESSED: usize = 7;
const ATTR_PREVIEW_FLAGS: usize = 8;
const ATTR_COUNT: usize = 9;

const COMPACT_CP_EXTERNALIZED_STRING: u8 = 23;
const COMPACT_CP_EXTERNALIZED_DESCRIPTOR: u8 = 25;
const CONSTANT_UTF8: u8 = 1;
const CONSTANT_LONG: u8 = 5;
const CONSTANT_DOUBLE: u8 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u32(self, b: &[u8]) -> u32 {
        match self {
            Endian::Little => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Endian::Big => u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        }
    }

    fn u64(self, b: &[u8]) -> u64 {
        match self {
            Endian::Little => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            Endian::Big => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        }
    }
}

/// Fixed 28-byte JImage header.
#[derive(Debug, Clone, Copy)]
pub struct JImageHeader {
    pub magic: u32,
    pub version: u32,
    pub flags: u32,
    pub resource_count: u32,
    pub table_length: u32,
    pub locations_size: u32,
    pub strings_size: u32,
}

impl JImageHeader {
    pub fn major(self) -> u16 {
        (self.version >> 16) as u16
    }

    pub fn minor(self) -> u16 {
        self.version as u16
    }
}

/// One indexed resource entry inside a JImage.
#[derive(Debug, Clone)]
pub struct JImageEntry {
    /// Full JImage path, e.g. `/java.base/java/lang/Object.class`.
    pub path: String,
    pub module: String,
    pub parent: String,
    pub base: String,
    pub extension: String,
    pub offset: u64,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub preview_flags: u32,
    /// Synthetic `/modules` and `/packages` namespace entries.
    pub directory: bool,
}

impl JImageEntry {
    /// Path without leading `/`.
    pub fn name(&self) -> &str {
        self.path.strip_prefix('/').unwrap_or(&self.path)
    }

    /// Relative path to use when projecting this resource into a flat JAR view.
    /// Regular `.class` files use their package path so sibling resolution works;
    /// `module-info.class` and non-class resources keep their module prefix.
    pub fn archive_name(&self) -> Option<String> {
        let name = if self.extension == "class" && !(self.base == "module-info" && self.parent.is_empty()) {
            if self.parent.is_empty() {
                format!("{}.{}", self.base, self.extension)
            } else {
                format!("{}/{}.{}", self.parent, self.base, self.extension)
            }
        } else {
            self.name().to_string()
        };
        if is_safe_archive_name(&name) {
            Some(name)
        } else {
            None
        }
    }
}

/// Backing storage for random-access reads.
enum Backing {
    File(File),
    Bytes(Vec<u8>),
}

impl Backing {
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        match self {
            Backing::File(f) => {
                f.seek(SeekFrom::Start(offset))?;
                f.read_exact(buf)?;
                Ok(())
            }
            Backing::Bytes(b) => {
                let start = usize::try_from(offset)
                    .map_err(|_| jimg_err("offset overflow"))?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or_else(|| jimg_err("range overflow"))?;
                if end > b.len() {
                    return Err(jimg_err("unexpected EOF reading jimage resource"));
                }
                buf.copy_from_slice(&b[start..end]);
                Ok(())
            }
        }
    }
}

/// Streaming random-access reader for JDK 9+ `.jimage` files.
pub struct JImageReader {
    backing: Backing,
    size: u64,
    endian: Endian,
    header: JImageHeader,
    index_size: u64,
    strings: Vec<u8>,
    entries: Vec<JImageEntry>,
    by_name: HashMap<String, usize>,
    max_resource_size: u64,
}

impl JImageReader {
    /// Open a `.jimage` file (e.g. `$JAVA_HOME/lib/modules`) without reading all resources into RAM.
    pub fn open_file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        Self::open_backing(Backing::File(file), size, DEFAULT_MAX_RESOURCE_SIZE)
    }

    /// Open a `.jimage` from an owned byte buffer.
    pub fn open_bytes(bytes: Vec<u8>) -> Result<Self> {
        let size = bytes.len() as u64;
        Self::open_backing(Backing::Bytes(bytes), size, DEFAULT_MAX_RESOURCE_SIZE)
    }

    fn open_backing(mut backing: Backing, size: u64, max_resource_size: u64) -> Result<Self> {
        if size < HEADER_SIZE as u64 {
            return Err(jimg_err(format!(
                "input size {size} is smaller than {HEADER_SIZE}-byte jimage header"
            )));
        }
        let mut raw = [0u8; HEADER_SIZE];
        backing.read_exact_at(0, &mut raw)?;

        let endian = if u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) == IMAGE_MAGIC {
            Endian::Little
        } else if u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) == IMAGE_MAGIC {
            Endian::Big
        } else {
            return Err(jimg_err("bad jimage magic"));
        };

        let header = JImageHeader {
            magic: endian.u32(&raw[0..4]),
            version: endian.u32(&raw[4..8]),
            flags: endian.u32(&raw[8..12]),
            resource_count: endian.u32(&raw[12..16]),
            table_length: endian.u32(&raw[16..20]),
            locations_size: endian.u32(&raw[20..24]),
            strings_size: endian.u32(&raw[24..28]),
        };

        if header.major() != 1 || header.minor() > 1 {
            return Err(jimg_err(format!(
                "unsupported jimage version {}.{}",
                header.major(),
                header.minor()
            )));
        }
        if header.table_length > MAX_TABLE_LENGTH {
            return Err(jimg_err(format!(
                "table_length {} exceeds limit {}",
                header.table_length, MAX_TABLE_LENGTH
            )));
        }
        if header.resource_count > header.table_length {
            return Err(jimg_err("resource_count exceeds table_length"));
        }

        let table_bytes = (header.table_length as u64) * 4;
        let index_size = (HEADER_SIZE as u64)
            .checked_add(table_bytes.saturating_mul(2))
            .and_then(|v| v.checked_add(header.locations_size as u64))
            .and_then(|v| v.checked_add(header.strings_size as u64))
            .ok_or_else(|| jimg_err("index size overflow"))?;
        if index_size > size {
            return Err(jimg_err(format!(
                "index size {index_size} exceeds input size {size}"
            )));
        }

        // Skip redirect table (`table_bytes`) and read offsets table (`table_bytes`).
        let offsets_pos = (HEADER_SIZE as u64) + table_bytes;
        let mut offset_raw = vec![0u8; table_bytes as usize];
        backing.read_exact_at(offsets_pos, &mut offset_raw)?;
        let mut offsets = Vec::with_capacity(header.table_length as usize);
        for chunk in offset_raw.chunks_exact(4) {
            offsets.push(endian.u32(chunk));
        }

        let locations_pos = offsets_pos + table_bytes;
        let mut locations = vec![0u8; header.locations_size as usize];
        backing.read_exact_at(locations_pos, &mut locations)?;

        let strings_pos = locations_pos + (header.locations_size as u64);
        let mut strings = vec![0u8; header.strings_size as usize];
        backing.read_exact_at(strings_pos, &mut strings)?;

        let mut seen_offsets: HashSet<u32> = HashSet::new();
        let mut entries: Vec<JImageEntry> = Vec::with_capacity(header.resource_count as usize);
        for off in offsets {
            if off == 0 || !seen_offsets.insert(off) {
                continue;
            }
            let entry = parse_entry(&locations, &strings, off)?;
            if !entry.path.is_empty() {
                entries.push(entry);
            }
        }
        entries.sort_by(|a, b| a.path.cmp(&b.path));

        let mut by_name = HashMap::with_capacity(entries.len());
        for (idx, e) in entries.iter().enumerate() {
            by_name.insert(e.name().to_string(), idx);
        }

        Ok(Self {
            backing,
            size,
            endian,
            header,
            index_size,
            strings,
            entries,
            by_name,
            max_resource_size,
        })
    }

    pub fn header(&self) -> JImageHeader {
        self.header
    }

    pub fn entries(&self) -> &[JImageEntry] {
        &self.entries
    }

    /// List unique module names present in this JImage (excluding `/modules` & `/packages`).
    pub fn modules(&self) -> Vec<String> {
        let mut mods: Vec<String> = self
            .entries
            .iter()
            .filter(|e| !e.directory && !e.module.is_empty())
            .map(|e| e.module.clone())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        mods.sort();
        mods
    }

    pub fn entry(&self, name: &str) -> Option<&JImageEntry> {
        let norm = normalize_entry_name(name);
        self.by_name.get(norm).map(|&idx| &self.entries[idx])
    }

    /// Read and decompress a single resource by entry index.
    pub fn read_entry_by_index(&mut self, index: usize) -> Result<Vec<u8>> {
        let entry = self
            .entries
            .get(index)
            .ok_or_else(|| jimg_err("entry index out of range"))?
            .clone();
        self.read_entry(&entry)
    }

    /// Read and decompress a single resource by JImage path (e.g. `java.base/java/lang/Object.class`).
    pub fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let norm = normalize_entry_name(name);
        let &idx = self
            .by_name
            .get(norm)
            .ok_or_else(|| jimg_err(format!("entry '{name}' not found")))?;
        if self.entries[idx].directory {
            return Err(jimg_err(format!("entry '{name}' is a directory")));
        }
        self.read_entry_by_index(idx)
    }

    /// Read and decompress a specific `JImageEntry`.
    pub fn read_entry(&mut self, entry: &JImageEntry) -> Result<Vec<u8>> {
        let raw_size = if entry.compressed_size != 0 {
            entry.compressed_size
        } else {
            entry.uncompressed_size
        };
        if raw_size > self.max_resource_size {
            return Err(ContainerError::LimitExceeded(format!(
                "jimage resource '{}' size {raw_size} exceeds limit {}",
                entry.name(),
                self.max_resource_size
            )));
        }
        let start = self
            .index_size
            .checked_add(entry.offset)
            .ok_or_else(|| jimg_err("resource offset overflow"))?;
        if start > self.size || raw_size > self.size - start {
            return Err(jimg_err(format!(
                "resource '{}' exceeds jimage bounds",
                entry.name()
            )));
        }
        let mut payload = vec![0u8; raw_size as usize];
        self.backing.read_exact_at(start, &mut payload)?;
        if entry.compressed_size == 0 {
            return Ok(payload);
        }
        self.decompress(entry, payload)
    }

    /// Export this JImage (optionally filtered to one module) as a deterministic `.jar` file.
    pub fn write_jar<W: Write + Seek>(
        &mut self,
        writer: W,
        module_filter: Option<&str>,
    ) -> Result<usize> {
        let mut zw = ZipWriter::new(writer);
        let opts = SimpleFileOptions::default()
            .compression_method(CompressionMethod::Stored)
            .last_modified_time(DateTime::default())
            .unix_permissions(0o644);

        let mut seen: HashSet<String> = HashSet::new();
        let mut written = 0usize;
        let indices: Vec<usize> = (0..self.entries.len()).collect();

        for idx in indices {
            let entry = self.entries[idx].clone();
            if entry.directory {
                continue;
            }
            if let Some(m) = module_filter {
                if entry.module != m {
                    continue;
                }
            }
            let Some(mut jar_name) = entry.archive_name() else {
                continue;
            };
            if !seen.insert(jar_name.clone()) {
                // Keep collision-isolated under module prefix instead of aborting
                jar_name = entry.name().to_string();
                if !is_safe_archive_name(&jar_name) || !seen.insert(jar_name.clone()) {
                    continue;
                }
            }
            let data = self.read_entry(&entry)?;
            zw.start_file(jar_name, opts)?;
            zw.write_all(&data)?;
            written += 1;
        }
        zw.finish()?;
        Ok(written)
    }

    fn decompress(&self, entry: &JImageEntry, mut current: Vec<u8>) -> Result<Vec<u8>> {
        for depth in 0..=MAX_DECOMPRESSOR_LAYERS {
            if depth == MAX_DECOMPRESSOR_LAYERS {
                return Err(jimg_err(format!(
                    "resource '{}' has too many decompressor layers",
                    entry.name()
                )));
            }
            if current.len() < RESOURCE_HEADER_SIZE {
                return Err(jimg_err(format!(
                    "resource '{}' has truncated decompressor header",
                    entry.name()
                )));
            }
            if self.endian.u32(&current[0..4]) != RESOURCE_HEADER_MAGIC {
                return Err(jimg_err(format!(
                    "resource '{}' missing 0xCAFEFAFA decompressor magic",
                    entry.name()
                )));
            }
            let comp_size = self.endian.u64(&current[4..12]);
            let uncomp_size = self.endian.u64(&current[12..20]);
            let comp_name_off = self.endian.u32(&current[20..24]);
            let terminal = current[28];

            if comp_size > self.max_resource_size || uncomp_size > self.max_resource_size {
                return Err(ContainerError::LimitExceeded(format!(
                    "resource '{}' decompressor size exceeds limit",
                    entry.name()
                )));
            }
            if comp_size > (current.len() - RESOURCE_HEADER_SIZE) as u64 {
                return Err(jimg_err(format!(
                    "resource '{}' compressed payload exceeds entry bounds",
                    entry.name()
                )));
            }
            let compressor = string_at(&self.strings, comp_name_off)?;
            let payload = &current[RESOURCE_HEADER_SIZE..RESOURCE_HEADER_SIZE + comp_size as usize];

            let next = match compressor {
                "zip" => decompress_zip(payload, uncomp_size, self.max_resource_size)?,
                "compact-cp" => {
                    decompress_compact_cp(&self.strings, payload, uncomp_size, entry.name())?
                }
                other => {
                    return Err(jimg_err(format!(
                        "resource '{}' uses unsupported compressor '{other}'",
                        entry.name()
                    )));
                }
            };

            current = next;
            if terminal != 0 {
                break;
            }
        }
        if current.len() as u64 != entry.uncompressed_size {
            return Err(jimg_err(format!(
                "resource '{}' decompressed to {} bytes, expected {}",
                entry.name(),
                current.len(),
                entry.uncompressed_size
            )));
        }
        Ok(current)
    }
}

fn parse_entry(locations: &[u8], strings: &[u8], offset: u32) -> Result<JImageEntry> {
    let attrs = parse_attributes(locations, offset)?;
    let module = string_at_u64(strings, attrs[ATTR_MODULE])?.to_string();
    let parent = string_at_u64(strings, attrs[ATTR_PARENT])?.to_string();
    let base = string_at_u64(strings, attrs[ATTR_BASE])?.to_string();
    let extension = string_at_u64(strings, attrs[ATTR_EXTENSION])?.to_string();

    let mut path = String::new();
    if !module.is_empty() {
        path.push('/');
        path.push_str(&module);
        path.push('/');
    }
    if !parent.is_empty() {
        path.push_str(&parent);
        path.push('/');
    }
    path.push_str(&base);
    if !extension.is_empty() {
        path.push('.');
        path.push_str(&extension);
    }

    let directory = module == "modules" || module == "packages" || base.is_empty();
    Ok(JImageEntry {
        path,
        module,
        parent,
        base,
        extension,
        offset: attrs[ATTR_OFFSET],
        compressed_size: attrs[ATTR_COMPRESSED],
        uncompressed_size: attrs[ATTR_UNCOMPRESSED],
        preview_flags: attrs[ATTR_PREVIEW_FLAGS] as u32,
        directory,
    })
}

fn parse_attributes(locations: &[u8], offset: u32) -> Result<[u64; ATTR_COUNT]> {
    let mut attrs = [0u64; ATTR_COUNT];
    let mut pos = offset as usize;
    if pos >= locations.len() {
        return Err(jimg_err(format!("location offset {offset} out of range")));
    }
    loop {
        if pos >= locations.len() {
            return Err(jimg_err("unterminated location attribute stream"));
        }
        let header = locations[pos];
        pos += 1;
        if header <= 7 {
            break;
        }
        let kind = (header >> 3) as usize;
        if kind >= ATTR_COUNT {
            return Err(jimg_err(format!("invalid attribute kind {kind}")));
        }
        let len = ((header & 0x07) as usize) + 1;
        if pos + len > locations.len() {
            return Err(jimg_err("truncated attribute value"));
        }
        let mut val = 0u64;
        for &b in &locations[pos..pos + len] {
            val = (val << 8) | (b as u64);
        }
        pos += len;
        attrs[kind] = val;
    }
    Ok(attrs)
}

fn string_at_u64(strings: &[u8], offset: u64) -> Result<&str> {
    let off = u32::try_from(offset).map_err(|_| jimg_err("string offset overflow"))?;
    string_at(strings, off)
}

fn string_at(strings: &[u8], offset: u32) -> Result<&str> {
    if offset == 0 {
        return Ok("");
    }
    let start = offset as usize;
    if start >= strings.len() {
        return Err(jimg_err(format!("string offset {offset} out of range")));
    }
    let rest = &strings[start..];
    let end = rest
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| jimg_err("unterminated jimage string"))?;
    std::str::from_utf8(&rest[..end]).map_err(|_| jimg_err("invalid UTF-8 in jimage string table"))
}

fn decompress_zip(payload: &[u8], expected: u64, limit: u64) -> Result<Vec<u8>> {
    if expected > limit {
        return Err(ContainerError::LimitExceeded(format!(
            "inflated size {expected} exceeds limit {limit}"
        )));
    }
    // Try zlib wrapper first, fall back to raw deflate
    let mut out = Vec::with_capacity(expected as usize);
    let mut zr = ZlibDecoder::new(Cursor::new(payload)).take(expected.saturating_add(1));
    if zr.read_to_end(&mut out).is_ok() && out.len() as u64 == expected {
        return Ok(out);
    }
    out.clear();
    let mut dr = DeflateDecoder::new(Cursor::new(payload)).take(expected.saturating_add(1));
    dr.read_to_end(&mut out)?;
    if out.len() as u64 != expected {
        return Err(jimg_err(format!(
            "inflated {} bytes, expected {expected}",
            out.len()
        )));
    }
    Ok(out)
}

fn decompress_compact_cp(
    strings: &[u8],
    data: &[u8],
    uncompressed_size: u64,
    entry_name: &str,
) -> Result<Vec<u8>> {
    if data.len() < 10 {
        return Err(jimg_err(format!(
            "compact-cp '{entry_name}' shorter than 10-byte class header"
        )));
    }
    let cap = usize::try_from(uncompressed_size).map_err(|_| jimg_err("compact-cp size overflow"))?;
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&data[..10]);
    let cp_count = u16::from_be_bytes([data[8], data[9]]) as usize;
    let mut pos = 10usize;
    let mut index = 1usize;

    while index < cp_count {
        if pos >= data.len() {
            return Err(jimg_err(format!(
                "compact-cp '{entry_name}': constant pool truncated at {index}"
            )));
        }
        let tag = data[pos];
        pos += 1;
        match tag {
            COMPACT_CP_EXTERNALIZED_STRING => {
                let (str_idx, next) = decompress_int(data, pos)?;
                pos = next;
                let s = string_at(strings, str_idx as u32)?;
                let sb = s.as_bytes();
                if sb.len() > 0xFFFF {
                    return Err(jimg_err("compact-cp string exceeds 65535 bytes"));
                }
                out.push(CONSTANT_UTF8);
                out.extend_from_slice(&(sb.len() as u16).to_be_bytes());
                out.extend_from_slice(sb);
            }
            COMPACT_CP_EXTERNALIZED_DESCRIPTOR => {
                let (desc_idx, next) = decompress_int(data, pos)?;
                pos = next;
                let (indexes_len, next) = decompress_int(data, pos)?;
                pos = next;
                let desc = string_at(strings, desc_idx as u32)?;
                if indexes_len > data.len() - pos {
                    return Err(jimg_err("compact-cp descriptor index stream truncated"));
                }
                let indexes = &data[pos..pos + indexes_len];
                pos += indexes_len;

                out.push(CONSTANT_UTF8);
                let len_pos = out.len();
                out.extend_from_slice(&[0u8, 0u8]);
                let mut desc_len = 0usize;

                if indexes_len > 0 {
                    let mut idx_pos = 0usize;
                    for &c in desc.as_bytes() {
                        out.push(c);
                        desc_len += 1;
                        if c != b'L' {
                            continue;
                        }
                        let (pkg_idx, next) = decompress_int(indexes, idx_pos)?;
                        idx_pos = next;
                        let pkg = string_at(strings, pkg_idx as u32)?;
                        if !pkg.is_empty() {
                            out.extend_from_slice(pkg.as_bytes());
                            out.push(b'/');
                            desc_len += pkg.len() + 1;
                        }
                        let (cls_idx, next) = decompress_int(indexes, idx_pos)?;
                        idx_pos = next;
                        let cls = string_at(strings, cls_idx as u32)?;
                        out.extend_from_slice(cls.as_bytes());
                        desc_len += cls.len();
                    }
                } else {
                    out.extend_from_slice(desc.as_bytes());
                    desc_len = desc.len();
                }

                if desc_len > 0xFFFF {
                    return Err(jimg_err("compact-cp descriptor exceeds 65535 bytes"));
                }
                let lb = (desc_len as u16).to_be_bytes();
                out[len_pos] = lb[0];
                out[len_pos + 1] = lb[1];
            }
            CONSTANT_UTF8 => {
                if pos + 2 > data.len() {
                    return Err(jimg_err("compact-cp UTF8 length truncated"));
                }
                let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                if pos + 2 + len > data.len() {
                    return Err(jimg_err("compact-cp UTF8 payload truncated"));
                }
                out.push(CONSTANT_UTF8);
                out.extend_from_slice(&data[pos..pos + 2 + len]);
                pos += 2 + len;
            }
            CONSTANT_LONG | CONSTANT_DOUBLE => {
                if pos + 8 > data.len() {
                    return Err(jimg_err("compact-cp wide constant truncated"));
                }
                out.push(tag);
                out.extend_from_slice(&data[pos..pos + 8]);
                pos += 8;
                index += 1;
            }
            other => {
                let sz = match other {
                    3 | 4 | 9 | 10 | 11 | 12 | 17 | 18 => 4,
                    7 | 8 | 16 | 19 | 20 => 2,
                    15 => 3,
                    _ => {
                        return Err(jimg_err(format!(
                            "compact-cp unsupported constant-pool tag {other}"
                        )))
                    }
                };
                if pos + sz > data.len() {
                    return Err(jimg_err("compact-cp constant truncated"));
                }
                out.push(other);
                out.extend_from_slice(&data[pos..pos + sz]);
                pos += sz;
            }
        }
        index += 1;
    }

    out.extend_from_slice(&data[pos..]);
    if out.len() as u64 != uncompressed_size {
        return Err(jimg_err(format!(
            "compact-cp '{entry_name}' reconstructed {} bytes, expected {uncompressed_size}",
            out.len()
        )));
    }
    Ok(out)
}

fn decompress_int(data: &[u8], pos: usize) -> Result<(usize, usize)> {
    if pos >= data.len() {
        return Err(jimg_err("truncated compressed int"));
    }
    let first = data[pos];
    if first < 0x80 {
        if pos + 4 > data.len() {
            return Err(jimg_err("truncated 4-byte constant-pool index"));
        }
        let v = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        return Ok((v as usize, pos + 4));
    }
    let len = ((first & 0x60) >> 5) as usize;
    if !(1..=3).contains(&len) || pos + len > data.len() {
        return Err(jimg_err("invalid compressed int length"));
    }
    let mut val = (first & 0x1F) as usize;
    for &b in &data[pos + 1..pos + len] {
        val = (val << 8) | (b as usize);
    }
    Ok((val, pos + len))
}

fn normalize_entry_name(name: &str) -> &str {
    let s = name.strip_prefix('/').unwrap_or(name);
    s.strip_prefix("modules/").unwrap_or(s)
}

fn is_safe_archive_name(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.contains('\\') {
        return false;
    }
    name.split('/').all(|p| !p.is_empty() && p != "." && p != "..")
}

fn jimg_err(msg: impl Into<String>) -> ContainerError {
    ContainerError::FormatError(format!("jimage: {}", msg.into()))
}
