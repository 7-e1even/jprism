macro_rules! out {
    ($($arg:tt)*) => {
        crate::write_out(format_args!($($arg)*))?
    };
}

macro_rules! outln {
    () => {
        crate::write_out(format_args!("\n"))?
    };
    ($($arg:tt)*) => {
        crate::write_outln(format_args!($($arg)*))?
    };
}

mod nav;
mod update;

pub(crate) fn write_out(args: std::fmt::Arguments<'_>) -> io::Result<()> {
    use std::io::Write as _;
    let mut stdout = io::stdout().lock();
    stdout.write_fmt(args)
}

pub(crate) fn write_outln(args: std::fmt::Arguments<'_>) -> io::Result<()> {
    use std::io::Write as _;
    let mut stdout = io::stdout().lock();
    stdout.write_fmt(args)?;
    stdout.write_all(b"\n")
}

fn is_broken_pipe(mut err: &(dyn std::error::Error + 'static)) -> bool {
    loop {
        if let Some(io_err) = err.downcast_ref::<io::Error>() {
            if io_err.kind() == io::ErrorKind::BrokenPipe {
                return true;
            }
        }
        match err.source() {
            Some(next) => err = next,
            None => return false,
        }
    }
}

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use base64::Engine as _;
use clap::{Parser, Subcommand};
use jprism_classfile::info::ClassInfo;
use jprism_classfile::ClassFile;
use jprism_container::{
    detect_path, sha256_file, walk_path, CaseFoldMapper, EntryKind, InputKind, JImageReader,
    WalkOptions,
};
use jprism_decompiler::{
    decompile_bundle_parallel, decompile_class_with_options, sanitized_java_rel_path,
    DecompileOptions,
};
use jprism_dex::{convert_android_path, dex2jar_file, LowerOptions};
use serde::Serialize;

#[derive(Parser)]
#[command(
    name = "jprism",
    version,
    about = "Pure-Rust Java/Android binary toolkit: decompiler, DEX converter, serialization codec, and call-graph navigator"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print the structure of a `.class` file (version, flags, annotations, fields, methods)
    Classinfo {
        /// Path to a `.class` file
        path: PathBuf,
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Read-only inventory and class analysis of Java archives, JImage, classes, or directories
    Inspect {
        /// Path to a `.class`, `.jar`, `.war`, `.ear`, `.aar`, `.jmod`, `.jimage`/`lib/modules`, or directory
        path: PathBuf,
        /// Output as JSON
        #[arg(long)]
        json: bool,
        /// Do not recurse into nested JAR/WAR/EAR archives
        #[arg(long)]
        no_nested: bool,
        /// Target Java release for Multi-Release JAR resolution (JEP 238, e.g. 17, 21)
        #[arg(long)]
        target_release: Option<u16>,
        /// Filter JImage entries to one module (e.g. java.base)
        #[arg(long)]
        module: Option<String>,
    },
    /// Java ObjectStream serialization tools (tojson / fromjson)
    Serial {
        #[command(subcommand)]
        action: SerialCmd,
    },
    /// Decompile `.class`, archives (`.jar`/`.war`/`.ear`/`.aar`/`.jmod`/`.jimage`/`.apk`/`.dex`), or directories of JARs to Java source
    Decompile {
        /// One or more paths: `.class`, archive, or directory (recursively discovers all JARs/WARs/APKs/.class files)
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Output `.java` file (for single `.class`) or output directory (for multi-class/archive/batch)
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Do not recurse into nested JAR/WAR/EAR archives
        #[arg(long)]
        no_nested: bool,
        /// Export structured workspace layout (`sources/`, `resources/`, `manifest.json`)
        #[arg(long)]
        structured: bool,
        /// Merge multiple archives into one unified output tree (sharing cross-JAR type index) instead of per-archive subdirectories
        #[arg(long)]
        merge: bool,
        /// Target Java release for Multi-Release JAR resolution (JEP 238, e.g. 17, 21)
        #[arg(long)]
        target_release: Option<u16>,
        /// Filter JImage entries to one module (e.g. java.base)
        #[arg(long)]
        module: Option<String>,
        /// Number of parallel worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Fail on the first method or archive error instead of emitting stubs / skipping broken archives
        #[arg(long)]
        fail_fast: bool,
    },
    /// Convert a JDK 9+ `.jimage` (e.g. `$JAVA_HOME/lib/modules`) into a deterministic `.jar`
    Jimage2jar {
        /// Path to a `.jimage` or `$JAVA_HOME/lib/modules` file
        path: PathBuf,
        /// Output `.jar` file path
        #[arg(short, long)]
        output: PathBuf,
        /// Optional module name filter (e.g. java.base)
        #[arg(long)]
        module: Option<String>,
    },
    /// Convert Android `.dex`, `.apk`, `.aab`, `.apks`, `.xapk`, or `.apkm` into a deterministic `.jar`
    Dex2jar {
        /// Path to a `.dex`, `.apk`, `.aab`, `.apks`, `.xapk`, or `.apkm` file
        path: PathBuf,
        /// Output `.jar` file path
        #[arg(short, long)]
        output: PathBuf,
        /// Fail on the first DEX method/class error instead of emitting throwing stubs
        #[arg(long)]
        strict: bool,
    },
    /// Build a compact binary structural navigation & call-graph index (`.jidx`) from JARs, directories, JImage, or `.class` files
    Index {
        /// One or more paths: `.class`, archive (`.jar`/`.war`/`.ear`/`.aar`/`.jmod`/`.jimage`/`.apk`/`.dex`), or directory
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        /// Output `.jidx` index file path
        #[arg(short, long)]
        output: PathBuf,
        /// Incrementally add paths into an existing `.jidx` file (preserves previously indexed sources)
        #[arg(long, visible_alias = "append")]
        add: bool,
        /// Do not recurse into nested JAR/WAR/EAR archives
        #[arg(long)]
        no_nested: bool,
        /// Target Java release for Multi-Release JAR resolution (JEP 238, e.g. 17, 21)
        #[arg(long)]
        target_release: Option<u16>,
        /// Filter JImage entries to one module (e.g. java.base)
        #[arg(long)]
        module: Option<String>,
        /// Number of parallel worker threads (defaults to CPU count)
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Output build summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Query a `.jidx` index for call graphs, shortest paths, hierarchy, refs, outlines, and on-demand decompilation
    Nav {
        /// Path to `.jidx` index file (falls back to `JPRISM_INDEX` env var)
        #[arg(short, long, global = true)]
        index: Option<PathBuf>,
        /// Output query results as JSON
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        action: nav::NavCmd,
    },
    /// Check for updates or self-update the `jprism` binary from GitHub Releases
    #[command(visible_alias = "self-update")]
    Update {
        /// Only check if a newer version is available without modifying the binary
        #[arg(long)]
        check: bool,
        /// Install a specific release tag/version (e.g. v0.1.0 or 0.1.0) instead of latest
        #[arg(long)]
        version: Option<String>,
        /// Reinstall even if already on the target version
        #[arg(long)]
        force: bool,
        /// GitHub repository in `owner/name` format (env: `JPRISM_UPDATE_REPO`, default: `7-e1even/jprism`)
        #[arg(long)]
        repo: Option<String>,
        /// Custom release base URL or mirror (env: `JPRISM_RELEASE_BASE_URL`; supports `file://` and `{tag}`)
        #[arg(long)]
        base_url: Option<String>,
        /// Override release target triple (defaults to host platform)
        #[arg(long)]
        target: Option<String>,
        /// Replace a specific binary path instead of the currently running executable
        #[arg(long)]
        install_path: Option<PathBuf>,
        /// Output machine-readable JSON (for plugin managers like reina)
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum SerialCmd {
    /// Decode Java serialized bytes to byte-faithful JSON
    Tojson {
        /// Input file path, or `-` for stdin
        input: String,
        /// Interpret input as hexadecimal text
        #[arg(long, conflicts_with = "base64")]
        hex: bool,
        /// Interpret input as Base64 text (e.g. rO0AB...)
        #[arg(long, conflicts_with = "hex")]
        base64: bool,
    },
    /// Re-encode JSON back into Java serialized bytes (prints hex by default)
    Fromjson {
        /// Input JSON file path, or `-` for stdin
        input: String,
        /// Write raw binary bytes to this output file
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Print Base64 instead of hex when writing to stdout
        #[arg(long)]
        base64: bool,
    },
}

#[derive(Debug, Serialize)]
struct InspectReport {
    path: String,
    kind: InputKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    class_count: usize,
    resource_count: usize,
    nested_archive_count: usize,
    parse_errors: Vec<InspectError>,
    nested_archives: Vec<String>,
    classes: Vec<InspectedClass>,
    resources: Vec<String>,
}

#[derive(Debug, Serialize)]
struct InspectedClass {
    entry: String,
    info: ClassInfo,
}

#[derive(Debug, Serialize)]
struct InspectError {
    entry: String,
    error: String,
}

#[derive(Debug, Serialize)]
struct DecompileManifest {
    input: String,
    kind: InputKind,
    classes_parsed: usize,
    compilation_units: usize,
    resources_exported: usize,
    nested_archives: Vec<String>,
    case_collisions_isolated: usize,
    stub_methods: Vec<String>,
    parse_errors: Vec<String>,
}

#[derive(Debug, Serialize)]
struct BatchArchiveEntry {
    input: String,
    output_dir: String,
    kind: InputKind,
    status: String,
    classes_parsed: usize,
    compilation_units: usize,
    stubs: usize,
    case_collisions: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct BatchManifest {
    inputs: Vec<String>,
    archives_total: usize,
    archives_succeeded: usize,
    archives_skipped: usize,
    archives_failed: usize,
    total_classes_parsed: usize,
    total_compilation_units: usize,
    total_stubs: usize,
    entries: Vec<BatchArchiveEntry>,
}

fn main() -> ExitCode {
    update::cleanup_stale_old_binary();
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            if is_broken_pipe(err.as_ref()) {
                return ExitCode::SUCCESS;
            }
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Classinfo { path, json } => cmd_classinfo(&path, json),
        Commands::Inspect {
            path,
            json,
            no_nested,
            target_release,
            module,
        } => cmd_inspect(&path, json, !no_nested, target_release, module),
        Commands::Serial { action } => match action {
            SerialCmd::Tojson {
                input,
                hex: as_hex,
                base64: as_b64,
            } => cmd_serial_tojson(&input, as_hex, as_b64),
            SerialCmd::Fromjson {
                input,
                output,
                base64: as_b64,
            } => cmd_serial_fromjson(&input, output.as_deref(), as_b64),
        },
        Commands::Decompile {
            paths,
            output,
            no_nested,
            structured,
            merge,
            target_release,
            module,
            jobs,
            fail_fast,
        } => cmd_decompile_batch(
            &paths,
            output.as_deref(),
            !no_nested,
            structured,
            merge,
            target_release,
            module,
            jobs,
            fail_fast,
        ),
        Commands::Jimage2jar {
            path,
            output,
            module,
        } => cmd_jimage2jar(&path, &output, module.as_deref()),
        Commands::Dex2jar {
            path,
            output,
            strict,
        } => cmd_dex2jar(&path, &output, strict),
        Commands::Index {
            paths,
            output,
            add,
            no_nested,
            target_release,
            module,
            jobs,
            json,
        } => nav::cmd_index(
            &paths,
            &output,
            add,
            !no_nested,
            target_release,
            module,
            jobs,
            json,
        ),
        Commands::Nav {
            index,
            json,
            action,
        } => nav::cmd_nav(index, json, action),
        Commands::Update {
            check,
            version,
            force,
            repo,
            base_url,
            target,
            install_path,
            json,
        } => update::cmd_update(update::UpdateOptions {
            check_only: check,
            version,
            force,
            repo,
            base_url,
            target,
            install_path,
            json,
        }),
    }
}

fn cmd_classinfo(path: &Path, as_json: bool) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let cf = ClassFile::parse(&bytes)?;
    let info = cf.info();

    if as_json {
        outln!("{}", serde_json::to_string_pretty(&info)?);
        return Ok(());
    }

    outln!("class:      {}", info.class_name);
    if let Some(sup) = &info.super_name {
        outln!("super:      {sup}");
    }
    if !info.interfaces.is_empty() {
        outln!("interfaces: {}", info.interfaces.join(", "));
    }
    outln!(
        "version:    {}.{} ({})",
        info.major_version, info.minor_version, info.java_version
    );
    outln!("access:     {}", info.access_flags.join(" "));
    outln!("constants:  {}", info.constant_pool_count);
    if let Some(sf) = &info.source_file {
        outln!("source:     {sf}");
    }
    if let Some(sig) = &info.signature {
        outln!("signature:  {sig}");
    }
    if !info.annotations.is_empty() {
        outln!("annotations: {}", info.annotations.join(" "));
    }
    outln!();
    outln!("fields ({}):", info.fields.len());
    for f in &info.fields {
        let flags = f.access_flags.join(" ");
        outln!("  {} {} : {}", flags, f.name, f.descriptor);
    }
    outln!();
    outln!("methods ({}):", info.methods.len());
    for m in &info.methods {
        let flags = m.access_flags.join(" ");
        let code = m
            .code_bytes
            .map(|n| format!(" [{n}B]"))
            .unwrap_or_default();
        outln!("  {} {}{}{}", flags, m.name, m.descriptor, code);
    }
    Ok(())
}

fn cmd_inspect(
    path: &Path,
    as_json: bool,
    recurse_nested: bool,
    target_release: Option<u16>,
    module_filter: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let sha256 = if path.is_file() {
        Some(sha256_file(path)?)
    } else {
        None
    };

    let opts = WalkOptions {
        recurse_nested_archives: recurse_nested,
        target_release,
        module_filter,
        ..WalkOptions::default()
    };

    let mut classes = Vec::new();
    let mut resources = Vec::new();
    let mut nested_archives = Vec::new();
    let mut parse_errors = Vec::new();

    let detected = detect_path(path)?;
    let kind = if detected.is_android_dex_container() {
        let converted = convert_android_path(path, &LowerOptions { strict: false })?;
        for diag in converted.diagnostics {
            parse_errors.push(InspectError {
                entry: diag.location,
                error: diag.message,
            });
        }
        for (entry, data) in converted.classes {
            match ClassFile::parse(&data) {
                Ok(cf) => classes.push(InspectedClass {
                    entry,
                    info: cf.info(),
                }),
                Err(e) => parse_errors.push(InspectError {
                    entry,
                    error: e.to_string(),
                }),
            }
        }
        if detected != InputKind::Dex {
            let _ = walk_path(path, &opts, |entry| {
                if entry.kind == EntryKind::Resource {
                    resources.push(entry.virtual_path);
                } else if entry.kind == EntryKind::NestedArchive {
                    nested_archives.push(entry.virtual_path);
                }
                Ok(())
            });
        }
        detected
    } else {
        walk_path(path, &opts, |entry| {
            match entry.kind {
                EntryKind::Class => match ClassFile::parse(&entry.data) {
                    Ok(cf) => classes.push(InspectedClass {
                        entry: entry.virtual_path,
                        info: cf.info(),
                    }),
                    Err(e) => parse_errors.push(InspectError {
                        entry: entry.virtual_path,
                        error: e.to_string(),
                    }),
                },
                EntryKind::Resource => resources.push(entry.virtual_path),
                EntryKind::NestedArchive => nested_archives.push(entry.virtual_path),
            }
            Ok(())
        })?
    };

    let report = InspectReport {
        path: path.display().to_string(),
        kind,
        sha256,
        class_count: classes.len(),
        resource_count: resources.len(),
        nested_archive_count: nested_archives.len(),
        parse_errors,
        nested_archives,
        classes,
        resources,
    };

    if as_json {
        outln!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    outln!("path:            {}", report.path);
    outln!("format:          {}", report.kind.as_str());
    if let Some(h) = &report.sha256 {
        outln!("sha256:          {h}");
    }
    outln!("classes:         {}", report.class_count);
    outln!("resources:       {}", report.resource_count);
    outln!("nested_archives: {}", report.nested_archive_count);
    outln!("parse_errors:    {}", report.parse_errors.len());
    for nested in &report.nested_archives {
        outln!("  [archive] {nested}");
    }
    for cls in &report.classes {
        outln!(
            "  [class]   {} ({}, {} methods)",
            cls.info.class_name,
            cls.info.java_version,
            cls.info.methods.len()
        );
    }
    for err in &report.parse_errors {
        outln!("  [error]   {}: {}", err.entry, err.error);
    }
    Ok(())
}

fn read_input_bytes(input: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if input == "-" {
        let mut buf = Vec::new();
        io::stdin().read_to_end(&mut buf)?;
        Ok(buf)
    } else {
        Ok(fs::read(input)?)
    }
}

fn cmd_serial_tojson(
    input: &str,
    as_hex: bool,
    as_b64: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let raw_in = read_input_bytes(input)?;
    let bytes = if as_hex {
        let cleaned: String = String::from_utf8(raw_in)?
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        let trimmed = cleaned.strip_prefix("0x").unwrap_or(&cleaned);
        hex::decode(trimmed)?
    } else if as_b64 {
        let cleaned: String = String::from_utf8(raw_in)?
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        base64::engine::general_purpose::STANDARD.decode(cleaned)?
    } else {
        raw_in
    };

    let json = jprism_serial::to_json_pretty(&bytes)?;
    outln!("{json}");
    Ok(())
}

fn cmd_serial_fromjson(
    input: &str,
    output: Option<&Path>,
    as_b64: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let raw_in = read_input_bytes(input)?;
    let json_str = String::from_utf8(raw_in)?;
    let bytes = jprism_serial::from_json(&json_str)?;

    if let Some(out_path) = output {
        fs::write(out_path, &bytes)?;
    } else if as_b64 {
        outln!("{}", base64::engine::general_purpose::STANDARD.encode(&bytes));
    } else {
        outln!("{}", hex::encode(&bytes));
    }
    Ok(())
}

fn cmd_dex2jar(
    path: &Path,
    output: &Path,
    strict: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let res = dex2jar_file(path, output, &LowerOptions { strict })?;
    eprintln!(
        "converted {} class(es) from {} DEX stream(s) in {} into {} (diagnostics={})",
        res.classes.len(),
        res.dex_count,
        path.display(),
        output.display(),
        res.diagnostics.len()
    );
    for d in &res.diagnostics {
        eprintln!("warning: {}: {}", d.location, d.message);
    }
    Ok(())
}

fn cmd_jimage2jar(
    path: &Path,
    output: &Path,
    module_filter: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut reader = JImageReader::open_file(path)?;
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let out_file = File::create(output)?;
    let count = reader.write_jar(out_file, module_filter)?;
    eprintln!(
        "exported {} entry/entries from {} into {}",
        count,
        path.display(),
        output.display()
    );
    Ok(())
}

fn sanitize_safe_rel_path(raw: &str) -> Option<String> {
    let clean = raw.replace('\\', "/").replace("!/", "/");
    let parts: Vec<&str> = clean
        .split('/')
        .filter(|p| !p.is_empty() && *p != "." && *p != "..")
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

#[derive(Debug, Clone)]
struct DiscoveredArchive {
    path: PathBuf,
    rel_stem: String,
    kind: InputKind,
}

fn is_decompile_archive_kind(kind: InputKind) -> bool {
    matches!(
        kind,
        InputKind::Jar
            | InputKind::War
            | InputKind::Ear
            | InputKind::Aar
            | InputKind::Jmod
            | InputKind::Jimage
            | InputKind::Apk
            | InputKind::Aab
            | InputKind::Apks
            | InputKind::Dex
    )
}

fn file_has_valid_archive_magic(path: &Path, kind: InputKind) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    let Ok(n) = f.read(&mut magic) else {
        return false;
    };
    if n < 4 {
        return false;
    }
    match kind {
        InputKind::Jmod => &magic == b"JM\x01\x00",
        InputKind::Jimage => matches!(&magic, [0xCA, 0xFE, 0xDA, 0xDA] | [0xDA, 0xDA, 0xFE, 0xCA]),
        InputKind::Dex => &magic == b"dex\n",
        InputKind::Jar
        | InputKind::War
        | InputKind::Ear
        | InputKind::Aar
        | InputKind::Apk
        | InputKind::Aab
        | InputKind::Apks
        | InputKind::Zip => matches!(
            &magic,
            [b'P', b'K', 0x03, 0x04] | [b'P', b'K', 0x05, 0x06] | [b'P', b'K', 0x07, 0x08]
        ),
        _ => false,
    }
}

fn make_unique_stem(raw_stem: String, used: &mut HashSet<String>) -> String {
    let lower = raw_stem.to_ascii_lowercase();
    if used.insert(lower) {
        return raw_stem;
    }
    let mut k = 1usize;
    loop {
        let cand = format!("{raw_stem}_{k}");
        if used.insert(cand.to_ascii_lowercase()) {
            return cand;
        }
        k += 1;
    }
}

fn discover_recursive_dir(
    root: &Path,
    dir: &Path,
    used_stems: &mut HashSet<String>,
    archives: &mut Vec<DiscoveredArchive>,
    loose_classes: &mut Vec<PathBuf>,
    skipped_files: &mut Vec<(PathBuf, String)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            discover_recursive_dir(root, &p, used_stems, archives, loose_classes, skipped_files)?;
        } else if ft.is_file() {
            let kind = match detect_path(&p) {
                Ok(k) => k,
                Err(_) => continue,
            };
            if kind == InputKind::Class {
                loose_classes.push(p);
            } else if is_decompile_archive_kind(kind) {
                if !file_has_valid_archive_magic(&p, kind) {
                    skipped_files.push((
                        p,
                        format!("invalid/corrupt {} header (not a valid archive)", kind.as_str()),
                    ));
                    continue;
                }
                let rel = p.strip_prefix(root).unwrap_or(&p);
                let stem_path = rel.with_extension("");
                let raw_stem = sanitize_safe_rel_path(&stem_path.to_string_lossy())
                    .unwrap_or_else(|| "archive".to_string());
                let rel_stem = make_unique_stem(raw_stem, used_stems);
                archives.push(DiscoveredArchive {
                    path: p,
                    rel_stem,
                    kind,
                });
            }
        }
    }
    Ok(())
}

struct SingleDecompileStats {
    classes_parsed: usize,
    compilation_units: usize,
    stubs: usize,
    case_collisions: usize,
}

#[allow(clippy::too_many_arguments)]
fn cmd_decompile_batch(
    paths: &[PathBuf],
    output: Option<&Path>,
    recurse_nested: bool,
    structured: bool,
    merge: bool,
    target_release: Option<u16>,
    module_filter: Option<String>,
    jobs: Option<usize>,
    fail_fast: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Fast path: single non-directory input keeps exact existing behavior.
    if paths.len() == 1 && !paths[0].is_dir() {
        let _ = cmd_decompile_single(
            &paths[0],
            output,
            recurse_nested,
            structured,
            target_release,
            module_filter,
            jobs,
            fail_fast,
            false,
        )?;
        return Ok(());
    }

    // Discover all archives and loose `.class` files across all input paths/directories.
    let mut archives: Vec<DiscoveredArchive> = Vec::new();
    let mut loose_classes: Vec<PathBuf> = Vec::new();
    let mut skipped_files: Vec<(PathBuf, String)> = Vec::new();
    let mut used_stems: HashSet<String> = HashSet::new();

    for p in paths {
        if p.is_dir() {
            discover_recursive_dir(
                p,
                p,
                &mut used_stems,
                &mut archives,
                &mut loose_classes,
                &mut skipped_files,
            )?;
        } else {
            let kind = detect_path(p)?;
            if kind == InputKind::Class {
                loose_classes.push(p.clone());
            } else if is_decompile_archive_kind(kind) || kind == InputKind::Zip {
                if !file_has_valid_archive_magic(p, kind) {
                    if fail_fast {
                        return Err(format!("invalid/corrupt archive: {}", p.display()).into());
                    }
                    skipped_files.push((
                        p.clone(),
                        format!("invalid/corrupt {} header", kind.as_str()),
                    ));
                    continue;
                }
                let raw_stem = p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(sanitize_safe_rel_path)
                    .unwrap_or_else(|| "archive".to_string());
                let rel_stem = make_unique_stem(raw_stem, &mut used_stems);
                archives.push(DiscoveredArchive {
                    path: p.clone(),
                    rel_stem,
                    kind,
                });
            } else {
                skipped_files.push((p.clone(), format!("unsupported format ({})", kind.as_str())));
            }
        }
    }

    // Backwards-compatible directory-of-loose-.class files (e.g. `target/classes/`):
    if archives.is_empty() && paths.len() == 1 && paths[0].is_dir() && !loose_classes.is_empty() {
        let _ = cmd_decompile_single(
            &paths[0],
            output,
            recurse_nested,
            structured,
            target_release,
            module_filter,
            jobs,
            fail_fast,
            false,
        )?;
        return Ok(());
    }

    if archives.is_empty() && loose_classes.is_empty() {
        return Err("no supported Java/Android archives or .class files found in input paths".into());
    }

    // Merged mode (`--merge`): combine classes from all archives + loose `.class` files into ONE tree
    // sharing ONE cross-JAR `ClassIndex`!
    if merge {
        return cmd_decompile_merged(
            paths,
            &archives,
            &loose_classes,
            &skipped_files,
            output,
            recurse_nested,
            structured,
            target_release,
            module_filter,
            jobs,
            fail_fast,
        );
    }

    // Per-archive streaming batch mode (default for multi-JAR folders & multiple archives):
    let out_root = output.ok_or_else(|| {
        format!(
            "batch decompiling {} archive(s) requires -o <output-dir>",
            archives.len()
        )
    })?;
    fs::create_dir_all(out_root)?;

    let batch_start = Instant::now();
    let total_archives = archives.len();
    let mut succeeded = 0usize;
    let mut skipped = 0usize;
    let mut failed = 0usize;
    let mut total_classes = 0usize;
    let mut total_units = 0usize;
    let mut total_stubs = 0usize;
    let mut manifest_entries: Vec<BatchArchiveEntry> = Vec::new();

    for (sp, reason) in &skipped_files {
        eprintln!("warning: skipped {}: {reason}", sp.display());
        skipped += 1;
        manifest_entries.push(BatchArchiveEntry {
            input: sp.display().to_string(),
            output_dir: String::new(),
            kind: InputKind::Unknown,
            status: "skipped".to_string(),
            classes_parsed: 0,
            compilation_units: 0,
            stubs: 0,
            case_collisions: 0,
            error: Some(reason.clone()),
        });
    }

    for (idx, arch) in archives.iter().enumerate() {
        let arch_out = out_root.join(&arch.rel_stem);
        let t0 = Instant::now();
        match cmd_decompile_single(
            &arch.path,
            Some(&arch_out),
            recurse_nested,
            structured,
            target_release,
            module_filter.clone(),
            jobs,
            fail_fast,
            true,
        ) {
            Ok(stats) => {
                succeeded += 1;
                total_classes += stats.classes_parsed;
                total_units += stats.compilation_units;
                total_stubs += stats.stubs;
                eprintln!(
                    "[{}/{}] {} -> {} ({} unit(s) from {} class(es), stubs={}, {:.2}s)",
                    idx + 1,
                    total_archives,
                    arch.path.file_name().and_then(|s| s.to_str()).unwrap_or(&arch.rel_stem),
                    arch.rel_stem,
                    stats.compilation_units,
                    stats.classes_parsed,
                    stats.stubs,
                    t0.elapsed().as_secs_f64()
                );
                manifest_entries.push(BatchArchiveEntry {
                    input: arch.path.display().to_string(),
                    output_dir: arch.rel_stem.clone(),
                    kind: arch.kind,
                    status: "ok".to_string(),
                    classes_parsed: stats.classes_parsed,
                    compilation_units: stats.compilation_units,
                    stubs: stats.stubs,
                    case_collisions: stats.case_collisions,
                    error: None,
                });
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.starts_with("no .class files found") {
                    skipped += 1;
                    eprintln!(
                        "[{}/{}] skipped {} (no .class files)",
                        idx + 1,
                        total_archives,
                        arch.path.display()
                    );
                    manifest_entries.push(BatchArchiveEntry {
                        input: arch.path.display().to_string(),
                        output_dir: String::new(),
                        kind: arch.kind,
                        status: "empty".to_string(),
                        classes_parsed: 0,
                        compilation_units: 0,
                        stubs: 0,
                        case_collisions: 0,
                        error: Some(msg),
                    });
                } else if fail_fast {
                    return Err(e);
                } else {
                    failed += 1;
                    eprintln!(
                        "[{}/{}] warning: failed {}: {msg}",
                        idx + 1,
                        total_archives,
                        arch.path.display()
                    );
                    manifest_entries.push(BatchArchiveEntry {
                        input: arch.path.display().to_string(),
                        output_dir: String::new(),
                        kind: arch.kind,
                        status: "error".to_string(),
                        classes_parsed: 0,
                        compilation_units: 0,
                        stubs: 0,
                        case_collisions: 0,
                        error: Some(msg),
                    });
                }
            }
        }
    }

    // Also decompile any loose `.class` files discovered alongside the archives!
    if !loose_classes.is_empty() {
        let loose_out = out_root.join("_classes");
        let stats = decompile_loose_class_files(&loose_classes, &loose_out, structured, jobs, fail_fast)?;
        total_classes += stats.classes_parsed;
        total_units += stats.compilation_units;
        total_stubs += stats.stubs;
        eprintln!(
            "[loose] {} .class file(s) -> _classes ({} unit(s), stubs={})",
            loose_classes.len(),
            stats.compilation_units,
            stats.stubs
        );
        manifest_entries.push(BatchArchiveEntry {
            input: format!("{} loose .class file(s)", loose_classes.len()),
            output_dir: "_classes".to_string(),
            kind: InputKind::Class,
            status: "ok".to_string(),
            classes_parsed: stats.classes_parsed,
            compilation_units: stats.compilation_units,
            stubs: stats.stubs,
            case_collisions: stats.case_collisions,
            error: None,
        });
    }

    if structured {
        let batch_manifest = BatchManifest {
            inputs: paths.iter().map(|p| p.display().to_string()).collect(),
            archives_total: total_archives,
            archives_succeeded: succeeded,
            archives_skipped: skipped,
            archives_failed: failed,
            total_classes_parsed: total_classes,
            total_compilation_units: total_units,
            total_stubs,
            entries: manifest_entries,
        };
        fs::write(
            out_root.join("manifest.json"),
            serde_json::to_string_pretty(&batch_manifest)?,
        )?;
    }

    eprintln!(
        "batch complete: {succeeded}/{total_archives} archive(s) decompiled (skipped={skipped}, failed={failed}), {total_units} compilation unit(s) from {total_classes} class(es), stubs={total_stubs} in {:.2}s",
        batch_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn decompile_loose_class_files(
    class_files: &[PathBuf],
    out_dir: &Path,
    structured: bool,
    jobs: Option<usize>,
    fail_fast: bool,
) -> Result<SingleDecompileStats, Box<dyn std::error::Error>> {
    let mut raw_classes = Vec::with_capacity(class_files.len());
    for p in class_files {
        raw_classes.push((p.display().to_string(), fs::read(p)?));
    }
    let mut parsed = Vec::with_capacity(raw_classes.len());
    let mut parse_errors = Vec::new();
    for (vpath, data) in &raw_classes {
        match ClassFile::parse(data) {
            Ok(cf) => parsed.push(cf),
            Err(e) => parse_errors.push(format!("{vpath}: {e}")),
        }
    }
    let worker_count = jobs.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let decomp_opts = DecompileOptions {
        emit_debug_comments: false,
        fail_fast,
    };
    let bundles = decompile_bundle_parallel(&parsed, &decomp_opts, worker_count)?;
    let sources_root = if structured {
        out_dir.join("sources")
    } else {
        out_dir.to_path_buf()
    };
    fs::create_dir_all(&sources_root)?;
    let mut case_mapper = CaseFoldMapper::new();
    let mut all_stubs = Vec::new();
    for (internal_name, res) in &bundles {
        all_stubs.extend(res.stub_methods.iter().cloned());
        let rel = sanitized_java_rel_path(internal_name);
        let mapped_rel = case_mapper.resolve(&rel);
        let target = sources_root.join(mapped_rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, &res.source)?;
    }
    if structured {
        let manifest = DecompileManifest {
            input: format!("{} loose .class file(s)", class_files.len()),
            kind: InputKind::Directory,
            classes_parsed: parsed.len(),
            compilation_units: bundles.len(),
            resources_exported: 0,
            nested_archives: Vec::new(),
            case_collisions_isolated: case_mapper.collision_count,
            stub_methods: all_stubs.clone(),
            parse_errors,
        };
        fs::write(
            out_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
    }
    Ok(SingleDecompileStats {
        classes_parsed: parsed.len(),
        compilation_units: bundles.len(),
        stubs: all_stubs.len(),
        case_collisions: case_mapper.collision_count,
    })
}

#[allow(clippy::too_many_arguments)]
fn cmd_decompile_merged(
    paths: &[PathBuf],
    archives: &[DiscoveredArchive],
    loose_classes: &[PathBuf],
    skipped_files: &[(PathBuf, String)],
    output: Option<&Path>,
    recurse_nested: bool,
    structured: bool,
    target_release: Option<u16>,
    module_filter: Option<String>,
    jobs: Option<usize>,
    fail_fast: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = output.ok_or("merged batch decompilation requires -o <output-dir>")?;
    let t0 = Instant::now();
    let mut raw_classes: Vec<(String, Vec<u8>)> = Vec::new();
    let mut raw_resources: Vec<(String, Vec<u8>)> = Vec::new();
    let mut nested_archives: Vec<String> = Vec::new();
    let mut parse_errors: Vec<String> = Vec::new();

    for (sp, reason) in skipped_files {
        eprintln!("warning: skipped {}: {reason}", sp.display());
        parse_errors.push(format!("{}: {reason}", sp.display()));
    }

    for arch in archives {
        nested_archives.push(arch.path.display().to_string());
        let opts = WalkOptions {
            recurse_nested_archives: recurse_nested,
            target_release,
            module_filter: module_filter.clone(),
            include_resources: structured,
            ..WalkOptions::default()
        };
        if arch.kind.is_android_dex_container() {
            match convert_android_path(&arch.path, &LowerOptions { strict: fail_fast }) {
                Ok(converted) => {
                    for d in converted.diagnostics {
                        parse_errors.push(format!("{}:{}: {}", arch.rel_stem, d.location, d.message));
                    }
                    for (entry, data) in converted.classes {
                        raw_classes.push((format!("{}!/{entry}", arch.rel_stem), data));
                    }
                }
                Err(e) => {
                    if fail_fast {
                        return Err(e.into());
                    }
                    parse_errors.push(format!("{}: {e}", arch.path.display()));
                }
            }
        } else {
            let res = walk_path(&arch.path, &opts, |entry| {
                let vpath = format!("{}!/{}", arch.rel_stem, entry.virtual_path);
                match entry.kind {
                    EntryKind::Class => raw_classes.push((vpath, entry.data)),
                    EntryKind::Resource if structured => raw_resources.push((vpath, entry.data)),
                    EntryKind::NestedArchive if structured => nested_archives.push(vpath),
                    _ => {}
                }
                Ok(())
            });
            if let Err(e) = res {
                if fail_fast {
                    return Err(e.into());
                }
                eprintln!("warning: failed reading {}: {e}", arch.path.display());
                parse_errors.push(format!("{}: {e}", arch.path.display()));
            }
        }
    }

    for lc in loose_classes {
        raw_classes.push((lc.display().to_string(), fs::read(lc)?));
    }

    if raw_classes.is_empty() {
        return Err("no .class files found across inputs".into());
    }

    // Deduplicate by exact JVM internal class name (first occurrence wins) so duplicate jars don't
    // collide or waste CPU while keeping a clean shared cross-JAR `ClassIndex`!
    let mut parsed: Vec<ClassFile<'_>> = Vec::with_capacity(raw_classes.len());
    let mut seen_names: HashMap<String, usize> = HashMap::new();
    let mut dup_skipped = 0usize;
    for (vpath, data) in &raw_classes {
        match ClassFile::parse(data) {
            Ok(cf) => {
                if let Ok(name) = cf.this_class_name() {
                    let key = name.into_owned();
                    if seen_names.contains_key(&key) {
                        dup_skipped += 1;
                        continue;
                    }
                    seen_names.insert(key, parsed.len());
                }
                parsed.push(cf);
            }
            Err(e) => parse_errors.push(format!("{vpath}: {e}")),
        }
    }

    let worker_count = jobs.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    let decomp_opts = DecompileOptions {
        emit_debug_comments: false,
        fail_fast,
    };
    let bundles = decompile_bundle_parallel(&parsed, &decomp_opts, worker_count)?;

    let sources_root = if structured {
        out_dir.join("sources")
    } else {
        out_dir.to_path_buf()
    };
    fs::create_dir_all(&sources_root)?;
    let mut case_mapper = CaseFoldMapper::new();
    let mut all_stubs = Vec::new();
    for (internal_name, res) in &bundles {
        all_stubs.extend(res.stub_methods.iter().cloned());
        let rel = sanitized_java_rel_path(internal_name);
        let mapped_rel = case_mapper.resolve(&rel);
        let target = sources_root.join(mapped_rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&target, &res.source)?;
    }

    let mut resources_written = 0usize;
    if structured {
        let res_root = out_dir.join("resources");
        let mut res_mapper = CaseFoldMapper::new();
        for (vpath, data) in &raw_resources {
            if let Some(safe) = sanitize_safe_rel_path(vpath) {
                let mapped = res_mapper.resolve(&safe);
                let target = res_root.join(mapped);
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&target, data)?;
                resources_written += 1;
            }
        }
        let manifest = DecompileManifest {
            input: paths
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            kind: InputKind::Directory,
            classes_parsed: parsed.len(),
            compilation_units: bundles.len(),
            resources_exported: resources_written,
            nested_archives,
            case_collisions_isolated: case_mapper.collision_count,
            stub_methods: all_stubs.clone(),
            parse_errors: parse_errors.clone(),
        };
        fs::write(
            out_dir.join("manifest.json"),
            serde_json::to_string_pretty(&manifest)?,
        )?;
    }

    eprintln!(
        "merged {} archive(s): decompiled {} compilation unit(s) from {} unique class(es) (duplicates_skipped={}, jobs={}, stubs={}, case_collisions={}, {:.2}s)",
        archives.len(),
        bundles.len(),
        parsed.len(),
        dup_skipped,
        worker_count,
        all_stubs.len(),
        case_mapper.collision_count,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_decompile_single(
    path: &Path,
    output: Option<&Path>,
    recurse_nested: bool,
    structured: bool,
    target_release: Option<u16>,
    module_filter: Option<String>,
    jobs: Option<usize>,
    fail_fast: bool,
    quiet: bool,
) -> Result<SingleDecompileStats, Box<dyn std::error::Error>> {
    let opts = WalkOptions {
        recurse_nested_archives: recurse_nested,
        target_release,
        module_filter,
        include_resources: structured,
        ..WalkOptions::default()
    };
    let decomp_opts = DecompileOptions {
        emit_debug_comments: false,
        fail_fast,
    };

    let mut raw_classes: Vec<(String, Vec<u8>)> = Vec::new();
    let mut raw_resources: Vec<(String, Vec<u8>)> = Vec::new();
    let mut nested_archives: Vec<String> = Vec::new();
    let mut pre_parse_errors: Vec<String> = Vec::new();

    let detected = detect_path(path)?;
    let kind = if detected.is_android_dex_container() {
        let converted = convert_android_path(path, &LowerOptions { strict: fail_fast })?;
        for diag in converted.diagnostics {
            pre_parse_errors.push(format!("{}: {}", diag.location, diag.message));
        }
        raw_classes = converted.classes;
        if structured && detected != InputKind::Dex {
            let _ = walk_path(path, &opts, |entry| {
                if entry.kind == EntryKind::Resource {
                    raw_resources.push((entry.virtual_path, entry.data));
                } else if entry.kind == EntryKind::NestedArchive {
                    nested_archives.push(entry.virtual_path);
                }
                Ok(())
            });
        }
        detected
    } else {
        walk_path(path, &opts, |entry| {
            match entry.kind {
                EntryKind::Class => raw_classes.push((entry.virtual_path, entry.data)),
                EntryKind::Resource if structured => {
                    raw_resources.push((entry.virtual_path, entry.data));
                }
                EntryKind::NestedArchive if structured => {
                    nested_archives.push(entry.virtual_path);
                }
                _ => {}
            }
            Ok(())
        })?
    };

    if raw_classes.is_empty() {
        return Err(format!("no .class files found in {}", path.display()).into());
    }

    // Fast path for single `.class` file (non-structured)
    if kind == InputKind::Class && raw_classes.len() == 1 && !structured {
        let cf = ClassFile::parse(&raw_classes[0].1)?;
        let res = decompile_class_with_options(&cf, &decomp_opts)?;
        if let Some(out_path) = output {
            let target = if out_path.is_dir()
                || out_path.extension().and_then(|s| s.to_str()) != Some("java")
            {
                let internal = cf.this_class_name()?;
                let rel = sanitized_java_rel_path(&internal);
                out_path.join(rel)
            } else {
                out_path.to_path_buf()
            };
            if let Some(parent) = target.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&target, res.source)?;
        } else {
            out!("{}", res.source);
        }
        for d in &res.diagnostics {
            eprintln!("warning: stubbed {}.{}: {}", d.class_name, d.method_name, d.message);
        }
        return Ok(SingleDecompileStats {
            classes_parsed: 1,
            compilation_units: 1,
            stubs: res.stub_methods.len(),
            case_collisions: 0,
        });
    }

    // Multi-class / archive / JImage / Android DEX / directory path
    let mut parsed: Vec<ClassFile<'_>> = Vec::with_capacity(raw_classes.len());
    let mut parse_errors = pre_parse_errors;
    for (vpath, data) in &raw_classes {
        match ClassFile::parse(data) {
            Ok(cf) => parsed.push(cf),
            Err(e) => parse_errors.push(format!("{vpath}: {e}")),
        }
    }

    let worker_count = jobs.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });

    let bundles = decompile_bundle_parallel(&parsed, &decomp_opts, worker_count)?;

    let mut all_stubs = Vec::new();
    for (_, res) in &bundles {
        all_stubs.extend(res.stub_methods.iter().cloned());
    }

    let mut case_collisions = 0usize;
    if let Some(out_dir) = output {
        let sources_root = if structured {
            out_dir.join("sources")
        } else {
            out_dir.to_path_buf()
        };
        fs::create_dir_all(&sources_root)?;

        let mut case_mapper = CaseFoldMapper::new();
        for (internal_name, res) in &bundles {
            let rel = sanitized_java_rel_path(internal_name);
            let mapped_rel = case_mapper.resolve(&rel);
            let target = sources_root.join(mapped_rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&target, &res.source)?;
        }
        case_collisions = case_mapper.collision_count;

        let mut resources_written = 0usize;
        if structured {
            let res_root = out_dir.join("resources");
            let mut res_mapper = CaseFoldMapper::new();
            for (vpath, data) in &raw_resources {
                if let Some(safe) = sanitize_safe_rel_path(vpath) {
                    let mapped = res_mapper.resolve(&safe);
                    let target = res_root.join(mapped);
                    if let Some(parent) = target.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    fs::write(&target, data)?;
                    resources_written += 1;
                }
            }

            let manifest = DecompileManifest {
                input: path.display().to_string(),
                kind,
                classes_parsed: parsed.len(),
                compilation_units: bundles.len(),
                resources_exported: resources_written,
                nested_archives,
                case_collisions_isolated: case_collisions,
                stub_methods: all_stubs.clone(),
                parse_errors: parse_errors.clone(),
            };
            fs::write(
                out_dir.join("manifest.json"),
                serde_json::to_string_pretty(&manifest)?,
            )?;
        }

        if !quiet {
            eprintln!(
                "decompiled {} compilation unit(s) from {} class(es) into {} (jobs={}, stubs={}, case_collisions={})",
                bundles.len(),
                parsed.len(),
                out_dir.display(),
                worker_count,
                all_stubs.len(),
                case_collisions
            );
        }
    } else {
        for (idx, (internal_name, res)) in bundles.iter().enumerate() {
            if bundles.len() > 1 {
                if idx > 0 {
                    outln!();
                }
                outln!("// === {internal_name}.java ===");
            }
            out!("{}", res.source);
        }
    }

    for err in &parse_errors {
        eprintln!("warning: skipped {err}");
    }
    Ok(SingleDecompileStats {
        classes_parsed: parsed.len(),
        compilation_units: bundles.len(),
        stubs: all_stubs.len(),
        case_collisions,
    })
}
