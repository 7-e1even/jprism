//! Built-in self-updater (`jprism update` / `jprism self-update`) with SHA-256 verification,
//! pure-Rust `.tar.gz`/`.zip` extraction, atomic in-place replacement, and JSON output for
//! plugin managers such as `reina`.

use std::cmp::Ordering;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use flate2::read::GzDecoder;
use serde::Serialize;
use sha2::{Digest, Sha256};
use zip::ZipArchive;

pub const DEFAULT_REPO: &str = "7-e1even/jprism";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

const MAX_BINARY_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiveFormat {
    TarGz,
    Zip,
}

#[derive(Debug, Clone)]
pub struct TargetSpec {
    pub triple: &'static str,
    pub format: ArchiveFormat,
    pub bin_name: &'static str,
}

impl TargetSpec {
    pub fn archive_name(&self) -> String {
        match self.format {
            ArchiveFormat::TarGz => format!("jprism-{}.tar.gz", self.triple),
            ArchiveFormat::Zip => format!("jprism-{}.zip", self.triple),
        }
    }
}

pub fn host_target_spec() -> Result<TargetSpec, String> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Ok(TargetSpec {
            triple: "aarch64-apple-darwin",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        })
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        Ok(TargetSpec {
            triple: "x86_64-apple-darwin",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        })
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Ok(TargetSpec {
            triple: "x86_64-unknown-linux-musl",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        })
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        Ok(TargetSpec {
            triple: "aarch64-unknown-linux-musl",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        })
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        Ok(TargetSpec {
            triple: "x86_64-pc-windows-msvc",
            format: ArchiveFormat::Zip,
            bin_name: "jprism.exe",
        })
    }
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64"),
    )))]
    {
        Err(format!(
            "unsupported host platform ({}/{}) for prebuilt self-update",
            std::env::consts::OS,
            std::env::consts::ARCH
        ))
    }
}

pub fn target_spec_from_triple(triple: &str) -> Result<TargetSpec, String> {
    match triple {
        "aarch64-apple-darwin" => Ok(TargetSpec {
            triple: "aarch64-apple-darwin",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        }),
        "x86_64-apple-darwin" => Ok(TargetSpec {
            triple: "x86_64-apple-darwin",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        }),
        "x86_64-unknown-linux-musl" => Ok(TargetSpec {
            triple: "x86_64-unknown-linux-musl",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        }),
        "aarch64-unknown-linux-musl" => Ok(TargetSpec {
            triple: "aarch64-unknown-linux-musl",
            format: ArchiveFormat::TarGz,
            bin_name: "jprism",
        }),
        "x86_64-pc-windows-msvc" => Ok(TargetSpec {
            triple: "x86_64-pc-windows-msvc",
            format: ArchiveFormat::Zip,
            bin_name: "jprism.exe",
        }),
        other => Err(format!(
            "unsupported target triple '{other}'; supported targets: \
             aarch64-apple-darwin, x86_64-apple-darwin, \
             x86_64-unknown-linux-musl, aarch64-unknown-linux-musl, x86_64-pc-windows-msvc"
        )),
    }
}

#[derive(Debug, Clone)]
pub struct UpdateOptions {
    pub check_only: bool,
    pub version: Option<String>,
    pub force: bool,
    pub repo: Option<String>,
    pub base_url: Option<String>,
    pub target: Option<String>,
    pub install_path: Option<PathBuf>,
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct UpdateReport {
    pub status: String,
    pub current_version: String,
    pub target_version: String,
    pub update_available: bool,
    pub updated: bool,
    pub target: String,
    pub asset: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub binary_path: String,
}

/// On Windows, remove any stale `.old` binary left over from a previous in-place self-update.
pub fn cleanup_stale_old_binary() {
    #[cfg(windows)]
    {
        if let Ok(exe) = std::env::current_exe() {
            let old = old_backup_path(&exe);
            let _ = fs::remove_file(old);
        }
    }
}

#[cfg(any(windows, test))]
fn old_backup_path(exe: &Path) -> PathBuf {
    let mut os = exe.as_os_str().to_os_string();
    os.push(".old");
    PathBuf::from(os)
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn cmd_update(opts: UpdateOptions) -> Result<(), Box<dyn std::error::Error>> {
    let host_spec = host_target_spec().ok();
    let spec = match opts.target.as_deref() {
        Some(t) => target_spec_from_triple(t)?,
        None => host_target_spec()?,
    };
    let is_native_target = host_spec
        .as_ref()
        .map_or(false, |h| h.triple == spec.triple);

    let repo = opts
        .repo
        .or_else(|| std::env::var("JPRISM_UPDATE_REPO").ok().filter(|s| !s.trim().is_empty()))
        .unwrap_or_else(|| DEFAULT_REPO.to_string());
    let base_url_override = opts.base_url.or_else(|| {
        std::env::var("JPRISM_RELEASE_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
    });

    let exe_path = resolve_install_path(opts.install_path.as_deref())?;
    let archive_name = spec.archive_name();
    let current_ver = normalize_version(CURRENT_VERSION);

    // 1. Resolve target version/tag and download base URL.
    let (target_tag, download_base, explicit_version) = match opts.version.as_deref() {
        Some(v) => {
            let tag = normalize_tag(v);
            let base = match base_url_override {
                Some(ref raw) => expand_base_url(raw, &tag),
                None => format!("https://github.com/{repo}/releases/download/{tag}"),
            };
            (Some(tag), base, true)
        }
        None => match base_url_override {
            Some(ref raw) => {
                let resolved_tag = try_fetch_custom_latest_tag(raw);
                let base = match resolved_tag.as_deref() {
                    Some(tag) => expand_base_url(raw, tag),
                    None => raw.trim_end_matches('/').to_string(),
                };
                (resolved_tag, base, false)
            }
            None => {
                let tag = resolve_github_latest_tag(&repo)?;
                let base = format!("https://github.com/{repo}/releases/download/{tag}");
                (Some(tag), base, false)
            }
        },
    };

    let target_ver = target_tag
        .as_deref()
        .map(normalize_version)
        .unwrap_or_else(|| "unknown".to_string());

    let update_available = if target_ver == "unknown" {
        true
    } else if explicit_version {
        target_ver != current_ver
    } else {
        is_newer_version(&target_ver, &current_ver)
    };

    // 2. Handle `--check` or already up-to-date.
    if opts.check_only || (!update_available && !opts.force) {
        let status = if update_available {
            "update_available"
        } else {
            "up_to_date"
        };
        let report = UpdateReport {
            status: status.to_string(),
            current_version: current_ver.clone(),
            target_version: target_ver.clone(),
            update_available,
            updated: false,
            target: spec.triple.to_string(),
            asset: archive_name,
            sha256: None,
            binary_path: exe_path.display().to_string(),
        };
        print_report(&report, opts.json)?;
        return Ok(());
    }

    // 3. Stage files inside the destination directory so final replacement is same-filesystem atomic.
    let install_dir = exe_path.parent().ok_or_else(|| {
        format!(
            "cannot determine parent directory of target binary '{}'",
            exe_path.display()
        )
    })?;
    fs::create_dir_all(install_dir)?;

    let stage_dir = install_dir.join(format!(
        ".jprism-update-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&stage_dir).map_err(|e| {
        format!(
            "cannot create staging directory in '{}' (check write permissions): {e}",
            install_dir.display()
        )
    })?;
    let _guard = TempDirGuard(stage_dir.clone());

    let checksums_url = format!("{}/checksums.txt", download_base.trim_end_matches('/'));
    let archive_url = format!("{}/{archive_name}", download_base.trim_end_matches('/'));

    let checksums_path = stage_dir.join("checksums.txt");
    let archive_path = stage_dir.join(&archive_name);

    if !opts.json {
        eprintln!(
            "Downloading jprism {} ({})...",
            target_tag.as_deref().unwrap_or("latest"),
            spec.triple
        );
    }
    fetch_to_file(&checksums_url, &checksums_path)?;
    let checksums_text = fs::read_to_string(&checksums_path)?;
    let expected_sha = parse_checksum_for_asset(&checksums_text, &archive_name).ok_or_else(|| {
        format!("could not find SHA-256 entry for '{archive_name}' in {checksums_url}")
    })?;

    fetch_to_file(&archive_url, &archive_path)?;
    let actual_sha = sha256_file_hex(&archive_path)?;
    if actual_sha != expected_sha {
        return Err(format!(
            "SHA-256 checksum mismatch for {archive_name}: expected {expected_sha}, got {actual_sha}"
        )
        .into());
    }

    // 4. Extract binary in pure Rust.
    let staged_bin = stage_dir.join(spec.bin_name);
    match spec.format {
        ArchiveFormat::TarGz => extract_binary_from_targz(&archive_path, spec.bin_name, &staged_bin)?,
        ArchiveFormat::Zip => extract_binary_from_zip(&archive_path, spec.bin_name, &staged_bin)?,
    }
    let meta = fs::metadata(&staged_bin)?;
    if meta.len() == 0 {
        return Err("extracted binary is empty".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = meta.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&staged_bin, perms)?;
    }

    // 5. Sanity-check native executable before replacing the live binary.
    let mut verified_version = target_ver;
    if is_native_target {
        let out = Command::new(&staged_bin).arg("--version").output().map_err(|e| {
            format!(
                "downloaded binary failed pre-swap sanity check (`--version`): {e}"
            )
        })?;
        if !out.status.success() {
            return Err(format!(
                "downloaded binary exited with {} during `--version` sanity check: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )
            .into());
        }
        let ver_line = String::from_utf8_lossy(&out.stdout);
        if let Some(parsed) = parse_version_from_cli_output(&ver_line) {
            if verified_version == "unknown" {
                verified_version = parsed;
            }
        }
    }

    // 6. Atomically replace target binary in place.
    replace_binary_in_place(&staged_bin, &exe_path)?;

    let report = UpdateReport {
        status: "updated".to_string(),
        current_version: current_ver,
        target_version: verified_version,
        update_available: true,
        updated: true,
        target: spec.triple.to_string(),
        asset: archive_name,
        sha256: Some(actual_sha),
        binary_path: exe_path.display().to_string(),
    };
    print_report(&report, opts.json)?;
    Ok(())
}

fn print_report(report: &UpdateReport, as_json: bool) -> Result<(), Box<dyn std::error::Error>> {
    if as_json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }
    match report.status.as_str() {
        "up_to_date" => {
            println!(
                "jprism {} is already up to date (latest: {}, path: {})",
                report.current_version, report.target_version, report.binary_path
            );
        }
        "update_available" => {
            println!(
                "Update available: {} -> {} ({})",
                report.current_version, report.target_version, report.asset
            );
        }
        "updated" => {
            println!(
                "Updated jprism {} -> {} at {}",
                report.current_version, report.target_version, report.binary_path
            );
        }
        _ => {
            println!("jprism {} ({})", report.target_version, report.status);
        }
    }
    Ok(())
}

fn resolve_install_path(explicit: Option<&Path>) -> Result<PathBuf, Box<dyn std::error::Error>> {
    if let Some(p) = explicit {
        if p.is_absolute() {
            return Ok(p.to_path_buf());
        }
        return Ok(std::env::current_dir()?.join(p));
    }
    let exe = std::env::current_exe()?;
    Ok(fs::canonicalize(&exe).unwrap_or(exe))
}

fn replace_binary_in_place(staged_bin: &Path, target_exe: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        fs::rename(staged_bin, target_exe).map_err(|e| {
            format!(
                "failed to replace '{}' atomically: {e}",
                target_exe.display()
            )
        })
    }
    #[cfg(windows)]
    {
        let backup = old_backup_path(target_exe);
        let _ = fs::remove_file(&backup);
        let had_existing = target_exe.exists();
        if had_existing {
            fs::rename(target_exe, &backup).map_err(|e| {
                format!(
                    "failed to move running binary '{}' to backup '{}': {e}",
                    target_exe.display(),
                    backup.display()
                )
            })?;
        }
        if let Err(e) = fs::rename(staged_bin, target_exe) {
            if had_existing {
                let _ = fs::rename(&backup, target_exe);
            }
            return Err(format!(
                "failed to install new binary to '{}': {e}",
                target_exe.display()
            ));
        }
        // Best-effort immediate removal (succeeds when replacing a non-running target;
        // otherwise cleaned up automatically on next startup).
        let _ = fs::remove_file(&backup);
        Ok(())
    }
}

fn expand_base_url(raw: &str, tag: &str) -> String {
    let trimmed = raw.trim_end_matches('/');
    if trimmed.contains("{tag}") {
        trimmed.replace("{tag}", tag)
    } else {
        trimmed.to_string()
    }
}

fn try_fetch_custom_latest_tag(base_url: &str) -> Option<String> {
    let base = base_url.trim_end_matches('/');
    if base.contains("{tag}") {
        return None;
    }
    if let Ok(bytes) = fetch_to_bytes(&format!("{base}/latest.json")) {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            if let Some(tag) = v
                .get("tag_name")
                .or_else(|| v.get("version"))
                .and_then(|x| x.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(normalize_tag(tag));
            }
        }
    }
    if let Ok(bytes) = fetch_to_bytes(&format!("{base}/VERSION")) {
        if let Ok(s) = std::str::from_utf8(&bytes) {
            let line = s.lines().next().unwrap_or("").trim();
            if !line.is_empty() && line.len() <= 64 {
                return Some(normalize_tag(line));
            }
        }
    }
    None
}

fn resolve_github_latest_tag(repo: &str) -> Result<String, String> {
    let latest_url = format!("https://github.com/{repo}/releases/latest");
    if let Ok(effective) = resolve_redirect_url(&latest_url) {
        if let Some(tag) = parse_tag_from_release_url(&effective) {
            return Ok(tag);
        }
    }

    // Fallback to GitHub Releases REST API (honors GITHUB_TOKEN / GH_TOKEN when present).
    let api_url = format!("https://api.github.com/repos/{repo}/releases/latest");
    let body = fetch_to_bytes(&api_url).map_err(|e| {
        format!("failed to determine latest release for '{repo}' via redirect and GitHub API: {e}")
    })?;
    let val: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|e| format!("invalid JSON from GitHub Releases API: {e}"))?;
    let tag = val
        .get("tag_name")
        .and_then(|x| x.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("GitHub Releases API response missing 'tag_name' for '{repo}'"))?;
    Ok(tag.to_string())
}

fn parse_tag_from_release_url(url: &str) -> Option<String> {
    let trimmed = url.trim().trim_end_matches('/');
    let (_, after) = trimmed.rsplit_once("/releases/tag/")?;
    let tag = after.split(&['?', '#'][..]).next()?.trim();
    if tag.is_empty() || tag.contains('/') {
        None
    } else {
        Some(tag.to_string())
    }
}

fn resolve_redirect_url(url: &str) -> Result<String, String> {
    let null_dev = if cfg!(windows) { "NUL" } else { "/dev/null" };
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    if let Ok(out) = Command::new(curl_bin)
        .args([
            "-fsSLI",
            "--connect-timeout",
            "15",
            "--retry",
            "2",
            "-o",
            null_dev,
            "-w",
            "%{url_effective}",
            url,
        ])
        .output()
    {
        if out.status.success() {
            let eff = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !eff.is_empty() {
                return Ok(eff);
            }
        }
    }

    #[cfg(windows)]
    {
        let ps_cmd = format!(
            "$ProgressPreference='SilentlyContinue'; \
             $r = Invoke-WebRequest -UseBasicParsing -MaximumRedirection 10 -Method Head -Uri '{}'; \
             Write-Output $r.BaseResponse.ResponseUri.AbsoluteUri",
            url.replace('\'', "''")
        );
        if let Ok(out) = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &ps_cmd])
            .output()
        {
            if out.status.success() {
                let eff = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !eff.is_empty() {
                    return Ok(eff);
                }
            }
        }
    }

    Err(format!("unable to resolve redirect URL for {url}"))
}

fn file_url_to_path(url: &str) -> Option<PathBuf> {
    let rest = url.strip_prefix("file://")?;
    #[cfg(windows)]
    {
        let stripped = rest.strip_prefix('/').unwrap_or(rest);
        Some(PathBuf::from(stripped))
    }
    #[cfg(not(windows))]
    {
        Some(PathBuf::from(rest))
    }
}

fn fetch_to_bytes(url: &str) -> Result<Vec<u8>, String> {
    if let Some(p) = file_url_to_path(url) {
        return fs::read(&p).map_err(|e| format!("failed to read '{}': {e}", p.display()));
    }
    let tmp = std::env::temp_dir().join(format!(
        "jprism_fetch_{}_{}.tmp",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let res = fetch_to_file(url, &tmp).and_then(|()| {
        fs::read(&tmp).map_err(|e| format!("failed to read downloaded buffer: {e}"))
    });
    let _ = fs::remove_file(&tmp);
    res
}

fn fetch_to_file(url: &str, dest: &Path) -> Result<(), String> {
    if let Some(p) = file_url_to_path(url) {
        fs::copy(&p, dest)
            .map_err(|e| format!("failed to copy '{}' to '{}': {e}", p.display(), dest.display()))?;
        return Ok(());
    }

    let is_github_api = url.starts_with("https://api.github.com/");
    let token = if is_github_api {
        std::env::var("GITHUB_TOKEN")
            .ok()
            .or_else(|| std::env::var("GH_TOKEN").ok())
            .filter(|s| !s.trim().is_empty())
    } else {
        None
    };

    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut curl_cmd = Command::new(curl_bin);
    curl_cmd.args([
        "-fsSL",
        "--retry",
        "3",
        "--connect-timeout",
        "15",
        "-A",
        &format!("jprism/{CURRENT_VERSION}"),
    ]);
    if is_github_api {
        curl_cmd.args(["-H", "Accept: application/vnd.github+json"]);
    }
    if let Some(ref tok) = token {
        curl_cmd.args(["-H", &format!("Authorization: Bearer {tok}")]);
    }
    curl_cmd.arg("-o").arg(dest).arg(url);

    match curl_cmd.output() {
        Ok(out) if out.status.success() => return Ok(()),
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(format!("download failed for {url}: {stderr}"));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            // Fall through to wget (Unix) or PowerShell Invoke-WebRequest (Windows).
        }
        Err(e) => return Err(format!("failed to invoke {curl_bin}: {e}")),
    }

    #[cfg(not(windows))]
    {
        let mut wget_cmd = Command::new("wget");
        wget_cmd.args([
            "-q",
            "--tries=3",
            "--timeout=15",
            &format!("--user-agent=jprism/{CURRENT_VERSION}"),
        ]);
        if let Some(ref tok) = token {
            wget_cmd.arg(format!("--header=Authorization: Bearer {tok}"));
        }
        wget_cmd.arg("-O").arg(dest).arg(url);
        let out = wget_cmd
            .output()
            .map_err(|e| format!("neither 'curl' nor 'wget' could be executed: {e}"))?;
        if out.status.success() {
            return Ok(());
        }
        return Err(format!(
            "wget failed for {url}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    #[cfg(windows)]
    {
        let ps_cmd = format!(
            "$ProgressPreference='SilentlyContinue'; \
             Invoke-WebRequest -UseBasicParsing -Uri '{}' -OutFile '{}'",
            url.replace('\'', "''"),
            dest.display().to_string().replace('\'', "''")
        );
        let out = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &ps_cmd])
            .output()
            .map_err(|e| format!("neither 'curl.exe' nor 'powershell' could be executed: {e}"))?;
        if out.status.success() {
            return Ok(());
        }
        Err(format!(
            "PowerShell Invoke-WebRequest failed for {url}: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

pub fn parse_checksum_for_asset(checksums_text: &str, asset_name: &str) -> Option<String> {
    for line in checksums_text.lines() {
        let mut parts = line.split_whitespace();
        let Some(hash) = parts.next() else {
            continue;
        };
        let Some(raw_file) = parts.next() else {
            continue;
        };
        let file = raw_file.trim_start_matches('*');
        if (file == asset_name || file.ends_with(&format!("/{asset_name}")))
            && hash.len() == 64
            && hash.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Some(hash.to_ascii_lowercase());
        }
    }
    None
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("failed to open '{}': {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Pure-Rust streaming `.tar.gz` extractor supporting standard POSIX/USTAR, PAX (`x`), and GNU (`L`)
/// long paths without requiring an external `tar` binary.
pub fn extract_binary_from_targz(
    archive_path: &Path,
    bin_name: &str,
    dest_path: &Path,
) -> Result<(), String> {
    let f = File::open(archive_path)
        .map_err(|e| format!("failed to open archive '{}': {e}", archive_path.display()))?;
    let mut gz = GzDecoder::new(BufReader::new(f));
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;
    let mut pax_path: Option<String> = None;

    loop {
        if !read_exact_or_eof(&mut gz, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let size = parse_tar_size(&header[124..136])?;
        let typeflag = header[156];
        let padded = size.div_ceil(512).saturating_mul(512);
        let pad_rem = padded - size;

        match typeflag {
            b'L' => {
                if size > 64 * 1024 {
                    return Err("tar GNU long name entry exceeds safety limit".into());
                }
                let mut name_buf = vec![0u8; size as usize];
                gz.read_exact(&mut name_buf)
                    .map_err(|e| format!("truncated tar GNU long name: {e}"))?;
                discard_exact(&mut gz, pad_rem)?;
                let trimmed = name_buf
                    .split(|&b| b == 0)
                    .next()
                    .unwrap_or(&[]);
                gnu_long_name = Some(String::from_utf8_lossy(trimmed).into_owned());
                continue;
            }
            b'x' => {
                if size > 64 * 1024 {
                    return Err("tar PAX header exceeds safety limit".into());
                }
                let mut pax_buf = vec![0u8; size as usize];
                gz.read_exact(&mut pax_buf)
                    .map_err(|e| format!("truncated tar PAX header: {e}"))?;
                discard_exact(&mut gz, pad_rem)?;
                pax_path = parse_pax_path(&pax_buf);
                continue;
            }
            _ => {}
        }

        let entry_name = pax_path
            .take()
            .or_else(|| gnu_long_name.take())
            .unwrap_or_else(|| parse_tar_header_name(&header));
        let norm = normalize_archive_entry_name(&entry_name);

        let is_regular = typeflag == 0 || typeflag == b'0';
        if is_regular && (norm == bin_name || norm.ends_with(&format!("/{bin_name}"))) {
            if size > MAX_BINARY_BYTES {
                return Err(format!("extracted binary size {size} exceeds limit"));
            }
            let mut out = File::create(dest_path)
                .map_err(|e| format!("failed to create '{}': {e}", dest_path.display()))?;
            let mut limited = (&mut gz).take(size);
            let copied = io::copy(&mut limited, &mut out)
                .map_err(|e| format!("failed to extract '{bin_name}': {e}"))?;
            if copied != size {
                return Err(format!(
                    "truncated archive entry '{norm}': expected {size} bytes, got {copied}"
                ));
            }
            out.flush()
                .map_err(|e| format!("failed to flush '{}': {e}", dest_path.display()))?;
            return Ok(());
        }

        discard_exact(&mut gz, padded)?;
    }

    Err(format!(
        "archive '{}' did not contain expected binary '{bin_name}'",
        archive_path.display()
    ))
}

pub fn extract_binary_from_zip(
    archive_path: &Path,
    bin_name: &str,
    dest_path: &Path,
) -> Result<(), String> {
    let f = File::open(archive_path)
        .map_err(|e| format!("failed to open zip '{}': {e}", archive_path.display()))?;
    let mut zip = ZipArchive::new(BufReader::new(f))
        .map_err(|e| format!("invalid zip archive '{}': {e}", archive_path.display()))?;

    for i in 0..zip.len() {
        let mut entry = zip
            .by_index(i)
            .map_err(|e| format!("failed to read zip entry {i}: {e}"))?;
        if entry.is_dir() {
            continue;
        }
        let norm = normalize_archive_entry_name(entry.name());
        if norm == bin_name || norm.ends_with(&format!("/{bin_name}")) {
            if entry.size() > MAX_BINARY_BYTES {
                return Err(format!("extracted binary size {} exceeds limit", entry.size()));
            }
            let mut out = File::create(dest_path)
                .map_err(|e| format!("failed to create '{}': {e}", dest_path.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("failed to extract '{bin_name}' from zip: {e}"))?;
            out.flush()
                .map_err(|e| format!("failed to flush '{}': {e}", dest_path.display()))?;
            return Ok(());
        }
    }

    Err(format!(
        "zip archive '{}' did not contain expected binary '{bin_name}'",
        archive_path.display()
    ))
}

fn read_exact_or_eof<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut total = 0usize;
    while total < buf.len() {
        match r.read(&mut buf[total..]) {
            Ok(0) => {
                if total == 0 {
                    return Ok(false);
                }
                return Err("unexpected EOF inside tar header".into());
            }
            Ok(n) => total += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("failed reading tar stream: {e}")),
        }
    }
    Ok(true)
}

fn discard_exact<R: Read>(r: &mut R, mut remaining: u64) -> Result<(), String> {
    let mut buf = [0u8; 8192];
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = r
            .read(&mut buf[..to_read])
            .map_err(|e| format!("failed skipping tar entry data: {e}"))?;
        if n == 0 {
            return Err("unexpected EOF while skipping tar entry data".into());
        }
        remaining -= n as u64;
    }
    Ok(())
}

fn parse_tar_size(field: &[u8]) -> Result<u64, String> {
    if !field.is_empty() && (field[0] & 0x80) != 0 {
        // GNU base-256 big-endian integer
        let mut val = (field[0] & 0x7F) as u64;
        for &b in &field[1..] {
            val = val
                .checked_shl(8)
                .ok_or_else(|| "tar entry size overflow".to_string())?
                | (b as u64);
        }
        return Ok(val);
    }
    let s = std::str::from_utf8(field)
        .map_err(|_| "invalid non-UTF8 tar size field".to_string())?
        .trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    if s.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(s, 8).map_err(|e| format!("invalid octal tar size '{s}': {e}"))
}

fn parse_tar_header_name(header: &[u8; 512]) -> String {
    let name_bytes = header[0..100].split(|&b| b == 0).next().unwrap_or(&[]);
    let name = String::from_utf8_lossy(name_bytes);
    if &header[257..262] == b"ustar" {
        let prefix_bytes = header[345..500].split(|&b| b == 0).next().unwrap_or(&[]);
        if !prefix_bytes.is_empty() {
            let prefix = String::from_utf8_lossy(prefix_bytes);
            return format!("{prefix}/{name}");
        }
    }
    name.into_owned()
}

fn parse_pax_path(data: &[u8]) -> Option<String> {
    let text = std::str::from_utf8(data).ok()?;
    for line in text.lines() {
        if let Some((_, kv)) = line.split_once(' ') {
            if let Some(p) = kv.strip_prefix("path=") {
                return Some(p.to_string());
            }
        }
    }
    None
}

fn normalize_archive_entry_name(raw: &str) -> String {
    let replaced = raw.replace('\\', "/");
    let mut s = replaced.as_str();
    while let Some(rest) = s.strip_prefix("./") {
        s = rest;
    }
    s.trim_start_matches('/').to_string()
}

fn normalize_tag(v: &str) -> String {
    let trimmed = v.trim();
    if trimmed.starts_with('v') || trimmed.starts_with('V') {
        format!("v{}", &trimmed[1..])
    } else {
        format!("v{trimmed}")
    }
}

fn normalize_version(v: &str) -> String {
    v.trim()
        .strip_prefix('v')
        .or_else(|| v.trim().strip_prefix('V'))
        .unwrap_or(v.trim())
        .to_string()
}

fn parse_version_from_cli_output(out: &str) -> Option<String> {
    let line = out.lines().next()?.trim();
    let ver = line.strip_prefix("jprism ")?.trim();
    if ver.is_empty() {
        None
    } else {
        Some(normalize_version(ver))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct SemVer {
    major: u64,
    minor: u64,
    patch: u64,
    pre: Option<String>,
}

fn parse_semver(raw: &str) -> Option<SemVer> {
    let clean = normalize_version(raw);
    let (core, pre) = match clean.split_once('-') {
        Some((c, p)) => (c, Some(p.to_string())),
        None => (clean.as_str(), None),
    };
    let core = core.split('+').next().unwrap_or(core);
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next()?.parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
        pre,
    })
}

pub fn is_newer_version(candidate: &str, current: &str) -> bool {
    match (parse_semver(candidate), parse_semver(current)) {
        (Some(a), Some(b)) => {
            match (a.major, a.minor, a.patch).cmp(&(b.major, b.minor, b.patch)) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => match (&a.pre, &b.pre) {
                    (None, Some(_)) => true, // stable > prerelease
                    (Some(_), None) => false,
                    (None, None) => false,
                    (Some(pa), Some(pb)) => pa > pb,
                },
            }
        }
        _ => normalize_version(candidate) != normalize_version(current),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    fn write_test_targz(path: &Path, entry_name: &str, payload: &[u8]) {
        let f = File::create(path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::default());
        let mut hdr = [0u8; 512];
        let name_bytes = entry_name.as_bytes();
        hdr[..name_bytes.len()].copy_from_slice(name_bytes);
        hdr[100..107].copy_from_slice(b"0000755");
        let size_oct = format!("{:011o}", payload.len());
        hdr[124..135].copy_from_slice(size_oct.as_bytes());
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        // Checksum field filled with spaces while computing
        hdr[148..156].fill(b' ');
        let sum: u32 = hdr.iter().map(|&b| b as u32).sum();
        let cksum = format!("{sum:06o}\0 ");
        hdr[148..156].copy_from_slice(cksum.as_bytes());

        gz.write_all(&hdr).unwrap();
        gz.write_all(payload).unwrap();
        let rem = (512 - (payload.len() % 512)) % 512;
        if rem > 0 {
            gz.write_all(&vec![0u8; rem]).unwrap();
        }
        gz.write_all(&[0u8; 1024]).unwrap();
        gz.finish().unwrap();
    }

    #[test]
    fn semver_comparison_handles_v_prefix_and_prerelease() {
        assert!(is_newer_version("v0.1.2", "0.1.1"));
        assert!(is_newer_version("0.2.0", "0.1.9"));
        assert!(is_newer_version("1.0.0", "1.0.0-rc1"));
        assert!(!is_newer_version("0.1.1", "0.1.1"));
        assert!(!is_newer_version("0.1.0", "0.1.1"));
        assert!(!is_newer_version("0.1.1-beta1", "0.1.1"));
    }

    #[test]
    fn parses_github_release_redirect_tag_and_checksums() {
        assert_eq!(
            old_backup_path(Path::new("/tmp/jprism.exe")),
            PathBuf::from("/tmp/jprism.exe.old")
        );
        assert_eq!(
            parse_tag_from_release_url("https://github.com/7-e1even/jprism/releases/tag/v0.1.2"),
            Some("v0.1.2".to_string())
        );
        assert_eq!(
            parse_tag_from_release_url("https://github.com/7-e1even/jprism/releases/tag/v1.0.0/"),
            Some("v1.0.0".to_string())
        );
        let cksums = "a".repeat(64)
            + "  jprism-aarch64-apple-darwin.tar.gz\n"
            + &"b".repeat(64)
            + " *jprism-x86_64-pc-windows-msvc.zip\n";
        assert_eq!(
            parse_checksum_for_asset(&cksums, "jprism-aarch64-apple-darwin.tar.gz"),
            Some("a".repeat(64))
        );
        assert_eq!(
            parse_checksum_for_asset(&cksums, "jprism-x86_64-pc-windows-msvc.zip"),
            Some("b".repeat(64))
        );
        assert_eq!(parse_checksum_for_asset(&cksums, "missing.tar.gz"), None);
    }

    #[test]
    fn pure_rust_targz_and_zip_extraction_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "jprism_update_unit_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tmp).unwrap();
        let payload = b"#!/bin/sh\necho 'jprism 9.9.9'\n";

        let tgz = tmp.join("pkg.tar.gz");
        write_test_targz(&tgz, "./jprism", payload);
        let out_unix = tmp.join("out_jprism");
        extract_binary_from_targz(&tgz, "jprism", &out_unix).unwrap();
        assert_eq!(fs::read(&out_unix).unwrap(), payload);

        let zp = tmp.join("pkg.zip");
        {
            let mut zw = ZipWriter::new(File::create(&zp).unwrap());
            zw.start_file("bin/jprism.exe", SimpleFileOptions::default())
                .unwrap();
            zw.write_all(payload).unwrap();
            zw.finish().unwrap();
        }
        let out_win = tmp.join("out_jprism.exe");
        extract_binary_from_zip(&zp, "jprism.exe", &out_win).unwrap();
        assert_eq!(fs::read(&out_win).unwrap(), payload);

        let _ = fs::remove_dir_all(&tmp);
    }
}
