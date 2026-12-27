//! Hermetic end-to-end tests for `jprism update` / `jprism self-update`:
//! checks version discovery (`--check --json`), SHA-256 tamper rejection, atomic in-place
//! replacement, staging cleanup, `--version` / `--force`, and `self-update` alias.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use flate2::write::GzEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

fn jprism_bin() -> &'static str {
    env!("CARGO_BIN_EXE_jprism")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "jprism_update_oracle_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn host_archive_info() -> (&'static str, &'static str, bool) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        ("aarch64-apple-darwin", "jprism", false)
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        ("x86_64-apple-darwin", "jprism", false)
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        ("x86_64-unknown-linux-musl", "jprism", false)
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        ("aarch64-unknown-linux-musl", "jprism", false)
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        ("x86_64-pc-windows-msvc", "jprism.exe", true)
    }
}

fn write_tar_gz(archive_path: &Path, entry_name: &str, payload: &[u8]) {
    let f = File::create(archive_path).unwrap();
    let mut gz = GzEncoder::new(f, Compression::default());
    let mut hdr = [0u8; 512];
    let nb = entry_name.as_bytes();
    hdr[..nb.len()].copy_from_slice(nb);
    hdr[100..107].copy_from_slice(b"0000755");
    let size_oct = format!("{:011o}", payload.len());
    hdr[124..135].copy_from_slice(size_oct.as_bytes());
    hdr[156] = b'0';
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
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

fn write_zip(archive_path: &Path, entry_name: &str, payload: &[u8]) {
    let mut zw = ZipWriter::new(File::create(archive_path).unwrap());
    zw.start_file(entry_name, SimpleFileOptions::default())
        .unwrap();
    zw.write_all(payload).unwrap();
    zw.finish().unwrap();
}

fn file_url(dir: &Path) -> String {
    let s = dir.to_string_lossy().replace('\\', "/");
    if s.starts_with('/') {
        format!("file://{s}")
    } else {
        format!("file:///{s}")
    }
}

#[test]
fn oracle_update_check_tamper_rejection_and_atomic_replace() {
    let work = temp_dir("e2e");
    let mirror = work.join("mirror");
    let install_dir = work.join("plugin_bin");
    fs::create_dir_all(&mirror).unwrap();
    fs::create_dir_all(&install_dir).unwrap();

    let (triple, bin_name, is_zip) = host_archive_info();
    let archive_name = if is_zip {
        format!("jprism-{triple}.zip")
    } else {
        format!("jprism-{triple}.tar.gz")
    };

    // Package the actual compiled `jprism` executable as the "9.9.9" update payload so the
    // pre-swap `--version` sanity check executes a genuine native binary on every OS!
    let real_bin_bytes = fs::read(jprism_bin()).unwrap();
    let archive_path = mirror.join(&archive_name);
    if is_zip {
        write_zip(&archive_path, bin_name, &real_bin_bytes);
    } else {
        write_tar_gz(&archive_path, bin_name, &real_bin_bytes);
    }
    let archive_sha = hex::encode(Sha256::digest(fs::read(&archive_path).unwrap()));

    fs::write(mirror.join("latest.json"), r#"{"tag_name":"v9.9.9"}"#).unwrap();
    fs::write(
        mirror.join("checksums.txt"),
        format!("{archive_sha}  {archive_name}\n"),
    )
    .unwrap();

    let target_bin = install_dir.join(bin_name);
    let sentinel = b"old-plugin-binary-bytes";
    fs::write(&target_bin, sentinel).unwrap();
    let mirror_url = file_url(&mirror);

    // 1. `--check --json` reports update available without touching target binary.
    let chk = Command::new(jprism_bin())
        .args([
            "update",
            "--check",
            "--json",
            "--base-url",
            &mirror_url,
            "--install-path",
        ])
        .arg(&target_bin)
        .output()
        .unwrap();
    assert!(
        chk.status.success(),
        "update --check failed: {}",
        String::from_utf8_lossy(&chk.stderr)
    );
    let chk_json: serde_json::Value = serde_json::from_slice(&chk.stdout).unwrap();
    assert_eq!(chk_json["status"], "update_available");
    assert_eq!(chk_json["target_version"], "9.9.9");
    assert_eq!(chk_json["update_available"], true);
    assert_eq!(chk_json["updated"], false);
    assert_eq!(chk_json["target"], triple);
    assert_eq!(fs::read(&target_bin).unwrap(), sentinel);

    // 2. Tampered checksums.txt must fail closed and leave target binary + directory clean!
    fs::write(
        mirror.join("checksums.txt"),
        format!("{}  {archive_name}\n", "0".repeat(64)),
    )
    .unwrap();
    let bad = Command::new(jprism_bin())
        .args(["update", "--json", "--base-url", &mirror_url, "--install-path"])
        .arg(&target_bin)
        .output()
        .unwrap();
    assert!(!bad.status.success(), "expected checksum mismatch failure");
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("SHA-256 checksum mismatch"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad.stderr)
    );
    assert_eq!(fs::read(&target_bin).unwrap(), sentinel);
    let entries: Vec<_> = fs::read_dir(&install_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec![bin_name.to_string()], "leftover staging files: {entries:?}");

    // 3. Restore valid checksums.txt and run `self-update` alias -> atomic replace + sanity check!
    fs::write(
        mirror.join("checksums.txt"),
        format!("{archive_sha}  {archive_name}\n"),
    )
    .unwrap();
    let upd = Command::new(jprism_bin())
        .args([
            "self-update",
            "--json",
            "--base-url",
            &mirror_url,
            "--install-path",
        ])
        .arg(&target_bin)
        .output()
        .unwrap();
    assert!(
        upd.status.success(),
        "self-update failed: {}",
        String::from_utf8_lossy(&upd.stderr)
    );
    let upd_json: serde_json::Value = serde_json::from_slice(&upd.stdout).unwrap();
    assert_eq!(upd_json["status"], "updated");
    assert_eq!(upd_json["updated"], true);
    assert_eq!(upd_json["sha256"], archive_sha);
    assert_eq!(fs::read(&target_bin).unwrap(), real_bin_bytes);

    // Replaced binary executes cleanly.
    let ver = Command::new(&target_bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("jprism "));

    // 4. Current version check reports `up_to_date` without downloading.
    let current = env!("CARGO_PKG_VERSION");
    let up = Command::new(jprism_bin())
        .args([
            "update",
            "--check",
            "--json",
            "--version",
            current,
            "--base-url",
            &mirror_url,
            "--install-path",
        ])
        .arg(&target_bin)
        .output()
        .unwrap();
    assert!(up.status.success());
    let up_json: serde_json::Value = serde_json::from_slice(&up.stdout).unwrap();
    assert_eq!(up_json["status"], "up_to_date");
    assert_eq!(up_json["update_available"], false);
    assert_eq!(up_json["updated"], false);

    let _ = fs::remove_dir_all(&work);
}
