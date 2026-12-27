use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[allow(dead_code)]
pub fn bin_exe(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// Detect the major Java version reported by `<javac> -version` (e.g. `1.8.0_504` -> `8`, `21.0.5` -> `21`).
#[allow(dead_code)]
pub fn detect_javac_major(javac: &Path) -> Option<u32> {
    let out = Command::new(javac).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    for token in combined.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-' && c != '_');
        if trimmed.is_empty() || !trimmed.chars().next().unwrap().is_ascii_digit() {
            continue;
        }
        let mut parts = trimmed.split(['.', '-', '_', '+']);
        let first: u32 = parts.next()?.parse().ok()?;
        if first == 1 {
            if let Some(second) = parts.next().and_then(|s| s.parse::<u32>().ok()) {
                return Some(second);
            }
        }
        return Some(first);
    }
    None
}

fn candidate_jdk_homes() -> Vec<PathBuf> {
    let mut homes = Vec::new();
    for var in ["JPRISM_MODERN_JDK_HOME", "JAVA_HOME"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                homes.push(PathBuf::from(val));
            }
        }
    }

    // Standard macOS JVM install directories (user & system)
    if let Some(home) = std::env::var_os("HOME") {
        collect_macos_jvms(&PathBuf::from(home).join("Library/Java/JavaVirtualMachines"), &mut homes);
    }
    collect_macos_jvms(Path::new("/Library/Java/JavaVirtualMachines"), &mut homes);

    // Standard Linux JVM install directory
    if let Ok(entries) = fs::read_dir("/usr/lib/jvm") {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        dirs.sort();
        homes.extend(dirs);
    }

    homes
}

fn collect_macos_jvms(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path().join("Contents/Home"))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    out.extend(dirs);
}

/// Find the highest-version JDK home on the machine with `javac` >= `min_major`.
#[allow(dead_code)]
pub fn find_modern_jdk_home(min_major: u32) -> Option<PathBuf> {
    let mut best: Option<(u32, PathBuf)> = None;
    for home in candidate_jdk_homes() {
        let bin = home.join("bin");
        let javac = bin_exe(&bin, "javac");
        let java = bin_exe(&bin, "java");
        if !javac.exists() || !java.exists() {
            continue;
        }
        if let Some(major) = detect_javac_major(&javac) {
            if major >= min_major && best.as_ref().map_or(true, |(m, _)| major > *m) {
                best = Some((major, home));
            }
        }
    }
    best.map(|(_, h)| h)
}

/// Find a JDK 9+ home containing `lib/modules` (JImage).
#[allow(dead_code)]
pub fn find_jimage_jdk_home() -> Option<PathBuf> {
    let mut best: Option<(u32, PathBuf)> = None;
    for home in candidate_jdk_homes() {
        if !home.join("lib/modules").exists() {
            continue;
        }
        let major = detect_javac_major(&bin_exe(&home.join("bin"), "javac")).unwrap_or(9);
        if best.as_ref().map_or(true, |(m, _)| major > *m) {
            best = Some((major, home));
        }
    }
    best.map(|(_, h)| h)
}
