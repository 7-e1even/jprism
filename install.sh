#!/bin/sh
set -eu

REPO="7-e1even/jprism"
BIN_NAME="jprism"
INSTALL_DIR="${JPRISM_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${JPRISM_VERSION:-latest}"

log() {
    printf '%s\n' "$*"
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "required command not found: $1"
}

download() {
    url="$1"
    dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --connect-timeout 15 --retry 3 "$url" -o "$dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --timeout=15 -O "$dest" "$url"
    else
        err "either 'curl' or 'wget' is required"
    fi
}

verify_sha256() {
    file="$1"
    expected="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    else
        log "warning: neither sha256sum nor shasum found; skipping checksum verification"
        return 0
    fi
    if [ "$actual" != "$expected" ]; then
        err "checksum mismatch for $file (expected $expected, got $actual)"
    fi
}

detect_target() {
    os="$(uname -s)"
    arch="$(uname -m)"

    case "$os" in
        Darwin)
            # Prefer native arm64 binary even when invoked under Rosetta 2.
            if [ "$arch" = "x86_64" ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = "1" ]; then
                arch="arm64"
            fi
            case "$arch" in
                arm64 | aarch64) echo "aarch64-apple-darwin" ;;
                x86_64 | amd64) echo "x86_64-apple-darwin" ;;
                *) err "unsupported macOS architecture: $arch" ;;
            esac
            ;;
        Linux)
            case "$arch" in
                x86_64 | amd64) echo "x86_64-unknown-linux-musl" ;;
                aarch64 | arm64) echo "aarch64-unknown-linux-musl" ;;
                *) err "unsupported Linux architecture: $arch" ;;
            esac
            ;;
        *)
            err "unsupported OS: $os (for Windows, use install.ps1)"
            ;;
    esac
}

add_to_path_file() {
    rc_file="$1"
    line="$2"
    rel_match="${3:-$INSTALL_DIR}"
    if [ -f "$rc_file" ] && { grep -Fq "$INSTALL_DIR" "$rc_file" 2>/dev/null || grep -Fq "$rel_match" "$rc_file" 2>/dev/null; }; then
        return 0
    fi
    mkdir -p "$(dirname "$rc_file")"
    {
        printf '\n# Added by jprism installer\n'
        printf '%s\n' "$line"
    } >> "$rc_file"
    log "Added '${INSTALL_DIR}' to ${rc_file}"
}

ensure_path_profile() {
    if [ "${JPRISM_NO_MODIFY_PATH:-0}" = "1" ]; then
        return 1
    fi
    case "$INSTALL_DIR" in
        "$HOME"/*) rel_dir="\$HOME/${INSTALL_DIR#"$HOME"/}" ;;
        *) rel_dir="$INSTALL_DIR" ;;
    esac
    export_line="export PATH=\"${rel_dir}:\$PATH\""
    shell_name="$(basename "${SHELL:-}")"
    case "$shell_name" in
        zsh)
            add_to_path_file "$HOME/.zshrc" "$export_line" "$rel_dir"
            if [ -f "$HOME/.zprofile" ] || [ "$(uname -s)" = "Darwin" ]; then
                add_to_path_file "$HOME/.zprofile" "$export_line" "$rel_dir"
            fi
            return 0
            ;;
        bash)
            add_to_path_file "$HOME/.bashrc" "$export_line" "$rel_dir"
            if [ -f "$HOME/.bash_profile" ]; then
                add_to_path_file "$HOME/.bash_profile" "$export_line" "$rel_dir"
            else
                add_to_path_file "$HOME/.profile" "$export_line" "$rel_dir"
            fi
            return 0
            ;;
        fish)
            add_to_path_file "$HOME/.config/fish/conf.d/jprism.fish" "fish_add_path \"${INSTALL_DIR}\"" "$rel_dir"
            return 0
            ;;
        *)
            add_to_path_file "$HOME/.profile" "$export_line" "$rel_dir"
            return 0
            ;;
    esac
}

main() {
    need_cmd tar
    need_cmd awk

    target="$(detect_target)"
    archive="${BIN_NAME}-${target}.tar.gz"

    if [ "$VERSION" = "latest" ]; then
        base_url="https://github.com/${REPO}/releases/latest/download"
    else
        case "$VERSION" in
            v*) tag="$VERSION" ;;
            *) tag="v$VERSION" ;;
        esac
        base_url="https://github.com/${REPO}/releases/download/${tag}"
    fi

    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' EXIT INT TERM

    log "Installing ${BIN_NAME} (${VERSION}, ${target})..."
    download "${base_url}/${archive}" "${tmpdir}/${archive}"
    download "${base_url}/checksums.txt" "${tmpdir}/checksums.txt"

    expected_sha="$(awk -v name="$archive" '{ f = $2; sub(/^\*/, "", f); if (f == name) { print $1; exit } }' "${tmpdir}/checksums.txt")"
    if [ -z "$expected_sha" ]; then
        err "could not find checksum entry for ${archive} in checksums.txt"
    fi
    verify_sha256 "${tmpdir}/${archive}" "$expected_sha"

    tar -xzf "${tmpdir}/${archive}" -C "$tmpdir"
    [ -f "${tmpdir}/${BIN_NAME}" ] || err "archive did not contain expected binary '${BIN_NAME}'"

    mkdir -p "$INSTALL_DIR"
    chmod +x "${tmpdir}/${BIN_NAME}"
    mv "${tmpdir}/${BIN_NAME}" "${INSTALL_DIR}/${BIN_NAME}"

    log "Installed ${BIN_NAME} to ${INSTALL_DIR}/${BIN_NAME}"
    "${INSTALL_DIR}/${BIN_NAME}" --version || true

    case ":${PATH}:" in
        *":${INSTALL_DIR}:"*) ;;
        *)
            log ""
            if ensure_path_profile; then
                log "Restart your terminal (or run: export PATH=\"${INSTALL_DIR}:\$PATH\") to use '${BIN_NAME}'."
            else
                log "Note: '${INSTALL_DIR}' is not in your PATH. Add it to your shell profile:"
                log "  export PATH=\"${INSTALL_DIR}:\$PATH\""
            fi
            ;;
    esac
}

main "$@"
