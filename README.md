<div align="center">
  <img src="assets/logo.svg" alt="jprism logo" width="128" height="128" />
  <h1>jprism</h1>
  <p><strong>A portable, pure-Rust Java &amp; Android binary toolkit</strong> — zero external JDK, ANTLR, or <code>dex2jar</code> runtime dependencies.</p>
  <p>
    <a href="https://github.com/7-e1even/jprism/actions/workflows/ci.yml"><img src="https://github.com/7-e1even/jprism/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/7-e1even/jprism/releases"><img src="https://img.shields.io/github/v/release/7-e1even/jprism" alt="Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-red.svg" alt="License: MITNC-1.1" /></a>
  </p>
  <p>English | <a href="README_CN.md">中文文档</a></p>
</div>

Built around an **Arena + `u32` handle** (index-based IR) and closed `enum`/`match` flat architecture (no `Rc<RefCell<...>>`, `Arc<Mutex<...>>`, or `dyn` object graphs), `jprism` combines bytecode parsing, archive streaming, high-fidelity decompilation, Android DEX conversion, Java serialization transcoding, and compact bytecode call-graph navigation in a single native binary.

## Architecture & Crates

`jprism` focuses strictly on **JVM / Android binary parsing, decompilation, format conversion, serialization codecs, and structural bytecode indexing** — intentionally decoupled from full-text search so it pairs orthogonally with tools like `rg`:

| Crate | Path | Responsibility |
| --- | --- | --- |
| **`jprism-container`** | `crates/container` | Magic-byte auto-detection and streaming walker for `.class`, `.jar`, `.war`, `.ear`, `.aar`, `.jmod`, `.jimage` (JDK 9–27 `lib/modules` with `zip` and `compact-cp` decompression), `.dex`, `.apk`, `.aab`, `.apks`, `.xapk`, `.apkm`, and `.zip`. Supports bounded nested archive recursion, JEP 238 Multi-Release JARs (`--target-release`), and case-insensitive filesystem collision isolation (`__caseN/`). |
| **`jprism-classfile`** | `crates/classfile` | Zero-copy `&[u8]` JVM `.class` parser (Java 1.1–27, major versions 45–71), MUTF-8 decoding, full JVMS attributes (`StackMapTable`, `MethodParameters`, parameter/type annotations, JPMS `Module*`, `Record`, `PermittedSubclasses`, `NestHost`/`NestMembers`), `classinfo` summaries, and bytecode instruction iterator. |
| **`jprism-serial`** | `crates/serial` | Byte-faithful Java `ObjectStream` serialization decoder, re-encoder, and lossless JSON converter (`tojson` / `fromjson`). |
| **`jprism-decompiler`** | `crates/decompiler` | Flat Arena SSA IR, Stack-to-SSA lifting (`StackMapTable`-guided typing, legacy `jsr`/`ret` bottom-up subroutine inlining, dead-Phi elimination, slot-category isolation), generic `Signature` parsing, cross-class `ClassIndex` + offline JDK hierarchy/overload resolution, syntax sugar restoration (`for-each`, enum/`String` `switch`, `try-with-resources`, `finally`, `synchronized`, lambdas, method references, anonymous/inner classes, JDK 21–27 `record`/`sealed`/`SwitchBootstraps`), structured CFG recovery with irreducible state-machine fallback, JPMS `module-info.java`, per-method fail-closed stubs, and lock-free `std::thread::scope` parallel decompilation. |
| **`jprism-dex`** | `crates/dex` | Pure-Rust Android DEX 035–041 parser, complete Dalvik instruction decoder (`0x00..=0xFF`, including `invoke-custom` and `invoke-polymorphic`), JVM-category-partitioned Dalvik-to-JVM bytecode lowerer, and deterministic `.jar` exporter (`.dex`, multi-DEX `.apk`, `.aab`, `.apks`, `.xapk`, `.apkm`). |
| **`jprism-index`** | `crates/index` | Compact binary structural navigation & call-graph index (`.jidx`) using flat CSR adjacency arrays: symbol lookup, bytecode class outlines, polymorphic-aware `callers` / `callees` (`rta` / `cha` / `strict`), shortest call-path search, type hierarchy traversal, annotation/field/class reference queries, and on-demand single-class or single-method decompilation directly from indexed archives. |
| **`jprism-cli`** | `crates/cli` | Unified `jprism` command-line binary. |

## Installation

No JDK or Rust toolchain is required for prebuilt binaries.

### Quick Install (Prebuilt Binary)

**macOS & Linux** (Apple Silicon, Intel macOS, Linux x86_64 / ARM64 static musl):

```bash
curl -fsSL https://github.com/7-e1even/jprism/releases/latest/download/install.sh | sh
```

**Windows (PowerShell)**:

```powershell
irm https://github.com/7-e1even/jprism/releases/latest/download/install.ps1 | iex
```

Both installers verify SHA-256 checksums automatically and install to `~/.local/bin` by default. You can customize the version or target directory:

```bash
curl -fsSL https://github.com/7-e1even/jprism/releases/latest/download/install.sh | \
  JPRISM_VERSION=v0.1.0 JPRISM_INSTALL_DIR=/usr/local/bin sh
```

Prebuilt archives and `checksums.txt` are also available directly on the [GitHub Releases](https://github.com/7-e1even/jprism/releases) page.

### AI Agent Plugin & Skill

`jprism` ships ready-to-use plugin manifests and an Agent Skill (`skills/jprism/SKILL.md`) so AI coding and security agents automatically use the index-first (`jprism index` + `jprism nav`) workflow:

- **Reina**: Install **jprism** directly from Reina's built-in Plugins catalog (**Developer tools**), or via CLI:
  ```bash
  reina plugin install 7-e1even/jprism
  ```
- **Universal Agent Skills** (Claude Code, Codex, Cursor, OpenCode, Antigravity, Windsurf, etc.):
  ```bash
  npx skills add 7-e1even/jprism
  ```
- **Claude Code Plugin Marketplace**:
  ```text
  /plugin marketplace add 7-e1even/jprism
  /plugin install jprism@jprism
  ```
- **Codex & Antigravity**: Native `.codex-plugin/plugin.json` and root `plugin.json` manifests are included in the repository.

### Build from Source

Requires Rust 1.80+ (2021 edition).

```bash
cargo install --git https://github.com/7-e1even/jprism.git jprism-cli
```

Or clone and build locally:

```bash
git clone https://github.com/7-e1even/jprism.git
cd jprism
cargo build --release
./target/release/jprism --help
```

## CLI Usage

### Inspect `.class` & Archives

```bash
# Print structure of a single .class file
jprism classinfo Foo.class [--json]

# Read-only inventory of JAR / WAR / EAR / JMOD / JImage / DEX / APK / directory
jprism inspect app.jar [--json] [--no-nested] [--target-release 21] [--module java.base]
```

### Decompile

```bash
# Decompile a single .class, archive, APK/DEX, or directory of JARs
jprism decompile app.jar -o out/ [--structured] [--target-release 21] [-j 8] [--fail-fast]

# Merge multiple JARs/directories into one output tree with a shared cross-JAR type index
jprism decompile lib/ --merge -o out_merged/

# Decompile a JDK 9+ JImage module directly
jprism decompile "$JAVA_HOME/lib/modules" --module java.base --structured -o out_jbase/
```

### Convert JImage & Android DEX / APK to Deterministic `.jar`

```bash
jprism jimage2jar "$JAVA_HOME/lib/modules" --module java.base -o java.base.jar
jprism dex2jar app.apk -o app.jar [--strict]
```

### Bytecode Navigation & Call-Graph Index (`.jidx`)

Build a compact binary `.jidx` index once, then query call graphs, shortest paths, class hierarchies, references, and decompile individual methods on demand without unpacking every JAR to disk:

```bash
# Build a .jidx index from JARs, directories, JImage, or APK/DEX (or incrementally add with --add)
jprism index app.jar libs/ -o app.jidx [-j 8] [--json]
jprism index --add extra-dep.jar -o app.jidx

# Inspect index summary & symbol search
jprism nav -i app.jidx stats
jprism nav -i app.jidx find "*Controller" --defined-only
jprism nav -i app.jidx find "@RequestMapping"

# Compact pure-bytecode class outline
jprism nav -i app.jidx outline com.example.AuthFilter

# Polymorphic-aware call graph (rta | cha | strict) & shortest source-to-sink paths
jprism nav -i app.jidx callers "java.lang.Runtime#exec" --mode rta --depth 2
jprism nav -i app.jidx callees "com.example.ApiController#handle" --depth 2
jprism nav -i app.jidx path --from "com.example.ApiController#handle" --to "java.lang.Runtime#exec" --max-depth 8

# Type hierarchy & cross-references (classes, fields, annotations)
jprism nav -i app.jidx hierarchy javax.servlet.http.HttpServlet --down
jprism nav -i app.jidx refs "@RequestMapping"
jprism nav -i app.jidx refs "com.example.Config#secretKey"

# On-demand decompilation of a class, method, or method wildcard directly from the indexed archive
jprism nav -i app.jidx show "com.example.AuthFilter"
jprism nav -i app.jidx show "com.example.AuthFilter#doFilter"
jprism nav -i app.jidx show "org.apache.cxf.jaxrs.utils.JAXRSUtils#*Path*"
```

> Tip: Set `export JPRISM_INDEX=app.jidx` to omit `-i app.jidx` on every `jprism nav` invocation. All `nav` commands also support `--json` for scripting and AI-agent workflows.

### Java Serialization (`ObjectStream`)

```bash
# Decode Java serialized bytes (file, stdin `-`, --hex, or --base64) into byte-faithful JSON
jprism serial tojson payload.bin [--hex | --base64]

# Re-encode JSON back to exact Java serialized bytes
jprism serial fromjson payload.json [-o out.bin | --base64]
```

### Self-Update (CLI & Plugin Automation)

`jprism` can check for updates and atomically replace itself in place (with SHA-256 verification against `checksums.txt`, pure-Rust `.tar.gz`/`.zip` extraction, and pre-swap `--version` sanity verification):

```bash
# Check for a newer GitHub Release without modifying the binary (JSON-friendly for plugin managers)
jprism update --check --json

# Self-update the currently running binary in place (alias: `jprism self-update`)
jprism update

# Pin or roll back to a specific version, or pull from a custom mirror / `file://` directory
jprism update --version v0.1.0 [--force] [--base-url https://mirror.example.com/jprism/{tag}] [--install-path /path/to/jprism] [--json]
```

## Testing & Verification

Running the integration oracle suite requires a local JDK (`javac` + `java`). Optional JDK 21+ / JImage tests automatically activate when a modern JDK is found via `JPRISM_MODERN_JDK_HOME`, `JAVA_HOME`, or standard OS JVM directories.

```bash
cargo test --workspace
```

The test suite includes:
- **Differential Decompiler Oracle** (`crates/cli/tests/decompile_oracle.rs`): runs `javac → jprism decompile → javac → java -Xverify:all` with byte-for-byte stdout comparison (with both `-g` and `-g:none`), covering IEEE-754 NaN, complex CFG/loops, exceptions/`finally`/`try-with-resources`/`synchronized`, enums/inner classes/lambdas, JDK 21+ `record`/`sealed`/`SwitchBootstraps`, wide instructions, and annotations.
- **JImage / MR-JAR / Case-Fold / `jsr`/`ret` / DEX Oracle** (`crates/cli/tests/jimage_mrjar_dex_oracle.rs`): covers JEP 238 Multi-Release JARs, `--structured` + `manifest.json`, `__caseN/` case-fold collision isolation, legacy `jsr`/`ret` subroutine inlining and recompilation, deterministic `jimage2jar` & JImage decompilation, and optional external DEX/APK fixtures via `JPRISM_DEX_FIXTURE_DIR`.
- **Bytecode Index & Navigation Oracle** (`crates/cli/tests/index_nav_oracle.rs`): covers `.jidx` serialization roundtrip, RTA/CHA/strict polymorphic dispatch, lambda/method-reference edges, shortest call-path search, hierarchy/refs, and on-demand single-method decompilation.
- **ClassFile & ObjectStream Oracle** (`crates/cli/tests/jdk_oracle.rs`): covers `.class` parsing (including modern `Record`/`PermittedSubclasses`), nested WAR traversal, and byte-exact `ObjectStream` roundtrip & mutation.

## License

[MIT + No Capture License (`MITNC-1.1`)](LICENSE) (`LicenseRef-MITNC-1.1`, source-available) — see [LICENSE](LICENSE).
