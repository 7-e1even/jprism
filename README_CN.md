<div align="center">
  <img src="assets/logo.svg" alt="jprism logo" width="128" height="128" />
  <h1>jprism</h1>
  <p><strong>纯 Rust 实现的便携 Java / Android 二进制工具链</strong> —— 无外部 JDK / ANTLR / <code>dex2jar</code> 运行时依赖。</p>
  <p>
    <a href="https://github.com/7-e1even/jprism/actions/workflows/ci.yml"><img src="https://github.com/7-e1even/jprism/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/7-e1even/jprism/releases"><img src="https://img.shields.io/github/v/release/7-e1even/jprism" alt="Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.1-red.svg" alt="License: MITNC-1.1" /></a>
  </p>
  <p><a href="README.md">English</a> | 中文文档</p>
</div>

采用 **Arena + `u32` 句柄**（Index-based IR）与封闭 `enum`/`match` 扁平架构（零 `Rc<RefCell<...>>` / `Arc<Mutex<...>>` / `dyn` 对象图），在单个原生二进制中整合了字节码解析、归档流式遍历、高保真反编译、Android DEX 转换、Java 序列化编解码以及紧凑型字节码调用图索引与导航。

## 职责边界与 Crate 架构

本项目专注于 **JVM / Android 二进制解析、反编译还原、格式转换、序列化编解码与字节码结构/调用图索引**，不做全文文本检索或正则索引，与外部文本搜索工具（如 `rg`）天然正交互补：

| Crate | 路径 | 职责 |
| --- | --- | --- |
| **`jprism-container`** | `crates/container` | 按内容魔数自动识别 `.class` / `.jar` / `.war` / `.ear` / `.aar` / `.jmod` / `.jimage`（JDK 9–27 `lib/modules`，支持 `zip` 与 `compact-cp` 解压）/ `.dex` / `.apk` / `.aab` / `.apks` / `.xapk` / `.apkm` / `.zip`，支持嵌套归档限额遍历、JEP 238 Multi-Release JAR（`--target-release`）以及大小写不敏感文件系统冲突隔离（`__caseN/`）。 |
| **`jprism-classfile`** | `crates/classfile` | 基于 `&[u8]` 切片的零拷贝 `.class` 解析器（Java 1.1–27，major 45–71）、MUTF-8 解码、完整 JVMS 属性（含 `StackMapTable`、`MethodParameters`、参数/类型注解、JPMS `Module*`、`Record`、`PermittedSubclasses`、`NestHost`/`NestMembers`）、`classinfo` 摘要与字节码迭代器。 |
| **`jprism-serial`** | `crates/serial` | Java 原生序列化（`ObjectStream`）字节级保真解析、重组与 JSON 互转（`tojson` / `fromjson`）。 |
| **`jprism-decompiler`** | `crates/decompiler` | Arena 扁平 SSA IR、Stack-to-SSA 提升（含 `StackMapTable` 帧类型引导、旧版 `jsr`/`ret` 子程序自底向上内联、死 Phi 消除与槽位分类隔离）、泛型 `Signature` 解析、跨类 `ClassIndex` + 离线 JDK 层次/重载索引、语法糖还原（`for-each`、枚举/`String` `switch`、`try-with-resources`、`finally`、`synchronized`、Lambda/方法引用、匿名/内部类、JDK 21–27 `record`/`sealed`/`SwitchBootstraps`）、结构化 CFG（含不可规约状态机回退）、JPMS `module-info.java`、单方法 fail-closed 桩与无锁 `std::thread::scope` 并行反编译。 |
| **`jprism-dex`** | `crates/dex` | 纯 Rust Android DEX 035–041 解析器、全指令集 Dalvik 解码器（`0x00..=0xFF` 含 `invoke-custom` / `invoke-polymorphic`）、按 JVM 类型分区局部槽位的 Dalvik→JVM 字节码编译器与确定性 `.jar` 导出（支持 `.dex` / 多 DEX `.apk` / `.aab` / `.apks` / `.xapk` / `.apkm`）。 |
| **`jprism-index`** | `crates/index` | 基于扁平 CSR 邻接表的紧凑二进制字节码结构导航与调用图索引（`.jidx`）：符号检索、纯字节码类轮廓、多态感知 `callers` / `callees`（`rta` / `cha` / `strict`）、最短调用路径检索、继承层次遍历、注解/字段/类引用查询，以及直接从归档按需反编译单类或单方法。 |
| **`jprism-cli`** | `crates/cli` | 统一命令行入口（二进制名 `jprism`）。 |

## 安装与构建

使用预编译二进制无需安装 JDK 或 Rust 工具链。

### 一键安装（预编译二进制）

**macOS / Linux**（支持 Apple Silicon、Intel macOS、Linux x86_64 / ARM64 静态 musl）：

```bash
curl -fsSL https://github.com/7-e1even/jprism/releases/latest/download/install.sh | sh
```

**Windows（PowerShell）**：

```powershell
irm https://github.com/7-e1even/jprism/releases/latest/download/install.ps1 | iex
```

安装脚本会自动校对 `checksums.txt` 的 SHA-256 哈希，默认安装到 `~/.local/bin`，可通过环境变量指定版本或安装目录：

```bash
curl -fsSL https://github.com/7-e1even/jprism/releases/latest/download/install.sh | \
  JPRISM_VERSION=v0.1.0 JPRISM_INSTALL_DIR=/usr/local/bin sh
```

也可以直接前往 [GitHub Releases](https://github.com/7-e1even/jprism/releases) 手动下载对应平台的压缩包。

### AI Agent 插件与 Skill

仓库内置了多平台 Agent 插件清单与 `skills/jprism/SKILL.md`，让 AI 编程 / 安全审计 Agent 默认采用低 Token 的「先建 `.jidx` 索引、再导航调用链、最后按需单方法反编译」工作流：

- **Reina**：可直接在 Reina 内置插件市场（**开发工具**分类）搜索安装 **jprism**（详情页自带一键安装与更新按钮），或命令行安装：
  ```bash
  reina plugin install 7-e1even/jprism
  ```
- **通用 Agent Skills**（支持 Claude Code、Codex、Cursor、OpenCode、Antigravity、Windsurf 等）：
  ```bash
  npx skills add 7-e1even/jprism
  ```
- **Claude Code 插件市场**：
  ```text
  /plugin marketplace add 7-e1even/jprism
  /plugin install jprism@jprism
  ```
- **Codex / Antigravity**：仓库同时内置原生 `.codex-plugin/plugin.json` 与根目录 `plugin.json`。

### 从源码编译

需要 Rust 1.80+（2021 edition）。

```bash
cargo install --git https://github.com/7-e1even/jprism.git jprism-cli
```

或克隆到本地构建：

```bash
git clone https://github.com/7-e1even/jprism.git
cd jprism
cargo build --release
./target/release/jprism --help
```

## 命令行用法

### 查看 `.class` 与归档盘点

```bash
# 查看单文件 .class 结构
jprism classinfo Foo.class [--json]

# 只读盘点归档 / JImage / DEX / APK / 目录
jprism inspect app.jar [--json] [--no-nested] [--target-release 21] [--module java.base]
```

### 反编译

```bash
# 反编译 .class / .jar / .war / .ear / .jmod / .dex / .apk / .aab / .apks 或多 JAR 目录
jprism decompile app.jar -o out/ [--structured] [--target-release 21] [-j 8] [--fail-fast]

# 将多个 JAR/目录合并到同一输出树并共享跨 JAR 类型索引
jprism decompile lib/ --merge -o out_merged/

# 直接反编译 JDK 9+ JImage 模块
jprism decompile "$JAVA_HOME/lib/modules" --module java.base --structured -o out_jbase/
```

### JImage 与 Android DEX / APK 确定性转 `.jar`

```bash
jprism jimage2jar "$JAVA_HOME/lib/modules" --module java.base -o java.base.jar
jprism dex2jar app.apk -o app.jar [--strict]
```

### 字节码导航与调用图索引（`.jidx`）

无需将全部 JAR 解包反编译到磁盘，即可构建紧凑的 `.jidx` 二进制索引，快速查询调用链、最短路径、继承关系、交叉引用，并按需反编译单个类或单个方法：

```bash
# 构建 .jidx 索引（支持 JAR / 目录 / JImage / APK / DEX，可用 --add 增量追加新依赖）
jprism index app.jar libs/ -o app.jidx [-j 8] [--json]
jprism index --add extra-dep.jar -o app.jidx

# 查看索引统计与符号检索
jprism nav -i app.jidx stats
jprism nav -i app.jidx find "*Controller" --defined-only
jprism nav -i app.jidx find "@RequestMapping"

# 查看纯字节码类轮廓（父类、接口、注解、字段、方法签名）
jprism nav -i app.jidx outline com.example.AuthFilter

# 多态感知调用图（rta | cha | strict）与最短调用链检索
jprism nav -i app.jidx callers "java.lang.Runtime#exec" --mode rta --depth 2
jprism nav -i app.jidx callees "com.example.ApiController#handle" --depth 2
jprism nav -i app.jidx path --from "com.example.ApiController#handle" --to "java.lang.Runtime#exec" --max-depth 8

# 继承层次与交叉引用（类、字段、注解）
jprism nav -i app.jidx hierarchy javax.servlet.http.HttpServlet --down
jprism nav -i app.jidx refs "@RequestMapping"
jprism nav -i app.jidx refs "com.example.Config#secretKey"

# 直接从索引关联的归档按需反编译单类、单方法或方法名通配符
jprism nav -i app.jidx show "com.example.AuthFilter"
jprism nav -i app.jidx show "com.example.AuthFilter#doFilter"
jprism nav -i app.jidx show "org.apache.cxf.jaxrs.utils.JAXRSUtils#*Path*"
```

> 提示：可通过环境变量 `export JPRISM_INDEX=app.jidx` 省略每次命令中的 `-i app.jidx`。所有 `nav` 子命令均支持 `--json` 输出，便于脚本和 Agent 工作流集成。

### Java 序列化（`ObjectStream`）

```bash
# 将 Java 序列化字节流（文件、stdin `-`、`--hex` 或 `--base64`）无损解码为 JSON
jprism serial tojson payload.bin [--hex | --base64]

# 将 JSON 字节级精确重编码回 Java 序列化字节流
jprism serial fromjson payload.json [-o out.bin | --base64]
```

### 自更新（CLI 与插件集成）

`jprism` 支持内置版本检查与原地原子自更新（基于 `checksums.txt` 的纯 Rust SHA-256 校验、纯 Rust `.tar.gz`/`.zip` 解压以及替换前 `--version` 冒烟验证）：

```bash
# 仅检查是否存在新版本，不修改当前二进制（适合插件管理器如 reina 解析）
jprism update --check --json

# 原地自更新当前运行的二进制（别名：`jprism self-update`）
jprism update

# 指定版本/回滚，或从自定义镜像 / `file://` 目录更新指定插件路径
jprism update --version v0.1.0 [--force] [--base-url https://mirror.example.com/jprism/{tag}] [--install-path /path/to/jprism] [--json]
```

## 验证与测试

运行集成 Oracle 测试需要本机安装 JDK（`javac` + `java`）。当通过 `JPRISM_MODERN_JDK_HOME`、`JAVA_HOME` 或系统默认 JVM 目录探测到 JDK 21+ / JImage 时，现代 Java 特性与 `lib/modules` 测试会自动启用。

```bash
cargo test --workspace
```

测试基座包含：
- **Differential Decompiler Oracle**（`crates/cli/tests/decompile_oracle.rs`）：执行 `javac → jprism decompile → javac → java -Xverify:all` 输出逐字节比对（覆盖 `-g` 与 `-g:none`），包含 IEEE-754 NaN、复杂控制流、异常/`finally`/`try-with-resources`/`synchronized`、枚举/内部类/Lambda、JDK 21+ `record`/`sealed`/`SwitchBootstraps`、宽指令与注解。
- **JImage / MR-JAR / Case-Fold / `jsr`/`ret` / DEX Oracle**（`crates/cli/tests/jimage_mrjar_dex_oracle.rs`）：覆盖 JEP 238 Multi-Release JAR、`--structured` 与 `manifest.json`、`__caseN/` 大小写冲突隔离、旧版 `jsr`/`ret` 子程序内联重编译、确定性 `jimage2jar` 与 JImage 反编译，以及通过 `JPRISM_DEX_FIXTURE_DIR` 运行外部 DEX/APK 样本验证。
- **Bytecode Index & Navigation Oracle**（`crates/cli/tests/index_nav_oracle.rs`）：覆盖 `.jidx` 编解码往返、RTA/CHA/strict 多态分发、Lambda/方法引用调用边、最短路径检索、继承/引用查询及按需单方法反编译。
- **ClassFile & ObjectStream Oracle**（`crates/cli/tests/jdk_oracle.rs`）：覆盖 `.class` 解析（含 `Record`/`PermittedSubclasses`）、嵌套 WAR 遍历与 `ObjectStream` 字节级往返及修改测试。

## 许可协议

本项目基于 [MIT + No Capture License（`MITNC-1.1`）](LICENSE)（`LicenseRef-MITNC-1.1`，Source-Available）发布，详情见 [LICENSE](LICENSE)。
