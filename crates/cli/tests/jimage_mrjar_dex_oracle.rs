//! Integration oracles for JImage (`lib/modules`), JEP 238 Multi-Release JARs, `--structured`
//! export, `__caseN/` case-fold collision isolation, legacy `jsr`/`ret` subroutine inlining,
//! and pure-Rust Android DEX / APK `dex2jar` + decompilation verified with `java -Xverify:all`.

mod common;

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use jprism_container::sha256_file;
use jprism_dex::classwriter::{build_code_attr, BuiltMethod, BytecodeBuf, ClassWriter};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

fn jprism_bin() -> &'static str {
    env!("CARGO_BIN_EXE_jprism")
}

fn jimage_jdk_home() -> Option<PathBuf> {
    common::find_jimage_jdk_home()
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("jprism_integ_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn oracle_multi_release_jar_jep238_and_structured_export() {
    let work = temp_dir("mrjar");
    let v8_src = work.join("src8");
    let v17_src = work.join("src17");
    let v8_cls = work.join("cls8");
    let v17_cls = work.join("cls17");
    fs::create_dir_all(v8_src.join("mr")).unwrap();
    fs::create_dir_all(v17_src.join("mr")).unwrap();
    fs::create_dir_all(&v8_cls).unwrap();
    fs::create_dir_all(&v17_cls).unwrap();

    fs::write(
        v8_src.join("mr/Ver.java"),
        "package mr;\npublic class Ver {\n    public static void main(String[] args) { System.out.println(\"base-v8\"); }\n}\n",
    )
    .unwrap();
    fs::write(
        v17_src.join("mr/Ver.java"),
        "package mr;\npublic class Ver {\n    public static void main(String[] args) { System.out.println(\"release-v17\"); }\n}\n",
    )
    .unwrap();

    assert!(Command::new("javac")
        .args(["-d"])
        .arg(&v8_cls)
        .arg(v8_src.join("mr/Ver.java"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new("javac")
        .args(["-d"])
        .arg(&v17_cls)
        .arg(v17_src.join("mr/Ver.java"))
        .status()
        .unwrap()
        .success());

    // Build Multi-Release JAR manually
    let jar_path = work.join("mr.jar");
    {
        let mut zw = ZipWriter::new(File::create(&jar_path).unwrap());
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        zw.start_file("META-INF/MANIFEST.MF", opts).unwrap();
        zw.write_all(b"Manifest-Version: 1.0\r\nMulti-Release: true\r\n")
            .unwrap();
        zw.start_file("mr/Ver.class", opts).unwrap();
        zw.write_all(&fs::read(v8_cls.join("mr/Ver.class")).unwrap())
            .unwrap();
        zw.start_file("META-INF/versions/17/mr/Ver.class", opts)
            .unwrap();
        zw.write_all(&fs::read(v17_cls.join("mr/Ver.class")).unwrap())
            .unwrap();
        zw.start_file("config/app.properties", opts).unwrap();
        zw.write_all(b"mode=test\n").unwrap();
        zw.finish().unwrap();
    }

    // 1. Target release 11 -> must select base-v8
    let out11 = work.join("out11");
    let st = Command::new(jprism_bin())
        .args(["decompile", "--target-release", "11", "-o"])
        .arg(&out11)
        .arg(&jar_path)
        .output()
        .unwrap();
    assert!(st.status.success(), "mrjar v11 failed: {}", String::from_utf8_lossy(&st.stderr));
    let src11 = fs::read_to_string(out11.join("mr/Ver.java")).unwrap();
    assert!(src11.contains("base-v8"), "expected base-v8 in:\n{src11}");

    // 2. Target release 17 with --structured -> must select release-v17, export resources & manifest.json
    let out17 = work.join("out17");
    let st = Command::new(jprism_bin())
        .args(["decompile", "--target-release", "17", "--structured", "-o"])
        .arg(&out17)
        .arg(&jar_path)
        .output()
        .unwrap();
    assert!(st.status.success(), "mrjar v17 failed: {}", String::from_utf8_lossy(&st.stderr));
    let src17 = fs::read_to_string(out17.join("sources/mr/Ver.java")).unwrap();
    assert!(src17.contains("release-v17"), "expected release-v17 in:\n{src17}");
    assert_eq!(
        fs::read_to_string(out17.join("resources/config/app.properties")).unwrap(),
        "mode=test\n"
    );
    let manifest = fs::read_to_string(out17.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"compilation_units\": 1"), "manifest:\n{manifest}");

    // Recompile v17 output and verify byte-exact stdout under -Xverify:all
    let recomp = work.join("recomp17");
    fs::create_dir_all(&recomp).unwrap();
    assert!(Command::new("javac")
        .arg("-d")
        .arg(&recomp)
        .arg(out17.join("sources/mr/Ver.java"))
        .status()
        .unwrap()
        .success());
    let run = Command::new("java")
        .args(["-Xverify:all", "-cp"])
        .arg(&recomp)
        .arg("mr.Ver")
        .output()
        .unwrap();
    assert!(run.status.success());
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "release-v17\n");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_case_fold_collision_isolation() {
    let work = temp_dir("casefold");
    let s1 = work.join("s1");
    let s2 = work.join("s2");
    let c1 = work.join("c1");
    let c2 = work.join("c2");
    fs::create_dir_all(s1.join("obf")).unwrap();
    fs::create_dir_all(s2.join("obf")).unwrap();
    fs::create_dir_all(&c1).unwrap();
    fs::create_dir_all(&c2).unwrap();

    fs::write(
        s1.join("obf/Foo.java"),
        "package obf; public class Foo { public static int id() { return 1; } }\n",
    )
    .unwrap();
    fs::write(
        s2.join("obf/foo.java"),
        "package obf; public class foo { public static int id() { return 2; } }\n",
    )
    .unwrap();

    assert!(Command::new("javac")
        .arg("-d")
        .arg(&c1)
        .arg(s1.join("obf/Foo.java"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new("javac")
        .arg("-d")
        .arg(&c2)
        .arg(s2.join("obf/foo.java"))
        .status()
        .unwrap()
        .success());

    let jar_path = work.join("collide.jar");
    {
        let mut zw = ZipWriter::new(File::create(&jar_path).unwrap());
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
        zw.start_file("obf/Foo.class", opts).unwrap();
        zw.write_all(&fs::read(c1.join("obf/Foo.class")).unwrap())
            .unwrap();
        zw.start_file("obf/foo.class", opts).unwrap();
        zw.write_all(&fs::read(c2.join("obf/foo.class")).unwrap())
            .unwrap();
        zw.finish().unwrap();
    }

    let out = work.join("out");
    let st = Command::new(jprism_bin())
        .args(["decompile", "--structured", "-o"])
        .arg(&out)
        .arg(&jar_path)
        .output()
        .unwrap();
    assert!(st.status.success(), "casefold failed: {}", String::from_utf8_lossy(&st.stderr));

    let primary = fs::read_to_string(out.join("sources/obf/Foo.java")).unwrap();
    let collided = fs::read_to_string(out.join("sources/__case1/obf/foo.java")).unwrap();
    assert!(primary.contains("return 1;"), "primary:\n{primary}");
    assert!(collided.contains("return 2;"), "collided:\n{collided}");

    let manifest = fs::read_to_string(out.join("manifest.json")).unwrap();
    assert!(
        manifest.contains("\"case_collisions_isolated\": 1"),
        "manifest:\n{manifest}"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_jsr_ret_subroutine_inlining() {
    let work = temp_dir("jsr_ret");
    // Assemble a valid Java 5 (v49) class using legacy `jsr` (0xA8) / `ret` (0xA9) subroutine:
    //   public static int test(int x) {
    //       int acc = x;
    //       jsr sub;   // acc += 10
    //       jsr sub;   // acc += 10
    //       return acc;
    //     sub:
    //       astore 2;
    //       iinc 0, 10;
    //       ret 2;
    //   }
    let mut cw = ClassWriter::new(0x0021, "JsrOracle", Some("java/lang/Object"));
    let name_idx = cw.cp.utf8("test");
    let desc_idx = cw.cp.utf8("(I)I");

    let mut bc = BytecodeBuf::default();
    // pc 0: jsr +8 -> pc 8
    bc.u8(0xA8);
    bc.i16(8);
    // pc 3: jsr +5 -> pc 8
    bc.u8(0xA8);
    bc.i16(5);
    // pc 6: iload_0; ireturn
    bc.u8(0x1A);
    bc.u8(0xAC);
    // pc 8: astore_2; iinc 0, 10; ret 2
    bc.u8(0x4D); // astore_2
    bc.u8(0x84); // iinc
    bc.u8(0);
    bc.i8(10);
    bc.u8(0xA9); // ret
    bc.u8(2);

    let code_info = build_code_attr(4, 3, &bc.bytes, &[], &[]);
    let code_attr = cw.build_attr("Code", code_info);
    cw.methods.push(BuiltMethod {
        access_flags: 0x0009, // public static
        name_idx,
        desc_idx,
        attrs: vec![code_attr],
    });

    // Also add main() calling test(22) and printing result (42)
    let m_name = cw.cp.utf8("main");
    let m_desc = cw.cp.utf8("([Ljava/lang/String;)V");
    let out_f = cw.cp.fieldref("java/lang/System", "out", "Ljava/io/PrintStream;");
    let test_m = cw.cp.methodref("JsrOracle", "test", "(I)I");
    let println_m = cw.cp.methodref("java/io/PrintStream", "println", "(I)V");
    let mut mbc = BytecodeBuf::default();
    mbc.u8(0xB2);
    mbc.u16(out_f);
    mbc.push_int(&mut cw.cp, 22);
    mbc.u8(0xB8);
    mbc.u16(test_m);
    mbc.u8(0xB6);
    mbc.u16(println_m);
    mbc.u8(0xB1);
    let m_code = cw.build_attr("Code", build_code_attr(4, 1, &mbc.bytes, &[], &[]));
    cw.methods.push(BuiltMethod {
        access_flags: 0x0009,
        name_idx: m_name,
        desc_idx: m_desc,
        attrs: vec![m_code],
    });

    let class_bytes = cw.finish();
    let cls_dir = work.join("orig");
    fs::create_dir_all(&cls_dir).unwrap();
    fs::write(cls_dir.join("JsrOracle.class"), &class_bytes).unwrap();

    // 1. Run original jsr/ret bytecode directly under `java -Xverify:all`
    let orig_run = Command::new("java")
        .args(["-Xverify:all", "-cp"])
        .arg(&cls_dir)
        .arg("JsrOracle")
        .output()
        .unwrap();
    assert!(
        orig_run.status.success(),
        "original jsr/ret run failed: {}",
        String::from_utf8_lossy(&orig_run.stderr)
    );
    assert_eq!(String::from_utf8(orig_run.stdout).unwrap(), "42\n");

    // 2. Decompile with jprism, recompile with javac, and verify byte-exact stdout!
    let dec_file = work.join("JsrOracle.java");
    let st = Command::new(jprism_bin())
        .args(["decompile", "-o"])
        .arg(&dec_file)
        .arg(cls_dir.join("JsrOracle.class"))
        .output()
        .unwrap();
    assert!(st.status.success(), "jsr decompile failed: {}", String::from_utf8_lossy(&st.stderr));

    let recomp = work.join("recomp");
    fs::create_dir_all(&recomp).unwrap();
    let jc = Command::new("javac")
        .arg("-d")
        .arg(&recomp)
        .arg(&dec_file)
        .output()
        .unwrap();
    assert!(
        jc.status.success(),
        "jsr recompile failed:\n{}\nSource:\n{}",
        String::from_utf8_lossy(&jc.stderr),
        fs::read_to_string(&dec_file).unwrap()
    );

    let re_run = Command::new("java")
        .args(["-Xverify:all", "-cp"])
        .arg(&recomp)
        .arg("JsrOracle")
        .output()
        .unwrap();
    assert!(re_run.status.success());
    assert_eq!(String::from_utf8(re_run.stdout).unwrap(), "42\n");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_openjdk27_jimage_jimage2jar_and_decompile() {
    let Some(home) = jimage_jdk_home() else {
        return;
    };
    let modules_path = home.join("lib/modules");
    let work = temp_dir("jimage27");
    let jar1 = work.join("jlogging1.jar");
    let jar2 = work.join("jlogging2.jar");
    let dec_out = work.join("dec");

    // Deterministic jimage2jar export across two runs (identical SHA-256)
    for jar in [&jar1, &jar2] {
        let out = Command::new(jprism_bin())
            .args(["jimage2jar", "--module", "java.logging", "-o"])
            .arg(jar)
            .arg(&modules_path)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "jimage2jar failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    assert_eq!(sha256_file(&jar1).unwrap(), sha256_file(&jar2).unwrap());

    // Direct structured decompilation of JImage module
    let out = Command::new(jprism_bin())
        .args([
            "decompile",
            "--module",
            "java.logging",
            "--structured",
            "-o",
        ])
        .arg(&dec_out)
        .arg(&modules_path)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "jimage decompile failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let mod_info = fs::read_to_string(dec_out.join("sources/module-info.java")).unwrap();
    assert!(mod_info.contains("module java.logging"), "module-info:\n{mod_info}");
    assert!(dec_out.join("sources/java/util/logging/Logger.java").exists());
    let manifest = fs::read_to_string(dec_out.join("manifest.json")).unwrap();
    assert!(manifest.contains("\"stub_methods\": []"), "unexpected stubs:\n{manifest}");
    assert!(manifest.contains("\"parse_errors\": []"), "unexpected errors:\n{manifest}");

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_dex_and_apk_dex2jar_and_decompile_verify_all() {
    // Run against external DEX/APK acceptance fixtures when `JPRISM_DEX_FIXTURE_DIR` is set.
    let Some(accept_dir) = std::env::var_os("JPRISM_DEX_FIXTURE_DIR").map(PathBuf::from) else {
        return;
    };
    if !accept_dir.exists() {
        return;
    }

    let work = temp_dir("dex_accept");
    let cases = [
        (
            "arithmetic.dex",
            "drivers/ArithmeticDriver.java",
            "accept.gate.ArithmeticDriver",
            "arithmetic:-1:-1:3:7:9:7\n",
        ),
        (
            "multidex.apk",
            "drivers/MultidexDriver.java",
            "accept.gate.MultidexDriver",
            "multidex:accept.apk.Primary:accept.apk.Secondary\n",
        ),
    ];

    for (fixture, driver_rel, main_cls, expected) in cases {
        let inp = accept_dir.join(fixture);
        let driver = accept_dir.join(driver_rel);
        let jar1 = work.join(format!("{fixture}.1.jar"));
        let jar2 = work.join(format!("{fixture}.2.jar"));
        let dec = work.join(format!("{fixture}_dec"));

        // Deterministic dex2jar across two runs
        for jar in [&jar1, &jar2] {
            let st = Command::new(jprism_bin())
                .args(["dex2jar", "--strict", "-o"])
                .arg(jar)
                .arg(&inp)
                .output()
                .unwrap();
            assert!(
                st.status.success(),
                "dex2jar {fixture} failed: {}",
                String::from_utf8_lossy(&st.stderr)
            );
        }
        assert_eq!(sha256_file(&jar1).unwrap(), sha256_file(&jar2).unwrap());

        // Execute dex2jar JAR directly with driver under `java -Xverify:all`
        let drv_cls = work.join(format!("{fixture}_drv"));
        fs::create_dir_all(&drv_cls).unwrap();
        assert!(Command::new("javac")
            .arg("-cp")
            .arg(&jar1)
            .arg("-d")
            .arg(&drv_cls)
            .arg(&driver)
            .status()
            .unwrap()
            .success());
        let cp = format!("{}:{}", drv_cls.display(), jar1.display());
        let run1 = Command::new("java")
            .args(["-Xverify:all", "-cp", &cp, main_cls])
            .output()
            .unwrap();
        assert!(
            run1.status.success(),
            "dex2jar -Xverify:all failed: {}",
            String::from_utf8_lossy(&run1.stderr)
        );
        assert_eq!(String::from_utf8(run1.stdout).unwrap(), expected);

        // Direct `jprism decompile` of DEX/APK -> javac -> `java -Xverify:all`
        let st = Command::new(jprism_bin())
            .args(["decompile", "-o"])
            .arg(&dec)
            .arg(&inp)
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "decompile {fixture} failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );

        let mut java_files = Vec::new();
        collect_java_files(&dec, &mut java_files);
        java_files.push(driver);
        let recomp = work.join(format!("{fixture}_recomp"));
        fs::create_dir_all(&recomp).unwrap();
        let jc = Command::new("javac")
            .arg("-d")
            .arg(&recomp)
            .args(&java_files)
            .output()
            .unwrap();
        assert!(
            jc.status.success(),
            "recompiling decompiled {fixture} failed: {}",
            String::from_utf8_lossy(&jc.stderr)
        );
        let run2 = Command::new("java")
            .args(["-Xverify:all", "-cp"])
            .arg(&recomp)
            .arg(main_cls)
            .output()
            .unwrap();
        assert!(run2.status.success());
        assert_eq!(String::from_utf8(run2.stdout).unwrap(), expected);
    }

    let _ = fs::remove_dir_all(&work);
}

fn collect_java_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            collect_java_files(&p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("java") {
            out.push(p);
        }
    }
}

#[test]
fn oracle_dex_non_init_invokespecial_receiver_checkcast_verifies() {
    use jprism_dex::format::{
        ClassAnnotations, ClassDef, CodeItem, DexFile, DexHeader, EncodedMethod, MethodId, ProtoId,
    };
    use jprism_dex::lower::{lower_dex_file, LowerOptions};
    use jprism_dex::write_deterministic_jar;

    let work = temp_dir("dex_invokespecial_cast");
    let jar_path = work.join("special_invoke.jar");

    let base = "Ldex/spec/Base;";
    let sub = "Ldex/spec/Sub;";
    let obj = "Ljava/lang/Object;";
    let dex = DexFile {
        header: DexHeader {
            version: *b"035",
            file_size: 0,
            header_size: 112,
            endian_tag: 0x1234_5678,
            string_ids_size: 0,
            string_ids_off: 0,
            type_ids_size: 3,
            type_ids_off: 0,
            proto_ids_size: 3,
            proto_ids_off: 0,
            field_ids_size: 0,
            field_ids_off: 0,
            method_ids_size: 4,
            method_ids_off: 0,
            class_defs_size: 2,
            class_defs_off: 0,
            map_off: 0,
        },
        strings: vec![],
        types: vec![base.into(), sub.into(), obj.into()],
        protos: vec![
            ProtoId { shorty: "I".into(), return_type: "I".into(), params: vec![] },
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![base.into()] },
            ProtoId { shorty: "IL".into(), return_type: "I".into(), params: vec![obj.into()] },
        ],
        fields: vec![],
        methods: vec![
            MethodId { class_desc: base.into(), proto_idx: 0, name: "helper".into() },
            MethodId { class_desc: obj.into(), proto_idx: 0, name: "hashCode".into() },
            MethodId { class_desc: sub.into(), proto_idx: 1, name: "callWithSuper".into() },
            MethodId { class_desc: sub.into(), proto_idx: 2, name: "callSuperOnObject".into() },
        ],
        class_defs: vec![
            ClassDef {
                class_idx: 0,
                access_flags: 0x0001,
                super_idx: Some(2),
                interfaces: vec![],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![EncodedMethod {
                    method_idx: 0,
                    access_flags: 0x0001,
                    code: Some(CodeItem {
                        registers_size: 2,
                        ins_size: 1,
                        outs_size: 0,
                        insns: vec![0x0012, 0x000f],
                        tries: vec![],
                        debug_info: None,
                    }),
                }],
                static_values: vec![],
                annotations: ClassAnnotations::default(),
            },
            ClassDef {
                class_idx: 1,
                access_flags: 0x0001,
                super_idx: Some(0),
                interfaces: vec![],
                source_file: None,
                static_fields: vec![],
                instance_fields: vec![],
                direct_methods: vec![],
                virtual_methods: vec![
                    EncodedMethod {
                        method_idx: 2,
                        access_flags: 0x0001,
                        code: Some(CodeItem {
                            registers_size: 3,
                            ins_size: 2,
                            outs_size: 1,
                            insns: vec![0x106f, 0, 2, 0x000a, 0x000f],
                            tries: vec![],
                            debug_info: None,
                        }),
                    },
                    EncodedMethod {
                        method_idx: 3,
                        access_flags: 0x0001,
                        code: Some(CodeItem {
                            registers_size: 3,
                            ins_size: 2,
                            outs_size: 1,
                            insns: vec![0x106f, 1, 2, 0x000a, 0x000f],
                            tries: vec![],
                            debug_info: None,
                        }),
                    },
                ],
                static_values: vec![],
                annotations: ClassAnnotations::default(),
            },
        ],
        call_sites: vec![],
        method_handles: vec![],
    };

    let (classes, diags) = lower_dex_file(&dex, &LowerOptions { strict: true }).unwrap();
    assert!(diags.is_empty());
    write_deterministic_jar(&classes, File::create(&jar_path).unwrap()).unwrap();

    let driver = work.join("VerifySub.java");
    fs::write(
        &driver,
        "public class VerifySub {\n  public static void main(String[] args) throws Exception {\n    Class<?> c = Class.forName(\"dex.spec.Sub\");\n    System.out.println(c.getName() + \":\" + c.getDeclaredMethods().length);\n  }\n}\n",
    )
    .unwrap();
    assert!(Command::new("javac")
        .arg("-d")
        .arg(&work)
        .arg(&driver)
        .status()
        .unwrap()
        .success());

    let cp = format!("{}:{}", work.display(), jar_path.display());
    let run = Command::new("java")
        .args(["-Xverify:all", "-cp", &cp, "VerifySub"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "java -Xverify:all failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "dex.spec.Sub:2\n");

    let _ = fs::remove_dir_all(&work);
}
