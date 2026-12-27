mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use jprism_classfile::attribute::Attribute;
use jprism_classfile::bytecode::InstructionIter;
use jprism_classfile::ClassFile;
use jprism_container::{detect_bytes, walk_path, EntryKind, InputKind, WalkOptions};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "jprism_oracle_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn find_modern_javac() -> Option<PathBuf> {
    if let Some(home) = common::find_modern_jdk_home(21) {
        return Some(common::bin_exe(&home.join("bin"), "javac"));
    }
    let default_javac = PathBuf::from(format!("javac{}", std::env::consts::EXE_SUFFIX));
    if common::detect_javac_major(&default_javac).is_some_and(|m| m >= 21) {
        return Some(default_javac);
    }
    None
}

#[test]
fn jdk8_classfile_and_nested_war_oracle() {
    let work = temp_dir("jdk8_class");
    let src = work.join("Sample.java");
    fs::write(
        &src,
        r#"
import java.lang.annotation.*;
import java.util.*;

@Retention(RetentionPolicy.RUNTIME)
@interface AuditRoute {
    String value();
    String[] methods() default {"GET"};
}

@AuditRoute(value = "/api/v1/exec", methods = {"POST", "PUT"})
public class Sample<T extends Number> {
    public static final String UNICODE = "你好\0😀";
    private final List<T> items = new ArrayList<>();

    public int switches(int x) {
        int a;
        switch (x) {
            case 0: a = 10; break;
            case 1: a = 20; break;
            case 2: a = 30; break;
            default: a = -1;
        }
        switch (x) {
            case 1000: return a + 1;
            case 999999: return a + 2;
            default: return a;
        }
    }

    public Runnable makeLambda(String prefix) {
        return () -> System.out.println(prefix + UNICODE);
    }

    public static class Inner {
        public int val() { return 42; }
    }
}
"#,
    )
    .unwrap();

    let status = Command::new("javac")
        .arg("-g")
        .arg("-d")
        .arg(&work)
        .arg(&src)
        .status()
        .expect("javac should be available");
    assert!(status.success(), "javac failed");

    // Verify all compiled .class files parse cleanly and every bytecode instruction decodes.
    let mut class_count = 0usize;
    for entry in fs::read_dir(&work).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) != Some("class") {
            continue;
        }
        class_count += 1;
        let bytes = fs::read(&p).unwrap();
        assert_eq!(detect_bytes(&bytes, None), InputKind::Class);
        let cf = ClassFile::parse(&bytes).unwrap();
        let info = cf.info();
        if info.class_name == "Sample" {
            assert!(info.annotations.iter().any(|a| a == "@AuditRoute"));
            assert!(info.signature.is_some());
            assert_eq!(info.source_file.as_deref(), Some("Sample.java"));
            assert!(info.methods.iter().any(|m| m.name == "switches"));
            assert!(info.methods.iter().any(|m| m.name == "makeLambda"));
            // Verify Unicode + embedded NUL + surrogate pair constant decoded properly.
            let found_unicode = cf.constant_pool.entries().iter().any(|e| match e {
                jprism_classfile::cp::CpEntry::Utf8(s) => s.decode() == "你好\0😀",
                _ => false,
            });
            assert!(found_unicode, "expected MUTF-8 string constant in pool");
        }
        for m in &cf.methods {
            for attr in &m.attributes {
                if let Attribute::Code(code) = attr {
                    let mut iter = InstructionIter::new(code.code);
                    let mut insns = 0usize;
                    while let Some(_insn) = iter.next_instruction().unwrap() {
                        insns += 1;
                    }
                    assert!(insns > 0);
                }
            }
        }
    }
    assert!(class_count >= 3, "expected Sample, Inner, AuditRoute");

    // Pack inner.jar inside app.war (and rename without extension!) to verify magic detection & nested walk.
    let inner_jar = work.join("inner.jar");
    let st = Command::new("jar")
        .arg("cf")
        .arg(&inner_jar)
        .arg("-C")
        .arg(&work)
        .arg("Sample$Inner.class")
        .status()
        .unwrap();
    assert!(st.success());

    let war_dir = work.join("war_stage");
    fs::create_dir_all(war_dir.join("WEB-INF/lib")).unwrap();
    fs::create_dir_all(war_dir.join("WEB-INF/classes")).unwrap();
    fs::copy(work.join("Sample.class"), war_dir.join("WEB-INF/classes/Sample.class")).unwrap();
    fs::copy(&inner_jar, war_dir.join("WEB-INF/lib/inner.jar")).unwrap();
    fs::write(war_dir.join("WEB-INF/web.xml"), "<web-app/>").unwrap();

    let disguised_war = work.join("renamed_artifact_no_ext");
    let st = Command::new("jar")
        .arg("cf")
        .arg(&disguised_war)
        .arg("-C")
        .arg(&war_dir)
        .arg(".")
        .status()
        .unwrap();
    assert!(st.success());

    let mut seen_classes = Vec::new();
    let mut seen_nested = Vec::new();
    let kind = walk_path(&disguised_war, &WalkOptions::default(), |e| {
        match e.kind {
            EntryKind::Class => {
                let cf = ClassFile::parse(&e.data).unwrap();
                seen_classes.push((e.virtual_path, cf.this_class_name().unwrap().into_owned()));
            }
            EntryKind::NestedArchive => seen_nested.push(e.virtual_path),
            EntryKind::Resource => {}
        }
        Ok(())
    })
    .unwrap();

    assert_eq!(kind, InputKind::War);
    assert_eq!(seen_nested, vec!["WEB-INF/lib/inner.jar"]);
    assert!(seen_classes.iter().any(|(_, c)| c == "Sample"));
    assert!(seen_classes
        .iter()
        .any(|(vp, c)| vp == "WEB-INF/lib/inner.jar!/Sample$Inner.class" && c == "Sample$Inner"));

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn jdk27_modern_classfile_record_and_sealed_oracle() {
    let Some(javac) = find_modern_javac() else {
        return;
    };
    let work = temp_dir("jdk27_class");
    let src = work.join("Modern.java");
    fs::write(
        &src,
        r#"
public sealed interface Modern permits Modern.Leaf {
    record Leaf(String name, int count) implements Modern {}
}
"#,
    )
    .unwrap();

    let st = Command::new(&javac)
        .arg("-d")
        .arg(&work)
        .arg(&src)
        .status()
        .unwrap();
    assert!(st.success());

    let modern_bytes = fs::read(work.join("Modern.class")).unwrap();
    let modern_cf = ClassFile::parse(&modern_bytes).unwrap();
    assert!(modern_cf.major_version >= 65);
    assert!(modern_cf
        .attributes
        .iter()
        .any(|a| matches!(a, Attribute::PermittedSubclasses(v) if v.len() == 1)));

    let leaf_bytes = fs::read(work.join("Modern$Leaf.class")).unwrap();
    let leaf_cf = ClassFile::parse(&leaf_bytes).unwrap();
    assert!(leaf_cf
        .attributes
        .iter()
        .any(|a| matches!(a, Attribute::Record(v) if v.len() == 2)));

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn jdk_objectstream_byte_exact_roundtrip_and_mutation_oracle() {
    let work = temp_dir("jdk_serial");
    let src = work.join("SerialOracle.java");
    fs::write(
        &src,
        r#"
import java.io.*;
import java.lang.reflect.*;
import java.util.*;

public class SerialOracle {
    enum Color { RED, GREEN, BLUE }

    static class Node implements Serializable {
        private static final long serialVersionUID = 0x1122334455667788L;
        String label;
        Node next;
        double[] specials;
        byte[] raw;
        Color color;
    }

    static class ExtBox implements Externalizable {
        private static final long serialVersionUID = 99L;
        String payload;
        public ExtBox() {}
        public ExtBox(String p) { this.payload = p; }
        public void writeExternal(ObjectOutput out) throws IOException {
            out.writeUTF(payload);
            out.write(new byte[300]); // triggers TC_BLOCKDATALONG when flushed in large block
        }
        public void readExternal(ObjectInput in) throws IOException {
            payload = in.readUTF();
            byte[] buf = new byte[300];
            in.readFully(buf);
        }
    }

    static class DummyHandler implements InvocationHandler, Serializable {
        private static final long serialVersionUID = 7L;
        String tag = "proxy-tag";
        public Object invoke(Object proxy, Method m, Object[] args) { return null; }
    }

    static void dump(File dir, String name, Object obj) throws Exception {
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(new File(dir, name)))) {
            oos.writeObject(obj);
        }
    }

    public static void main(String[] args) throws Exception {
        if ("verify".equals(args[0])) {
            try (ObjectInputStream ois = new ObjectInputStream(new FileInputStream(args[1]))) {
                Object o = ois.readObject();
                System.out.println(o.toString());
            }
            return;
        }

        File outDir = new File(args[0]);

        // 1. Simple string
        dump(outDir, "string.bin", "hello-jprism");

        // 2. TC_LONGSTRING (> 65535 bytes)
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 70000; i++) sb.append('A');
        dump(outDir, "longstring.bin", sb.toString());

        // 3. HashMap (SC_WRITE_METHOD + TC_BLOCKDATA + references)
        HashMap<String, Object> map = new HashMap<>();
        map.put("k1", "v1");
        map.put("k2", 12345);
        map.put("k3", "v1"); // repeated string -> TC_REFERENCE
        dump(outDir, "hashmap.bin", map);

        // 4. Cyclic object + primitive arrays + NaN/Inf/-0.0 + Enum + lone surrogate
        Node n1 = new Node();
        n1.label = "root-\uD800-surrogate";
        n1.next = n1; // cycle!
        n1.specials = new double[] { Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, -0.0, 3.14159 };
        n1.raw = new byte[] { 0x00, 0x01, (byte) 0xFF, 0x7F };
        n1.color = Color.BLUE;
        dump(outDir, "cyclic_node.bin", n1);

        // 5. Dynamic Proxy (TC_PROXYCLASSDESC)
        Object proxy = Proxy.newProxyInstance(
            SerialOracle.class.getClassLoader(),
            new Class<?>[] { Runnable.class, Comparable.class },
            new DummyHandler()
        );
        dump(outDir, "proxy.bin", proxy);

        // 6. Externalizable with block data
        dump(outDir, "externalizable.bin", new ExtBox("ext-data"));

        // 7. Large TC_BLOCKDATALONG (> 1024 bytes raw stream write)
        try (ObjectOutputStream oos = new ObjectOutputStream(new FileOutputStream(new File(outDir, "blockdatalong.bin")))) {
            byte[] big = new byte[4096];
            Arrays.fill(big, (byte) 0x5A);
            oos.write(big);
        }
    }
}
"#,
    )
    .unwrap();

    let st = Command::new("javac")
        .arg("-d")
        .arg(&work)
        .arg(&src)
        .status()
        .unwrap();
    assert!(st.success(), "javac SerialOracle failed");

    let st = Command::new("java")
        .arg("-cp")
        .arg(&work)
        .arg("SerialOracle")
        .arg(&work)
        .status()
        .unwrap();
    assert!(st.success(), "java SerialOracle generation failed");

    let cases = [
        "string.bin",
        "longstring.bin",
        "hashmap.bin",
        "cyclic_node.bin",
        "proxy.bin",
        "externalizable.bin",
        "blockdatalong.bin",
    ];

    for case in cases {
        let path = work.join(case);
        let original = fs::read(&path).unwrap();
        assert_eq!(detect_bytes(&original, None), InputKind::ObjectStream);

        let json = jprism_serial::to_json_pretty(&original)
            .unwrap_or_else(|e| panic!("decode failed for {case}: {e}"));
        let reencoded = jprism_serial::from_json(&json)
            .unwrap_or_else(|e| panic!("encode failed for {case}: {e}"));

        assert_eq!(
            reencoded, original,
            "byte-exact roundtrip mismatch on {case} (orig={}B, reenc={}B)",
            original.len(),
            reencoded.len()
        );
    }

    // Mutation test: edit string inside JSON, re-encode, and verify real JVM deserializes it!
    let orig_str = fs::read(work.join("string.bin")).unwrap();
    let json = jprism_serial::to_json_pretty(&orig_str).unwrap();
    let mutated_json = json.replace("hello-jprism", "pwned-by-jprism-mutated-length");
    let mutated_bytes = jprism_serial::from_json(&mutated_json).unwrap();
    let mutated_path = work.join("mutated.bin");
    fs::write(&mutated_path, &mutated_bytes).unwrap();

    let out = Command::new("java")
        .arg("-cp")
        .arg(&work)
        .arg("SerialOracle")
        .arg("verify")
        .arg(&mutated_path)
        .output()
        .unwrap();
    assert!(out.status.success(), "JVM rejected mutated stream");
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "pwned-by-jprism-mutated-length"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cli_serial_hex_and_base64_pipe_roundtrip() {
    let bin = env!("CARGO_BIN_EXE_jprism");
    // aced0005 74 0005 68656c6c6f ("hello")
    let hex_in = "aced000574000568656c6c6f";

    let mut child = Command::new(bin)
        .args(["serial", "tojson", "--hex", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    use std::io::Write;
    child.stdin.as_mut().unwrap().write_all(hex_in.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let json = String::from_utf8(out.stdout).unwrap();
    assert!(json.contains("\"hello\""));

    // Roundtrip back to hex via fromjson
    let mut child2 = Command::new(bin)
        .args(["serial", "fromjson", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child2.stdin.as_mut().unwrap().write_all(json.as_bytes()).unwrap();
    let out2 = child2.wait_with_output().unwrap();
    assert!(out2.status.success());
    assert_eq!(String::from_utf8(out2.stdout).unwrap().trim(), hex_in);
}
