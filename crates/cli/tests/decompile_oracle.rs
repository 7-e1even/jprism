mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use jprism_classfile::ClassFile;
use jprism_decompiler::{decompile_bundle, DecompileOptions};

struct JdkToolchain {
    name: &'static str,
    javac: PathBuf,
    java: PathBuf,
    is_modern: bool,
}

fn available_toolchains() -> Vec<JdkToolchain> {
    let mut out = Vec::new();
    let default_javac = PathBuf::from(format!("javac{}", std::env::consts::EXE_SUFFIX));
    let default_java = PathBuf::from(format!("java{}", std::env::consts::EXE_SUFFIX));
    let mut default_major = None;
    if let Some(major) = common::detect_javac_major(&default_javac) {
        default_major = Some(major);
        out.push(JdkToolchain {
            name: "default-jdk",
            javac: default_javac,
            java: default_java,
            is_modern: major >= 21,
        });
    }
    // Also discover a separate modern JDK (21+) if installed (e.g. when PATH defaults to JDK 8).
    if let Some(home) = common::find_modern_jdk_home(21) {
        let bin = home.join("bin");
        let javac = common::bin_exe(&bin, "javac");
        let java = common::bin_exe(&bin, "java");
        let modern_major = common::detect_javac_major(&javac);
        if modern_major != default_major {
            out.push(JdkToolchain {
                name: "modern-jdk",
                javac,
                java,
                is_modern: true,
            });
        }
    }
    assert!(
        !out.is_empty(),
        "at least one JDK toolchain (javac + java) is required for differential oracle tests"
    );
    out
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "jprism_decomp_oracle_{}_{}_{}",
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

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_files_with_ext(&p, ext, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(p);
        }
    }
}

/// Core Differential Oracle harness:
/// 1. `javac` compiles original Java source(s)
/// 2. `java -Xverify:all` runs `main_class` and captures exact stdout bytes
/// 3. `jprism-decompiler` decompiles all compiled `.class` files into Java source(s)
/// 4. `javac` recompiles the decompiled Java source(s)
/// 5. `java -Xverify:all` runs the recompiled `main_class` and asserts byte-for-byte stdout equality!
fn run_differential_oracle(
    tag: &str,
    tc: &JdkToolchain,
    javac_flags: &[&str],
    sources: &[(&str, &str)],
    main_class: &str,
) {
    let work = temp_dir(&format!("{}_{}", tag, tc.name));
    let orig_src_dir = work.join("orig_src");
    let orig_cls_dir = work.join("orig_cls");
    let decomp_src_dir = work.join("decomp_src");
    let recomp_cls_dir = work.join("recomp_cls");
    fs::create_dir_all(&orig_src_dir).unwrap();
    fs::create_dir_all(&orig_cls_dir).unwrap();
    fs::create_dir_all(&decomp_src_dir).unwrap();
    fs::create_dir_all(&recomp_cls_dir).unwrap();

    // 1. Write & compile original sources
    let mut orig_java_files = Vec::new();
    for (rel, code) in sources {
        let p = orig_src_dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, code).unwrap();
        orig_java_files.push(p);
    }

    let c1 = Command::new(&tc.javac)
        .arg("-encoding")
        .arg("UTF-8")
        .args(javac_flags)
        .arg("-d")
        .arg(&orig_cls_dir)
        .args(&orig_java_files)
        .output()
        .expect("failed to execute javac");
    assert!(
        c1.status.success(),
        "[{} / {}] original javac failed:\nstdout:\n{}\nstderr:\n{}",
        tag,
        tc.name,
        String::from_utf8_lossy(&c1.stdout),
        String::from_utf8_lossy(&c1.stderr)
    );

    // 2. Execute original bytecode with -Xverify:all
    let r1 = Command::new(&tc.java)
        .arg("-Xverify:all")
        .arg("-cp")
        .arg(&orig_cls_dir)
        .arg(main_class)
        .output()
        .expect("failed to execute java");
    assert!(
        r1.status.success(),
        "[{} / {}] original java failed:\nstderr:\n{}",
        tag,
        tc.name,
        String::from_utf8_lossy(&r1.stderr)
    );

    // 3. Parse all compiled .class files and decompile via jprism-decompiler
    let mut class_paths = Vec::new();
    collect_files_with_ext(&orig_cls_dir, "class", &mut class_paths);
    assert!(!class_paths.is_empty(), "no .class files compiled");

    let raw_bytes: Vec<Vec<u8>> = class_paths
        .iter()
        .map(|p| fs::read(p).unwrap())
        .collect();
    let parsed: Vec<ClassFile<'_>> = raw_bytes
        .iter()
        .map(|b| ClassFile::parse(b).expect("ClassFile::parse failed"))
        .collect();

    let bundles = decompile_bundle(&parsed, &DecompileOptions::default())
        .unwrap_or_else(|e| panic!("[{} / {}] decompile_bundle failed: {e}", tag, tc.name));

    let mut decomp_java_files = Vec::new();
    let mut all_decompiled_dump = String::new();
    for (internal_name, java_src) in &bundles {
        let p = decomp_src_dir.join(format!("{internal_name}.java"));
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, java_src).unwrap();
        decomp_java_files.push(p);
        all_decompiled_dump.push_str(&format!("// === {internal_name}.java ===\n{java_src}\n"));
    }

    // 4. Recompile decompiled sources with the same JDK
    let c2 = Command::new(&tc.javac)
        .arg("-encoding")
        .arg("UTF-8")
        .arg("-d")
        .arg(&recomp_cls_dir)
        .args(&decomp_java_files)
        .output()
        .expect("failed to execute javac for recompilation");
    assert!(
        c2.status.success(),
        "[{} / {}] RECOMPILE javac failed!\nstderr:\n{}\n--- DECOMPILED SOURCE ---\n{}",
        tag,
        tc.name,
        String::from_utf8_lossy(&c2.stderr),
        all_decompiled_dump
    );

    // 5. Execute recompiled bytecode with -Xverify:all and compare stdout byte-for-byte!
    let r2 = Command::new(&tc.java)
        .arg("-Xverify:all")
        .arg("-cp")
        .arg(&recomp_cls_dir)
        .arg(main_class)
        .output()
        .expect("failed to execute recompiled java");
    assert!(
        r2.status.success(),
        "[{} / {}] RECOMPILED java -Xverify:all failed!\nstderr:\n{}\n--- DECOMPILED SOURCE ---\n{}",
        tag,
        tc.name,
        String::from_utf8_lossy(&r2.stderr),
        all_decompiled_dump
    );

    assert_eq!(
        r2.stdout,
        r1.stdout,
        "[{} / {}] STDOUT BYTE MISMATCH!\n--- EXPECTED ---\n{}\n--- ACTUAL ---\n{}\n--- DECOMPILED SOURCE ---\n{}",
        tag,
        tc.name,
        String::from_utf8_lossy(&r1.stdout),
        String::from_utf8_lossy(&r2.stdout),
        all_decompiled_dump
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_real_world_try_with_resources_string_switch_annotations_and_wide_ops() {
    let src = r#"
import java.lang.annotation.*;

@Retention(RetentionPolicy.RUNTIME)
@interface Route {
    String value();
    String[] methods() default {"GET"};
}

@Route(value = "/api/v2/items", methods = {"POST", "DELETE"})
public class RealWorldOracle {
    private int x;

    public RealWorldOracle(int x) {
        this.x = x;
    }

    static class TrackedResource implements AutoCloseable {
        final String name;
        final boolean failClose;
        TrackedResource(String name, boolean failClose) {
            this.name = name;
            this.failClose = failClose;
            System.out.println("open:" + name);
        }
        public void close() {
            System.out.println("close:" + name);
            if (failClose) {
                throw new IllegalStateException("close-err:" + name);
            }
        }
    }

    static String tryWithResources(boolean bodyFail, boolean closeFail) {
        try (TrackedResource r = new TrackedResource("res", closeFail)) {
            if (bodyFail) {
                throw new IllegalArgumentException("body-err");
            }
            return "ok:" + r.name;
        } catch (Exception e) {
            return "caught:" + e.getMessage() + ":sup=" + e.getSuppressed().length;
        }
    }

    static int switchOnString(String s) {
        switch (s) {
            case "alpha": return 1;
            case "beta": return 2;
            case "gamma":
            case "delta": return 34;
            default: return -1;
        }
    }

    static long wideStackOps(long[] arr, int idx, double d) {
        arr[idx] += 100L;
        double[] darr = new double[] { d, d * 2.0 };
        darr[0] += 0.5;
        return arr[idx] + (long) (darr[0] * 10.0) + (long) (darr[1] * 10.0);
    }

    static String varargsJoin(String sep, String... items) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < items.length; i++) {
            if (i > 0) sb.append(sep);
            sb.append(items[i]);
        }
        return sb.toString();
    }

    static String multiCatch(int mode) {
        try {
            if (mode == 1) throw new IllegalArgumentException("iae");
            if (mode == 2) throw new IllegalStateException("ise");
            return "none";
        } catch (IllegalArgumentException | IllegalStateException e) {
            return "mc:" + e.getMessage();
        }
    }

    public static void main(String[] args) {
        Route r = RealWorldOracle.class.getAnnotation(Route.class);
        System.out.println("ann=" + r.value() + ":" + String.join(",", r.methods()));
        System.out.println("field=" + new RealWorldOracle(77).x);
        System.out.println("twr1=" + tryWithResources(false, false));
        System.out.println("twr2=" + tryWithResources(true, false));
        System.out.println("twr3=" + tryWithResources(true, true));
        System.out.println("twr4=" + tryWithResources(false, true));
        System.out.println("sw=" + switchOnString("alpha") + "," + switchOnString("beta") + "," + switchOnString("gamma") + "," + switchOnString("delta") + "," + switchOnString("z"));
        System.out.println("wide=" + wideStackOps(new long[] { 5L, 6L }, 1, 1.5));
        System.out.println("va=" + varargsJoin("-", "a", "b", "c"));
        System.out.println("mc=" + multiCatch(0) + "," + multiCatch(1) + "," + multiCatch(2));
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle(
            "realworld",
            &tc,
            &["-g"],
            &[("RealWorldOracle.java", src)],
            "RealWorldOracle",
        );
    }
}


#[test]
fn oracle_arithmetic_types_casts_arrays_and_ieee754() {
    let src = r#"
public class ArithOracle {
    static int counter = 0;

    static int step(String tag, int v) {
        counter++;
        System.out.println("step:" + tag + ":" + counter + ":" + v);
        return v;
    }

    static boolean cmpNan(double a, double b) {
        System.out.println((a < b) + "," + (a <= b) + "," + (a > b) + "," + (a >= b) + "," + (a == b) + "," + (a != b));
        System.out.println((!(a < b)) + "," + (!(a <= b)) + "," + (!(a > b)) + "," + (!(a >= b)));
        if (a < b) return true;
        if (a >= b) return false;
        return a != b;
    }

    static int evalOrder() {
        int a = step("A", 3);
        int b = step("B", 7);
        int r1 = b * 10 + a;
        int r2 = step("C", 2) + step("D", 5) * step("E", 4);
        int[] arr = new int[] { 10, 20, 30 };
        arr[step("IDX", 1)] += step("VAL", 5);
        return r1 + r2 + arr[0] + arr[1] + arr[2];
    }

    static void primitivesAndCasts() {
        byte b = (byte) 200;
        short s = (short) -30000;
        char c = 'Z';
        int i = Integer.MIN_VALUE;
        long l = Long.MIN_VALUE;
        float f = -0.0f;
        double d = -0.0d;
        System.out.println("b=" + b + " s=" + s + " c=" + c + " i=" + i + " l=" + l);
        System.out.println("f=" + Float.floatToRawIntBits(f) + " d=" + Double.doubleToRawLongBits(d));
        System.out.println("inf=" + Double.POSITIVE_INFINITY + "," + Double.NEGATIVE_INFINITY + "," + Double.NaN);
        System.out.println("shifts=" + (i >>> 1) + "," + (i >> 1) + "," + (l >>> 1) + "," + (~0xF0F0));
        System.out.println("narrow=" + ((byte) (b + 1)) + "," + ((char) (c + 1)) + "," + ((short) (s - 1)));
        System.out.println("concat=" + ("" + 1 + 2) + "," + ("v=" + (1 + 2)) + "," + "你好\0😀");
    }

    static void arrays() {
        boolean[] flags = new boolean[] { true, false, true };
        flags[1] = !flags[2];
        byte[] bs = new byte[] { 1, -2, 127 };
        int[][] mat = new int[2][3];
        for (int r = 0; r < mat.length; r++) {
            for (int col = 0; col < mat[r].length; col++) {
                mat[r][col] = r * 10 + col;
            }
        }
        System.out.println(flags[0] + "," + flags[1] + "," + flags[2] + "," + bs[1] + "," + mat[1][2]);
    }

    public static void main(String[] args) {
        System.out.println("eval=" + evalOrder());
        System.out.println("nan1=" + cmpNan(Double.NaN, 1.0));
        System.out.println("nan2=" + cmpNan(1.0, Double.NaN));
        System.out.println("nan3=" + cmpNan(1.0, 2.0));
        System.out.println("nan4=" + cmpNan(2.0, 2.0));
        primitivesAndCasts();
        arrays();
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle("arith_g", &tc, &["-g"], &[("ArithOracle.java", src)], "ArithOracle");
        run_differential_oracle("arith_nog", &tc, &["-g:none"], &[("ArithOracle.java", src)], "ArithOracle");
    }
}

#[test]
fn oracle_control_flow_loops_switch_and_short_circuit() {
    let src = r#"
public class ControlFlowOracle {
    static boolean sideEffect(String tag, boolean res) {
        System.out.print("[" + tag + "=" + res + "]");
        return res;
    }

    static int fib(int n) {
        int a = 0;
        int b = 1;
        for (int i = 0; i < n; i++) {
            int next = a + b;
            a = b;
            b = next;
        }
        return a;
    }

    static String rotate3(int n) {
        int a = 1, b = 2, c = 3;
        int k = 0;
        do {
            int t = a;
            a = b;
            b = c;
            c = t;
            k++;
        } while (k < n);
        return a + "," + b + "," + c;
    }

    static int labeledLoops() {
        int sum = 0;
        outer:
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                if (j == 2) continue;
                if (i == 3 && j == 4) continue outer;
                if (i == 5 && j == 1) break outer;
                sum += i * 10 + j;
            }
        }
        return sum;
    }

    static int switches(int x) {
        int acc = 0;
        // tableswitch with fallthrough + multi-case
        switch (x) {
            case 0:
            case 1:
                acc += 10;
                break;
            case 2:
                acc += 20;
                // intentional fallthrough!
            case 3:
                acc += 3;
                break;
            case 5:
                acc += 50;
                break;
            default:
                acc -= 1;
                break;
        }
        // lookupswitch
        switch (x * 1000) {
            case 1000: return acc + 100;
            case 3000: return acc + 300;
            case 999000: return acc + 999;
            default: return acc;
        }
    }

    static void shortCircuitAndTernary(int x, int y) {
        if (sideEffect("A", x > 0) && sideEffect("B", y > 0)) {
            System.out.print(":AND_T ");
        } else {
            System.out.print(":AND_F ");
        }
        if (sideEffect("C", x > 0) || sideEffect("D", y > 0)) {
            System.out.print(":OR_T ");
        } else {
            System.out.print(":OR_F ");
        }
        boolean b = (x > 0 && y < 10) || (x == -5);
        int tern = b ? (x + 100) : (y - 100);
        System.out.println("b=" + b + " t=" + tern);
    }

    static String slotReuse(int n) {
        int r = 0;
        {
            int x = n * 2;
            r += x;
        }
        {
            String s = "val=" + r;
            return s + "!";
        }
    }

    public static void main(String[] args) {
        System.out.println("fib=" + fib(0) + "," + fib(1) + "," + fib(10));
        System.out.println("rot=" + rotate3(1) + ";" + rotate3(2) + ";" + rotate3(4));
        System.out.println("labeled=" + labeledLoops());
        for (int i = -1; i <= 6; i++) {
            System.out.println("sw(" + i + ")=" + switches(i));
        }
        shortCircuitAndTernary(1, 2);
        shortCircuitAndTernary(0, 2);
        shortCircuitAndTernary(1, 0);
        shortCircuitAndTernary(-5, 0);
        System.out.println(slotReuse(21));
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle("cfg_g", &tc, &["-g"], &[("ControlFlowOracle.java", src)], "ControlFlowOracle");
        run_differential_oracle("cfg_nog", &tc, &["-g:none"], &[("ControlFlowOracle.java", src)], "ControlFlowOracle");
    }
}

#[test]
fn oracle_exceptions_try_catch_finally_and_synchronized() {
    let src = r#"
import java.io.IOException;

public class ExceptionOracle {
    static final Object LOCK = new Object();
    static int shared = 0;

    static void maybeThrow(int mode) throws IOException {
        if (mode == 1) throw new IllegalArgumentException("bad-arg");
        if (mode == 2) throw new IOException("io-boom");
        if (mode == 3) {
            int z = 1 / 0;
            System.out.println(z);
        }
    }

    static String tryVarMutation(int mode) {
        int stage = 0;
        try {
            stage = 1;
            maybeThrow(mode);
            stage = 2;
            if (mode == 4) {
                throw new IllegalStateException("after-stage-2");
            }
            stage = 3;
        } catch (IllegalArgumentException e) {
            return "IAE:" + stage + ":" + e.getMessage();
        } catch (IOException e) {
            return "IOE:" + stage + ":" + e.getMessage();
        } catch (RuntimeException e) {
            return "RE:" + stage + ":" + e.getClass().getSimpleName();
        }
        return "OK:" + stage;
    }

    static String tryWithFinally(int mode) {
        StringBuilder sb = new StringBuilder();
        try {
            sb.append("T");
            if (mode == 1) {
                sb.append("R");
                return sb.toString();
            }
            if (mode == 2) {
                throw new RuntimeException("boom");
            }
            sb.append("N");
        } catch (RuntimeException e) {
            sb.append("C");
        } finally {
            sb.append("F");
        }
        sb.append("A");
        return sb.toString();
    }

    static int nestedTry(int mode) {
        int x = 10;
        try {
            try {
                if (mode == 1) throw new IllegalArgumentException();
                if (mode == 2) throw new IOException();
                x += 5;
            } catch (IllegalArgumentException e) {
                x += 100;
            }
        } catch (IOException e) {
            x += 1000;
        }
        return x;
    }

    static int syncTest(boolean fail) {
        synchronized (LOCK) {
            shared += 7;
            if (fail) {
                throw new IllegalStateException("sync-fail");
            }
            return shared;
        }
    }

    public static void main(String[] args) {
        for (int m = 0; m <= 4; m++) {
            System.out.println("mut(" + m + ")=" + tryVarMutation(m));
        }
        for (int m = 0; m <= 2; m++) {
            System.out.println("fin(" + m + ")=" + tryWithFinally(m));
        }
        for (int m = 0; m <= 2; m++) {
            System.out.println("nest(" + m + ")=" + nestedTry(m));
        }
        System.out.println("sync1=" + syncTest(false));
        try {
            syncTest(true);
        } catch (IllegalStateException e) {
            System.out.println("sync2=" + e.getMessage() + ":" + shared);
        }
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle("exc_g", &tc, &["-g"], &[("ExceptionOracle.java", src)], "ExceptionOracle");
        run_differential_oracle("exc_nog", &tc, &["-g:none"], &[("ExceptionOracle.java", src)], "ExceptionOracle");
    }
}

#[test]
fn oracle_oop_inheritance_enums_inner_classes_and_lambdas() {
    let src = r##"
package demo.oop;

import java.util.function.Function;
import java.util.function.IntBinaryOperator;

public class OopOracle {
    public static final String CONST_TAG = "v1";
    static int initOrder;

    static {
        initOrder = 100;
    }

    public enum Op {
        ADD("+", 1),
        SUB("-", -1);

        private final String sym;
        private final int sign;
        Op(String sym, int sign) {
            this.sym = sym;
            this.sign = sign;
        }
        public String sym() { return sym; }
        public int apply(int a, int b) { return a + sign * b; }
    }

    public enum SimpleColor {
        RED, GREEN, BLUE
    }

    public interface Greeter {
        String greet(String name);
        default String loudGreet(String name) {
            return greet(name).toUpperCase();
        }
        static String prefix() {
            return "HI:";
        }
    }

    public static class Base implements Greeter {
        protected final int baseVal;
        public Base() {
            this(42);
        }
        public Base(int v) {
            this.baseVal = v;
        }
        public String greet(String name) {
            return Greeter.prefix() + name + "#" + baseVal;
        }
    }

    public static class Derived extends Base {
        private final String extra;
        public Derived(int v, String extra) {
            super(v + 1);
            this.extra = extra;
        }
        public String greet(String name) {
            return super.greet(name) + "/" + extra;
        }
    }

    static String pick(String s) {
        return "str:" + s;
    }

    static String pick(Integer i) {
        return "int:" + i;
    }

    static int runLambda(int base, int x, int y) {
        IntBinaryOperator op = (a, b) -> a * base + b;
        Function<String, Integer> lenFn = String::length;
        return op.applyAsInt(x, y) + lenFn.apply("jprism");
    }

    public static void main(String[] args) {
        Base b1 = new Base();
        Derived d1 = new Derived(9, "ok");
        System.out.println(CONST_TAG + ":" + initOrder);
        System.out.println(b1.greet("a") + "|" + d1.loudGreet("b"));
        System.out.println("inst=" + (d1 instanceof Base) + "," + (b1 instanceof Derived));
        System.out.println(pick((String) null) + "|" + pick((Integer) null));
        System.out.println("color=" + SimpleColor.GREEN + ":" + SimpleColor.values().length + ":" + Op.ADD.sym() + Op.ADD.apply(8, 3) + ":" + Op.SUB.apply(8, 3));
        System.out.println("lam=" + runLambda(10, 3, 4));
    }
}
"##;

    for tc in available_toolchains() {
        run_differential_oracle(
            "oop",
            &tc,
            &["-g"],
            &[("demo/oop/OopOracle.java", src)],
            "demo.oop.OopOracle",
        );
    }
}

#[test]
fn oracle_jdk27_records_sealed_and_string_concat() {
    let Some(tc) = available_toolchains()
        .into_iter()
        .find(|t| t.is_modern)
    else {
        return;
    };

    let src = r#"
package modern;

public sealed interface Shape permits Shape.Circle, Shape.Rect {
    double area();

    record Circle(double r) implements Shape {
        public double area() {
            return 3.0 * r * r;
        }
    }

    record Rect(double w, double h) implements Shape {
        public double area() {
            return w * h;
        }
    }

    static String describe(Shape s) {
        if (s instanceof Circle) {
            Circle c = (Circle) s;
            return "circle(" + c.r() + ")=" + c.area() + " eq=" + c.equals(new Circle(c.r()));
        } else {
            Rect rc = (Rect) s;
            return "rect(" + rc.w() + "x" + rc.h() + ")=" + rc.area() + " str=" + rc.toString();
        }
    }

    static void main(String[] args) {
        Shape c = new Circle(2.0);
        Shape r = new Rect(3.0, 4.0);
        System.out.println(describe(c));
        System.out.println(describe(r));
    }
}
"#;

    run_differential_oracle(
        "jdk27_modern",
        &tc,
        &["-g"],
        &[("modern/Shape.java", src)],
        "modern.Shape",
    );
}

#[test]
fn oracle_cli_decompile_single_class_and_jar() {
    let bin = env!("CARGO_BIN_EXE_jprism");
    let work = temp_dir("cli_decompile");
    let orig_src = work.join("orig");
    let orig_cls = work.join("cls");
    let out_jar_decomp = work.join("jar_decomp");
    let recomp_cls = work.join("recomp");
    fs::create_dir_all(orig_src.join("pkg")).unwrap();
    fs::create_dir_all(&orig_cls).unwrap();
    fs::create_dir_all(&recomp_cls).unwrap();

    fs::write(
        orig_src.join("pkg/CliApp.java"),
        r#"
package pkg;

public class CliApp {
    public static class Pair {
        public final int a;
        public final int b;
        public Pair(int a, int b) {
            this.a = a;
            this.b = b;
        }
        public int sum() {
            return a + b;
        }
    }

    public static void main(String[] args) {
        Pair p = new Pair(17, 25);
        System.out.println("sum=" + p.sum());
    }
}
"#,
    )
    .unwrap();

    // Compile original
    let st = Command::new("javac")
        .arg("-d")
        .arg(&orig_cls)
        .arg(orig_src.join("pkg/CliApp.java"))
        .status()
        .unwrap();
    assert!(st.success());

    // Capture expected output
    let orig_out = Command::new("java")
        .arg("-Xverify:all")
        .arg("-cp")
        .arg(&orig_cls)
        .arg("pkg.CliApp")
        .output()
        .unwrap();
    assert!(orig_out.status.success());

    // Test 1: `jprism decompile <single.class>` prints valid Java to stdout
    let single_out = Command::new(bin)
        .args(["decompile"])
        .arg(orig_cls.join("pkg/CliApp$Pair.class"))
        .output()
        .unwrap();
    assert!(single_out.status.success(), "single class decompile failed");
    let single_src = String::from_utf8(single_out.stdout).unwrap();
    assert!(
        single_src.contains("class CliApp$Pair"),
        "unexpected single output:\n{single_src}"
    );

    // Test 2: Pack into JAR and run `jprism decompile app.jar -o out_jar_decomp`
    let jar_path = work.join("app.jar");
    let st = Command::new("jar")
        .arg("cf")
        .arg(&jar_path)
        .arg("-C")
        .arg(&orig_cls)
        .arg(".")
        .status()
        .unwrap();
    assert!(st.success());

    let jar_decomp = Command::new(bin)
        .args(["decompile"])
        .arg(&jar_path)
        .arg("-o")
        .arg(&out_jar_decomp)
        .output()
        .unwrap();
    assert!(
        jar_decomp.status.success(),
        "jar decompile failed: {}",
        String::from_utf8_lossy(&jar_decomp.stderr)
    );

    // Recompile CLI output and verify byte-exact stdout with -Xverify:all!
    let mut java_files = Vec::new();
    collect_files_with_ext(&out_jar_decomp, "java", &mut java_files);
    assert_eq!(java_files.len(), 1, "expected Pair nested inside CliApp.java");

    let c2 = Command::new("javac")
        .arg("-d")
        .arg(&recomp_cls)
        .args(&java_files)
        .output()
        .unwrap();
    assert!(
        c2.status.success(),
        "recompiling CLI output failed:\n{}",
        String::from_utf8_lossy(&c2.stderr)
    );

    let r2 = Command::new("java")
        .arg("-Xverify:all")
        .arg("-cp")
        .arg(&recomp_cls)
        .arg("pkg.CliApp")
        .output()
        .unwrap();
    assert!(r2.status.success());
    assert_eq!(r2.stdout, orig_out.stdout);

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_accuracy_regression_control_flow_inners_anons_and_generics() {
    let src = r##"
package demo.accuracy;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

public class AccuracyOracle {
    private final String outerTag;

    public AccuracyOracle(String tag) {
        this.outerTag = tag;
    }

    // 1. try-wrapped while loop with break (GetFirstFrameFromVideoUtils pattern)
    static int readStreamLoop(byte[] data) throws IOException {
        int total = 0;
        byte[] buf = new byte[4];
        try (ByteArrayInputStream in = new ByteArrayInputStream(data)) {
            int n;
            while ((n = in.read(buf)) > 0) {
                total += n;
            }
        }
        return total;
    }

    // 2. Nested try/catch/finally + post-if preservation (ZipSyncUtils pattern)
    static String nestedTryCatchFinally(int mode) {
        StringBuilder sb = new StringBuilder();
        try {
            try {
                sb.append("start:");
                if (mode == 1) throw new IllegalArgumentException("e1");
                if (mode == 2) throw new IllegalStateException("e2");
                sb.append("ok:");
            } catch (IllegalArgumentException e) {
                sb.append("c1:");
            } catch (Exception e) {
                sb.append("c2:");
            }
        } finally {
            sb.append("fin:");
        }
        if (mode >= 0) {
            sb.append("after");
        }
        return sb.toString();
    }

    // 3. try/catch inside for loop with early returns in both try & catch (FileSystemPreferences pattern)
    static int tryInLoopEarlyReturn(int[] arr) {
        int err = 0;
        for (int i = 0; i < arr.length; i++) {
            try {
                int v = arr[i];
                if (v < 0) throw new IOException("neg");
                err = v;
                if (v == 42) {
                    return 100 + i;
                }
            } catch (IOException e) {
                // ignore and continue
            }
            try {
                if (arr[i] == 99) throw new InterruptedException("stop");
            } catch (InterruptedException e) {
                return -err;
            }
        }
        return err;
    }

    // 4. switch inside try exiting to try-follow (EncryptionKey pattern)
    static int switchInsideTry(int k) {
        int res = -1;
        try {
            switch (k) {
                case 1:
                case 3:
                    res = 11;
                    break;
                case 2:
                    return 22;
                default:
                    throw new IllegalArgumentException("bad:" + k);
            }
        } catch (IllegalArgumentException e) {
            return -99;
        }
        return res * 10;
    }

    // 5. Stack-buffered arr[j++] + pc=0 loop param update + nested switch labeled break
    static String stackPostIncAndNestedSwitch(int[] nums, int k) {
        int[] dst = new int[nums.length];
        int j = 0;
        for (int i = 0; i < nums.length; i++) {
            dst[j++] = nums[i] + j;
        }
        int acc = 0;
        while (k > 0) {
            acc += k;
            k--;
        }
        int sw = 0;
        outer:
        switch (nums.length) {
            case 3:
                switch (nums[0]) {
                    case 10:
                        sw = 1;
                        break;
                    case 20:
                        sw = 2;
                        break outer;
                }
                sw += 100;
                break;
            default:
                sw = -1;
        }
        return Arrays.toString(dst) + "|" + acc + "|" + sw;
    }

    // 6. Deferred super(cond ? a : b) + multi-level non-static inner classes (Outer.Mid.Inner)
    static class BaseMsg {
        final String msg;
        BaseMsg(String msg) { this.msg = msg; }
    }
    static class SubMsg extends BaseMsg {
        SubMsg(String a, String b) {
            super(a == null ? b : a + ":" + b);
        }
    }

    class Mid {
        final String midTag;
        Mid(String m) { this.midTag = m; }
        class Inner {
            String describe() {
                return AccuracyOracle.this.outerTag + "/" + Mid.this.midTag;
            }
        }
        String runInner() {
            return new Inner().describe();
        }
    }
    class SubMid extends Mid {
        SubMid(String m) {
            super(m + "!");
        }
    }

    // 7. Generic class + anonymous Comparator<String> + Runnable inlining + loop-var lambda capture + assert
    static class Box<T extends Comparable<T>> {
        private final T value;
        Box(T value) {
            assert value != null;
            this.value = value;
        }
        T get() { return value; }
        int cmp(Box<T> other) { return this.value.compareTo(other.value); }
    }

    static String anonsLambdasAndGenerics(boolean empty) {
        List<String> list = empty ? Collections.emptyList() : new ArrayList<>(Arrays.asList("bb", "a", "ccc"));
        String[] arr = list.toArray(new String[0]);
        Arrays.sort(arr, new Comparator<String>() {
            public int compare(String a, String b) {
                return a.length() - b.length();
            }
        });
        final StringBuilder out = new StringBuilder();
        Runnable r = new Runnable() {
            public void run() {
                out.append(Arrays.toString(arr));
            }
        };
        r.run();
        for (int i = 0; i < arr.length; i++) {
            String cur = arr[i];
            Arrays.asList(1, 2).forEach(n -> out.append("|").append(cur).append(n));
        }
        Box<String> b1 = new Box<>("alpha");
        Box<String> b2 = new Box<>("beta");
        return out + "|" + b1.get() + ":" + (b1.cmp(b2) < 0);
    }

    public static void main(String[] args) throws Exception {
        System.out.println("read=" + readStreamLoop(new byte[]{1, 2, 3, 4, 5, 6, 7, 8, 9}));
        System.out.println("tcf=" + nestedTryCatchFinally(0) + ";" + nestedTryCatchFinally(1) + ";" + nestedTryCatchFinally(2));
        System.out.println("loop=" + tryInLoopEarlyReturn(new int[]{-1, 5, 42, 99}) + ";" + tryInLoopEarlyReturn(new int[]{7, 99, 42}) + ";" + tryInLoopEarlyReturn(new int[]{3, -2, 8}));
        System.out.println("sw=" + switchInsideTry(1) + ";" + switchInsideTry(2) + ";" + switchInsideTry(3) + ";" + switchInsideTry(9));
        System.out.println("s5=" + stackPostIncAndNestedSwitch(new int[]{10, 20, 30}, 4) + ";" + stackPostIncAndNestedSwitch(new int[]{20, 1, 2}, 3));
        AccuracyOracle o = new AccuracyOracle("OUT");
        Mid m = o.new Mid("MID");
        SubMid sm = o.new SubMid("SUB");
        System.out.println("inner=" + new SubMsg(null, "B").msg + ";" + new SubMsg("A", "B").msg + ";" + m.runInner() + ";" + sm.runInner());
        System.out.println("gen=" + anonsLambdasAndGenerics(false) + ";" + anonsLambdasAndGenerics(true));
    }
}
"##;

    for tc in available_toolchains() {
        run_differential_oracle(
            "accuracy_g",
            &tc,
            &["-g"],
            &[("demo/accuracy/AccuracyOracle.java", src)],
            "demo.accuracy.AccuracyOracle",
        );
        run_differential_oracle(
            "accuracy_nog",
            &tc,
            &["-g:none"],
            &[("demo/accuracy/AccuracyOracle.java", src)],
            "demo.accuracy.AccuracyOracle",
        );
    }
}

#[test]
fn oracle_jdk27_switch_bootstraps_and_sealed_interfaces() {
    let Some(tc) = available_toolchains()
        .into_iter()
        .find(|t| t.is_modern)
    else {
        return;
    };

    let src = r#"
package modern.sw;

public class SwitchModernOracle {
    public sealed interface Node permits Branch, Leaf {
        int score();
    }
    public non-sealed interface Branch extends Node {}
    public static final class Leaf implements Node {
        final int v;
        public Leaf(int v) { this.v = v; }
        public int score() { return v; }
    }
    public static class CustomBranch implements Branch {
        final int v;
        public CustomBranch(int v) { this.v = v; }
        public int score() { return v * 2; }
    }

    static int nullSafeStringSwitch(String s) {
        return switch (s) {
            case null -> -1;
            case "true" -> 1;
            case "false" -> 0;
            default -> 99;
        };
    }

    static String patternSwitch(Object o) {
        return switch (o) {
            case null -> "null";
            case Integer i -> "int:" + i;
            case String s -> "str:" + s.length();
            case Node n -> "node:" + n.score();
            default -> "other";
        };
    }

    public static void main(String[] args) {
        System.out.println("s=" + nullSafeStringSwitch(null) + "," + nullSafeStringSwitch("true") + "," + nullSafeStringSwitch("false") + "," + nullSafeStringSwitch("x"));
        System.out.println("p=" + patternSwitch(null) + "|" + patternSwitch(7) + "|" + patternSwitch("abc") + "|" + patternSwitch(new Leaf(5)) + "|" + patternSwitch(new CustomBranch(6)) + "|" + patternSwitch(3.14));
    }
}
"#;

    run_differential_oracle(
        "jdk27_switch_sealed",
        &tc,
        &["-g"],
        &[("modern/sw/SwitchModernOracle.java", src)],
        "modern.sw.SwitchModernOracle",
    );
}

#[test]
fn oracle_cli_batch_directory_of_jars_per_archive_and_merge() {
    let bin = env!("CARGO_BIN_EXE_jprism");
    let work = temp_dir("batch_jars");
    let src_dir = work.join("src");
    let cls_a = work.join("cls_a");
    let cls_b = work.join("cls_b");
    let cls_loose = work.join("cls_loose");
    let jar_folder = work.join("lib");
    let sub_folder = jar_folder.join("sub");
    fs::create_dir_all(src_dir.join("p1")).unwrap();
    fs::create_dir_all(src_dir.join("p2")).unwrap();
    fs::create_dir_all(src_dir.join("p3")).unwrap();
    fs::create_dir_all(&cls_a).unwrap();
    fs::create_dir_all(&cls_b).unwrap();
    fs::create_dir_all(&cls_loose).unwrap();
    fs::create_dir_all(&sub_folder).unwrap();

    fs::write(
        src_dir.join("p1/LibA.java"),
        "package p1; public class LibA { public static int val() { return 19; } }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("p2/LibB.java"),
        "package p2; public class LibB { public static int val() { return 23; } }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("p3/LooseMain.java"),
        "package p3; public class LooseMain { public static void main(String[] a) { System.out.println(p1.LibA.val() + p2.LibB.val()); } }\n",
    )
    .unwrap();

    assert!(Command::new("javac")
        .arg("-d")
        .arg(&cls_a)
        .arg(src_dir.join("p1/LibA.java"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new("javac")
        .arg("-d")
        .arg(&cls_b)
        .arg(src_dir.join("p2/LibB.java"))
        .status()
        .unwrap()
        .success());
    let cp = format!("{}:{}", cls_a.display(), cls_b.display());
    assert!(Command::new("javac")
        .arg("-cp")
        .arg(&cp)
        .arg("-d")
        .arg(&cls_loose)
        .arg(src_dir.join("p3/LooseMain.java"))
        .status()
        .unwrap()
        .success());

    let jar_a = jar_folder.join("lib-a.jar");
    let jar_b = sub_folder.join("lib-b.jar");
    assert!(Command::new("jar")
        .arg("cf")
        .arg(&jar_a)
        .arg("-C")
        .arg(&cls_a)
        .arg(".")
        .status()
        .unwrap()
        .success());
    assert!(Command::new("jar")
        .arg("cf")
        .arg(&jar_b)
        .arg("-C")
        .arg(&cls_b)
        .arg(".")
        .status()
        .unwrap()
        .success());
    // Also drop a loose .class, a corrupt placeholder .jar, and an unrelated .txt into the folder!
    fs::copy(
        cls_loose.join("p3/LooseMain.class"),
        jar_folder.join("LooseMain.class"),
    )
    .unwrap();
    fs::write(jar_folder.join("corrupt.jar"), b"not a zip at all").unwrap();
    fs::write(jar_folder.join("README.txt"), b"ignore me").unwrap();

    // 1. Default per-archive batch mode on entire directory with --structured
    let out_per = work.join("out_per");
    let r1 = Command::new(bin)
        .args(["decompile"])
        .arg(&jar_folder)
        .args(["--structured", "-o"])
        .arg(&out_per)
        .output()
        .unwrap();
    assert!(
        r1.status.success(),
        "per-archive batch failed:\n{}",
        String::from_utf8_lossy(&r1.stderr)
    );
    assert!(out_per.join("lib-a/sources/p1/LibA.java").exists());
    assert!(out_per.join("sub/lib-b/sources/p2/LibB.java").exists());
    assert!(out_per.join("_classes/sources/p3/LooseMain.java").exists());
    assert!(out_per.join("manifest.json").exists());

    // 2. Merged mode (`--merge`) on entire directory -> single unified tree + recompile + run!
    let out_merge = work.join("out_merge");
    let r2 = Command::new(bin)
        .args(["decompile"])
        .arg(&jar_folder)
        .args(["--merge", "-o"])
        .arg(&out_merge)
        .output()
        .unwrap();
    assert!(
        r2.status.success(),
        "merged batch failed:\n{}",
        String::from_utf8_lossy(&r2.stderr)
    );
    assert!(out_merge.join("p1/LibA.java").exists());
    assert!(out_merge.join("p2/LibB.java").exists());
    assert!(out_merge.join("p3/LooseMain.java").exists());

    let recomp = work.join("recomp");
    fs::create_dir_all(&recomp).unwrap();
    let mut javas = Vec::new();
    collect_files_with_ext(&out_merge, "java", &mut javas);
    let c = Command::new("javac")
        .arg("-d")
        .arg(&recomp)
        .args(&javas)
        .output()
        .unwrap();
    assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
    let run = Command::new("java")
        .arg("-Xverify:all")
        .arg("-cp")
        .arg(&recomp)
        .arg("p3.LooseMain")
        .output()
        .unwrap();
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "42");

    // 3. Explicit multi-path input (`jprism decompile lib-a.jar sub/lib-b.jar -o out_multi`)
    let out_multi = work.join("out_multi");
    let r3 = Command::new(bin)
        .args(["decompile"])
        .arg(&jar_a)
        .arg(&jar_b)
        .args(["-o"])
        .arg(&out_multi)
        .output()
        .unwrap();
    assert!(
        r3.status.success(),
        "multi-path batch failed:\n{}",
        String::from_utf8_lossy(&r3.stderr)
    );
    assert!(out_multi.join("lib-a/p1/LibA.java").exists());
    assert!(out_multi.join("lib-b/p2/LibB.java").exists());

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_syntax_sugar_foreach_enum_string_switch_twr_finally_and_catch_loop() {
    let src = r##"
package demo.sugar;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.util.Arrays;
import java.util.Enumeration;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

public class SugarOracle {
    enum Mode { FAST, SAFE, TURBO }

    private final List<String> fieldList = Arrays.asList("x", "y", "z");

    static String forEachTests(String[] arr, List<String> items, Map<String, Integer> map) {
        StringBuilder sb = new StringBuilder();
        for (String s : arr) {
            sb.append(s).append(':').append(s.length()).append(',');
        }
        for (String it : items) {
            sb.append(it).append(':').append(it.length()).append(';');
        }
        for (String k : map.keySet()) {
            sb.append(k).append('=').append(map.get(k)).append('|');
        }
        return sb.toString();
    }

    static int enumSwitch(Mode m) {
        switch (m) {
            case FAST: return 10;
            case SAFE: return 20;
            case TURBO: return 30;
            default: return -1;
        }
    }

    static int stringSwitch(String s) {
        switch (s.trim()) {
            case "alpha": return 1;
            case "beta":
            case "gamma": return 2;
            case "Aa": return 3;
            case "BB": return 4;
            default: return 0;
        }
    }

    static byte[] multiResourceTwr(byte[] input) throws IOException {
        ByteArrayOutputStream rawOut = new ByteArrayOutputStream();
        try (BufferedInputStream bi = new BufferedInputStream(new ByteArrayInputStream(input));
             BufferedOutputStream bo = new BufferedOutputStream(rawOut)) {
            int b;
            while ((b = bi.read()) != -1) {
                bo.write(b ^ 0x5A);
            }
        }
        return rawOut.toByteArray();
    }

    static int tryWithFinally(StringBuilder log, boolean fail) {
        int res = 0;
        try {
            if (fail) {
                log.append("fail:");
                res = -7;
            } else {
                log.append("ok:");
                res = 7;
            }
        } finally {
            log.append("fin;");
        }
        return res;
    }

    // KrbAsReqBuilder.send() pattern: loop whose back-edge comes strictly from catch handler!
    static int catchEdgeRetryLoop(int failCount) {
        int attempt = 0;
        while (true) {
            try {
                attempt++;
                if (attempt <= failCount) {
                    throw new IOException("retry:" + attempt);
                }
                return attempt * 100;
            } catch (IOException e) {
                if (attempt >= 5) {
                    return -attempt;
                }
            }
        }
    }

    // LdapName.getAll() pattern: anonymous class capturing a side-effecting iterator expression!
    Enumeration<String> iterEnum() {
        final Iterator<String> it = this.fieldList.iterator();
        return new Enumeration<String>() {
            public boolean hasMoreElements() {
                return it.hasNext();
            }
            public String nextElement() {
                return it.next();
            }
        };
    }

    public static void main(String[] args) throws Exception {
        Map<String, Integer> map = new TreeMap<>();
        map.put("a", 1);
        map.put("b", 2);
        System.out.println("fe=" + forEachTests(new String[]{"p", "q"}, Arrays.asList("r", "s"), map));
        System.out.println("es=" + enumSwitch(Mode.FAST) + "," + enumSwitch(Mode.SAFE) + "," + enumSwitch(Mode.TURBO));
        System.out.println("ss=" + stringSwitch(" alpha ") + "," + stringSwitch("beta") + "," + stringSwitch("gamma") + "," + stringSwitch("Aa") + "," + stringSwitch("BB") + "," + stringSwitch("none"));
        byte[] enc = multiResourceTwr(new byte[]{1, 2, 3, 4});
        System.out.println("twr=" + Arrays.toString(enc));
        StringBuilder log = new StringBuilder();
        int f1 = tryWithFinally(log, false);
        int f2 = tryWithFinally(log, true);
        System.out.println("fin=" + f1 + "," + f2 + "," + log);
        System.out.println("retry=" + catchEdgeRetryLoop(0) + "," + catchEdgeRetryLoop(3) + "," + catchEdgeRetryLoop(9));
        SugarOracle so = new SugarOracle();
        Enumeration<String> en = so.iterEnum();
        StringBuilder eb = new StringBuilder();
        while (en.hasMoreElements()) {
            eb.append(en.nextElement());
        }
        System.out.println("anon=" + eb);
    }
}
"##;

    for tc in available_toolchains() {
        run_differential_oracle(
            "sugar_g",
            &tc,
            &["-g"],
            &[("demo/sugar/SugarOracle.java", src)],
            "demo.sugar.SugarOracle",
        );
        run_differential_oracle(
            "sugar_nog",
            &tc,
            &["-g:none"],
            &[("demo/sugar/SugarOracle.java", src)],
            "demo.sugar.SugarOracle",
        );

        // Also assert idiomatic syntax sugar recovery directly on the decompiled source!
        let work = std::env::temp_dir().join(format!(
            "jprism_sugar_check_{}_{}",
            tc.name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&work);
        let src_dir = work.join("src");
        let cls_dir = work.join("cls");
        let dec_dir = work.join("dec");
        fs::create_dir_all(src_dir.join("demo/sugar")).unwrap();
        fs::create_dir_all(&cls_dir).unwrap();
        fs::create_dir_all(&dec_dir).unwrap();
        let java_p = src_dir.join("demo/sugar/SugarOracle.java");
        fs::write(&java_p, src).unwrap();
        let c = Command::new(&tc.javac)
            .args(["-g:none", "-d"])
            .arg(&cls_dir)
            .arg(&java_p)
            .output()
            .unwrap();
        assert!(c.status.success(), "{}", String::from_utf8_lossy(&c.stderr));
        let bin = env!("CARGO_BIN_EXE_jprism");
        let d = Command::new(bin)
            .args(["decompile"])
            .arg(&cls_dir)
            .args(["--merge", "-o"])
            .arg(&dec_dir)
            .output()
            .unwrap();
        assert!(d.status.success(), "{}", String::from_utf8_lossy(&d.stderr));
        let decompiled = fs::read_to_string(dec_dir.join("demo/sugar/SugarOracle.java")).unwrap();
        assert!(decompiled.contains("for (String ") && decompiled.contains(" : p0)"), "missing array for-each:\n{decompiled}");
        assert!(decompiled.contains(" : p1)"), "missing iterable for-each:\n{decompiled}");
        assert!(decompiled.contains(" : p2.keySet())"), "missing map.keySet() for-each:\n{decompiled}");
        assert!(decompiled.contains("case FAST:"), "missing enum switch FAST:\n{decompiled}");
        assert!(decompiled.contains("case TURBO:"), "missing enum switch TURBO:\n{decompiled}");
        assert!(!decompiled.contains("$SwitchMap$"), "leaked $SwitchMap$:\n{decompiled}");
        assert!(decompiled.contains("case \"alpha\":"), "missing String switch alpha:\n{decompiled}");
        assert!(decompiled.contains("case \"Aa\":"), "missing String switch collision Aa:\n{decompiled}");
        assert!(decompiled.contains("case \"BB\":"), "missing String switch collision BB:\n{decompiled}");
        assert!(decompiled.contains("try (BufferedInputStream "), "missing try-with-resources:\n{decompiled}");
        assert!(decompiled.contains("} finally {"), "missing finally recovery:\n{decompiled}");
        let _ = fs::remove_dir_all(&work);
    }
}

#[test]
fn oracle_longtail_cfg_finally_lambda_and_generics() {
    let src = r#"
package demo.longtail;

import java.io.Serializable;
import java.util.Collections;
import java.util.Iterator;
import java.util.function.Function;

public class LongtailOracle {
    interface StringHash { String id(); }
    interface CustomMarker {}

    static final StringHash HASH_A = new StringHash() { public String id() { return "A"; } };
    static final StringHash HASH_B = new StringHash() { public String id() { return "B"; } };
    static final StringHash UNKNOWN = new StringHash() { public String id() { return "U"; } };
    static final StringHash VALID_THROWABLE;
    static final String VALID_EXCEPTION;
    static boolean clinitFlag = true;

    static {
        StringHash h = null;
        try {
            if (clinitFlag) {
                h = HASH_A;
            } else {
                h = HASH_B;
            }
        } catch (Throwable ignored) {
        } finally {
            if (h == null) {
                VALID_THROWABLE = UNKNOWN;
            } else {
                VALID_THROWABLE = h;
            }
        }
        String s = null;
        try {
            if (!clinitFlag) {
                s = "X";
            } else {
                s = "Y";
            }
        } catch (Exception ignored) {
        } finally {
            if (s == null) {
                VALID_EXCEPTION = "Z";
            } else {
                VALID_EXCEPTION = s;
            }
        }
    }

    static int trace = 0;
    static void initSearch() { trace = trace * 10 + 1; }
    static void hitOp() { trace = trace * 10 + 2; }
    static void step() { trace = trace * 10 + 3; }
    static void postLoop() { trace = trace * 10 + 4; }
    static void rlenGuard() { trace = trace * 10 + 5; }
    static void parseNum(boolean fail) {
        trace = trace * 10 + 6;
        if (fail) throw new NumberFormatException("bad");
    }
    static void asString() { trace = trace * 10 + 7; }
    static void escape() { trace = trace * 10 + 8; }
    static void postAll() { trace = trace * 10 + 9; }

    // Multi-exit nested loop inside conditional (divergent exit skipping postLoop + rlenGuard)
    static int nestedLoopForwardExit(boolean klenPos, int limit, int hitAt) {
        trace = 0;
        L: {
            if (klenPos) {
                initSearch();
                int i = 0;
                while (i < limit) {
                    if (i == hitAt) {
                        hitOp();
                        break L;
                    }
                    step();
                    i++;
                }
                postLoop();
            }
            rlenGuard();
        }
        postAll();
        return trace;
    }

    static int typedTryForwardExit(boolean unquoted, boolean fail) {
        trace = 0;
        L: {
            if (unquoted) {
                try {
                    parseNum(fail);
                    break L;
                } catch (NumberFormatException ignored) {
                }
            }
            asString();
        }
        postAll();
        return trace;
    }

    static int switchNonAdjacentBreakToDefault(int ch) {
        trace = 0;
        switch (ch) {
            case 92:
                escape();
                break;
            case 34:
                return 1;
        }
        postAll();
        return trace;
    }

    static int switchAdjacentFallthroughToDefault(int ch) {
        trace = 0;
        switch (ch) {
            case 34:
                return 1;
            case 92:
                escape();
            default:
                return trace * 10 + 2;
        }
    }

    // Serializable & marker intersection lambdas via altMetafactory
    static Function<String, String> makeSerLambda(final String prefix) {
        return (Function<String, String> & Serializable) (s -> prefix + s);
    }

    static Object makeMarkedLambda(final String prefix) {
        return (Function<String, String> & Serializable & CustomMarker) (s -> prefix + "!" + s);
    }

    // Generic wildcard return, constructor wildcard arg, static factory & chained factory args,
    // bounded method type variable arg, and parameterized overload-pinning cast
    interface Fn1<A, B> { B apply(A a); }
    @SuppressWarnings("unchecked")
    static <S> Fn1<S, Object> narrowFn(Fn1<? super S, ? extends Object> f) {
        return (Fn1<S, Object>) (Fn1) f;
    }

    interface Pred<T> { boolean test(T t); }
    static class FilterDesc {
        final Pred<Object> p;
        FilterDesc(Pred<Object> p) { this.p = p; }
    }
    @SuppressWarnings("unchecked")
    static <T> FilterDesc wrapPred(Pred<? super T> p) {
        return new FilterDesc((Pred<Object>) (Pred) p);
    }

    static class Box<T> {
        final T v;
        Box(T v) { this.v = v; }
        static <X> Box<X> of(X x) { return new Box<X>(x); }
    }
    static class ConsumerBox<V> {
        V last;
        void accept(Box<V> b) { last = b.v; }
        ConsumerBox<V> self() { return this; }
        @SuppressWarnings("unchecked")
        void acceptViaCall(Object raw) { self().accept(Box.of((V) raw)); }
    }
    static <V> String takePair(V x, Box<V> b) { return String.valueOf(x) + ":" + String.valueOf(b.v); }
    @SuppressWarnings("unchecked")
    static <V> String callTakePair(V x, Object raw) { return takePair(x, Box.of((V) raw)); }

    static class Node<K, V> {
        K k; V v;
        static <A, B> Node<A, B> empty() { return new Node<A, B>(); }
        Node<K, V> assoc(K k, V v) { this.k = k; this.v = v; return this; }
    }
    static class Holder<K, V> {
        Node<K, V> node;
        void putNode(Node<K, V> n) { this.node = n; }
        Holder<K, V> self() { return this; }
        @SuppressWarnings("unchecked")
        void putViaCall(Object k, Object v) { self().putNode(Node.<K, V>empty().assoc((K) k, (V) v)); }
    }
    static <K, V> String putPair(K k, Node<K, V> n) { return String.valueOf(k) + "=" + n.k + "/" + n.v; }
    @SuppressWarnings("unchecked")
    static <K, V> String callPutPair(K k, Object rawK, Object rawV) {
        return putPair(k, Node.<K, V>empty().assoc((K) rawK, (V) rawV));
    }

    static class Table<K, V> {
        V val;
        Table(V val) { this.val = val; }
        <M extends K> V lookup(M key) { return key == null ? null : val; }
        Table<K, V> self() { return this; }
        @SuppressWarnings("unchecked")
        V lookupViaCall(Object rawKey) { return self().lookup((K) rawKey); }
    }

    interface Seq<E> extends Iterable<E> {}
    static class Builder<E> {
        String tag = "";
        Builder<E> addAll(Seq<E> s) { tag = "seq"; return this; }
        Builder<E> addAll(Iterable<E> it) { tag = "iter"; return this; }
        String tag() { return tag; }
    }
    static abstract class AbstractSeq<E> implements Seq<E> {
        public Iterator<E> iterator() { return Collections.<E>emptyIterator(); }
        Builder<E> getBuilder() { return new Builder<E>(); }
        String callSeq() { return getBuilder().addAll((Seq<E>) this).tag(); }
        String callIter() { return getBuilder().addAll((Iterable<E>) this).tag(); }
    }

    public static void main(String[] args) {
        System.out.println("clinit=" + VALID_THROWABLE.id() + "," + VALID_EXCEPTION);
        System.out.println("loopHit=" + nestedLoopForwardExit(true, 3, 1));
        System.out.println("loopMiss=" + nestedLoopForwardExit(true, 3, 9));
        System.out.println("loopSkip=" + nestedLoopForwardExit(false, 3, 1));
        System.out.println("tryOk=" + typedTryForwardExit(true, false));
        System.out.println("tryFail=" + typedTryForwardExit(true, true));
        System.out.println("trySkip=" + typedTryForwardExit(false, false));
        System.out.println("swNonAdj=" + switchNonAdjacentBreakToDefault(92) + "," + switchNonAdjacentBreakToDefault(34) + "," + switchNonAdjacentBreakToDefault(0));
        System.out.println("swAdj=" + switchAdjacentFallthroughToDefault(92) + "," + switchAdjacentFallthroughToDefault(34) + "," + switchAdjacentFallthroughToDefault(0));

        Function<String, String> sf = makeSerLambda("pre:");
        System.out.println("serLam=" + (sf instanceof Serializable) + "," + sf.apply("ok"));
        Object mf = makeMarkedLambda("mk");
        System.out.println("mkLam=" + (mf instanceof Serializable) + "," + (mf instanceof CustomMarker) + "," + ((Function<String, String>) mf).apply("v"));

        Fn1<String, Object> fn = narrowFn((Object o) -> "fn:" + o);
        System.out.println("narrow=" + fn.apply("x"));
        FilterDesc fd = wrapPred((Object o) -> o != null);
        System.out.println("pred=" + fd.p.test("a") + "," + fd.p.test(null));

        ConsumerBox<String> cb = new ConsumerBox<String>();
        cb.acceptViaCall("hello");
        System.out.println("box=" + cb.last + "," + callTakePair("k", "v"));

        Holder<String, Integer> h = new Holder<String, Integer>();
        h.putViaCall("a", Integer.valueOf(7));
        System.out.println("node=" + h.node.k + ":" + h.node.v + "," + callPutPair("p", "q", Integer.valueOf(9)));

        Table<String, String> t = new Table<String, String>("found");
        System.out.println("tbl=" + t.lookupViaCall("key"));

        AbstractSeq<String> seq = new AbstractSeq<String>() {};
        System.out.println("ovl=" + seq.callSeq() + "," + seq.callIter());
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle(
            "longtail_g",
            &tc,
            &["-g"],
            &[("demo/longtail/LongtailOracle.java", src)],
            "demo.longtail.LongtailOracle",
        );
        run_differential_oracle(
            "longtail_nog",
            &tc,
            &["-g:none"],
            &[("demo/longtail/LongtailOracle.java", src)],
            "demo.longtail.LongtailOracle",
        );
    }
}

#[test]
fn oracle_anonymous_double_brace_and_init_blocks() {
    let src = r#"
package demo.anoninit;

import java.util.*;

public class AnonInitOracle {
    static final String[] ROUTES = new String[]{"home/index", "home/status"};

    static final List<String> STATIC_URIS = new ArrayList<String>() {{
        for (String r : ROUTES) {
            add("/rest/html/" + r);
            add("/rest/json/" + r);
        }
    }};

    static final Map<String, String[]> STATIC_MAP = Collections.unmodifiableMap(new LinkedHashMap<String, String[]>() {{
        put("os", new String[]{"overview"});
        put("update", new String[]{"edit", "list"});
    }});

    private final String tag = "outer";
    private final String dynTag;

    AnonInitOracle(String dynTag) {
        this.dynTag = dynTag;
    }

    List<String> captureInit(final String prefix, final boolean extra) {
        return new ArrayList<String>() {{
            add(AnonInitOracle.this.tag + ":" + AnonInitOracle.this.dynTag + ":" + prefix);
            if (extra) {
                add(prefix + ":extra");
            }
        }};
    }

    Runnable initAndOverride(final String label) {
        return new Runnable() {
            String built;
            {
                built = "[" + label + "]";
            }
            @Override
            public void run() {
                System.out.println("run=" + built);
            }
        };
    }

    public static void main(String[] args) {
        System.out.println("uris=" + STATIC_URIS);
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, String[]> e : STATIC_MAP.entrySet()) {
            sb.append(e.getKey()).append("=").append(Arrays.toString(e.getValue())).append(";");
        }
        System.out.println("map=" + sb.toString());
        AnonInitOracle o = new AnonInitOracle("dyn");
        System.out.println("cap1=" + o.captureInit("p", true));
        System.out.println("cap2=" + o.captureInit("q", false));
        o.initAndOverride("ok").run();
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle(
            "anon_init_g",
            &tc,
            &["-g"],
            &[("demo/anoninit/AnonInitOracle.java", src)],
            "demo.anoninit.AnonInitOracle",
        );
        run_differential_oracle(
            "anon_init_nog",
            &tc,
            &["-g:none"],
            &[("demo/anoninit/AnonInitOracle.java", src)],
            "demo.anoninit.AnonInitOracle",
        );
    }
}

#[test]
fn oracle_loop_exit_trampoline_scope_and_outer_stop_soundness() {
    let src = r#"
package demo.loopcfg;

public class LoopCfgSoundnessOracle {
    static int trace = 0;
    static int spinSteps = 0;

    static void step(int d) {
        trace = trace * 10 + d;
    }

    // 1. Exact `CharChunk.lastSlash()` pattern:
    //    `if (c[--pos] == '/') break;` compiles to `if_icmpne header; goto exit;`
    //    where the goto trampoline sits outside `NaturalLoop.body` and carries a phi copy!
    static int lastSlash(char[] c, int start, int end) {
        int pos = end;
        while (pos > start) {
            if (c[--pos] == '/') {
                break;
            }
        }
        return pos;
    }

    // 2. Exact `CharChunk.nthSlash()` pattern: multiple continue branches + break trampoline
    static int nthSlash(char[] c, int start, int end, int n) {
        int pos = start;
        int count = 0;
        while (pos < end) {
            if (c[pos++] == '/') {
                count++;
                if (count == n) {
                    pos--;
                    break;
                }
            }
        }
        return pos;
    }

    // 3. Exact `CharChunk.equals(char[], int, int)` pattern:
    //    `if (a == b) { ... continue; } return false;` where `return false;` is outside NaturalLoop.body
    static boolean chunkEquals(char[] a, int start, int end, char[] b, int off2, int len2) {
        if (a == null && b == null) return true;
        if (a == null || b == null || end - start != len2) return false;
        int off1 = start;
        int len = end - start;
        while (len-- > 0) {
            if (a[off1++] != b[off2++]) {
                return false;
            }
        }
        return true;
    }

    // 4. Exact `WebModule$FilterMappingAction.readXml` pattern:
    //    do-while loop with mid-loop `throw` (smaller PC than loop exit) followed by a second loop!
    static int doWhileMidLoopThrowThenSecondLoop(String[] tokens, boolean repeat) {
        int idx = 0;
        int count = 0;
        do {
            if (idx < tokens.length && "url".equals(tokens[idx])) {
                count += 1;
                idx++;
            } else if (idx < tokens.length && "servlet".equals(tokens[idx])) {
                count += 10;
                idx++;
            } else {
                throw new IllegalArgumentException("bad:" + idx);
            }
        } while (repeat && idx < tokens.length && ("url".equals(tokens[idx]) || "servlet".equals(tokens[idx])));

        int disp = 0;
        while (idx < tokens.length && "disp".equals(tokens[idx])) {
            disp += 100;
            idx++;
        }
        return count + disp;
    }

    // 5. Loop exit directly targeting `outer_stop` of enclosing `if` while primary exit runs `postLoop`:
    static int nestedLoopDirectStopExit(boolean flag, int limit, int hitAt) {
        trace = 0;
        L: {
            if (flag) {
                step(1);
                int i = 0;
                while (i < limit) {
                    if (i == hitAt) {
                        break L;
                    }
                    step(2);
                    i++;
                }
                step(3);
            }
        }
        step(4);
        return trace;
    }

    // 6. Loop with break trampoline inside an `if`, where `ipdom[header]` is `outer_stop`!
    static int loopInsideIfWithBreakTrampoline(boolean flag, char[] c, int start, int end) {
        int pos = end;
        if (flag) {
            while (pos > start) {
                if (c[--pos] == '/') {
                    break;
                }
            }
        }
        return pos;
    }

    // 7. Inner loop whose only non-enclosing exit (`return row;`) lies outside outer loop's NaturalLoop.body!
    static int innerLoopOutOfScopeReturn(int[][] rows) {
        int i = 0;
        outer:
        while (i < rows.length) {
            int row = i++;
            int j = 0;
            while (j < rows[row].length) {
                if (rows[row][j] < 0) {
                    continue outer;
                }
                j++;
            }
            return row;
        }
        return -1;
    }

    // 8. Loop inside `try { ... } finally { ... }` exiting directly to early-return `finally` outside `try_blocks`
    static int tryWithLoopAndFinallyReturn(int[] arr, int target) {
        trace = 0;
        try {
            int i = 0;
            while (i < arr.length) {
                if (arr[i] == target) {
                    break;
                }
                step(1);
                i++;
            }
            return i * 1000 + trace;
        } finally {
            step(9);
        }
    }

    // 9. `try/catch` inside a loop whose shared post-try return throws an exception that MUST NOT be caught!
    static int riskyPost(int v) {
        if (v < 0) {
            throw new IllegalStateException("post-fail:" + v);
        }
        return v * 2;
    }

    static String tryCatchInsideLoopWithRiskyPostReturn(int[] arr) {
        try {
            int i = 0;
            while (i < arr.length) {
                if (arr[i] == 0) {
                    i++;
                    continue;
                }
                int r;
                try {
                    if (arr[i] == 99) {
                        throw new IllegalStateException("inner-fail");
                    }
                    r = arr[i];
                } catch (IllegalStateException e) {
                    r = -5;
                }
                return "ok:" + riskyPost(r);
            }
            return "none";
        } catch (IllegalStateException outer) {
            return "outer:" + outer.getMessage();
        }
    }

    // 10. Single-block self-loop with side-effecting condition: must evaluate ONCE per iteration!
    static boolean advance() {
        spinSteps++;
        return spinSteps < 4;
    }

    static int emptyBodyWhileWithSideEffect() {
        spinSteps = 0;
        while (advance()) {
        }
        return spinSteps;
    }

    // 11. Exact `JspServlet.isPreCompilationRequest` pattern: nested branches w/ continue + return + throw
    static String queryLoop(String q) {
        if (q == null) return "null";
        if (q.equals("flag")) return "true";
        int pos = 0;
        while (pos < q.length()) {
            if (!q.startsWith("flag", pos)) {
                int amp = q.indexOf('&', pos);
                if (amp != -1) {
                    pos = amp + 1;
                    continue;
                }
                break;
            }
            int after = pos + 4;
            if (after == q.length() || q.charAt(after) == '&') {
                return "true";
            }
            if (q.charAt(after) != '=') {
                pos = after;
                continue;
            }
            int amp = q.indexOf('&', after + 1);
            String val = amp != -1 ? q.substring(after + 1, amp) : q.substring(after + 1);
            if (val.equals("") || val.equals("true")) {
                return "true";
            }
            if (val.equals("false")) {
                return "false";
            }
            return "err:" + val;
        }
        return "false";
    }

    public static void main(String[] args) {
        char[] p1 = "/admin/foo/bar".toCharArray();
        char[] p2 = "noslash".toCharArray();
        char[] p3 = "/only".toCharArray();
        System.out.println("ls=" + lastSlash(p1, 0, p1.length) + "," + lastSlash(p1, 0, 7) + "," + lastSlash(p2, 0, p2.length) + "," + lastSlash(p3, 0, p3.length));
        System.out.println("ns=" + nthSlash(p1, 0, p1.length, 1) + "," + nthSlash(p1, 0, p1.length, 2) + "," + nthSlash(p1, 0, p1.length, 3) + "," + nthSlash(p1, 0, p1.length, 9));
        System.out.println("eq=" + chunkEquals(p1, 1, 6, "admin".toCharArray(), 0, 5) + "," + chunkEquals(p1, 1, 6, "admix".toCharArray(), 0, 5) + "," + chunkEquals(null, 0, 0, null, 0, 0));

        System.out.println("dw1=" + doWhileMidLoopThrowThenSecondLoop(new String[]{"url", "servlet", "disp", "disp"}, true));
        System.out.println("dw2=" + doWhileMidLoopThrowThenSecondLoop(new String[]{"url", "disp"}, false));
        try {
            doWhileMidLoopThrowThenSecondLoop(new String[]{"other"}, true);
            System.out.println("dw3=unexpected");
        } catch (IllegalArgumentException e) {
            System.out.println("dw3=" + e.getMessage());
        }

        System.out.println("ds=" + nestedLoopDirectStopExit(true, 3, 1) + "," + nestedLoopDirectStopExit(true, 3, 9) + "," + nestedLoopDirectStopExit(false, 3, 1));
        System.out.println("lt=" + loopInsideIfWithBreakTrampoline(true, p1, 0, p1.length) + "," + loopInsideIfWithBreakTrampoline(true, p2, 0, p2.length) + "," + loopInsideIfWithBreakTrampoline(false, p1, 0, p1.length));

        int[][] mat = new int[][]{{-1, 2}, {3, -4}, {5, 6}, {7}};
        int[][] matNone = new int[][]{{-1}, {-2}};
        System.out.println("ir=" + innerLoopOutOfScopeReturn(mat) + "," + innerLoopOutOfScopeReturn(matNone));

        System.out.println("tf1=" + tryWithLoopAndFinallyReturn(new int[]{10, 20, 30}, 20) + ":t=" + trace);
        System.out.println("tf2=" + tryWithLoopAndFinallyReturn(new int[]{10, 20}, 99) + ":t=" + trace);

        System.out.println("rp1=" + tryCatchInsideLoopWithRiskyPostReturn(new int[]{0, 7}));
        System.out.println("rp2=" + tryCatchInsideLoopWithRiskyPostReturn(new int[]{0, 99}));
        System.out.println("rp3=" + tryCatchInsideLoopWithRiskyPostReturn(new int[]{0, 0}));

        System.out.println("spin=" + emptyBodyWhileWithSideEffect());
        System.out.println("ql=" + queryLoop("a=1&flag=true&b=2") + "," + queryLoop("flag=false") + "," + queryLoop("flag=bad") + "," + queryLoop("flagx&flag") + "," + queryLoop("none"));
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle(
            "loop_cfg_soundness_g",
            &tc,
            &["-g"],
            &[("demo/loopcfg/LoopCfgSoundnessOracle.java", src)],
            "demo.loopcfg.LoopCfgSoundnessOracle",
        );
        run_differential_oracle(
            "loop_cfg_soundness_nog",
            &tc,
            &["-g:none"],
            &[("demo/loopcfg/LoopCfgSoundnessOracle.java", src)],
            "demo.loopcfg.LoopCfgSoundnessOracle",
        );
    }
}

#[test]
fn oracle_lombok_equals_catch_loop_and_guard_flattening_no_state_machine() {
    let src = r#"
package demo.readability;

import java.util.Arrays;
import java.util.List;

public class ReadabilityOracle {
    static final class BigBean {
        int a, b, c;
        String s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12;

        BigBean(int a, int b, int c, String prefix) {
            if (prefix == null) {
                throw new NullPointerException("prefix");
            }
            if (a < 0) {
                throw new IllegalArgumentException("a");
            }
            this.a = a;
            this.b = b;
            this.c = c;
            this.s1 = prefix + "1";
            this.s2 = prefix + "2";
            this.s3 = prefix + "3";
            this.s4 = prefix + "4";
            this.s5 = prefix + "5";
            this.s6 = prefix + "6";
            this.s7 = prefix + "7";
            this.s8 = prefix + "8";
            this.s9 = prefix + "9";
            this.s10 = prefix + "10";
            this.s11 = prefix + "11";
            this.s12 = prefix + "12";
        }

        boolean canEqual(Object other) {
            return other instanceof BigBean;
        }

        // Exact Lombok @EqualsAndHashCode bytecode shape across 15 fields
        @Override
        public boolean equals(Object o) {
            if (o == this) return true;
            if (!(o instanceof BigBean)) return false;
            BigBean other = (BigBean) o;
            if (!other.canEqual(this)) return false;
            if (this.a != other.a) return false;
            if (this.b != other.b) return false;
            if (this.c != other.c) return false;
            Object t1 = this.s1, o1 = other.s1;
            if (t1 == null ? o1 != null : !t1.equals(o1)) return false;
            Object t2 = this.s2, o2 = other.s2;
            if (t2 == null ? o2 != null : !t2.equals(o2)) return false;
            Object t3 = this.s3, o3 = other.s3;
            if (t3 == null ? o3 != null : !t3.equals(o3)) return false;
            Object t4 = this.s4, o4 = other.s4;
            if (t4 == null ? o4 != null : !t4.equals(o4)) return false;
            Object t5 = this.s5, o5 = other.s5;
            if (t5 == null ? o5 != null : !t5.equals(o5)) return false;
            Object t6 = this.s6, o6 = other.s6;
            if (t6 == null ? o6 != null : !t6.equals(o6)) return false;
            Object t7 = this.s7, o7 = other.s7;
            if (t7 == null ? o7 != null : !t7.equals(o7)) return false;
            Object t8 = this.s8, o8 = other.s8;
            if (t8 == null ? o8 != null : !t8.equals(o8)) return false;
            Object t9 = this.s9, o9 = other.s9;
            if (t9 == null ? o9 != null : !t9.equals(o9)) return false;
            Object t10 = this.s10, o10 = other.s10;
            if (t10 == null ? o10 != null : !t10.equals(o10)) return false;
            Object t11 = this.s11, o11 = other.s11;
            if (t11 == null ? o11 != null : !t11.equals(o11)) return false;
            Object t12 = this.s12, o12 = other.s12;
            if (t12 == null ? o12 != null : !t12.equals(o12)) return false;
            return true;
        }
    }

    // Loop inside `catch` handler (must NOT be flagged irreducible / state-machined!)
    static int catchWithLoop(List<String> items, boolean failFirst) {
        int sum = 0;
        try {
            if (failFirst) {
                throw new IllegalStateException("boom");
            }
            sum = 100;
        } catch (Exception e) {
            for (String item : items) {
                sum += item.length();
            }
            sum += 1;
        }
        return sum;
    }

    // Nested if-else branches merging into a single local before cleanup (Phi-chain coalescing)
    static String nestedBranchMerge(int mode, boolean flag) {
        String tag = null;
        if (mode == 0) {
            tag = "zero";
        } else if (mode == 1) {
            tag = "one";
        } else if (mode == 2) {
            tag = "two";
        } else if (mode == 3) {
            tag = flag ? "three-t" : "three-f";
        } else {
            tag = "other";
        }
        return "tag:" + tag;
    }

    public static void main(String[] args) {
        BigBean x = new BigBean(1, 2, 3, "p");
        BigBean y = new BigBean(1, 2, 3, "p");
        BigBean z = new BigBean(1, 2, 3, "q");
        z.s12 = null;
        BigBean w = new BigBean(1, 2, 3, "p");
        w.s12 = null;
        System.out.println("eq=" + x.equals(x) + "," + x.equals(y) + "," + x.equals(z) + "," + x.equals(w) + "," + w.equals(x));
        System.out.println("cl=" + catchWithLoop(Arrays.asList("aa", "bbb", "cccc"), false) + "," + catchWithLoop(Arrays.asList("aa", "bbb", "cccc"), true));
        System.out.println("nb=" + nestedBranchMerge(0, false) + "," + nestedBranchMerge(2, false) + "," + nestedBranchMerge(3, true) + "," + nestedBranchMerge(3, false) + "," + nestedBranchMerge(9, false));
    }
}
"#;

    for tc in available_toolchains() {
        run_differential_oracle(
            "readability_g",
            &tc,
            &["-g"],
            &[("demo/readability/ReadabilityOracle.java", src)],
            "demo.readability.ReadabilityOracle",
        );
        run_differential_oracle(
            "readability_nog",
            &tc,
            &["-g:none"],
            &[("demo/readability/ReadabilityOracle.java", src)],
            "demo.readability.ReadabilityOracle",
        );
    }

    // Also assert directly that decompiled BigBean.equals and catchWithLoop have ZERO state machines!
    let tc = available_toolchains().into_iter().next().unwrap();
    let work = temp_dir("readability_shape");
    let src_dir = work.join("src");
    let cls_dir = work.join("cls");
    fs::create_dir_all(src_dir.join("demo/readability")).unwrap();
    fs::create_dir_all(&cls_dir).unwrap();
    let java_p = src_dir.join("demo/readability/ReadabilityOracle.java");
    fs::write(&java_p, src).unwrap();
    let st = Command::new(&tc.javac)
        .args(["-g", "-d"])
        .arg(&cls_dir)
        .arg(&java_p)
        .status()
        .unwrap();
    assert!(st.success());

    let mut class_paths = Vec::new();
    collect_files_with_ext(&cls_dir, "class", &mut class_paths);
    let raw_bytes: Vec<Vec<u8>> = class_paths.iter().map(|p| fs::read(p).unwrap()).collect();
    let parsed: Vec<ClassFile<'_>> = raw_bytes
        .iter()
        .map(|b| ClassFile::parse(b).unwrap())
        .collect();
    let bundles = decompile_bundle(&parsed, &DecompileOptions::default()).unwrap();
    let (_, decompiled) = bundles
        .iter()
        .find(|(name, _)| name == "demo/readability/ReadabilityOracle")
        .expect("ReadabilityOracle bundle");
    assert!(
        !decompiled.contains("__jprism_state"),
        "expected ZERO state-machine fallbacks in Lombok equals / catch-loop:\n{decompiled}"
    );
    assert!(
        decompiled.contains("for (") && decompiled.contains("catch (Exception "),
        "expected structured loop inside catch block:\n{decompiled}"
    );
    assert!(
        !decompiled.contains("tag_1"),
        "expected Phi-chain coalescing to avoid tag_1..N explosion:\n{decompiled}"
    );

    let _ = fs::remove_dir_all(&work);
}





