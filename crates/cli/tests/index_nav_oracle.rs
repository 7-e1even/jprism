use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use jprism_index::{
    build_index, query_annotation_refs, query_callees, query_callers, query_class_refs,
    query_field_refs, query_find, query_hierarchy, query_outline, query_paths, resolve_class,
    resolve_field, resolve_method, BuildOptions, DispatchMode, FindKind, Index, ResolveClassResult,
    ResolveFieldResult, ResolveMethodResult,
};
use zip::write::SimpleFileOptions;
use zip::ZipWriter;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "jprism_index_nav_{}_{}_{}",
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

fn collect_class_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            collect_class_files(root, &p, out);
        } else if p.extension().and_then(|s| s.to_str()) == Some("class") {
            let rel = p
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, p));
        }
    }
}

fn compile_to_jar(work: &Path, sources: &[(&str, &str)], jar_name: &str) -> PathBuf {
    let src_dir = work.join("src");
    let cls_dir = work.join("cls");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&cls_dir).unwrap();

    let mut java_files = Vec::new();
    for (rel, code) in sources {
        let p = src_dir.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, code).unwrap();
        java_files.push(p);
    }

    let status = Command::new("javac")
        .arg("-encoding")
        .arg("UTF-8")
        .arg("-d")
        .arg(&cls_dir)
        .args(&java_files)
        .output()
        .expect("failed to run javac");
    assert!(
        status.status.success(),
        "javac failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );

    let jar_path = work.join(jar_name);
    let file = File::create(&jar_path).unwrap();
    let mut zip = ZipWriter::new(file);
    let mut classes = Vec::new();
    collect_class_files(&cls_dir, &cls_dir, &mut classes);
    for (rel, abs) in classes {
        zip.start_file(&rel, SimpleFileOptions::default()).unwrap();
        zip.write_all(&fs::read(abs).unwrap()).unwrap();
    }
    zip.finish().unwrap();
    jar_path
}

fn sample_sources() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "com/demo/Route.java",
            r#"
package com.demo;
import java.lang.annotation.*;

@Retention(RetentionPolicy.RUNTIME)
@Target({ElementType.TYPE, ElementType.METHOD})
public @interface Route {
    String value() default "";
}
"#,
        ),
        (
            "com/demo/CustomError.java",
            r#"
package com.demo;

public class CustomError extends RuntimeException {
    public CustomError(String msg) {
        super(msg);
    }
}
"#,
        ),
        (
            "com/demo/Handler.java",
            r#"
package com.demo;

public interface Handler {
    String handle(String cmd) throws Exception;
}
"#,
        ),
        (
            "com/demo/SinkHelper.java",
            r#"
package com.demo;

public class SinkHelper {
    public static String lastCmd;

    public static String runExec(String cmd) throws Exception {
        lastCmd = cmd;
        Process p = Runtime.getRuntime().exec(cmd);
        return String.valueOf(p.hashCode());
    }

    public static String readLast() {
        return lastCmd;
    }

    public static String touchBoth(String next) {
        String prev = lastCmd;
        lastCmd = next;
        return prev;
    }

    public static String overload(String a) {
        return a;
    }

    public static String overload(int a) {
        return Integer.toString(a);
    }
}
"#,
        ),
        (
            "com/demo/LiveHandler.java",
            r#"
package com.demo;

import java.util.function.Function;

public class LiveHandler implements Handler {
    @Override
    public String handle(String cmd) throws Exception {
        Function<String, String> prep = s -> s.trim();
        return SinkHelper.runExec(prep.apply(cmd));
    }
}
"#,
        ),
        (
            "com/demo/DeadHandler.java",
            r#"
package com.demo;

public class DeadHandler implements Handler {
    @Override
    public String handle(String cmd) throws Exception {
        return "dead:" + cmd;
    }
}
"#,
        ),
        (
            "com/demo/EntryController.java",
            r#"
package com.demo;

@Route("/api/v1")
public class EntryController {
    private final Handler handler;

    public static class NestedHelper {
        public static String tag(String s) {
            return "[" + s + "]";
        }
    }

    public EntryController() {
        this.handler = new LiveHandler();
    }

    @Route("/exec")
    public String dispatch(String input) throws Exception {
        Runnable r = () -> SinkHelper.overload(input);
        r.run();
        return handler.handle(NestedHelper.tag(input));
    }

    public String inspectTypes(Object obj) {
        Class<?> c = CustomError.class;
        if (obj instanceof CustomError) {
            CustomError e = (CustomError) obj;
            return e.getMessage() + c.getName();
        }
        try {
            if (obj == null) {
                throw new CustomError("nil");
            }
        } catch (CustomError ex) {
            return ex.getMessage();
        }
        return "ok";
    }

    public int unrelatedMethod(int x) {
        return x * 42 + 7;
    }
}
"#,
        ),
    ]
}

#[test]
fn index_roundtrip_rta_cha_lambda_paths_refs_and_cli_show() {
    let work = temp_dir("full_e2e");
    let jar = compile_to_jar(&work, &sample_sources(), "demo-app.jar");
    let idx_path = work.join("demo.jidx");

    // 1. Build index & verify binary `.jidx` round-trip!
    let (built, report) = build_index(&[jar.clone()], &BuildOptions::default()).unwrap();
    assert_eq!(report.parse_errors.len(), 0);
    assert!(report.classes_parsed >= 8); // 7 top-level + NestedHelper
    built.save_to_file(&idx_path).unwrap();

    let index = Index::load_from_file(&idx_path).unwrap();
    assert_eq!(index.classes.len(), built.classes.len());
    assert_eq!(index.methods.len(), built.methods.len());
    assert_eq!(index.call_out.edge_count(), built.call_out.edge_count());

    // 2. Flexible class resolution (Java dotted, JVM internal, simple, Outer.Inner!)
    let ResolveClassResult::Unique(entry_cid) = resolve_class(&index, "EntryController") else {
        panic!("expected unique EntryController");
    };
    let ResolveClassResult::Unique(nested_cid) =
        resolve_class(&index, "com.demo.EntryController.NestedHelper")
    else {
        panic!("expected Outer.Inner dotted resolution to find NestedHelper");
    };
    assert_eq!(
        index.class_name(nested_cid),
        "com/demo/EntryController$NestedHelper"
    );

    // 3. RTA vs CHA vs Strict virtual dispatch verification!
    let ResolveMethodResult::Matched(dispatch_ms) =
        resolve_method(&index, "EntryController#dispatch")
    else {
        panic!("expected EntryController#dispatch");
    };
    assert_eq!(dispatch_ms.len(), 1);

    let callees_strict = query_callees(&index, &dispatch_ms, DispatchMode::Strict, 1, 50);
    let strict_names: Vec<&str> = callees_strict
        .hits
        .iter()
        .map(|h| h.method.as_str())
        .collect();
    // Direct interface target + lambda$dispatch$0 must appear, concrete impls must NOT in strict!
    assert!(
        strict_names.iter().any(|s| s.contains("Handler#handle")),
        "missing Handler#handle in strict callees: {strict_names:?}"
    );
    assert!(
        strict_names.iter().any(|s| s.contains("lambda$dispatch")),
        "missing invokedynamic lambda target in strict callees: {strict_names:?}"
    );
    assert!(!strict_names.iter().any(|s| s.contains("LiveHandler#handle")));
    assert!(!strict_names.iter().any(|s| s.contains("DeadHandler#handle")));

    let callees_rta = query_callees(&index, &dispatch_ms, DispatchMode::Rta, 1, 50);
    let rta_names: Vec<&str> = callees_rta.hits.iter().map(|h| h.method.as_str()).collect();
    assert!(
        rta_names.iter().any(|s| s.contains("LiveHandler#handle")),
        "RTA must include instantiated LiveHandler#handle: {rta_names:?}"
    );
    assert!(
        !rta_names.iter().any(|s| s.contains("DeadHandler#handle")),
        "RTA must filter uninstantiated DeadHandler#handle: {rta_names:?}"
    );
    assert_eq!(callees_rta.filtered_uninstantiated, 1);

    let callees_cha = query_callees(&index, &dispatch_ms, DispatchMode::Cha, 1, 50);
    let cha_names: Vec<&str> = callees_cha.hits.iter().map(|h| h.method.as_str()).collect();
    assert!(cha_names.iter().any(|s| s.contains("LiveHandler#handle")));
    assert!(cha_names.iter().any(|s| s.contains("DeadHandler#handle")));

    // 4. Polymorphic `callers` on LiveHandler#handle finds EntryController#dispatch via interface!
    let ResolveMethodResult::Matched(live_handle) = resolve_method(&index, "LiveHandler.handle")
    else {
        panic!("expected LiveHandler.handle");
    };
    let callers_live = query_callers(&index, &live_handle, DispatchMode::Rta, 1, 50);
    assert!(
        callers_live
            .hits
            .iter()
            .any(|h| h.method.contains("EntryController#dispatch") && h.polymorphic),
        "expected polymorphic caller EntryController#dispatch: {:?}",
        callers_live.hits
    );

    // 5. Bidirectional shortest call path: EntryController#dispatch -> LiveHandler#handle -> SinkHelper#runExec -> Runtime#exec!
    let ResolveMethodResult::Matched(runtime_exec) =
        resolve_method(&index, "java.lang.Runtime#exec")
    else {
        panic!("expected external java.lang.Runtime#exec to be indexed");
    };
    let path_res = query_paths(
        &index,
        &dispatch_ms,
        &runtime_exec,
        DispatchMode::Rta,
        8,
        5,
    );
    assert!(
        !path_res.paths.is_empty(),
        "expected path from EntryController#dispatch to Runtime#exec"
    );
    let first_path = &path_res.paths[0];
    assert_eq!(first_path.hops, 3);
    assert!(first_path.steps[0].method.contains("EntryController#dispatch"));
    assert!(first_path.steps[1].method.contains("LiveHandler#handle"));
    assert!(first_path.steps[2].method.contains("SinkHelper#runExec"));
    assert!(first_path.steps[3].method.contains("java.lang.Runtime#exec"));

    // Lambda path: EntryController#dispatch -> lambda$dispatch$0 -> SinkHelper#overload(String)!
    let ResolveMethodResult::Matched(overload_str) =
        resolve_method(&index, "SinkHelper#overload(String)")
    else {
        panic!("expected human param match SinkHelper#overload(String)");
    };
    assert_eq!(overload_str.len(), 1);
    let lambda_path = query_paths(
        &index,
        &dispatch_ms,
        &overload_str,
        DispatchMode::Strict,
        5,
        3,
    );
    assert!(
        !lambda_path.paths.is_empty(),
        "expected lambda path to SinkHelper#overload(String)"
    );
    assert_eq!(lambda_path.paths[0].hops, 2);

    // Overload union without param spec
    let ResolveMethodResult::Matched(all_overloads) = resolve_method(&index, "SinkHelper#overload")
    else {
        panic!("expected both overloads grouped");
    };
    assert_eq!(all_overloads.len(), 2);

    // 6. Hierarchy query on Handler interface
    let ResolveClassResult::Unique(handler_cid) = resolve_class(&index, "com.demo.Handler") else {
        panic!("expected Handler");
    };
    let hier = query_hierarchy(&index, handler_cid, true, true, 4, 50);
    assert_eq!(hier.total_subtypes, 2);
    // LiveHandler (instantiated) sorted before DeadHandler (not instantiated)!
    assert_eq!(hier.subtypes[0].class_name, "com.demo.LiveHandler");
    assert!(hier.subtypes[0].instantiated);
    assert_eq!(hier.subtypes[1].class_name, "com.demo.DeadHandler");
    assert!(!hier.subtypes[1].instantiated);

    // 7. Field refs: [R], [W], [RW]
    let ResolveFieldResult::Unique(last_cmd_fid) = resolve_field(&index, "SinkHelper#lastCmd")
    else {
        panic!("expected SinkHelper#lastCmd");
    };
    let frefs = query_field_refs(&index, last_cmd_fid, 50);
    assert!(frefs
        .hits
        .iter()
        .any(|h| h.kind == "W" && h.site.contains("runExec")));
    assert!(frefs
        .hits
        .iter()
        .any(|h| h.kind == "R" && h.site.contains("readLast")));
    assert!(frefs
        .hits
        .iter()
        .any(|h| h.kind == "RW" && h.site.contains("touchBoth")));

    // 8. Annotation refs & `@Route` find with extracted string value!
    let ResolveClassResult::Unique(route_cid) = resolve_class(&index, "@Route") else {
        panic!("expected @Route");
    };
    let arefs = query_annotation_refs(&index, route_cid, 50);
    assert_eq!(arefs.total_refs, 2);
    assert!(arefs
        .hits
        .iter()
        .any(|h| h.kind == "class" && h.detail.as_deref() == Some("\"/api/v1\"")));
    assert!(arefs
        .hits
        .iter()
        .any(|h| h.kind == "method" && h.detail.as_deref() == Some("\"/exec\"")));

    let find_route = query_find(&index, "@Route", FindKind::All, false, 50);
    assert_eq!(find_route.total_matches, 2);

    // 9. Class type refs on CustomError (`new`, `catch`, `cast`, `instanceof`, `class`)
    let ResolveClassResult::Unique(err_cid) = resolve_class(&index, "CustomError") else {
        panic!("expected CustomError");
    };
    let crefs = query_class_refs(&index, err_cid, 50);
    let type_hit = crefs
        .hits
        .iter()
        .find(|h| h.kind == "type" && h.site.contains("inspectTypes"))
        .expect("expected type ref from inspectTypes");
    let detail = type_hit.detail.as_deref().unwrap_or("");
    for tag in ["new", "cast", "instanceof", "catch", "class"] {
        assert!(
            detail.contains(tag),
            "expected '{tag}' in type ref detail '{detail}'"
        );
    }

    // 10. Outline query
    let outline = query_outline(&index, entry_cid, false);
    assert_eq!(outline.annotations.len(), 1);
    assert_eq!(outline.annotations[0].value.as_deref(), Some("\"/api/v1\""));
    assert!(outline.methods.iter().any(|m| m.name == "dispatch" && m.code_bytes > 0));

    // 11. End-to-end CLI test: `jprism index`, `jprism nav path --json`, `jprism nav show` (single method & full class) + `JPRISM_INDEX` env!
    let jprism_bin = env!("CARGO_BIN_EXE_jprism");
    let cli_idx = work.join("cli.jidx");

    let out_idx = Command::new(jprism_bin)
        .args(["index", jar.to_str().unwrap(), "-o", cli_idx.to_str().unwrap(), "--json"])
        .output()
        .expect("failed to run jprism index");
    assert!(
        out_idx.status.success(),
        "jprism index failed: {}",
        String::from_utf8_lossy(&out_idx.stderr)
    );
    let idx_json: serde_json::Value = serde_json::from_slice(&out_idx.stdout).unwrap();
    assert!(idx_json["classes_parsed"].as_u64().unwrap() >= 8);

    // Test `JPRISM_INDEX` env var + `nav path --json`
    let out_path = Command::new(jprism_bin)
        .env("JPRISM_INDEX", &cli_idx)
        .args([
            "nav",
            "--json",
            "path",
            "--from",
            "EntryController#dispatch",
            "--to",
            "java.lang.Runtime",
        ])
        .output()
        .expect("failed to run jprism nav path");
    assert!(
        out_path.status.success(),
        "jprism nav path failed: {}",
        String::from_utf8_lossy(&out_path.stderr)
    );
    let path_json: serde_json::Value = serde_json::from_slice(&out_path.stdout).unwrap();
    assert!(
        !path_json["paths"].as_array().unwrap().is_empty(),
        "expected class-level sink path in CLI JSON: {path_json}"
    );

    // Test `nav show` single method (must contain `dispatch` body and NOT `unrelatedMethod`!)
    let out_show_m = Command::new(jprism_bin)
        .args([
            "nav",
            "show",
            "com.demo.EntryController#dispatch",
            "-i",
            cli_idx.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run jprism nav show method");
    assert!(
        out_show_m.status.success(),
        "jprism nav show method failed: {}",
        String::from_utf8_lossy(&out_show_m.stderr)
    );
    let show_m_txt = String::from_utf8_lossy(&out_show_m.stdout);
    assert!(
        show_m_txt.contains("dispatch") && show_m_txt.contains("handler.handle"),
        "single-method show missing expected code:\n{show_m_txt}"
    );
    assert!(
        !show_m_txt.contains("unrelatedMethod"),
        "single-method show leaked unrelatedMethod:\n{show_m_txt}"
    );

    // Test `nav show` full class (must inline NestedHelper inner class cleanly!)
    let out_show_c = Command::new(jprism_bin)
        .args([
            "nav",
            "show",
            "EntryController",
            "-i",
            cli_idx.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run jprism nav show class");
    assert!(
        out_show_c.status.success(),
        "jprism nav show class failed: {}",
        String::from_utf8_lossy(&out_show_c.stderr)
    );
    let show_c_txt = String::from_utf8_lossy(&out_show_c.stdout);
    assert!(
        show_c_txt.contains("class EntryController")
            && show_c_txt.contains("class NestedHelper")
            && show_c_txt.contains("unrelatedMethod"),
        "full-class show missing expected declarations:\n{show_c_txt}"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn index_loose_class_files_and_nested_war_e2e() {
    let work = temp_dir("class_and_war");
    let src_dir = work.join("src");
    let cls_dir = work.join("cls");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&cls_dir).unwrap();

    let backend_src = src_dir.join("com/web/BackendSvc.java");
    let web_src = src_dir.join("com/web/WebAction.java");
    fs::create_dir_all(backend_src.parent().unwrap()).unwrap();
    fs::write(
        &backend_src,
        r#"
package com.web;

public class BackendSvc {
    public static class Helper {
        public static String clean(String s) {
            return s.trim();
        }
    }

    public String execCmd(String raw) throws Exception {
        return Runtime.getRuntime().exec(Helper.clean(raw)).toString();
    }
}
"#,
    )
    .unwrap();
    fs::write(
        &web_src,
        r#"
package com.web;

public class WebAction {
    public String doPost(String input) throws Exception {
        return new BackendSvc().execCmd(input);
    }
}
"#,
    )
    .unwrap();

    let status = Command::new("javac")
        .arg("-encoding")
        .arg("UTF-8")
        .arg("-d")
        .arg(&cls_dir)
        .args([&backend_src, &web_src])
        .output()
        .expect("javac failed");
    assert!(status.status.success());

    let jprism_bin = env!("CARGO_BIN_EXE_jprism");

    // 1. Separate loose `.class` files (outer + `$Helper` passed individually!)
    let cls_idx = work.join("loose.jidx");
    let backend_cls = cls_dir.join("com/web/BackendSvc.class");
    let helper_cls = cls_dir.join("com/web/BackendSvc$Helper.class");
    let web_cls = cls_dir.join("com/web/WebAction.class");
    let out = Command::new(jprism_bin)
        .args([
            "index",
            backend_cls.to_str().unwrap(),
            helper_cls.to_str().unwrap(),
            web_cls.to_str().unwrap(),
            "-o",
            cls_idx.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "loose .class index failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let show_loose = Command::new(jprism_bin)
        .args(["nav", "-i", cls_idx.to_str().unwrap(), "show", "BackendSvc"])
        .output()
        .unwrap();
    assert!(show_loose.status.success());
    let show_loose_txt = String::from_utf8_lossy(&show_loose.stdout);
    assert!(
        show_loose_txt.contains("class BackendSvc") && show_loose_txt.contains("class Helper"),
        "expected loose .class show to inline separate Helper.class:\n{show_loose_txt}"
    );

    // 2. Real `.war` with `WEB-INF/classes/com/web/WebAction.class` + nested `WEB-INF/lib/backend.jar`!
    let nested_jar_path = work.join("backend.jar");
    {
        let jf = File::create(&nested_jar_path).unwrap();
        let mut zw = ZipWriter::new(jf);
        for rel in ["com/web/BackendSvc.class", "com/web/BackendSvc$Helper.class"] {
            zw.start_file(rel, SimpleFileOptions::default()).unwrap();
            zw.write_all(&fs::read(cls_dir.join(rel)).unwrap()).unwrap();
        }
        zw.finish().unwrap();
    }
    let war_path = work.join("app.war");
    {
        let wf = File::create(&war_path).unwrap();
        let mut zw = ZipWriter::new(wf);
        zw.start_file("WEB-INF/web.xml", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(b"<web-app/>").unwrap();
        zw.start_file(
            "WEB-INF/classes/com/web/WebAction.class",
            SimpleFileOptions::default(),
        )
        .unwrap();
        zw.write_all(&fs::read(&web_cls).unwrap()).unwrap();
        zw.start_file("WEB-INF/lib/backend.jar", SimpleFileOptions::default())
            .unwrap();
        zw.write_all(&fs::read(&nested_jar_path).unwrap()).unwrap();
        zw.finish().unwrap();
    }

    let war_idx = work.join("war.jidx");
    let out_war = Command::new(jprism_bin)
        .args(["index", war_path.to_str().unwrap(), "-o", war_idx.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out_war.status.success(),
        "WAR index failed: {}",
        String::from_utf8_lossy(&out_war.stderr)
    );

    // Cross-boundary path inside WAR: WEB-INF/classes -> WEB-INF/lib/backend.jar -> Runtime#exec!
    let war_path_out = Command::new(jprism_bin)
        .args([
            "nav",
            "-i",
            war_idx.to_str().unwrap(),
            "path",
            "--from",
            "WebAction#doPost",
            "--to",
            "java.lang.Runtime#exec",
        ])
        .output()
        .unwrap();
    assert!(war_path_out.status.success());
    let path_txt = String::from_utf8_lossy(&war_path_out.stdout);
    assert!(
        path_txt.contains("WebAction#doPost")
            && path_txt.contains("BackendSvc#execCmd")
            && path_txt.contains("java.lang.Runtime#exec"),
        "expected cross-WAR path:\n{path_txt}"
    );

    // `nav show` directly from BOTH `WEB-INF/classes` AND nested `WEB-INF/lib/backend.jar`!
    let show_web = Command::new(jprism_bin)
        .args(["nav", "-i", war_idx.to_str().unwrap(), "show", "WebAction#doPost"])
        .output()
        .unwrap();
    assert!(show_web.status.success());
    assert!(String::from_utf8_lossy(&show_web.stdout).contains("execCmd"));

    let show_nested = Command::new(jprism_bin)
        .args(["nav", "-i", war_idx.to_str().unwrap(), "show", "BackendSvc"])
        .output()
        .unwrap();
    assert!(show_nested.status.success());
    let show_nested_txt = String::from_utf8_lossy(&show_nested.stdout);
    assert!(
        show_nested_txt.contains("class BackendSvc")
            && show_nested_txt.contains("class Helper"),
        "expected nested WAR JAR class show to work:\n{show_nested_txt}"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn index_abstract_superclass_and_default_interface_dispatch_and_ann_value_find() {
    let work = temp_dir("abstract_default_dispatch");
    let sources = vec![
        (
            "com/poly/Endpoint.java",
            r#"
package com.poly;
import java.lang.annotation.*;

@Retention(RetentionPolicy.RUNTIME)
public @interface Endpoint {
    String path();
}
"#,
        ),
        (
            "com/poly/Processor.java",
            r#"
package com.poly;

public interface Processor {
    default String process(String s) throws Exception {
        return Sink.fire("default:" + s);
    }
}
"#,
        ),
        (
            "com/poly/Sink.java",
            r#"
package com.poly;

public class Sink {
    public static String fire(String cmd) throws Exception {
        return Runtime.getRuntime().exec(cmd).toString();
    }
}
"#,
        ),
        (
            "com/poly/AbstractTemplate.java",
            r#"
package com.poly;

public abstract class AbstractTemplate implements Processor {
    @Override
    public String process(String s) throws Exception {
        return Sink.fire("template:" + transform(s));
    }

    protected abstract String transform(String s);
}
"#,
        ),
        (
            "com/poly/ConcreteChild.java",
            r#"
package com.poly;

public class ConcreteChild extends AbstractTemplate {
    @Override
    protected String transform(String s) {
        return s.trim();
    }
}
"#,
        ),
        (
            "com/poly/DefaultUsingChild.java",
            r#"
package com.poly;

public class DefaultUsingChild implements Processor {
}
"#,
        ),
        (
            "com/poly/Driver.java",
            r#"
package com.poly;

public class Driver {
    @Endpoint(path = "/v2/trigger")
    public String runTemplate(Processor p, String input) throws Exception {
        Processor live1 = new ConcreteChild();
        Processor live2 = new DefaultUsingChild();
        return p.process(input) + live1.toString() + live2.toString();
    }
}
"#,
        ),
    ];

    let jar = compile_to_jar(&work, &sources, "poly.jar");
    let (index, _) = build_index(&[jar], &BuildOptions::default()).unwrap();

    // 1. ConcreteChild inherits `process` from AbstractTemplate, DefaultUsingChild inherits `default process` from Processor!
    let ResolveMethodResult::Matched(driver_ms) = resolve_method(&index, "Driver#runTemplate")
    else {
        panic!("expected Driver#runTemplate");
    };
    let callees_rta = query_callees(&index, &driver_ms, DispatchMode::Rta, 1, 50);
    let names: Vec<&str> = callees_rta.hits.iter().map(|h| h.method.as_str()).collect();
    assert!(
        names.iter().any(|s| s.contains("AbstractTemplate#process")),
        "expected inherited AbstractTemplate#process via instantiated ConcreteChild: {names:?}"
    );
    assert!(
        names.iter().any(|s| s.contains("Processor#process")),
        "expected default interface method Processor#process via DefaultUsingChild: {names:?}"
    );

    // 2. End-to-end RTA path Driver#runTemplate -> AbstractTemplate#process -> Sink#fire -> Runtime#exec
    let ResolveMethodResult::Matched(sink_ms) = resolve_method(&index, "java.lang.Runtime#exec")
    else {
        panic!("expected Runtime#exec");
    };
    let paths = query_paths(&index, &driver_ms, &sink_ms, DispatchMode::Rta, 6, 5);
    assert!(
        paths.paths.iter().any(|p| p
            .steps
            .iter()
            .any(|st| st.method.contains("AbstractTemplate#process"))),
        "expected path through AbstractTemplate#process: {:?}",
        paths.paths
    );

    // 3. Generic annotation value search: `@*trigger*` finds `@Endpoint("/v2/trigger")`!
    let find_val = query_find(&index, "@*trigger*", FindKind::All, false, 20);
    assert_eq!(find_val.total_matches, 1);
    assert!(find_val.hits[0].symbol.contains("Driver#runTemplate"));
    assert_eq!(
        find_val.hits[0].detail.as_deref(),
        Some("@Endpoint(\"/v2/trigger\")")
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn nav_show_inlines_double_brace_anons_multi_target_and_bare_field_refs() {
    let work = temp_dir("nav_ux_e2e");
    let mut sources = sample_sources();
    sources.push((
        "com/demo/AccessConfig.java",
        r#"
package com.demo;

import java.util.*;

public class AccessConfig {
    static final String[] COMMON = new String[]{"home/index", "home/ping"};
    public static final List<String> ALLOWED_URIS = new ArrayList<String>() {{
        for (String c : COMMON) {
            add("/rest/html/" + c);
            add("/rest/json/" + c);
        }
    }};
    public static final Map<String, String> ROLES = Collections.unmodifiableMap(new HashMap<String, String>() {{
        put("admin", "all");
        put("guest", "read");
    }});
}
"#,
    ));

    let jar = compile_to_jar(&work, &sources, "ux-demo.jar");
    let idx_path = work.join("ux.jidx");
    let (built, report) = build_index(&[jar], &BuildOptions::default()).unwrap();
    assert_eq!(report.parse_errors.len(), 0);
    built.save_to_file(&idx_path).unwrap();

    let bin = env!("CARGO_BIN_EXE_jprism");

    // 1. `Class#static` alias + inlined double-brace anonymous classes in `nav show`!
    let show_clinit = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["show", "com.demo.AccessConfig#static"])
        .output()
        .unwrap();
    assert!(
        show_clinit.status.success(),
        "nav show #static failed: {}",
        String::from_utf8_lossy(&show_clinit.stderr)
    );
    let clinit_out = String::from_utf8_lossy(&show_clinit.stdout);
    assert!(
        clinit_out.contains("/rest/html/") && clinit_out.contains("\"admin\""),
        "expected inlined double-brace anonymous initializer contents in static block:\n{clinit_out}"
    );
    assert!(
        !clinit_out.contains("new AccessConfig$1") && !clinit_out.contains("new AccessConfig$2"),
        "expected AccessConfig$1/$2 to be inlined, not raw ctor calls:\n{clinit_out}"
    );

    // 2. All overloads shown by default for `SinkHelper#overload`, with overload count header
    let show_ov = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["show", "SinkHelper#overload"])
        .output()
        .unwrap();
    assert!(show_ov.status.success());
    let ov_out = String::from_utf8_lossy(&show_ov.stdout);
    assert!(
        ov_out.contains("(2 overloads)")
            && ov_out.contains("overload(String")
            && ov_out.contains("overload(int"),
        "expected both overloads in single nav show:\n{ov_out}"
    );

    // 3. Copy-pasted signature with `-> ReturnType` narrows to one exact overload
    let show_exact = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["show", "SinkHelper#overload(String) -> String"])
        .output()
        .unwrap();
    assert!(
        show_exact.status.success(),
        "nav show with -> ReturnType failed: {}",
        String::from_utf8_lossy(&show_exact.stderr)
    );
    let exact_out = String::from_utf8_lossy(&show_exact.stdout);
    assert!(exact_out.contains("overload(String"));
    assert!(!exact_out.contains("overload(int"));

    // 4. Multi-target `nav show` in `--json` mode returns an array of 2 objects
    let show_multi = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["--json", "show", "SinkHelper#readLast", "SinkHelper#touchBoth"])
        .output()
        .unwrap();
    assert!(
        show_multi.status.success(),
        "multi-target nav show failed: {}",
        String::from_utf8_lossy(&show_multi.stderr)
    );
    let parsed: serde_json::Value =
        serde_json::from_slice(&show_multi.stdout).expect("valid JSON array");
    assert_eq!(parsed.as_array().map(|a| a.len()), Some(2));

    // 5. Bare field name in `nav refs` resolves uniquely!
    let bare_refs = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["refs", "lastCmd"])
        .output()
        .unwrap();
    assert!(
        bare_refs.status.success(),
        "bare field nav refs failed: {}",
        String::from_utf8_lossy(&bare_refs.stderr)
    );
    let refs_out = String::from_utf8_lossy(&bare_refs.stdout);
    assert!(
        refs_out.contains("com.demo.SinkHelper#lastCmd") && refs_out.contains("SinkHelper#runExec"),
        "expected SinkHelper#lastCmd references:\n{refs_out}"
    );

    // 6. Unknown bare symbol in `nav refs` provides fuzzy `nav find` hint
    let miss_refs = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["refs", "runExec"])
        .output()
        .unwrap();
    assert!(!miss_refs.status.success());
    let miss_err = String::from_utf8_lossy(&miss_refs.stderr);
    assert!(
        miss_err.contains("jprism nav find") && miss_err.contains("runExec"),
        "expected fuzzy hint for non-field symbol:\n{miss_err}"
    );

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn cli_index_add_method_glob_and_broken_pipe_clean_exit() {
    let work = temp_dir("index_add_glob_pipe");
    let lib_a_sources = vec![(
        "com/demo/DepUtil.java",
        r#"
package com.demo;
public class DepUtil {
    public static String getPathInfo(String raw) { return "info:" + raw; }
    public static String getPathSegments(String raw, boolean decode) { return decode ? raw.trim() : raw; }
    public static String normalizeHeader(String h) { return h.toLowerCase(); }
}
"#,
    )];
    let jar_a = compile_to_jar(&work.join("a"), &lib_a_sources, "dep-util.jar");

    // Compile jar_b against jar_a so DepUtil is an external reference when only jar_b is indexed!
    let b_work = work.join("b");
    let b_src = b_work.join("src");
    let b_cls = b_work.join("cls");
    fs::create_dir_all(b_src.join("com/demo")).unwrap();
    fs::create_dir_all(&b_cls).unwrap();
    fs::write(
        b_src.join("com/demo/AppEntry.java"),
        r#"
package com.demo;
public class AppEntry {
    public String dispatch(String uri) {
        return DepUtil.getPathInfo(DepUtil.getPathSegments(uri, true));
    }
}
"#,
    )
    .unwrap();
    let st = Command::new("javac")
        .args(["-g", "-cp"])
        .arg(&jar_a)
        .args(["-d"])
        .arg(&b_cls)
        .arg(b_src.join("com/demo/AppEntry.java"))
        .status()
        .unwrap();
    assert!(st.success(), "javac AppEntry failed");

    let jar_b = b_work.join("app-entry.jar");
    let st = Command::new("jar")
        .arg("cf")
        .arg(&jar_b)
        .arg("-C")
        .arg(&b_cls)
        .arg(".")
        .status()
        .unwrap();
    assert!(st.success(), "jar app-entry failed");

    let bin = env!("CARGO_BIN_EXE_jprism");
    let idx_path = work.join("incremental.jidx");

    // 1. Index only jar_b via `--add` (creating new .jidx): `DepUtil` is external with `--add` hint!
    let idx1 = Command::new(bin)
        .args(["index", "--add"])
        .arg(&jar_b)
        .args(["-o"])
        .arg(&idx_path)
        .output()
        .unwrap();
    assert!(
        idx1.status.success(),
        "initial index --add failed: {}",
        String::from_utf8_lossy(&idx1.stderr)
    );

    let ext_show = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["show", "com.demo.DepUtil"])
        .output()
        .unwrap();
    assert!(!ext_show.status.success());
    let ext_err = String::from_utf8_lossy(&ext_show.stderr);
    assert!(
        ext_err.contains("is external") && ext_err.contains("jprism index --add"),
        "expected actionable --add hint on external class:\n{ext_err}"
    );

    // 2. Incrementally `--add` jar_a into the same .jidx: both jars + cross-JAR callers work!
    let idx2 = Command::new(bin)
        .args(["index", "--add"])
        .arg(&jar_a)
        .args(["-o"])
        .arg(&idx_path)
        .output()
        .unwrap();
    assert!(
        idx2.status.success(),
        "second index --add failed: {}",
        String::from_utf8_lossy(&idx2.stderr)
    );

    // 3. Method wildcard glob in `nav show`: `DepUtil#*Path*` matches both Path methods, omits normalizeHeader!
    let glob_show = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["show", "com.demo.DepUtil#*Path*"])
        .output()
        .unwrap();
    assert!(
        glob_show.status.success(),
        "glob nav show failed: {}",
        String::from_utf8_lossy(&glob_show.stderr)
    );
    let glob_out = String::from_utf8_lossy(&glob_show.stdout);
    assert!(
        glob_out.contains("(2 methods)")
            && glob_out.contains("getPathInfo(")
            && glob_out.contains("getPathSegments(")
            && !glob_out.contains("normalizeHeader("),
        "unexpected glob show output:\n{glob_out}"
    );

    // Cross-JAR caller edge from jar_b -> jar_a works in the unified index!
    let callers = Command::new(bin)
        .args(["nav", "-i"])
        .arg(&idx_path)
        .args(["callers", "com.demo.DepUtil#*Path*"])
        .output()
        .unwrap();
    assert!(callers.status.success());
    let callers_out = String::from_utf8_lossy(&callers.stdout);
    assert!(
        callers_out.contains("com.demo.AppEntry#dispatch"),
        "expected cross-JAR caller after index --add:\n{callers_out}"
    );

    // 4. Broken pipe test: close stdout early while streaming large output -> exit 0, zero panic!
    use std::io::Read as _;
    use std::process::Stdio;
    let mut cmd = Command::new(bin);
    cmd.args(["nav", "-i"]).arg(&idx_path).arg("show");
    for _ in 0..300 {
        cmd.arg("com.demo.DepUtil");
    }
    let mut child = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut first_byte = [0u8; 1];
    stdout.read_exact(&mut first_byte).unwrap();
    drop(stdout); // closes read end of pipe -> child hits BrokenPipe on subsequent writes

    let mut stderr_str = String::new();
    child
        .stderr
        .take()
        .unwrap()
        .read_to_string(&mut stderr_str)
        .unwrap();
    let status = child.wait().unwrap();
    assert!(
        status.success(),
        "expected clean exit 0 on broken pipe, got {status:?}, stderr:\n{stderr_str}"
    );
    assert!(
        stderr_str.trim().is_empty(),
        "expected no panic/error on stderr after broken pipe, got:\n{stderr_str}"
    );

    let _ = fs::remove_dir_all(&work);
}
