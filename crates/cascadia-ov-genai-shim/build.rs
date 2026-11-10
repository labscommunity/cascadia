//! Build script.
//!
//! Two paths:
//!
//! * `--features openvino` ON — compile `cpp/shim.cpp` against the OV
//!   GenAI C++ headers and link against `libopenvino_genai`. Requires
//!   `INTEL_OPENVINO_DIR` to point at an OV install with the genai SDK.
//! * default — emit a no-op build (the Rust stub implementation provides
//!   the full API surface returning runtime errors).

fn main() {
    if std::env::var_os("CARGO_FEATURE_OPENVINO").is_none() {
        // No-op stub build.
        return;
    }

    let ov_root = match std::env::var("INTEL_OPENVINO_DIR") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => panic!(
            "\n\
            ────────────────────────────────────────────────────────────\n\
            cascadia: building with `--features openvino` but INTEL_OPENVINO_DIR is not set.\n\n\
            Point it at an OpenVINO GenAI 2026.2+ SDK install, e.g.:\n\n\
            \x20 INTEL_OPENVINO_DIR=/opt/intel/openvino_genai_2026.5.0.0 \\\n\
            \x20   cargo build --release -p cascadia --features openvino\n\n\
            Don't have the SDK yet? See INSTALL.md (\"OpenVINO GenAI SDK\")\n\
            or run scripts/setup-openvino.sh (Linux) / setup-openvino.ps1 (Windows).\n\
            To build without OpenVINO (stub mode), drop `--features openvino`.\n\
            ────────────────────────────────────────────────────────────\n"
        ),
    };

    // Fail early with an actionable message if the path is set but wrong.
    // A bad INTEL_OPENVINO_DIR otherwise surfaces as an opaque
    // missing-header compile error or a link failure deep in cc/ld.
    let runtime_include_dir = format!("{ov_root}/runtime/include");
    if !std::path::Path::new(&runtime_include_dir).is_dir() {
        panic!(
            "\n\
            ────────────────────────────────────────────────────────────\n\
            cascadia: INTEL_OPENVINO_DIR={ov_root:?} does not look like an\n\
            OpenVINO GenAI SDK — expected to find `runtime/include/` under it.\n\n\
            Check the path points at the *extracted SDK root* (the directory\n\
            that contains `runtime/`, `setupvars.sh`, etc.), not a parent or\n\
            an archive. See INSTALL.md for the expected layout.\n\
            ────────────────────────────────────────────────────────────\n"
        );
    }

    let runtime_include = format!("{ov_root}/runtime/include");
    let genai_include = format!("{ov_root}/runtime/include/openvino/genai");
    // openvino/core/parallel.hpp (used by the gemv-offload extension op)
    // includes TBB headers; the SDK ships them under runtime/3rdparty.
    let tbb_include = format!("{ov_root}/runtime/3rdparty/tbb/include");
    // OpenVINO 2026.x Windows ships .lib files under lib/intel64/Release
    // (and lib/intel64/Debug); Linux ships them directly under
    // lib/intel64. Add both paths; the linker picks whichever resolves.
    let runtime_lib_root = format!("{ov_root}/runtime/lib/intel64");
    let runtime_lib_release = format!("{ov_root}/runtime/lib/intel64/Release");

    // Optional oneDNN embedding for the gemv-offload op (the spike's
    // parity-throughput endgame): point DNNL_DIR at an extracted oneDNN
    // install (include/ + lib/dnnl.lib + bin/dnnl.dll — use a TBB-runtime
    // build so dnnl threads share the OV plugin's tbb12). Absent = the op
    // keeps its own kernels only.
    let dnnl_dir = std::env::var("DNNL_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty());

    let mut build = cc::Build::new();
    build.cpp(true).std("c++17");
    // gemv_offload.cpp uses AVX2/FMA + AVX-VNNI intrinsics behind a runtime
    // guard; GCC/Clang additionally need the target flags at COMPILE time
    // (MSVC compiles intrinsics without arch flags). GCC >= 11 for -mavxvnni.
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("x86_64") && !target.contains("msvc") {
        build.flag("-mavx2").flag("-mfma").flag("-mavxvnni");
    }
    build
        .file("cpp/shim.cpp")
        .file("cpp/gemv_offload.cpp")
        .include(&runtime_include)
        .include(&genai_include)
        .include(&tbb_include);
    if let Some(d) = &dnnl_dir {
        build.include(format!("{d}/include"));
        build.define("CASCADIA_HAVE_DNNL", None);
    }
    build.compile("cascadia_ov_genai_shim");

    println!("cargo:rustc-link-search=native={runtime_lib_release}");
    println!("cargo:rustc-link-search=native={runtime_lib_root}");
    // macOS arm64 SDKs ship the dylibs under lib/arm64/Release (CPU only; no Intel GPU runtime).
    println!("cargo:rustc-link-search=native={ov_root}/runtime/lib/arm64/Release");
    // ov::parallel_for (gemv-offload extension) inlines TBB calls; the SDK
    // ships the import libs under runtime/3rdparty/tbb/lib (Windows) and the
    // shared objects under .../tbb/lib/intel64 (Linux archives).
    println!("cargo:rustc-link-search=native={ov_root}/runtime/3rdparty/tbb/lib");
    println!("cargo:rustc-link-search=native={ov_root}/runtime/3rdparty/tbb/lib/intel64");
    println!("cargo:rustc-link-lib=dylib=openvino_genai");
    println!("cargo:rustc-link-lib=dylib=openvino");
    // Windows SDKs ship tbb12.lib; Linux OV archives ship libtbb.so.12
    // (linker name `tbb`).
    if std::env::var("TARGET")
        .unwrap_or_default()
        .contains("windows")
    {
        println!("cargo:rustc-link-lib=dylib=tbb12");
    } else {
        println!("cargo:rustc-link-lib=dylib=tbb");
    }
    if let Some(d) = &dnnl_dir {
        println!("cargo:rustc-link-search=native={d}/lib");
        println!("cargo:rustc-link-lib=dylib=dnnl");
    }
    // macOS: the SDK dylibs have `@rpath/` install names, so a binary without
    // an LC_RPATH only starts with DYLD_LIBRARY_PATH set, which SIP strips when
    // the process is launched through a system binary such as `nohup`. Embed
    // the lib and TBB dirs (libopenvino's own rpath misses tbb/lib). Gated on
    // the TARGET os; Linux and Windows are unchanged. `rustc-link-arg` only
    // reaches this package's own test binaries, so the dirs also go out as
    // `links` metadata (DEP_CASCADIA_OV_GENAI_SHIM_RPATH) for the `cascadia`
    // bin crate's build script to embed.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // arm64 is the supported macOS SDK; an Intel-layout SDK's intel64 dir is kept if present.
        let mut rpath = vec![
            format!("{ov_root}/runtime/lib/arm64/Release"),
            format!("{ov_root}/runtime/lib/intel64/Release"),
            format!("{ov_root}/runtime/3rdparty/tbb/lib"),
        ];
        if let Some(d) = &dnnl_dir {
            rpath.push(format!("{d}/lib"));
        }
        rpath.retain(|d| std::path::Path::new(d).is_dir());
        // `-Wl,` splits its argument at commas, so such a dir cannot be passed this way.
        rpath.retain(|d| {
            let ok = !d.contains(',');
            if !ok {
                println!("cargo:warning=not embedding rpath {d}: the path contains a comma");
            }
            ok
        });
        for d in &rpath {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{d}");
        }
        // Nothing to embed (the build fails to link without these dirs anyway): no metadata,
        // rather than one empty dir.
        if !rpath.is_empty() {
            let joined = std::env::join_paths(&rpath)
                .expect("OpenVINO lib dir contains the host's path-list separator");
            println!("cargo:rpath={}", joined.to_string_lossy());
        }
    }
    println!("cargo:rerun-if-env-changed=DNNL_DIR");
    println!("cargo:rerun-if-changed=cpp/shim.cpp");
    println!("cargo:rerun-if-changed=cpp/shim.h");
    println!("cargo:rerun-if-changed=cpp/decode_keep.hpp");
    println!("cargo:rerun-if-changed=cpp/gemv_offload.cpp");
    println!("cargo:rerun-if-changed=cpp/gemv_offload.hpp");
    println!("cargo:rerun-if-env-changed=INTEL_OPENVINO_DIR");
    // Track the SDK's CONTENTS, not just the env value: fleets swap the SDK
    // behind a stable INTEL_OPENVINO_DIR (side-by-side install + junction),
    // which `rerun-if-env-changed` cannot see — the "upgrade" then relinks
    // nothing and reports success in <1s, leaving a binary built against the
    // previous SDK (observed on the 2026.2 -> 2026.3 fleet upgrade). The
    // version headers change contents on every SDK bump. Existence-gated:
    // `rerun-if-changed` on a MISSING path marks the script always-dirty,
    // which would silently defeat caching instead.
    let version_markers = [
        format!("{ov_root}/runtime/include/openvino/genai/version.hpp"),
        format!("{ov_root}/runtime/include/openvino/core/version.hpp"),
    ];
    let mut tracked = false;
    for m in &version_markers {
        if std::path::Path::new(m).is_file() {
            println!("cargo:rerun-if-changed={m}");
            tracked = true;
        }
    }
    if !tracked {
        // Unknown layout: fall back to walking the genai include dir (a per-
        // build directory stat, still cheap) rather than tracking nothing.
        println!("cargo:rerun-if-changed={genai_include}");
    }
}
