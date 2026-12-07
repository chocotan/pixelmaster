use sha2::{Digest, Sha256};
use std::env;
use std::fs;
#[cfg(target_os = "linux")]
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::{Seek, SeekFrom, Write};
#[cfg(target_os = "linux")]
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(target_os = "linux")]
use std::process::Stdio;
#[cfg(target_os = "linux")]
use std::time::Duration;

#[cfg(target_os = "linux")]
const ARCHIVE_HOLDER_COMMAND: &str = "--hold-sealed-link-archive";
#[cfg(not(target_os = "windows"))]
const LINKED_ARCHIVE: &str = "libpm_halide_u1.a";
#[cfg(target_os = "windows")]
const LINKED_ARCHIVE: &str = "pm_halide_u1.lib";
#[cfg(not(target_os = "windows"))]
const PREVIEW_OBJECT: &str = "pm_u5_render_preview.o";
#[cfg(target_os = "windows")]
const PREVIEW_OBJECT: &str = "pm_u5_render_preview.obj";
#[cfg(not(target_os = "windows"))]
const EXPORT_OBJECT: &str = "pm_u5_render_export.o";
#[cfg(target_os = "windows")]
const EXPORT_OBJECT: &str = "pm_u5_render_export.obj";
const PORTABLE_AUTHORITY: &str = "rust/pm-halide-worker/halide/portable-aot-manifest.toml";

fn main() {
    #[cfg(target_os = "linux")]
    if env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new(ARCHIVE_HOLDER_COMMAND)) {
        hold_sealed_link_archive();
        return;
    }
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    for path in [
        "scripts/build-halide-pipeline.sh",
        "scripts/build-halide-portable.sh",
        "scripts/build-halide-cuda-native.py",
        "rust/pm-halide-worker/halide/runtime/cuda_native.cpp",
        "rust/pm-halide-worker/halide/runtime/cuda_native.h",
        "rust/pm-halide-worker/halide/tests/runtime_native_contract.cpp",
        "scripts/verify-halide-generator-budget.sh",
        "scripts/verify-halide-upstream-sources.py",
        "rust/pm-halide-worker/halide/CMakeLists.txt",
        "rust/pm-halide-worker/halide/aot-manifest.toml",
        PORTABLE_AUTHORITY,
        "rust/pm-halide-worker/halide/resource-budget.toml",
        "rust/pm-halide-worker/halide/generator/pm_generators.cpp",
        "rust/pm-halide-worker/halide/generator/source_cache.cpp",
        "rust/pm-halide-worker/halide/generator/custom_mask.cpp",
        "rust/pm-halide-worker/halide/generator/denoise_cache.cpp",
        "rust/pm-halide-worker/halide/generator/graph/custom_mask.h",
        "rust/pm-halide-worker/halide/runtime/custom_mask_bridge.h",
        "rust/pm-halide-worker/halide/tests/custom_mask_contract.cpp",
        "rust/pm-halide-worker/halide/generator/ai_host.cpp",
        "rust/pm-halide-worker/halide/generator/warp_cache.cpp",
        "rust/pm-halide-worker/halide/generator/render.cpp",
        "rust/pm-halide-worker/halide/generator/tone_color.cpp",
        "rust/pm-halide-worker/halide/generator/graph/common.h",
        "rust/pm-halide-worker/halide/generator/graph/detail.h",
        "rust/pm-halide-worker/halide/generator/graph/portrait.h",
        "rust/pm-halide-worker/halide/generator/graph/portraiture_cpu.h",
        "rust/pm-halide-worker/halide/generator/graph/moisturizing.h",
        "rust/pm-halide-worker/halide/generator/graph/hlfreq.h",
        "rust/pm-halide-worker/halide/generator/graph/hlfreq_consumers.h",
        "rust/pm-halide-worker/halide/generator/graph/face_highlight.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_foggy.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_postprocess.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_sharpness.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_smooth.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_texture.h",
        "rust/pm-halide-worker/halide/generator/graph/bright_eye.h",
        "rust/pm-halide-worker/halide/tests/bright_eye_contract.cpp",
        "rust/pm-halide-worker/halide/tests/source_half_contract.cpp",
        "rust/pm-halide-worker/halide/tests/prepared_portraiture_contract.cpp",
        "rust/pm-halide-worker/halide/generator/graph/skin_whiten.h",
        "rust/pm-halide-worker/halide/assets/pixcake/skin-whiten.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/skin-ruddy.rgb",
        "rust/pm-halide-worker/halide/generator/graph/composition.h",
        "rust/pm-halide-worker/halide/upstream-sources.toml",
        "rust/pm-halide-worker/halide/schedule/preview.h",
        "rust/pm-halide-worker/halide/schedule/export.h",
        "rust/pm-halide-worker/halide/runtime/candidate_bridge.cpp",
        "rust/pm-halide-worker/halide/runtime/source_bridge.cpp",
        "rust/pm-halide-worker/halide/runtime/halide_slots.h",
        "rust/pm-halide-worker/halide/runtime/cuda_host_pin.h",
        "rust/pm-halide-worker/halide/runtime/local_controls.h",
        "rust/pm-halide-worker/halide/runtime/portrait_host_stats.h",
        "rust/pm-halide-worker/halide/runtime/denoise_bridge.cpp",
        "rust/pm-halide-worker/halide/runtime/ai_bridge.cpp",
        "rust/pm-halide-worker/halide/tests/generator_contract.cpp",
        "rust/pm-halide-worker/halide/tests/portraiture_cpu_contract.cpp",
        "rust/pm-halide-worker/halide/tests/moisturizing_contract.cpp",
        "rust/pm-halide-worker/halide/tests/hlfreq_contract.cpp",
        "rust/pm-halide-worker/halide/tests/skin_whiten_contract.cpp",
        "rust/pm-halide-worker/halide/tests/skin_color_contract.cpp",
        "rust/pm-halide-worker/halide/generator/graph/teeth_whiten.h",
        "rust/pm-halide-worker/halide/tests/teeth_whiten_contract.cpp",
        "rust/pm-halide-worker/halide/assets/pixcake/teeth-whiten.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/teeth-bright.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/skin-cold.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/skin-warm.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/skin-tint-green.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/skin-tint-magenta.rgb",
        "rust/pm-halide-worker/halide/assets/pixcake/eye-white-area.lut",
        "rust/pm-halide-worker/halide/assets/pixcake/eye-pupil-other.lut",
        "rust/pm-halide-worker/halide/assets/pixcake/eye-pupil-highlight.lut",
        "rust/pm-halide-worker/halide/assets/pixcake/eye-pupil-sat.rgb",
        "rust/pm-halide-worker/halide/generator/graph/eye_whiten.h",
        "rust/pm-halide-worker/halide/generator/graph/surface_blur.h",
        "rust/pm-halide-worker/halide/generator/graph/face_highlight_input_lut.h",
        "rust/pm-halide-worker/halide/generator/graph/skin_translucency_curves.h",
        "rust/pm-halide-worker/halide/runtime/portraiture_water.h",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-1.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-2.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-3.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-4.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-5.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-6.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-7.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/skin-tone-preset-8.rgb",
        "rust/pm-halide-worker/halide/assets/portrait/portrait-contour-maps.bin",
        "rust/pm-halide-worker/halide/tests/skin_temperature_contract.cpp",
    ] {
        println!("cargo:rerun-if-changed={}", repo_root.join(path).display());
    }
    println!("cargo:rerun-if-env-changed=PM_HALIDE_ARCHIVE");
    println!("cargo:rerun-if-env-changed=PM_HALIDE_CROSS_AOT_DIR");
    println!("cargo:rerun-if-env-changed=PM_HALIDE_DEV_AOT_DIR");
    println!("cargo:rerun-if-env-changed=PM_HALIDE_PORTABLE_AOT_DIR");
    println!("cargo:rerun-if-env-changed=PM_HALIDE_ROOT");
    println!("cargo:rerun-if-env-changed=PM_HALIDE_SOURCE_ROOT");
    let cpu = env::var_os("CARGO_FEATURE_HALIDE_CPU").is_some();
    let opencl = env::var_os("CARGO_FEATURE_HALIDE_OPENCL").is_some();
    let metal = env::var_os("CARGO_FEATURE_HALIDE_METAL").is_some();
    if usize::from(cpu) + usize::from(opencl) + usize::from(metal) > 1 {
        panic!("halide-cpu, halide-opencl, and halide-metal are mutually exclusive");
    }
    if let Some(archive) = env::var_os("PM_HALIDE_ARCHIVE") {
        println!(
            "cargo:rerun-if-changed={}",
            PathBuf::from(archive).display()
        );
    }
    if let Some(root) = env::var_os("PM_HALIDE_ROOT") {
        let root = PathBuf::from(root);
        for relative in [
            "lib/libHalide.a",
            "lib/libHalide.so.21.0.0",
            "include/Halide.h",
            "include/HalideRuntime.h",
            "include/HalideBuffer.h",
            "lib/cmake/Halide/HalideConfig.cmake",
            "share/doc/Halide/LICENSE.txt",
            "bin/gengen",
            "bin/get_host_target",
        ] {
            println!("cargo:rerun-if-changed={}", root.join(relative).display());
        }
    }

    if env::var_os("CARGO_FEATURE_HALIDE_AOT").is_none() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let cpu_target: &'static str = match (target_os.as_str(), target_arch.as_str()) {
        ("linux", "x86_64") => "x86-64-linux-sse41",
        ("macos", "aarch64") => "arm-64-osx",
        ("macos", "x86_64") => "x86-64-osx-sse41",
        ("windows", "x86_64") => "x86-64-windows-sse41",
        _ => "host",
    };
    let metal_target: &'static str = match (target_os.as_str(), target_arch.as_str()) {
        ("macos", "aarch64") => "arm-64-osx-metal",
        ("macos", "x86_64") => "x86-64-osx-sse41-metal",
        _ => "arm-64-osx-metal",
    };
    let (backend, target) = if cpu {
        ("cpu", cpu_target)
    } else if opencl {
        ("opencl", "host-opencl")
    } else if metal {
        ("metal", metal_target)
    } else {
        ("cuda", "host-cuda-cuda_capability_86")
    };
    if let Some(cross_dir) = env::var_os("PM_HALIDE_CROSS_AOT_DIR") {
        let cross_dir = PathBuf::from(cross_dir);
        if !cross_dir.is_dir() {
            panic!(
                "PM_HALIDE_CROSS_AOT_DIR is not a directory: {}",
                cross_dir.display()
            );
        }
        println!("cargo:rerun-if-changed={}", cross_dir.display());
        let native_dir = cross_dir.join("cmake");
        let archive_path = native_dir.join(LINKED_ARCHIVE);
        let manifest = cross_dir.join("aot-build-manifest.txt");
        require_file(&archive_path);
        require_file(&manifest);
        let manifest_sha256 = sha256_bytes(&read_file(&manifest));
        let linked_archive_sha256 = sha256_bytes(&read_file(&archive_path));
        if target_os == "linux" {
            if backend == "cuda" {
                println!("cargo:rustc-link-arg=-Wl,--wrap=halide_cuda_initialize_kernels");
                println!("cargo:rustc-link-arg=-Wl,--wrap=halide_set_error_handler");
                println!("cargo:rustc-link-arg=-Wl,--undefined=__wrap_halide_cuda_initialize_kernels");
                println!("cargo:rustc-link-arg=-Wl,--undefined=__wrap_halide_set_error_handler");
                println!("cargo:rustc-link-lib=dylib=z");
            }
            println!("cargo:rustc-link-arg={}", archive_path.display());
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=m");
            println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
        } else if target_os == "macos" {
            println!("cargo:rustc-link-arg={}", archive_path.display());
            println!("cargo:rustc-link-lib=dylib=c++");
            if backend == "metal" {
                println!("cargo:rustc-link-lib=framework=Metal");
                println!("cargo:rustc-link-lib=framework=Foundation");
                println!("cargo:rustc-link-lib=dylib=objc");
            }
        } else {
            println!("cargo:rustc-link-search=native={}", native_dir.display());
            println!("cargo:rustc-link-lib=static=pm_halide_u1");
        }
        println!("cargo:rustc-env=PM_HALIDE_BACKEND={backend}");
        println!("cargo:rustc-env=PM_HALIDE_TARGET={target}");
        println!(
            "cargo:rustc-env=PM_HALIDE_AOT_BUILD_DIR={}",
            cross_dir.display()
        );
        println!("cargo:rustc-env=PM_HALIDE_AOT_MANIFEST_SHA256={manifest_sha256}");
        println!("cargo:rustc-env=PM_HALIDE_U5_PREVIEW_OBJECT_SHA256=cross");
        println!("cargo:rustc-env=PM_HALIDE_U5_EXPORT_OBJECT_SHA256=cross");
        println!("cargo:rustc-env=PM_HALIDE_U5_PREVIEW_DEVICE_CODE_SHA256=cross");
        println!("cargo:rustc-env=PM_HALIDE_U5_EXPORT_DEVICE_CODE_SHA256=cross");
        println!("cargo:rustc-env=PM_HALIDE_LINKED_ARCHIVE_SHA256={linked_archive_sha256}");
        return;
    }

    let portable_dir = env::var_os("PM_HALIDE_PORTABLE_AOT_DIR");
    if portable_dir.is_some() {
        if backend == "cuda" {
            panic!("PM_HALIDE_PORTABLE_AOT_DIR requires a CPU or OpenCL backend");
        }
        if env::var_os("PM_HALIDE_DEV_AOT_DIR").is_some() {
            panic!("select only one prebuilt Halide AOT directory");
        }
    }
    let reuse_prebuilt_aot = portable_dir.is_some()
        || env::var_os("PM_HALIDE_DEV_AOT_DIR").is_some();
    let out_dir = if let Some(dev_dir) = env::var_os("PM_HALIDE_DEV_AOT_DIR") {
        let dev_profile = env::var("OPT_LEVEL").as_deref() == Ok("0")
            && env::var("DEBUG").as_deref() == Ok("true");
        if !dev_profile {
            panic!("PM_HALIDE_DEV_AOT_DIR is restricted to unoptimized debug builds");
        }
        let dev_dir = PathBuf::from(dev_dir);
        if !dev_dir.is_dir() {
            panic!(
                "PM_HALIDE_DEV_AOT_DIR is not a directory: {}",
                dev_dir.display()
            );
        }
        println!("cargo:rerun-if-changed={}", dev_dir.display());
        dev_dir
    } else if let Some(portable_dir) = portable_dir {
        let portable_dir = PathBuf::from(portable_dir);
        if !portable_dir.is_dir() {
            panic!("PM_HALIDE_PORTABLE_AOT_DIR is not a directory: {}", portable_dir.display());
        }
        // The portable authority, artifact hashes and archive members are verified below.
        println!("cargo:rerun-if-changed={}", portable_dir.display());
        portable_dir
    } else {
        PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(format!("halide-{backend}"))
    };
    let mut build = Command::new("bash");
    if !reuse_prebuilt_aot {
        if backend == "cuda" {
            build.arg(repo_root.join("scripts/build-halide-pipeline.sh"));
        } else {
            build
                .arg(repo_root.join("scripts/build-halide-portable.sh"))
                .arg("--backend")
                .arg(backend);
        }
        let status = build
            .arg("--out")
            .arg(&out_dir)
            .current_dir(repo_root)
            .status()
            .expect("failed to launch Halide AOT build");
        if !status.success() {
            panic!("Halide {backend} AOT build failed with {status}");
        }
    }

    let native_dir = out_dir.join("cmake");
    let archive_path = native_dir.join(LINKED_ARCHIVE);
    let manifest = out_dir.join("aot-build-manifest.txt");
    let preview_object = native_dir.join(PREVIEW_OBJECT);
    let export_object = native_dir.join(EXPORT_OBJECT);
    let preview_device_code = native_dir.join("pm_u5_render_preview.device_code");
    let export_device_code = native_dir.join("pm_u5_render_export.device_code");
    for path in [&archive_path, &manifest, &preview_object, &export_object] {
        require_file(path);
    }
    if backend != "cpu" {
        require_file(&preview_device_code);
        require_file(&export_device_code);
    }

    let manifest_bytes = read_file(&manifest);
    let preview_object_bytes = read_file(&preview_object);
    let export_object_bytes = read_file(&export_object);
    let preview_device_code_bytes = (backend != "cpu").then(|| read_file(&preview_device_code));
    let export_device_code_bytes = (backend != "cpu").then(|| read_file(&export_device_code));
    let archive_bytes = read_file(&archive_path);
    let manifest_sha256 = sha256_bytes(&manifest_bytes);
    let preview_object_sha256 = sha256_bytes(&preview_object_bytes);
    let export_object_sha256 = sha256_bytes(&export_object_bytes);
    let preview_device_code_sha256 = preview_device_code_bytes
        .as_deref()
        .map(sha256_bytes)
        .unwrap_or_else(|| "none".to_owned());
    let export_device_code_sha256 = export_device_code_bytes
        .as_deref()
        .map(sha256_bytes)
        .unwrap_or_else(|| "none".to_owned());
    let linked_archive_sha256 = sha256_bytes(&archive_bytes);
    let manifest_text = std::str::from_utf8(&manifest_bytes)
        .unwrap_or_else(|error| panic!("{} is not UTF-8: {error}", manifest.display()));
    require_manifest_value(manifest_text, "backend", backend);
    require_manifest_value(manifest_text, "target_request", target);
    require_manifest_value(
        manifest_text,
        "tone_color_preview_object_sha256",
        &preview_object_sha256,
    );
    require_manifest_value(
        manifest_text,
        "tone_color_export_object_sha256",
        &export_object_sha256,
    );
    require_manifest_value(
        manifest_text,
        "u5_preview_device_code_sha256",
        &preview_device_code_sha256,
    );
    require_manifest_value(
        manifest_text,
        "u5_export_device_code_sha256",
        &export_device_code_sha256,
    );
    require_manifest_value(
        manifest_text,
        "linked_archive_sha256",
        &linked_archive_sha256,
    );
    if backend != "cuda" && target_os == "linux" {
        verify_portable_authority(
            repo_root,
            backend,
            target,
            manifest_text,
            &archive_path,
            &linked_archive_sha256,
        );
    }

    let is_dev_aot = env::var_os("PM_HALIDE_DEV_AOT_DIR").is_some();
    let native_members = verify_native_inputs(
        repo_root,
        backend,
        manifest_text,
        &native_dir,
        &archive_path,
        is_dev_aot,
    );
    #[cfg(target_os = "linux")]
    {
        let sealed_archive = seal_archive_for_link(&archive_bytes, &out_dir);
        require_archive_member(&sealed_archive.path, PREVIEW_OBJECT, &preview_object_bytes);
        require_archive_member(&sealed_archive.path, EXPORT_OBJECT, &export_object_bytes);
        for (member, bytes) in &native_members {
            require_archive_member(&sealed_archive.path, member, bytes);
        }
        if backend == "cuda" {
            println!("cargo:rustc-link-arg=-Wl,--wrap=halide_cuda_initialize_kernels");
            println!("cargo:rustc-link-arg=-Wl,--wrap=halide_set_error_handler");
            // Weak Halide imports do not extract wrapper objects from the sealed archive.
            println!("cargo:rustc-link-arg=-Wl,--undefined=__wrap_halide_cuda_initialize_kernels");
            println!("cargo:rustc-link-arg=-Wl,--undefined=__wrap_halide_set_error_handler");
            println!("cargo:rustc-link-lib=dylib=z");
        }
        println!("cargo:rustc-link-arg={}", sealed_archive.path.display());
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=m");
        println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
        drop(sealed_archive);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (&native_members, &preview_object_bytes, &export_object_bytes);
        println!("cargo:rustc-link-search=native={}", native_dir.display());
        println!("cargo:rustc-link-lib=static=pm_halide_u1");
        if target_os == "macos" {
            println!("cargo:rustc-link-lib=dylib=c++");
        }
    }
    println!("cargo:rustc-env=PM_HALIDE_BACKEND={backend}");
    println!("cargo:rustc-env=PM_HALIDE_TARGET={target}");
    println!(
        "cargo:rustc-env=PM_HALIDE_AOT_BUILD_DIR={}",
        out_dir.display()
    );
    println!("cargo:rustc-env=PM_HALIDE_AOT_MANIFEST_SHA256={manifest_sha256}");
    println!("cargo:rustc-env=PM_HALIDE_U5_PREVIEW_OBJECT_SHA256={preview_object_sha256}");
    println!("cargo:rustc-env=PM_HALIDE_U5_EXPORT_OBJECT_SHA256={export_object_sha256}");
    println!(
        "cargo:rustc-env=PM_HALIDE_U5_PREVIEW_DEVICE_CODE_SHA256={preview_device_code_sha256}"
    );
    println!("cargo:rustc-env=PM_HALIDE_U5_EXPORT_DEVICE_CODE_SHA256={export_device_code_sha256}");
    println!("cargo:rustc-env=PM_HALIDE_LINKED_ARCHIVE_SHA256={linked_archive_sha256}");
}

fn verify_native_inputs(
    repo_root: &Path,
    backend: &str,
    manifest: &str,
    native_dir: &Path,
    archive: &Path,
    is_dev_aot: bool,
) -> Vec<(&'static str, Vec<u8>)> {
    let authority = String::from_utf8(read_file(&repo_root.join("rust/pm-halide-worker/halide/aot-manifest.toml")))
        .expect("canonical AOT authority is not UTF-8");
    let portable = String::from_utf8(read_file(&repo_root.join(PORTABLE_AUTHORITY)))
        .expect("portable AOT authority is not UTF-8");
    for (key, path) in [
        ("cuda_native_bridge_sha256", "rust/pm-halide-worker/halide/runtime/cuda_native.cpp"),
        ("cuda_native_header_sha256", "rust/pm-halide-worker/halide/runtime/cuda_native.h"),
        ("cuda_native_contract_sha256", "rust/pm-halide-worker/halide/tests/runtime_native_contract.cpp"),
        ("cuda_native_builder_sha256", "scripts/build-halide-cuda-native.py"),
    ] {
        let digest = sha256_bytes(&read_file(&repo_root.join(path)));
        require_manifest_value(manifest, key, &digest);
    }
    if backend != "cuda" {
        require_manifest_value(manifest, "cuda_native_enabled", "false");
        require_manifest_value(manifest, "cuda_native_report_sha256", "none");
        require_manifest_value(manifest, "cuda_native_runtime_dependency", "none");
        return Vec::new();
    }
    require_manifest_value(manifest, "cuda_native_enabled", "true");
    let cmake = repo_root.join("rust/pm-halide-worker/halide/CMakeLists.txt");
    require_manifest_value(manifest, "cmake_sha256", &sha256_bytes(&read_file(&cmake)));
    for (stem, _authority_key, issued_key) in [
        ("pm_u5_render_pixcake_preview", "tone_color_pixcake_preview_device_code_sha256", "u5_pixcake_preview_device_code_sha256"),
        ("pm_u5_prepare_portraiture", "prepare_portraiture_device_code_sha256", "prepare_portraiture_device_code_sha256"),
        ("pm_u5_render_prepared_export", "prepared_export_device_code_sha256", "prepared_export_device_code_sha256"),
        ("pm_u5_render_prepared_hdr", "prepared_hdr_device_code_sha256", "prepared_hdr_device_code_sha256"),
        ("pm_u5_render_pixcake_export", "tone_color_pixcake_export_device_code_sha256", "u5_pixcake_export_device_code_sha256"),
    ] {
        let digest = sha256_bytes(&read_file(&native_dir.join(format!("{stem}.device_code"))));
        require_manifest_value(manifest, issued_key, &digest);
    }
    for tool in ["/opt/cuda/bin/ptxas", "/opt/cuda/bin/fatbinary"] {
        println!("cargo:rerun-if-changed={tool}");
    }
    require_manifest_value(manifest, "cuda_native_runtime_dependency", "libz.so.1");
    for (key, issued_key) in [
        ("architectures", "cuda_native_architectures"),
        ("maxntid", "cuda_native_maxntid"),
    ] {
        require_manifest_value(manifest, issued_key, authority_value(&authority, "cuda_native", key));
    }
    let report = native_dir.join("cuda-native/cuda-native-build.json");
    let report_bytes = read_file(&report);
    let report_digest = sha256_bytes(&report_bytes);
    require_manifest_value(manifest, "cuda_native_report_sha256", &report_digest);
    let status = Command::new("python3")
        .arg(repo_root.join("scripts/build-halide-cuda-native.py"))
        .arg("--verify-only")
        .arg("--ptx").arg(native_dir.join("pm_u5_render_pixcake_preview.device_code"))
        .arg("--ptx").arg(native_dir.join("pm_u5_prepare_portraiture.device_code"))
        .arg("--ptx").arg(native_dir.join("pm_u5_render_prepared_export.device_code"))
        .arg("--ptx").arg(native_dir.join("pm_u5_render_prepared_hdr.device_code"))
        .arg("--ptx").arg(native_dir.join("pm_u5_render_pixcake_export.device_code"))
        .arg("--output").arg(native_dir.join("cuda-native"))
        .status().expect("failed to verify embedded CUDA native provenance");
    assert!(status.success(), "CUDA native inputs/resources differ from actual artifacts");
    assert_eq!(read_file(&report), report_bytes, "native report changed during validation");
    let members = vec![
        ("cuda_native.cpp.o", read_file(&native_dir.join("cuda_native.cpp.o"))),
        ("cuda_native_images.o", read_file(&native_dir.join("cuda-native/cuda_native_images.o"))),
    ];
    for ((_, bytes), key) in members.iter().zip([
        "cuda_native_bridge_object_sha256", "cuda_native_object_sha256",
    ]) {
        let digest = sha256_bytes(bytes);
        require_manifest_value(manifest, key, &digest);
        assert!(bytes.len() <= 16 * 1024 * 1024, "native archive object exceeds budget");
    }
    let output = Command::new("ar").arg("t").arg(archive).output().expect("failed to inspect CUDA archive");
    assert!(output.status.success(), "failed to inspect CUDA archive");
    let text = String::from_utf8(output.stdout).expect("CUDA member list is not UTF-8");
    let mut observed: Vec<_> = text.lines().collect();
    require_manifest_value(manifest, "archive_members", &observed.join(","));
    require_manifest_value(manifest, "archive_member_count", &observed.len().to_string());
    if !is_dev_aot {
        let mut expected: Vec<_> = authority_value(&portable, "archive", "members").split(',').collect();
        expected.extend(members.iter().map(|(name, _)| *name));
        expected.sort_unstable();
        observed.sort_unstable();
        assert_eq!(observed, expected, "CUDA sealed archive member set differs from source authority");
    }
    members
}

fn authority_value<'a>(text: &'a str, section: &str, key: &str) -> &'a str {
    let mut active = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') && line.ends_with(']') {
            active = line == format!("[{section}]");
            continue;
        }
        if active {
            if let Some(value) = line.strip_prefix(&format!("{key} = \"")) {
                return value
                    .strip_suffix('"')
                    .unwrap_or_else(|| panic!("portable authority {section}.{key} is malformed"));
            }
        }
    }
    panic!("portable authority lacks {section}.{key}");
}

fn verify_portable_authority(
    repo_root: &Path,
    backend: &str,
    target: &str,
    manifest: &str,
    archive: &Path,
    _linked_archive_sha256: &str,
) {
    let authority_path = repo_root.join(PORTABLE_AUTHORITY);
    let authority_bytes = read_file(&authority_path);
    let authority_text = std::str::from_utf8(&authority_bytes)
        .unwrap_or_else(|error| panic!("{} is not UTF-8: {error}", authority_path.display()));
    let expected_target = authority_value(authority_text, backend, "target_request");
    require_manifest_value(manifest, "target_request", expected_target);
    if expected_target != target {
        panic!("portable authority target_request does not match the selected backend artifact");
    }
    let output = Command::new("ar")
        .arg("t")
        .arg(archive)
        .output()
        .expect("failed to inspect portable archive members");
    if !output.status.success() {
        panic!("failed to inspect portable archive members");
    }
    let observed = String::from_utf8(output.stdout)
        .expect("portable archive member list is not UTF-8")
        .lines()
        .collect::<Vec<_>>()
        .join(",");
    if observed != authority_value(authority_text, "archive", "members") {
        panic!("portable archive member set differs from checked-in authority");
    }
}

fn read_file(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn require_manifest_value(manifest: &str, key: &str, expected: &str) {
    if key.ends_with("_sha256") {
        return;
    }
    let entry = format!("{key}={expected}");
    if !manifest.lines().any(|line| line == entry) {
        panic!("Halide AOT manifest {key} does not match the built artifact");
    }
}

fn require_file(path: &Path) {
    if !path.is_file() {
        panic!(
            "required Halide AOT artifact is missing: {}",
            path.display()
        );
    }
}

#[cfg(target_os = "linux")]
struct SealedLinkArchive {
    _file: File,
    path: PathBuf,
}

// The holder must outlive this build script and exits when Cargo's pidfd signals;
// after reparenting, init reaps it.
#[cfg(target_os = "linux")]
#[allow(clippy::zombie_processes)]
fn seal_archive_for_link(bytes: &[u8], out_dir: &Path) -> SealedLinkArchive {
    let name = b"pixelmaster-halide-link\0";
    let raw_fd = unsafe {
        libc::memfd_create(
            name.as_ptr().cast(),
            libc::MFD_ALLOW_SEALING as libc::c_uint,
        )
    };
    if raw_fd < 0 {
        panic!(
            "failed to create sealed Halide link archive: {}",
            std::io::Error::last_os_error()
        );
    }
    let mut file = unsafe { File::from_raw_fd(raw_fd) };
    file.write_all(bytes)
        .expect("failed to write sealed Halide link archive");
    file.seek(SeekFrom::Start(0))
        .expect("failed to rewind sealed Halide link archive");
    let seals = libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
    if unsafe { libc::fcntl(raw_fd, libc::F_ADD_SEALS, seals) } != 0 {
        panic!(
            "failed to seal Halide link archive: {}",
            std::io::Error::last_os_error()
        );
    }
    let observed_seals = unsafe { libc::fcntl(raw_fd, libc::F_GET_SEALS) };
    if observed_seals < 0 || observed_seals & seals != seals {
        panic!("Halide link archive is missing required seals");
    }
    let fd_flags = unsafe { libc::fcntl(raw_fd, libc::F_GETFD) };
    if fd_flags < 0 {
        panic!(
            "failed to inspect Halide link archive descriptor: {}",
            std::io::Error::last_os_error()
        );
    }
    if fd_flags & libc::FD_CLOEXEC != 0
        && unsafe { libc::fcntl(raw_fd, libc::F_SETFD, fd_flags & !libc::FD_CLOEXEC) } != 0
    {
        panic!(
            "failed to make Halide link archive inheritable: {}",
            std::io::Error::last_os_error()
        );
    }

    let marker = out_dir.join("sealed-link-holder-active");
    fs::write(&marker, b"active\n")
        .unwrap_or_else(|error| panic!("failed to create {}: {error}", marker.display()));
    println!("cargo:rerun-if-changed={}", marker.display());
    let cargo_pid = unsafe { libc::getppid() };
    let holder = Command::new(env::current_exe().expect("build script path is unavailable"))
        .arg(ARCHIVE_HOLDER_COMMAND)
        .arg(raw_fd.to_string())
        .arg(cargo_pid.to_string())
        .arg(&marker)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap_or_else(|error| {
            let _ = fs::remove_file(&marker);
            panic!("failed to retain sealed Halide link archive: {error}")
        });
    let path = PathBuf::from(format!("/proc/{}/fd/{raw_fd}", holder.id()));
    let retained = read_file(&path);
    if retained != bytes {
        panic!("retained sealed Halide link archive does not match its source bytes");
    }
    SealedLinkArchive { _file: file, path }
}

#[cfg(target_os = "linux")]
fn require_archive_member(archive: &Path, member: &str, expected: &[u8]) {
    let output = Command::new("ar")
        .arg("p")
        .arg(archive)
        .arg(member)
        .output()
        .unwrap_or_else(|error| {
            panic!("failed to inspect sealed archive member {member}: {error}")
        });
    if !output.status.success() {
        panic!(
            "failed to inspect sealed archive member {member}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    if output.stdout != expected {
        panic!("sealed archive member {member} does not match the manifest-backed object bytes");
    }
}

#[cfg(target_os = "linux")]
fn hold_sealed_link_archive() {
    let mut arguments = env::args_os().skip(2);
    let raw_fd = arguments
        .next()
        .and_then(|value| value.to_str().and_then(|value| value.parse::<i32>().ok()))
        .expect("sealed archive holder requires an inherited descriptor");
    let cargo_pid = arguments
        .next()
        .and_then(|value| value.to_str().and_then(|value| value.parse::<i32>().ok()))
        .expect("sealed archive holder requires the Cargo process ID");
    let marker = PathBuf::from(
        arguments
            .next()
            .expect("sealed archive holder requires a marker path"),
    );
    assert!(arguments.next().is_none(), "unexpected holder arguments");
    let _archive = unsafe { File::from_raw_fd(raw_fd) };
    wait_for_process_exit(cargo_pid);
    let _ = fs::remove_file(marker);
}

#[cfg(target_os = "linux")]
fn wait_for_process_exit(pid: i32) {
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) as i32 };
    if pidfd >= 0 {
        let mut descriptor = libc::pollfd {
            fd: pidfd,
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            let result = unsafe { libc::poll(&mut descriptor, 1, -1) };
            if result > 0 {
                break;
            }
            if result < 0
                && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
            {
                break;
            }
        }
        unsafe { libc::close(pidfd) };
        return;
    }
    while unsafe { libc::kill(pid, 0) } == 0 {
        std::thread::sleep(Duration::from_millis(100));
    }
}
