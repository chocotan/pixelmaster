#!/usr/bin/env python3
"""PixelMaster acceptance runner. See docs/technical/automated-acceptance.md."""

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from acceptance.evidence import render_index, validate_observations
from acceptance.model_evidence import audit as model_audit
from acceptance.portrait import plan as portrait_plan
from acceptance.products import (
    CHARTS,
    PRIVATE,
    PRODUCTS,
    prepare_products,
    product_results,
)
from acceptance.review import summarize_sweep
from acceptance.suites import FAST, HERE, PHOTOS, PROFILES, REGRESSIONS, ROOT, inventory


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cargo(program, *args):
    cmd = ["cargo", program, "--locked"]
    if target := os.getenv("PM_QA_TARGET"):
        cmd += ["--target", target]
    return [*cmd, *args]


def command(name, args, out, index):
    if name == "build-products":
        return cargo(
            "test",
            "-p",
            "pm-sdk",
            "--features",
            "local-retouch",
            "--test",
            "products",
            "--no-run",
            "--message-format=json-render-diagnostics",
        )
    if name in PRODUCTS:
        return [str(args.product_exe), "--ignored", "--nocapture", "--exact", args.product_names[name]]
    if name in ("arch-check", "translations"):
        return cargo("run", "-p", "xtask", "--", name)
    if name in FAST:
        cmd = cargo("test", "-p", *FAST[name].split())
        if name in ("warp-regression", "retouch"):
            cmd.extend(["--", *REGRESSIONS[name].values()])
        return cmd
    if name == "rust-workspace":
        return cargo("test", "--workspace", "--features", "pm-desktop/local-retouch", "--no-fail-fast")
    if name == "python":
        check(index["python"], "no tracked Python tests found")
        return [os.getenv("PM_QA_PYTHON", sys.executable), "-m", "unittest", "-v", *index["python"]]
    if name == "model-audit":
        return [
            sys.executable,
            str(HERE / "model_evidence.py"),
            str(out / name),
            str(args.images),
            *(["--feature", args.feature] if args.feature else []),
        ]
    if name == "models":
        check(
            args.feature
            and re.fullmatch("[a-z0-9_]+", args.feature)
            and args.feature not in ("ready", "all"),
            "models requires one --feature ID",
        )
        return [
            os.getenv("PM_QA_PYTHON", sys.executable),
            index["model_entry"],
            "--feature",
            args.feature,
            "--layer",
            "both",
            "--run-id",
            "unified_" + out.name,
        ]
    if name == "sweep":
        return cargo(
            "test",
            "-p",
            "pm-sdk",
            "--features",
            "local-retouch",
            "--test",
            "control_sweep",
            "--",
            "--ignored",
            "--nocapture",
        )
    if name in ("runtime", "performance", "legacy-rgb"):
        test = "retouch_preview_performance" if name == "performance" else "retouch_runtime"
        filters = {
            "runtime": ["masked_retouch_preview_region_and_export"],
            "legacy-rgb": ["actual_retouch_models_share_preview_region_export_and_match_untiled_ort"],
        }
        return cargo(
            "test",
            "-p",
            "pm-sdk",
            "--features",
            "local-retouch",
            "--test",
            test,
            "--",
            "--ignored",
            *filters.get(name, []),
        )
    if name == "build":
        return cargo("build", "--release", "-p", "pm-desktop", "--features", "local-retouch")
    if name in ("bundle", "window", "photos", "sliders"):
        check(args.app.is_file() and os.access(args.app, os.X_OK), f"missing executable {args.app}")
        if name == "bundle":
            check(args.app.suffix == ".AppImage", "release requires --app FILE.AppImage")
            return [str(args.app), "--check-models"]
        return [
            "xvfb-run",
            "-a",
            "-s",
            "-screen 0 1280x1024x24 -nolisten tcp",
            sys.executable,
            str(HERE / "window.py"),
            str(args.app),
            str(out / name),
            *([str(args.images)] if name in ("photos", "sliders") else []),
            *(args.fields or [] if name == "sliders" else []),
        ]
    raise ValueError(name)


def validate(name, log, out, args):
    text = log.read_text(errors="replace")
    if name in PRODUCTS:
        check(
            re.search(r"^test result: ok\. [1-9]\d* passed", text, re.MULTILINE), "no SDK scenario executed"
        )
        return {}
    if name in FAST or name in ("rust-workspace", "runtime", "performance", "legacy-rgb", "sweep"):
        passed = re.findall(r"^test (\S+)(?: - should panic)? \.\.\. ok$", text, re.MULTILINE)
        total = sum(map(int, re.findall(r"^test result: ok\. (\d+) passed", text, re.MULTILINE)))
        check(total > 0, "no tests actually ran")
        check(passed, "no passing tests in libtest output")
        ignored = sum(map(int, re.findall(r"test result: .*? (\d+) ignored", text)))
        if name in FAST:
            check(not ignored, f"{ignored} checks were ignored")
        for label, pattern in REGRESSIONS.get(name, {}).items():
            check(any(pattern in case for case in passed), f"未执行 {label} ({pattern})")
        if name == "desktop":
            controls = json.loads((out / "controls.json").read_text())
            check(controls, "empty portrait inventory")
        return {"passed": total, "ignored": ignored, "cases": passed}
    if name == "python":
        ran = re.search(r"^Ran (\d+) tests?", text, re.MULTILINE)
        skipped = re.search(r"skipped=(\d+)", text)
        n = int(skipped[1]) if skipped else 0
        check(ran and int(ran[1]) > n, "no Python tests ran")
        return {"passed": int(ran[1]) - n, "ignored": n}
    if name in ("photos", "window", "sliders"):
        result = json.loads((out / name / "metrics.json").read_text())
        check(result["status"] == "PASS" and result["checks"], "missing screen evidence")
        if name == "sliders":
            check(result["planned"] == [c["name"] for c in result["checks"]], "incomplete slider sweep")
        return {"passed": len(result["checks"]), "evidence": name + "/metrics.json"}
    if name == "bundle":
        check(re.search(r"beauty=[1-9]\d* unavailable=0\b", text), "missing bundle model inventory")
    return {}


def failure_details(log, code):
    """Keep the underlying SDK, compiler or process error when checks stop early."""
    with log.open("rb") as fp:
        fp.seek(max(0, log.stat().st_size - 128 * 1024))
        lines = fp.read().decode(errors="replace").splitlines()
    found = []
    for i, line in enumerate(lines):
        if line.startswith(
            ("Error:", "error:", "error[", "Caused by:", "Traceback", "thread ")
        ) or line.endswith(" ... FAILED"):
            if line.startswith("error: test failed, to rerun"):
                continue
            if (line.endswith(":") or line.startswith("Caused by:")) and i + 1 < len(lines):
                line += " " + lines[i + 1].strip()
            found.append(line[:210])
    return " · ".join([f"exit {code}", *found[:2]])


def report(out, data):
    finalized = data["status"] != "RUNNING"
    if finalized:
        data["coverage"] = render_index(out, data)
    write_json(out / "report.json", data)
    lines = [
        f"# PixelMaster · {data['profile']} · {data['status']}",
        "",
        f"`{data['commit']}` · {out.name}",
        "",
        "| 检查组 | 状态 | 通过 | 忽略 | 秒 | 诊断 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in data["results"]:
        error = r.get("error", "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| [{r['name']}]({r['name']}.log) | {r['status']} | {r.get('passed', '—')} | "
            f"{r.get('ignored', '—')} | {r['seconds']} | {error} |"
        )
    if finalized:
        lines.insert(4, "[打开可筛选的验收报告](report.html) · [控件与证据](coverage.json)\n")
    lines += ["", "[测试清单和历史缺陷映射](inventory.json)"]
    for group in ("models", "model-audit"):
        if (out / group / "index.md").is_file():
            lines += ["", f"[现役模型的独立证据、门槛和缺口]({group}/index.md)"]
    measured = [r for r in data["results"] if r.get("observations")]
    if measured:
        lines += [
            "",
            "## 分项证据",
            "",
            "| 功能 | 通过 | 失败 | 待复核 | 停用 |",
            "|---|---:|---:|---:|---:|",
        ]
        for result in measured:
            name = result["name"]
            c = result["observations"]
            lines.append(
                f"| [{PRODUCTS[name]}]({name}/index.md) | {c['PASS']} | {c['FAIL']} | {c['REVIEW']} | {c['UNAVAILABLE']} |"
            )
    if (out / "controls.json").is_file():
        controls = json.loads((out / "controls.json").read_text())
        sliders = sum(c["kind"] == "slider" for c in controls)
        fields = sum(c["kind"] != "catalog" for c in controls)
        lines += [
            "",
            f"[美颜条目 {fields}，含滑杆 {sliders}，另有 {len(controls) - fields} 组预设](controls.json)",
        ]
    for row in data["results"]:
        if stats := row.get("scan"):
            lines += [
                "",
                "### 独立控件需要复核的项目",
                "",
                (
                    f"{stats['images']} 图，{stats['controls']} 个独立滑杆，{stats['directions']} 个方向。"
                    f"仍有 {stats['weak']} 个弱响应、{stats['zero']} 个零响应，"
                    f"{stats['errors']} 个 SDK 错误。[打开逐项对照与差图](sweep/review.md)"
                ),
            ]
    if (out / "runtime/measurements.json").is_file():
        lines += [
            "",
            (
                "[实拍量化结果](runtime/measurements.json) · "
                "[放大图](runtime/zoom.png) · [导出裁片](runtime/export_roi.png) · "
                "[8 倍差图](runtime/zoom-x8.png)"
            ),
        ]
    if (out / "performance/preview-performance.json").is_file():
        lines += ["", "[缓存时延明细](performance/preview-performance.json)"]
    for name in ("window", "photos", "sliders"):
        if (out / name).exists():
            metrics = out / name / "metrics.json"
            if metrics.is_file():
                info = json.loads(metrics.read_text())
                for item in info["checks"]:
                    if not item["ok"]:
                        lines += ["", f"**异常** {item}"]
                if info.get("error"):
                    lines.append(info["error"])
            lines += [
                "",
                f"### {name}",
                f"[动作、指标和异常]({name}/metrics.json)",
                *[f"![{p.stem}]({name}/{p.name})" for p in sorted((out / name).glob("*.jpg"))],
            ]
    lines += ["", "本报告仅判定所列组。控件交互、实拍画面和独立模型验收分别记录。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


@contextmanager
def gpu_slot(name, row):
    """Optional POSIX lock per rendering group, excluding the compilation time."""
    path = os.getenv("PM_QA_GPU_LOCK")
    if not path or (
        name not in PRODUCTS
        and name not in ("window", "photos", "sliders", "sweep", "performance", "runtime")
    ):
        yield
        return
    if os.name != "posix":
        raise ValueError("PM_QA_GPU_LOCK requires a POSIX host")
    import fcntl

    started = time.monotonic()
    with Path(path).open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        row["queue_seconds"] = round(time.monotonic() - started, 2)
        yield


def main():
    if sys.argv[1:2] == ["compare"]:
        from acceptance.compare import main as compare_runs

        return compare_runs(sys.argv[2:])
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog="Compare completed reports with qa.py compare BASELINE_DIR CANDIDATE_DIR.",
    )
    ap.add_argument("profile", choices=PROFILES, nargs="?", default="fast")
    ap.add_argument(
        "--fields", nargs="+", help="diagnostic subset of registered sliders, sliders profile only"
    )
    ap.add_argument(
        "--only", nargs="+", choices=PRODUCTS, help="select groups within products, charts, shape or beauty"
    )
    ap.add_argument("--app", type=Path, help="existing desktop executable or AppImage")
    ap.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "ml/qa/desktop_acceptance/runs",
        help="base directory for a new, isolated run; CI uses the runner's temporary directory",
    )
    ap.add_argument("--images", type=Path, default=os.getenv("PM_QA_IMAGES_DIR", "example-arw/test/jpg"))
    ap.add_argument("--feature", help="one unified model ID for models")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per group")
    args = ap.parse_args()
    os.chdir(ROOT)
    if args.fields and args.profile != "sliders":
        ap.error("--fields requires the sliders profile")
    if args.feature and (
        args.profile not in ("models", "model-audit") or not re.fullmatch("[a-z0-9_]+", args.feature)
    ):
        ap.error("--feature requires a single model ID and models or model-audit")
    if args.timeout <= 0:
        ap.error("--timeout must be positive")
    index = inventory()
    counts = {k: sum(f["tests"] for f in v.values()) for k, v in index["rust"].items()}
    print("Rust #[test]", counts, "Python", len(index["python"]), file=sys.stderr, flush=True)
    if args.profile == "inventory":
        print(json.dumps(index, ensure_ascii=False, indent=2))
        return 0
    steps = list(PROFILES[args.profile])
    if args.only:
        if args.profile not in ("products", "charts", "shape", "beauty") or not set(args.only).issubset(
            steps
        ):
            ap.error("use --only with groups in products, charts, shape or beauty")
        steps = list(dict.fromkeys(args.only))
    if set(steps).intersection(("portrait", "facial_preset")) and "desktop" not in steps:
        steps.insert(0, "desktop")
    if first_product := next((name for name in steps if name in PRODUCTS), None):
        steps.insert(steps.index(first_product), "build-products")
    if args.app is None and set(steps).intersection(("window", "photos", "sliders")):
        if "bundle" in steps:
            ap.error("release/full requires --app FILE.AppImage")
        steps.insert(0, "build")
        args.app = (
            Path(os.getenv("CARGO_TARGET_DIR", "target"))
            / os.getenv("PM_QA_TARGET", "")
            / "release/pm-desktop"
        )
    if args.app:
        args.app = args.app.resolve()
    args.images = args.images.resolve()
    args.suites = Path(os.getenv("PM_QA_EVAL_SUITES_DIR", ROOT / "ml/data/eval_suites")).resolve()
    args.raw = Path(os.getenv("PM_QA_RAW_DIR", ROOT / "example-arw")).resolve()
    run = datetime.now(UTC).strftime("qa_%Y%m%dT%H%M%S_%fZ")
    out = args.report_dir.resolve() / run
    out.mkdir(parents=True, mode=0o700)
    print("Report", out / "report.md", flush=True)
    write_json(out / "inventory.json", index)
    data = {
        "profile": args.profile,
        "status": "RUNNING",
        "planned": steps,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "results": [],
    }
    data["worktree_changed"] = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain", "--", "rust", "config", "scripts", ".github", "Cargo.*"]
        )
    )
    with tempfile.TemporaryDirectory(prefix=".executables-", dir=out) as staging:
        return run_steps(args, data, index, out, Path(staging))


def run_steps(args, data, index, out, staging):
    steps = data["planned"]
    report(out, data)
    for name in steps:
        start = time.monotonic()
        row = {"name": name, "status": "FAIL"}
        log = out / (name + ".log")
        print(f"[{name}]", flush=True)
        with log.open("w") as fp:
            try:
                if name in ("sweep", "runtime", "performance", "photos", "sliders"):
                    for filename, sha in PHOTOS.items():
                        if name == "sliders" and filename != "DSC07526.jpg":
                            continue
                        if name in ("runtime", "performance") and filename != "DSC04494.jpg":
                            continue
                        if name == "photos" and filename not in ("DSC04494.jpg", "DSC00173.jpg"):
                            continue
                        if name == "sweep" and filename == "DSC00173.jpg":
                            continue
                        with (args.images / filename).open("rb") as photo:
                            check(
                                hashlib.file_digest(photo, "sha256").hexdigest() == sha,
                                f"{filename} changed; verify annotations",
                            )
                        row.setdefault("inputs", {})[filename] = sha
                if name == "portrait":
                    portrait = portrait_plan(
                        json.loads((out / "controls.json").read_text()),
                        args.images,
                        args.suites,
                        json.loads((HERE / "portrait_samples.json").read_text()),
                    )
                    (out / name).mkdir(exist_ok=True)
                    write_json(out / name / "plan.json", portrait)
                cmd = command(name, args, out, index)
                row["command"] = cmd
                if name in ("window", "photos", "bundle", "sliders"):
                    with args.app.open("rb") as binary:
                        digest = hashlib.file_digest(binary, "sha256").hexdigest()
                    check(
                        data.setdefault("binary_sha256", digest) == digest, "executable changed during QA"
                    )
                print(shlex.join(cmd), file=fp, flush=True)
                env = dict(
                    os.environ,
                    CARGO_TERM_COLOR="never",
                    PM_QA_CONTROL_LIST=str(out / "controls.json"),
                    PM_AI_CACHE_DIR=str(out / name / "ai"),
                    PM_TRACE_LOG=str(out / name / "trace.jsonl"),
                )
                if name in PRODUCTS:
                    env.update(
                        PM_QA_OUTPUT=str(out),
                        RUST_MIN_STACK="16777216",
                        PM_AI_CPU="1",
                        CUDA_VISIBLE_DEVICES="",
                    )
                if name in CHARTS:
                    for k in (
                        "PM_MODELS",
                        "PM_RETOUCH_MODELS",
                        "ORT_DYLIB_PATH",
                        "PM_QA_IMAGES_DIR",
                        "PM_QA_LENS_RAW",
                    ):
                        env.pop(k, None)
                    if name == "lens" and args.profile in ("daily", "full"):
                        env["PM_QA_LENS_RAW"] = str(args.raw / "DSC08947.ARW")
                if name in PRIVATE:
                    env["PM_QA_IMAGES_DIR"] = str(args.images)
                    env["PM_QA_EVAL_SUITES_DIR"] = str(args.suites)
                    if os.getenv("PM_QA_RAW_DIR"):
                        env["PM_QA_RAW_DIR"] = str(args.raw)
                if name in PRIVATE or name in ("runtime", "performance", "legacy-rgb", "sweep"):
                    env.update(
                        RUST_MIN_STACK="16777216",
                        PM_MODELS=str(ROOT / "models"),
                        PM_AI_CPU="1",
                        CUDA_VISIBLE_DEVICES="",
                        PM_RETOUCH_TEST_IMAGE=str(args.images / "DSC04494.jpg"),
                        PM_RETOUCH_TEST_OUTPUT=str(out / name),
                        PM_RETOUCH_PERFORMANCE_OUTPUT=str(out / "performance"),
                    )
                    env.setdefault("PM_RETOUCH_MODELS", str(ROOT / "models"))
                    env.setdefault(
                        "ORT_DYLIB_PATH", str(ROOT / "models/onnxruntime-gpu/lib/libonnxruntime.so")
                    )
                if name == "python":
                    env.update(
                        PYTHONPATH=os.pathsep.join(
                            [str(ROOT / "ml/train"), str(ROOT / "ml/scripts"), str(ROOT)]
                        ),
                        CUDA_VISIBLE_DEVICES="",
                        OMP_NUM_THREADS="3",
                    )
                if name in ("window", "photos", "bundle", "sliders"):
                    for var in (
                        "PM_MODELS",
                        "PM_RETOUCH_MODELS",
                        "ORT_DYLIB_PATH",
                        "WAYLAND_DISPLAY",
                        "WAYLAND_SOCKET",
                    ):
                        env.pop(var, None)
                    if "bundle" in steps or args.profile == "daily":
                        env.pop("PM_QA_LEGACY", None)
                    env.update(PM_LANG="zh", PM_AI_CPU="1", APPIMAGE_EXTRACT_AND_RUN="1")
                row["environment"] = {
                    key: env[key]
                    for key in (
                        "PM_GPU_INDEX",
                        "PM_DISPLAY_GPU_INDEX",
                        "VK_DRIVER_FILES",
                        "PM_AI_CPU",
                        "PM_QA_TARGET",
                    )
                    if key in env
                }
                with gpu_slot(name, row):
                    proc = subprocess.Popen(
                        cmd,
                        stdout=fp,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=env,
                        cwd=ROOT / "rust/pm-sdk" if name in PRODUCTS else ROOT,
                    )
                    try:
                        row["exit_code"] = proc.wait(timeout=args.timeout)
                    except (subprocess.TimeoutExpired, KeyboardInterrupt):
                        os.killpg(proc.pid, signal.SIGTERM)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        raise
                if name == "build-products" and not row["exit_code"]:
                    args.product_exe, args.product_names, digest = prepare_products(log, staging)
                    data["product_binary_sha256"] = digest
                    row["groups"] = len(args.product_names)
                if name in ("models", "model-audit"):
                    if name == "models":
                        path = (
                            ROOT
                            / "ml/eval"
                            / args.feature
                            / "records"
                            / ("unified_" + out.name)
                            / "metrics.json"
                        )
                        check(path.is_file(), "missing model run")
                        audit = model_audit(out / name, args.images, args.feature, path)
                    else:
                        audit = json.loads((out / name / "evidence.json").read_text())
                    row.update(
                        evidence=f"{name}/index.md",
                        model_counts=audit["counts"],
                        passed=audit["counts"].get("PASS", 0),
                    )
                    check(audit["status"] == "PASS", f"模型证据 {audit['counts']}，见 {name}/index.md")
                if name in PRODUCTS:
                    if (out / name / "checks.jsonl").is_file():
                        c, observations = product_results(out, name)
                        row.update(observations=c, passed=c["PASS"], evidence=f"{name}/index.md")
                        check(not c["FAIL"], f"{c['FAIL']} checks failed")
                        if name == "portrait":
                            validate_observations(out, observations)
                        if args.profile == "full":
                            check(not c["REVIEW"], f"{c['REVIEW']} 项待复核")
                        check(c["PASS"] > 0, "no verified result")
                    else:
                        raise ValueError("missing SDK measurements, see log")
                if name == "sweep" and (out / name).is_dir():
                    row["scan"] = summarize_sweep(out / name)
                    check(row["scan"]["images"] == 4, "incomplete sweep")
                if name in ("photos", "window", "sliders"):
                    metrics = out / name / "metrics.json"
                    if metrics.is_file():
                        info = json.loads(metrics.read_text())
                        problems = [i["name"] for i in info["checks"] if not i["ok"]]
                        check(not problems, ", ".join(problems))
                        check("error" not in info, info.get("error"))
                check(not row["exit_code"], f"exit {row['exit_code']}")
                row.update(validate(name, log, out, args))
                row["status"] = "PASS"
            except (OSError, ValueError, KeyError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
                row["error"] = str(exc) or type(exc).__name__
                if row.get("exit_code"):
                    fp.flush()
                    details = failure_details(log, row["exit_code"])
                    if not row["error"].startswith("exit "):
                        details = row["error"] + " · " + details
                    row["error"] = details
                print(row["error"], file=fp)
                if isinstance(exc, KeyboardInterrupt):
                    data["status"] = "INTERRUPTED"
        row["seconds"] = round(time.monotonic() - start, 2)
        data["results"].append(row)
        print(row["status"], row.get("passed", ""), row.get("error", ""), flush=True)
        report(out, data)
        if data["status"] == "INTERRUPTED":
            return 130
        if name in ("build", "build-products") and row["status"] != "PASS":
            break  # never reuse a stale executable
    ok = len(data["results"]) == len(steps) and all(r["status"] == "PASS" for r in data["results"])
    data["status"] = "PASS" if ok else "FAIL"
    report(out, data)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
