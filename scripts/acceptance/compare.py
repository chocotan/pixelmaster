"""Compare two completed desktop acceptance runs without modifying either run."""

import argparse
import filecmp
import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from functools import reduce
from html import escape
from pathlib import Path

from .evidence import link, read_observations, status
from .products import PRODUCTS, status_for
from .review import sweep_issues, sweep_samples


def read_run(directory):
    directory = directory.resolve()
    data = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if data.get("status") not in ("PASS", "FAIL"):
        raise ValueError(f"{directory.name} 尚未结束或已中断")
    planned = data["planned"]
    groups = {row["name"]: row for row in data["results"]}
    if (
        len(groups) != len(data["results"])
        or len(set(planned)) != len(planned)
        or not set(groups).issubset(planned)
    ):
        raise ValueError(f"{directory.name} 存在重复或未登记的检查组")
    if not planned or not all(re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in planned):
        raise ValueError(f"{directory.name} 的检查组清单无效")
    return data, groups


def observations(folder, result):
    """Use recorded IDs, including disabled controls and individual window actions."""
    rows = {}
    expected = result.get("observations")
    if expected is not None or (folder / "checks.jsonl").is_file():
        records = read_observations(folder / "checks.jsonl")
    elif folder.name in {"window", "photos", "sliders"} and result:
        metrics = folder / "metrics.json"
        if not metrics.exists() and result["status"] == "FAIL":
            return rows
        records = (
            {"id": r["name"], "ok": r["ok"], "label": r.get("label", ""), "metrics": {}}
            for r in json.loads(metrics.read_text(encoding="utf-8"))["checks"]
        )
    elif result.get("scan"):
        samples, inputs, _ = sweep_samples(folder)
        if len(samples) != result["scan"]["images"] or len(inputs) != result["scan"]["directions"]:
            raise ValueError(f"{folder} 的扫描记录与报告统计不符")
        unresolved, errors = sweep_issues(inputs)
        for (field, degree), items in inputs.items():
            rows[f"{field}={degree:g}"] = ("PASS", items[0]["label"])
        for item in unresolved + errors:
            outcome = "FAIL" if "error" in item else "REVIEW"
            text = {"weak": "弱响应", "zero": "零响应"}.get(item.get("response"), "SDK 错误")
            rows[f"{item['field']}={item['value']:g}"] = (outcome, f"{item['label']} · {text}")
        return rows
    else:
        # A workspace can contain identically named cases in multiple crates.
        for key, count in Counter(result.get("cases", [])).items():
            for number in range(count):
                suffix = f" [{number + 1}]" if number else ""
                rows[key + suffix] = ("PASS", "")
        return rows
    for row in records:
        key = row["id"]
        if not key or key in rows:
            raise ValueError(f"{folder} 的测量编号为空或重复 {key}")
        rows[key] = (status_for(row), row.get("label", ""))
    counts = Counter(s for s, _ in rows.values())
    if expected is not None and counts != Counter(expected):
        raise ValueError(f"{folder} 的逐项记录与报告统计不符")
    if expected is None and result.get("passed") is not None and counts["PASS"] != result["passed"]:
        raise ValueError(f"{folder} 的动作记录与报告统计不符")
    return rows


def transition(before, after):
    if after == "MISSING":
        return "缺少证据"
    if after == "FAIL":
        return "仍然失败" if before == "FAIL" else "新增失败"
    if after == "REVIEW":
        return "仍待复核" if before == "REVIEW" else "新增复核"
    if before == "FAIL" and after == "PASS":
        return "已修复"
    if before == "MISSING":
        return "新增检查"
    if before != after:
        return "状态改变"
    return "不变"


def image_delta(left, right):
    """Measure like-for-like 8-bit PNG evidence. Never rescale or silently truncate."""
    if filecmp.cmp(left, right, shallow=False):
        return None
    from PIL import Image, ImageChops

    with Image.open(left) as a, Image.open(right) as b:
        if a.size != b.size or a.mode != b.mode:
            return {"reason": f"{a.size} {a.mode} → {b.size} {b.mode}"}
        if a.mode not in ("RGB", "RGBA", "L"):
            return {"reason": f"{a.mode} 文件有变化，未转换色彩模式"}
        # Pillow can expose a 16-bit RGB PNG as 8-bit RGB. Check IHDR before decoding.
        for path in (left, right):
            with path.open("rb") as stream:
                if stream.read(25)[24:] != b"\x08":
                    return {"reason": "文件有变化，非 8 位 PNG"}
        delta = ImageChops.difference(a, b)
        peak = reduce(ImageChops.lighter, delta.split())
        bounds = peak.getbbox()
        if not bounds:
            return None
        histogram = peak.histogram()
        return {
            "size": a.size,
            "bbox": bounds,
            "changed": sum(histogram[1:]),
            "ge3": sum(histogram[3:]),
            "peak": peak.getextrema()[1],
        }


def audit_rows(folder, result):
    if "model_counts" not in result:
        return {}
    data = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    rows = {entry["feature"]: entry for entry in data["models"]}
    if len(rows) != len(data["models"]) or Counter(
        item["status"] for item in rows.values()
    ) != Counter(result["model_counts"]):
        raise ValueError(f"{folder} 的模型记录与报告统计不符")
    return rows


def compare(before, after):
    left, old = read_run(before)
    right, new = read_run(after)
    summary = []
    checks = []
    images = []
    models = []
    for name in dict.fromkeys([*left["planned"], *right["planned"]]):
        a, b = old.get(name, {}), new.get(name, {})
        prior = a.get("status", "MISSING")
        current = b.get("status", "MISSING")
        group = {
            "name": name,
            "before": prior,
            "after": current,
            "change": transition(prior, current),
        }
        group["inputs_changed"] = bool(a and b and a.get("inputs") != b.get("inputs"))
        previous = audit_rows(before / name, a)
        current_models = audit_rows(after / name, b)
        for feature in sorted(previous.keys() | current_models.keys()):
            x, y = previous.get(feature, {}), current_models.get(feature, {})
            models.append(
                {
                    "name": feature,
                    "label": y.get("label") or x.get("label", feature),
                    "before": x.get("status", "NOT_RUN"),
                    "after": y.get("status", "NOT_RUN"),
                    "model_changed": bool(x and y and x.get("sha256") != y.get("sha256")),
                    "open_p0": len(y.get("open_p0", [])),
                }
            )
        first = observations(before / name, a) if a else {}
        second = observations(after / name, b) if b else {}
        group["counts"] = [len(first), len(second)]
        if not first and not second and "passed" in a and "passed" in b:
            group["counts"] = [a["passed"], b["passed"]]
            if b["passed"] < a["passed"]:
                group["change"] = "通过数减少"
        for key in sorted(first.keys() | second.keys()):
            x, label = first.get(key, ("MISSING", ""))
            y, title = second.get(key, ("MISSING", ""))
            if x == y and y not in ("FAIL", "REVIEW"):
                continue
            checks.append(
                {
                    "name": name,
                    "id": key,
                    "label": title or label,
                    "before": x,
                    "after": y,
                    "change": transition(x, y),
                }
            )
        # Compare only the SDK group's published top-level PNGs, never its cache
        # or window screenshots with timestamps, cursor positions and live text.
        group["compared_png"] = 0
        if "observations" in a and "observations" in b:
            old_png = {p.name: p for p in (before / name).glob("*.png") if p.is_file()}
            new_png = {p.name: p for p in (after / name).glob("*.png") if p.is_file()}
            for file in sorted(old_png.keys() | new_png.keys()):
                if file not in new_png:
                    diff = {"reason": "缺少图片"}
                elif file not in old_png:
                    diff = {"reason": "新增图片"}
                else:
                    group["compared_png"] += 1
                    diff = image_delta(old_png[file], new_png[file])
                if diff:
                    images.append({"name": name, "file": file, **diff})
        summary.append(group)
    return {
        "runs": [
            {
                "directory": p.name,
                **{
                    k: d.get(k)
                    for k in (
                        "commit",
                        "worktree_changed",
                        "profile",
                        "status",
                        "binary_sha256",
                        "product_binary_sha256",
                    )
                },
            }
            for p, d in ((before, left), (after, right))
        ],
        "groups": summary,
        "checks": checks,
        "images": images,
        "models": models,
    }


def render(out, before, after, report):
    def reference(root, name, file, title):
        path = root / name / file
        return link(os.path.relpath(path, out), title) if path.is_file() else "—"

    def row(item, cells):
        name = escape(item["name"])
        if item["name"] in PRODUCTS and "open_p0" not in item:
            name = f"{escape(PRODUCTS[item['name']])}<small>{name}</small>"
        return "<tr>" + "".join(f"<td>{v}</td>" for v in [name, *cells]) + "</tr>"

    def change(item):
        prior = "NA" if item["before"] == "MISSING" else item["before"]
        return f"{escape(item['change'])} · {status(prior)} → {status(item['after'])}"

    groups = report["groups"]
    issues = [g for g in groups if g["after"] in ("FAIL", "MISSING")]
    changes = Counter(c["change"] for c in report["checks"])
    changed = [i for i in report["images"] if i.get("reason") not in ("新增图片", "缺少图片")]
    missing = [i for i in report["images"] if i.get("reason") == "缺少图片"]
    blocked = bool(
        issues
        or changes["缺少证据"]
        or changes["新增失败"]
        or changes["仍然失败"]
        or any(m["after"] != "PASS" for m in report["models"])
        or missing
        or report["runs"][1]["status"] == "FAIL"
    )
    review = (
        changed
        or changes["状态改变"]
        or changes["新增复核"]
        or changes["仍待复核"]
        or any(m["model_changed"] for m in report["models"])
        or any(g["inputs_changed"] or g["change"] == "通过数减少" for g in groups)
    )
    report["status"] = "FAIL" if blocked else "REVIEW" if review else "PASS"
    counts = [
        ("失败或缺失组", len(issues)),
        ("新增失败", changes["新增失败"]),
        ("仍然失败", changes["仍然失败"]),
        ("已修复", changes["已修复"]),
        ("缺少检查", changes["缺少证据"]),
        ("检查待复核", changes["新增复核"] + changes["仍待复核"]),
        ("同名 PNG", sum(g["compared_png"] for g in groups)),
        ("图片有变化", len(changed)),
    ]
    if missing:
        counts.append(("缺少图片", len(missing)))
    if report["models"]:
        models = Counter(m["after"] for m in report["models"])
        counts += [
            ("模型失败", models["FAIL"]),
            ("模型缺证据", models["MISSING"] + models["NOT_RUN"]),
        ]
    cards = "".join(f"<div><b>{n}</b>{title}</div>" for title, n in counts)
    group_rows, check_rows, image_rows, model_rows = [], [], [], []
    for g in sorted(groups, key=lambda g: g["after"] not in ("FAIL", "MISSING")):
        group_rows.append(
            row(
                g,
                [
                    change(g),
                    " → ".join(map(str, g["counts"])),
                    str(g["compared_png"]),
                    "素材摘要改变" if g["inputs_changed"] else "",
                ],
            )
        )
    priority = {
        "新增失败": 0,
        "缺少证据": 1,
        "仍然失败": 2,
        "新增复核": 3,
        "仍待复核": 4,
        "已修复": 5,
    }
    for c in sorted(report["checks"], key=lambda c: priority.get(c["change"], 6)):
        check_rows.append(row(c, [change(c), escape(c["id"]), escape(c["label"])]))
    for model in sorted(report["models"], key=lambda m: m["after"] == "PASS"):
        model_rows.append(
            row(
                model,
                [
                    escape(model["label"]),
                    status(model["before"]),
                    status(model["after"]),
                    "已更换" if model["model_changed"] else "—",
                    str(model["open_p0"]),
                ],
            )
        )
    for i in (
        missing
        + sorted(changed, key=lambda d: -d.get("ge3", 0))
        + [i for i in report["images"] if i.get("reason") == "新增图片"]
    ):
        links = " · ".join(
            reference(root, i["name"], i["file"], label)
            for root, label in ((before, "基线"), (after, "本次"))
        )
        image_rows.append(
            row(
                i,
                [
                    escape(i["file"]),
                    links,
                    escape(i.get("reason", str(i.get("changed", "")))),
                    str(i.get("ge3", "—")),
                    str(i.get("peak", "—")),
                    str(i.get("bbox", "—")),
                ],
            )
        )
    template = Path(__file__).with_name("compare.html").read_text(encoding="utf-8")
    values = {
        "runs": " → ".join(reference(p, "", "report.html", p.name) for p in (before, after)),
        "status": status(report["status"]),
        "cards": cards,
        "groups": "".join(group_rows),
        "checks": "".join(check_rows),
        "models": "".join(model_rows),
        "images": "".join(image_rows),
    }
    html = re.sub(r"<!--(\w+)-->", lambda m: values[m[1]], template)
    (out / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "report.html").write_text(html, encoding="utf-8")
    print(report["status"], " · ".join(f"{k} {v}" for k, v in counts))
    print(out / "report.html")
    return int(blocked)


def main(args):
    parser = argparse.ArgumentParser(prog="qa.py compare", description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--report-dir", type=Path, help="base directory, defaults to the candidate's parent"
    )
    options = parser.parse_args(args)
    before, after = options.baseline.resolve(), options.candidate.resolve()
    if before == after:
        parser.error("需要两次不同的验收运行")
    try:
        report = compare(before, after)
        out = (options.report_dir or after.parent).resolve() / datetime.now(UTC).strftime(
            "comparison_%Y%m%dT%H%M%S_%fZ"
        )
        out.mkdir(parents=True, mode=0o700)
        return render(out, before, after, report)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
