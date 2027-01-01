"""Read-only evidence audit for installed models. Scoring belongs to unified_eval.py."""

import argparse
import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml/data"
SUITES = DATA / "eval_suites"


def database(name):
    conn = sqlite3.connect((DATA / name).as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return closing(conn)


@cache
def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def capture_roster(registry, feature=None):
    if feature and not feature.replace("_", "").isalnum():
        raise ValueError("invalid feature ID")
    rows = registry.execute(
        """
        SELECT m.feature_id,m.display_name,m.task_kind,m.deploy_rel_path,m.eval_suite_50,
               a.sha256,a.ort_parity_max,a.hygiene_pass,a.artifact_id,e.eval_id,e.verdict,e.metrics_json_path
        FROM models m LEFT JOIN model_artifacts a
          ON a.artifact_id=m.active_artifact_id AND m.feature_id=a.feature_id
        LEFT JOIN eval_records e ON e.eval_id=(
          SELECT eval_id FROM eval_records WHERE artifact_id=m.active_artifact_id
            AND feature_id=m.feature_id ORDER BY evaluated_at DESC,eval_id DESC LIMIT 1
        )
        WHERE m.status='active' AND (? IS NULL OR m.feature_id=?) ORDER BY m.feature_id
        """,
        (feature, feature),
    ).fetchall()
    if not rows:
        raise ValueError(f"没有匹配的现役模型 {feature or ''}")
    return rows


def blocked(catalog, sha):
    return catalog.execute("SELECT 1 FROM blocked_shas WHERE sha256=?", (sha,)).fetchone() is not None


def sample_files(path):
    with path.open(encoding="utf-8-sig", newline="") as fd:
        return list(csv.DictReader(fd))


def verify_suite(catalog, feature, suite, folder, issues, gaps):
    name = suite["suite_name"]
    root = SUITES / name
    if root.parent != SUITES or name != feature + "_50" or not suite["is_dedicated_50"]:
        gaps.append(f"{name} 未证明是 {feature} 的独立验收集")
        return {}
    if (ROOT / suite["suite_dir"]).resolve() != root.resolve():
        issues.append("评估集来源目录不符")
        return {}
    manifest = [
        json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines() if line.strip()
    ]
    hashes = set()
    seeds = set()
    selected = {}
    for item in manifest:
        image = (root / item["rel_path"]).resolve()
        if (
            not image.is_relative_to((root / "images").resolve())
            or item["suite"] != name
            or item["role"] != "eval_only"
            or item["feature"] != feature
            or not item.get("source")
            or item.get("seed") is None
        ):
            gaps.append("缺少独立 eval_only 样本、来源或种子")
            return {}
        sha = digest(image)
        if sha != item["sha256"] or not blocked(catalog, sha):
            issues.append(f"{image.name} 与登记的 SHA 不符或未列入训练排除清单")
            return {}
        hashes.add(sha)
        seeds.add(item["seed"])
        selected[image] = item["kind"]
    if len(manifest) != 50 or len(hashes) != 50 or len(seeds) != 50 or suite["n_total"] != 50:
        gaps.append("没有完整的 50 张独立图及种子")
    rows = sample_files(folder / f"layer1_{name}_per_image.csv")
    if len(rows) != 50 or {(ROOT / r["image_path"]).resolve() for r in rows} != selected.keys():
        gaps.append("逐图评估与独立验收集不一致")
        return {}
    effective = sum(
        r["is_positive"] == "True"
        and r["upstream_valid"] == "True"
        and selected[(ROOT / r["image_path"]).resolve()] != "hard_neg"
        for r in rows
    )
    if effective < 15:
        gaps.append(f"上游有效且非硬负例的正例只有 {effective} 张")
    return {
        "images": len(hashes),
        "effective_positives": effective,
        "upstream_valid": suite["n_upstream_valid"],
        "roles": dict(Counter(selected.values())),
    }


def audit_one(row, registry, catalog, reference, metrics=None):
    fid = row["feature_id"]
    issues, gaps = [], []
    item = {
        "feature": fid,
        "label": row["display_name"],
        "artifact_id": row["artifact_id"],
        "eval_id": row["eval_id"] if metrics is None else None,
        "sha256": row["sha256"],
        "recorded": row["verdict"] if metrics is None else None,
        "issues": issues,
        "gaps": gaps,
    }
    open_p0 = [
        r[0]
        for r in registry.execute(
            """SELECT issue_id FROM model_issues WHERE feature_id=?
                    AND severity='P0' AND status IN ('open','in_progress') ORDER BY issue_id""",
            (fid,),
        )
    ]
    item["open_p0"] = open_p0
    if open_p0:
        issues.append("P0 尚未关闭 " + ", ".join(map(str, open_p0)))
    if row["hygiene_pass"] != 1:
        gaps.append("登记的算子及导出检查未通过")
    if row["verdict"] != "PASS" and metrics is None:
        gaps.append(f"登记结果为 {row['verdict'] or '未验收'}")
    try:
        model = (ROOT / row["deploy_rel_path"]).resolve()
        if digest(model) != row["sha256"]:
            issues.append("现役文件与登记的 SHA 不符")
        path = metrics or ROOT / (row["metrics_json_path"] or "missing")
        item["metrics"] = str(path.relative_to(ROOT))
        doc = json.loads(path.read_text())
        if not isinstance(doc.get("hygiene"), dict):
            gaps.append("历史评估缺少按现役模型 SHA 绑定的统一体检记录")
            item["status"] = "FAIL" if issues else "MISSING"
            return item
        h = doc["hygiene"]
        if doc["feature"]["feature_id"] != fid or h["sha256"] != row["sha256"]:
            issues.append("记录中的模型与在用模型不一致")
        if doc.get("extra", {}).get("diagnostic_only"):
            gaps.append("仅有诊断记录")
        for key in ("layer1_verdict", "layer2_verdict", "final_verdict"):
            item[key] = doc[key]
            if doc[key] != "PASS":
                (issues if doc[key] == "FAIL" else gaps).append(f"{key}={doc[key]}")
        suites = doc["layer1_suites"]
        primary = [s for s in suites.values() if s.get("is_dedicated_50")]
        if len(primary) != 1:
            gaps.append("缺少唯一的独立 50 图记录")
        else:
            suite = primary[0]
            item["suite"] = suite["suite_name"]
            # Spatial LUT matching uses a dedicated paired-color protocol.
            # Its official Layer 1 decision does not depend on flow amplitude.
            if row["task_kind"] in ("retouch_rgb", "optical_flow") and fid != "ai_color_match":
                for key, test in {
                    "sim_med": lambda v: v >= 0.85,
                    "sim_p10": lambda v: v >= 0.7,
                    "ratio_med": lambda v: 0.8 <= v <= 1.2,
                    "quiet_fp_med": lambda v: 0 <= v <= 1.5,
                    "hard_neg_fp_med": lambda v: 0 <= v <= 1.5,
                }.items():
                    value = suite.get(key)
                    item[key] = value
                    if not finite(value):
                        gaps.append(f"缺少 {key}")
                    elif not test(value):
                        issues.append(f"{key}={value}")
                ort = h.get("ort_parity_max_abs_diff")
                if ort is None:
                    ort = row["ort_parity_max"]
                # Use raw values. A displayed 0.10 can represent a DC violation.
                for key, value, ok in (
                    ("DC", h.get("flat_skin_dc_max_u8"), lambda v: 0 <= v <= 0.10),
                    ("zero_mask", h.get("zero_mask_max"), lambda v: v == 0.0),
                    ("ORT", ort, lambda v: 0 <= v < 1e-4),
                ):
                    item[key] = value
                    if not finite(value):
                        gaps.append(f"缺少 {key}")
                    elif not ok(value):
                        issues.append(f"{key}={value}")
                for op in ("erf_count", "bn_count", "in_count"):
                    if h.get(op) != 0:
                        gaps.append(f"{op}={h.get(op)}")
            try:
                item["roster"] = verify_suite(catalog, fid, suite, path.parent, issues, gaps)
            except (OSError, ValueError, TypeError, KeyError) as e:
                gaps.append(f"独立集证据缺失 {e}")
        if len(reference) != 191 or suites.get("test191", {}).get("n_total") != 191:
            gaps.append("缺少完整 191 张实拍记录")
        else:
            rows = sample_files(path.parent / "layer1_test191_per_image.csv")
            if len(rows) != 191 or {(ROOT / r["image_path"]).resolve() for r in rows} != reference:
                gaps.append("191 实拍逐图清单不一致")
        sdk = doc.get("layer2_sdk") or {}
        if not sdk.get("n_photos") or sdk.get("n_sdk_error") != 0 or sdk.get("n_ok") != sdk["n_photos"]:
            gaps.append("SDK 成片记录缺失或有错误")
        if sdk.get("protected_harm_violations"):
            issues.append("SDK 保护区存在越界")
        if not sdk.get("runner_sha256"):
            gaps.append("未记录 SDK 程序 SHA")
        for board in ("layer1_compare", "layer1_diff", "layer1_worst5", "layer2_sdk_e2e"):
            if not (path.parent / (doc.get("boards", {}).get(board) or "missing")).is_file():
                gaps.append(f"缺少 {board}")
    except (OSError, ValueError, TypeError, KeyError) as e:
        gaps.append(f"缺少可读的现役验收证据 {e}")
    item["status"] = "FAIL" if issues else "MISSING" if gaps else "PASS"
    return item


def audit(out, images, feature=None, metrics=None):
    out.mkdir(parents=True, exist_ok=True)
    with database("model_registry.sqlite") as registry, database("catalog.sqlite") as catalog:
        roster = capture_roster(registry, feature)
        reference = {p.resolve() for p in images.glob("*.jpg")}
        excluded = sum(blocked(catalog, digest(p)) for p in reference)
        rows = [audit_one(r, registry, catalog, reference, metrics) for r in roster]
    counts = Counter(r["status"] for r in rows)
    valid = excluded == len(reference) == 191 and counts["PASS"] == len(rows)
    result = {
        "status": "PASS" if valid else "FAIL",
        "counts": dict(counts),
        "reference": {"unique_paths": len(reference), "blocked": excluded},
        "models": rows,
    }
    (out / "evidence.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = [
        "# 现役模型验收证据 · " + result["status"],
        "",
        f"在用 {len(rows)} 个，证据齐全 {counts['PASS']} 个，有失败项 {counts['FAIL']} 个，缺证据 {counts['MISSING']} 个。实拍训练隔离 {excluded} / 191。",
        "只读核对现役文件、统一评估的原始记录和未关闭的严重缺陷。未训练、部署或改写历史评分。",
        "",
        "| 功能 | 证据 | 原记录 | 失败项 | 缺口 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        report.append(
            f"| {row['label']} (`{row['feature']}`) | {row['status']} | {row['recorded'] or '—'} | "
            + "，".join(row["issues"])
            + " | "
            + "，".join(row["gaps"])
            + " |"
        )
    (out / "index.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("--feature")
    args = parser.parse_args()
    result = audit(args.out, args.images, args.feature)
    print(result["status"], result["counts"], result["reference"])
    raise SystemExit(0 if result["status"] == "PASS" else 1)
