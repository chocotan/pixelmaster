"""Summarize observations separately from the checks that decide the exit status."""

import json
from collections import Counter, defaultdict


def sweep_samples(folder):
    rows = defaultdict(list)
    overlaps = []
    samples = sorted(folder.glob("*/responses.json"))
    for path in samples:
        source = path.parent.name
        record = json.loads(path.read_text())
        for item in record["rows"]:
            rows[item["field"], item["value"]].append(dict(item, source=source))
        for item in record["wrinkle_overlap"]:
            if item["fraction_of_b"] is not None:
                overlaps.append((item["fraction_of_b"], source, item["a"], item["b"]))
    return samples, rows, overlaps


def sweep_issues(rows):
    unresolved = []
    errors = []
    for records in rows.values():
        errors.extend(r for r in records if "error" in r)
        if not any(r.get("response") == "visible" for r in records):
            unresolved.append(max(records, key=lambda r: (r.get("changed", 0), r.get("peak", 0))))
    return unresolved, errors


def summarize_sweep(folder):
    samples, rows, overlaps = sweep_samples(folder)
    unresolved, errors = sweep_issues(rows)
    counts = Counter(r.get("response", "error") for r in unresolved)
    summary = {
        "images": len(samples),
        "controls": len({k[0] for k in rows}),
        "directions": len(rows),
        "renders": sum(map(len, rows.values())),
        "errors": len(errors),
        "zero": counts["zero"],
        "weak": counts["weak"],
    }
    lines = [
        "# 独立滑杆响应复核",
        "",
        f"{summary['controls']} 个独立滑杆，{len(rows)} 个方向，{summary['renders']} 次试调。",
        "首图弱响应或零响应的方向增加场景复核。以下项目仍需确认适用场景和实际效果。",
        "变化按 RGB 任一通道至少 3 色阶统计。图板为原图、输出、8 倍绝对差。",
        "",
        "| 控件 | 值 | 峰值 | 变化像素 | 图板 |",
        "|---|---:|---:|---:|---|",
    ]
    for item in sorted(unresolved, key=lambda r: r.get("peak", 0)):
        records = rows[item["field"], item["value"]]
        links = " ".join(f"[{i['source']}]({i['source']}/{i['board']})" for i in records if "board" in i)
        lines.append(
            f"| {item['label']} | {item['value']:g} | {item.get('peak', '—')} | "
            f"{item.get('changed', '—')} | {links} |"
        )
    if errors:
        lines.extend(["", "## SDK 错误", *[f"- {e['source']} {e['label']} {e['error']}" for e in errors]])
    lines += [
        "",
        "## 去皱区域重叠最高的十组",
        "",
        "按两次单开绝对差的逐像素较小值之和除以 B 的变化总量。B 无响应时留空，弱响应占比可能很高。",
        "",
        "| 图片 | A | B | 占 B 的比例 |",
        "|---|---|---|---:|",
    ]
    for ratio, source, a, b in sorted(overlaps, reverse=True)[:10]:
        lines.append(f"| {source} | {a} | {b} | {ratio:.1%} |")
    lines += ["", *[f"- [{p.parent.name} 原始记录]({p.parent.name}/{p.name})" for p in samples]]
    (folder / "review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
