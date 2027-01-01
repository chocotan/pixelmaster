"""Build the cross-reference from the registered UI to this run's actual observations."""

import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

from .products import PRODUCTS, status_for

# An entry links to related evidence. A whole group's result is never copied
# into the per-field pixel verdict. Subcontrols inherit the primary field.
_FAMILIES = {
    "faceblemish": "retouch_blemish",
    "face_mole": "retouch_mole",
    "deoil": "deoil",
    "darkcircle": "dark_circle",
    "eyebag": "retouch_eye_bag",
    "lip_wrinkles": "retouch_lip_wrinkles",
    "double_chin": "retouch_double_chin",
    "jawline": "retouch_jawline",
    "beard": "retouch_beard retouch_beard_protect",
    "neck_wrinkles": "retouch_neck_wrinkles",
    "makeup_protect": "makeup_protect",
    "wrinkle_regions": (
        "retouch_forehead_wrinkles retouch_frown_wrinkles retouch_crow_feet retouch_nasal_wrinkles "
        "retouch_nasolabial_folds retouch_cheek_wrinkles retouch_marionette_lines retouch_perioral_wrinkles"
    ),
    "body_blemish": "retouch_body_blemish",
    "armpit": "retouch_armpit_fold",
    "stretch": "retouch_stretch_marks",
    "tattoo": "retouch_tattoo_remove",
    "skin_smooth": "skin_smooth",
    "neutralgray": "neutral_gray_stereoscopic",
    "body_neutral": "retouch_body_neutral_gray",
    "textured_smooth": "retouch_textured_smooth",
    "face_hl": "face_hl_smooth",
    "body_hl": "retouch_body_hlsmooth",
    "moisturize": "face_moisturize",
    "body_moisture": "body_moisturize",
    "clavicle": "retouch_clavicle",
    "plump": "retouch_plump",
    "skintexture": "skin_glow skin_texture skin_clarity texture_preset",
    "skincolors": (
        "skin_translucency skin_whiten skin_ruddy skin_tone_preset skin_tone_preset_amount "
        "skin_picker_amount skin_temperature skin_tint face_bright"
    ),
    "face_unify": "retouch_face_skin_unify",
    "body_uniform": "body_skin_uniform",
    "smile": "smile smile_3d",
    "teeth_repair": "retouch_teeth_blemish",
    "teeth_white": "teeth_white",
    "gingiva": "gum_reduce",
    "eyesym": "eye_sym",
    "eye_bright": "eye_bright",
    "eyeredness": "retouch_eye_redness",
    "red_eye": "eye_red",
    "glasses": "retouch_glasses_glare",
    "eyelid": "retouch_eyelid",
    "eyelight": "eyelight_preset",
    "silkworm": "silkworm",
    "makeup_enhance": "stereo_highlight stereo_shadow brow_enhance eye_makeup_enhance lip_enhance",
    "makeup_removal": "retouch_makeup_removal",
    "makeupcolors": "makeup_theme makeup_contact_preset makeup_blush_color makeup_lip_color",
    "hair_part": "retouch_hair_part",
    "hair_shape": "hair_crown hair_crown_top",
    "hair_volume": "hair_volume",
    "hair_flyaway": "retouch_hair_remove",
    "hair_smooth": "retouch_hair_smooth",
    "hair_gloss": "retouch_hair_gloss",
    "hair_gray": "retouch_hair_gray",
    "hair_uniform": "retouch_hair_color_unify",
    "hair_color": "hair_color_preset hair_color_amount",
    "hand_veins": "retouch_hand_veins",
    "hand_neutral": "retouch_hand_neutral",
    "foot_veins": "retouch_foot_veins",
    "clothes": "retouch_clothes_coarse retouch_clothes_detail",
    "body_slim": "body_slim body_slim_inc body_bg_protect pregnant_protect",
    "body_fluency": "body_fluency",
    "long_legs": "long_legs",
    "local_shape": (
        "body_height upper_body_len waist_len thigh calf little_head neck_len slim_neck swan_neck "
        "right_shoulder shoulder_width slim_arm chest_enlarge chest_lift slim_waist hips"
    ),
    "face_fluency": "face_fluency",
    "face_slim": "face_slim",
    "cheeks": "face_slim",
    "head_narrow": "face_small",
    "shouxiaba": "shouxiaba",
    "facial_preset": "facial_preset",
    "dianxiaba": "dianxiaba",
    "facialrbf": "temple quangu hegu face_width chin_len chin_sharp",
    "uvshape": "v_face short_face chin_tuck philtrum mid_face lower_face mouth_m",
    "hairline": "hairline",
    "forehead": "forehead_width forehead_height",
    "face3d": "face3d_pitch face3d_yaw face3d_roll",
    "browshape": "brow_thick brow_tilt brow_height brow_dist brow_shape brow_len brow_tail",
    "eyeshape": (
        "eye_size pupil_size eye_height eye_width eye_dist eye_pos eye_corner_in eye_corner_out "
        "eye_lid_down eye_tilt"
    ),
    "noseshape": "nose_size nose_len nose_wing nose_bridge nose_root nose_tip nose_shift",
    "mouthshape": "mouth_size mouth_width mouth_pos mouth_shift upper_lip lower_lip mouth_tilt",
    "face_symmetry": "sym_liquify",
}


def read_observations(path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def validate_observations(out: Path, rows):
    """Every requested on/off pair, including each preset and sign, needs its own result."""
    plan = json.loads((out / "portrait/plan.json").read_text())
    expected = Counter(
        (case["field"], case["variant"], scene["sample"])
        for scene in plan["scenes"]
        for case in scene["cases"]
    )
    expected.update((c["field"], None, None) for c in plan["disabled"])
    actual = Counter(
        (m["field"], m.get("variant"), m.get("sample"))
        for row in rows
        if isinstance(m := row["metrics"], dict) and "field" in m
    )
    if actual != expected:
        raise ValueError(
            f"人像配方缺失 {list(expected - actual)[:4]}，意外结果 {list(actual - expected)[:4]}"
        )


def link(path, text):
    return f'<a href="{quote(str(path), safe="/")}">{escape(str(text))}</a>'


def status(value):
    labels = {
        "PASS": "通过",
        "FAIL": "失败",
        "REVIEW": "待复核",
        "UNAVAILABLE": "已停用",
        "NOT_RUN": "未运行",
        "MISSING": "缺证据",
        "INTERRUPTED": "中断",
        "NA": "—",
    }
    return f'<span class="{escape(value)}">{labels.get(value, escape(value))}</span>'


def _read_partial(path):
    # Corrupt or interrupted measurements must never replace the original error.
    try:
        return list(read_observations(path))
    except (OSError, ValueError, KeyError):
        return []


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _table_row(cells, states):
    badges = " ".join(escape(s) for s in states)
    return f'<tr data-state="{badges}">' + "".join(f"<td>{v}</td>" for v in cells) + "</tr>"


def _controls(out, results, observations):
    controls = _read_json(out / "controls.json")
    if not controls:
        return [], []
    ui = _read_json(out / "sliders/metrics.json")
    drags = {row["name"]: row for row in ui.get("checks", [])}
    fields = defaultdict(list)
    for row in observations:
        m = row.get("metrics")
        if isinstance(m, dict) and "field" in m:
            fields[m["field"]].append(row)
    by_field = defaultdict(list)
    for group, names in _FAMILIES.items():
        for field in names.split():
            by_field[field].append(group)
    items, rows = [], []
    for c in controls:
        field = c["field"]
        groups = by_field[c.get("parent") or field]
        field_rows = fields[field]
        counts = Counter(status_for(row) for row in field_rows)
        ui_row = drags.get(field)
        ui_status = "NOT_RUN"
        if c["kind"] != "slider" or c.get("disabled"):
            ui_status = "NA"
        elif ui_row:
            ui_status = "PASS" if ui_row["ok"] else "FAIL"
        elif field in ui.get("planned", []):
            ui_status = "MISSING"
        expected = len(c.get("cases", []))
        if c.get("disabled"):
            pixel_status = "UNAVAILABLE"
        elif "portrait" not in results:
            pixel_status = "NOT_RUN"
        elif counts["FAIL"]:
            pixel_status = "FAIL"
        elif len(field_rows) != expected or not expected:
            pixel_status = "MISSING"
        elif counts["REVIEW"]:
            pixel_status = "REVIEW"
        else:
            pixel_status = "PASS"
        related = {g: results.get(g, {}).get("status", "NOT_RUN") for g in groups}
        cases = []
        for entry in field_rows:
            m = entry["metrics"]
            cases.append(
                {
                    k: m.get(k)
                    for k in ("sample", "variant", "board", "reason", "target_changed", "protected_changed")
                }
                | {"status": status_for(entry)}
            )
        items.append(
            {
                "field": field,
                "section": c["section"],
                "label": c["label"],
                "kind": c["kind"],
                "models": c.get("models", []),
                "ui": ui_status,
                "interaction": ui_row,
                "pixels": pixel_status,
                "expected": expected,
                "cases": cases,
                "related_groups": related,
            }
        )
        action = status(ui_status)
        if ui_row:
            action += f"<small>{ui_row.get('before')} → {ui_row.get('moved')} → {ui_row.get('reset')} · {ui_row.get('changed_px', '—')} px</small>"
        pixel = status(pixel_status)
        if c.get("disabled"):
            pixel += f"<small>{escape(c['disabled'])}</small>"
        elif cases:
            links = []
            for item in cases:
                title = f"{item['variant']} · {item['sample']}"
                ref = link("portrait/" + item["board"], title) if item["board"] else escape(title)
                details = f"{item['target_changed']} / {item['protected_changed']} px"
                links.append(f"<li>{ref} · {details} {escape(item['reason'] or '')}</li>")
            pixel += f"<details><summary>{counts['PASS']} / {expected} 档</summary><ul>{''.join(links)}</ul></details>"
        relatives = "<br>".join(
            (
                link(f"{g}/index.md", PRODUCTS[g])
                if (out / g / "index.md").is_file()
                else escape(PRODUCTS[g])
            )
            + " "
            + status(s)
            for g, s in related.items()
        )
        field_label = f"{escape(c['label'])}<small>{escape(field)}</small>"
        states = [ui_status, pixel_status, *related.values()]
        rows.append(
            _table_row([escape(c["section"]), field_label, action, pixel, relatives or "—"], states)
        )
    return items, rows


def render_index(out, data):
    """A local, offline report. Do not combine evidence from other source revisions."""
    results = {r["name"]: r for r in data["results"]}
    product_rows, flags, counts = [], [], Counter()
    observed = []
    for name, label in PRODUCTS.items():
        result = results.get(name, {})
        state = result.get("status", "NOT_RUN")
        counts[state] += 1
        metrics = result.get("observations", {})
        title = link(f"{name}/index.md", label) if (out / name / "index.md").exists() else escape(label)
        log = link(name + ".log", name) if result else escape(name)
        gaps = []
        if name == "portrait" or state == "FAIL" or metrics.get("REVIEW"):
            found = _read_partial(out / name / "checks.jsonl")
            if name == "portrait":
                observed = found
            for row in found:
                verdict = status_for(row)
                if verdict not in ("FAIL", "REVIEW"):
                    continue
                m = row["metrics"] if isinstance(row["metrics"], dict) else {}
                gaps.append(verdict)
                ref = link(f"{name}/{m['board']}", row["id"]) if m.get("board") else log
                flags.append(
                    _table_row(
                        [title, status(verdict), ref, escape(row["label"]), escape(m.get("reason", ""))],
                        [verdict],
                    )
                )
        product_rows.append(
            _table_row(
                [
                    title,
                    log,
                    status(state),
                    *(str(metrics.get(k, "—")) for k in ("PASS", "FAIL", "REVIEW", "UNAVAILABLE")),
                ],
                [state, *gaps],
            )
        )
    for name in data["planned"]:
        row = results.get(name)
        if not row or row["status"] == "FAIL":
            flags.append(
                _table_row(
                    [
                        escape(name),
                        status("FAIL" if row else "NOT_RUN"),
                        link(name + ".log", "日志") if row else "—",
                        "执行记录",
                        escape(row.get("error", "") if row else "前序步骤中断"),
                    ],
                    ["FAIL" if row else "NOT_RUN"],
                )
            )
    controls, control_rows = _controls(out, results, observed)
    totals = {
        "products": dict(counts),
        "controls": len(controls),
        "ui": dict(Counter(item["ui"] for item in controls)),
        "pixels": dict(Counter(item["pixels"] for item in controls)),
    }
    (out / "coverage.json").write_text(
        json.dumps({"summary": totals, "controls": controls}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    def table(title, headers, rows):
        if not rows:
            return ""
        head = "".join(f"<th>{v}</th>" for v in headers)
        return f"<section><h2>{title}</h2><table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></section>"

    summary = [
        (f"{counts['PASS']} / {len(PRODUCTS)}", "通过的产品组"),
        (str(counts["FAIL"]), "失败的产品组"),
        (str(totals["ui"].get("PASS", 0)), "通过拖动和复位的滑杆"),
        (str(totals["pixels"].get("PASS", 0)), "各档响应通过的条目"),
    ]
    cards = "".join(f"<div><strong>{v}</strong>{label}</div>" for v, label in summary)
    content = (
        table("优先检查", ["功能", "状态", "证据", "预期", "诊断"], flags)
        + table("人像控件", ["分区", "控件", "真实窗口", "区域响应", "相关专项组"], control_rows)
        + table("产品专项", ["功能", "执行记录", "状态", "通过", "失败", "待复核", "停用"], product_rows)
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    header = f"{escape(data['profile'])} · {status(data['status'])} · {escape(out.name)}"
    (out / "report.html").write_text(
        template.replace("<!--header-->", header)
        .replace("<!--summary-->", cards)
        .replace("<!--content-->", content),
        encoding="utf-8",
    )
    return totals
