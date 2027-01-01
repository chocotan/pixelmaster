"""Semantic product checks. Record each measured item instead of counting test binaries."""

import json
from pathlib import Path

# The names select SDK integration test targets. The separation is explicit to
# keep private media and GPU dependencies out of the public artifact job.
CHARTS = {
    "resampling": "奇数尺寸、旋转与翻转采样",
    "tone": "基础调色、HDR 和中性灰",
    "color": "全局色彩、HSL、分级和校准",
    "curves": "曲线",
    "film": "胶片与 LUT",
    "lens": "镜头校正",
    "composition": "构图、拉直与透视",
    "masks": "手动蒙版",
    "local_tone": "局部调色",
    "liquify": "手动液化",
    "repair": "手动修复和仿制图章",
    "delivery": "导出与交付",
}
SHAPE = {
    "hair_shape": "颅顶与头顶调整",
    "hairline": "发际线",
    "hair_volume": "发量轮廓及分侧",
    "head_narrow": "小脸与邻近人物",
    "forehead": "额高、额宽与头饰",
    "shouxiaba": "瘦下巴、颏尖与轮廓连续性",
    "facial_preset": "脸型预设、组合方向与分脸",
    "dianxiaba": "垫下巴、下颌连续性与持物",
    "facialrbf": "面部轮廓几何",
    "uvshape": "V 脸、脸部比例和 M 唇",
    "smile": "微笑与 3D 微笑",
    "gingiva": "露龈与角色选择",
    "eyesym": "眼睛对称",
    "face_symmetry": "面部对称",
    "face3d": "三维姿态",
    "browshape": "眉形",
    "eyeshape": "眼睛重塑",
    "mouthshape": "嘴部重塑",
    "noseshape": "鼻部重塑",
    "face_fluency": "脸部流畅",
    "face_slim": "瘦脸幅度、遮挡与人物隔离",
    "cheeks": "脸颊、下颌与下巴连续性",
    "body_slim": "全身塑形与背景保护",
    "body_fluency": "体态流畅与手臂内缘",
    "local_shape": "头颈、躯干和四肢物理方向",
    "long_legs": "腿长、鞋面与身材比例",
}
BEAUTY = {
    "tattoo": "祛纹身",
    "clavicle": "锁骨",
    "hand_neutral": "手部中性灰",
    "hand_veins": "手部祛青筋",
    "clothes": "服装祛褶与上下装分区",
    "hair_part": "发缝填充",
    "hair_color": "发色预设",
    "hair_gray": "祛白发",
    "hair_gloss": "发丝光泽",
    "hair_uniform": "发色统一",
    "hair_smooth": "头发柔顺",
    "hair_flyaway": "人物与背景祛碎发",
    "body_blemish": "身体祛瑕疵",
    "body_neutral": "身体中性灰",
    "body_hl": "身体高低频磨皮",
    "body_uniform": "身体肤色统一",
    "body_moisture": "身体水润",
    "armpit": "祛副乳",
    "stretch": "祛妊娠纹",
    "face_mole": "去痣",
    "lip_wrinkles": "唇纹修整",
    "neck_wrinkles": "祛颈纹",
    "beard": "祛胡须与胡型保护",
    "skin_smooth": "中性灰平整",
    "textured_smooth": "质感磨皮",
    "face_unify": "AI 面部肤色统一",
    "plump": "面部丰盈",
    "glasses": "眼镜祛反光",
    "makeup_removal": "妆容减淡",
    "faceblemish": "祛斑祛痘和独立痘斑子项",
    "foot_veins": "脚部祛青筋",
    "teeth_white": "牙齿美白、明度和祛黄",
    "teeth_repair": "牙齿祛瑕疵和边缘补齐",
    "eyelid": "双眼皮",
    "eyeredness": "祛红血丝",
    "red_eye": "眼白净化",
    "double_chin": "双下巴折痕和阴影",
    "jawline": "下颌线",
    "makeup_protect": "妆容保护",
    "skintexture": "肤质、光泽和清晰度",
    "skincolors": "肤色预设和自定义色卡",
    "skinuniform": "面部肤色均匀",
    "makeupcolors": "妆容预设、分脸和保护",
    "makeup_enhance": "眉眼唇和面部立体",
    "face_hl": "面部高低频磨皮",
    "neutralgray": "中性灰立体",
    "moisturize": "面部水润",
    "deoil": "面部祛油光",
    "darkcircle": "祛黑眼圈",
    "eyebag": "祛眼袋",
    "silkworm": "卧蚕",
    "eyelight": "眼神光",
    "eye_bright": "亮眼",
    "wrinkle_regions": "八区祛纹",
}
PRIVATE = {
    **SHAPE,
    "portrait": "人像逐控件、子项与预设",
    **BEAUTY,
    "match": "参考图追色",
    "raw": "RAW 显影、DCP、降噪与机身外观",
    "ai_masks": "智能蒙版与人物语义",
    "freeze": "液化智能冻结",
    "ai_remove": "智能消除与路人选择",
    "bokeh": "景深虚化",
    "relight": "人像重打光",
    "culling": "智能选片",
}
PRODUCTS = {**CHARTS, **PRIVATE}


def status_for(row):
    if row["ok"] is not True:
        return "FAIL"
    flags = row["metrics"] if isinstance(row["metrics"], dict) else {}
    if flags.get("unavailable"):
        return "UNAVAILABLE"
    if flags.get("review"):
        return "REVIEW"
    return "PASS"


def product_results(out: Path, name: str):
    group = out / name
    log = group / "checks.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines() if line]
    if not rows:
        raise ValueError(f"未记录 {name} 的成像结果")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{name} 中存在重复测量编号")
    counts = {"PASS": 0, "FAIL": 0, "REVIEW": 0, "UNAVAILABLE": 0}
    links = ["# " + PRODUCTS[name], "", "[原始测量](checks.jsonl)", ""]
    table = []
    for r in rows:
        metrics = r["metrics"]
        flags = metrics if isinstance(metrics, dict) else {}
        status = status_for(r)
        counts[status] += 1
        reason = flags.get("reason", "")
        board = flags.get("board")
        if isinstance(board, str) and (group / board).is_file():
            reason += f" [图]({board})"
        table.append((status, f"| {status} | `{r['id']}` | {r['label']} | {reason} |"))
    links += [
        " · ".join(f"{key} {value}" for key, value in counts.items()),
        "",
        "| 结果 | 检查 | 预期 | 说明 |",
        "|---|---|---|---|",
    ]
    order = ["FAIL", "REVIEW", "UNAVAILABLE", "PASS"]
    links += [line for _, line in sorted(table, key=lambda row: order.index(row[0]))]
    media = [p for p in sorted(group.glob("*.png")) if p.stat().st_size < 8 * 1024**2]
    if media:
        links += ["", "## 图像证据", "", " · ".join(f"[{p.stem}]({p.name})" for p in media)]
    (group / "index.md").write_text("\n".join(links) + "\n", encoding="utf-8")
    return counts, rows


def prepare_products(log, directory):
    """Pin a single test executable. A later cargo build must not change group results."""
    import hashlib
    import re
    import shutil
    import subprocess

    outputs = []
    for line in log.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            message.get("reason") == "compiler-artifact"
            and message.get("target", {}).get("name") == "products"
            and message.get("executable")
        ):
            outputs.append(Path(message["executable"]))
    if len(outputs) != 1:
        raise ValueError(f"expected one products test executable, got {outputs}")
    binary = directory / outputs[0].name
    shutil.copy2(outputs[0], binary)
    with binary.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    listing = subprocess.check_output([str(binary), "--ignored", "--list"], text=True, timeout=60)
    names = {}
    for test in re.findall(r"^([A-Za-z0-9_:]+): test$", listing, re.MULTILINE):
        module, _, _ = test.rpartition("::")
        group = module.rsplit("::", 1)[-1].removeprefix("product_")
        if group in names:
            raise ValueError("duplicate product group " + group)
        names[group] = test
    if names.keys() != PRODUCTS.keys():
        raise ValueError(f"product registry and binary differ: {sorted(names.keys() ^ PRODUCTS.keys())}")
    return binary, names, digest
