"""One registry for the public checks and explicit local-only lanes."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

# Each filter is also checked against libtest's results. A renamed test must not
# turn a historical regression into an empty, green cargo invocation.
REGRESSIONS = {
    "desktop": {
        "异步白平衡取样": "white_balance_picker_waits_for_linear_sample",
        "连拍筛选": "collapsed_burst_keeps_filtered_matches",
        "画笔松手": "pending_live_retained",
        "跨零拖动": "reset_slider_keeps_bar_id",
        "双击重置": "double_click_off_thumb",
        "轨道端点": "track_line_aligns",
        "放大平移底图": "retain_compatible_overview",
        "缩略图尺寸": "seed_proxy_image_never",
        "切图滚轮": "wheel_zoom_is_ignored",
        "重复分析": "frame_analysis_clears",
        "全美颜滑杆": "portrait_controls_drag_reset",
    },
    "warp-regression": {
        "睫毛保护": "aux_eyelash_attenuates",
        "脸缘与远端头发": "fluency_512_allow_keeps",
        "体态流畅手臂": "body_fluency_skips_interior",
        "多人躯干": "vertical_torso_unlocks",
        "垂直小腿": "exact_vertical_upright_shin",
        "屈膝站姿": "one_knee_bent_fashion",
        "鞋贴底边": "positive_long_legs_uses",
    },
    "retouch": {
        "唇纹投影": "down_projection_conserves_energy",
        "去皱连续性": "select_flw_combined_is_continuous",
        "细节降采样": "project_conserves_energy",
        "卧蚕范围": "fit_silkworm_curve_clamps",
        "美牙拖放": "transfer_l3_preserves_teeth_white",
        "发丝及衣服缓存": "hair_flyaway_change_does_not",
        "分析回退": "deterministic_cuda_load_fallback",
        "拖放底图采样": "preview_work_domain_is_stable_across_fidelity",
        "预览缓存精度": "interactive_material_cannot_be_promoted",
    },
}

FAST = {
    "contract": "pm-render-contract --lib",
    "shaders": "pm-gpu-engine --test shaders",
    "visual": "pm-engine --bin visualcheck -- visual_regression::",
    "desktop": "pm-desktop --features local-retouch --bin pm-desktop",
    "sdk": "pm-sdk --features local-retouch --test contracts --test config_environment --test renderer_selection",
    "warp-regression": "pm-ai --features local-retouch --lib",
    "retouch": "pm-sdk --features local-retouch --lib",
}

# window.py imports the fixture list standalone, without the CLI package.
if __package__:
    from .products import BEAUTY, CHARTS, PRODUCTS, SHAPE
else:
    from products import BEAUTY, CHARTS, PRODUCTS, SHAPE

PROFILES = {
    "inventory": [],
    "charts": list(CHARTS),
    "shape": list(SHAPE),
    "beauty": list(BEAUTY),
    "portrait": ["desktop", "portrait"],
    "products": ["desktop", *PRODUCTS],
    "fast": ["arch-check", "translations", *FAST],
    "workspace": ["rust-workspace", "python"],
    "python": ["python"],
    "sweep": ["desktop", "sweep"],
    "legacy-rgb": ["legacy-rgb"],
    "runtime": ["runtime", "performance"],
    "models": ["models"],
    "model-audit": ["model-audit"],
    "window": ["window"],
    "photos": ["photos"],
    "sliders": ["desktop", "sliders"],
    "release": ["bundle", "window"],
    "daily": [
        "arch-check",
        "translations",
        *FAST,
        "window",
        "photos",
        "sliders",
        "runtime",
        "performance",
        "sweep",
        *PRODUCTS,
    ],
    "full": [
        "arch-check",
        "translations",
        *FAST,
        "bundle",
        "window",
        "photos",
        "sliders",
        "runtime",
        "performance",
        "sweep",
        *PRODUCTS,
        "model-audit",
    ],
}


def inventory():
    """Index source declarations, not execution counts. Include private Rust modules."""
    crates = {}
    for manifest in sorted(ROOT.glob("rust/*/Cargo.toml")):
        crate = manifest.parent
        files = {}
        for tree in ("src", "tests", "examples", "qa"):
            for file in sorted((crate / tree).rglob("*.rs")):
                src = file.read_text()
                n = len(re.findall(r"(?m)^[ \t]*(?:#\[[^\]\n]*\][ \t]*)*#\[test\]", src))
                if n:
                    files[str(file.relative_to(ROOT))] = {
                        "tests": n,
                        "ignored": len(re.findall(r"(?m)^[ \t]*(?:#\[[^\]\n]*\][ \t]*)*#\[ignore\b", src)),
                    }
        crates[crate.name] = files
    # Only the versioned, portable Python suites belong to the workspace run.
    import subprocess

    py = subprocess.check_output(
        ["git", "ls-files", "--", "ml/**/test_*.py"], cwd=ROOT, text=True
    ).splitlines()
    return {
        "rust": crates,
        "python": py,
        "visual": [str(p.relative_to(ROOT)) for p in sorted(ROOT.glob("tests/visual/*.toml"))],
        "model_entry": "ml/eval/unified_eval.py",
        "profiles": PROFILES,
        "products": PRODUCTS,
        "regressions": REGRESSIONS,
    }


# The independent window and SDK masks are only meaningful on these exact inputs.
PHOTOS = {
    "DSC00173.jpg": "8d436fbfb593f3bc35662aab97814d34a7d9ee1f24e68676d9cdd67df0a4b7a4",
    "DSC04494.jpg": "a9e35c828bfbecf53c35d85758d5ffdef6765f684b4cec8a66dc379d208068b3",
    "DSC07526.jpg": "56df1f220b7ba7478c79210eb2d8260e95dbd6f03226bf63b71c275808506e8d",
    "DSC08394.jpg": "ac6b3d4a4cba968f3403c47284636ec27f174060883191efc2c8f6b59dc4bdbd",
    "DSC06729.jpg": "85fe57f45a8119d6d0c65b3f0fdd2eb4ab0d5df639d4d1a6529385f7b529022f",
}
