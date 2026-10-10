# PixelMaster Design Language

## Direction

Professional native desktop photo editor. The user-approved reference is Lightroom Classic's workspace structure, adapted to PixelMaster's real functionality. The photograph is primary; neutral, compact chrome stays secondary. Approved prototype: `prototypes/classic/index.html`.

## Workspace

- Top: 58px brand/module bar. PixelMaster / 图库 / 修改照片 / 人像精修 / 导出.
- Left: 238px, collapsible navigator, actual project list with photo counts, and current file metadata. Import/export commands remain at the bottom.
- Center: 36px breadcrumb and panel-toggle bar, flexible photograph area, 38px image toolbar. The image keeps its aspect ratio with 20px minimum canvas padding.
- Right: 312px. Shared histogram and global/portrait/local tool selectors. Independent collapsible Basic, Tone Curve, Color Mixer and Calibration groups; portrait controls grouped by skin, color, eyes/teeth and geometry.
- Bottom: 130px full-width filmstrip including 30px project/filename bar. Horizontal scrolling, selected thumbnail visible, collapses to the header.
- Side-panel toggles remain accessible when either sidebar is hidden. F6/F7/F8 toggle filmstrip/left/right; numeric inputs retain keyboard focus only while editing.
- Minimum native window remains 1440x900 logical pixels; 1x and 2x DPI are tested. Wider windows give extra room to the center, not arbitrarily enlarged controls.

## Colors

| Role | Color |
|---|---|
| Application/header | #191919 |
| Panels | #242424 |
| Canvas | #4B4B4B |
| Toolbar/raised | #303030 |
| Divider | #3D3D3D |
| Raised border | #575757 |
| Primary text | #E1E1E1 |
| Secondary text | #B5B5B5 |
| Disabled text | #8A8A8A |
| Selection accent | #B8C9DF |
| Text on accent | #191919 |
| AI secondary accent | #C4CBD5 |

Avoid large blue/purple surfaces. RGB chart colors retain semantic meaning; they are not decorative accents.

## Typography And Controls

- 12px parameter labels; 13px editable numeric values in monospace; 11px metadata and helper states; 16px app identity.
- 42px parameter rows: label/value on the first line, full-width slider underneath. Do not truncate numerical values or wrap labels into adjacent rows.
- Group headers 37px, with a disclosure chevron and left-aligned text. Each group can expand independently.
- Use bundled gpui/Lucide icons and tooltips for familiar actions. Native buttons retain keyboard focus and disabled semantics.
- Project cards retain a stable cover region and one-line ellipsis title with a full tooltip.
- Functional tools only: do not add simulated presets, edit history, maps or printing panels.
- Fit and 100% only change view scale; before/after compare is press-and-hold and restores edited state on release.

## Validation

Current layout gate: `bash scripts/verify-ui-layout.sh` (delegates to `verify-classic-layout.py`).
Use `PM_UI_SCALE=2` for high-DPI and `PM_UI_BIN` for an explicit packaged app. No worker override or prewarm is used by default. `PM_CLASSIC_WORKER` is an explicit controlled-backend option for development comparisons.

Earlier `screens/` mockups and pre-Classic coordinate scripts are historical references, not the current native layout contract.
