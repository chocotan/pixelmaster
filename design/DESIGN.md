# PixelMaster Design Language

## Product Context
PixelMaster is a professional desktop AI portrait-retouching application for commercial & wedding photographers (competitor to PixCake / 像素蛋糕). The UI must feel like a precision instrument: dark, dense, calm, and content-first. The photograph is the hero; chrome recedes.

## Platform
Desktop application (Windows / macOS), min window 1440×900, designed for 1920×1080 and 4K. Dense information layout like Lightroom / Capture One / DaVinci Resolve — NOT a mobile or marketing web layout.

## Color
- Theme: dark only for editing surfaces.
- Canvas / app background: #16181D (near-black neutral, zero color cast so it never pollutes color judgment)
- Panel background: #1E2128
- Raised / floating surface (dialogs, dropdowns): #262A33 with 1px border #333845
- Divider / hairline: #2B303B
- Primary accent (selection, active tool, key CTA): desaturated indigo-blue #6E8BFF — used sparingly
- AI-feature accent: soft violet #9B7BFF for AI portrait-retouch controls, to distinguish AI magic from manual tools
- Text primary: #E8EAF0; text secondary: #9BA1AE; text disabled: #5A606D
- Semantic: success #4CAF7D, warning #E0A44B, error #E05C5C
- Histogram RGB channel tints: #E05C5C / #4CAF7D / #5C8DE0
- Never use pure black #000 or pure white #FFF for large surfaces.

## Typography
- UI font: Inter (with "PingFang SC" / "Microsoft YaHei" fallback for CJK).
- Numeric/readout font: "JetBrains Mono" or tabular-nums Inter for EXIF, values, filenames.
- Scale: 11px micro labels, 12px panel labels, 13px body, 14px section headers (600 weight), 20px page titles.
- Slider rows: label left (secondary color), numeric value right (mono, editable), track center.

## Spacing & Density
- 4px base grid. Panel padding 12px. Slider row height 28px. Section group spacing 16px.
- Icon buttons 28×28px; tool rail buttons 36×36px.
- Corner radius: 6px panels/cards, 4px buttons/inputs, 999px pills/toggles.

## Iconography
- Thin 1.5px stroke line icons (Lucide-style), monochrome, accent color only when active.

## Key Components
- Filmstrip: bottom bar, 72px thumbnails, thin accent border on selection, rating dots & AI-badge on thumbs.
- Adjustment slider: custom two-tone track, subtle glow on hover, reset on double-click.
- Before/After compare: split-view divider with draggable handle.
- Histogram panel: top-right of inspector, RGB overlay curves.
- Mask overlay toggle: shows AI segmentation mask as colored overlay on canvas.
- Batch export queue: progress list with per-file progress bars and thumbnail.
- Toolbar (left rail): Library / Develop / AI Retouch / Export modes.
- Preset cards: horizontal scroll chips with mini preview thumbnails.
