#!/usr/bin/env python3
"""Sync and compress open-source RAW camera/lens profile databases for PixelMaster.

Collects upstream open-source camera metadata from darktable, RawTherapee, and
optionally Lensfun, compresses large JSON catalogs with Zstandard when available,
and emits a deterministic manifest.json with file sizes, SHA-256 digests, and
upstream license metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DARKTABLE_LICENSE = {
    "name": "darktable",
    "license": "GPL-3.0-or-later",
    "url": "https://www.darktable.org/",
    "notes": "Camera white balance presets (wb_presets.json) and noise profiles (noiseprofiles.json).",
}

RAWTHERAPEE_LICENSE = {
    "name": "RawTherapee",
    "license": "GPL-3.0-or-later",
    "url": "https://www.rawtherapee.com/",
    "notes": "Camera constants (camconst.json), camera model aliases, and optional open-source DCP profiles.",
}

LENSFUN_LICENSE = {
    "name": "Lensfun",
    "license": "CC-BY-SA-3.0",
    "url": "https://lensfun.github.io/",
    "notes": "Lens calibration XML database licensed under Creative Commons Attribution-ShareAlike 3.0.",
}

LENSFUN_LICENSE_TEXT = """Lensfun Lens Calibration Database
License: Creative Commons Attribution-ShareAlike 3.0 Unported (CC-BY-SA-3.0)
Upstream: https://lensfun.github.io/
License text: https://creativecommons.org/licenses/by-sa/3.0/

The XML calibration files in this directory are derived from the open-source
Lensfun database and are redistributed under CC-BY-SA-3.0.
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_zstd_backend(disable: bool) -> str | None:
    if disable:
        return None
    try:
        import zstandard  # noqa: F401

        return "python-zstandard"
    except ImportError:
        pass
    if shutil.which("zstd"):
        return "zstd-cli"
    return None


def compress_zstd(src: Path, dst: Path, backend: str, level: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if backend == "python-zstandard":
        import zstandard

        cctx = zstandard.ZstdCompressor(level=level)
        raw = src.read_bytes()
        dst.write_bytes(cctx.compress(raw))
        return
    if backend == "zstd-cli":
        subprocess.run(
            ["zstd", "-q", "-f", f"-{level}", "-o", str(dst), str(src)],
            check=True,
        )
        return
    raise ValueError(f"Unsupported zstd backend: {backend}")


def validate_json_file(path: Path) -> None:
    with path.open("r", encoding="utf-8") as fh:
        json.load(fh)


def record_entry(
    out_root: Path,
    dst: Path,
    *,
    source: str,
    license_id: str,
    compressed: bool = False,
    original_size: int | None = None,
) -> dict[str, Any]:
    size = dst.stat().st_size
    entry: dict[str, Any] = {
        "path": dst.relative_to(out_root).as_posix(),
        "source": source,
        "license": license_id,
        "size": size,
        "sha256": sha256_file(dst),
        "compressed": compressed,
    }
    if compressed and original_size is not None:
        entry["originalSize"] = original_size
    return entry


def sync_darktable(
    src_dir: Path,
    out_dir: Path,
    zstd_backend: str | None,
    zstd_level: int,
    *,
    compression_disabled: bool = False,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not src_dir.is_dir():
        print(f"[warn] darktable source directory not found: {src_dir}", file=sys.stderr)
        return records

    for filename in ("wb_presets.json", "noiseprofiles.json"):
        src = src_dir / filename
        if not src.is_file():
            print(f"[warn] darktable file missing, skipping: {src}", file=sys.stderr)
            continue
        validate_json_file(src)
        orig_size = src.stat().st_size
        plain_dst = out_dir / filename
        zst_dst = out_dir / f"{filename}.zst"

        if zstd_backend is not None:
            compress_zstd(src, zst_dst, zstd_backend, zstd_level)
            if plain_dst.exists():
                plain_dst.unlink()
            ratio = (zst_dst.stat().st_size / orig_size * 100.0) if orig_size else 0.0
            print(
                f"[darktable] {filename} -> {zst_dst.name} "
                f"({orig_size:,} -> {zst_dst.stat().st_size:,} bytes, {ratio:.1f}%)"
            )
            records.append(
                record_entry(
                    out_dir,
                    zst_dst,
                    source="darktable",
                    license_id=DARKTABLE_LICENSE["license"],
                    compressed=True,
                    original_size=orig_size,
                )
            )
        else:
            shutil.copy2(src, plain_dst)
            if zst_dst.exists():
                zst_dst.unlink()
            reason = (
                "--no-compress"
                if compression_disabled
                else "install python 'zstandard' or 'zstd' CLI to compress"
            )
            print(
                f"[darktable] {filename} copied uncompressed ({orig_size:,} bytes; {reason})"
            )
            records.append(
                record_entry(
                    out_dir,
                    plain_dst,
                    source="darktable",
                    license_id=DARKTABLE_LICENSE["license"],
                    compressed=False,
                )
            )
    return records


def sync_rawtherapee(
    src_dir: Path,
    out_dir: Path,
    *,
    include_dcp: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not src_dir.is_dir():
        print(f"[warn] RawTherapee source directory not found: {src_dir}", file=sys.stderr)
        return records

    camconst = src_dir / "camconst.json"
    if camconst.is_file():
        dst = out_dir / "camconst.json"
        shutil.copy2(camconst, dst)
        print(f"[rawtherapee] camconst.json ({dst.stat().st_size:,} bytes)")
        records.append(
            record_entry(
                out_dir,
                dst,
                source="rawtherapee",
                license_id=RAWTHERAPEE_LICENSE["license"],
            )
        )
    else:
        print(f"[warn] RawTherapee camconst.json missing: {camconst}", file=sys.stderr)

    dcp_src_dir = src_dir / "dcpprofiles"
    aliases_src = dcp_src_dir / "camera_model_aliases.json"
    if aliases_src.is_file():
        validate_json_file(aliases_src)
        aliases_dst = out_dir / "camera_model_aliases.json"
        shutil.copy2(aliases_src, aliases_dst)
        print(f"[rawtherapee] camera_model_aliases.json ({aliases_dst.stat().st_size:,} bytes)")
        records.append(
            record_entry(
                out_dir,
                aliases_dst,
                source="rawtherapee",
                license_id=RAWTHERAPEE_LICENSE["license"],
            )
        )
    else:
        print(
            f"[warn] RawTherapee camera_model_aliases.json missing: {aliases_src}",
            file=sys.stderr,
        )

    if include_dcp:
        if not dcp_src_dir.is_dir():
            print(
                f"[warn] RawTherapee dcpprofiles directory missing: {dcp_src_dir}",
                file=sys.stderr,
            )
            return records
        dcp_out_dir = out_dir / "dcp"
        dcp_out_dir.mkdir(parents=True, exist_ok=True)
        dcp_files = sorted(
            p for p in dcp_src_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dcp"
        )
        total_bytes = 0
        for src in dcp_files:
            dst = dcp_out_dir / src.name
            shutil.copy2(src, dst)
            total_bytes += dst.stat().st_size
            records.append(
                record_entry(
                    out_dir,
                    dst,
                    source="rawtherapee",
                    license_id=RAWTHERAPEE_LICENSE["license"],
                )
            )
        if aliases_src.is_file():
            dcp_aliases = dcp_out_dir / "camera_model_aliases.json"
            shutil.copy2(aliases_src, dcp_aliases)
            records.append(
                record_entry(
                    out_dir,
                    dcp_aliases,
                    source="rawtherapee",
                    license_id=RAWTHERAPEE_LICENSE["license"],
                )
            )
        print(
            f"[rawtherapee] Copied {len(dcp_files)} DCP profiles "
            f"({total_bytes / 1048576:.1f} MiB) into {dcp_out_dir}"
        )

    return records


def sync_lensfun(src_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not src_dir.is_dir():
        print(f"[warn] Lensfun source directory not found: {src_dir}", file=sys.stderr)
        return records

    lensfun_out = out_dir / "lensfun"
    lensfun_out.mkdir(parents=True, exist_ok=True)
    xml_files = sorted(
        p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml"
    )
    total_bytes = 0
    for src in xml_files:
        dst = lensfun_out / src.name
        shutil.copy2(src, dst)
        total_bytes += dst.stat().st_size
        records.append(
            record_entry(
                out_dir,
                dst,
                source="lensfun",
                license_id=LENSFUN_LICENSE["license"],
            )
        )

    timestamp_src = src_dir / "timestamp.txt"
    if timestamp_src.is_file():
        timestamp_dst = lensfun_out / "timestamp.txt"
        shutil.copy2(timestamp_src, timestamp_dst)
        records.append(
            record_entry(
                out_dir,
                timestamp_dst,
                source="lensfun",
                license_id=LENSFUN_LICENSE["license"],
            )
        )

    license_dst = lensfun_out / "LICENSE-CC-BY-SA-3.0.txt"
    license_dst.write_text(LENSFUN_LICENSE_TEXT, encoding="utf-8")
    records.append(
        record_entry(
            out_dir,
            license_dst,
            source="lensfun",
            license_id=LENSFUN_LICENSE["license"],
        )
    )
    print(
        f"[lensfun] Copied {len(xml_files)} XML files "
        f"({total_bytes / 1048576:.2f} MiB) + CC-BY-SA-3.0 notice into {lensfun_out}"
    )
    return records


def write_manifest(
    out_dir: Path,
    records: list[dict[str, Any]],
    *,
    sources: dict[str, str],
    zstd_backend: str | None,
    zstd_level: int,
    include_lensfun: bool,
) -> Path:
    records_sorted = sorted(records, key=lambda r: r["path"])
    total_size = sum(int(r["size"]) for r in records_sorted)
    total_original = sum(int(r.get("originalSize", r["size"])) for r in records_sorted)

    licenses: dict[str, Any] = {
        "darktable": DARKTABLE_LICENSE,
        "rawtherapee": RAWTHERAPEE_LICENSE,
    }
    if include_lensfun:
        licenses["lensfun"] = LENSFUN_LICENSE

    manifest = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "compression": (
            {"algorithm": "zstd", "backend": zstd_backend, "level": zstd_level}
            if zstd_backend is not None
            else {"algorithm": "none", "backend": None, "level": 0}
        ),
        "sources": sources,
        "licenses": licenses,
        "summary": {
            "fileCount": len(records_sorted),
            "totalBytes": total_size,
            "originalBytes": total_original,
        },
        "files": records_sorted,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("raw-profiles"),
        help="Destination directory for synced raw profile assets (default: raw-profiles)",
    )
    ap.add_argument(
        "--source-darktable",
        type=Path,
        default=Path("/usr/share/darktable"),
        help="darktable data directory containing wb_presets.json and noiseprofiles.json",
    )
    ap.add_argument(
        "--source-rawtherapee",
        type=Path,
        default=Path("/usr/share/rawtherapee"),
        help="RawTherapee data directory containing camconst.json and dcpprofiles/",
    )
    ap.add_argument(
        "--source-lensfun",
        type=Path,
        default=Path("/usr/share/lensfun/version_1"),
        help="Lensfun XML database directory (used when --include-lensfun is enabled)",
    )
    ap.add_argument(
        "--include-dcp",
        action="store_true",
        help="Copy open-source .dcp camera profiles from RawTherapee into <output>/dcp/",
    )
    ap.add_argument(
        "--include-lensfun",
        action="store_true",
        help="Copy Lensfun XML database and CC-BY-SA-3.0 license notice into <output>/lensfun/",
    )
    ap.add_argument(
        "--zstd-level",
        type=int,
        default=15,
        help="Zstandard compression level for JSON catalogs (1-19, default: 15)",
    )
    ap.add_argument(
        "--no-compress",
        action="store_true",
        help="Copy JSON files uncompressed even when zstd is available",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not (1 <= args.zstd_level <= 19):
        raise SystemExit("--zstd-level must be between 1 and 19")

    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zstd_backend = detect_zstd_backend(args.no_compress)

    records: list[dict[str, Any]] = []
    records.extend(
        sync_darktable(
            args.source_darktable,
            out_dir,
            zstd_backend,
            args.zstd_level,
            compression_disabled=args.no_compress,
        )
    )
    records.extend(
        sync_rawtherapee(
            args.source_rawtherapee,
            out_dir,
            include_dcp=args.include_dcp,
        )
    )
    if args.include_lensfun:
        records.extend(sync_lensfun(args.source_lensfun, out_dir))

    if not records:
        print("[error] No profile assets were synced from the specified sources.", file=sys.stderr)
        return 1

    sources = {
        "darktable": str(args.source_darktable),
        "rawtherapee": str(args.source_rawtherapee),
    }
    if args.include_lensfun:
        sources["lensfun"] = str(args.source_lensfun)

    manifest_path = write_manifest(
        out_dir,
        records,
        sources=sources,
        zstd_backend=zstd_backend,
        zstd_level=args.zstd_level,
        include_lensfun=args.include_lensfun,
    )
    print(f"[manifest] Wrote {manifest_path} ({len(records)} files indexed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
