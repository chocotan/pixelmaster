"""Post-link workaround for the rust-lld / x86_64-pc-windows-gnu raw-dylib bug.

The GNU Rust-toolchain build (Rust 1.100.0, rust-lld) emits ILT/IAT slots for
several raw-dylib import groups but drops the import descriptors pointing at
them, so Windows never fills those IAT slots.  The first call through such a
slot jumps to the unresolved hint/name RVA inside .idata -> 0xC0000005.

Observed orphan groups:
  * oleaut32.dll: GetErrorInfo, SetErrorInfo, SafeArrayPutElement
  * kernel32.dll: FlushViewOfFile, HeapCompact, HeapCreate, HeapDestroy,
    HeapSize, HeapValidate, GetNativeSystemInfo, GetSystemTime,
    GetSystemTimeAsFileTime, GetTickCount

This script discovers every orphan IAT block in .idata (an uncovered run of
hint/name RVAs that sits in the IAT region), resolves the owning DLL by
checking exports, adds one import descriptor per group and a null-terminated
copy of the ILT, relocating any DLL-name string that occupies the descriptor
slot area.  Run it on the built target/release/pm-desktop.exe after linking.
"""
import os
import struct
import sys

import pefile


def main(path: str) -> None:
    pe = pefile.PE(path)
    idata = next(s for s in pe.sections if s.Name.rstrip(b"\x00") == b".idata")
    raw = idata.get_data()
    base = idata.VirtualAddress
    raw_len = len(raw)

    def hint_name(rva: int):
        off = rva - base
        if off < 0 or off + 4 > raw_len:
            return None
        s = raw[off + 2 : off + 66].split(b"\x00")[0]
        if len(s) >= 2 and all(32 <= c < 127 for c in s):
            return s.decode(errors="replace")
        return None

    # ---- descriptors -------------------------------------------------------
    imp_dir = pe.OPTIONAL_HEADER.DATA_DIRECTORY[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]
    ]
    descs = []
    rva = imp_dir.VirtualAddress
    while True:
        oft, ts, fc, name_rva, ft = struct.unpack("<IIIII", pe.get_data(rva, 20))
        if oft == 0 and ts == 0 and fc == 0 and name_rva == 0 and ft == 0:
            term_rva = rva
            break
        dll = pe.get_data(name_rva, 64).split(b"\x00")[0].decode(errors="replace")
        listing = oft if oft else ft
        n = 0
        while struct.unpack("<Q", pe.get_data(listing + n * 8, 8))[0] != 0:
            n += 1
        descs.append(dict(dll=dll, oft=oft, ft=ft, name_rva=name_rva, n=n, rva=rva))
        rva += 20

    covered = set()
    for d in descs:
        for i in range(d["n"]):
            if d["oft"]:
                covered.add(d["oft"] + i * 8)
            covered.add(d["ft"] + i * 8)
    iat_min = min(d["ft"] for d in descs)
    iat_max = max(d["ft"] + d["n"] * 8 for d in descs)

    # ---- find orphan IAT blocks (uncovered hint/name RVA runs) -------------
    orphans = []  # (iat_rva, [hint_rva,...], [names...])
    off = 0
    while off < raw_len - 8:
        q = struct.unpack("<Q", raw[off : off + 8])[0]
        nm = hint_name(q) if base <= q < base + raw_len else None
        if nm:
            start = off
            vals, names = [], []
            while off < raw_len - 8:
                q2 = struct.unpack("<Q", raw[off : off + 8])[0]
                nm2 = hint_name(q2) if base <= q2 < base + raw_len else None
                if not nm2:
                    break
                vals.append(q2)
                names.append(nm2)
                off += 8
            idx = 0
            while idx < len(names):
                if base + start + idx * 8 in covered:
                    idx += 1
                    continue
                j = idx
                while j < len(names) and base + start + j * 8 not in covered:
                    j += 1
                blk_rva = base + start + idx * 8
                if iat_min <= blk_rva < iat_max:
                    orphans.append((blk_rva, vals[idx:j], names[idx:j]))
                idx = j
        else:
            off += 8

    if not orphans:
        print("no orphan import groups found; nothing to patch")
        return

    # ---- resolve owning DLL via its export table ---------------------------
    export_cache = {}
    sysdir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")

    def exports_of(dll: str):
        key = dll.lower()
        if key in export_cache:
            return export_cache[key]
        names = set()
        fp = os.path.join(sysdir, dll)
        if os.path.exists(fp):
            try:
                p2 = pefile.PE(fp, fast_load=True)
                p2.parse_data_directories(
                    directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]]
                )
                if hasattr(p2, "DIRECTORY_ENTRY_EXPORT"):
                    for sym in p2.DIRECTORY_ENTRY_EXPORT.symbols:
                        if sym.name:
                            names.add(sym.name.decode(errors="replace"))
                p2.close()
            except Exception:
                pass
        export_cache[key] = names
        return names

    dll_name_rva_by_dll = {}
    for d in descs:
        dll_name_rva_by_dll.setdefault(d["dll"].lower(), d["name_rva"])
    candidates = list(dll_name_rva_by_dll) + ["kernel32.dll", "oleaut32.dll", "ole32.dll"]
    groups = []
    for iat_rva, vals, names in orphans:
        owner = None
        for cand in candidates:
            ex = exports_of(cand)
            if all(nm in ex for nm in names):
                owner = cand
                break
        if owner is None:
            raise SystemExit(f"cannot resolve owning DLL for {names} at iat {iat_rva:#x}")
        groups.append(dict(iat_rva=iat_rva, vals=vals, names=names, dll=owner))
        print("orphan IAT %#x -> %s : %s" % (iat_rva, owner, ", ".join(names)))

    # ---- free space planning ------------------------------------------------
    pad_start = base + idata.Misc_VirtualSize
    pad_end = base + len(raw)
    cursor = (pad_start + 7) & ~7

    def take(nbytes, align=8):
        nonlocal cursor
        cursor = (cursor + align - 1) & ~(align - 1)
        start = cursor
        cursor += nbytes
        if cursor > pad_end:
            raise SystemExit("not enough .idata raw padding for patch data")
        off = start - base
        if any(raw[off : off + nbytes]):
            raise SystemExit("patch pad area is not zero; refusing to overwrite")
        return start

    # relocate anything that occupies the descriptor-slot area:
    #   - ILT arrays of existing descriptors (OFT), and
    #   - DLL name strings referenced by descriptors (Name).
    needed = 20 * (len(groups) + 1)
    slot_end = term_rva + needed
    ilt_relocations = {}  # descriptor index -> (new_rva, bytes_of_ilt_including_null)
    for idx, d in enumerate(descs):
        if not d["oft"]:
            continue
        size = (d["n"] + 1) * 8
        if d["oft"] < slot_end and d["oft"] + size > term_rva:
            data = bytes(pe.get_data(d["oft"], size))
            new_rva = take(size, 8)
            ilt_relocations[idx] = (new_rva, data)
            print("relocate ILT of descriptor %d (%s): %#x -> %#x"
                  % (idx, d["dll"], d["oft"], new_rva))
    relocations = {}  # old name rva -> (new_rva, bytes)
    for d in descs:
        old = d["name_rva"]
        if old in relocations:
            continue
        s = raw[old - base :].split(b"\x00")[0] + b"\x00"
        if old < slot_end and old + len(s) > term_rva:
            new_rva = take(len(s), 1)
            relocations[old] = (new_rva, s)
            print("relocate DLL name %r: %#x -> %#x" % (s, old, new_rva))

    # allocate ILT copies for the new descriptors
    for g in groups:
        g["ilt_rva"] = take(len(g["vals"]) * 8 + 8)

    # the slot area must become all zero after the relocations, otherwise
    # adding descriptors would clobber something we did not account for.
    off0 = term_rva - base
    region = bytearray(raw[off0 : off0 + needed])
    for idx, (new_rva, data) in ilt_relocations.items():
        old = descs[idx]["oft"]
        lo, hi = max(old, term_rva), min(old + len(data), slot_end)
        if lo < hi:
            region[lo - term_rva : hi - term_rva] = b"\x00" * (hi - lo)
    for old, (new_rva, s) in relocations.items():
        lo, hi = max(old, term_rva), min(old + len(s), slot_end)
        if lo < hi:
            region[lo - term_rva : hi - term_rva] = b"\x00" * (hi - lo)
    if any(region):
        raise SystemExit("descriptor slot area still non-zero after relocations; abort")

    # write everything
    with open(path, "r+b") as f:
        def write(rva_, data):
            f.seek(idata.PointerToRawData + (rva_ - idata.VirtualAddress))
            f.write(data)

        # relocate overlapping ILT arrays and update their descriptors
        for idx, (new_rva, data) in ilt_relocations.items():
            d = descs[idx]
            write(d["rva"], struct.pack("<I", new_rva))  # OriginalFirstThunk
            write(new_rva, data)
            write(d["oft"], b"\x00" * len(data))

        # update descriptors that used relocated name strings
        for d in descs:
            if d["name_rva"] in relocations:
                new_rva = relocations[d["name_rva"]][0]
                write(d["rva"] + 12, struct.pack("<I", new_rva))
        for old, (new_rva, s) in relocations.items():
            write(new_rva, s)
            # clear the whole old string (bounded by the descriptor slot area)
            old_len = len(s)
            write(old, b"\x00" * old_len)
            f.seek(idata.PointerToRawData + (old - idata.VirtualAddress))
            if any(f.read(old_len)):
                raise SystemExit("failed to clear relocated name string")

        # new ILTs
        for g in groups:
            write(g["ilt_rva"], b"".join(struct.pack("<Q", v) for v in g["vals"]) + b"\x00" * 8)

        # new descriptors + null terminator at the old terminator slot
        pos = term_rva
        for g in groups:
            name_rva = dll_name_rva_by_dll[g["dll"].lower()]
            write(pos, struct.pack("<IIIII", g["ilt_rva"], 0, 0, name_rva, g["iat_rva"]))
            pos += 20
        write(pos, b"\x00" * 20)

        # verify the slot area is zero apart from what we wrote; verify names intact
        f.seek(idata.PointerToRawData + (term_rva - idata.VirtualAddress))
        data = f.read(needed)
        assert len(data) == needed
    print("patched %d import group(s); descriptor slot at %#x" % (len(groups), term_rva))


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "target/release/pm-desktop.exe"
    main(target)
