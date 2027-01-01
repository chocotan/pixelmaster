"""Repair the two observed raw-dylib groups in an unsigned GNU pm-desktop build.

Only the linker output's import descriptors and unused .idata space may
change. Validate the proposed image in memory and publish a separate copy.
The normal MSVC release build does not use this workaround.
"""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pefile

DESCRIPTOR = struct.Struct("<IIIII")
THUNK = struct.Struct("<Q")
KNOWN_IMPORTS = {
    "oleaut32.dll": {"GetErrorInfo", "SetErrorInfo", "SafeArrayPutElement"},
    "kernel32.dll": {
        "FlushViewOfFile",
        "HeapCompact",
        "HeapCreate",
        "HeapDestroy",
        "HeapSize",
        "HeapValidate",
        "GetNativeSystemInfo",
        "GetSystemTime",
        "GetSystemTimeAsFileTime",
        "GetTickCount",
    },
}


@dataclass(frozen=True)
class Import:
    dll: str
    first: int
    entries: tuple[int, ...]
    lookup: int
    name: int
    descriptor: int


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class Imports:
    """A checked view of one unbound AMD64 GNU import section."""

    def __init__(self, image: bytes):
        self.image = image
        with pefile.PE(data=image, fast_load=True) as pe:
            header = pe.OPTIONAL_HEADER
            require(
                pe.FILE_HEADER.Machine == 0x8664 and header.Magic == 0x20B and not pe.is_dll(),
                "expected an x86-64 Windows executable",
            )
            directories = header.DATA_DIRECTORY
            for name in ("SECURITY", "BOUND_IMPORT"):
                entry = directories[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_" + name]]
                require(
                    not (entry.VirtualAddress or entry.Size), "signed or bound executables are unsupported"
                )
            sections = [s for s in pe.sections if s.Name.rstrip(b"\0") == b".idata"]
            require(len(sections) == 1, "expected one GNU .idata section")
            section = sections[0]
            self.base = section.VirtualAddress
            self.offset = section.PointerToRawData
            self.size = section.Misc_VirtualSize
            self.end = self.base + section.SizeOfRawData
            require(
                0 < self.size <= section.SizeOfRawData and not section.IMAGE_SCN_MEM_EXECUTE,
                "unexpected .idata layout",
            )
            require(
                self.offset >= header.SizeOfHeaders and self.offset + section.SizeOfRawData <= len(image),
                "truncated .idata",
            )
            for other in pe.sections:
                if other is not section:
                    require(
                        other.VirtualAddress >= self.end
                        or other.VirtualAddress + max(other.Misc_VirtualSize, other.SizeOfRawData)
                        <= self.base,
                        "overlapping section addresses",
                    )
                    require(
                        other.PointerToRawData >= self.offset + section.SizeOfRawData
                        or other.PointerToRawData + other.SizeOfRawData <= self.offset,
                        "overlapping file sections",
                    )
            require(self.end <= header.SizeOfImage, "insufficient virtual address space")
            self.size_field = section.get_field_absolute_offset("Misc_VirtualSize")
            entry = directories[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]]
            self.directory = entry.VirtualAddress
            self.directory_size_field = entry.get_field_absolute_offset("Size")
            self.directory_size = entry.Size
            iat = directories[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IAT"]]
            self.iat = (iat.VirtualAddress, iat.Size)
            self.checksum = header.CheckSum
            self.checksum_field = header.get_field_absolute_offset("CheckSum")

        self.imports = []
        self.protected = []
        pointer = self.directory
        while True:
            lookup, stamp, chain, name, first = DESCRIPTOR.unpack(self.read(pointer, DESCRIPTOR.size))
            if not any((lookup, stamp, chain, name, first)):
                break
            require(not stamp and not chain and name and first, "unsupported import descriptor")
            dll = self.string(name).lower()
            entries = self.thunks(lookup or first)
            require(entries and self.thunks(first) == entries, "unrecognized linked lookup/address tables")
            self.protected.append((first, first + (len(entries) + 1) * THUNK.size))
            for value in entries:
                if not value & (1 << 63):
                    self.protected.append((value, value + 3 + len(self.string(value + 2))))
            self.imports.append(Import(dll, first, entries, lookup, name, pointer))
            pointer += DESCRIPTOR.size
        require(self.imports, "empty import directory")
        self.terminator = pointer

    def read(self, rva: int, count: int) -> bytes:
        require(
            self.base <= rva and rva + count <= self.base + self.size,
            f"import data lies outside .idata at {rva:#x}",
        )
        pos = self.offset + rva - self.base
        return self.image[pos : pos + count]

    def string(self, rva: int) -> str:
        size = min(1024, self.base + self.size - rva)
        require(size > 0, "invalid import name address")
        name, end, _ = self.read(rva, size).partition(b"\0")
        require(name and end and all(32 <= c < 127 for c in name), "invalid import name")
        return name.decode("ascii")

    def thunks(self, first: int) -> tuple[int, ...]:
        entries = []
        while True:
            (value,) = THUNK.unpack(self.read(first + len(entries) * THUNK.size, THUNK.size))
            if not value:
                return tuple(entries)
            entries.append(value)

    def missing(self) -> list[tuple[str, int, tuple[int, ...]]]:
        first = min(d.first for d in self.imports)
        end = max(d.first + (len(d.entries) + 1) * THUNK.size for d in self.imports)
        start, length = self.iat
        if start and length:
            require(start <= first and start + length >= end, "inconsistent IAT directory")
            first, end = start, start + length
        self.read(first, end - first)
        occupied = set()
        for d in self.imports:
            for table in (d.first, d.lookup or d.first):
                occupied.update(range(table, table + (len(d.entries) + 1) * THUNK.size, THUNK.size))
        missing = []
        while first < end:
            if first in occupied or self.read(first, THUNK.size) == bytes(THUNK.size):
                first += THUNK.size
                continue
            entries = self.thunks(first)
            after = first + (len(entries) + 1) * THUNK.size
            require(
                after <= end and occupied.isdisjoint(range(first, after, THUNK.size)),
                "incomplete orphan import block",
            )
            symbols = {self.string(v + 2) for v in entries}
            owners = [dll for dll, known in KNOWN_IMPORTS.items() if symbols <= known]
            require(len(owners) == 1, f"unrecognized GNU imports at {first:#x}: {sorted(symbols)}")
            missing.append((owners[0], first, entries))
            first = after
        return missing

    def repair(self, missing: list[tuple[str, int, tuple[int, ...]]]) -> bytes:
        data = bytearray(self.image)
        end = self.terminator + DESCRIPTOR.size * (len(missing) + 1)
        require(end <= self.end, "insufficient descriptor space")
        cursor = max(end, self.base + self.size)

        def write(rva: int, payload: bytes) -> None:
            require(self.base <= rva and rva + len(payload) <= self.end, "write exceeds .idata")
            pos = self.offset + rva - self.base
            data[pos : pos + len(payload)] = payload

        def reserve(payload: bytes, alignment: int = 1) -> int:
            nonlocal cursor
            start = (cursor + alignment - 1) & -alignment
            cursor = start + len(payload)
            require(cursor <= self.end, "insufficient .idata padding")
            write(start, payload)
            return start

        def overlaps(start: int, stop: int) -> bool:
            return start < end and stop > self.terminator

        original_end = self.offset + self.size
        raw_end = self.offset + self.end - self.base
        require(not any(data[original_end:raw_end]), "nonempty .idata padding")
        spans = self.protected.copy()
        for _, first, entries in missing:
            spans.append((first, first + (len(entries) + 1) * THUNK.size))
            spans.extend((v, v + 3 + len(self.string(v + 2))) for v in entries)
        require(not any(overlaps(a, b) for a, b in spans), "descriptor space overlaps live imports")

        # Plan all moves before resolving DLL names for the replacement descriptors.
        available = bytearray(
            data[self.offset + self.terminator - self.base : self.offset + end - self.base]
        )
        moves = {}
        names = {}
        for d in self.imports:
            for old, length, field, align in (
                (d.lookup, (len(d.entries) + 1) * THUNK.size, d.descriptor, THUNK.size),
                (d.name, len(d.dll) + 1, d.descriptor + 12, 1),
            ):
                if not old or not overlaps(old, old + length):
                    continue
                require(old >= self.terminator + DESCRIPTOR.size, "invalid descriptor overlap")
                if old not in moves:
                    moves[old] = reserve(self.read(old, length), align)
                write(field, struct.pack("<I", moves[old]))
                lo, hi = old - self.terminator, min(old + length, end) - self.terminator
                available[lo:hi] = bytes(hi - lo)
            names.setdefault(d.dll, moves.get(d.name, d.name))
        require(not any(available), "unknown data occupies the descriptor slots")
        pos = self.terminator
        for dll, first, entries in missing:
            if dll not in names:
                names[dll] = reserve(dll.encode("ascii") + b"\0")
            lookup = reserve(b"".join(THUNK.pack(v) for v in (*entries, 0)), THUNK.size)
            write(pos, DESCRIPTOR.pack(lookup, 0, 0, names[dll], first))
            pos += DESCRIPTOR.size
        write(pos, bytes(DESCRIPTOR.size))
        struct.pack_into("<I", data, self.size_field, cursor - self.base)
        struct.pack_into(
            "<I", data, self.directory_size_field, max(self.directory_size, end - self.directory)
        )
        if self.checksum:
            with pefile.PE(data=bytes(data), fast_load=True) as parsed:
                struct.pack_into("<I", data, self.checksum_field, parsed.generate_checksum())
        verified = Imports(bytes(data))
        expected = [(d.dll, d.first, d.entries) for d in self.imports] + missing
        require(
            [(d.dll, d.first, d.entries) for d in verified.imports] == expected,
            "import table verification failed",
        )
        require(not verified.missing(), "incomplete repair")
        return verified.image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("target/release/pm-desktop.exe"))
    parser.add_argument("--output", type=Path, help="new filename, never replaces an existing file")
    parser.add_argument("--check", action="store_true", help="read only, exit 1 if a repair is needed")
    args = parser.parse_args()
    try:
        source = Imports(args.path.read_bytes())
        missing = source.missing()
        if not missing:
            print("no orphan import groups found; nothing to patch")
            return
        if args.check:
            parser.exit(1, f"{len(missing)} unresolved GNU import group(s)\n")
        output = args.output or args.path.with_suffix(".fixed.exe")
        if output.exists():
            raise FileExistsError(f"refusing to replace {output}")
        payload = source.repair(missing)
        # A hard link to the completed temporary file publishes atomically
        # without replacing another process's output or touching Cargo's links.
        with tempfile.TemporaryDirectory(dir=output.parent) as staging:
            tmp = Path(staging) / output.name
            tmp.write_bytes(payload)
            os.link(tmp, output)
        print(f"verified {len(missing)} repaired import group(s) in {output}")
    except (OSError, ValueError, IndexError, struct.error, pefile.PEFormatError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
