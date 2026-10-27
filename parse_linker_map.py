"""Ringkas linker.map (GNU ld) menjadi angka Flash/RAM yang bisa dikutip naskah.

    python parse_linker_map.py results/mcu/linker.map [--arena-log results/mcu/arena_log.txt]

linker.map didapat dari build firmware dengan flag:  -Wl,-Map=linker.map
Output: results/mcu/linker_summary.json (+ dicetak).

Catatan penting: jika tensor_arena dideklarasikan statis (seperti di eval_main.cc), arena
SUDAH termasuk di .bss. Menjumlahkan "peak arena + .data + .bss" berarti menghitung arena
dua kali. Skrip ini mendeteksi simbol arena dan melaporkan kedua angka secara terpisah.
"""
import argparse
import json
import os
import re

SEC_RE = re.compile(r"^(\.[\w.]+)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)")
SEC_NAME_ONLY = re.compile(r"^(\.[\w.]+)\s*$")
ADDR_SIZE = re.compile(r"^\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)")
IN_SEC_RE = re.compile(r"^ (\.[\w.$]+)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s*(\S*)")
IN_SEC_NAME_ONLY = re.compile(r"^ (\.[\w.$]+)\s*$")
SYM_RE = re.compile(r"^\s+0x[0-9a-fA-F]+\s+(\w+)\s*=\s*(0x[0-9a-fA-F]+|\d+)")
MEM_RE = re.compile(r"^(\w+)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)")
LOAD_RE = re.compile(r"load address 0x([0-9a-fA-F]+)")


def parse(path):
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()

    regions, sections, symbols, arena = {}, {}, {}, []
    in_mem = False
    pending_sec = pending_in = None
    current = None
    for i, line in enumerate(lines):
        if line.startswith("Memory Configuration"):
            in_mem = True
            continue
        if in_mem:
            if line.startswith("Linker script and memory map"):
                in_mem = False
            m = MEM_RE.match(line)
            if m and m.group(1) != "Name" and m.group(1) != "*default*":
                regions[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16))
            continue

        if pending_sec:
            m = ADDR_SIZE.match(line)
            if m:
                sections[pending_sec] = _sec(int(m.group(1), 16), int(m.group(2), 16), line)
                current = pending_sec
            pending_sec = None
            continue
        if pending_in:
            m = ADDR_SIZE.match(line)
            if m and "tensor_arena" in pending_in:
                arena.append({"input_section": pending_in, "in": current,
                              "addr": int(m.group(1), 16), "size": int(m.group(2), 16)})
            pending_in = None
            continue

        m = SEC_RE.match(line)
        if m:
            current = m.group(1)
            sections[current] = _sec(int(m.group(2), 16), int(m.group(3), 16), line)
            continue
        m = SEC_NAME_ONLY.match(line)
        if m:
            pending_sec = m.group(1)
            continue
        m = IN_SEC_RE.match(line)
        if m and "tensor_arena" in m.group(1):
            arena.append({"input_section": m.group(1), "in": current,
                          "addr": int(m.group(2), 16), "size": int(m.group(3), 16)})
            continue
        m = IN_SEC_NAME_ONLY.match(line)
        if m:
            pending_in = m.group(1)
            continue
        m = SYM_RE.match(line)
        if m:
            symbols[m.group(1)] = int(m.group(2), 0)
    return regions, sections, symbols, arena


def _sec(addr, size, line):
    m = LOAD_RE.search(line)
    return {"addr": addr, "size": size, "load": int(m.group(1), 16) if m else None}


def region_of(addr, regions):
    for name, (org, ln) in regions.items():
        if org <= addr < org + ln:
            return name
    return None


def summarize(regions, sections, symbols, arena, arena_used=None):
    flash_names = [n for n in regions if re.search(r"flash|rom", n, re.I)]
    ram_names = [n for n in regions if re.search(r"ram|sram|dtcm", n, re.I)]
    flash = ram = 0
    detail = {}
    for name, s in sections.items():
        if s["size"] == 0 or name.startswith(".debug") or name in (".comment", ".ARM.attributes"):
            continue
        reg = region_of(s["addr"], regions)
        detail[name] = {"size": s["size"], "region": reg}
        if reg in flash_names:
            flash += s["size"]
        elif reg in ram_names:
            ram += s["size"]
            if s["load"] is not None and region_of(s["load"], regions) in flash_names:
                flash += s["size"]  # nilai awal .data disimpan di Flash

    stack = symbols.get("_Min_Stack_Size") or symbols.get("__stack_size__") or symbols.get("STACK_SIZE")
    heap = symbols.get("_Min_Heap_Size") or symbols.get("__heap_size__") or symbols.get("HEAP_SIZE")
    data = detail.get(".data", {}).get("size", 0)
    bss = detail.get(".bss", {}).get("size", 0)
    arena_size = sum(a["size"] for a in arena)
    arena_in_bss = any(a["in"] == ".bss" for a in arena)

    out = {
        "regions": {k: {"origin": hex(v[0]), "length": v[1]} for k, v in regions.items()},
        "sections": detail,
        "flash_used_bytes": flash,
        "ram_sections_bytes": ram,
        "data_bytes": data, "bss_bytes": bss,
        "stack_reserved_bytes": stack, "heap_reserved_bytes": heap,
        "tensor_arena": arena, "tensor_arena_reserved_bytes": arena_size,
        "tensor_arena_in_bss": arena_in_bss,
    }
    # RAM statis tanpa arena: .data + .bss dikurangi arena bila arena ada di .bss
    static_wo_arena = data + bss - (arena_size if arena_in_bss else 0)
    out["static_ram_excl_arena_bytes"] = static_wo_arena
    reserved = static_wo_arena + arena_size + (stack or 0)
    out["ram_reserved_arena_static_stack_bytes"] = reserved
    out["ram_reserved_plus_heap_bytes"] = reserved + (heap or 0)
    if arena_used is not None:
        out["arena_used_bytes"] = arena_used
        peak = static_wo_arena + arena_used + (stack or 0)
        out["ram_peak_arena_used_static_stack_bytes"] = peak
        out["ram_peak_plus_heap_bytes"] = peak + (heap or 0)
    return out


def arena_used_from_log(path):
    with open(path) as f:
        for line in f:
            if line.startswith("ARENA,arena_used_bytes,"):
                return int(line.split(",")[2])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map")
    ap.add_argument("--arena-log")
    ap.add_argument("--out")
    args = ap.parse_args()
    used = arena_used_from_log(args.arena_log) if args.arena_log else None
    s = summarize(*parse(args.map), arena_used=used)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.map)), "linker_summary.json")
    with open(out, "w") as f:
        json.dump(s, f, indent=2)
    kib = lambda b: f"{b} B ({b / 1024:.2f} KiB)" if b is not None else "tidak ditemukan"
    print(f"Flash terpakai             : {kib(s['flash_used_bytes'])}")
    print(f".data / .bss               : {kib(s['data_bytes'])} / {kib(s['bss_bytes'])}")
    print(f"tensor_arena (reservasi)   : {kib(s['tensor_arena_reserved_bytes'])}"
          f"{'  [di dalam .bss]' if s['tensor_arena_in_bss'] else ''}")
    print(f"Statis tanpa arena         : {kib(s['static_ram_excl_arena_bytes'])}")
    print(f"Stack / heap (reservasi)   : {kib(s['stack_reserved_bytes'])} / {kib(s['heap_reserved_bytes'])}")
    print(f"RAM reservasi (arena+statis+stack): {kib(s['ram_reserved_arena_static_stack_bytes'])}")
    if used is not None:
        print(f"Arena terpakai (MCU)       : {kib(used)}")
        print(f"RAM puncak (arena terpakai+statis+stack): {kib(s['ram_peak_arena_used_static_stack_bytes'])}")
        print(f"  + heap                   : {kib(s['ram_peak_plus_heap_bytes'])}")
    print(f"Ditulis: {out}")


if __name__ == "__main__":
    main()
