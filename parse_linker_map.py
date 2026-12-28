"""Summarize a GNU ld linker.map file into Flash and RAM figures without arena double-counting.

    python parse_linker_map.py results/mcu/linker.map [--arena-log results/mcu/arena_log.txt]

Obtain linker.map from a firmware build using:  -Wl,-Map=linker.map
Output: results/mcu/linker_summary.json (and printed to stdout).

Important accounting notes:
- A statically allocated `tensor_arena` usually resides inside `.bss` (either as its own
  subsection `.bss.tensor_arena` under `-fdata-sections`, or as a symbol inside a plain
  `.bss` input section without `-fdata-sections`), or in a dedicated RAM section such as
  `.tensor_arena` / `.noinit` / `.dram0.bss`.
- Adding `arena_used_bytes()` directly to `.data + .bss` double-counts the arena whenever
  `tensor_arena` is already contained inside a counted static RAM section.
- This parser detects `tensor_arena` both by input-section name AND by symbol-table entry
  inside any RAM section, subtracts the reserved arena bytes from the enclosing static RAM
  total, and refuses to silently double-count when `--arena-log` is supplied but no
  `tensor_arena` placement is found in the map.
- `_Min_Stack_Size` / `_Min_Heap_Size` (when present in the linker script) are STATIC
  LINKER RESERVATIONS, NOT measured runtime high-water marks.
"""
import argparse
import json
import os
import re

SEC_RE = re.compile(r"^(\.[\w.]+)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)")
SEC_NAME_ONLY = re.compile(r"^(\.[\w.]+)\s*$")
ADDR_SIZE = re.compile(r"^\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)(?:\s+(\S+))?")
IN_SEC_RE = re.compile(r"^ (\.[\w.$]+|\*fill\*|COMMON)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s*(\S*)")
IN_SEC_NAME_ONLY = re.compile(r"^ (\.[\w.$]+|COMMON)\s*$")
SYM_ASSIGN_RE = re.compile(r"^\s+0x[0-9a-fA-F]+\s+(\w+)\s*=\s*(0x[0-9a-fA-F]+|\d+)")
# Symbol entry inside an input section: "                0x20000000                tensor_arena"
# Also matches C++ mangled internal linkage names such as _ZL12tensor_arena or (anonymous namespace)::tensor_arena
IN_SYM_RE = re.compile(r"^\s+0x([0-9a-fA-F]+)\s+([^\s=].*?)\s*$")
MEM_RE = re.compile(r"^([\w-]+)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)")
LOAD_RE = re.compile(r"load address 0x([0-9a-fA-F]+)")


def _is_arena_name(name):
    return "tensor_arena" in name


def parse(path):
    """Parse GNU ld map file into (regions, sections, symbols, arena_entries)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    regions, sections, symbols = {}, {}, {}
    input_sections = []  # list of dicts: {input_section, in, addr, size, obj, syms: [(addr, name)]}

    in_mem = False
    pending_sec = None
    pending_in = None
    current_sec = None
    current_in = None

    for line in lines:
        if line.startswith("Memory Configuration"):
            in_mem = True
            continue
        if in_mem:
            if line.startswith("Linker script and memory map"):
                in_mem = False
            m = MEM_RE.match(line)
            if m and m.group(1) not in ("Name", "*default*"):
                regions[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16))
            continue

        if pending_sec:
            m = ADDR_SIZE.match(line)
            if m:
                sections[pending_sec] = _sec(int(m.group(1), 16), int(m.group(2), 16), line)
                current_sec = pending_sec
                current_in = None
            pending_sec = None
            continue

        if pending_in:
            m = ADDR_SIZE.match(line)
            if m:
                rec = {
                    "input_section": pending_in,
                    "in": current_sec,
                    "addr": int(m.group(1), 16),
                    "size": int(m.group(2), 16),
                    "obj": m.group(3) or "",
                    "syms": [],
                }
                input_sections.append(rec)
                current_in = rec
            pending_in = None
            continue

        m = SEC_RE.match(line)
        if m:
            current_sec = m.group(1)
            sections[current_sec] = _sec(int(m.group(2), 16), int(m.group(3), 16), line)
            current_in = None
            continue

        m = SEC_NAME_ONLY.match(line)
        if m:
            pending_sec = m.group(1)
            continue

        m = IN_SEC_RE.match(line)
        if m:
            rec = {
                "input_section": m.group(1),
                "in": current_sec,
                "addr": int(m.group(2), 16),
                "size": int(m.group(3), 16),
                "obj": m.group(4) or "",
                "syms": [],
            }
            input_sections.append(rec)
            current_in = rec
            continue

        m = IN_SEC_NAME_ONLY.match(line)
        if m:
            pending_in = m.group(1)
            continue

        m = SYM_ASSIGN_RE.match(line)
        if m:
            symbols[m.group(1)] = int(m.group(2), 0)
            continue

        # Record symbol definitions inside the active input section
        if current_in is not None and "=" not in line and not line.startswith(" *("):
            m = IN_SYM_RE.match(line)
            if m:
                sym_addr = int(m.group(1), 16)
                sym_name = m.group(2).strip()
                # Ignore linker directives such as "PROVIDE (...)" or "load address ..."
                if not sym_name.startswith(("PROVIDE", ".", "0x", "load address", "FILL")):
                    current_in["syms"].append((sym_addr, sym_name))

    arena = _extract_arena_entries(input_sections)
    return regions, sections, symbols, arena


def _extract_arena_entries(input_sections):
    """Locate tensor_arena either by dedicated input-section name or by symbol inside a shared section."""
    arena = []
    seen_addrs = set()

    for rec in input_sections:
        sec_end = rec["addr"] + rec["size"]
        # Case 1: Dedicated input section (e.g., .bss.tensor_arena, .tensor_arena, .bss._ZL12tensor_arena)
        if _is_arena_name(rec["input_section"]):
            arena.append({
                "input_section": rec["input_section"],
                "in": rec["in"],
                "addr": rec["addr"],
                "size": rec["size"],
                "detection": "input_section",
            })
            seen_addrs.add(rec["addr"])
            continue

        # Case 2: Symbol inside a plain shared section (e.g., plain `.bss` without -fdata-sections)
        if not rec["syms"]:
            continue
        sorted_syms = sorted(rec["syms"], key=lambda kv: kv[0])
        for idx, (saddr, sname) in enumerate(sorted_syms):
            if not _is_arena_name(sname):
                continue
            if saddr in seen_addrs:
                continue
            # Estimate size from distance to next distinct symbol address in this input section,
            # or to the end of the input section if tensor_arena is the last symbol.
            next_addr = sec_end
            for j in range(idx + 1, len(sorted_syms)):
                if sorted_syms[j][0] > saddr:
                    next_addr = sorted_syms[j][0]
                    break
            inferred_size = max(0, next_addr - saddr)
            arena.append({
                "input_section": rec["input_section"],
                "symbol": sname,
                "in": rec["in"],
                "addr": saddr,
                "size": inferred_size,
                "detection": "symbol_in_section",
            })
            seen_addrs.add(saddr)

    return arena


def _sec(addr, size, line):
    m = LOAD_RE.search(line)
    return {"addr": addr, "size": size, "load": int(m.group(1), 16) if m else None}


def region_of(addr, regions):
    for name, (org, ln) in regions.items():
        if org <= addr < org + ln:
            return name
    return None


def summarize(regions, sections, symbols, arena, arena_used=None, arena_configured=None):
    """Compute Flash and RAM breakdown without double-counting tensor_arena.

    Raises ValueError if arena_used is supplied while no tensor_arena entry can be located
    in the linker map (preventing silent double-counting when static arena resides in .bss)
    or if arena_used exceeds the reserved arena size.
    """
    flash_names = [n for n in regions if re.search(r"flash|rom|irom|drom", n, re.I)]
    ram_names = [n for n in regions if re.search(r"ram|sram|dtcm|ccm|dram|iram", n, re.I) and n not in flash_names]
    flash = 0
    ram = 0
    ram_static = 0
    detail = {}
    for name, s in sections.items():
        if s["size"] == 0 or name.startswith(".debug") or name in (".comment", ".ARM.attributes"):
            continue
        reg = region_of(s["addr"], regions)
        is_stack_heap_sec = bool(re.search(r"heap|stack", name, re.I))
        is_noload_ram = bool(re.search(r"^\.bss|noinit|heap|stack", name, re.I))
        detail[name] = {"size": s["size"], "region": reg}
        if reg in flash_names:
            flash += s["size"]
        elif reg in ram_names:
            ram += s["size"]
            if not is_stack_heap_sec:
                ram_static += s["size"]
            # Only initialized RAM sections (e.g. .data) have initializers stored in Flash;
            # NOLOAD sections (.bss, ._user_heap_stack) do not occupy Flash even if GNU ld prints an inherited LMA.
            if (not is_noload_ram) and s["load"] is not None and region_of(s["load"], regions) in flash_names:
                flash += s["size"]

    # Static linker reservations (NOT measured runtime peak usage)
    stack = symbols.get("_Min_Stack_Size") or symbols.get("__stack_size__") or symbols.get("STACK_SIZE")
    heap = symbols.get("_Min_Heap_Size") or symbols.get("__heap_size__") or symbols.get("HEAP_SIZE")
    data = detail.get(".data", {}).get("size", 0)
    bss = detail.get(".bss", {}).get("size", 0)

    # Guard against silent double-counting: if arena_used is provided, tensor_arena MUST be found in map
    if arena_used is not None and not arena:
        raise ValueError(
            "tensor_arena was not detected in linker.map while --arena-log supplied arena_used_bytes="
            f"{arena_used}. Refusing to add arena_used on top of .bss to prevent silent double-counting. "
            "Ensure tensor_arena is visible in linker.map (e.g. non-static or compiled with -fdata-sections)."
        )

    arena_size = sum(a["size"] for a in arena)
    if arena_configured is not None and arena and arena_size != arena_configured:
        # Check if symbol inference over-approximated due to missing trailing static symbols in same .o
        # If single symbol_in_section entry exceeds configured size and fits in enclosing section, refine carefully
        if len(arena) == 1 and arena[0].get("detection") == "symbol_in_section" and arena[0]["size"] >= arena_configured:
            arena[0]["inferred_span_bytes"] = arena[0]["size"]
            arena[0]["size"] = arena_configured
            arena_size = arena_configured
        else:
            raise ValueError(
                f"Linker-map tensor_arena size ({arena_size} B) disagrees with "
                f"arena_log arena_configured_bytes ({arena_configured} B)."
            )

    if arena_used is not None and arena_size > 0 and arena_used > arena_size:
        raise ValueError(
            f"arena_used_bytes ({arena_used} B) exceeds reserved tensor_arena ({arena_size} B)."
        )

    # Determine which arena bytes are already counted inside RAM output sections (.bss, .dram0.bss, .tensor_arena, etc.)
    arena_in_bss = any(a["in"] == ".bss" for a in arena)
    arena_in_counted_ram_bytes = sum(
        a["size"] for a in arena if a["in"] in detail and detail[a["in"]]["region"] in ram_names
    )

    # Static RAM excluding tensor_arena and linker stack/heap reservation sections (e.g. ._user_heap_stack).
    # Subtracting arena_in_counted_ram_bytes handles .bss.tensor_arena, plain .bss, and custom RAM sections alike.
    static_wo_arena = ram_static - arena_in_counted_ram_bytes
    if static_wo_arena < 0:
        raise ValueError(
            f"Computed negative static_ram_excl_arena_bytes ({static_wo_arena}): "
            f"ram_sections={ram}, arena_in_counted_ram={arena_in_counted_ram_bytes}."
        )

    reserved = static_wo_arena + arena_size + (stack or 0)
    out = {
        "regions": {k: {"origin": hex(v[0]), "length": v[1]} for k, v in regions.items()},
        "sections": detail,
        "flash_used_bytes": flash,
        "ram_sections_bytes": ram,
        "data_bytes": data,
        "bss_bytes": bss,
        # Linker-script static reservations (NOT measured runtime peak stack/heap usage)
        "stack_reserved_bytes": stack,
        "heap_reserved_bytes": heap,
        "stack_reservation_note": (
            "Linker-script static reservation (_Min_Stack_Size / __stack_size__ / STACK_SIZE), "
            "not a runtime high-water mark."
        ),
        "tensor_arena": arena,
        "tensor_arena_reserved_bytes": arena_size,
        "tensor_arena_in_bss": arena_in_bss,
        "tensor_arena_in_counted_ram_bytes": arena_in_counted_ram_bytes,
        "static_ram_excl_arena_bytes": static_wo_arena,
        "ram_reserved_arena_static_stack_bytes": reserved,
        "ram_reserved_plus_heap_bytes": reserved + (heap or 0),
    }

    if arena_used is not None:
        out["arena_used_bytes"] = arena_used
        # Static RAM (excl. arena) + TFLM runtime arena_used_bytes() + linker-reserved stack budget.
        # Note: stack is still a static reservation, not a runtime high-water measurement.
        est_with_used = static_wo_arena + arena_used + (stack or 0)
        if est_with_used > reserved:
            raise ValueError(
                f"Invariant violation: RAM estimate with arena_used ({est_with_used} B) exceeds "
                f"reserved RAM ({reserved} B). Possible double-counting of tensor_arena."
            )
        out["ram_arena_used_plus_static_and_reserved_stack_bytes"] = est_with_used
        out["ram_peak_arena_used_static_stack_bytes"] = est_with_used  # backward-compatible key
        out["ram_peak_plus_heap_bytes"] = est_with_used + (heap or 0)
    return out


def arena_info_from_log(path):
    """Extract (arena_used_bytes, arena_configured_bytes) from arena_log.txt."""
    used, configured = None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 3 and parts[0] == "ARENA":
                if parts[1] == "arena_used_bytes":
                    used = int(parts[2])
                elif parts[1] == "arena_configured_bytes":
                    configured = int(parts[2])
    return used, configured


def arena_used_from_log(path):
    used, _ = arena_info_from_log(path)
    return used


def main():
    ap = argparse.ArgumentParser(description="Parse GNU ld linker.map without double-counting tensor_arena.")
    ap.add_argument("map", help="Path to GNU ld linker.map")
    ap.add_argument("--arena-log", help="Optional path to arena_log.txt from host_replay.py --info")
    ap.add_argument("--out", help="Output JSON path (default: linker_summary.json beside map)")
    args = ap.parse_args()

    used, configured = arena_info_from_log(args.arena_log) if args.arena_log else (None, None)
    s = summarize(*parse(args.map), arena_used=used, arena_configured=configured)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.map)), "linker_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)

    kib = lambda b: f"{b} B ({b / 1024:.2f} KiB)" if b is not None else "not defined in map"
    print(f"Flash used                                   : {kib(s['flash_used_bytes'])}")
    print(f".data / .bss                                 : {kib(s['data_bytes'])} / {kib(s['bss_bytes'])}")
    print(
        f"tensor_arena (reserved)                      : {kib(s['tensor_arena_reserved_bytes'])}"
        f"{' [inside .bss]' if s['tensor_arena_in_bss'] else ''}"
    )
    print(f"Static RAM excl. arena                       : {kib(s['static_ram_excl_arena_bytes'])}")
    print(f"Stack / heap (linker-reserved, not measured) : {kib(s['stack_reserved_bytes'])} / {kib(s['heap_reserved_bytes'])}")
    print(f"RAM reserved (arena + static + res. stack)   : {kib(s['ram_reserved_arena_static_stack_bytes'])}")
    if used is not None:
        print(f"Arena used (runtime, TFLM arena_used_bytes)  : {kib(used)}")
        print(f"RAM (arena_used + static + reserved stack)   : {kib(s['ram_arena_used_plus_static_and_reserved_stack_bytes'])}")
        print(f"  + reserved heap                            : {kib(s['ram_peak_plus_heap_bytes'])}")
    print(f"Wrote: {out}")


if __name__ == "__main__":
    main()
