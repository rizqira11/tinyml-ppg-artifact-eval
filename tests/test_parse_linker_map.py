"""Unit tests for parse_linker_map.py across arena placements and deliberate failure cases."""
import os
import pytest
import parse_linker_map as plm

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


def test_bss_subsection_placement():
    """Standard -fdata-sections build where tensor_arena lives in .bss.tensor_arena."""
    s = plm.summarize(*plm.parse(os.path.join(FIX, "linker_bss_subsection.map")), arena_used=256, arena_configured=512)
    # .data=256, .bss=704 (incl 512 arena), static_wo_arena=448, stack=256 -> reserved=1216, with_used=960
    assert s["tensor_arena_reserved_bytes"] == 512
    assert s["tensor_arena_in_bss"] is True
    assert s["static_ram_excl_arena_bytes"] == 448
    assert s["ram_reserved_arena_static_stack_bytes"] == 1216
    assert s["ram_arena_used_plus_static_and_reserved_stack_bytes"] == 960
    assert s["ram_arena_used_plus_static_and_reserved_stack_bytes"] <= s["ram_reserved_arena_static_stack_bytes"]


def test_plain_bss_placement_no_double_count():
    """Reviewer 2 regression test: moving tensor_arena from .bss.tensor_arena to plain .bss
    must produce identical RAM accounting (960 B with arena_used=256, 1216 B reserved),
    never inflating to 1472 B."""
    s = plm.summarize(*plm.parse(os.path.join(FIX, "linker_plain_bss.map")), arena_used=256, arena_configured=512)
    assert s["tensor_arena_reserved_bytes"] == 512
    assert s["tensor_arena_in_bss"] is True
    assert s["static_ram_excl_arena_bytes"] == 448
    assert s["ram_reserved_arena_static_stack_bytes"] == 1216
    assert s["ram_arena_used_plus_static_and_reserved_stack_bytes"] == 960


def test_custom_ram_section_placement_no_double_count():
    """Arena placed in a dedicated .tensor_arena RAM section outside .bss."""
    s = plm.summarize(*plm.parse(os.path.join(FIX, "linker_custom_section.map")), arena_used=256, arena_configured=512)
    assert s["tensor_arena_reserved_bytes"] == 512
    assert s["tensor_arena_in_bss"] is False
    assert s["static_ram_excl_arena_bytes"] == 448
    assert s["ram_reserved_arena_static_stack_bytes"] == 1216
    assert s["ram_arena_used_plus_static_and_reserved_stack_bytes"] == 960


def test_deliberate_failure_missing_arena_symbol_refuses_double_count():
    """If arena_log supplies arena_used_bytes but tensor_arena is missing from linker.map,
    summarize() must raise ValueError rather than silently double-counting."""
    with pytest.raises(ValueError, match="double-counting"):
        plm.summarize(*plm.parse(os.path.join(FIX, "linker_missing_arena.map")), arena_used=256)


def test_deliberate_failure_arena_used_exceeds_reserved():
    """arena_used_bytes > reserved arena size must raise ValueError."""
    with pytest.raises(ValueError, match="exceeds reserved"):
        plm.summarize(*plm.parse(os.path.join(FIX, "linker_bss_subsection.map")), arena_used=600)


def test_user_heap_stack_section_not_double_counted(tmp_path):
    """NOLOAD ._user_heap_stack sections (standard in STM32/ARM scripts) must not be
    double-counted with _Min_Stack_Size / _Min_Heap_Size or added to Flash."""
    mp = tmp_path / "mps2_like.map"
    mp.write_text(
        "Memory Configuration\n"
        "Name Origin Length Attributes\n"
        "FLASH 0x00000000 0x00400000 xr\n"
        "RAM   0x20000000 0x00400000 xrw\n"
        "Linker script and memory map\n"
        "  0x00000100 _Min_Stack_Size = 0x100\n"
        "  0x00000080 _Min_Heap_Size = 0x80\n"
        ".text 0x00000000 0x400\n"
        ".data 0x20000000 0x100 load address 0x00000400\n"
        ".bss  0x20000100 0x2c0 load address 0x00000500\n"
        " .bss.tensor_arena 0x200001c0 0x200 obj/eval_main.o\n"
        "._user_heap_stack 0x200003c0 0x180 load address 0x000007c0\n"
    )
    s = plm.summarize(*plm.parse(str(mp)), arena_used=256, arena_configured=512)
    assert s["flash_used_bytes"] == 0x400 + 0x100  # .text + .data only (no .bss/stack)
    assert s["static_ram_excl_arena_bytes"] == 448
    assert s["ram_reserved_arena_static_stack_bytes"] == 1216
    assert s["ram_arena_used_plus_static_and_reserved_stack_bytes"] == 960

