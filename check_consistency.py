"""Periksa semua file bukti terhadap config.json dan satu sama lain.

    python check_consistency.py

Output: results/consistency_report.md berisi PASS/FAIL/MISSING per cek dan tabel
"angka untuk naskah" yang dihitung langsung dari file bukti. Kutip angka dari tabel ini,
bukan dari ingatan atau versi naskah sebelumnya.
"""
import json
import os
import statistics

import numpy as np

from common import head_metrics, load_config, read_csv_rows, results_dir

AGREEMENT_MIN = 0.99  # kecocokan argmax int8 desktop vs MCU


class Report:
    def __init__(self):
        self.lines, self.numbers, self.failed = [], [], 0

    def check(self, name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        self.failed += not ok
        self.lines.append(f"| {tag} | {name} | {detail} |")

    def missing(self, name, path):
        self.failed += 1
        self.lines.append(f"| MISSING | {name} | `{path}` |")

    def number(self, what, value, source):
        self.numbers.append(f"| {what} | {value} | `{source}` |")


def load_preds(path, cfg, rep, label):
    if not os.path.exists(path):
        rep.missing(label, path)
        return None
    meta, hdr, rows = read_csv_rows(path)
    nm = sum(h.startswith("p_mech_") for h in hdr)
    ns = sum(h.startswith("p_sev_") for h in hdr)
    rep.check(f"{label}: jumlah kelas", (nm, ns) == (cfg["n_mechanism"], cfg["n_severity"]),
              f"mechanism={nm}, severity={ns} (naskah {cfg['n_mechanism']}+{cfg['n_severity']})")
    col = lambda c: np.array([int(r[hdr.index(c)]) for r in rows])
    d = {"ids": [r[0] for r in rows], "y_mech": col("y_mech"), "y_sev": col("y_sev"),
         "pred_mech": col("pred_mech"), "pred_sev": col("pred_sev"), "meta": meta}
    rep.check(f"{label}: rentang label", d["y_mech"].max() < cfg["n_mechanism"] and d["y_sev"].max() < cfg["n_severity"],
              f"max y_mech={d['y_mech'].max()}, max y_sev={d['y_sev'].max()}")
    return d


def parse_arena(path):
    kv = {}
    with open(path) as f:
        for line in f:
            p = line.strip().split(",")
            if p[0] == "ARENA" and len(p) >= 3:
                kv[p[1]] = p[2]
    return kv


def main():
    cfg = load_config()
    rep = Report()
    seed_dir = results_dir(cfg, f"seed_{cfg['main_seed']}")
    mcu_dir = results_dir(cfg, "mcu")
    base = results_dir(cfg)
    L, C, NM, NS = cfg["input_length"], cfg["input_channels"], cfg["n_mechanism"], cfg["n_severity"]

    # ---- prediksi desktop
    fp = load_preds(os.path.join(seed_dir, "test_predictions_fp32.csv"), cfg, rep, "fp32")
    q8 = load_preds(os.path.join(seed_dir, "test_predictions_int8_desktop.csv"), cfg, rep, "int8 desktop")
    if fp:
        shape = fp["meta"].get("input_shape", "?")
        rep.check("fp32: bentuk input model", shape.replace(" ", "") == f"[{L},{C}]", f"{shape} (naskah {C}x{L})")
    for name, d, src in (("FP32", fp, "test_predictions_fp32.csv"), ("INT8 desktop", q8, "test_predictions_int8_desktop.csv")):
        if d:
            m = head_metrics(cfg, d["y_mech"], d["pred_mech"], d["y_sev"], d["pred_sev"])
            rep.number(f"{name} macro-F1 mechanism / severity", f"{m['mech_macro_f1']:.4f} / {m['sev_macro_f1']:.4f}", src)
            rep.number(f"{name} akurasi mechanism / severity", f"{m['mech_accuracy']:.4f} / {m['sev_accuracy']:.4f}", src)
    if fp and q8:
        rep.check("fp32 vs int8: sample_id sama", fp["ids"] == q8["ids"], f"n={len(fp['ids'])}")

    # ---- MCU
    arena_p = os.path.join(mcu_dir, "arena_log.txt")
    if os.path.exists(arena_p):
        a = parse_arena(arena_p)
        rep.check("arena_log: input", a.get("input_dims") == f"1x{L}x{C}", f"{a.get('input_dims')} (naskah 1x{L}x{C})")
        rep.check("arena_log: output mechanism", a.get("output_mech_dims") == f"1x{NM}", a.get("output_mech_dims", ""))
        rep.check("arena_log: output severity", a.get("output_sev_dims") == f"1x{NS}", a.get("output_sev_dims", ""))
        rep.check("arena_log: cpu_hz terbaca", int(a.get("cpu_hz", 0)) > 0, a.get("cpu_hz", ""))
        rep.number("Arena terpakai (MCU)", f"{a.get('arena_used_bytes')} B", "arena_log.txt")
        rep.number("Ukuran model (flatbuffer)", f"{a.get('model_bytes')} B", "arena_log.txt")
    else:
        rep.missing("arena_log.txt", arena_p)

    fw_p = os.path.join(mcu_dir, "firmware_replay.csv")
    if os.path.exists(fw_p):
        meta, hdr, rows = read_csv_rows(fw_p)
        nm = sum(h.startswith("q_mech_") for h in hdr)
        ns = sum(h.startswith("q_sev_") for h in hdr)
        rep.check("firmware_replay: jumlah kelas", (nm, ns) == (NM, NS), f"{nm}+{ns}")
        col = lambda c: np.array([int(r[hdr.index(c)]) for r in rows])
        fpm, fps = col("pred_mech"), col("pred_sev")
        ym, ys = col("y_mech"), col("y_sev")
        if q8:
            same = [r[0] for r in rows] == q8["ids"]
            rep.check("firmware vs int8 desktop: sample_id sama", same, f"n={len(rows)}")
            if same:
                agree = float(np.mean((fpm == q8["pred_mech"]) & (fps == q8["pred_sev"])))
                rep.check(f"firmware vs int8 desktop: argmax cocok >= {AGREEMENT_MIN:.0%}", agree >= AGREEMENT_MIN, f"{agree:.4f}")
                rep.number("Kecocokan prediksi MCU vs INT8 desktop", f"{agree:.4f}", "firmware_replay.csv")
        m = head_metrics(cfg, ym, fpm, ys, fps)
        rep.number("MCU macro-F1 mechanism / severity", f"{m['mech_macro_f1']:.4f} / {m['sev_macro_f1']:.4f}", "firmware_replay.csv")
    else:
        rep.missing("firmware_replay.csv", fw_p)

    lat_p = os.path.join(mcu_dir, "latency_per_stage.csv")
    if os.path.exists(lat_p):
        _, hdr, rows = read_csv_rows(lat_p)
        plats = {r[hdr.index("platform")] for r in rows}
        rep.check("latency_per_stage: platform = mcu", plats == {"mcu"}, f"{sorted(plats)}")
        per_run = {}
        for r in rows:
            st, us = r[hdr.index("stage")], float(r[hdr.index("us")])
            per_run.setdefault(r[hdr.index("run")], {})[st] = us
        stages = sorted({s for v in per_run.values() for s in v})
        for st in stages:
            v = [run[st] for run in per_run.values() if st in run]
            rep.number(f"Latensi {st} median / p95 (ms)",
                       f"{statistics.median(v) / 1e3:.3f} / {np.percentile(v, 95) / 1e3:.3f}", "latency_per_stage.csv")
        tot = [sum(run.values()) for run in per_run.values()]
        rep.number("Latensi total komputasi median / p95 (ms)",
                   f"{statistics.median(tot) / 1e3:.3f} / {np.percentile(tot, 95) / 1e3:.3f} (n={len(tot)})",
                   "latency_per_stage.csv")
    else:
        rep.missing("latency_per_stage.csv (MCU)", lat_p)

    lk_p = os.path.join(mcu_dir, "linker_summary.json")
    if os.path.exists(lk_p):
        with open(lk_p) as f:
            lk = json.load(f)
        rep.number("Flash terpakai", f"{lk['flash_used_bytes']} B", "linker.map")
        key = "ram_peak_arena_used_static_stack_bytes" if "ram_peak_arena_used_static_stack_bytes" in lk \
            else "ram_reserved_arena_static_stack_bytes"
        rep.number("RAM (arena + statis + stack)", f"{lk[key]} B ({key})", "linker.map + arena_log.txt")
        rep.number("RAM reservasi (arena dikonfigurasi + statis + stack)",
                   f"{lk['ram_reserved_arena_static_stack_bytes']} B", "linker.map")
        if cfg["mcu"]["flash_bytes"]:
            rep.check("Flash muat di MCU", lk["flash_used_bytes"] <= cfg["mcu"]["flash_bytes"])
        if cfg["mcu"]["ram_bytes"]:
            rep.check("RAM muat di MCU", lk["ram_reserved_plus_heap_bytes"] <= cfg["mcu"]["ram_bytes"])
    else:
        rep.missing("linker_summary.json (jalankan parse_linker_map.py)", lk_p)

    # ---- seed dan baseline
    ss_p = os.path.join(base, "seeds_summary.csv")
    if os.path.exists(ss_p):
        _, hdr, rows = read_csv_rows(ss_p)
        ns_ = {int(r[2]) for r in rows}
        rep.check(f"seeds_summary: n = {len(cfg['seeds'])} seed", ns_ == {len(cfg["seeds"])}, f"n={sorted(ns_)}")
        for r in rows:
            if r[1] in ("mech_macro_f1", "sev_macro_f1"):
                rep.number(f"{r[0]} {r[1]} (mean ± std, {r[2]} seed)", f"{r[3]} ± {r[4]}", "seeds_summary.csv")
    else:
        rep.missing("seeds_summary.csv", ss_p)
    bs_p = os.path.join(base, "baseline_summary.csv")
    if os.path.exists(bs_p):
        _, hdr, rows = read_csv_rows(bs_p)
        for r in rows:
            if r[1] in ("mech_macro_f1", "sev_macro_f1"):
                rep.number(f"Baseline {r[0]} {r[1]}", f"{r[3]} ± {r[4]}", "baseline_summary.csv")
    else:
        rep.missing("baseline_summary.csv", bs_p)

    out = os.path.join(base, "consistency_report.md")
    with open(out, "w") as f:
        status = cfg.get("data_status", "unknown")
        f.write("# Laporan konsistensi\n\n")
        if status != "real":
            f.write(f"> **data_status: {status}.** Angka di bawah BUKAN hasil eksperimen dan tidak boleh "
                    "dikutip sebagai hasil penelitian.\n\n")
        f.write(f"Spesifikasi naskah: input {C}x{L}, {NM} mekanisme + {NS} severity.\n\n")
        f.write(f"**{'SEMUA CEK LULUS' if rep.failed == 0 else f'{rep.failed} cek gagal/hilang'}**\n\n")
        f.write("| Status | Cek | Detail |\n|---|---|---|\n" + "\n".join(rep.lines) + "\n\n")
        f.write("## Angka untuk naskah\n\n| Besaran | Nilai | Sumber |\n|---|---|---|\n" + "\n".join(rep.numbers) + "\n")
    print(open(out).read())


if __name__ == "__main__":
    main()
