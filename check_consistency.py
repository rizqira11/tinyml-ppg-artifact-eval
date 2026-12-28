"""Audit all generated evidence files against config.json and against each other.

    python check_consistency.py [--config config_SIMULASI.json] [--allow-missing]

Outputs (in <results_dir>/):
  consistency_report.md  PASS/FAIL/MISSING/UNCHECKED checklist + "Numbers for the manuscript"
  table2_benchmark.md    Benchmark summary table recomputed directly from per-seed prediction CSVs

Exits with status code 1 whenever any check FAILS or any required file is MISSING
(unless --allow-missing is explicitly passed for desktop-only smoke testing).
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np

from common import (
    head_metrics,
    inspect_subject_splits,
    load_config,
    read_csv_rows,
    rel_path,
    resolve_path,
    results_dir,
)

# Minimum per-head argmax agreement required between desktop INT8 (TFLite Interpreter)
# and on-device INT8 (TensorFlow Lite Micro). A <=1% per-head tolerance accounts for
# fixed-point rounding differences between desktop XNNPACK and TFLM reference kernels on
# near-tie boundary samples while flagging any quantization-parameter or kernel bug.
# By the union bound across two heads, the corresponding joint threshold is 1 - 2*(1 - 0.99) = 0.98.
AGREEMENT_MIN = 0.99
JOINT_AGREEMENT_MIN = 0.98


class Report:
    def __init__(self):
        self.lines = []
        self.numbers = []
        self.failed = 0
        self.missing_count = 0

    def check(self, name, ok, detail=""):
        tag = "PASS" if ok else "FAIL"
        if not ok:
            self.failed += 1
        self.lines.append(f"| {tag} | {name} | {detail} |")

    def unchecked(self, name, detail=""):
        self.lines.append(f"| UNCHECKED | {name} | {detail} |")

    def missing(self, name, path):
        self.missing_count += 1
        self.lines.append(f"| MISSING | {name} | `{rel_path(path)}` |")

    def number(self, what, value, source):
        self.numbers.append(f"| {what} | {value} | `{source}` |")


def _check_bounds(arr, upper):
    if arr.size == 0:
        return False, "empty"
    lo, hi = int(arr.min()), int(arr.max())
    return (0 <= lo and hi < upper), f"[{lo}, {hi}]"


def load_preds(path, cfg, rep, label, prob_prefix="p_"):
    if not os.path.exists(path):
        rep.missing(label, path)
        return None
    meta, hdr, rows = read_csv_rows(path)
    nm = sum(h.startswith(f"{prob_prefix}mech_") for h in hdr)
    ns = sum(h.startswith(f"{prob_prefix}sev_") for h in hdr)
    rep.check(
        f"{label}: class count",
        (nm, ns) == (cfg["n_mechanism"], cfg["n_severity"]),
        f"mechanism={nm}, severity={ns} (config {cfg['n_mechanism']}+{cfg['n_severity']})",
    )
    col = lambda c: np.array([int(r[hdr.index(c)]) for r in rows], dtype=np.int64)
    d = {
        "ids": [r[hdr.index("sample_id")] for r in rows],
        "subjects": [r[hdr.index("subject_id")] for r in rows] if "subject_id" in hdr else None,
        "y_mech": col("y_mech"),
        "y_sev": col("y_sev"),
        "pred_mech": col("pred_mech"),
        "pred_sev": col("pred_sev"),
        "meta": meta,
        "hdr": hdr,
        "rows": rows,
    }
    # Optional quantized INT8 output scores (post-softmax q_*)
    if f"q_mech_0" in hdr and f"q_sev_0" in hdr:
        d["q_mech"] = np.array(
            [[int(r[hdr.index(f"q_mech_{i}")]) for i in range(cfg["n_mechanism"])] for r in rows],
            dtype=np.int16,
        )
        d["q_sev"] = np.array(
            [[int(r[hdr.index(f"q_sev_{i}")]) for i in range(cfg["n_severity"])] for r in rows],
            dtype=np.int16,
        )

    ok_ym, rng_ym = _check_bounds(d["y_mech"], cfg["n_mechanism"])
    ok_ys, rng_ys = _check_bounds(d["y_sev"], cfg["n_severity"])
    ok_pm, rng_pm = _check_bounds(d["pred_mech"], cfg["n_mechanism"])
    ok_ps, rng_ps = _check_bounds(d["pred_sev"], cfg["n_severity"])
    rep.check(
        f"{label}: label bounds",
        ok_ym and ok_ys and ok_pm and ok_ps,
        f"y_mech={rng_ym}, y_sev={rng_ys}, pred_mech={rng_pm}, pred_sev={rng_ps}",
    )
    return d


def parse_arena(path):
    kv = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.strip().split(",")
            if p[0] == "ARENA" and len(p) >= 3:
                kv[p[1]] = p[2]
    return kv


def audit_subject_split(cfg, rep):
    """Verify subject-disjoint train/val/test splits directly from the dataset file."""
    ds_path = resolve_path(cfg["dataset_path"])
    if not os.path.exists(ds_path):
        rep.unchecked("dataset: subject split disjointness", f"Dataset not found at `{rel_path(ds_path)}`; subject split could not be checked")
        return
    z = np.load(ds_path, allow_pickle=False)
    splits = {}
    for s in ("train", "val", "test"):
        n = len(z[f"X_{s}"])
        subj = z[f"subject_{s}"] if f"subject_{s}" in z else np.full(n, -1)
        splits[s] = {"subject": subj}
    info = inspect_subject_splits(splits)
    if info["status"] == "disjoint":
        rep.check("dataset: subject split disjointness", True, info["detail"])
    elif info["status"] == "overlap":
        rep.check("dataset: subject split disjointness", False, info["detail"])
    else:
        rep.unchecked("dataset: subject split disjointness", info["detail"])


def audit_per_seed_files_and_table2(cfg, base, rep):
    """Verify per-seed prediction CSVs exist, recompute metrics directly from them, and build Table 2."""
    seeds = cfg["seeds"]
    per_seed = {"fp32": [], "int8_desktop": []}
    missing_seeds = []
    tflite_sizes = []

    for s in seeds:
        sdir = results_dir(cfg, f"seed_{s}")
        fp_p = os.path.join(sdir, "test_predictions_fp32.csv")
        q8_p = os.path.join(sdir, "test_predictions_int8_desktop.csv")
        if not os.path.exists(fp_p) or not os.path.exists(q8_p):
            missing_seeds.append(s)
            continue
        for stage, p in (("fp32", fp_p), ("int8_desktop", q8_p)):
            meta, hdr, rows = read_csv_rows(p)
            col = lambda c: np.array([int(r[hdr.index(c)]) for r in rows], dtype=np.int64)
            m = head_metrics(cfg, col("y_mech"), col("pred_mech"), col("y_sev"), col("pred_sev"))
            m["seed"] = s
            per_seed[stage].append(m)
            if stage == "int8_desktop" and "tflite_bytes" in meta:
                tflite_sizes.append(int(meta["tflite_bytes"]))

    all_present = len(missing_seeds) == 0 and len(per_seed["fp32"]) == len(seeds)
    rep.check(
        f"per-seed files: all {len(seeds)} seeds present",
        all_present,
        f"found={len(per_seed['fp32'])}/{len(seeds)}" + (f", missing={missing_seeds}" if missing_seeds else ""),
    )

    recomputed = {}
    for stage in ("fp32", "int8_desktop"):
        if not per_seed[stage]:
            continue
        recomputed[stage] = {}
        for k in ("mech_macro_f1", "sev_macro_f1", "joint_accuracy", "mech_accuracy", "sev_accuracy"):
            vals = np.array([r[k] for r in per_seed[stage]], dtype=float)
            sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            recomputed[stage][k] = (float(vals.mean()), sd)

    ss_p = os.path.join(base, "seeds_summary.csv")
    if os.path.exists(ss_p):
        ss_meta, _, rows = read_csv_rows(ss_p)
        ns_ = {int(r[2]) for r in rows}
        matches_recomputed = True
        mismatch_detail = []
        for r in rows:
            stage, metric, n, mean_s, sd_s = r[0], r[1], int(r[2]), float(r[3]), float(r[4])
            if stage in recomputed and metric in recomputed[stage]:
                rm, rsd = recomputed[stage][metric]
                if abs(rm - mean_s) > 2e-4 or abs(rsd - sd_s) > 2e-4:
                    matches_recomputed = False
                    mismatch_detail.append(f"{stage}.{metric}: csv={mean_s:.4f}±{sd_s:.4f} vs recomputed={rm:.4f}±{rsd:.4f}")
        rep.check(
            f"seeds_summary: matches recomputed {len(seeds)} seeds",
            all_present and ns_ == {len(seeds)} and matches_recomputed,
            f"n={sorted(ns_)}, commit={ss_meta.get('git_commit', 'n/a')}"
            + ("; MISMATCH: " + "; ".join(mismatch_detail) if mismatch_detail else ""),
        )
        for r in rows:
            if r[1] in ("mech_macro_f1", "sev_macro_f1", "joint_accuracy"):
                rep.number(f"{r[0]} {r[1]} (mean ± SD, {r[2]} seeds)", f"{r[3]} ± {r[4]}", "seeds_summary.csv")
    else:
        rep.missing("seeds_summary.csv", ss_p)

    # Read baseline summary and generate Table 2 directly from per-seed and baseline files
    bs_p = os.path.join(base, "baseline_summary.csv")
    base_tbl = {}
    if os.path.exists(bs_p):
        _, _, rows = read_csv_rows(bs_p)
        for r in rows:
            base_tbl.setdefault(r[0], {})[r[1]] = f"{r[3]} ± {r[4]}"
            if r[1] in ("mech_macro_f1", "sev_macro_f1", "joint_accuracy"):
                rep.number(f"Baseline {r[0]} {r[1]}", f"{r[3]} ± {r[4]}", "baseline_summary.csv")
    else:
        rep.missing("baseline_summary.csv", bs_p)

    if all_present:
        t2_lines = [
            f"# Recomputed Benchmark Table (data_status: {cfg.get('data_status', 'unknown')})",
            "",
            f"Generated directly from per-seed prediction CSVs (`seed_0`..`seed_{seeds[-1]}`) and `baseline_summary.csv`.",
            "",
            "| Model / stage | Mech. macro-F1 | Sev. macro-F1 | Joint accuracy | Footprint |",
            "|---|---|---|---|---|",
        ]
        for bname, label, foot in (
            ("majority", "Majority baseline", "-"),
            ("feat_logreg", "feat_logreg (32 features)", "Desktop only"),
            ("feat_rf", "feat_rf (300 trees, 32 features)", "Desktop only"),
        ):
            if bname in base_tbl:
                b = base_tbl[bname]
                t2_lines.append(
                    f"| {label} | {b.get('mech_macro_f1', '-')} | {b.get('sev_macro_f1', '-')} | {b.get('joint_accuracy', '-')} | {foot} |"
                )
        for st, label, foot in (
            ("fp32", "dual_head_cnn (FP32)", "26,608 params (103.9 KiB)"),
            ("int8_desktop", "dual_head_cnn (INT8, desktop)", f"{tflite_sizes[0]:,} B .tflite" if tflite_sizes else ".tflite"),
        ):
            r = recomputed[st]
            t2_lines.append(
                f"| {label} | {r['mech_macro_f1'][0]:.4f} ± {r['mech_macro_f1'][1]:.4f} "
                f"| {r['sev_macro_f1'][0]:.4f} ± {r['sev_macro_f1'][1]:.4f} "
                f"| {r['joint_accuracy'][0]:.4f} ± {r['joint_accuracy'][1]:.4f} | {foot} |"
            )

        t2_lines += [
            "",
            "## Per-seed scores (recomputed from prediction CSVs)",
            "",
            "| Seed | Stage | Mech. macro-F1 | Sev. macro-F1 | Joint accuracy |",
            "|---|---|---|---|---|",
        ]
        for s in seeds:
            for st in ("fp32", "int8_desktop"):
                rec = next(x for x in per_seed[st] if x["seed"] == s)
                t2_lines.append(
                    f"| {s} | {st} | {rec['mech_macro_f1']:.4f} | {rec['sev_macro_f1']:.4f} | {rec['joint_accuracy']:.4f} |"
                )
        with open(os.path.join(base, "table2_benchmark.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(t2_lines) + "\n")


def run_audit(cfg, allow_missing=False):
    rep = Report()
    seed_dir = results_dir(cfg, f"seed_{cfg['main_seed']}")
    mcu_dir = results_dir(cfg, "mcu")
    base = results_dir(cfg)
    L, C, NM, NS = cfg["input_length"], cfg["input_channels"], cfg["n_mechanism"], cfg["n_severity"]

    # ---- Subject-split leakage audit
    audit_subject_split(cfg, rep)

    # ---- Desktop predictions
    fp = load_preds(os.path.join(seed_dir, "test_predictions_fp32.csv"), cfg, rep, "fp32")
    q8 = load_preds(os.path.join(seed_dir, "test_predictions_int8_desktop.csv"), cfg, rep, "int8 desktop")
    if fp:
        shape = fp["meta"].get("input_shape", "?")
        rep.check("fp32: model input shape", shape.replace(" ", "") == f"[{L},{C}]", f"{shape} (config {C}x{L})")
    for name, d, src in (
        ("FP32", fp, "test_predictions_fp32.csv"),
        ("INT8 desktop", q8, "test_predictions_int8_desktop.csv"),
    ):
        if d:
            m = head_metrics(cfg, d["y_mech"], d["pred_mech"], d["y_sev"], d["pred_sev"])
            rep.number(f"{name} macro-F1 mechanism / severity", f"{m['mech_macro_f1']:.4f} / {m['sev_macro_f1']:.4f}", src)
            rep.number(f"{name} accuracy mechanism / severity", f"{m['mech_accuracy']:.4f} / {m['sev_accuracy']:.4f}", src)
    if fp and q8:
        same_ids = fp["ids"] == q8["ids"]
        same_truth = same_ids and bool(np.array_equal(fp["y_mech"], q8["y_mech"]) and np.array_equal(fp["y_sev"], q8["y_sev"]))
        rep.check("fp32 vs int8: sample_id alignment", same_ids, f"n={len(fp['ids'])}")
        rep.check(
            "fp32 vs int8: ground-truth labels match per sample_id",
            same_truth,
            "all (y_mech, y_sev) identical" if same_truth else "mismatch in y_mech or y_sev across files",
        )

    # ---- MCU artifacts
    arena_p = os.path.join(mcu_dir, "arena_log.txt")
    if os.path.exists(arena_p):
        a = parse_arena(arena_p)
        rep.check("arena_log: input dims", a.get("input_dims") == f"1x{L}x{C}", f"{a.get('input_dims')} (config 1x{L}x{C})")
        rep.check("arena_log: output mechanism dims", a.get("output_mech_dims") == f"1x{NM}", a.get("output_mech_dims", ""))
        rep.check("arena_log: output severity dims", a.get("output_sev_dims") == f"1x{NS}", a.get("output_sev_dims", ""))
        rep.check("arena_log: cpu_hz readable", int(a.get("cpu_hz", 0)) > 0, a.get("cpu_hz", ""))
        rep.number("Arena used (MCU)", f"{a.get('arena_used_bytes')} B", "arena_log.txt")
        rep.number("Model flatbuffer size", f"{a.get('model_bytes')} B", "arena_log.txt")
    else:
        rep.missing("arena_log.txt", arena_p)

    fw_p = os.path.join(mcu_dir, "firmware_replay.csv")
    if os.path.exists(fw_p):
        fw = load_preds(fw_p, cfg, rep, "firmware_replay", prob_prefix="q_")
        if fw and q8:
            same_ids = fw["ids"] == q8["ids"]
            same_truth = same_ids and bool(np.array_equal(fw["y_mech"], q8["y_mech"]) and np.array_equal(fw["y_sev"], q8["y_sev"]))
            rep.check("firmware vs int8 desktop: sample_id alignment", same_ids, f"n={len(fw['ids'])}")
            rep.check(
                "firmware vs int8 desktop: ground-truth labels match",
                same_truth,
                "all (y_mech, y_sev) identical" if same_truth else "ground-truth label mismatch",
            )
            if same_ids:
                mech_match = int(np.sum(fw["pred_mech"] == q8["pred_mech"]))
                sev_match = int(np.sum(fw["pred_sev"] == q8["pred_sev"]))
                joint_match = int(np.sum((fw["pred_mech"] == q8["pred_mech"]) & (fw["pred_sev"] == q8["pred_sev"])))
                n = len(fw["ids"])
                mech_ag, sev_ag, joint_ag = mech_match / n, sev_match / n, joint_match / n
                rep.check(
                    f"firmware vs int8 desktop: per-head agreement >= {AGREEMENT_MIN:.0%} (joint >= {JOINT_AGREEMENT_MIN:.0%})",
                    mech_ag >= AGREEMENT_MIN and sev_ag >= AGREEMENT_MIN and joint_ag >= JOINT_AGREEMENT_MIN,
                    f"mech={mech_match}/{n} ({mech_ag:.4f}), sev={sev_match}/{n} ({sev_ag:.4f}), joint={joint_match}/{n} ({joint_ag:.4f})",
                )
                rep.number("MCU vs INT8 desktop agreement (mech / sev / joint)", f"{mech_ag:.4f} / {sev_ag:.4f} / {joint_ag:.4f} ({joint_match}/{n})", "firmware_replay.csv")

                # Per-head raw INT8 quantized output differences (distinguishing argmax parity from bit-exact tensors)
                if "q_mech" in fw and "q_mech" in q8:
                    dm = np.abs(fw["q_mech"] - q8["q_mech"])
                    ds = np.abs(fw["q_sev"] - q8["q_sev"])
                    exact_windows = int(np.sum((dm.max(axis=1) == 0) & (ds.max(axis=1) == 0)))
                    rep.number(
                        "MCU vs desktop INT8 output diff (mech max/mean, sev max/mean, bit-exact windows)",
                        f"mech={int(dm.max())}/{dm.mean():.4f} LSB, sev={int(ds.max())}/{ds.mean():.4f} LSB, exact={exact_windows}/{n}",
                        "firmware_replay.csv vs test_predictions_int8_desktop.csv",
                    )
        if fw:
            m = head_metrics(cfg, fw["y_mech"], fw["pred_mech"], fw["y_sev"], fw["pred_sev"])
            rep.number("MCU macro-F1 mechanism / severity", f"{m['mech_macro_f1']:.4f} / {m['sev_macro_f1']:.4f}", "firmware_replay.csv")
    else:
        rep.missing("firmware_replay.csv", fw_p)

    lat_p = os.path.join(mcu_dir, "latency_per_stage.csv")
    if os.path.exists(lat_p):
        _, hdr, rows = read_csv_rows(lat_p)
        plats = {r[hdr.index("platform")] for r in rows}
        rep.check("latency_per_stage: platform = mcu", plats == {"mcu"}, f"{sorted(plats)}")
        per_run_us = {}
        per_run_cyc = {}
        for r in rows:
            run_id = r[hdr.index("run")]
            st = r[hdr.index("stage")]
            per_run_us.setdefault(run_id, {})[st] = float(r[hdr.index("us")])
            per_run_cyc.setdefault(run_id, {})[st] = int(r[hdr.index("cycles")])
        stages = sorted({s for v in per_run_us.values() for s in v})
        for st in stages:
            vus = np.array([run[st] for run in per_run_us.values() if st in run], dtype=float)
            vcy = np.array([run[st] for run in per_run_cyc.values() if st in run], dtype=float)
            sd_ms = float(vus.std(ddof=1) / 1e3) if len(vus) > 1 else 0.0
            rep.number(
                f"Latency {st} median / p95 / SD (ms) [median cycles]",
                f"{np.median(vus) / 1e3:.3f} / {np.percentile(vus, 95) / 1e3:.3f} / {sd_ms:.4f} [{int(np.median(vcy)):,} cyc]",
                "latency_per_stage.csv",
            )
        tot_us = np.array([sum(run.values()) for run in per_run_us.values()], dtype=float)
        tot_cy = np.array([sum(run.values()) for run in per_run_cyc.values()], dtype=float)
        tot_sd_ms = float(tot_us.std(ddof=1) / 1e3) if len(tot_us) > 1 else 0.0
        rep.number(
            "Total compute latency median / p95 / SD (ms) [median cycles]",
            f"{np.median(tot_us) / 1e3:.3f} / {np.percentile(tot_us, 95) / 1e3:.3f} / {tot_sd_ms:.4f} [{int(np.median(tot_cy)):,} cyc] (n={len(tot_us)})",
            "latency_per_stage.csv",
        )
    else:
        rep.missing("latency_per_stage.csv (MCU)", lat_p)

    lk_p = os.path.join(mcu_dir, "linker_summary.json")
    if os.path.exists(lk_p):
        with open(lk_p, encoding="utf-8") as f:
            lk = json.load(f)
        rep.number("Flash used", f"{lk['flash_used_bytes']} B", "linker.map")
        key = (
            "ram_arena_used_plus_static_and_reserved_stack_bytes"
            if "ram_arena_used_plus_static_and_reserved_stack_bytes" in lk
            else (
                "ram_peak_arena_used_static_stack_bytes"
                if "ram_peak_arena_used_static_stack_bytes" in lk
                else "ram_reserved_arena_static_stack_bytes"
            )
        )
        rep.number("RAM (arena_used + static + reserved stack)", f"{lk[key]} B ({key})", "linker.map + arena_log.txt")
        rep.number(
            "RAM reserved (configured arena + static + reserved stack)",
            f"{lk['ram_reserved_arena_static_stack_bytes']} B",
            "linker.map",
        )
        if "ram_arena_used_plus_static_and_reserved_stack_bytes" in lk:
            rep.check(
                "linker_summary: arena_used RAM <= reserved RAM (no double-count)",
                lk["ram_arena_used_plus_static_and_reserved_stack_bytes"] <= lk["ram_reserved_arena_static_stack_bytes"],
                f"used_est={lk['ram_arena_used_plus_static_and_reserved_stack_bytes']} B <= reserved={lk['ram_reserved_arena_static_stack_bytes']} B",
            )
        if cfg["mcu"]["flash_bytes"]:
            rep.check(
                "Flash fits on MCU",
                lk["flash_used_bytes"] <= cfg["mcu"]["flash_bytes"],
                f"{lk['flash_used_bytes']} / {cfg['mcu']['flash_bytes']} B",
            )
        if cfg["mcu"]["ram_bytes"]:
            rep.check(
                "RAM fits on MCU",
                lk["ram_reserved_plus_heap_bytes"] <= cfg["mcu"]["ram_bytes"],
                f"{lk['ram_reserved_plus_heap_bytes']} / {cfg['mcu']['ram_bytes']} B",
            )
    else:
        rep.missing("linker_summary.json (run parse_linker_map.py)", lk_p)

    # ---- Per-seed files, seeds summary, baselines, and Table 2 generation
    audit_per_seed_files_and_table2(cfg, base, rep)

    total_issues = rep.failed + (0 if allow_missing else rep.missing_count)
    out = os.path.join(base, "consistency_report.md")
    with open(out, "w", encoding="utf-8") as f:
        status = cfg.get("data_status", "unknown")
        f.write("# Consistency Audit Report\n\n")
        if status not in ("real", "public_real_zenodo"):
            f.write(
                f"> **data_status: {status}.** The values below verify software execution on synthetic data "
                "and must not be cited as clinical experimental results.\n\n"
            )
        f.write(f"Specification: input {C}x{L}, {NM} mechanisms + {NS} severities.\n\n")
        summary_banner = (
            "ALL CHECKS PASSED"
            if (rep.failed == 0 and rep.missing_count == 0)
            else f"{rep.failed} FAILED, {rep.missing_count} MISSING"
        )
        f.write(f"**{summary_banner}**\n\n")
        f.write("| Status | Check | Detail |\n|---|---|---|\n" + "\n".join(rep.lines) + "\n\n")
        f.write("## Numbers for the manuscript\n\n| Quantity | Value | Source |\n|---|---|---|\n" + "\n".join(rep.numbers) + "\n")
    return out, rep, total_issues


def main():
    ap = argparse.ArgumentParser(description="Verify cross-stage consistency of tinyml_eval artifacts.")
    ap.add_argument("--config", default=None, help="Optional path to JSON config file")
    ap.add_argument(
        "--allow-missing",
        action="store_true",
        help="Return exit code 0 when only MISSING hardware checks remain (FAIL checks still return exit code 1)",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    out, rep, total_issues = run_audit(cfg, allow_missing=args.allow_missing)
    print(open(out, encoding="utf-8").read())
    if total_issues > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
