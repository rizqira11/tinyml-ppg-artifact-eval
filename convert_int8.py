"""Kuantisasi penuh INT8, evaluasi di desktop, dan ekspor untuk firmware.

    python convert_int8.py --seed 0

Output di results/seed_<k>/:
  model_int8.tflite
  test_predictions_int8_desktop.csv
  metrics_int8_desktop.json
  latency_desktop.csv          (platform=desktop; BUKAN angka MCU)
Output di firmware/generated/ (hanya untuk main_seed):
  model_data.cc / model_data.h  (array flatbuffer)
  model_params.h               (bentuk tensor, norm stats, parameter kuantisasi)
  test_vectors.bin             (sinyal mentah float32 test set, untuk replay)
  test_vectors_index.csv       (sample_id, offset)
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import tensorflow as tf

from common import (ROOT, head_metrics, load_config, load_dataset, provenance, results_dir,
                    save_json, write_predictions)


def quantize(x, scale, zp):
    return np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)


def dequantize(q, scale, zp):
    return (q.astype(np.float32) - zp) * scale


def convert(model, rep):
    # from_keras_model gagal pada Keras 3 (BatchNorm: "missing attribute 'value'"),
    # jadi konversi lewat SavedModel hasil model.export().
    import tempfile
    saved = tempfile.mkdtemp()
    model.export(saved)
    conv = tf.lite.TFLiteConverter.from_saved_model(saved)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([x[None].astype(np.float32)] for x in rep)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def output_details_by_size(interp, cfg):
    """Petakan output TFLite ke head berdasarkan jumlah kelas (urutan output TFLite tidak dijamin)."""
    outs = {int(o["shape"][-1]): o for o in interp.get_output_details()}
    if set(outs) != {cfg["n_mechanism"], cfg["n_severity"]}:
        raise RuntimeError(f"Output model {sorted(outs)} != ({cfg['n_mechanism']}, {cfg['n_severity']})")
    return outs[cfg["n_mechanism"]], outs[cfg["n_severity"]]


def run_int8(tfl, X_norm, cfg):
    interp = tf.lite.Interpreter(model_content=tfl, num_threads=1)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    om, os_ = output_details_by_size(interp, cfg)
    s_in, z_in = inp["quantization"]
    pm, ps, times = [], [], []
    for x in X_norm:
        interp.set_tensor(inp["index"], quantize(x[None], s_in, z_in))
        t0 = time.perf_counter_ns()
        interp.invoke()
        times.append(time.perf_counter_ns() - t0)
        pm.append(dequantize(interp.get_tensor(om["index"])[0], *om["quantization"]))
        ps.append(dequantize(interp.get_tensor(os_["index"])[0], *os_["quantization"]))
    return np.array(pm), np.array(ps), np.array(times), inp, om, os_


def write_c_array(tfl, gen):
    with open(os.path.join(gen, "model_data.h"), "w") as f:
        f.write("#pragma once\n#include <cstdint>\n"
                "extern const uint8_t g_model_data[];\nextern const unsigned int g_model_data_len;\n")
    with open(os.path.join(gen, "model_data.cc"), "w") as f:
        f.write('#include "model_data.h"\n\nalignas(16) const uint8_t g_model_data[] = {\n')
        for i in range(0, len(tfl), 12):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in tfl[i:i + 12]) + ",\n")
        f.write(f"}};\nconst unsigned int g_model_data_len = {len(tfl)};\n")


def write_params_h(gen, cfg, norm, inp, om, os_, seed):
    fl = lambda a: ", ".join(f"{v:.8e}f" for v in a)
    with open(os.path.join(gen, "model_params.h"), "w") as f:
        f.write(f"""#pragma once
// Dihasilkan otomatis oleh convert_int8.py (seed {seed}). Jangan diedit manual.
// data_status: {cfg.get('data_status', 'unknown')}
#define MODEL_SEED {seed}
#define IN_LEN {cfg['input_length']}
#define IN_CH {cfg['input_channels']}
#define N_MECH {cfg['n_mechanism']}
#define N_SEV {cfg['n_severity']}

static const float kNormMean[IN_CH] = {{{fl(norm['mean'])}}};
static const float kNormStd[IN_CH]  = {{{fl(norm['std'])}}};

#define IN_SCALE {inp['quantization'][0]:.10e}f
#define IN_ZP {inp['quantization'][1]}
#define MECH_SCALE {om['quantization'][0]:.10e}f
#define MECH_ZP {om['quantization'][1]}
#define SEV_SCALE {os_['quantization'][0]:.10e}f
#define SEV_ZP {os_['quantization'][1]}
""")


def write_test_vectors(gen, test):
    X = test["X"].astype("<f4")  # (N, L, C), interleaved per waktu: ch0, ch1, ch0, ch1, ...
    X.tofile(os.path.join(gen, "test_vectors.bin"))
    per = X[0].size * 4
    with open(os.path.join(gen, "test_vectors_index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "byte_offset", "bytes"])
        for i, sid in enumerate(test["id"]):
            w.writerow([sid, i * per, per])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = results_dir(cfg, f"seed_{args.seed}")
    d = load_dataset(cfg)
    with open(os.path.join(out, "norm_stats.json")) as f:
        norm = {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}
    nx = lambda X: (X - norm["mean"]) / norm["std"]

    model = tf.keras.models.load_model(os.path.join(out, "model_fp32.keras"))
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(d["train"]["X"]), size=min(500, len(d["train"]["X"])), replace=False)
    tfl = convert(model, nx(d["train"]["X"][idx]))
    with open(os.path.join(out, "model_int8.tflite"), "wb") as f:
        f.write(tfl)

    test = d["test"]
    pm, ps, times, inp, om, os_ = run_int8(tfl, nx(test["X"]), cfg)
    pred_m, pred_s = write_predictions(
        os.path.join(out, "test_predictions_int8_desktop.csv"), cfg, test, pm, ps,
        {"stage": "int8_desktop_tflite_interpreter", "seed": args.seed,
         "tflite_bytes": len(tfl), "input_shape": inp["shape"].tolist(),
         "input_quant": list(inp["quantization"]),
         "output_mech_shape": om["shape"].tolist(), "output_sev_shape": os_["shape"].tolist()})

    m = head_metrics(cfg, test["y_mech"], pred_m, test["y_sev"], pred_s)
    m.update(seed=args.seed, tflite_bytes=len(tfl))
    save_json(os.path.join(out, "metrics_int8_desktop.json"), m)

    with open(os.path.join(out, "latency_desktop.csv"), "w", newline="") as f:
        for k, v in provenance({"note": "Waktu invoke TFLite di CPU desktop. BUKAN latensi MCU."}).items():
            f.write(f"# {k}: {v}\n")
        w = csv.writer(f)
        w.writerow(["platform", "run", "stage", "ns"])
        for i, t in enumerate(times):
            w.writerow(["desktop", i, "invoke", int(t)])

    if args.seed == cfg["main_seed"]:
        gen = os.path.join(ROOT, cfg.get("firmware_generated_dir", "firmware/generated"))
        os.makedirs(gen, exist_ok=True)
        write_c_array(tfl, gen)
        write_params_h(gen, cfg, norm, inp, om, os_, args.seed)
        write_test_vectors(gen, test)
        print(f"Artefak firmware ditulis ke {gen}")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
