"""Train the dual-head 1D-CNN for a single random seed and export FP32 test predictions.

    python train.py --seed 0 [--config config_SIMULASI.json]

Outputs in <results_dir>/seed_<k>/:
  model_fp32.keras, norm_stats.json, history.json, metrics_fp32.json,
  test_predictions_fp32.csv
"""
import argparse
import json
import os
import random

import numpy as np
import tensorflow as tf

from common import (
    head_metrics,
    load_config,
    load_dataset,
    results_dir,
    save_json,
    write_predictions,
)
from model import build_model


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()


def fit_norm(X):
    """Compute per-channel z-score statistics on the training split only."""
    mean = X.mean(axis=(0, 1))
    std = X.std(axis=(0, 1)) + 1e-8
    return mean.astype(np.float32), std.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    out = results_dir(cfg, f"seed_{args.seed}")
    d = load_dataset(cfg)

    mean, std = fit_norm(d["train"]["X"])
    save_json(os.path.join(out, "norm_stats.json"), {"mean": mean.tolist(), "std": std.tolist()})
    norm = {s: (d[s]["X"] - mean) / std for s in d}

    t = cfg["train"]
    model = build_model(cfg)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(t["learning_rate"]),
        loss={
            "mechanism": "sparse_categorical_crossentropy",
            "severity": "sparse_categorical_crossentropy",
        },
        loss_weights={
            "mechanism": t["loss_weight_mechanism"],
            "severity": t["loss_weight_severity"],
        },
        metrics={"mechanism": "accuracy", "severity": "accuracy"},
    )
    model.summary()

    y = lambda s: {"mechanism": d[s]["y_mech"], "severity": d[s]["y_sev"]}
    hist = model.fit(
        norm["train"],
        y("train"),
        validation_data=(norm["val"], y("val")),
        epochs=t["epochs"],
        batch_size=t["batch_size"],
        shuffle=True,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=t["early_stopping_patience"],
                restore_best_weights=True,
            )
        ],
    )
    model.save(os.path.join(out, "model_fp32.keras"))
    with open(os.path.join(out, "history.json"), "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vs] for k, vs in hist.history.items()}, f, indent=1)

    pm, ps = model.predict(norm["test"], batch_size=256, verbose=0)
    test = d["test"]
    pred_m, pred_s = write_predictions(
        os.path.join(out, "test_predictions_fp32.csv"),
        cfg,
        test,
        pm,
        ps,
        {
            "stage": "fp32_desktop",
            "seed": args.seed,
            "tensorflow": tf.__version__,
            "params": model.count_params(),
            "input_shape": list(model.input_shape[1:]),
            "output_shapes": [list(o.shape[1:]) for o in model.outputs],
        },
    )

    m = head_metrics(cfg, test["y_mech"], pred_m, test["y_sev"], pred_s)
    m.update(seed=args.seed, params=int(model.count_params()), epochs_run=len(hist.history["loss"]))
    save_json(os.path.join(out, "metrics_fp32.json"), m)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
