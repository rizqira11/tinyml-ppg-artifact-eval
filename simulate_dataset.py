"""Generator dataset SINTETIS 2x1280 (12 mekanisme x 4 severity) untuk uji teknis pipeline.

    TINYML_CONFIG=config_SIMULASI.json python simulate_dataset.py

Hasilnya hanya untuk memastikan pipeline berjalan. Sinyal dibuat dari model pulsa Gaussian
dan artefak buatan, sehingga akurasi yang didapat mencerminkan generator ini, bukan PPG nyata.
"""
import os

import numpy as np

from common import ROOT, load_config

N_SUBJECTS = 40
REPEATS = 2  # jendela per (subjek, mekanisme, severity)
SPLIT = {"train": range(0, 28), "val": range(28, 34), "test": range(34, 40)}
LEVEL = np.array([0.25, 0.5, 0.75, 1.0])  # intensitas per severity
GENERATOR_SEED = 1234


def make_subjects(rng):
    """Parameter fisiologis buatan per subjek. Dipanggil pertama dari rng agar bisa direproduksi."""
    return [dict(hr=rng.uniform(55, 100), w=rng.uniform(0.07, 0.12), dic=rng.uniform(0.2, 0.5),
                 lag=rng.uniform(0.0, 0.06), amp=rng.uniform(0.6, 1.4), base=rng.uniform(1.4, 2.0))
            for _ in range(N_SUBJECTS)]


def clean_ppg(rng, subj, L, fs):
    t = np.arange(L) / fs
    hr = subj["hr"] + rng.normal(0, 3)
    beats = np.cumsum(60 / hr + rng.normal(0, 0.03, size=int(L / fs * hr / 60) + 3)) - rng.uniform(0, 1)
    x = np.zeros((L, 2))
    for b in beats:
        sys_ = np.exp(-((t - b) ** 2) / (2 * subj["w"] ** 2))
        dic = np.exp(-((t - b - 0.3) ** 2) / (2 * (subj["w"] * 1.4) ** 2))
        x[:, 0] += sys_ + subj["dic"] * dic
        tb = t - subj["lag"]
        x[:, 1] += (np.exp(-((tb - b) ** 2) / (2 * (subj["w"] * 1.2) ** 2))
                    + 0.8 * subj["dic"] * np.exp(-((tb - b - 0.3) ** 2) / (2 * (subj["w"] * 1.6) ** 2)))
    x *= subj["amp"]
    x += subj["base"] + rng.normal(0, 0.015, size=x.shape)
    return x


def add_artifact(rng, x, mech, lvl, fs):
    L = len(x)
    t = np.arange(L) / fs
    amp = x.std(0).mean()
    y = x.copy()
    if mech == 0:    # motion_periodic
        f = rng.uniform(1.0, 3.0)
        y += lvl * 1.5 * amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))[:, None] * [1, 0.8]
    elif mech == 1:  # motion_impulsive
        for _ in range(int(1 + 5 * lvl)):
            c, w = rng.integers(0, L), rng.integers(10, 60)
            sl = slice(max(0, c - w), min(L, c + w))
            y[sl] += lvl * 3 * amp * rng.normal(size=(1, 2)) * np.hanning(sl.stop - sl.start)[:, None]
    elif mech == 2:  # baseline_drift
        f = rng.uniform(0.05, 0.3)
        y += lvl * 3 * amp * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))[:, None]
    elif mech == 3:  # ambient_light: offset bertingkat
        steps = np.cumsum(rng.random(L) < 0.004 * (1 + 3 * lvl)) % 2
        y += lvl * 2 * amp * steps[:, None] * [1, 1.3]
    elif mech == 4:  # poor_contact: amplitude turun + noise
        y = y.mean(0) + (y - y.mean(0)) * (1 - 0.8 * lvl) + rng.normal(0, lvl * 0.4 * amp, size=y.shape)
    elif mech == 5:  # sensor_detachment: segmen datar
        for _ in range(int(1 + 3 * lvl)):
            c, w = rng.integers(0, L), int(lvl * 150) + 20
            y[c:c + w] = y[c] + rng.normal(0, 0.005, size=y[c:c + w].shape)
    elif mech == 6:  # saturation: clipping
        hi = np.percentile(y, 100 - 45 * lvl, axis=0)
        y = np.minimum(y, hi)
    elif mech == 7:  # perspiration: amplitudo meluruh + drift lambat
        env = 1 - 0.7 * lvl * t / t[-1]
        y = y.mean(0) + (y - y.mean(0)) * env[:, None] + lvl * amp * (t / t[-1])[:, None]
    elif mech == 8:  # pressure: bentuk gelombang teredam (low-pass) + amplitudo turun
        k = int(3 + 25 * lvl)
        ker = np.ones(k) / k
        y = np.stack([np.convolve(y[:, c], ker, mode="same") for c in range(2)], 1)
        y = y.mean(0) + (y - y.mean(0)) * (1 - 0.5 * lvl)
    elif mech == 9:  # electrical_noise: noise putih
        y += rng.normal(0, lvl * 0.6 * amp, size=y.shape)
    elif mech == 10:  # powerline (alias frekuensi tinggi)
        f = rng.uniform(25, 40)
        y += lvl * amp * np.sin(2 * np.pi * f * t)[:, None]
    elif mech == 11:  # channel_desync: kanal 2 bergeser + bising
        y[:, 1] = np.roll(y[:, 1], int(lvl * 40) + 5) + rng.normal(0, lvl * 0.3 * amp, size=L)
    return y


def main():
    cfg = load_config()
    assert "SIMULASI" in cfg["data_status"], "Generator ini hanya boleh dipakai dengan config simulasi."
    L, fs = cfg["input_length"], cfg["sampling_hz"]
    rng = np.random.default_rng(GENERATOR_SEED)
    subjects = make_subjects(rng)
    out = {}
    sid = 0
    for split, subs in SPLIT.items():
        X, ym, ys, ids, sj = [], [], [], [], []
        for s in subs:
            for m in range(cfg["n_mechanism"]):
                for v in range(cfg["n_severity"]):
                    for _ in range(REPEATS):
                        lvl = LEVEL[v] * rng.uniform(0.9, 1.1)
                        x = add_artifact(rng, clean_ppg(rng, subjects[s], L, fs), m, lvl, fs)
                        X.append(x.T.astype(np.float32))  # (2, 1280) sesuai format naskah
                        ym.append(m); ys.append(v); ids.append(f"SIM_{sid:05d}"); sj.append(s)
                        sid += 1
        out[f"X_{split}"] = np.stack(X)
        out[f"y_mech_{split}"] = np.array(ym)
        out[f"y_sev_{split}"] = np.array(ys)
        out[f"id_{split}"] = np.array(ids)
        out[f"subject_{split}"] = np.array(sj)
        print(split, out[f"X_{split}"].shape)
    path = os.path.join(ROOT, cfg["dataset_path"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **out)
    print("Ditulis:", path)


if __name__ == "__main__":
    main()
