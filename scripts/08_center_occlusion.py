"""Kontrol occlusion: persegi tepat di TENGAH citra, dibandingkan dengan area CAM.

Nodul selalu berada di tengah crop. Kontrol ini menguji apakah pengaruh area CAM
hanya efek posisi tengah. Model, blur, ukuran persegi, dan nodul sama dengan
notebook 11. Hanya inferensi, tidak ada training.

    python scripts/08_center_occlusion.py              # semua fold + ringkasan
    python scripts/08_center_occlusion.py --folds 1 2  # sebagian fold saja
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
XAI, NESTED = ROOT / "results/xai_nested", ROOT / "results/nested_validation"
SIZE, BLUR, SEED, N_BOOT = 224, 21, 42, 2000
FRACTIONS = [0.20, 0.40, 0.60, 0.80]
KEY = "NoduleClusterID"


def load_model(fold):
    run = json.loads((NESTED / f"fold_{fold}/selected.json").read_text())["selected"]
    base = keras.applications.DenseNet121(include_top=False, weights=None,
                                          input_shape=(SIZE, SIZE, 3))
    model = keras.Sequential([base, keras.layers.GlobalAveragePooling2D(),
                              keras.layers.Dense(1, activation="sigmoid", name="malignancy")])
    model.load_weights(NESTED / f"fold_{fold}/{run}/best.weights.h5")
    base, gap, dense = model.layers
    return tf.function(lambda x: (gap(base(x, training=False)) @ dense.kernel + dense.bias)[:, 0],
                       autograph=False)


def run_fold(fold, cam):
    logits, rows = load_model(fold), []
    for _, r in cam[(cam.Fold == fold) & (cam.conv5_Status == "OK")].iterrows():
        x = np.load(ROOT / r.PreprocessedPath).astype(np.float32)
        blurred = tf.nn.avg_pool2d(x[None], BLUR, 1, "SAME")[0].numpy()
        batch = [x]
        for f in FRACTIONS:
            side = int(round(np.sqrt(f) * SIZE))
            a = (SIZE - side) // 2
            y = x.copy()
            y[a:a + side, a:a + side] = blurred[a:a + side, a:a + side]
            batch.append(y)
        z = logits(tf.constant(np.stack(batch))).numpy()
        assert abs(z[0] - r.Logit) < 1e-3, "Logit berbeda dari notebook 11"
        rows += [{KEY: r[KEY], "Fraction": f, "DropCenter": z[0] - v}
                 for f, v in zip(FRACTIONS, z[1:])]
    return pd.DataFrame(rows)


def boot_ci(patients, values):
    """Rata-rata per nodul dan interval 95%, dengan pasien sebagai unit bootstrap."""
    g = pd.Series(values.to_numpy()).groupby(patients.to_numpy()).agg(["sum", "count"]).to_numpy()
    i = np.random.default_rng(SEED).integers(len(g), size=(N_BOOT, len(g)))
    s = g[i].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return {"n": len(values), "Mean": values.mean(), "CI_low": lo, "CI_high": hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    cam = pd.read_csv(XAI / "gradcam_all.csv", dtype={KEY: str, "PatientID": str})
    for k in ap.parse_args().folds:
        out = XAI / f"fold_{k}_center.csv"
        if not out.is_file():
            run_fold(k, cam).to_csv(out, index=False)
        print(f"[fold {k}] selesai")
    files = sorted(XAI.glob("fold_*_center.csv"))
    if len(files) < 5:
        return
    occ = pd.read_csv(XAI / "occlusion_all.csv", dtype={KEY: str, "PatientID": str})
    d = occ[occ.Scale == "logit"].merge(
        pd.concat([pd.read_csv(f, dtype={KEY: str}) for f in files]),
        on=[KEY, "Fraction"], validate="one_to_one")
    assert len(d) == (occ.Scale == "logit").sum()
    d["CAM - tengah"] = d.DropCAM - d.DropCenter
    d["tengah - acak"] = d.DropCenter - d.DropRandom
    res = pd.DataFrame([{"Luas": f, "Ukuran": c, **boot_ci(g.PatientID, g[c])}
                        for f, g in d.groupby("Fraction")
                        for c in ("DropCAM", "DropCenter", "CAM - tengah", "tengah - acak")])
    res.to_csv(XAI / "center_control_summary.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
