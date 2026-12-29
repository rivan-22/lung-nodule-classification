#!/usr/bin/env python3
"""
scripts/07_collect_revision_data.py
===================================
Mengumpulkan data untuk revisi skripsi dari pylidc dan DICOM asli.
Tidak mengubah data lama; semua output masuk ke folder --out.

    python scripts/07_collect_revision_data.py --raw-dir dataset/01_raw

Output (default results/revision_data):
    versions.json         versi Python dan library
    selection_flow.csv    jumlah anotasi/nodul tiap CT (306 seri)
    slice_areas.csv       luas nodul per irisan (rata-rata antar-radiolog, mm2)
    contours.json         kontur radiolog tiap nodul, koordinat [baris, kolom]
    nodule_summary.csv    irisan tengah vs luas maksimum, HU, cek crop lama
    series_headers.csv    spacing, ketebalan, slope/intercept, alat (butuh DICOM)
    crops_*.npz           crop [0,1] 224x224 untuk uji margin/irisan (butuh DICOM)
    problems.csv          daftar masalah; kosong berarti semua lancar

Varian crop: A = 5 mm + irisan tengah (acuan), B = 0 mm, C = 10 mm,
D = 5 mm + irisan dengan luas nodul terbesar.
Isi npz: images (N,224,224) dan nodule_id (N). Belum melewati
densenet.preprocess_input: kalikan 255 dan gandakan jadi 3 kanal dahulu.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

np.int = int  # pylidc 0.2.3 masih memakai np.int
import pylidc as pl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"A_margin5_mid": (5.0, "mid"), "B_margin0_mid": (0.0, "mid"),
            "C_margin10_mid": (10.0, "mid"), "D_margin5_maxarea": (5.0, "max")}
IMAGENET_MEAN_R, IMAGENET_STD_R = 0.485, 0.229
BBOX = ["BBox_X_Min", "BBox_X_Max", "BBox_Y_Min", "BBox_Y_Max",
        "BBox_Z_Min", "BBox_Z_Max"]


def load_audit():
    """Pakai fungsi crop yang sama dengan preprocessing utama."""
    path = ROOT / "scripts/04_validate_preprocessing.py"
    spec = importlib.util.spec_from_file_location("lidc_audit_v04", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lidc_audit_v04"] = mod
    spec.loader.exec_module(mod)
    return mod


def polygon_area(p: np.ndarray) -> float:
    r, c = p[:, 0].astype(float), p[:, 1].astype(float)
    return 0.5 * abs(np.dot(r, np.roll(c, -1)) - np.dot(c, np.roll(r, -1)))


def pick_slices(areas: dict[int, float], z_min: int, z_max: int):
    """(irisan tengah, irisan terluas). Seri: pilih yang terdekat ke tengah."""
    mid = z_min + (z_max - z_min) // 2
    best = min(areas, key=lambda k: (-areas[k], abs(k - mid), k))
    return mid, best


def self_check():
    assert polygon_area(np.array([[0, 0], [0, 4], [3, 4], [3, 0]])) == 12
    assert pick_slices({5: 2.0, 6: 9.0, 7: 9.0}, 5, 8) == (6, 6)
    assert pick_slices({5: 9.0, 6: 1.0, 7: 9.0}, 5, 7) == (6, 5)


def read_contours(ann_ids: list[int], uid: str):
    """Kontur per radiolog, dan luas rata-rata per irisan."""
    readers = []
    for ann in pl.query(pl.Annotation).filter(pl.Annotation.id.in_(ann_ids)):
        if ann.scan.series_instance_uid != uid:
            raise ValueError(f"annotation {ann.id} bukan milik seri ini")
        cs = [{"k": int(c.image_k_position), "z_mm": float(c.image_z_position),
               "inclusion": bool(c.inclusion),
               "points": c.to_matrix(include_k=False).astype(int).tolist()}
              for c in ann.contours]
        readers.append({"annotation_id": int(ann.id),
                        "malignancy": int(ann.malignancy),
                        "diameter_mm": float(ann.diameter), "contours": cs})
    if len(readers) != len(ann_ids):
        raise ValueError(f"annotation ditemukan {len(readers)}/{len(ann_ids)}")
    total, count = {}, {}
    for r in readers:
        for k in {c["k"] for c in r["contours"]}:
            count[k] = count.get(k, 0) + 1
        for c in r["contours"]:
            a = polygon_area(np.array(c["points"]))
            total[c["k"]] = total.get(c["k"], 0.0) + (a if c["inclusion"] else -a)
    # radiolog yang tidak menandai irisan k dihitung sebagai luas 0
    return readers, {k: max(v, 0.0) / len(readers) for k, v in total.items()}, count


def mid_contours(contours):
    """Kontur di irisan tengah saja: per nodul, satu daftar kontur per radiolog."""
    return {nid: [cs for r in v["readers"]
                  if (cs := [{"inclusion": c["inclusion"], "points": c["points"]}
                             for c in r["contours"] if c["k"] == v["k_mid"]])]
            for nid, v in contours.items()}


def check_bbox(readers, row):
    pts = np.array([p for r in readers for c in r["contours"] for p in c["points"]])
    ks = [c["k"] for r in readers for c in r["contours"]]
    now = [pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(),
           min(ks), max(ks)]
    return [int(v) for v in now] == [int(row[c]) for c in BBOX]


def selection_flow(uids, xlsx):
    labels = pd.crosstab(xlsx.SeriesInstanceUID, xlsx.Label)
    rows = []
    for uid in uids:
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == uid).first()
        lab = labels.loc[uid].to_dict() if uid in labels.index else {}
        rows.append({"SeriesInstanceUID": uid,
                     "PatientID": scan.patient_id if scan else None,
                     "in_pylidc": scan is not None,
                     "n_annotations": len(scan.annotations) if scan else 0,
                     "n_nodules": int(sum(lab.values())),
                     **{f"n_{k.lower()}": int(lab.get(k, 0))
                        for k in ("Benign", "Malignant", "Exclude")}})
    return pd.DataFrame(rows)


def unique_values(headers, tag, default=None):
    return sorted({float(getattr(h, tag, default)) for h in headers
                   if getattr(h, tag, default) is not None})


def header_row(uid, s):
    h, gaps = s.headers[0], np.diff(np.sort(s.projections))
    slopes = unique_values(s.headers, "RescaleSlope", 1.0)
    inters = unique_values(s.headers, "RescaleIntercept", 0.0)
    text = lambda t: str(getattr(h, t, "") or "")  # noqa: E731
    return {"SeriesInstanceUID": uid, "PatientID": text("PatientID"),
            "n_slices": s.n_slices, "slice_thickness_mm": s.slice_thickness,
            "slice_gap_min_mm": round(float(gaps.min()), 4) if len(gaps) else None,
            "slice_gap_max_mm": round(float(gaps.max()), 4) if len(gaps) else None,
            "n_duplicate_positions": int((gaps < 1e-3).sum()),
            "row_spacing_mm": s.row_spacing, "col_spacing_mm": s.col_spacing,
            "slopes": json.dumps(slopes), "intercepts": json.dumps(inters),
            "rescale_constant": len(slopes) == 1 and len(inters) == 1,
            "manufacturer": text("Manufacturer"),
            "model": text("ManufacturerModelName"), "kvp": text("KVP"),
            "kernel": text("ConvolutionKernel"),
            "contrast_agent": text("ContrastBolusAgent")}


def read_hu_per_slice(s, k):
    """HU memakai slope/intercept milik slice itu sendiri."""
    h = s.headers[int(s.order[k])]
    raw = (s.read_hu(k) - s.rescale_intercept) / s.rescale_slope
    return (np.rint(raw) * float(getattr(h, "RescaleSlope", 1.0))
            + float(getattr(h, "RescaleIntercept", 0.0))).astype(np.float32)


def make_crop(audit, row, s, hu, margin_mm):
    mr, mc = audit.margin_px_pair_from_mm(margin_mm, s.row_spacing, s.col_spacing)
    b = audit.build_crop_box(row, s, mr, mc)
    crop = hu[b["r0"]:b["r1"] + 1, b["c0"]:b["c1"] + 1]
    img = audit.apply_window(crop, audit.WINDOW_HU_MIN, audit.WINDOW_HU_MAX)
    return audit.resize_to(img, audit.TARGET_SIZE)


def diff_with_old(img, path):
    """Selisih maksimum terhadap .npy lama, pada skala [0,1]."""
    if not path.is_file():
        return None
    old = np.load(path)[..., 0] * IMAGENET_STD_R + IMAGENET_MEAN_R
    return float(np.abs(img - old).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "dataset/01_raw")
    ap.add_argument("--out", type=Path, default=ROOT / "results/revision_data")
    a = ap.parse_args()
    self_check()
    audit = load_audit()
    a.out.mkdir(parents=True, exist_ok=True)
    problems = []

    def problem(uid, nid, msg):
        problems.append({"SeriesInstanceUID": uid, "NoduleClusterID": nid,
                         "problem": msg})

    man = pd.read_csv(ROOT / "dataset/05_splits/nodule_manifest.csv")
    xlsx = pd.read_excel(ROOT / "dataset/02_annotations/pylidc_nodules_extracted.xlsx",
                         dtype={"AnnotationIDs": str})
    ids = xlsx.set_index("NoduleID").AnnotationIDs
    old = pd.read_csv(ROOT / "dataset/04_preprocessed/preprocessed_manifest.csv")
    old_path = old.set_index("NoduleClusterID").PreprocessedPath

    pkgs = {}
    for p in ("pylidc", "numpy", "pandas", "pydicom", "scikit-image", "scipy",
              "scikit-learn", "tensorflow", "keras"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pkgs[p] = None
    (a.out / "versions.json").write_text(json.dumps(
        {"python": platform.python_version(), "platform": platform.platform(),
         "packages": pkgs}, indent=2), encoding="utf-8")

    print("[1/3] Alur seleksi data")
    ct = pd.read_excel(ROOT / "dataset/00_metadata/ct_only_metadata.xlsx")
    selection_flow(ct["Series Instance UID"].astype(str).str.strip(),
                   xlsx).to_csv(a.out / "selection_flow.csv", index=False)

    print("[2/3] Mencari DICOM di", a.raw_dir)
    index = audit.discover_series(a.raw_dir)
    need = man.SeriesInstanceUID.unique()
    print(f"      seri tersedia: {sum(u in index for u in need)}/{len(need)}")

    print("[3/3] Kontur, header, dan crop")
    areas_out, contours, summary, headers = [], {}, [], []
    images = {v: [] for v in VARIANTS}
    image_ids = []
    for n, (uid, g) in enumerate(man.groupby("SeriesInstanceUID", sort=False), 1):
        print(f"\r      {n}/{len(need)}", end="", flush=True)
        s = None
        if uid not in index:
            problem(uid, "", "DICOM tidak ditemukan")
        else:
            try:
                s = audit.CtSeries(uid, index[uid])
                headers.append(header_row(uid, s))
            except Exception as e:                       # noqa: BLE001
                s = None
                problem(uid, "", f"DICOM gagal dibuka: {type(e).__name__}: {e}")
        for _, row in g.iterrows():
            nid = row.NoduleClusterID
            try:
                readers, areas, count = read_contours(
                    [int(i) for i in str(ids[nid]).split(",")], uid)
                if not check_bbox(readers, row):
                    problem(uid, nid, "bbox dari kontur berbeda dengan manifest")
                mid, best = pick_slices(areas, int(row.BBox_Z_Min),
                                        int(row.BBox_Z_Max))
                contours[nid] = {"SeriesInstanceUID": uid, "k_mid": mid,
                                 "k_max_area": best, "readers": readers}
                rec = {"NoduleClusterID": nid, "PatientID": row.PatientID,
                       "Fold": row.Fold, "LabelBinary": row.LabelBinary,
                       "n_readers": len(readers),
                       "diameter_mean_mm": np.mean([r["diameter_mm"]
                                                    for r in readers]),
                       "k_mid": mid, "k_max_area": best,
                       "readers_at_mid": count.get(mid, 0)}
                # luas memakai spacing dari database pylidc (isotropik)
                sp = pl.query(pl.Scan).filter(
                    pl.Scan.series_instance_uid == uid).first().pixel_spacing
                for k in sorted(areas):
                    areas_out.append({"NoduleClusterID": nid, "k": k,
                                      "mean_area_mm2": areas[k] * float(sp) ** 2,
                                      "n_readers_marked": count[k]})
                rec["area_mid_mm2"] = areas.get(mid, 0.0) * float(sp) ** 2
                rec["area_max_mm2"] = areas[best] * float(sp) ** 2
                if s is not None:
                    # posisi z kontur harus sama dengan posisi slice DICOM
                    z = {k: float(s.headers[int(s.order[k])].ImagePositionPatient[2])
                         for k in areas}
                    err = max(abs(c["z_mm"] - z[c["k"]])
                              for r in readers for c in r["contours"])
                    rec["contour_z_error_mm"] = err
                    if err > 0.01:
                        problem(uid, nid, f"posisi z kontur meleset {err:.3f} mm")
                    hu = {k: read_hu_per_slice(s, k) for k in {mid, best}}
                    crops = {v: make_crop(audit, row, s,
                                          hu[mid if w == "mid" else best], mm)
                             for v, (mm, w) in VARIANTS.items()}
                    d = diff_with_old(crops["A_margin5_mid"],
                                      ROOT / str(old_path.get(nid, "?")))
                    rec["diff_vs_old_crop"] = d
                    if d is None:
                        problem(uid, nid, "crop lama tidak ada untuk dibandingkan")
                    elif d > 1e-3:
                        problem(uid, nid, f"crop A berbeda dari data lama: {d:.4f}")
                    for v in VARIANTS:
                        images[v].append(crops[v])
                    image_ids.append(nid)
                summary.append(rec)
            except Exception as e:                       # noqa: BLE001
                problem(uid, nid, f"{type(e).__name__}: {e}")
    print()

    pd.DataFrame(areas_out).to_csv(a.out / "slice_areas.csv", index=False)
    pd.DataFrame(summary).to_csv(a.out / "nodule_summary.csv", index=False)
    (a.out / "contours.json").write_text(json.dumps(contours), encoding="utf-8")
    (a.out / "contours_mid_slice.json").write_text(
        json.dumps(mid_contours(contours)), encoding="utf-8")
    if headers:
        pd.DataFrame(headers).to_csv(a.out / "series_headers.csv", index=False)
    if image_ids:
        for v, im in images.items():
            np.savez_compressed(a.out / f"crops_{v}.npz", images=np.stack(im),
                                nodule_id=np.array(image_ids))
    pd.DataFrame(problems, columns=["SeriesInstanceUID", "NoduleClusterID",
                                    "problem"]).to_csv(a.out / "problems.csv",
                                                       index=False)

    print(f"Nodul dengan kontur : {len(summary)}/{len(man)}")
    print(f"Nodul dengan crop   : {len(image_ids)}/{len(man)}")
    if headers:
        bad = sum(not h["rescale_constant"] for h in headers)
        print(f"Seri dengan slope/intercept berubah antar-slice: {bad}/{len(headers)}")
    print(f"Masalah             : {len(problems)} (lihat problems.csv)")
    print(f"Hasil di            : {a.out}")
    return 0 if len(image_ids) == len(man) and not problems else 1


if __name__ == "__main__":
    sys.exit(main())
