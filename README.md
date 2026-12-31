# Klasifikasi Nodul Paru (LIDC-IDRI) dengan DenseNet121 dan Grad-CAM

Kode skripsi: klasifikasi nodul benign/malignant dari citra CT, 5-fold cross validation di level pasien, dengan penjelasan Grad-CAM dan uji occlusion.

**Data:** 306 CT → 837 nodul → 524 nodul dari 225 pasien (381 benign, 143 malignant).
**Model utama:** DenseNet121 FT-10 (10 layer terakhir dibuka pada Stage 2).

## Urutan pipeline

| Tahap | File |
|---|---|
| Filter metadata CT | `scripts/01_filter_metadata.py`, `scripts/02_create_ct_only_metadata.py` |
| Unduh DICOM | `scripts/02_download_dataset.py` |
| Ekstraksi nodul dan label | `scripts/03_extract_pylidc_nodules.py` |
| Contoh preprocessing dan audit | `notebooks/01_preprocessing.ipynb`, `scripts/04_validate_preprocessing.py` |
| Pembagian 5-fold | `notebooks/02_dataset_preparation.ipynb` |
| Preprocessing seluruh data | `notebooks/03_dataset_preprocessing.ipynb`, `scripts/06_preprocess_dataset.py` |
| **Training FT-10 (model utama)** | `notebooks/04_densenet121_training_ft10.ipynb` |
| **Evaluasi FT-10** | `notebooks/05_evaluation_ft10.ipynb` |
| **Grad-CAM dan occlusion** | `notebooks/10_gradcam_occlusion_ft10.ipynb` |
| Grafik riwayat training | `scripts/plot_training_history.py` |

`scripts/05_make_synthetic_ct.py` hanya membuat CT sintetis untuk menguji kode.

## Eksperimen pembanding

| Eksperimen | Notebook |
|---|---|
| FT-30 | `04_densenet121_training.ipynb`, `05_evaluation.ipynb` |
| FT-50 | `07_finetuning_ablation_ft50.ipynb` |
| FT-10/30/50 dengan BatchNorm beku | `08_training_bn_frozen.ipynb` |
| Training ulang dengan inner validation dan outer test (revisi); hasil di `results/nested_validation` | `09_training_nested_validation.ipynb` |
| Grad-CAM dan occlusion pada outer test, 524 nodul (revisi); hasil di `results/xai_nested` | `11_gradcam_occlusion_nested.ipynb`, kontrol persegi tengah: `scripts/08_center_occlusion.py` |

## Lingkungan

- **PC Lab (Windows):** preprocessing.
- **Google Colab (GPU):** training, evaluasi, Grad-CAM, occlusion.
- **MacBook:** analisis hasil.

```bash
pip install -r requirements.txt
```

Notebook Colab memakai path `/content/...`; sesuaikan `PROJECT_ROOT` bila dijalankan di tempat lain.

## Catatan

- Rotasi augmentasi sebenarnya **±20°**. Kode memakai `RandomRotation(10/180)`, yang di Keras berarti 10/180 × 360°. Nilai `rotation_deg: 10` di log dan `training_config.json` mengikuti nama variabelnya.
- File `.npy` di `dataset/04_preprocessed/` sudah melewati `densenet.preprocess_input`; jangan diproses ulang.
- `dataset/00_metadata/series_metadata_audit.csv` berasal dari IDC. Skrip pembuatnya tidak ada di repo ini.
- Fold validasi juga dipakai untuk early stopping, jadi hasilnya bisa sedikit optimistis.
