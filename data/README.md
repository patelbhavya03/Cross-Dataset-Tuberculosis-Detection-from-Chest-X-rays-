# Data Guide

> Datasets are **gitignored** (`data/raw/`, `data/processed/`, `data/manifests/`).
> Never commit raw medical images or generated manifests containing local paths.

This project uses three public chest X-ray datasets for cross-dataset TB detection.

## 1. Montgomery County CXR Set (`montgomery`)

- **Origin**: Department of Health and Human Services, Montgomery County, Maryland, USA (distributed by U.S. National Library of Medicine / NIH).
- **Size**: 138 PA chest X-rays (80 normal, 58 TB), plus manual left/right lung segmentation masks and clinical readings.
- **License / Terms**: Public research dataset provided by NLM/NIH for academic and scientific use (de-identified; no explicit commercial restriction stated by NIH). Please include proper attribution and cite Jaeger et al. (2014).
- **Citation**: Jaeger, S., Candemir, S., Antani, S., Wáng, Y. J., Lu, P. X., & Thoma, G. (2014). *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases.* Quantitative Imaging in Medicine and Surgery, 4(6), 475–477.
- **Expected layout**:
  ```
  data/raw/MontgomerySet/
  ├── CXR_png/               # MCUCXR_0001_0.png ... (suffix _0=normal, _1=TB)
  ├── ClinicalReadings/
  └── ManualMask/
      ├── leftMask/
      └── rightMask/
  ```
- **Download**:
  - Automatic (via mirror): `uv run python -m tbxray.data.download --dataset montgomery`
  - Official NLM URL (may return 403/error page depending on network): `https://openi.nlm.nih.gov/imgs/collections/NLM-MontgomeryCXRSet.zip`
  - Verified Hugging Face mirror: `https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr/resolve/main/MontgomerySet.zip` (~617 MB)

## 2. Shenzhen Hospital CXR Set (`shenzhen`)

- **Origin**: Shenzhen No. 3 People's Hospital, Guangdong Province, China (distributed by U.S. National Library of Medicine / NIH).
- **Size**: 662 PA chest X-rays (326 normal, 336 TB) and clinical readings.
- **License / Terms**: Public research dataset provided by NLM/NIH for academic and scientific use (de-identified). Please attribute NLM/NIH and Shenzhen No. 3 People's Hospital and cite Jaeger et al. (2014).
- **Expected layout**:
  ```
  data/raw/ChinaSet_AllFiles/
  ├── CXR_png/               # CHNCXR_0001_0.png ... (suffix _0=normal, _1=TB)
  └── ClinicalReadings/
  ```
- **Download**:
  - Automatic (via mirror): `uv run python -m tbxray.data.download --dataset shenzhen`
  - Official NLM URL (may return 403/error page): `https://openi.nlm.nih.gov/imgs/collections/ChinaSet_AllFiles.zip`
  - Verified Hugging Face mirror: `https://huggingface.co/datasets/Famatsu123/montgomery-shenzhen-tuberculosis-cxr/resolve/main/ChinaSet_AllFiles.zip` (~3.77 GB)

## 3. TBX11K (`tbx11k`)

- **Origin**: Liu et al. (CVPR 2020), large-scale tuberculosis chest X-ray dataset (~11,200 images across healthy, sick-but-non-TB, and TB categories with bounding boxes).
- **License / Terms**: **CC BY 4.0** (Creative Commons Attribution 4.0 International).
- **Citation**: Liu, Y., Wu, Y.-H., Ban, Y., Wang, H., & Cheng, M.-M. (2020). *Rethinking computer-aided tuberculosis diagnosis.* CVPR 2020, pp. 2646–2655.
- **Expected layout** (binary TB vs. normal mapping used in this project):
  ```
  data/raw/TBX11K/
  └── imgs/
      ├── health/            # label = 0 (normal)
      ├── tb/                # label = 1 (TB)
      └── sick/              # excluded by default from binary normal-vs-TB manifest
  ```
- **Manual Download (Kaggle account required)**:
  1. Visit Kaggle: `https://www.kaggle.com/datasets/tawfikelmetwally/tbx11k-original-dataset-with-bounding-boxes` (or `https://www.kaggle.com/datasets/mohammadusman123/tbx-11`).
  2. Download and extract into `data/raw/TBX11K/` so `imgs/health/` and `imgs/tb/` exist.
  3. Re-run the manifest builder: `uv run python -m tbxray.data.manifest`.

## Patient ID Assumptions

- **Montgomery (`MCUCXR_XXXX_Y.png`)**: `patient_id` is derived as `montgomery_XXXX` (the 4-digit case identifier). Assumption: one PA X-ray per patient ID as documented by NLM.
- **Shenzhen (`CHNCXR_XXXX_Y.png`)**: `patient_id` is derived as `shenzhen_XXXX` (the 4-digit case identifier). Assumption: one PA X-ray per patient ID as documented by NLM.
- **TBX11K (`hXXXX.png`, `tXXXX.png`, etc.)**: TBX11K filenames do not encode a verified multi-view patient ID; each image stem is treated as a unique `patient_id` (`tbx11k_<stem>`). This limitation is noted because patient-level leakage cannot be ruled out without external metadata.
