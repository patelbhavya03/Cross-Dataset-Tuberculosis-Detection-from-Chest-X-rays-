# 🫁 Cross-Dataset Tuberculosis Detection from Chest X-rays

> **End-to-end TB screening & explainability pipeline that measures cross-hospital generalization failure, proves shortcut learning quantitatively, mitigates artifacts with U-Net lung cropping + CLAHE, and ships in a FastAPI + SQLite + glassmorphism web app.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Scan_Logs-003B57?style=for-the-badge&logo=sqlite&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Research_Demo-orange?style=for-the-badge)

> ⚠️ **Medical Disclaimer:** *This tool is a research demo and is **not** a medical diagnosis. Please consult a qualified doctor.*

---

## ✨ Live Demo & Screenshots

| Screening UI (Dark Mode + Grad-CAM) | Results Dashboard (Light Mode) |
|---|---|
| ![Screen Result Dark](docs/screenshots/screen_result_desktop.png) | ![Results Light](docs/screenshots/results_desktop_light.png) |

| Results Dashboard (Dark Mode) | Mobile View (375px, Zero Overflow) |
|---|---|
| ![Results Dark](docs/screenshots/results_desktop_dark.png) | ![Learn Mobile Dark](docs/screenshots/learn_mobile_dark.png) |

📄 **Included Documents:**
- 📑 **[IEEE Format Research Paper (PDF)](docs/IEEE_TB_Detection_Paper.pdf)** — Two-column conference paper with vector architecture diagram, equations, real tables & figures.
- 🎯 **[Interview Guide (PDF)](docs/TB_Detection_Interview_Guide.pdf)** — First-person Q&A, pitch, and deep dives with verified metrics.

---

## 🌍 The Problem

Most TB chest X-ray classifiers report **90%+ accuracy** on a random split from the same hospital — then **fail dramatically** on X-rays from another hospital or scanner.

India carries roughly **one quarter of global TB cases** (WHO estimates), making **real-world cross-hospital generalization** far more important than inflated in-domain scores. This project:
1. 📉 **Measures** the hospital-to-hospital generalization gap and threshold shift.
2. 🔍 **Diagnoses** *why* it happens (shortcut learning from borders, black margins & exposure shift).
3. 🛠️ **Mitigates** artifacts using **U-Net lung cropping + CLAHE** and multi-hospital training.
4. 🚀 **Deploys** the model in a clean, responsive **FastAPI + SQLite + glassmorphism** web app with **Grad-CAM** and **OOD detection**.

---

## 🏆 Key Findings (100% Real Results from `results/`)

- 📉 **Cross-hospital collapse:** A baseline `resnet18` trained on Shenzhen achieves **0.907 AUROC** in-domain (`n=100`), but drops to **0.685 (−0.222)** on Montgomery (`n=21`). Montgomery → Shenzhen drops **0.806 → 0.600 (−0.206)**, and operating thresholds shift by **+0.197**, collapsing specificity from **0.959 → 0.417**.
- 🕵️ **Shortcut learning proven 3 ways:**
  - A simple logistic regression identifies the source hospital with **100% accuracy using only the outer 15% border** (center 70% blacked out).
  - With the center 70% blacked out, Shenzhen `resnet18` still retains **0.894 AUROC** (vs. `0.907` full).
  - Grad-CAM assigns **76.5% mean activation energy outside manual lung masks** (up to **99%** on a pure-black bottom border in `montgomery_0028`).
- 🛠️ **Mitigation impact:** U-Net lung cropping (`800/800` cropped, **0 fallbacks**) + CLAHE improved **calibration (ECE) on all 4/4 matrix cells** (up to **−42% ECE** on Montgomery → Shenzhen) and raised cross-hospital specificity by **+12.3 pp to +25.0 pp**.
- 🎯 **Combined multi-hospital model (Active Deployed):** Training lung-cropped `resnet18` on both hospitals combined (`train=559`, `val=120`, `test=121`, zero test leakage) achieved **86.8% accuracy, 95.8% precision, 76.7% recall, 85.2% F1, and 0.893 AUROC**!

---

## 📊 Experimental Results

### 1️⃣ Active Combined Model (`resnet18_combined_cropped`, `thr=0.6532` chosen on val)
*Source: [`results/combined_model_results.json`](results/combined_model_results.json)*

| Held-Out Test Set | `n_test` | Accuracy | Precision | Recall | F1 Score | AUROC | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **🌟 Overall Combined (MC + SZ)** | **121** | **86.8%** | **95.8%** | **76.7%** | **85.2%** | **0.893** | 0.116 |
| Shenzhen test | 100 | **88.0%** | 95.4% | 80.4% | 87.2% | **0.912** | 0.113 |
| Montgomery test | 21 | **81.0%** | 100.0% | 55.6% | 71.4% | 0.759 | 0.153 |

### 2️⃣ Baseline Cross-Dataset Matrix (`resnet18`, `seed=42`, patient-level splits)
*Source: [`results/cross_dataset_results.json`](results/cross_dataset_results.json)*

| Train → Test | Type | `n_test` | AUROC (95% CI) | Sensitivity | Specificity | ECE |
|---|---|---:|---:|---:|---:|---:|
| Montgomery → Montgomery | Within | 21 | **0.806** `[0.589, 1.000]` | 0.667 | 0.750 | 0.047 |
| Montgomery → Shenzhen | Cross | 100 | **0.600** `[0.489, 0.715]` | 0.863 | **0.265** | 0.060 |
| Shenzhen → Shenzhen | Within | 100 | **0.907** `[0.828, 0.966]` | 0.824 | 0.959 | 0.146 |
| Shenzhen → Montgomery | Cross | 21 | **0.685** `[0.413, 0.911]` | 0.778 | **0.417** | **0.239** |

### 3️⃣ Before vs. After Mitigation (Single-Hospital, Identical Splits & Seed)
*Source: [`results/before_after_comparison.json`](results/before_after_comparison.json)*

| Train → Test | AUROC Before | AUROC After | Δ AUROC | Specificity Before → After | ECE Before → After |
|---|---:|---:|---:|---|---|
| Montgomery → Montgomery | 0.806 | 0.574 | −0.232 | 0.750 → 0.667 | **0.047 → 0.037** |
| Montgomery → Shenzhen | 0.600 | **0.618** | **+0.018** | **0.265 → 0.388** | **0.060 → 0.035** |
| Shenzhen → Montgomery | 0.685 | 0.657 | −0.028 | **0.417 → 0.667** | **0.239 → 0.233** |
| Shenzhen → Shenzhen | 0.907 | 0.866 | −0.040 | 0.959 → 0.898 | **0.146 → 0.142** |

---

## 🏗️ System Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline: ML Pipeline (Python + PyTorch)"]
    D["Datasets<br/>Montgomery (138)<br/>Shenzhen (662)"] --> S["Patient-Level<br/>Stratified Splits"]
    S --> U["U-Net Lung Crop<br/>+ CLAHE + Aug"]
    U --> T["timm ResNet-18<br/>+ MLflow"]
    T --> E["Cross-Dataset Matrix,<br/>Shortcuts & CIs"]
  end

  E --> A["Saved Artifacts<br/>.pt · ood_stats.json · results/*.json"]

  subgraph Online["Online: Web App (Single Python Process)"]
    B["Glassmorphism UI<br/>HTML/CSS/JS · Lucide<br/>Chart.js · Dark/Light"] <--> F["FastAPI Backend<br/>/predict · /api/results<br/>/api/logs · /health"]
    F --> I["Lifespan Model Load<br/>Grad-CAM + OOD Score"]
    F <--> DB["SQLite Database<br/>artifacts/scan_logs.db"]
  end

  A --> I
  A --> F
```

---

## 🧰 Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.11+ |
| **Package / Env** | `uv`, `pyproject.toml`, `uv.lock` |
| **Deep Learning** | PyTorch 2.5.1, torchvision, `timm` 1.0.11 |
| **Segmentation** | `segmentation-models-pytorch` 0.4.0 (U-Net) |
| **Image Processing** | OpenCV, Pillow, Albumentations 1.4.15 |
| **Explainability** | `grad-cam` 1.5.4 (Grad-CAM overlays & outside-lung metrics) |
| **Metrics & Tracking** | scikit-learn, SciPy, NumPy, pandas, MLflow (local) |
| **Backend & DB** | FastAPI, Uvicorn, Pydantic v2, Jinja2, **SQLite** (`sqlite3`) |
| **Frontend** | HTML5, CSS3 (Glassmorphism), Vanilla JS, Lucide Icons, Chart.js *(zero TypeScript, zero Node!)* |
| **Testing & Quality** | `pytest`, `pytest-cov`, `httpx`/TestClient, Playwright, `ruff`, `pre-commit` |

---

## 📁 Project Structure

```text
├── configs/                 # YAML configs (default, train, smoke, eval)
├── data/                    # (gitignored) raw/, processed/, manifests/ + data/README.md
├── artifacts/               # (gitignored) checkpoints, ood_stats.json, scan_logs.db
├── results/                 # Committed JSON/CSV experiment outputs (source of truth)
├── docs/
│   ├── screenshots/         # Responsive light & dark UI screenshots
│   ├── IEEE_TB_Detection_Paper.pdf
│   ├── TB_Detection_Interview_Guide.pdf
│   ├── INTERVIEW_GUIDE.md
│   └── *.png                # EDA, Grad-CAM, shortcut probes & segmentation plots
├── src/tbxray/
│   ├── data/                # download, manifest, eda, transforms, dataset, splits, cache
│   ├── models/              # factory, losses, checkpoint, train, train_combined
│   ├── eval/                # metrics, plots, cross_dataset, mitigation, dashboard metrics
│   ├── explain/             # gradcam, shortcut-learning probes
│   ├── segmentation/        # U-Net lung segmentation & bounding-box cropping
│   └── inference/           # predictor & diagonal-Mahalanobis OOD detector
├── backend/
│   ├── main.py              # FastAPI app (lifespan loads model once)
│   ├── scan_log.py          # Persistent SQLite scan log store
│   ├── schemas.py           # Pydantic v2 schemas
│   └── routes/              # predict.py, results.py, pages.py
├── frontend/
│   ├── templates/           # base, screen, dashboard, results, learn
│   └── static/              # css/style.css, js/{theme,transitions,app,charts,dashboard}.js
└── tests/                   # Unit, integration, API, SQLite & Playwright UI tests
```

---

## 🚀 Quickstart

### 1. Clone & install dependencies
```bash
git clone https://github.com/patelbhavya03/Cross-Dataset-Tuberculosis-Detection-from-Chest-X-rays-.git
cd Cross-Dataset-Tuberculosis-Detection-from-Chest-X-rays-
uv sync --extra dev
```

### 2. Download datasets & prepare splits *(optional for running tests)*
```bash
uv run python -m tbxray.data.download --dataset montgomery
uv run python -m tbxray.data.download --dataset shenzhen
uv run python -m tbxray.data.manifest
uv run python -m tbxray.data.splits
uv run python -m tbxray.data.prepare_cache --image-size 224
```
*(Manual download instructions for TBX11K are in [`data/README.md`](data/README.md).)*

### 3. Run the web app locally
```bash
make serve
# Open http://127.0.0.1:8000
```
*(Without trained `.pt` weights in `artifacts/`, the server safely falls back to an untrained `resnet18` so the UI and API smoke tests still run.)*

### 4. Run tests & linting
```bash
make lint
make test
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, active model version, single-load count & disclaimer |
| `POST` | `/predict` | Accepts PNG/JPEG (≤10 MB), returns TB probability, Grad-CAM base64 PNG, OOD score/flag, latency & disclaimer; logs metadata to SQLite |
| `GET` | `/api/results` | Serves JSON results for matrix, shortcuts, mitigation & dashboard metrics |
| `GET` | `/api/logs` | Returns recent metadata-only scan logs from SQLite (newest first) |
| `DELETE` | `/api/logs` | Clears stored scan history logs |
| `GET` | `/`, `/dashboard`, `/results`, `/learn` | Jinja2 server-rendered UI pages |

**Example `POST /predict`:**
```bash
curl -X POST -F "file=@sample_xray.png;type=image/png" http://127.0.0.1:8000/predict
```

---

## 🔁 Reproducibility

- Random seeds fixed (`seed=42`) across Python, NumPy, and PyTorch.
- Transitive pins locked cleanly in `uv.lock` (including `albucore==0.0.16`, `segmentation-models-pytorch==0.4.0`, `huggingface-hub==0.26.2`).
- Every metric in this README traces directly to JSON/CSV files in [`results/`](results/).

---

## ⚠️ Limitations & Ethics

- **Not a diagnostic tool** — no prospective clinical validation, no radiologist review.
- **Small datasets** — Montgomery has only `138` images (`21` test), reflected in wide 95% confidence intervals.
- **No Indian-hospital data yet** — training uses public US (Montgomery) and Chinese (Shenzhen) radiographs.
- **Binary labels only** — does not classify TB severity or distinguish mimics like pneumonia/effusion.

## 🔮 Future Work

- 🏥 Evaluate on external Indian hospital datasets (e.g., IN-CXR).
- 🧠 Fine-tune chest-X-ray-pretrained backbones (**DenseNet-121 / TorchXRayVision / BiomedCLIP**) on GPU.
- ⚖️ Add domain-adversarial training (DANN) and per-site temperature scaling calibration.
- 🐳 Add Dockerfile & GitHub Actions CI for one-click deployment on Hugging Face Spaces.

---

## 📚 Datasets & Citations

- **Montgomery County & Shenzhen CXR Sets (NLM/NIH):** Jaeger, S., Candemir, S., Antani, S., Wáng, Y. J., Lu, P. X., & Thoma, G. (2014). *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases.* Quantitative Imaging in Medicine and Surgery, 4(6), 475–477.
- **TBX11K (CC BY 4.0):** Liu, Y. et al. (2020). *Rethinking computer-aided tuberculosis diagnosis.* CVPR 2020.
- **Clinical Reference:** World Health Organization (WHO) *Target Product Profiles for TB Triage Tests* (≥90% sensitivity, ≥70% specificity) & *Global Tuberculosis Report*; India's *National TB Elimination Programme (NTEP)*.

---

## 📄 License

Distributed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

Made with ❤️ by **Bhavya Patel**
