# NeuroScan AI 

**Explainable brain MRI tumour segmentation and classification — research implementation and Streamlit demo**

<p align="center">
  <img src="neuroscan_v3_artifacts/neuroscan_v3_artifacts/xai/unified_glioma.png" alt="NeuroScan AI unified explanation example for glioma" width="100%">
</p>

<p align="center">
  <strong>Research & demonstration use only · Not a medical device · Not for clinical decision-making</strong>
</p>

<p align="center">
  <a href="https://neuroscan-ai-joy.streamlit.app/"><strong>🚀 Open the Live Streamlit Demo</strong></a>
  &nbsp;·&nbsp;
  <a href="https://github.com/joyghatak/Neuroscan-AI/blob/main/NeuroScan_V3.ipynb">Research Notebook</a>
</p>

NeuroScan AI is an experimental computer-vision project that combines brain-region preprocessing, Attention U-Net segmentation, EfficientNet-B0 classification, uncertainty estimation, test-time augmentation (TTA), Grad-CAM visualisation, and PDF report generation in a Streamlit application.

The repository contains the research notebook, an inference package, the Streamlit interface, model checkpoints, evaluation artefacts, and Windows launch scripts.

---

## Contents

- [Project at a glance](#project-at-a-glance)
- [Capabilities](#capabilities)
- [System architecture](#system-architecture)
- [Model and evaluation results](#model-and-evaluation-results)
- [Visual results](#visual-results)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Model artefacts](#model-artefacts)
- [Run the application](#run-the-application)
- [Inference behaviour](#inference-behaviour)
- [Reproducing the research workflow](#reproducing-the-research-workflow)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Dataset and attribution](#dataset-and-attribution)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## Project at a glance

| Item | Implementation |
|---|---|
| Project version | NeuroScan AI v3.0 |
| Input | A single 2D brain MRI image |
| Input resolution | 224 × 224 |
| Segmentation | Attention U-Net |
| Classification | EfficientNet-B0 |
| Classes | Glioma, meningioma, no tumour, pituitary |
| Uncertainty | Monte Carlo (MC) Dropout |
| Test-time augmentation | Deterministic 10-transform bank |
| Explainability | Grad-CAM and segmentation/ROI visualisations |
| Interface | Streamlit |
| PDF generation | ReportLab |
| Dataset | BRISC2025 |
| Main research notebook | `NeuroScan_V3.ipynb` |

## Capabilities

The current codebase implements the following:

- **Brain-region preprocessing:** Otsu thresholding, morphological operations, largest external contour selection, cropping, and resizing.
- **Tumour segmentation:** Attention U-Net produces a tumour probability map.
- **Four-class classification:** EfficientNet-B0 predicts one of the four configured classes.
- **ROI analysis:** A segmentation-derived region of interest is extracted for visual inspection and the ROI-guided comparison experiment.
- **Uncertainty estimation:** MC Dropout runs with BatchNorm layers kept in evaluation mode.
- **Test-time augmentation:** A deterministic bank of geometric transforms produces an additional prediction signal.
- **Ensemble inference:** Validation-selected fusion of MC Dropout and TTA probabilities.
- **Explainability:** Grad-CAM, segmentation probability maps, ROI overlays, and combined visual panels.
- **Research PDF reports:** ReportLab generates a report containing model outputs, visualisations, and a research-use disclaimer.
- **Interactive demo:** Streamlit provides Dashboard, Analyze MRI, Explainability, Performance, Technical, and About tabs.

## System architecture

```text
                 Single 2D Brain MRI
                         |
                         v
             Brain crop and preprocessing
           Otsu + morphology + resize 224²
                         |
             +-----------+------------+
             |                        |
             v                        v
      Attention U-Net            EfficientNet-B0
      tumour segmentation        full-image classifier
             |                        |
             v                 +------+------+
       Probability map         |             |
       and ROI extraction      v             v
                          MC Dropout       TTA bank
                          30 passes       10 transforms
                              |             |
                              +------+------+
                                     |
                                     v
                          Fitted probability fusion
                         0.75 × MC + 0.25 × TTA
                                     |
                  +------------------+------------------+
                  |                  |                  |
                  v                  v                  v
              Prediction          Grad-CAM         PDF report
              and scores       and overlays       (ReportLab)
                  |                  |                  |
                  +------------------+------------------+
                                     |
                                     v
                              Streamlit results
```

The deployed classifier is the **full-image EfficientNet-B0 arm**. The ROI-guided arm is retained in the research artefacts for comparison; it is not the selected deployment arm.

### Model components

| Component | Repository implementation |
|---|---|
| Attention U-Net | `neuroscan/models.py` — five-level encoder, attention-gated skip connections, one-channel logits head |
| EfficientNet-B0 classifier | `neuroscan/models.py` — torchvision EfficientNet-B0 with a custom classification head |
| Preprocessing | `neuroscan/preprocessing.py` |
| Inference, MC Dropout, TTA, fusion, ROI | `neuroscan/inference.py` |
| Grad-CAM and visualisation | `neuroscan/explainability.py` |
| PDF generation | `neuroscan/reporting.py` |
| Checkpoint and artefact loading | `neuroscan/utils.py` |

## Model and evaluation results

The following values are taken from the committed run summary and comparison JSON files under `neuroscan_v3_artifacts/neuroscan_v3_artifacts/metrics/`. They describe this project's BRISC2025 experiment, not expected performance on other datasets or in clinical settings.

### Dataset split

| Split | Images |
|---|---:|
| Training | 4,211 |
| Validation | 744 |
| Held-out test | 995 |
| **Total retained after deduplication** | **5,950** |

The run metadata records 6,000 scanned images, 50 duplicates removed, and 5,950 retained images.

### Classification — held-out test set

| Configuration | Accuracy | Macro F1 | Cohen's κ |
|---|---:|---:|---:|
| Full-image, single pass | 98.59% | 98.62% | 0.9808 |
| ROI-guided, single pass | 97.49% | 97.56% | 0.9657 |
| **Full-image deployed ensemble** | **98.79%** | **98.84%** | **0.9835** |

The ensemble uses the following validation-selected weights:

| Signal | Weight |
|---|---:|
| Standard single-pass prediction | 0.00 |
| MC Dropout mean probability | 0.75 |
| TTA mean probability | 0.25 |

The committed comparison metadata reports a paired McNemar exact-test p-value of 0.0433 for the full-image versus ROI-guided single-pass comparison. This is a result from the recorded experiment and should be interpreted in the context of its dataset and evaluation design.

### Segmentation — Attention U-Net

| Metric | Validation | Held-out test |
|---|---:|---:|
| Dice | 0.8493 | 0.8400 |
| IoU | 0.7884 | 0.7756 |

The segmentation model was trained using annotated masks, as recorded in the run metadata.

## Visual results

The repository includes experiment figures and generated explanation panels. These are model/evaluation artefacts, not screenshots of the Streamlit interface.

### Unified explanation example

![Unified Grad-CAM, segmentation, ROI and probability panel](neuroscan_v3_artifacts/neuroscan_v3_artifacts/xai/unified_glioma.png)

### Test-set evaluation panels

![Held-out test evaluation panels](neuroscan_v3_artifacts/neuroscan_v3_artifacts/figures/test_panels.png)

### Controlled classifier comparison

![Full-image and ROI-guided comparison](neuroscan_v3_artifacts/neuroscan_v3_artifacts/figures/arm_comparison.png)

### Training curves

![Classifier training curves](neuroscan_v3_artifacts/neuroscan_v3_artifacts/figures/arm_curves.png)

![Segmentation training curves](neuroscan_v3_artifacts/neuroscan_v3_artifacts/figures/segmentation_curves.png)

## Repository structure

The paths below reflect the current `main` branch. Note that the artefact directory is nested one level deeper than its top-level folder name.

```text
Neuroscan-AI/
├── NeuroScan_V3.ipynb
├── app.py
├── requirements.txt
├── run_demo.bat
├── run_demo.ps1
├── .gitignore
├── README.md
│
├── neuroscan/
│   ├── __init__.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── inference.py
│   ├── explainability.py
│   ├── reporting.py
│   └── utils.py
│
└── neuroscan_v3_artifacts/
    └── neuroscan_v3_artifacts/
        ├── README.md
        ├── manifest.json
        ├── checkpoints/
        │   ├── segmenter.pt
        │   ├── classifier_full_image.pt
        │   ├── classifier_roi_guided.pt
        │   └── staged training checkpoints
        ├── metrics/
        │   ├── run_summary.json
        │   ├── comparison.json
        │   ├── segmentation.json
        │   └── roi_boxes.json
        ├── figures/
        │   ├── arm_comparison.png
        │   ├── arm_curves.png
        │   ├── segmentation_curves.png
        │   └── test_panels.png
        ├── xai/
        │   └── unified explanation panels
        └── reports/
            └── sample PDF reports
```

## Requirements

- Python 3.10 or newer is recommended.
- PyTorch and torchvision compatible with your operating system and CPU/CUDA environment.
- Dependencies listed in `requirements.txt`.
- The two runtime checkpoint files:
  - `checkpoints/segmenter.pt`
  - `checkpoints/classifier_full_image.pt`

A CUDA-capable NVIDIA GPU is optional. The utility code selects CUDA when available and otherwise falls back to CPU. CPU inference may be considerably slower, particularly with MC Dropout and TTA enabled.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/joyghatak/Neuroscan-AI.git
cd Neuroscan-AI
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch

Install a PyTorch/torchvision build that matches your machine. Use the official selector rather than assuming one CUDA version:

[PyTorch — Get Started](https://pytorch.org/get-started/locally/)

### 4. Install project dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you installed a specific CUDA-enabled PyTorch build in the previous step, check that the versions reported by `python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)` remain compatible after dependency installation.

## Model artefacts

The required checkpoints are already tracked in the repository under:

```text
neuroscan_v3_artifacts/neuroscan_v3_artifacts/checkpoints/
```

The application searches for the artefact directory automatically. The current repository layout is supported by the second candidate path in `neuroscan/utils.py`.

To specify the directory explicitly:

**Windows PowerShell**

```powershell
$env:NEUROSCAN_ARTIFACT_DIR = (Resolve-Path ".\neuroscan_v3_artifacts\neuroscan_v3_artifacts").Path
```

**Linux / macOS**

```bash
export NEUROSCAN_ARTIFACT_DIR="$PWD/neuroscan_v3_artifacts/neuroscan_v3_artifacts"
```

The application requires the segmenter and full-image classifier checkpoints. Other committed checkpoints and metric/visualisation files support the research comparison and display panels.

## Run the application

From the repository root, with the virtual environment activated:

```bash
streamlit run app.py
```

Open the local address printed by Streamlit (normally [http://localhost:8501](http://localhost:8501)).

### Windows launch scripts

You can also start the app using:

- Command Prompt: `run_demo.bat`
- PowerShell: `./run_demo.ps1`

The scripts change to the repository directory, activate `.venv` if present, and run Streamlit. They do not install dependencies automatically.

## Inference behaviour

### Standard analysis

The default configuration in the inference module uses:

- 30 MC Dropout samples.
- 10 deterministic TTA transforms.
- BatchNorm layers remain in evaluation mode during MC Dropout.
- Ensemble weights of 0.75 for MC Dropout and 0.25 for TTA.

### Fast Demo Mode

The Streamlit sidebar includes a Fast Demo Mode option. The app reduces the inference sampling to 10 MC Dropout passes and 5 TTA transforms. This is intended to shorten demo time; fewer samples can make the uncertainty estimate less stable.

### Input format

The upload widget accepts common 2D image formats: JPG/JPEG, PNG, BMP, and TIFF. The application processes one image at a time and resizes the extracted brain crop to 224 × 224.

### Optional mobile demonstration

A local Streamlit session can be exposed temporarily using a tunnelling service such as ngrok. This is not required for local use. Do not expose identifiable patient information or real patient scans through a public tunnel.

## Reproducing the research workflow

The research notebook is `NeuroScan_V3.ipynb`. The artefact README and manifest record the experiment configuration and outputs.

For a reproduction attempt:

1. Obtain the BRISC2025 dataset from its official hosting page and follow its terms.
2. Use a compatible Python, PyTorch, and torchvision environment.
3. Open `NeuroScan_V3.ipynb` in Jupyter or Google Colab.
4. Review the configuration and data paths before running cells.
5. Execute the notebook in order and preserve the generated checkpoints, metrics, and figures.
6. Compare new results with the committed run metadata; do not assume identical results across hardware, library versions, or data preparation environments.

The committed run metadata records seed 42 and deterministic cuDNN settings. Reproducibility can still depend on software versions, hardware, and the dataset copy.

## Limitations and responsible use

### Important interpretation note

The interface also displays a **class-associated category** (currently mapped as Glioma → HIGH, Meningioma → MEDIUM, Pituitary → MEDIUM, and No Tumour → LOW). This is a fixed presentation mapping in the application, **not a learned risk model, a calibrated probability of clinical harm, or a validated clinical risk assessment**. It must not be interpreted as patient prognosis, urgency, or treatment guidance. The class probability and MC Dropout dispersion are model outputs for research inspection only.

- **Not a diagnostic system:** this project is an experimental research/demo implementation. It is not a validated medical device and must not be used to diagnose, triage, or guide treatment.
- **Single-slice input:** the current app analyses one 2D MRI image at a time; it does not interpret a complete volumetric MRI study or patient history.
- **Dataset generalisation:** the reported results are from the BRISC2025 experiment. Performance on external hospitals, scanners, acquisition protocols, and populations has not been established by these results.
- **Segmentation dependence:** ROI visualisations and ROI-guided experiments depend on segmentation quality. The recorded run metadata reports ROI fallback handling for 1,800 of 5,950 images (about 30.3%); inspect the experiment design and fallback behaviour when interpreting ROI results.
- **Visual explanations are not proof:** Grad-CAM highlights model-associated regions but does not establish causal reasoning or clinical correctness.
- **Uncertainty is not a guarantee:** MC Dropout and TTA provide model-based uncertainty/consistency signals, not calibrated clinical confidence.
- **Environment sensitivity:** checkpoint loading, preprocessing, and inference depend on compatible library versions and matching model definitions.
- **Data privacy:** use only synthetic, public, or properly de-identified images for demonstrations. Follow applicable dataset terms and privacy requirements.

Always refer clinical questions to qualified healthcare professionals and appropriate radiology workflows.

## Dataset and attribution

This project records the **BRISC2025** dataset as its training and evaluation source:

- Dataset: [BRISC2025 on Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025)
- The committed run metadata records 4,211 training, 744 validation, and 995 held-out test images after deduplication.

Please follow the dataset authors' terms, licence, and citation requirements. Dataset access and redistribution are governed by the dataset provider, not by this repository.

## Troubleshooting

### The app says model checkpoints are missing

Confirm that these files exist:

```text
neuroscan_v3_artifacts/neuroscan_v3_artifacts/checkpoints/segmenter.pt
neuroscan_v3_artifacts/neuroscan_v3_artifacts/checkpoints/classifier_full_image.pt
```

If you moved the folder, set `NEUROSCAN_ARTIFACT_DIR` to the directory that directly contains the `checkpoints` folder.

### PyTorch cannot use CUDA

Check the installed PyTorch build and driver compatibility:

```bash
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda)"
```

Reinstall the correct build using the official PyTorch installation selector if needed.

### The application is slow

MC Dropout and TTA run repeated model inferences. Try Fast Demo Mode or run on a supported CUDA GPU. CPU execution is supported by the code but may take substantially longer.

### Streamlit command is not found

Activate the virtual environment and reinstall the requirements:

```bash
python -m pip install -r requirements.txt
```

## License

No top-level project licence file was present in the inspected repository when this README was prepared. Add a `LICENSE` file and update this section once the intended licence and permissions for the code, model weights, and bundled artefacts have been confirmed.
