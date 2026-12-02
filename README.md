# Arabic Named Entity Recognition: A Comparative Study

## 📝 Project Overview
This repository contains the code, data processing scripts, and results for the Arabic Named Entity Recognition (NER) project, developed for AIS-411, Natural Language Processing. 

Following the course guidelines for Phase 1 and Phase 2, this project is structured as a **Comparative Study**. Our goal is to identify Persons (`PER`), Organizations (`ORG`), and Locations (`LOC`) in Arabic text using the WikiANN dataset. To fulfill the requirement that each team member implements a distinct approach, we compare classical machine learning methods against multilingual and Arabic-specific Transformer architectures.

**Phase 1 is complete:** all four approaches (CRF, mBERT, AraBERT, MARBERT) have canonical metrics, predictions, reports, and analysis. Start with the [project guide](docs/PROJECT_GUIDE.md) and [model guide](docs/MODELS.md).

> **Planning & conventions:** see [`ROADMAP.md`](ROADMAP.md) for the authoritative
> directory structure, shared interfaces, evaluation schema, and the issue breakdown
> each member is responsible for. All work must follow that Canonical Contract.

## 📊 Dataset
*   **Source:** `unimelb-nlp/wikiann` (Hugging Face Datasets) - Arabic (`ar`)
*   **Splits:** 20,000 train, 10,000 validation, 10,000 test sequences.
*   **Labels (BIO Tagging):** 
    *   `B-PER`, `I-PER` (Person)
    *   `B-ORG`, `I-ORG` (Organization)
    *   `B-LOC`, `I-LOC` (Location)
    *   `O` (Outside)

## 👥 Team Members & Assigned Approaches
To satisfy the Phase 1 requirement that *each team member implements one approach*, our comparative study is divided as follows:

*   **Member 1 — Project Manager:** Data Preprocessing, EDA & **Classical Approach** (Conditional Random Fields / CRF) — [@Darth-218](https://github.com/Darth-218)
*   **Member 2:** **Multilingual Transformer** (mBERT) — Jannah Ashraf ([@jannahashraf](https://github.com/jannahashraf))
*   **Member 3:** **Arabic-Specific Transformer** (AraBERT) — Omar Hesham ([@OmarHesham2356](https://github.com/OmarHesham2356))
*   **Member 4:** **Advanced Arabic Transformer** (MARBERT) — Ahmed Maboud ([@ahmedmaboud](https://github.com/ahmedmaboud))

## 📂 Repository Structure
The full canonical layout is defined in [`ROADMAP.md` §2.1](ROADMAP.md#21-canonical-repository-structure).
Full documentation: [project guide](docs/PROJECT_GUIDE.md) and
[model guide](docs/MODELS.md).

Summary:
```text
├── data/                    # Dataset loader + EDA (Member 1)
├── docs/                    # Project and per-model documentation
├── src/
│   ├── common/              # Labels, seeding, logging (shared source of truth)
│   ├── data_utils.py        # Tokenization + sub-word label alignment
│   ├── evaluate.py          # seqeval metrics + per-class report
│   ├── results.py           # Unified metrics writer + README table
│   ├── compare.py           # Cross-model comparison
│   ├── approach_1_crf/      # Classical ML (Member 1)
│   ├── approach_2_mbert/    # Multilingual transformer (Member 2)
│   ├── approach_3_arabert/  # Arabic transformer (Member 3)
│   └── approach_4_marbert/  # Advanced Arabic transformer (Member 4)
├── configs/                 # One YAML per approach
├── results/                 # metrics/, predictions/, plots/
├── reports/                 # eda/, analysis/, phase1/, phase2/
├── tests/                   # Unit tests for shared modules
├── requirements.txt
├── ROADMAP.md               # Canonical contract + issue breakdown
└── README.md
```

## 🚀 Setup & Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/Darth-218/Arabic-NER.git
   cd Arabic-NER
   ```

2. Create a virtual environment and install dependencies.

   On Linux, the repo ships a pinned Nix shell (Python 3.13 plus the runtime
   libraries `torch` needs). This is the recommended setup:
   ```bash
   nix-shell
   python -m venv .venv
   source .venv/bin/activate
   make install-gpu      # or: make install-cpu
   ```

   Without Nix:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   make install-data           # datasets/pandas/pyarrow first
   make install-gpu            # or: make install-cpu
   ```

3. Load and cache the dataset (git-ignored under `data/raw/`):
   ```bash
   make data
   ```
   Inside `nix-shell`, Hugging Face caches are redirected to
   `data/raw/hf/` through `HF_HOME`, `HF_HUB_CACHE`, and `HF_DATASETS_CACHE`.

## 💻 Usage

All models share the same Makefile interface. `MODEL` is one of
`crf`, `mbert`, `arabert`, `marbert`:
```bash
make train MODEL=crf        # train; writes under results/models/crf/
make predict MODEL=crf      # writes results/predictions/crf_test.jsonl
make evaluate MODEL=crf     # writes results/metrics/crf.json
make compare                # regenerate the README results table
```

Full pipeline from a fresh clone:
```bash
make data
make test
make baseline
make train MODEL=crf  && make predict MODEL=crf  && make evaluate MODEL=crf
make train MODEL=mbert && make predict MODEL=mbert && make evaluate MODEL=mbert
# repeat for arabert and marbert
make compare
make analysis && make significance && make plots
```

Optional validation-only hyperparameter searches (the final configs in
`configs/` are already the selected winners):
```bash
make hparam MODEL=arabert
make hparam MODEL=marbert
```

CRF needs no GPU. Transformer commands expect CUDA unless run with
`make install-cpu`; `--config configs/<model>.yaml` is passed automatically.
Per-model commands, hardware notes, and error analyses are in
[`reports/phase1/`](reports/phase1/).

## 📈 Comparative Results (Phase 1)

Canonical entity-level seqeval micro scores on the 10,000-sentence test split.
All four approaches are complete. Values are generated from
`results/metrics/*.json` by `make compare`; do not hand-edit them.

| Approach | Model | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| Classical | CRF | 0.8509 | 0.7771 | 0.8123 |
| Multilingual | mBERT | 0.8745 | 0.8875 | 0.8809 |
| Arabic Transformer | AraBERT | 0.9093 | 0.9192 | 0.9142 |
| Advanced Arabic | MARBERT | 0.8889 | 0.8960 | 0.8924 |

The all-O baseline scores 0.0000 on all three metrics.

The consolidated write-up, per-entity breakdowns, error analysis, and bootstrap
confidence intervals are in [`reports/phase1/report.md`](reports/phase1/report.md).

## 🧾 Artifacts and Hardware

| Artifact | Location |
| :--- | :--- |
| Test / validation metrics | `results/metrics/<model>.json`, `<model>_validation.json` |
| Predictions (original tokens) | `results/predictions/<model>_{test,validation}.jsonl` |
| Trained CRF | `results/models/crf/model.joblib`, `crf_config.json`, `gazetteer.json` |
| Transformer checkpoints | `results/models/<model>/` (git-ignored) |
| Reports and figures | `reports/`, `results/plots/` |

- **CRF:** CPU only; training and prediction are minutes on a laptop CPU.
- **Transformers:** a GPU is strongly recommended but CPU is supported. The
  AraBERT retrain takes ~16 minutes on a 4 GB RTX 3050 (5,000 optimizer steps);
  the optional validation search is ~67 minutes for 5 trials. mBERT's canonical
  run took ~5.3 hours on Apple MPS; MARBERT artifacts were produced on member
  hardware.
- **Tests:** `make test` runs the offline unit suite (157 tests); data-dependent
  scripts need `make data` first.

## ⚠️ Known Limitations and Caveats

- The official WikiANN splits contain **1,454 exact test↔train duplicate
  groups** (4,872 sequence pairs). Scores are therefore comparative, not a clean
  unseen-test estimate; a de-duplicated robustness check is planned.
- Evaluation uses strict exact span matching; a one-token boundary shift counts
  as an error.
- Each transformer was trained with one seed; seed variance is not measured.
- The CRF is a classical floor, not a transformer competitor.
- mBERT's hyperparameter search was intentionally skipped; its score is the
  shipped default configuration, not a validation-selected retrain.
- Metrics must come from `src/evaluate.py`; hand-edited table values are not
  accepted.
