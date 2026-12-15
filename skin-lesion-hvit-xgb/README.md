# Skin Lesion Classification with a Heterogeneous Vision-Transformer Ensemble and XGBoost

CS-878 Deep Learning (NUST, Fall 2026) group project - Mehjabeen Kazmi, Hena Naeem, Asna Riaz.

We fine-tune three Vision Transformers that differ in architecture and pre-training objective
(**ViT-B/16** supervised, **Swin-B** hierarchical/shifted windows, **BEiT-B** masked-image-modelling),
fuse their penultimate-layer embeddings, and classify with **XGBoost**. The study is built around a
testable hypothesis rather than a single number:

> Backbones with different pre-training paradigms produce complementary embeddings, and a boosted-tree
> meta-classifier exploits that complementarity better than voting or neural / linear stackers.

Everything is evaluated on **HAM10000** (7 classes) with a leakage-safe protocol and, optionally, on the
**BCN20000** subset of ISIC 2019 as external validation.

## What makes the evaluation trustworthy

| Issue in many skin-lesion papers | What this repo does |
|---|---|
| Several images per lesion split across train/test | Splits are **grouped by `lesion_id`** and stratified by class (`hvit/data.py`, asserted in tests) |
| Meta-classifier trained on embeddings of images the backbone trained on (overfit features) | Four disjoint roles: `train` (backbones) / `val` (early stopping) / `meta` (XGBoost, LR, MLP, vote weights) / `test` (reporting only) |
| Unfair baselines | LR, MLP and XGBoost get the **same** class weighting and a tuning budget in lesion-grouped CV inside `meta` |
| Single run, no uncertainty | Lesion-level **cluster bootstrap** 95% CIs, paired differences vs. the reference, exact McNemar, multi-seed aggregation |
| Accuracy on imbalanced data | Headline metrics: **macro-F1** and **melanoma recall**, plus per-class tables and confusion matrices |
| No external check | Inference-only validation on BCN20000 (HAM10000 images excluded twice: by `lesion_id` prefix and by image id) |

> **Why not k-fold out-of-fold embeddings?** Fine-tuned models from different folds live in *different*
> embedding spaces, so stacking their embeddings (or averaging test embeddings across folds) mixes
> unaligned coordinates. We therefore use one model per backbone and a held-out `meta` role (blending).
> Repeating the whole pipeline with several seeds (`--seed`) gives the variance estimate instead.
> (This corrects an earlier suggestion of OOF stacking on embeddings.)

## Systems compared (all in `outputs/seed*/internal/metrics.csv`)

`single_vit / single_swin / single_beit / single_effnet` (CNN reference) - `soft_vote` - `weighted_vote` -
`lr_concat` - `mlp_concat` (neural meta-learner) - **`xgb_concat` (proposed)** - `xgb_logits_concat`
(prediction-level fusion) - `xgb_pca_concat` - `xgb_single_*` and `xgb_pair_*` (complementarity ablation).

## Setup (VS Code)

```bash
git clone <your-repo-url> && cd skin-lesion-hvit-xgb
python -m venv .venv
.venv\Scripts\activate            # Windows   |   source .venv/bin/activate   (Linux/macOS)
pip install -r requirements.txt   # for a GPU install torch from https://pytorch.org first
python -m pytest tests -q         # optional: torch-free unit tests
```

A CUDA GPU with >= 12 GB is recommended (T4 / Colab / Kaggle work; use `train.batch_size=16` if memory is short).
First run needs internet to fetch pretrained weights from the Hugging Face hub (via `timm`).
No GPU locally? Use `notebooks/kaggle_colab_run.ipynb` or Kaggle/Colab and run the same scripts.

## Data

1. Kaggle token: kaggle.com -> Settings -> *Create New Token* -> save `kaggle.json` to `~/.kaggle/`
   (Windows: `C:\Users\<you>\.kaggle\`).
2. `python scripts/0_download_data.py` downloads **HAM10000** (`kmader/skin-cancer-mnist-ham10000`) into
   `data/raw/ham10000`. Manual download + extraction there works too.
3. (Optional, external validation) `python scripts/0_download_data.py --external` downloads ISIC 2019
   (`andrewmvd/isic-2019`, large). Check that `ISIC_2019_Training_Metadata.csv` has a `lesion_id` column;
   the script refuses to run otherwise.

## Run the pipeline

One command (PowerShell): `.\scripts\run_all.ps1 -Seed 42 [-External]`  -  (bash) `bash scripts/run_all.sh 42 configs/default.yaml [--external]`

Or step by step:

```bash
python scripts/1_prepare_data.py                 # index + resized image cache
python scripts/2_make_split.py --seed 42         # lesion-grouped split -> data/splits/split_seed42.csv
python scripts/3_train_models.py --model all --seed 42   # vit, swin, beit, effnet (resumable; --force retrains)
python scripts/4_stack.py --seed 42              # fit all systems on `meta`, predict `test`
python scripts/5_evaluate.py --seed 42           # tables, bootstrap CIs, McNemar, figures
python scripts/6_diversity.py --seed 42          # CKA, disagreement, oracle accuracy
python scripts/7_explain.py --seed 42            # TreeSHAP per backbone + attention rollout / Grad-CAM
python scripts/8_external_eval.py --seed 42      # BCN20000 (needs the ISIC 2019 download)
# repeat 2-7 for --seed 43 and 44, then:
python scripts/9_aggregate_seeds.py              # mean +/- std over seeds
```

Any config value can be overridden: `--set train.epochs=10 data.num_workers=0 meta.xgb_search_iter=20`.
On Windows set `data.num_workers=0` if DataLoader workers crash.

## Outputs (`outputs/seed<N>/`)

| Path | Content |
|---|---|
| `internal/summary.md`, `metrics.csv`, `bootstrap_ci.csv` | main results table with 95% CIs |
| `internal/paired_vs_reference.csv`, `mcnemar_vs_reference.csv` | is `xgb_concat` significantly better? |
| `internal/confusion_matrices.png`, `macro_f1_ci.png`, `mel_recall_ci.png`, `per_class_*.csv` | figures / per-class results |
| `diversity/` | CKA matrix + heatmap, pairwise error diversity, oracle accuracy |
| `explain/` | `shap_backbone_share.png`, `saliency_examples.png` |
| `external/` | same tables for BCN20000 |
| `features/`, `checkpoints/`, `tuned_params.json`, `logs/` | embeddings, weights, chosen hyper-parameters, training histories |
| `outputs/aggregate/` | mean +/- std across seeds |

## Smoke test (CPU, minutes, synthetic data - numbers are meaningless)

```bash
python scripts/make_synthetic_data.py
python scripts/1_prepare_data.py --config configs/smoke.yaml
python scripts/2_make_split.py   --config configs/smoke.yaml
python scripts/3_train_models.py --config configs/smoke.yaml --model all
python scripts/4_stack.py --config configs/smoke.yaml && python scripts/5_evaluate.py --config configs/smoke.yaml
python scripts/6_diversity.py --config configs/smoke.yaml && python scripts/7_explain.py --config configs/smoke.yaml
```
Run this first: it should finish without errors before you spend GPU hours.

## Repository layout

```
configs/    default.yaml (real run), smoke.yaml (CPU check)
hvit/       data, metrics, stats, systems (stackers), report, diversity, models, xai, ...
scripts/    numbered pipeline steps 0-9, run_all.ps1 / run_all.sh, make_synthetic_data.py
tests/      torch-free unit tests (split leakage, metrics, bootstrap, stackers)
docs/       REQUIREMENTS_CHECKLIST.md (instructor requirements -> repo), PAPER_GUIDE.md
notebooks/  kaggle_colab_run.ipynb
```

## Limitations (state these in the paper)

* One public dataset for training; external validation covers a different (Spanish) source but is inference-only.
* The `meta` role reduces data available to the backbones (60% train) - a deliberate trade-off for clean stacking.
* Minority classes (`df`, `vasc`) have few test images, so per-class estimates are noisy; read the CIs.
* HAM10000 labels are partly histopathology-confirmed, partly consensus; research use only, **not a clinical tool**.

## License and citation

MIT License (`LICENSE`). Cite via `CITATION.cff`. Datasets keep their own licenses: HAM10000 (CC BY-NC 4.0),
ISIC 2019 / BCN20000 (see ISIC Archive terms).
