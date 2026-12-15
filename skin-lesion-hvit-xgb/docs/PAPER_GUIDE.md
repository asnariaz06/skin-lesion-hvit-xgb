# Paper guide: structure, claims and which output feeds which table

## Core claim (frame the whole paper around this)
Backbones with different pre-training paradigms (supervised ViT, hierarchical Swin, masked-image-modelling BEiT)
yield complementary embeddings; XGBoost on the fused embeddings is compared fairly against voting, a linear stacker
and an MLP stacker (the meta-learner used by the closest prior work), under a lesion-grouped, leakage-safe protocol,
with external validation.

**Be honest about the closest work** (Sravani & Koppu, ref [9] of your review): heterogeneous ViT ensemble with an MLP
meta-learner on HAM10000. Do not claim "XGBoost instead of MLP" as the contribution. Claim the *evidence*:
BEiT as an MIM-pretrained member, the meta-learner ablation on identical embeddings, complementarity analysis,
leakage-safe protocol, external validation. **If XGBoost does not win, say so** - a rigorous negative or mixed result with
the complementarity and leakage findings is still a valid paper. Never write conclusions before the numbers exist.

## Sections and sources
| Section | Content | Source in repo |
|---|---|---|
| Abstract | problem, method, 2-3 headline numbers with CIs, external result | `outputs/aggregate/internal_mean_std.md` |
| 1 Introduction | skin-cancer burden (cite statistics), class imbalance, similar-looking lesions, contributions list | - |
| 2 Literature review | Assignment 3 (fixed per `REQUIREMENTS_CHECKLIST.md`), organised by theme, ends with the gaps | - |
| 3 Method | pipeline diagram; roles train/val/meta/test; backbones; imbalance loss; embedding fusion; XGBoost; baselines | `configs/default.yaml`, `hvit/systems.py` |
| 3.x Protocol | lesion-grouped split, why blending instead of OOF, tuning budget, seeds, bootstrap | `data/splits/*_summary.csv`, `tuned_params.json` |
| 4 Results | Table 1 all systems (mean +/- std over seeds + CI); Table 2 per-class; Fig confusion matrices | `internal/summary.md`, `per_class_*.csv`, `confusion_matrices.png` |
| 4.x Ablations | meta-learner (lr/mlp/xgb), single vs pair vs triple, embeddings vs logits vs PCA, imbalance method (rerun with `--set train.imbalance=focal`) | `metrics.csv` |
| 4.x Complementarity | CKA, disagreement, oracle accuracy, SHAP share per backbone | `diversity/`, `explain/shap_backbone_share.png` |
| 4.x Explainability | rollout / Grad-CAM examples incl. missed melanomas | `explain/saliency_examples.png` |
| 4.x External validation | BCN20000, performance drop | `external/summary.md` |
| 5 Discussion / limitations | see README limitations; small minority classes; single training dataset | - |
| 6 Conclusion | only what the numbers support | - |

## Reading the results
* Use **macro-F1, balanced accuracy and melanoma recall** as headline metrics; accuracy is dominated by `nv` (~67%).
* A difference is meaningful only if the paired bootstrap CI (`paired_vs_reference.csv`) excludes 0.
* `xgb_single_*` vs `single_*` isolates the effect of XGBoost; `xgb_pair_*` vs `xgb_concat` isolates adding a backbone.
* Compare with literature numbers cautiously (different splits, many report image-level leaky splits).

## Core references to cite (verify details yourself)
HAM10000 (Tschandl et al., 2018); ViT (Dosovitskiy et al., 2021); Swin (Liu et al., 2021); BEiT (Bao et al., 2022);
XGBoost (Chen & Guestrin, 2016); BCN20000 (Combalia et al., 2019); attention rollout (Abnar & Zuidema, 2020);
Grad-CAM (Selvaraju et al., 2017); linear CKA (Kornblith et al., 2019); stacked generalisation (Wolpert, 1992).
Plus the ten studies already in your Assignment 3.

## Viva preparation (each member must answer)
Why lesion-grouped splits? Why a separate meta set instead of OOF embeddings? Why macro-F1? How does BEiT pre-training
differ from ViT? What does XGBoost see (embeddings, ~2.3k dims)? How was class imbalance handled? What does CKA / SHAP show?
What are the limitations and why is this not a clinical tool?
