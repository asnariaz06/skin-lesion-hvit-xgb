# Instructor requirements -> where they are met

| Requirement (Project.pdf) | Where | Status |
|---|---|---|
| Group of 2-3 | 3 members (proposal) | done |
| Research problem + relevance | `docs/PAPER_GUIDE.md` §1 (add clinical statistics + citations) | you write |
| Lit review, >= 5 papers **per member** | Assignment 3 has 10 papers but lists only 2 authors | **you fix** (see below) |
| Critique of prior work / gaps | Assignment 3 §4-5 (comparison table + 4 gaps) | done |
| Novel / improved method, implemented | `hvit/`, `scripts/3-4` | code done, **you run** |
| Experiments + in-depth discussion | `scripts/5-8`, outputs in `outputs/seed*/` | code done, **you run + write** |
| Paper format (Abstract, Intro, Lit Review, Method, Results, Conclusion, References) | `docs/PAPER_GUIDE.md` | **you write** |
| Public GitHub repo | this repo | **you push** |
| README with setup | `README.md` | done |
| Training + evaluation code | `scripts/3_train_models.py`, `4_stack.py`, `5_evaluate.py` | done |
| Scripts to reproduce key results | `scripts/run_all.ps1`, `run_all.sh`, `9_aggregate_seeds.py` | done |
| License + citation | `LICENSE`, `CITATION.cff` (replace the repo URL) | done |
| Data splits accessible | `data/splits/split_seed*.csv` - **commit these** | after you run step 2 |
| 10-min presentation + viva, every member contributes | - | **you** (each member explains the whole pipeline) |
| Proposal approved by instructor | - | confirm you have it |
| Deadline 13 Dec 2026 23:59, 5 marks/day late | - | **already passed - email Dr. Kiani** |

## Fix the literature review before submission
1. Add Hena to the cover page and give each of the 3 members >= 5 papers (15 total, or 5 each with overlap).
2. Abstract says "six studies"; the text and table have ten - make it consistent.
3. Add 2-3 papers on BEiT / masked image modelling (BEiT itself, a medical-imaging use of MIM or BEiT) and one on
   HAM10000 class imbalance, so the choice of BEiT is justified in the paper.
4. In the proposal diagram "Class Probabilities" should read "Embeddings" (this repo fuses embeddings;
   `xgb_logits_concat` is run only as an ablation).
