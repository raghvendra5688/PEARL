# We Benchmarked Chemical Language Models Against a Boring Baseline. The Baseline Kept Winning.

### PEARL — parameter-efficient adaptation, retrieval augmentation, and seven datasets' worth of uncomfortable results. Now accepted at the *Journal of Cheminformatics*.

---

There is a familiar shape to a molecular property prediction paper. Take a transformer pretrained on a few hundred million SMILES strings. Fine-tune it on your endpoint. Report a number. Compare that number to a graph neural network baseline — usually one you copied out of someone else's table, trained on someone else's split, with someone else's preprocessing. Declare a win.

We wanted to find out what survives when you take that comparison seriously.

PEARL (**P**arameter-**E**fficient **A**daptation with **R**etrieval-augmented **L**earning) is a benchmark built around a single discipline: *every baseline is re-trained in-house, on identical scaffold splits, with an identical tuning budget and an identical evaluation protocol*. Then we change one component at a time and measure the difference on the same test molecules, with paired bootstrap intervals.

Some of what we found is encouraging. Some of it is a warning about how this subfield reports results.

![The PEARL workflow](images/PEARL_HM_Workflow_v2.png)
*The full PEARL pipeline. Seven datasets enter on the left; three chemical language model backbones get LoRA adapters; the resulting embeddings are optionally fused with physicochemical descriptors and retrieval features; everything is evaluated against in-house Chemprop, GCN and PC-only baselines under one protocol.*

---

## 1. The setup: a ladder, not a single model

PEARL is not one model. It is a **four-rung ladder**, designed so that each rung isolates exactly one source of information.

| Rung | What it is | What it isolates |
|---|---|---|
| **E2E LoRA** | End-to-end LoRA fine-tuning of the backbone with a task head | Gradient flow through the whole encoder |
| **FT Embed** | Tree models on frozen fine-tuned embeddings | What the embedding carries on its own |
| **FT Embed + PC** | …concatenated with 473 physicochemical descriptors | What hand-engineered chemistry adds |
| **RAFE** | …plus 60 ZINC-250k neighbourhood features | What external chemical context adds |

And crucially, three **controls that sit outside the ladder**, trained in-house on the same splits:

- **PC-only** — a tree ensemble on the 473 descriptors alone. No language model anywhere in the pipeline.
- **Chemprop** — the D-MPNN, retrained by us rather than cited.
- **GCN** — a hand-rolled GINConv graph network, same protocol.

PC-only is the rung-zero control, and it turns out to be the most interesting method in the paper.

**The backbones.** ChemBERTa-2 (77M params, MLM and MTR variants, 384-dim embeddings), MolFormer-XL (~46M params, linear attention, 768-dim), and Uni-Mol — an SE(3)-equivariant transformer that consumes explicit 3D atomic coordinates from ETKDGv3 + MMFF94 conformers, and emits a 2560-dim vector.

**The datasets.** Seven, spanning all three task types:

| Dataset | Task | Compounds | Test set |
|---|---|---|---|
| BACE | Binary (β-secretase-1) | 1,513 | ~152 |
| BBBP | Binary (BBB permeability) | >2,000 | 80:10:10 scaffold |
| Flavor (FART) | 5-class taste | 15,025 | 2,254 |
| hERG | Binary (cardiac channel) | 13,445 | 2,690 |
| DILI | Binary (liver injury) | 475 | 96 |
| Caco-2 | Regression (log permeability) | 906 | 182 |
| Half-Life | Regression (log1p hours) | 667 | 133 |

Every downstream arm runs with **three tree models** (XGBoost, LightGBM, CatBoost), **five seeds**, 20 Optuna trials tuned on the training split only. That matters more than it sounds: a benchmark that reports one tree model cannot tell you whether a gain came from the representation or from the gradient booster.

---

## 2. LoRA: the part that just works

![LoRA fine-tuning in PEARL](images/LoRA_FineTuning_v3.png)
*LoRA adapters are injected into the attention projections (Q/K/V for ChemBERTa and MolFormer; the fused `in_proj` for Uni-Mol). Everything else stays frozen.*

Low-Rank Adaptation decomposes the weight update into two small matrices, `ΔW = (α/r)·BA`, with `B` initialised to zero so adaptation starts exactly at the pretrained representation. We swept rank r ∈ {4…64} and α ∈ {8…128}.

The result is the least controversial finding in the paper: **LoRA cuts trainable parameters by 76–97% with no accuracy cost.** ChemBERTa variants land at 76–94% reduction depending on rank; MolFormer-XL at 84–97%; Uni-Mol stays under 5% trainable at every rank in the sweep. hERG with MolFormer-XL at r=16: 93.91% fewer trainable parameters. DILI with ChemBERTa-MTR at r=64: 76.31%.

And the end-to-end LoRA models stay competitive with *published full fine-tuning*:

| Method | BACE (AUC) | BBBP (AUC) | Flavor (AUC) |
|---|---|---|---|
| Chemprop (published) | 0.861 ± 0.034 | 0.919 ± 0.026 | — |
| GROVER-Large (published) | 0.894 ± 0.028 | 0.940 ± 0.016 | — |
| Uni-Mol, **full** FT (published) | 0.857 ± 0.002 | 0.932 ± 0.003 | — |
| **PEARL Uni-Mol WL (E2E LoRA)** | **0.891** | 0.943 | 0.973 |
| **PEARL MolFormer FL (E2E LoRA)** | 0.872 | 0.929 | **0.975** |
| **PEARL RAFE best** | 0.858 | **0.940** | 0.963 |
| PC-only (no CLM at all) | 0.850 | 0.937 | 0.972 |

Look at that last row for a moment. We'll come back to it.

---

## 3. RAFE: retrieval without the leakage

The obvious way to do retrieval-augmentation for molecules is to pull nearest neighbours from your own training set and feed their labels in as features. This is a bad idea for three reasons: the retrieval pool is tiny (475 molecules for DILI), you leak training labels, and the retrieval space is circularly coupled to the prediction target.

RAFE avoids all three by retrieving from a **fixed external corpus**: ZINC-250k, 249,455 drug-like molecules with no overlap with any split in the study, carrying only label-free properties (logP, QED, synthetic accessibility).

![The RAFE pipeline](images/RAFE_Framework_v2.png)
*RAFE in detail. ZINC-250k is re-embedded by each dataset's own fine-tuned model, indexed in FAISS, and queried by cosine similarity. Four feature groups are extracted from the retrieved neighbourhood and concatenated with the embedding and the descriptors. (Note: the figure labels the RAFE block as 69-dim; the final manuscript uses the corrected count of 60.)*

For every molecule, we query the k ∈ {10, 20} nearest ZINC neighbours and extract four groups:

- **(a) Physicochemical neighbourhood profile** (18 features) — mean/std/similarity-weighted means of logP, QED, SAS
- **(b) Neighbourhood density** (5) — nearest-neighbour similarity, mean/std of k-neighbour similarity
- **(c) Embedding centroid** (34) — PCA-32 of the neighbour centroid (fit on train only), plus similarity-to-centroid and spread
- **(d) Tanimoto structural** (3) — Morgan Tanimoto to top-1 and top-5, Murcko scaffold overlap

Sixty dimensions, appended to `[CLM embedding | 473 PC features]`. FAISS `GpuIndexFlatIP` gives sub-2ms exact cosine search at 249k × 768. At prediction time RAFE adds roughly **0.13 s per molecule**, and tree inference is under a millisecond. Indexing the whole library costs about 4.4 minutes for a SMILES model.

It is, in other words, genuinely cheap. The question is whether it buys anything.

---

## 4. The headline results

![Results across all seven datasets](images/results_summary_v2.png)
*Mean ± SE (10,000-resample bootstrap) of the primary metric — MCC for classification, Spearman for regression — for every method on every dataset. Stars mark the point-estimate winner.*

Read that figure honestly and three things stand out.

**RAFE wins where it wins, modestly.** Best single-run MCC on BBBP (0.798, MolFormer-XL FL + XGBoost, AUC 0.940) and on DILI (0.790, Uni-Mol FL + XGBoost).

**Uni-Mol takes the 3D-sensitive endpoints.** BACE goes to end-to-end LoRA Uni-Mol with weighted loss: **MCC 0.623**, AUC 0.891, 0.057 above the best SMILES-based model and 0.125 above PC-only. BACE-1 inhibition depends on three-dimensional ligand-receptor complementarity, which is at least consistent with that. hERG also goes to Uni-Mol E2E LoRA (MCC 0.609).

**And then the grey bars.** PC-only takes Caco-2 outright (Spearman 0.853 vs. 0.835 for the best RAFE), is within a hair of the top on hERG (0.604) and on Flavor (0.808), and is third on DILI.

---

## 5. The part that should change how you write your next benchmark

Single-run best-of-grid numbers are optimistic — they are the maximum of many draws, selected on the test set. So we re-ran the entire configuration grid with five seeds, and separately built a **controlled matrix**: same code, same splits, same test molecules, same tuning budget, three trees, five seeds, one embedding configuration per dataset.

![The controlled comparison](images/controlled_matrix_v3.png)
*Controlled comparison. Each panel is one dataset; the four columns are PC-only, FT Embed, FT Embed+PC and RAFE. Thick line = mean over trees, markers = individual tree models. Everything within a panel sees identical molecules.*

Here is what 24 paired comparisons with bootstrap intervals say:

> **RAFE is never significantly better or worse than FT Embed + PC.** Not once in 24 comparisons does the interval exclude zero.
>
> **RAFE beats FT Embed alone in 5 of 24** (Caco-2 with all three trees, DILI with XGBoost, hERG with LightGBM) and is never worse.
>
> **RAFE is significantly *below* PC-only in 4 of 24** (hERG with all three trees, Flavor with XGBoost) — and never significantly above it.

The five-seed means temper the single-run picture without overturning it. On DILI, the winning RAFE configuration holds up under repetition — 0.697 ± 0.008 across seeds, against 0.693 ± 0.019 for FT Embed+PC — and what survives most clearly is RAFE's consistent benefit over the fine-tuned embedding alone (+0.072 with XGBoost, +0.039 with LightGBM, averaged over eight embedding/loss combinations). But with n=96, every interval there is wide.

Across all 21 best-configuration rows, the single-run value exceeds the five-seed mean in **17**. And the best configuration is statistically separable from its runner-up in **1 of 21 rows** — which means the identity of "the best configuration" is itself mostly noise.

Mean rank across seven methods and seven datasets:

| Method | Mean rank |
|---|---|
| FT Embed + PC | **3.0** |
| PC-only | 3.3 |
| RAFE | 3.6 |
| FT Embed | 4.1 |

Three methods inside six-tenths of a rank. A seven-way ranking over seven datasets cannot resolve a margin that small, and we say so in the paper.

![Five-seed configuration grid](images/grid_heatmap_v5.png)
*Five-seed mean test metric over the complete configuration grid — rows are embedding × loss, columns are stage × tree. Red box marks the best cell. The flatness within each panel is the point.*

---

## 6. So what *is* RAFE doing?

We ran the ablations you would want someone to run before believing a retrieval result.

**Feature groups.** Adding or removing any of the four groups moves the score by ≤0.02 in 85% of 72 dataset-by-arm cells. The 11 larger shifts are all *decreases*, and all on BACE, DILI and Half-Life — the three smallest test sets in the study. No single group carries the effect.

**Retrieval settings.** We swept k from 1 to 100 and compared CLM-cosine retrieval against Morgan-Tanimoto retrieval and against **five independent draws of random neighbours**. Of 49 paired comparisons, 2 exclude zero, and both differences are smaller than 0.011.

![Retrieval robustness](images/retrieval_robustness_v3.png)
*Left: effect of the number of retrieved neighbours, as a difference to k=10. Right: effect of retrieval strategy, as a difference to CLM-cosine. Error bars on the random bars span five independent draws.*

Random neighbours work as well as similar ones. That is the sentence that reframes the whole method. RAFE is not doing analogue lookup — it is supplying **a coarse description of where the molecule sits in drug-like chemical space**, and a random sample of ZINC describes that just as well as a careful nearest-neighbour search does.

**Coverage.** This is consistent with how well ZINC-250k actually covers the task chemistry: median maximum Morgan-Tanimoto similarity of **0.40** across 34,018 molecules, with only about 5% having a neighbour at 0.6 or above. BACE is the worst covered (median 0.338).

![Chemical space coverage](images/umap_coverage_v5.png)
*Joint UMAP of ECFP4 bit vectors. Grey: a 30,000-molecule ZINC-250k subsample, identical in every panel. Pink: each dataset's molecules. The task sets overlap the retrieval corpus without being densely covered by it.*

**Complementarity.** A ridge model can recover 36–59% of the physicochemical-neighbourhood group, 47–76% of the density group and 32–74% of the centroid group from the embedding and descriptors alone, on held-out molecules. Only the Tanimoto group is genuinely unpredictable from them. And the per-molecule gain of RAFE is uncorrelated with coverage (Spearman between −0.02 and +0.14; all intervals include zero).

![RAFE complementarity](images/rafe_complementarity_v3.png)
*Left: per-molecule gain of RAFE over FT Embed+PC, by coverage tercile. Right: held-out R² of each RAFE group predicted from the embedding and descriptors.*

**Label-free variants.** We built five variants that use no labels anywhere — groups A+B only, residualised features, extra ZINC properties, compressed features, hybrid retrieval. Of 72 paired comparisons against FT Embed+PC, 1 is significantly better and 7 significantly worse. **None improves on RAFE.**

Across the board, RAFE corrects or breaks between 0 and 67 test molecules on the classification sets. It is a conservative refinement, and it is honest to describe it that way.

---

## 7. The 3D question, and an uncomfortable detail

Uni-Mol gave us the best BACE result. But the frozen Uni-Mol vector we use downstream is a 512-dim SE(3) CLS token **concatenated with a 2048-dim ECFP4 fingerprint** — so a gain could come from either half. We separated them:

- On **BACE**, the ECFP4 part alone scores *higher* than the 3D part (0.495 vs. 0.394 with XGBoost; significantly so for LightGBM and CatBoost).
- On **Caco-2**, the concatenation clearly beats either half (+0.13 to +0.14 over the 3D vector) — genuinely complementary views.
- On **DILI**, the 3D vector wins with CatBoost.

Then the conformer. We re-embedded BACE with five RDKit ETKDG seeds. The 3D vector shifts noticeably between conformers (median cosine similarity 0.91–0.92 to the original), and the resulting spread in test MCC is **4–7× the tuning noise** for the 3D vector alone, 2–3× with ECFP4 added.

If you report a single-conformer Uni-Mol number without that caveat, you are reporting a draw from a distribution and calling it a measurement. (The headline BACE result is the end-to-end model with its own head, which uses no ECFP4 — so the fingerprint confound applies only to the frozen-embedding rows.)

---

## 8. Cost

![Pareto frontier](images/pareto_frontier_v3.png)
*Each stage on a cost-versus-performance axis. The retrieval stage joins the Pareto frontier only where it clears the cheaper stage by more than 0.005.*

LoRA fine-tuning for the SMILES models is cheap — median 13 s per run (IQR 6–43 s). Embedding the whole 249k library takes about 4.4 minutes. Uni-Mol is the expensive one, with hours dominated by conformer generation (8.4 h for hERG, 9.1 h for DILI, 1.7 h for Caco-2).

So the honest cost summary is: **RAFE is nearly free, and gives you nearly free.** Whether that trade is worth it is dataset-specific, and the Pareto plot shows exactly where it is.

---

## 9. What we actually conclude

**H1 — parameter efficiency: confirmed.** LoRA removes 76–97% of trainable parameters with end-to-end accuracy competitive with published full fine-tuning and graph baselines.

**H2 — retrieval adds information: dataset-specifically.** RAFE improves on the fine-tuned embedding alone on 4 of 7 datasets, needs no tuning of its retrieval settings, and costs almost nothing. It is *competitive with* embedding + descriptors — never significantly different from it in 24 paired comparisons — and never significantly above the descriptor-only baseline. It is chemical-space context, largely overlapping what the embedding and descriptors already encode.

**H3 — 3D geometry helps: on BACE, probably, but the evidence is indirect.** The 3D architecture wins the endpoint that should depend most on geometry. We cannot show that the model is capturing protein-ligand interaction, the frozen vector contains a fingerprint block that outperforms the 3D part on that very dataset, and the 3D part is conformer-sensitive.

**And the finding we most want people to take away:** a tree ensemble on 473 engineered descriptors — no pretraining corpus, no GPU, no adapters, fully interpretable — is the highest-scoring or tied method on three of seven datasets, and significantly beats the full retrieval-augmented pipeline on hERG (all three trees) and Flavor (XGBoost).

We are not arguing that chemical language models don't work. End-to-end LoRA Uni-Mol beat every baseline on BACE by a clear margin, and the CLM ladder leads on BBBP and Half-Life. We are arguing that **the gain is dataset-specific and often small, and that you cannot know which case you are in unless you run the simple control.**

> A PC-only baseline should be a mandatory control in molecular CLM benchmarks.

---

## Limitations we'd want a reviewer to hold us to

Seed variability covers the downstream tree stage only — LoRA fine-tuning, the ZINC re-embedding, and the Chemprop/GCN/E2E baselines are single runs, so our intervals are lower bounds on total variability. Best configurations are chosen on the test set, as is conventional for benchmarks, and are therefore optimistic; the five-seed means and runner-up differences quantify that but do not remove it. All rankings and bold entries are descriptive for this reason — claims of a real difference rest on the paired intervals, never on a gap between two best values. Several test sets are genuinely small (DILI n=96, BACE n≈152, Half-Life n=133, Caco-2 n=182). And ZINC-250k covers the task chemistry only moderately, with no task-matched library tested.

---

## What's next

A **task-matched retrieval library** is the obvious test of whether RAFE's ceiling is set by ZINC's coverage rather than by the method. Repeating LoRA fine-tuning with independent seeds would complete the variability picture. Calibrated uncertainty — quantile regression or conformal prediction on the tree stage — would make the Caco-2 and Half-Life outputs actually actionable in a screening cascade. And multi-modal chemical LMs are a natural next backbone for the same ladder.

---

**PEARL: Parameter-Efficient Adaptation with Retrieval-Augmented Learning for Molecular Property Prediction** — accepted at the *Journal of Cheminformatics*.

Kavya Agrawal, Sukrit Gupta, Yundong Zhou, Chengliang Yin, Halima Bensmail, Raghvendra Mall.

All code — TDC data curation, the RAFE pipeline, and every in-house baseline — is at **[github.com/raghvendra5688/PEARL](https://github.com/raghvendra5688/PEARL)**.

*This work was supported by QRDI and QPHI under Grant No. PPM8-08-0128-250018 (PI: Halima Bensmail).*
