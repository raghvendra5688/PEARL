# Response to Reviewers, Round 2

**Manuscript:** PEARL: Parameter-Efficient Adaptation with Retrieval-Augmented Learning for Molecular Property Prediction (Journal of Cheminformatics)

Dear Editor and Reviewers,

We thank all three reviewers for the time and care they have given to our manuscript over two rounds. Their comments and suggestions led us to carry out comprehensive comparisons (controlled representation matrices, conventional fingerprint baselines, retrieval controls, 3D versus ECFP4 and conformer analyses, and paired bootstrap statistics) and to sharpen the technical contribution of the work. The manuscript is much better for it, and we are grateful.

In this round Reviewers 1 and 2 recommend publication, and Reviewer 3 recommends acceptance after minor revision with two remaining points. We address both points below. **[Revision]** marks a change that appears in the revised manuscript and supplement.

## Summary of changes

| Item | Where | Change |
|---|---|---|
| Statistical criterion in Supplementary Section S3 | Supplementary Section S3 | The ±1 SE non-overlap rule is removed. SEs are described as descriptive, and significance rests on the paired bootstrap with 95% intervals, as in the main text. |
| Descriptive nature of best-configuration comparisons, selection bias | Main text, Evaluation Protocol; Supplementary Section S3 | Stated explicitly that rankings and bold entries are descriptive and subject to selection bias. |
| DILI, PC-only with CatBoost (Table 2) | Main text, Table 2 | Typographical error corrected: 0.738 is now 0.638, as in the results. |
| BBBP, RAFE minus FT Embed+PC with CatBoost | Main text, Table 2 and Interpreting the Performance Metrics | The RAFE value in Table 2 is corrected from 0.799 to the five-seed mean 0.761, and the difference is now −0.007 (it was +0.031). This agrees with Supplementary Table S11. |

---

## Reviewer 1

> The authors have satisfactorily addressed all of my concerns, and I recommend the manuscript for publication in its current form.

**Response:** Thank you. Your comments on the novelty and positioning of the work, on the retrieval module and on the baselines led directly to the controlled benchmark that is now at the centre of the paper. 

---

## Reviewer 2

> I would like to thank the authors for their comprehensive revision and the substantial additional experimental work. [...] The remaining minor issues do not warrant another round of scientific review and can be addressed during editorial processing. I recommend the manuscript for acceptance in the Journal of Cheminformatics.

**Response:** Thank you for the careful reading and for the encouraging assessment. Your requests for controlled comparisons between representations and learning algorithms, for conventional fingerprint baselines, for separating the 3D and fingerprint contributions and for a proper statistical evaluation shaped most of the new experiments. We will address any remaining minor points during editorial processing.

---

## Reviewer 3

> The authors have adequately addressed most of my previous comments [...]. Only the following two issues require further attention. I recommend acceptance after minor revision.

**R3.1 Consistency of the statistical methodology; selection bias**

> The revised manuscript adopts paired bootstrap analysis with 95% confidence intervals to assess performance differences between models. However, Supplementary Section S3 still uses the non-overlap of ±1 SE intervals as the criterion for statistical significance. The authors should ensure consistency in the statistical methodology and interpretation of results throughout the main manuscript and supplementary materials. Furthermore, although hyperparameter optimization of the tree-based models is performed exclusively on the training data, the best model configurations are still selected based on test-set performance. The authors should explicitly clarify the descriptive nature of these comparisons and acknowledge the potential selection bias.

**Response:** The reviewer is right, and the inconsistency was ours. When the main text moved to paired bootstrap intervals, the paragraph on the ±1 SE overlap convention in Supplementary Section S3 was not updated. We rewrote it. The paragraph now states that

- the bootstrapped SEs in the single-run tables (Tables S2 to S8 and S16) are descriptive and are not used as a significance criterion, and the ±1 SE non-overlap rule has been removed;
- statements of a difference rest on the paired bootstrap on identical test molecules: 3,000 resamples, the metric difference computed per seed and averaged over the five seeds (42 to 46), and a difference called significant only if the 95% interval excludes zero (Tables S10 to S12), which is the procedure of the main text;
- the single-run end-to-end LoRA, Chemprop and GCN results have only their SEs as an uncertainty estimate, so their comparison with five-seed means is descriptive.

The last column of Table S16 was already labelled as a descriptive ±1 SE screen, and it remains so; it is not used for any claim of significance.

On selection, we now say explicitly in both documents what the protocol is and what it implies. Hyperparameters of the tree models are optimized on the training split only (20 Optuna trials, 5-fold cross-validation), and the test split is never used for tuning. The configuration reported as best for a mode or a dataset (embedding model, loss, tree model and stage), however, is chosen by its test-set performance. Rankings, bold entries and the comparison of best configurations are therefore descriptive and subject to selection bias, so the best value is optimistic and a gap between two best values does not by itself establish a difference. We quantify the effect with five-seed means over the full configuration grid and with the paired difference between the best and the runner-up configuration, and we state that an external test set would be needed to remove the bias entirely (Limitations). [Revision: main text, Evaluation Protocol, Model Selection and Statistics; Supplementary Section S3]

**R3.2 Numerical inconsistencies across the manuscript, response letter and supplement**

> Several numerical inconsistencies remain across the revised manuscript, response letter, and supplementary materials. For example, the MCC of the PC-only CatBoost model on the DILI dataset is reported as 0.638 in Table 2 of the revised manuscript but as 0.738 in Tables 5 and 5a of the response letter. Similarly, for the BBBP dataset, the improvement of RAFE over FT Embed+PC with CatBoost is reported as +0.031 in the response to Comment R3.4, whereas Supplementary Table S11 reports a difference of −0.007. The authors should carefully verify the original experimental records, clarify any differences in the statistical procedures or experimental configurations, and ensure that all reported results are consistent across the three documents.

**Response:** Thank you for finding these. We went back to the stored per-seed records of the controlled experiment (five seeds, 42 to 46) and recomputed from them the 96 entries of the controlled comparison (8 dataset configurations, 3 trees, 4 representations), and we checked the DILI and BBBP entries of Tables S10 and S11 and of the response Tables 5a and 5c against the same records. Both examples were transcription or compilation errors, not differences in the statistical procedure or in the experimental configuration, and neither changes a conclusion.

*(a) DILI, PC-only with CatBoost.* The correct five-seed mean test MCC is **0.638**. It is the value in Supplementary Table S10, and it is the value implied by the paired intervals of Supplementary Table S11 (FT Embed+PC minus PC-only +0.054 with FT Embed+PC at 0.683). The **0.738 in the previous response Table 5 was a typographical error**. 

*(b) BBBP, RAFE versus FT Embed+PC with CatBoost.* The correct difference is **−0.007**, as in Supplementary Table S11 (95% interval −0.030 to +0.017). The +0.031 in the response to R3.4 was derived from the RAFE entry for BBBP with CatBoost in the controlled-comparison table (0.799). That entry was the result of the first seed only: the table had been compiled before the other four seeds of that arm finished, and 0.799 is the seed-42 value. The per-seed MCCs are 0.799, 0.751, 0.750, 0.754 and 0.750, with a mean of **0.761**, against 0.768 for FT Embed+PC. The two numbers the reviewer compared therefore refer to the same comparison on the same models and test molecules, and they now agree. We corrected the RAFE entry in Table 2 (0.799 to 0.761, with the bold marking moved to FT Embed+PC) and the difference quoted in the text. The effect of RAFE over FT Embed+PC on BBBP is +0.012 with LightGBM (−0.002 to +0.029), −0.006 with XGBoost (−0.024 to +0.008) and −0.007 with CatBoost (−0.030 to +0.017); the sign depends on the tree and no interval excludes zero, so we continue to describe the effect as small and tree-dependent, as the revised text already did. [Revision: main text, Table 2 and Interpreting the Performance Metrics]

The other 94 entries of the controlled comparison are in agreement.

---

We are grateful to the Editor and to all three reviewers for a constructive review process. Their suggestions led to a more complete comparison and to a clearer statement of what the evidence supports, and we hope the revised manuscript and supplement now address every remaining point.

Sincerely,

Raghvendra
